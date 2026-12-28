//! One capture for several GPU consumers: a ring of textures (ROADMAP § 7.5).
//!
//! **Prototype, one process.** Desktop Duplication has one surface, and nobody
//! can capture on while somebody reads it. So the producer copies each captured
//! surface into a free texture of the ring, on the GPU, and any number of
//! consumers read that copy, each in its own time.
//!
//! Who waits for what:
//!
//! - *The copy.* The producer signals `fence` behind it in the capture device's
//!   stream. A consumer's queue waits for that value on the GPU, so no reader
//!   can overtake the copy, and no consumer touches the capture device's
//!   immediate context (which is not safe to share; see `capture_order.rs`).
//! - *The readers.* A texture is written again only when every lease on it was
//!   given back **and** every fence value a consumer registered with
//!   `Lease::used_until` was reached. Each consumer brings its own fence.
//! - *Nobody waits for a consumer.* Each may occupy at most `limit` textures,
//!   counting GPU work that has not finished, and the ring refuses consumers it
//!   has no textures for. So the producer always finds one, whatever they do.
//!
//! It has as many textures as were in use at once, and one: it makes one when none
//! is free, up to a limit, and lets go of those it did not need for a while. A ring
//! belongs to one device, size and format. After a device loss or a mode change there is a new one, and
//! `close` makes sure that nothing of the old is handed out any more.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use windows::core::{Error, Interface, Result};
use windows::Win32::Foundation::{CloseHandle, E_INVALIDARG, HANDLE};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Device, ID3D11Device5, ID3D11DeviceContext4, ID3D11Fence, ID3D11Texture2D,
    D3D11_BIND_SHADER_RESOURCE, D3D11_FENCE_FLAG_SHARED, D3D11_RESOURCE_MISC_SHARED,
    D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Fence, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{IDXGIResource1, DXGI_SHARED_RESOURCE_READ};

const GENERIC_ALL: u32 = 0x1000_0000;

/// Rings are told apart by number: an address can be reused, this cannot.
static NEXT_RING: AtomicU64 = AtomicU64::new(1);

fn refuse(message: impl Into<String>) -> Error {
    Error::new(E_INVALIDARG, message.into())
}

fn description(texture: &ID3D11Texture2D) -> D3D11_TEXTURE2D_DESC {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { texture.GetDesc(&mut desc) };
    desc
}

/// Open what D3D11 shared, and close the handle either way.
fn open<T: Interface>(device: &ID3D12Device, handle: HANDLE) -> Result<T> {
    let mut opened: Option<T> = None;
    unsafe {
        let result = device.OpenSharedHandle(handle, &mut opened);
        let _ = CloseHandle(handle);
        result?;
    }
    Ok(opened.expect("OpenSharedHandle reported success"))
}

/// GPU work that still reads a texture: finished once `fence` reaches `value`.
/// A lost device sets its fences to the maximum, which counts as finished.
struct Pending {
    consumer: u32,
    fence: ID3D12Fence,
    value: u64,
}

/// Published frames over which the ring looks how many textures it needed, to let
/// go of the others: 5 s at 60 frames a second.
const TRIM_AFTER: u32 = 300;

struct Slot {
    /// Leases know their slot by this: its place changes when others go.
    id: u64,
    texture: ID3D11Texture2D,
    /// The same memory for D3D12, opened once for all consumers: every opening
    /// counts against the process's GPU memory as if it were memory of its own.
    resource: ID3D12Resource,
    /// Number of the frame it holds, 0 for none.
    sequence: u64,
    /// The consumer of each lease that was not given back.
    leases: Vec<u32>,
    pending: Vec<Pending>,
}

impl Slot {
    fn new(
        id: u64,
        device: &ID3D11Device,
        device12: &ID3D12Device,
        desc: &D3D11_TEXTURE2D_DESC,
    ) -> Result<Self> {
        let mut texture = None;
        unsafe { device.CreateTexture2D(desc, None, Some(&mut texture))? };
        let texture: ID3D11Texture2D = texture.expect("CreateTexture2D reported success");
        let shared: IDXGIResource1 = texture.cast()?;
        let handle = unsafe { shared.CreateSharedHandle(None, DXGI_SHARED_RESOURCE_READ.0, None)? };
        Ok(Self {
            id,
            resource: open(device12, handle)?,
            texture,
            sequence: 0,
            leases: Vec::new(),
            pending: Vec::new(),
        })
    }

    fn used_by(&self, consumer: u32) -> bool {
        self.leases.contains(&consumer) || self.pending.iter().any(|p| p.consumer == consumer)
    }

    fn free(&self) -> bool {
        self.leases.is_empty() && self.pending.is_empty()
    }
}

struct State {
    slots: Vec<Slot>,
    next_slot: u64,
    /// The id of the slot with the newest frame.
    newest: Option<u64>,
    /// The most textures needed at once in the last `published` frames.
    needed: usize,
    published: u32,
    sequence: u64,
    /// `(id, limit)` of each consumer.
    consumers: Vec<(u32, usize)>,
    next_consumer: u32,
    closed: bool,
    refused: u64,
}

impl State {
    /// Forget GPU work that has finished.
    fn settle(&mut self) {
        for slot in &mut self.slots {
            slot.pending
                .retain(|p| unsafe { p.fence.GetCompletedValue() } < p.value);
        }
    }

    fn slot(&mut self, id: u64) -> Option<&mut Slot> {
        self.slots.iter_mut().find(|slot| slot.id == id)
    }

    /// Let go of textures that were not needed for a while.
    fn trim(&mut self) {
        let busy = self.slots.iter().filter(|slot| !slot.free()).count();
        self.needed = self.needed.max(busy + 1);
        self.published += 1;
        if self.published < TRIM_AFTER {
            return;
        }
        while self.slots.len() > self.needed {
            // There is one: fewer than `needed` are in use. The newest may go
            // too, since `publish` is about to replace it.
            let Some(at) = self.slots.iter().position(Slot::free) else {
                break;
            };
            self.slots.remove(at);
        }
        (self.needed, self.published) = (0, 0);
    }

    fn in_use(&self, consumer: u32) -> usize {
        self.slots.iter().filter(|s| s.used_by(consumer)).count()
    }

    /// Textures that may be occupied at once: every consumer's limit, and what
    /// consumers that left still use.
    fn reserved(&self) -> usize {
        let left = self.slots.iter().filter(|slot| {
            let known = |id: &u32| self.consumers.iter().any(|(c, _)| c == id);
            slot.leases.iter().any(|id| !known(id))
                || slot.pending.iter().any(|p| !known(&p.consumer))
        });
        self.consumers.iter().map(|(_, limit)| limit).sum::<usize>() + left.count()
    }
}

pub struct FrameRing {
    id: u64,
    device: ID3D11Device,
    /// Used by `publish` alone, whose caller holds a live frame of this device:
    /// the same rule `CaptureOrder::order` rests on.
    context: ID3D11DeviceContext4,
    fence: ID3D11Fence,
    /// D3D12 has one device per adapter and process, so this is the consumers'
    /// too, and what it opens can be shared with them.
    device12: ID3D12Device,
    fence12: ID3D12Fence,
    desc: D3D11_TEXTURE2D_DESC,
    capacity: usize,
    state: Mutex<State>,
}

// SAFETY: D3D11 devices, textures and fences, and D3D12 fences, are
// free-threaded. The immediate context is not: only `publish` uses it, under
// the state lock and the caller's promise stated on the field.
unsafe impl Send for FrameRing {}
unsafe impl Sync for FrameRing {}

/// Why `acquire` gave nothing.
#[derive(Debug, PartialEq, Eq)]
pub enum Nothing {
    /// No frame newer than the one asked about.
    New,
    /// The consumer occupies as many textures as it may.
    Room,
    /// The ring was closed.
    Closed,
}

impl FrameRing {
    /// A ring for copies of surfaces like `source`, on its device. It starts with
    /// one texture and makes more, up to `slots`, when all it has are in use.
    pub fn new(source: &ID3D11Texture2D, slots: usize) -> Result<Arc<Self>> {
        if slots < 2 {
            return Err(refuse("a frame ring needs at least 2 textures"));
        }
        let theirs = description(source);
        if theirs.ArraySize != 1 || theirs.MipLevels != 1 || theirs.SampleDesc.Count != 1 {
            return Err(refuse(
                "a frame ring copies plain 2D surfaces: one layer, one mip level, no multisampling",
            ));
        }
        let device: ID3D11Device = unsafe { source.GetDevice()? };
        let device5: ID3D11Device5 = device.cast()?;
        let context: ID3D11DeviceContext4 = unsafe { device.GetImmediateContext()? }.cast()?;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: theirs.Width,
            Height: theirs.Height,
            MipLevels: 1,
            ArraySize: 1,
            Format: theirs.Format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0)
                as u32,
        };
        let device12 = super::preprocess12::device_for_texture(source)?;
        let first = Slot::new(0, &device, &device12, &desc)?;
        let mut fence: Option<ID3D11Fence> = None;
        unsafe { device5.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut fence)? };
        let fence = fence.expect("CreateFence reported success");
        let fence12 = open(&device12, unsafe {
            fence.CreateSharedHandle(None, GENERIC_ALL, None)?
        })?;
        Ok(Arc::new(Self {
            id: NEXT_RING.fetch_add(1, Ordering::Relaxed),
            device,
            context,
            fence,
            device12,
            fence12,
            desc,
            capacity: slots,
            state: Mutex::new(State {
                slots: vec![first],
                next_slot: 1,
                newest: None,
                needed: 0,
                published: 0,
                sequence: 0,
                consumers: Vec::new(),
                next_consumer: 1,
                closed: false,
                refused: 0,
            }),
        }))
    }

    /// Everything the lock guards stays consistent between statements, so a
    /// panic elsewhere is no reason to stop.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// What its textures take now.
    pub fn byte_size(&self) -> u64 {
        let pixel = if self.desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT {
            8
        } else {
            4
        };
        self.state().slots.len() as u64 * self.desc.Width as u64 * self.desc.Height as u64 * pixel
    }

    /// Whether either device is gone. Its fences then all count as reached, so
    /// nothing here waits for ever, but nothing can be read any more either.
    pub fn lost(&self) -> bool {
        unsafe {
            self.device.GetDeviceRemovedReason().is_err()
                || self.device12.GetDeviceRemovedReason().is_err()
        }
    }

    /// Whether `publish` can take this surface, or a new ring is needed.
    pub fn fits(&self, source: &ID3D11Texture2D) -> Result<bool> {
        let theirs = description(source);
        let device: ID3D11Device = unsafe { source.GetDevice()? };
        Ok(device.as_raw() == self.device.as_raw()
            && theirs.Width == self.desc.Width
            && theirs.Height == self.desc.Height
            && theirs.Format == self.desc.Format)
    }

    /// Copy a captured surface into a free texture and make it the newest.
    /// Returns its number, or `None` if every texture is in use, which
    /// `add_consumer` rules out. Never waits, on the CPU or the GPU, for a reader.
    ///
    /// The caller holds `source`'s frame, so nobody else is using the capture
    /// device's immediate context.
    pub fn publish(&self, source: &ID3D11Texture2D) -> Result<Option<u64>> {
        if !self.fits(source)? {
            return Err(refuse(
                "this surface is of another device, size or format than the ring",
            ));
        }
        let mut state = self.state();
        if state.closed {
            return Err(refuse("the frame ring is closed"));
        }
        state.settle();
        state.trim();
        // Any free one, the newest too: nobody misses it, as it is replaced under
        // the lock and consumers want what comes now.
        let free = state.slots.iter().position(Slot::free);
        let index = match free {
            Some(index) => index,
            None if state.slots.len() < self.capacity => {
                let id = state.next_slot;
                state.next_slot += 1;
                state
                    .slots
                    .push(Slot::new(id, &self.device, &self.device12, &self.desc)?);
                state.slots.len() - 1
            }
            None => {
                state.refused += 1;
                return Ok(None);
            }
        };
        let id = state.slots[index].id;
        // From here on the old contents are gone, also if the copy fails.
        state.slots[index].sequence = 0;
        if state.newest == Some(id) {
            state.newest = None;
        }
        let sequence = state.sequence + 1;
        state.sequence = sequence;
        unsafe {
            self.context
                .CopyResource(&state.slots[index].texture, source);
            self.context.Signal(&self.fence, sequence)?;
            // Without this, consumers would wait for whatever flushes next.
            self.context.Flush();
            // Copying reports no error by itself, and a lost device would hand
            // out a texture nothing was written to.
            self.device.GetDeviceRemovedReason()?;
        }
        state.slots[index].sequence = sequence;
        state.newest = Some(id);
        Ok(Some(sequence))
    }

    /// Register a consumer that may occupy `limit` textures at once. Refused if
    /// the producer could then be left without one.
    pub fn add_consumer(&self, limit: usize) -> Result<u32> {
        if limit == 0 {
            return Err(refuse("a consumer needs room for at least 1 texture"));
        }
        let mut state = self.state();
        if state.closed {
            return Err(refuse("the frame ring is closed"));
        }
        state.settle();
        let reserved = state.reserved();
        if reserved + limit + 1 > self.capacity {
            return Err(refuse(format!(
                "no room for this consumer: of {} textures {reserved} are reserved for others \
                 and 1 for the producer, and it wants {limit}",
                self.capacity
            )));
        }
        let id = state.next_consumer;
        state.next_consumer += 1;
        state.consumers.push((id, limit));
        Ok(id)
    }

    /// Its leases stay valid, and count until they are given back.
    pub fn remove_consumer(&self, consumer: u32) {
        self.state().consumers.retain(|(id, _)| *id != consumer);
    }

    /// How many textures a consumer occupies: leases, and GPU work not finished.
    pub fn in_use(&self, consumer: u32) -> usize {
        let mut state = self.state();
        state.settle();
        state.in_use(consumer)
    }

    /// The newest frame, if it is newer than `after`.
    pub fn acquire(
        self: &Arc<Self>,
        consumer: u32,
        after: u64,
    ) -> Result<std::result::Result<Lease, Nothing>> {
        let mut state = self.state();
        if state.closed {
            return Ok(Err(Nothing::Closed));
        }
        let Some(&(_, limit)) = state.consumers.iter().find(|(id, _)| *id == consumer) else {
            return Err(refuse("this consumer is not registered with the ring"));
        };
        state.settle();
        let used = state.in_use(consumer);
        let newest = state.newest;
        let Some(slot) = newest.and_then(|id| state.slot(id)) else {
            return Ok(Err(Nothing::New));
        };
        if slot.sequence <= after {
            return Ok(Err(Nothing::New));
        }
        if used >= limit {
            return Ok(Err(Nothing::Room));
        }
        slot.leases.push(consumer);
        Ok(Ok(Lease {
            texture: slot.texture.clone(),
            resource: slot.resource.clone(),
            sequence: slot.sequence,
            slot: slot.id,
            consumer,
            given_back: Mutex::new(false),
            ring: self.clone(),
        }))
    }

    /// Hand out nothing any more, and let go of the textures. One that is
    /// leased, or that a D3D12 queue opened, lives until they let go as well.
    pub fn close(&self) {
        let mut state = self.state();
        state.closed = true;
        state.newest = None;
        state.slots.clear();
    }

    /// `(published, refused for want of a free texture)`.
    pub fn counters(&self) -> (u64, u64) {
        let state = self.state();
        (state.sequence, state.refused)
    }
}

/// A texture that stays as it is until this is given back and the GPU work
/// registered with it has finished.
pub struct Lease {
    texture: ID3D11Texture2D,
    resource: ID3D12Resource,
    sequence: u64,
    slot: u64,
    consumer: u32,
    given_back: Mutex<bool>,
    ring: Arc<FrameRing>,
}

// SAFETY: as for `FrameRing`. A lease never touches the immediate context.
unsafe impl Send for Lease {}
unsafe impl Sync for Lease {}

impl Lease {
    pub fn texture(&self) -> &ID3D11Texture2D {
        &self.texture
    }

    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn ring_id(&self) -> u64 {
        self.ring.id
    }

    /// The texture for D3D12, on [`Lease::device`]. It is in the COMMON state and
    /// stays there: other consumers read it at the same time.
    pub fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    pub fn device(&self) -> &ID3D12Device {
        &self.ring.device12
    }

    /// The producer's fence, which reaches `sequence` behind the copy into this
    /// texture. A queue has to wait for that before it reads.
    pub fn fence(&self) -> &ID3D12Fence {
        &self.ring.fence12
    }

    /// The texture is being read until `fence` reaches `value`. To be called
    /// before `give_back`, which then does not have to wait for the GPU.
    pub fn used_until(&self, fence: &ID3D12Fence, value: u64) -> Result<()> {
        let given_back = self.given_back.lock().unwrap_or_else(|e| e.into_inner());
        if *given_back {
            return Err(refuse("this frame was already given back"));
        }
        let mut state = self.ring.state();
        // Gone after `close`, and then never written again either.
        if let Some(slot) = state.slot(self.slot) {
            slot.pending.push(Pending {
                consumer: self.consumer,
                fence: fence.clone(),
                value,
            });
        }
        Ok(())
    }

    /// Returns false if it was given back before.
    pub fn give_back(&self) -> bool {
        let mut given_back = self.given_back.lock().unwrap_or_else(|e| e.into_inner());
        if std::mem::replace(&mut *given_back, true) {
            return false;
        }
        let mut state = self.ring.state();
        if let Some(slot) = state.slot(self.slot) {
            if let Some(at) = slot.leases.iter().position(|id| *id == self.consumer) {
                slot.leases.swap_remove(at);
            }
        }
        true
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.give_back();
    }
}
