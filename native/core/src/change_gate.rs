//! Whether a converter's output differs from the last one, decided on the GPU.
//!
//! A model whose input is byte for byte the one before gives the same answer, so
//! what a gate has to compare is that input, not the screen. This records one more
//! dispatch behind the conversion: it compares the output with a private copy of
//! the last, dword by dword, and stores what differs. One dword comes back to the
//! CPU, with the wait for the conversion that there is anyway.
use windows::Win32::Graphics::Direct3D12::*;

use super::preprocess12::create_buffer;

const SHADER: &str = r#"
RWByteAddressBuffer New : register(u0);
RWByteAddressBuffer Last : register(u1);
RWByteAddressBuffer Answer : register(u2);
cbuffer Params : register(b0) { uint Dwords; uint Stamp; };

[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint at = (id.y * 65535 * 64 + id.x) * 4;
    if (at + 4 <= Dwords)
    {
        uint4 now = New.Load4(at * 4);
        if (any(now != Last.Load4(at * 4)))
        {
            Last.Store4(at * 4, now);
            Answer.Store(0, Stamp);
        }
        return;
    }
    // Nothing checks the bounds of these buffers.
    for (; at < Dwords; ++at)
    {
        uint now = New.Load(at * 4);
        if (now != Last.Load(at * 4))
        {
            Last.Store(at * 4, now);
            Answer.Store(0, Stamp);
        }
    }
}
"#;

pub(crate) struct ChangeGate {
    root_signature: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    last: ID3D12Resource,
    answer: ID3D12Resource,
    readback: ID3D12Resource,
    mapped: *const u32,
    dwords: u32,
    /// Of the latest comparison: what the shader writes if it finds a difference.
    stamp: std::cell::Cell<u32>,
}

impl ChangeGate {
    pub(crate) fn new(device: &ID3D12Device, bytes: u64) -> windows::core::Result<Self> {
        let uav = |register| D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: register,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let constants = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 2,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [uav(0), uav(1), uav(2), constants];
        let root_signature = unsafe {
            let mut blob = None;
            D3D12SerializeRootSignature(
                &D3D12_ROOT_SIGNATURE_DESC {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    ..Default::default()
                },
                D3D_ROOT_SIGNATURE_VERSION_1,
                &mut blob,
                None,
            )?;
            let blob = blob.expect("root signature serialised");
            device.CreateRootSignature(
                0,
                std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()),
            )?
        };
        let bytecode = super::converter12::compile(SHADER, "change gate")?;
        let pso = super::converter12::pipeline(device, &root_signature, &bytecode)?;
        let private = |bytes| {
            create_buffer(
                device,
                bytes,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_HEAP_FLAG_NONE,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )
        };
        let readback = create_buffer(
            device,
            4,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_HEAP_FLAG_NONE,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let mut mapped = std::ptr::null_mut();
        unsafe { readback.Map(0, None, Some(&mut mapped))? };
        Ok(Self {
            root_signature,
            pso,
            last: private(bytes)?,
            answer: private(4)?,
            readback,
            mapped: mapped.cast(),
            dwords: (bytes / 4) as u32,
            stamp: std::cell::Cell::new(0),
        })
    }

    /// Compare `output`, which `list` has just written.
    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList, output: &ID3D12Resource) {
        // The first is a change whatever is in it. Never 0, which is in the memory.
        let stamp = self.stamp.get().wrapping_add(1).max(1);
        self.stamp.set(stamp);
        let groups = self.dwords.div_ceil(4).div_ceil(64);
        unsafe {
            super::converter12::uav_barrier(list, output);
            list.SetPipelineState(&self.pso);
            list.SetComputeRootSignature(&self.root_signature);
            for (index, buffer) in [output, &self.last, &self.answer].into_iter().enumerate() {
                list.SetComputeRootUnorderedAccessView(index as u32, buffer.GetGPUVirtualAddress());
            }
            list.SetComputeRoot32BitConstants(3, 2, [self.dwords, stamp].as_ptr().cast(), 0);
            list.Dispatch(groups.min(65535), groups.div_ceil(65535), 1);
            super::converter12::transition(
                list,
                &self.answer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            list.CopyBufferRegion(&self.readback, 0, &self.answer, 0, 4);
        }
    }

    /// The answer of the latest comparison, once the GPU has finished it.
    pub(crate) fn changed(&self) -> bool {
        // SAFETY: mapped for as long as the buffer lives.
        self.stamp.get() == 1 || unsafe { self.mapped.read_volatile() } == self.stamp.get()
    }
}
