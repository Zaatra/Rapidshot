//! H.264, HEVC and AV1 on the GPU that holds the picture: Intel's through oneVPL
//! ([`crate::vpl`]), NVIDIA's through NVENC ([`crate::nvenc`]). Where that is not to be
//! had, and on other GPUs, through Windows (`mf.rs`): the encoder of the GPU's driver,
//! and last Microsoft's H.264 on the CPU. AV1 is Intel's through oneVPL only.
//!
//! All read the NV12 texture a [`Converter12`](crate::converter12::Converter12)
//! writes, encode one frame at a time and give one packet for each. All use a
//! D3D11 device of their own on the texture's adapter: the capture device has one
//! immediate context, which belongs to whoever is capturing.
//!
//! [`Encoder`] is the same for all of them. An encoder underneath is an [`Engine`]:
//! it starts a frame, and waits for it no longer than it is told to. What happens to
//! a frame that is late is decided here, once.
//!
//! The types others build on are `non_exhaustive`: codecs, settings, answers and
//! errors can be added without breaking them.
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HMODULE};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_NV12;
use windows::Win32::Graphics::Dxgi::*;

use crate::converter12::Matrix;
use crate::{mf, nvenc, vpl};

const INTEL: u32 = 0x8086;
const NVIDIA: u32 = 0x10DE;

/// How long a GPU may take for one frame before it counts as hung. Windows resets a
/// hung GPU after 2 s by itself.
pub const HUNG: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Codec {
    H264,
    Hevc,
    /// Only on Intel GPUs, those that encode it, and only through oneVPL.
    Av1,
}

impl Codec {
    /// The quantisers it can be given, from the finest to the coarsest.
    pub fn quantisers(self) -> std::ops::RangeInclusive<u8> {
        match self {
            // The standards begin at 0, which oneVPL reads as "not given".
            Codec::H264 | Codec::Hevc => 1..=51,
            Codec::Av1 => 1..=255,
        }
    }
}

impl std::fmt::Display for Codec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Codec::H264 => "H.264",
            Codec::Hevc => "HEVC",
            Codec::Av1 => "AV1",
        })
    }
}

/// What decides the size of a packet. Chosen when the encoder opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Rate {
    /// The most bits a second; a quiet screen takes fewer. It is a request: an
    /// encoder at its coarsest quality goes over it.
    Bitrate(u32),
    /// How coarse the picture may get (QP), within [`Codec::quantisers`]: a lower
    /// number is a finer picture. The packets are as large as that takes, so nothing
    /// limits the data rate. For a caller that decides about each picture itself, with
    /// [`Encoder::set_quantiser`].
    Quantiser(u8),
}

impl std::fmt::Display for Rate {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Rate::Bitrate(bitrate) => write!(f, "{bitrate} bits a second"),
            Rate::Quantiser(quantiser) => write!(f, "quantiser {quantiser}"),
        }
    }
}

impl Rate {
    fn check(self, codec: Codec) -> Res<()> {
        let range = codec.quantisers();
        match self {
            Rate::Quantiser(q) if !range.contains(&q) => Err(Error::Unsupported(format!(
                "a quantiser for {codec} is {} to {}, not {q}",
                range.start(),
                range.end()
            ))),
            _ => Ok(()),
        }
    }
}

/// What the encoder spends its time on. Chosen when it opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Preset {
    /// The least time for each picture.
    Fast,
    Balanced,
    /// The best picture for the bytes.
    Quality,
}

/// The kinds of encoder there are, best first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Kind {
    /// The GPU maker's own interface: oneVPL or NVENC.
    Maker,
    /// What the GPU's driver gives to Windows. While it is open, the whole process has a
    /// Windows timer of 1 ms.
    Windows,
    /// Microsoft's, H.264 only: about 12 ms of CPU for a frame at 1920x1080.
    Software,
}

/// Start with [`Settings::new`] and change what should be different.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Settings {
    pub codec: Codec,
    /// Frames a second the bitrate is meant for, times 1000.
    pub fps_milli: u32,
    pub rate: Rate,
    /// [`Settings::new`] picks one for the kind of `rate`.
    pub preset: Preset,
    /// How far the stream may run ahead of its bitrate, as the time the bitrate takes
    /// to catch up: short keeps a live connection from falling behind, long lets a new
    /// picture be finer at once. Nothing with a quantiser.
    ///
    /// `None` leaves it to the engine: 2 s on Intel GPUs, 1 s on NVIDIA's.
    ///
    /// Intel's encoder keeps its buffer in bytes when the bitrate changes, unless that
    /// takes a keyframe anyway. So the time is that at the bitrate it was opened with:
    /// at a quarter of it, four times as long. NVIDIA's goes along.
    pub buffer: Option<Duration>,
    /// With a bitrate: no picture gets finer than this quantiser, within
    /// [`Codec::quantisers`], so what is good enough costs no more bytes. Through
    /// oneVPL only, and what its driver has taken is in [`Chosen::settings`].
    pub finest: Option<u8>,
    /// What the picture was converted with; written into the stream.
    pub matrix: Matrix,
    pub full_range: bool,
    /// How long [`Encoder::encode`] may wait before it answers
    /// [`Output::TimedOut`]. At [`HUNG`], the default, a late frame is an error
    /// instead: the GPU is given up.
    pub wait: Duration,
    /// Only this kind, instead of the best that opens.
    pub only: Option<Kind>,
}

impl Settings {
    /// For BT.709 in limited range, which is what a converter makes by default.
    pub fn new(codec: Codec, fps_milli: u32, rate: Rate) -> Self {
        Self {
            codec,
            fps_milli,
            rate,
            preset: match rate {
                // 1 to 6 dB better than `Fast` for 1 to 2 ms at 1920x1080, and as close
                // to `Quality`. At 3840x2160 it takes 24 ms, and `Fast` 17.
                _ if codec == Codec::Av1 => Preset::Balanced,
                Rate::Bitrate(_) => Preset::Fast,
                Rate::Quantiser(_) => Preset::Quality,
            },
            buffer: None,
            finest: None,
            matrix: Matrix::Bt709,
            full_range: false,
            wait: HUNG,
            only: None,
        }
    }

    /// `buffer` in bits, at that bitrate: a frame's worth or more.
    pub(crate) fn buffer_bits(&self, bitrate: u32) -> Option<u64> {
        let frame = 1000 * bitrate as u64 / self.fps_milli.max(1) as u64;
        let bits = |time: Duration| (bitrate as f64 * time.as_secs_f64()) as u64;
        self.buffer.map(|time| bits(time).max(frame))
    }

    /// The matrix's number in the standards of all three codecs.
    pub(crate) fn matrix_code(&self) -> u16 {
        match self.matrix {
            Matrix::Bt709 => 1,
            Matrix::Bt601 => 6,
        }
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// This GPU, driver or size cannot do it, and never will.
    Unsupported(String),
    /// The GPU device is gone; a new encoder may work.
    Lost(String),
    Failed(String),
}

impl Error {
    pub fn message(&self) -> &str {
        match self {
            Error::Unsupported(m) | Error::Lost(m) | Error::Failed(m) => m,
        }
    }

    /// Tell a failure on a lost device from any other.
    pub(crate) fn on(self, device: &ID3D11Device) -> Self {
        match (self, unsafe { device.GetDeviceRemovedReason() }) {
            (Error::Failed(m), Err(why)) => Error::Lost(format!("{m}; {why}")),
            (error, _) => error,
        }
    }
}

pub(crate) type Res<T> = Result<T, Error>;

#[non_exhaustive]
pub struct Packet {
    /// H.264 and HEVC in Annex B: start codes, and the parameter sets before each
    /// keyframe. AV1 as one temporal unit, with a sequence header before each keyframe.
    pub bytes: Vec<u8>,
    pub keyframe: bool,
    /// Which picture this is: the number of the [`Encoder::encode`] call it came in
    /// with, from 0.
    pub frame: u64,
}

/// What became of a picture.
#[non_exhaustive]
pub enum Output {
    Packet(Packet),
    /// The encoder has the picture and wants more before it gives a packet. None of
    /// today's does this; one that does says so in [`Chosen::settings`].
    NotYet,
    /// No packet within [`Settings::wait`]. This picture has none: when it comes, it
    /// is thrown away, and the next one is a keyframe.
    TimedOut,
}

/// The encoder that was opened, for people and logs.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Chosen {
    pub engine: &'static str,
    pub gpu: String,
    /// As the driver took them, which is not always as they were asked for.
    pub settings: Vec<(&'static str, String)>,
    /// What would have been better, and why it was not to be had.
    pub refused: Vec<Refused>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Refused {
    pub engine: &'static str,
    pub why: String,
}

/// A packet as an engine gives it: its bytes, and whether it is a keyframe.
pub(crate) type Coded = (Vec<u8>, bool);
pub(crate) type Facts = Vec<(&'static str, String)>;

/// One encoder on one GPU. It holds one frame at a time.
pub(crate) trait Engine: Send {
    /// What does the work. A new bitrate can change it.
    fn name(&self) -> &'static str;
    /// Start on what is in the texture now. Only when no frame is being encoded.
    /// `false` if the GPU had no room for it in that time.
    fn submit(&mut self, keyframe: bool, limit: Duration) -> Res<bool>;
    /// The packet of the frame submitted last; `None` if it takes longer than that.
    /// After an error other than [`Error::Lost`] there is no frame any more.
    ///
    /// Whatever the GPU may still write to stays allocated, also when the engine is
    /// dropped before the packet came.
    fn wait(&mut self, limit: Duration) -> Res<Option<Coded>>;
    /// Of the kind it was opened with. Whether the next frame becomes a keyframe by
    /// it; for a quantiser, never. Only between frames.
    fn set_rate(&mut self, rate: Rate) -> Res<bool>;
    fn settings(&self) -> Facts;
}

pub struct Encoder {
    engine: Box<dyn Engine>,
    gpu: String,
    refused: Vec<Refused>,
    wait: Duration,
    /// Calls of `encode` so far.
    calls: u64,
    /// When the frame went in that is still being encoded, after a wait that gave up.
    late: Option<Instant>,
    /// The decoder lacks a frame, so the next has to stand alone.
    restart: bool,
    codec: Codec,
    /// What the engine has.
    rate: Rate,
    /// What it gets once the late frame is out.
    next_rate: Option<Rate>,
    /// Why this encoder is of no more use.
    lost: Option<String>,
}

impl Encoder {
    /// An encoder for what a converter writes into `nv12`: the `output_texture()` of a
    /// `Converter12`, or the `output()` of a `VideoProcessorNv12` that is `shareable`.
    /// The best one that opens.
    pub fn new(nv12: &ID3D11Texture2D, settings: Settings) -> Res<Self> {
        settings.rate.check(settings.codec)?;
        if let Some(finest) = settings.finest {
            Rate::Quantiser(finest).check(settings.codec)?;
        }
        let picture = Picture::of(nv12)?;
        let intel = |low_power| {
            let engine = vpl::Encoder::new(&picture, settings, low_power)?;
            Ok(Box::new(engine) as Box<dyn Engine>)
        };
        let nvidia = || {
            let engine = nvenc::Encoder::new(&picture, settings)?;
            Ok(Box::new(Threaded::new(engine)?) as Box<dyn Engine>)
        };
        let windows = || {
            let source = mf::Source::of(&picture)?;
            let engine = Threaded::open(move || mf::Encoder::hardware(source, settings))?;
            Ok(Box::new(engine) as Box<dyn Engine>)
        };
        let software = || {
            let source = mf::Source::of(&picture)?;
            let engine = Threaded::open(move || mf::Encoder::software(source, settings))?;
            Ok(Box::new(engine) as Box<dyn Engine>)
        };
        let candidates: Vec<Candidate> = order(settings.codec, picture.vendor, settings.only)
            .into_iter()
            .map(|engine| {
                let open: Box<dyn FnOnce() -> Res<Box<dyn Engine>>> = match engine {
                    LOW_POWER => Box::new(|| intel(true)),
                    ONEVPL => Box::new(|| intel(false)),
                    NVENC => Box::new(nvidia),
                    WINDOWS => Box::new(windows),
                    _ => Box::new(software),
                };
                (engine, open)
            })
            .collect();
        if candidates.is_empty() {
            return Err(Error::Unsupported(format!(
                "there is no {} encoder for {}{}",
                settings.codec,
                picture.gpu,
                match settings.only {
                    Some(_) => ", of the kind asked for",
                    None => "",
                }
            )));
        }
        let (engine, refused) = first_to_open(candidates)?;
        Ok(Self::with(engine, picture.gpu.clone(), refused, settings))
    }

    fn with(
        engine: Box<dyn Engine>,
        gpu: String,
        refused: Vec<Refused>,
        settings: Settings,
    ) -> Self {
        Self {
            engine,
            gpu,
            refused,
            wait: settings.wait.min(HUNG),
            calls: 0,
            late: None,
            restart: false,
            codec: settings.codec,
            rate: settings.rate,
            next_rate: None,
            lost: None,
        }
    }

    /// Encode what is in the texture now, and wait for the packet, for
    /// [`Settings::wait`] at most. The converter's own work must have finished, and
    /// must not start again before this returns.
    ///
    /// After [`Output::TimedOut`] go on with the next picture. If the late one is
    /// still being encoded then, this waits for it first, within the same limit.
    pub fn encode(&mut self, keyframe: bool) -> Res<Output> {
        let frame = self.calls;
        self.calls += 1;
        self.alive()?;
        let result = self.try_encode(frame, keyframe);
        self.remember(result)
    }

    fn try_encode(&mut self, frame: u64, keyframe: bool) -> Res<Output> {
        let until = Instant::now() + self.wait;
        if self.late.is_some() {
            match self.packet(until) {
                Ok(None) => return Ok(Output::TimedOut),
                Err(Error::Lost(why)) => return Err(Error::Lost(why)),
                // Nobody waits for that one any more, whatever became of it.
                Ok(Some(_)) | Err(_) => {}
            }
        }
        if let Some(rate) = self.next_rate.take() {
            self.engine.set_rate(rate)?;
            self.rate = rate;
        }
        let left = until.saturating_duration_since(Instant::now());
        if !self.engine.submit(keyframe || self.restart, left)? {
            return Ok(Output::TimedOut);
        }
        self.late = Some(Instant::now());
        self.restart = true; // unless its packet comes
        Ok(match self.packet(until)? {
            Some((bytes, keyframe)) => {
                self.restart = false;
                Output::Packet(Packet {
                    bytes,
                    keyframe,
                    frame,
                })
            }
            None => Output::TimedOut,
        })
    }

    /// The packet of the frame in the encoder, if it comes by then.
    fn packet(&mut self, until: Instant) -> Res<Option<Coded>> {
        let since = self.late.expect("a frame is in the encoder");
        let until = until.min(since + HUNG);
        let result = self
            .engine
            .wait(until.saturating_duration_since(Instant::now()));
        match result {
            Ok(None) if since.elapsed() >= HUNG => {
                Err(Error::Lost(format!("no packet within {HUNG:?}")))
            }
            Ok(None) => Ok(None),
            Err(Error::Lost(why)) => Err(Error::Lost(why)),
            done => {
                self.late = None;
                done
            }
        }
    }

    /// Change the bitrate from the next frame on. Returns whether that takes a
    /// new sequence, which starts with a keyframe.
    ///
    /// Only for an encoder opened with [`Rate::Bitrate`].
    pub fn set_bitrate(&mut self, bitrate: u32) -> Res<bool> {
        self.set_rate(Rate::Bitrate(bitrate))
    }

    /// Change the quantiser from the next frame on, without a keyframe. It can be
    /// another one for every picture.
    ///
    /// Only for an encoder opened with [`Rate::Quantiser`].
    pub fn set_quantiser(&mut self, quantiser: u8) -> Res<()> {
        self.set_rate(Rate::Quantiser(quantiser)).map(|_| ())
    }

    fn set_rate(&mut self, rate: Rate) -> Res<bool> {
        self.alive()?;
        if std::mem::discriminant(&rate) != std::mem::discriminant(&self.rate) {
            return Err(Error::Failed(format!(
                "this encoder was opened for {}, and cannot change to {rate}; open another",
                self.rate
            )));
        }
        rate.check(self.codec)?;
        if self.late.is_some() {
            self.next_rate = Some(rate);
            return Ok(true); // as the next frame is in any case
        }
        if rate == self.rate {
            return Ok(false);
        }
        let result = self.engine.set_rate(rate);
        if result.is_ok() {
            self.rate = rate;
        }
        self.remember(result)
    }

    /// Which encoder this is, what it was given, and why not a better one.
    pub fn chosen(&self) -> Chosen {
        Chosen {
            engine: self.engine.name(),
            gpu: self.gpu.clone(),
            settings: self.engine.settings(),
            refused: self.refused.clone(),
        }
    }

    /// What does the work, for people.
    pub fn engine(&self) -> &'static str {
        self.engine.name()
    }

    fn alive(&self) -> Res<()> {
        match &self.lost {
            Some(why) => Err(Error::Lost(format!("this encoder was given up: {why}"))),
            None => Ok(()),
        }
    }

    fn remember<T>(&mut self, result: Res<T>) -> Res<T> {
        if let Err(Error::Lost(why)) = &result {
            self.lost = Some(why.clone());
        }
        result
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // A frame that comes now is one whose memory can be freed.
        if self.late.is_some() && self.lost.is_none() {
            let _ = self.engine.wait(self.wait.min(Duration::from_secs(1)));
        }
    }
}

const LOW_POWER: &str = "oneVPL, low power";
const ONEVPL: &str = "oneVPL";
const NVENC: &str = "NVENC";
const WINDOWS: &str = "Media Foundation";
const SOFTWARE: &str = "Media Foundation, on the CPU";

/// The encoders for a GPU, best first.
fn order(codec: Codec, vendor: u32, only: Option<Kind>) -> Vec<&'static str> {
    let makers: &[&'static str] = match vendor {
        INTEL => &[LOW_POWER, ONEVPL],
        NVIDIA => &[NVENC],
        _ => &[],
    };
    let kinds = [
        (Kind::Maker, makers),
        (Kind::Windows, &[WINDOWS]),
        (Kind::Software, &[SOFTWARE]),
    ];
    // Intel's AV1 encoder in Windows starts, and can write frames that nothing decodes.
    let wanted =
        |kind| only.is_none_or(|only| only == kind) && (codec != Codec::Av1 || kind == Kind::Maker);
    let left = kinds.into_iter().filter(|(kind, _)| wanted(*kind));
    left.flat_map(|(_, engines)| engines).copied().collect()
}

type Candidate<'a> = (&'static str, Box<dyn FnOnce() -> Res<Box<dyn Engine>> + 'a>);

/// Best first. The first that opens, and what the ones before it said.
fn first_to_open(candidates: Vec<Candidate>) -> Res<(Box<dyn Engine>, Vec<Refused>)> {
    let mut refused: Vec<Refused> = Vec::new();
    let mut hopeless = true;
    for (engine, open) in candidates {
        match open() {
            Ok(opened) => return Ok((opened, refused)),
            // Another encoder would be on the same device.
            Err(Error::Lost(why)) => return Err(Error::Lost(why)),
            Err(error) => {
                hopeless &= matches!(error, Error::Unsupported(_));
                refused.push(Refused {
                    engine,
                    why: error.message().to_owned(),
                });
            }
        }
    }
    let same = refused.windows(2).all(|pair| pair[0].why == pair[1].why);
    let why = match refused.first() {
        Some(first) if same => first.why.clone(),
        _ => refused
            .iter()
            .map(|r| format!("{}: {}", r.engine, r.why))
            .collect::<Vec<_>>()
            .join("; "),
    };
    Err(if hopeless {
        Error::Unsupported(why)
    } else {
        Error::Failed(why)
    })
}

/// An encoder whose driver has no way to stop waiting.
pub(crate) trait Blocking: 'static {
    fn name(&self) -> &'static str;
    fn encode(&mut self, keyframe: bool) -> Res<Coded>;
    /// Whether the next frame becomes a keyframe by it.
    fn set_rate(&mut self, rate: Rate) -> Res<bool>;
    fn settings(&self) -> Facts;
}

enum Order {
    Encode(bool),
    SetRate(Rate),
}

enum Answer {
    Coded(Res<Coded>),
    Rate(Res<bool>, Facts),
}

/// One on a thread of its own, which can be left waiting. The thread owns the encoder,
/// so nothing the GPU uses is freed before the driver comes back.
pub(crate) struct Threaded {
    name: &'static str,
    orders: Option<Sender<Order>>,
    answers: Receiver<Answer>,
    thread: Option<JoinHandle<()>>,
    settings: Facts,
    /// The thread has an order it has not answered.
    busy: bool,
}

impl Threaded {
    pub fn new<B: Blocking + Send>(encoder: B) -> Res<Self> {
        Self::open(move || Ok(encoder))
    }

    /// For an encoder that has to be made on the thread it is used on, too.
    pub fn open<B: Blocking>(open: impl FnOnce() -> Res<B> + Send + 'static) -> Res<Self> {
        let (orders, inbox) = channel();
        let (outbox, answers) = channel();
        let (opened, result) = channel();
        let thread = std::thread::Builder::new()
            .name("rapidshot-encoder".into())
            .spawn(move || {
                let mut encoder = match open() {
                    Ok(encoder) => encoder,
                    Err(error) => {
                        let _ = opened.send(Err(error));
                        return;
                    }
                };
                let _ = opened.send(Ok((encoder.name(), encoder.settings())));
                for order in inbox {
                    let answer = match order {
                        Order::Encode(keyframe) => Answer::Coded(encoder.encode(keyframe)),
                        Order::SetRate(rate) => {
                            let result = encoder.set_rate(rate);
                            Answer::Rate(result, encoder.settings())
                        }
                    };
                    if outbox.send(answer).is_err() {
                        break; // nobody waits any more
                    }
                }
            })
            .map_err(|e| Error::Failed(format!("no thread for the encoder: {e}")))?;
        let (name, settings) = match result.recv_timeout(HUNG) {
            Ok(Ok(opened)) => opened,
            Ok(Err(error)) => {
                let _ = thread.join(); // so that nothing of it is left for the next try
                return Err(error);
            }
            Err(_) => return Err(Error::Failed(format!("not open within {HUNG:?}"))),
        };
        Ok(Self {
            name,
            orders: Some(orders),
            answers,
            thread: Some(thread),
            settings,
            busy: false,
        })
    }

    fn order(&mut self, order: Order) -> Res<()> {
        let sent = self.orders.as_ref().is_some_and(|o| o.send(order).is_ok());
        self.busy = sent;
        sent.then_some(()).ok_or_else(Self::ended)
    }

    fn answer(&mut self, limit: Duration) -> Res<Option<Answer>> {
        match self.answers.recv_timeout(limit) {
            Ok(answer) => {
                self.busy = false;
                Ok(Some(answer))
            }
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => {
                self.busy = false;
                Err(Self::ended())
            }
        }
    }

    fn ended() -> Error {
        Error::Lost("the encoder's thread has ended".into())
    }
}

impl Engine for Threaded {
    fn name(&self) -> &'static str {
        self.name
    }

    fn submit(&mut self, keyframe: bool, _limit: Duration) -> Res<bool> {
        self.order(Order::Encode(keyframe)).map(|()| true)
    }

    fn wait(&mut self, limit: Duration) -> Res<Option<Coded>> {
        match self.answer(limit)? {
            Some(Answer::Coded(result)) => result.map(Some),
            Some(Answer::Rate(..)) => Err(Error::Lost("the encoder's answers are mixed up".into())),
            None => Ok(None),
        }
    }

    fn set_rate(&mut self, rate: Rate) -> Res<bool> {
        self.order(Order::SetRate(rate))?;
        match self.answer(HUNG)? {
            Some(Answer::Rate(result, settings)) => {
                self.settings = settings;
                result
            }
            _ => Err(Error::Lost(format!("no new rate within {HUNG:?}"))),
        }
    }

    fn settings(&self) -> Facts {
        self.settings.clone()
    }
}

impl Drop for Threaded {
    fn drop(&mut self) {
        self.orders = None; // which ends the thread once it is done
        if let (false, Some(thread)) = (self.busy, self.thread.take()) {
            let _ = thread.join();
        }
    }
}

/// The converter's NV12 texture, and the GPU it is on.
pub(crate) struct Picture<'a> {
    texture: &'a ID3D11Texture2D,
    pub adapter: IDXGIAdapter,
    pub vendor: u32,
    pub gpu: String,
    pub width: u32,
    pub height: u32,
}

impl<'a> Picture<'a> {
    fn of(texture: &'a ID3D11Texture2D) -> Res<Self> {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut desc) };
        if desc.Format != DXGI_FORMAT_NV12 {
            return Err(Error::Failed("the encoder reads an NV12 texture".into()));
        }
        if desc.MiscFlags & D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 as u32 == 0 {
            return Err(Error::Unsupported(
                "the NV12 texture cannot be shared, and the encoder reads it on a device of its \
                 own"
                .into(),
            ));
        }
        let adapter = d3d("the texture's adapter", unsafe {
            texture
                .GetDevice()
                .and_then(|device| device.cast::<IDXGIDevice>())
                .and_then(|device| device.GetAdapter())
        })?;
        let gpu = d3d("GetDesc", unsafe { adapter.GetDesc() })?;
        Ok(Self {
            texture,
            adapter,
            vendor: gpu.VendorId,
            gpu: String::from_utf16_lossy(&gpu.Description)
                .trim_end_matches('\0')
                .to_owned(),
            width: desc.Width,
            height: desc.Height,
        })
    }

    /// Another device on the same adapter, for any thread.
    pub fn new_device(&self) -> Res<ID3D11Device> {
        let mut device = None;
        let made = unsafe {
            D3D11CreateDevice(
                &self.adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                None,
            )
        };
        if made
            .as_ref()
            .is_err_and(|e| e.code() == DXGI_ERROR_UNSUPPORTED)
        {
            return Err(Error::Unsupported(format!(
                "the graphics driver of {} has no video support",
                self.gpu
            )));
        }
        d3d("D3D11CreateDevice", made)?;
        let device: ID3D11Device = device.expect("D3D11CreateDevice reported success");
        unsafe {
            let _ = d3d("ID3D11Multithread", device.cast::<ID3D11Multithread>())?
                .SetMultithreadProtected(true);
        }
        Ok(device)
    }

    /// The texture on another device of the same adapter.
    pub fn open_on(&self, device: &ID3D11Device) -> Res<ID3D11Texture2D> {
        d3d("sharing the NV12 texture", unsafe {
            self.texture
                .cast::<IDXGIResource1>()
                .and_then(|r| r.CreateSharedHandle(None, GENERIC_ALL.0, PCWSTR::null()))
                .and_then(|handle| {
                    let opened = device
                        .cast::<ID3D11Device1>()
                        .and_then(|device| device.OpenSharedResource1(handle));
                    let _ = CloseHandle(handle);
                    opened
                })
        })
    }
}

pub(crate) fn d3d<T>(what: &str, result: windows::core::Result<T>) -> Res<T> {
    result.map_err(|e| match e.code() {
        DXGI_ERROR_DEVICE_REMOVED
        | DXGI_ERROR_DEVICE_HUNG
        | DXGI_ERROR_DEVICE_RESET
        | DXGI_ERROR_DRIVER_INTERNAL_ERROR => Error::Lost(format!("{what}: {e}")),
        _ => Error::Failed(format!("{what}: {e}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    const SHORT: Duration = Duration::from_millis(20);

    /// What was asked of an encoder, and how long each frame takes it.
    #[derive(Default)]
    struct Script {
        keyframes: Vec<bool>,
        rates: Vec<Rate>,
        slow: Vec<Duration>,
        closed: bool,
    }

    struct Fake(Arc<Mutex<Script>>, u8);

    impl Blocking for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }

        fn encode(&mut self, keyframe: bool) -> Res<Coded> {
            let pause = {
                let mut script = self.0.lock().unwrap();
                script.keyframes.push(keyframe);
                script.slow.pop().unwrap_or_default()
            };
            std::thread::sleep(pause);
            self.1 += 1;
            Ok((vec![self.1], keyframe))
        }

        fn set_rate(&mut self, rate: Rate) -> Res<bool> {
            self.0.lock().unwrap().rates.push(rate);
            Ok(false)
        }

        fn settings(&self) -> Facts {
            let rate = self.0.lock().unwrap().rates.last().copied();
            vec![("rate", format!("{rate:?}"))]
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            self.0.lock().unwrap().closed = true;
        }
    }

    fn encoder(wait: Duration) -> (Encoder, Arc<Mutex<Script>>) {
        encoder_for(wait, Rate::Bitrate(9))
    }

    fn encoder_for(wait: Duration, rate: Rate) -> (Encoder, Arc<Mutex<Script>>) {
        let mut settings = Settings::new(Codec::H264, 60_000, rate);
        settings.wait = wait;
        let script = Arc::new(Mutex::new(Script::default()));
        let engine = Box::new(Threaded::new(Fake(script.clone(), 0)).unwrap());
        let encoder = Encoder::with(engine, "a GPU".into(), Vec::new(), settings);
        (encoder, script)
    }

    /// The first byte, the keyframe and the number of a packet.
    fn packet(output: Output) -> (u8, bool, u64) {
        match output {
            Output::Packet(p) => (p.bytes[0], p.keyframe, p.frame),
            Output::NotYet => panic!("not yet"),
            Output::TimedOut => panic!("timed out"),
        }
    }

    #[test]
    fn a_packet_belongs_to_its_picture() {
        let (mut encoder, script) = encoder(HUNG);
        assert_eq!(packet(encoder.encode(true).unwrap()), (1, true, 0));
        assert_eq!(packet(encoder.encode(false).unwrap()), (2, false, 1));
        drop(encoder);
        assert!(
            script.lock().unwrap().closed,
            "closing waits for the thread"
        );
    }

    #[test]
    fn a_late_packet_is_never_the_next_pictures() {
        let (mut encoder, script) = encoder(SHORT * 5);
        script.lock().unwrap().slow = vec![SHORT * 8];
        assert!(matches!(encoder.encode(false), Ok(Output::TimedOut)));
        // Picture 0's packet, 1, is thrown away, and 1's stands alone.
        assert_eq!(packet(encoder.encode(false).unwrap()), (2, true, 1));
        assert_eq!(packet(encoder.encode(false).unwrap()), (3, false, 2));
        assert_eq!(script.lock().unwrap().keyframes, [false, true, false]);
    }

    #[test]
    fn a_picture_is_not_started_while_another_is_being_encoded() {
        let (mut encoder, script) = encoder(SHORT);
        script.lock().unwrap().slow = vec![SHORT * 10];
        assert!(matches!(encoder.encode(false), Ok(Output::TimedOut)));
        let before = Instant::now();
        assert!(matches!(encoder.encode(false), Ok(Output::TimedOut)));
        assert!(before.elapsed() < SHORT * 5, "one limit for both waits");
        assert_eq!(script.lock().unwrap().keyframes.len(), 1);
    }

    #[test]
    fn a_new_bitrate_waits_for_the_late_picture() {
        let (mut encoder, script) = encoder(SHORT * 5);
        script.lock().unwrap().slow = vec![SHORT * 8];
        assert!(matches!(encoder.encode(false), Ok(Output::TimedOut)));
        assert!(encoder.set_bitrate(5).unwrap(), "a keyframe follows");
        assert!(script.lock().unwrap().rates.is_empty());
        packet(encoder.encode(false).unwrap());
        assert_eq!(script.lock().unwrap().rates, [Rate::Bitrate(5)]);
        assert!(!encoder.set_bitrate(6).unwrap());
        assert_eq!(encoder.chosen().settings[0].1, "Some(Bitrate(6))");
    }

    #[test]
    fn each_picture_can_have_its_quantiser() {
        let (mut encoder, script) = encoder_for(SHORT * 5, Rate::Quantiser(30));
        for quantiser in [30, 40, 40, 1, 51] {
            encoder.set_quantiser(quantiser).unwrap();
            packet(encoder.encode(false).unwrap());
        }
        let given = [40, 1, 51].map(Rate::Quantiser);
        assert_eq!(script.lock().unwrap().rates, given, "only when it changes");
        assert_eq!(script.lock().unwrap().keyframes, [false; 5]);

        for wrong in [0, 52, 255] {
            assert!(matches!(
                encoder.set_quantiser(wrong),
                Err(Error::Unsupported(_))
            ));
        }
        let error = encoder.set_bitrate(5).unwrap_err();
        assert!(
            error.message().contains("opened for quantiser 51"),
            "{error:?}"
        );
        packet(encoder.encode(false).unwrap());

        script.lock().unwrap().slow = vec![SHORT * 8];
        assert!(matches!(encoder.encode(false), Ok(Output::TimedOut)));
        encoder.set_quantiser(20).unwrap();
        encoder.set_quantiser(21).unwrap();
        packet(encoder.encode(false).unwrap());
        assert_eq!(script.lock().unwrap().rates[3..], [Rate::Quantiser(21)]);
        let (mut other, _) = encoder_for(HUNG, Rate::Bitrate(5));
        assert!(matches!(other.set_quantiser(30), Err(Error::Failed(_))));
    }

    #[test]
    fn a_buffer_holds_its_time_and_never_less_than_a_frame() {
        let mut settings = Settings::new(Codec::H264, 50_000, Rate::Bitrate(1));
        assert_eq!(settings.buffer_bits(8_000_000), None);
        settings.buffer = Some(Duration::from_millis(500));
        assert_eq!(settings.buffer_bits(8_000_000), Some(4_000_000));
        settings.buffer = Some(Duration::ZERO);
        assert_eq!(settings.buffer_bits(8_000_000), Some(160_000));
        assert_eq!(settings.preset, Preset::Fast);
        let by_quantiser = Settings::new(Codec::H264, 50_000, Rate::Quantiser(30));
        assert_eq!(by_quantiser.preset, Preset::Quality);
    }

    #[test]
    fn a_hung_encoder_is_left_behind_and_not_freed() {
        let (mut encoder, script) = encoder(SHORT);
        script.lock().unwrap().slow = vec![SHORT * 25];
        assert!(matches!(encoder.encode(false), Ok(Output::TimedOut)));
        // As if it had been in there for the whole time.
        encoder.late = Instant::now().checked_sub(HUNG);
        assert!(matches!(encoder.encode(false), Err(Error::Lost(_))));
        assert!(matches!(encoder.encode(false), Err(Error::Lost(_))));
        assert!(matches!(encoder.set_bitrate(5), Err(Error::Lost(_))));
        let before = Instant::now();
        drop(encoder);
        assert!(
            before.elapsed() < SHORT * 10,
            "closing does not wait for it"
        );
        assert!(!script.lock().unwrap().closed, "the thread still has it");
        std::thread::sleep(SHORT * 30);
        assert!(
            script.lock().unwrap().closed,
            "freed once the driver came back"
        );
    }

    #[test]
    fn windows_encoders_come_after_the_makers() {
        const AMD: u32 = 0x1002;
        let last = [WINDOWS, SOFTWARE];
        assert_eq!(
            order(Codec::H264, INTEL, None),
            [&[LOW_POWER, ONEVPL][..], &last].concat()
        );
        assert_eq!(
            order(Codec::H264, NVIDIA, None),
            [&[NVENC][..], &last].concat()
        );
        assert_eq!(order(Codec::H264, AMD, None), last);
        assert_eq!(order(Codec::H264, INTEL, Some(Kind::Windows)), [WINDOWS]);
        assert_eq!(order(Codec::H264, AMD, Some(Kind::Maker)), [""; 0]);
        // AV1 is never handed on to Windows.
        assert_eq!(order(Codec::Av1, INTEL, None), [LOW_POWER, ONEVPL]);
        assert_eq!(order(Codec::Av1, NVIDIA, None), [NVENC]);
        assert_eq!(order(Codec::Av1, AMD, None), [""; 0]);
        assert_eq!(order(Codec::Av1, INTEL, Some(Kind::Windows)), [""; 0]);
    }

    #[test]
    fn it_says_why_not_a_better_one() {
        type Opened = Res<Box<dyn Engine>>;
        let no = |why: &str| -> Opened { Err(Error::Unsupported(why.into())) };
        let yes = || -> Opened { Ok(Box::new(Threaded::new(Fake(Default::default(), 0))?)) };
        let (opened, refused) = first_to_open(vec![
            ("best", Box::new(|| no("too old"))),
            ("good", Box::new(yes)),
            ("last", Box::new(|| panic!("not needed"))),
        ])
        .ok()
        .unwrap();
        assert_eq!(
            (opened.name(), refused[0].engine, &*refused[0].why),
            ("fake", "best", "too old")
        );

        let error = |candidates| first_to_open(candidates).err().unwrap();
        let both = error(vec![
            ("a", Box::new(|| no("x"))),
            ("b", Box::new(|| no("y"))),
        ]);
        assert!(matches!(&both, Error::Unsupported(m) if m == "a: x; b: y"));
        let same = error(vec![
            ("a", Box::new(|| no("x"))),
            ("b", Box::new(|| no("x"))),
        ]);
        assert_eq!(same.message(), "x");
        let busy = || -> Opened { Err(Error::Failed("busy".into())) };
        let passing = error(vec![("a", Box::new(|| no("x"))), ("b", Box::new(busy))]);
        assert!(
            matches!(passing, Error::Failed(_)),
            "it may work another time"
        );
        let gone = || -> Opened { Err(Error::Lost("gone".into())) };
        let lost = error(vec![
            ("a", Box::new(gone)),
            ("b", Box::new(|| panic!("same device"))),
        ]);
        assert!(matches!(lost, Error::Lost(_)));
    }

    /// On GitHub every GPU is like this: such a PC has no encoder, which is no failure.
    #[test]
    fn a_driver_without_video_support_is_unsupported() {
        use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_WARP;
        use windows::Win32::Graphics::Direct3D11::*;
        let mut device = None;
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_WARP,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                None,
            )
        }
        .unwrap();
        let desc = D3D11_TEXTURE2D_DESC {
            Width: 64,
            Height: 64,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_NV12,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0)
                as u32,
            ..Default::default()
        };
        let mut texture = None;
        unsafe {
            device
                .unwrap()
                .CreateTexture2D(&desc, None, Some(&mut texture))
        }
        .unwrap();
        let texture = texture.unwrap();
        match Picture::of(&texture).unwrap().new_device() {
            Err(Error::Unsupported(why)) => assert!(why.ends_with("has no video support"), "{why}"),
            Err(other) => panic!("{}", other.message()),
            Ok(_) => eprintln!("skipped: this software driver does video"),
        }
    }
}
