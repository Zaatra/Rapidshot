//! Controlled desktop input. No Tk, GDI drawing, or exclusive display mode.
//! argv: width height fps workload present-log [scene canvas-w canvas-h dx dy].
//! workload: `static` (only the frame ID changes), `scroll` or `motion`. Three more
//! are for change gates, where the ID changes every 12th frame: in between, `repeat`
//! presents the same picture again, `beside` changes only the right quarter, and
//! `sparse` presents nothing.
//! stdin: a line naming a workload switches to it
//! in place and prints `{"event":"workload","name":...}`; EOF, or any other
//! line, ends ownership -- which is all an older harness ever sends.
//!
//! Switching exists because replacing the process was the failure: on an Intel
//! desktop about 15% of sources launched after an earlier one presented three
//! frames and then had every flip held for 2 s, visible and uncloaked, never
//! recovering. First launches never did. One source for the whole run, switched
//! over stdin, stalled 0 times in 30 switches.
//!
//! Without the optional scene arguments this behaves exactly as it always has:
//! a procedural pattern under the frame-ID marker, which is what the pixel-age
//! clock needs and contains nothing a detector recognises. With them it pans
//! over a pre-rendered canvas of objects YOLO11n actually detects, generated
//! and *verified against the model* by benchmarks/scenes.py.
//!
//! The scene arrives as raw BGRA plus its dimensions on the command line rather
//! than as a file this binary has to parse. There is no JSON reader in this
//! crate, and adding one for four integers would be a dependency and a failure
//! mode for nothing.
use std::io::{BufRead, Write};
use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Arc,
};
use std::time::{Duration, Instant};
use windows::core::{w, Interface, BOOL, PCSTR};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D::Fxc::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Performance::*;
use windows::Win32::UI::HiDpi::*;
use windows::Win32::UI::WindowsAndMessaging::*;

const SHADER: &str = r#"
cbuffer Params : register(b0) {
    uint frame; uint mode; uint width; uint height;
    uint canvasW; uint canvasH; uint stepX; uint stepY;
};
Texture2D<float4> sceneTex : register(t0);
float4 VS(uint id: SV_VertexID): SV_Position {
    float2 p = float2((id << 1) & 2, id & 2);
    return float4(p * float2(2,-2) + float2(-1,1), 0, 1);
}
float4 PS(float4 p: SV_Position): SV_Target {
    uint x = (uint)p.x, y = (uint)p.y;
    if (y < 16 && x < 384) {
        uint k = x / 8;
        uint check = (frame ^ (frame >> 8) ^ (frame >> 16) ^ (frame >> 24) ^ 167) & 255;
        uint bit = k < 8 ? (167 >> k) & 1 : (k < 40 ? (frame >> (k-8)) & 1 : (check >> (k-40)) & 1);
        return float4(bit,bit,bit,1);
    }
    // Load, not Sample: an exact texel with no filtering, so what is presented
    // is byte-identical to the window benchmarks/scenes.py put through the
    // detector when it verified this scene. A bilinear sampler would present
    // something slightly different from the thing that was checked.
    if (canvasW != 0) {
        uint sx = (x + stepX * frame) % canvasW;
        uint sy = (y + stepY * frame) % canvasH;
        return sceneTex.Load(int3(sx, sy, 0));
    }
    if (mode == 2) {
        return float4(((x+frame*7)%256)/255.0, ((y+frame*11)%256)/255.0, ((x/7+y/5+frame*13)%256)/255.0, 1);
    }
    if (mode == 4 && x >= width - width / 4) {
        return float4(((x+stepX*7)%256)/255.0, ((y+stepX*11)%256)/255.0, 0.5, 1);
    }
    uint row = (y + (mode == 1 ? frame*3 : 0)) % 200;
    bool text = row > 22 && row < 34 && x > 60 && (x % 640) < 510;
    bool panel = (x / 320) % 2 == 0;
    return text ? float4(.65,.70,.75,1) : (panel ? float4(.08,.10,.14,1) : float4(.12,.14,.18,1));
}
"#;

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if msg == WM_CLOSE || (msg == WM_KEYDOWN && wp.0 == 27) {
        PostQuitMessage(0);
        return LRESULT(0);
    }
    DefWindowProcW(hwnd, msg, wp, lp)
}

unsafe fn compile(entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut code = None;
    let mut errors = None;
    let result = D3DCompile(
        SHADER.as_ptr().cast(),
        SHADER.len(),
        None,
        None,
        None,
        entry,
        target,
        D3DCOMPILE_OPTIMIZATION_LEVEL3,
        0,
        &mut code,
        Some(&mut errors),
    );
    if let Some(errors) = errors {
        eprintln!(
            "{}",
            String::from_utf8_lossy(std::slice::from_raw_parts(
                errors.GetBufferPointer().cast(),
                errors.GetBufferSize()
            ))
        );
    }
    result?;
    Ok(code.unwrap())
}

unsafe fn qpc() -> windows::core::Result<i64> {
    let mut value = 0;
    QueryPerformanceCounter(&mut value)?;
    Ok(value)
}

unsafe fn run() -> Result<(), Box<dyn std::error::Error>> {
    // Not fatal. This returns E_ACCESSDENIED when the process already has a DPI
    // awareness context, which is a benign "nothing to do" -- and which of the
    // two happens depends on how the process was launched, not on anything this
    // program controls. Treating it as fatal made the source die instantly under
    // subprocess launch while working from a shell, with a bare "Access is
    // denied" that named neither the call nor the reason.
    //
    // Awareness matters here only so the window is not silently scaled, which
    // would corrupt the encoded frame IDs the benchmark decodes. If it was
    // already set, that requirement is already met; if it was set to something
    // unscaled-hostile, the readiness check downstream fails loudly on a size
    // mismatch rather than reporting wrong latencies.
    if let Err(error) = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) {
        eprintln!("note: DPI awareness already set ({error}); continuing");
    }
    let args: Vec<String> = std::env::args().collect();
    // Six arguments, or eleven with a scene -- argv[0] plus five, or plus ten.
    // Anything between is a scene specified in part, which would present a
    // texture at the wrong dimensions and read as a corrupted capture rather
    // than as a usage error.
    if args.len() != 6 && args.len() != 11 {
        return Err(
            "expected width height fps workload present-log [scene canvas-w canvas-h dx dy]".into(),
        );
    }
    let width: u32 = args[1].parse()?;
    let height: u32 = args[2].parse()?;
    let fps: f64 = args[3].parse()?;
    let mode = Arc::new(AtomicU32::new(
        workload_mode(args[4].as_str()).ok_or("invalid workload")?,
    ));
    if width < 384 || height < 16 || !fps.is_finite() || !(1.0..=240.0).contains(&fps) {
        return Err("invalid dimensions or fps outside 1..240".into());
    }
    let mut frequency = 0;
    QueryPerformanceFrequency(&mut frequency)?;
    let mut log = std::fs::File::create(&args[5])?;
    // Optional scene. All five arguments or none: a half-specified scene would
    // present a texture at the wrong dimensions, which looks like a corrupted
    // capture rather than a usage error.
    let scene = if args.len() == 11 {
        // args[5] is the present log; the scene starts at args[6].
        let canvas_w: u32 = args[7].parse()?;
        let canvas_h: u32 = args[8].parse()?;
        let step_x: u32 = args[9].parse()?;
        let step_y: u32 = args[10].parse()?;
        let bytes = std::fs::read(&args[6])?;
        let expected = canvas_w as usize * canvas_h as usize * 4;
        if bytes.len() != expected {
            return Err(format!(
                "scene {} is {} bytes, expected {} for {}x{} BGRA",
                args[6],
                bytes.len(),
                expected,
                canvas_w,
                canvas_h
            )
            .into());
        }
        eprintln!("step: scene loaded {canvas_w}x{canvas_h} step {step_x},{step_y}");
        Some((bytes, canvas_w, canvas_h, step_x, step_y))
    } else {
        None
    };

    let stopped = Arc::new(AtomicBool::new(false));
    let parent_stopped = stopped.clone();
    let parent_mode = mode.clone();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut line = String::new();
        loop {
            line.clear();
            let read = stdin.lock().read_line(&mut line);
            let name = line.trim();
            match (read, workload_mode(name)) {
                (Ok(n), Some(next)) if n > 0 => {
                    parent_mode.store(next, Ordering::SeqCst);
                    println!("{{\"event\":\"workload\",\"name\":\"{name}\"}}");
                    let _ = std::io::stdout().flush();
                }
                _ => break,
            }
        }
        parent_stopped.store(true, Ordering::SeqCst);
    });
    let class = WNDCLASSW {
        lpfnWndProc: Some(wndproc),
        lpszClassName: w!("RapidshotLatency"),
        ..Default::default()
    };
    eprintln!("step: RegisterClassW");
    if RegisterClassW(&class) == 0 {
        return Err(windows::core::Error::from_thread().into());
    }
    eprintln!("step: CreateWindowExW");
    let hwnd = CreateWindowExW(
        WS_EX_TOPMOST,
        w!("RapidshotLatency"),
        w!("Rapidshot latency source - Esc stops"),
        WS_POPUP,
        0,
        0,
        width as i32,
        height as i32,
        None,
        None,
        None,
        None,
    )?;
    eprintln!("step: window created");
    // Window destruction also happens on every error after this point.
    struct Window(HWND);
    impl Drop for Window {
        fn drop(&mut self) {
            unsafe {
                let _ = DestroyWindow(self.0);
            }
        }
    }
    let _window = Window(hwnd);
    let desc = DXGI_SWAP_CHAIN_DESC {
        BufferDesc: DXGI_MODE_DESC {
            Width: width,
            Height: height,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            ..Default::default()
        },
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: 2,
        OutputWindow: hwnd,
        Windowed: BOOL(1),
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        ..Default::default()
    };
    let (mut swap, mut device, mut context) = (None, None, None);
    // Step markers: a bare HRESULT from this sequence names no call, and on a
    // hybrid laptop several of these can fail for reasons that look identical.
    eprintln!("step: D3D11CreateDeviceAndSwapChain");
    D3D11CreateDeviceAndSwapChain(
        None,
        D3D_DRIVER_TYPE_HARDWARE,
        HMODULE::default(),
        D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        Some(&[D3D_FEATURE_LEVEL_11_0]),
        D3D11_SDK_VERSION,
        Some(&desc),
        Some(&mut swap),
        Some(&mut device),
        None,
        Some(&mut context),
    )?;
    eprintln!("step: device created");
    let (swap, device, context) = (swap.unwrap(), device.unwrap(), context.unwrap());
    // One frame queued ahead, not the default three. Pixel age is timed from
    // just before Present(), so frames already queued behind it add whole
    // refreshes to every path at once -- and how many are queued varied by
    // launch: pass-to-pass steps of ~10-30 ms on all paths together.
    device.cast::<IDXGIDevice1>()?.SetMaximumFrameLatency(1)?;
    let back: ID3D11Texture2D = swap.GetBuffer(0)?;
    let mut rtv = None;
    device.CreateRenderTargetView(&back, None, Some(&mut rtv))?;
    let vs = compile(
        PCSTR(c"VS".as_ptr().cast()),
        PCSTR(c"vs_5_0".as_ptr().cast()),
    )?;
    let ps = compile(
        PCSTR(c"PS".as_ptr().cast()),
        PCSTR(c"ps_5_0".as_ptr().cast()),
    )?;
    let (mut vertex, mut pixel, mut buffer) = (None, None, None);
    device.CreateVertexShader(
        std::slice::from_raw_parts(vs.GetBufferPointer().cast(), vs.GetBufferSize()),
        None,
        Some(&mut vertex),
    )?;
    device.CreatePixelShader(
        std::slice::from_raw_parts(ps.GetBufferPointer().cast(), ps.GetBufferSize()),
        None,
        Some(&mut pixel),
    )?;
    device.CreateBuffer(
        &D3D11_BUFFER_DESC {
            // Eight uints now: the scene's canvas size and pan step ride along
            // with the frame and mode. Still one 16-byte-aligned block.
            ByteWidth: 32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            ..Default::default()
        },
        None,
        Some(&mut buffer),
    )?;
    let buffer = buffer.unwrap();
    // The scene texture, if there is one. Immutable: it is uploaded once and
    // never touched again, so the driver is free to place it wherever it likes.
    let mut scene_view: Option<ID3D11ShaderResourceView> = None;
    if let Some((bytes, canvas_w, canvas_h, _, _)) = scene.as_ref() {
        let texture_desc = D3D11_TEXTURE2D_DESC {
            Width: *canvas_w,
            Height: *canvas_h,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_IMMUTABLE,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            ..Default::default()
        };
        let initial = D3D11_SUBRESOURCE_DATA {
            pSysMem: bytes.as_ptr().cast(),
            SysMemPitch: canvas_w * 4,
            SysMemSlicePitch: 0,
        };
        let mut texture = None;
        device.CreateTexture2D(&texture_desc, Some(&initial), Some(&mut texture))?;
        let texture = texture.ok_or("CreateTexture2D returned nothing")?;
        let mut view = None;
        device.CreateShaderResourceView(&texture, None, Some(&mut view))?;
        scene_view = view;
        eprintln!("step: scene texture created");
    }
    context.PSSetShaderResources(0, Some(&[scene_view.clone()]));
    context.VSSetShader(vertex.as_ref(), None);
    context.PSSetShader(pixel.as_ref(), None);
    context.PSSetConstantBuffers(0, Some(&[Some(buffer.clone())]));
    context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context.RSSetViewports(Some(&[D3D11_VIEWPORT {
        Width: width as f32,
        Height: height as f32,
        MaxDepth: 1.,
        ..Default::default()
    }]));
    let _ = ShowWindow(hwnd, SW_SHOW);
    let start = Instant::now();
    let mut report = start;
    let mut count = 0;
    let mut id: u32 = 0;
    let mut tick: u32 = 0;
    loop {
        let mut message = MSG::default();
        while PeekMessageW(&mut message, None, 0, 0, PM_REMOVE).as_bool() {
            if message.message == WM_QUIT {
                stopped.store(true, Ordering::SeqCst);
            }
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        if stopped.load(Ordering::SeqCst) || start.elapsed().as_secs() > 3600 {
            break;
        }
        tick = tick.checked_add(1).ok_or("frame ID exhausted")?;
        let workload = mode.load(Ordering::SeqCst);
        let another = workload < REPEAT || tick.is_multiple_of(HELD_FOR);
        if another {
            id += 1;
        }
        // canvasW of zero is what tells the shader there is no scene, so the
        // procedural path below it is reached exactly as before.
        let (canvas_w, canvas_h, step_x, step_y) = match scene.as_ref() {
            Some((_, w, h, dx, dy)) => (*w, *h, *dx, *dy),
            None => (0, 0, tick, 0),
        };
        context.UpdateSubresource(
            &buffer,
            0,
            None,
            [
                id, workload, width, height, canvas_w, canvas_h, step_x, step_y,
            ]
            .as_ptr()
            .cast(),
            0,
            0,
        );
        if another || workload != SPARSE {
            context.OMSetRenderTargets(Some(&[rtv.clone()]), None);
            context.Draw(3, 0);
            let before = qpc()?;
            let status = swap.Present(1, DXGI_PRESENT(0));
            let after = qpc()?;
            if status != windows::core::HRESULT(0) {
                return Err(format!("Present not visible/successful: {status:?}").into());
            }
            if another {
                writeln!(
                    log,
                    "{{\"event\":\"present\",\"id\":{id},\"qpc_before\":{before},\"qpc_after\":{after}}}"
                )?;
            }
        }
        if tick == 1 {
            log.sync_data()?;
            println!("{{\"event\":\"ready\",\"qpc_frequency\":{frequency},\"width\":{width},\"height\":{height}}}");
        }
        count += 1;
        if report.elapsed().as_secs_f64() >= 2. {
            println!(
                "{{\"event\":\"rate\",\"updates_per_second\":{}}}",
                count as f64 / report.elapsed().as_secs_f64()
            );
            std::io::stdout().flush()?;
            log.sync_data()?;
            count = 0;
            report = Instant::now();
        }
        // Present(1) prevents an uncapped redraw loop. This adds requested pacing.
        let target = start + Duration::from_secs_f64(tick as f64 / fps);
        if let Some(delay) = target.checked_duration_since(Instant::now()) {
            std::thread::sleep(delay);
        }
    }
    log.sync_data()?;
    Ok(())
}

const REPEAT: u32 = 3;
const SPARSE: u32 = 5;
/// How many frames these workloads show one frame ID.
const HELD_FOR: u32 = 12;

/// The shader's mode number for a workload name.
fn workload_mode(name: &str) -> Option<u32> {
    match name {
        "static" => Some(0),
        "scroll" => Some(1),
        "motion" => Some(2),
        "repeat" => Some(REPEAT),
        "beside" => Some(4),
        "sparse" => Some(SPARSE),
        _ => None,
    }
}

fn main() {
    if let Err(error) = unsafe { run() } {
        eprintln!("latency source: {error}");
        std::process::exit(1);
    }
}
