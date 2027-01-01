//! What a display shows now, changed or not.
//!
//! Desktop Duplication and Windows Graphics Capture hand over a frame when something is
//! drawn. A screen where nothing moves may give none for minutes: a lock screen, a slide,
//! a sign on a wall. This asks GDI, which copies what is there.
//!
//! It is slower than a frame of theirs, since the picture goes through system memory. It is
//! always 8-bit SDR and upright on a rotated display. The mouse pointer is in it only if
//! asked for. Windows left out of captures are left out of this too.
//!
//! It fails where Windows would hand over a black or an old picture without a word: from
//! another desktop than the one with the input, with the display asleep, or outside the
//! displays. The desktop is the calling thread's: see
//! [`attach_thread_to_input_desktop`](crate::desktop::attach_thread_to_input_desktop).
use std::ffi::c_void;

use windows::core::{Error, Owned, PCWSTR};
use windows::Win32::Foundation::{E_ACCESSDENIED, E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::UI::WindowsAndMessaging::{
    DrawIconEx, GetCursorInfo, GetIconInfo, GetSystemMetrics, CURSORINFO, CURSOR_SHOWING,
    DI_NORMAL, HICON, ICONINFO, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN,
};

use crate::desktop;
use crate::duplicator::PerMonitorDpiForThisThread;
use crate::video_processor::wait_for_device;

type Res<T> = windows::core::Result<T>;

/// A rectangle of the desktop, in physical pixels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Area {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
}

/// Where the display GDI calls `name` (`\\.\DISPLAY1`) is now, whatever DXGI said when it
/// was asked. The size is that of the upright picture.
pub fn display_area(name: &str) -> Res<Area> {
    let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
    let mut mode = DEVMODEW {
        dmSize: std::mem::size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    let there =
        unsafe { EnumDisplaySettingsW(PCWSTR(wide.as_ptr()), ENUM_CURRENT_SETTINGS, &mut mode) };
    if !there.as_bool() || mode.dmPelsWidth == 0 {
        return Err(Error::new(E_FAIL, format!("there is no display {name}")));
    }
    let at = unsafe { mode.Anonymous1.Anonymous2.dmPosition };
    Ok(Area {
        left: at.x,
        top: at.y,
        width: mode.dmPelsWidth,
        height: mode.dmPelsHeight,
    })
}

/// The area as BGRA, row after row from the top, opaque. With the mouse pointer if `pointer`.
pub fn pixels(area: Area, pointer: bool) -> Res<Vec<u8>> {
    copied(area, pointer, <[u8]>::to_vec)
}

/// A texture for [`update`], of the kind that Desktop Duplication hands over: another
/// device on the GPU can read it.
pub fn texture(device: &ID3D11Device, width: u32, height: u32) -> Res<ID3D11Texture2D> {
    shareable(device, width, height, DXGI_FORMAT_B8G8R8A8_UNORM)
}

pub(crate) fn shareable(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
) -> Res<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32,
    };
    let mut texture = None;
    unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
    texture.ok_or_else(|| Error::new(E_FAIL, "CreateTexture2D gave nothing"))
}

/// Put what is now on the desktop, from `left` and `top`, into a [`texture`]. An error
/// leaves it as it was. With the mouse pointer if `pointer`. Uses the device's context, so
/// call it on the thread that does.
pub fn update(texture: &ID3D11Texture2D, left: i32, top: i32, pointer: bool) -> Res<()> {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { texture.GetDesc(&mut desc) };
    let area = Area {
        left,
        top,
        width: desc.Width,
        height: desc.Height,
    };
    copied(area, pointer, |pixels| unsafe {
        let device = texture.GetDevice()?;
        device.GetDeviceRemovedReason()?;
        let context = device.GetImmediateContext()?;
        context.UpdateSubresource(texture, 0, None, pixels.as_ptr().cast(), area.width * 4, 0);
        // Neither another device nor the video processor of this one waits for it: a new
        // texture was still black in the first picture.
        wait_for_device(&device, &context)
    })?
}

fn copied<T>(area: Area, pointer: bool, take: impl FnOnce(&[u8]) -> T) -> Res<T> {
    if let Some(switch) = desktop::desktop_switch() {
        return Err(Error::new(
            E_ACCESSDENIED,
            format!("the screen cannot be copied from here: {switch}"),
        ));
    }
    if desktop::display_off() == Some(true) {
        return Err(Error::new(
            E_ACCESSDENIED,
            "the display is asleep, so there is no picture of now",
        ));
    }
    // GDI gives an unaware thread scaled coordinates, and a blurred picture.
    let _dpi = PerMonitorDpiForThisThread::enter();
    let inside = |from: i32, length: u32, start, whole| {
        let (from, start) = (from as i64, unsafe { GetSystemMetrics(start) } as i64);
        let end = start + unsafe { GetSystemMetrics(whole) } as i64;
        length > 0 && start <= from && from + length as i64 <= end
    };
    if !inside(area.left, area.width, SM_XVIRTUALSCREEN, SM_CXVIRTUALSCREEN)
        || !inside(area.top, area.height, SM_YVIRTUALSCREEN, SM_CYVIRTUALSCREEN)
    {
        return Err(Error::new(
            E_INVALIDARG,
            format!("{area:?} is not inside the desktop"),
        ));
    }
    let failed = |what: &str| Error::new(E_FAIL, format!("{what} failed"));
    let (width, height) = (area.width as i32, area.height as i32);
    unsafe {
        let screen = ScreenDc(GetDC(None));
        if screen.0.is_invalid() {
            return Err(failed("GetDC"));
        }
        let memory = MemoryDc(CreateCompatibleDC(Some(screen.0)));
        if memory.0.is_invalid() {
            return Err(failed("CreateCompatibleDC"));
        }
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height, // rows from the top
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut c_void = std::ptr::null_mut();
        let bitmap = Owned::new(CreateDIBSection(
            Some(memory.0),
            &info,
            DIB_RGB_COLORS,
            &mut bits,
            None,
            0,
        )?);
        let before = SelectObject(memory.0, (*bitmap).into());
        let copied = BitBlt(
            memory.0,
            0,
            0,
            width,
            height,
            Some(screen.0),
            area.left,
            area.top,
            SRCCOPY,
        );
        let drawn = match pointer && copied.is_ok() {
            true => draw_pointer(memory.0, area),
            false => Ok(()),
        };
        // GDI may put work off until something needs it.
        let done = GdiFlush();
        SelectObject(memory.0, before);
        copied?;
        drawn?;
        if !done.as_bool() || bits.is_null() {
            return Err(failed("BitBlt"));
        }
        let length = area.width as usize * area.height as usize * 4;
        let pixels = std::slice::from_raw_parts_mut(bits.cast::<u8>(), length);
        // GDI leaves the alpha at 0.
        for alpha in pixels.iter_mut().skip(3).step_by(4) {
            *alpha = 255;
        }
        Ok(take(pixels))
    }
}

/// As it is on the screen now, on a picture of `area`.
unsafe fn draw_pointer(picture: HDC, area: Area) -> Res<()> {
    let attempt = || -> Res<()> {
        let mut now = CURSORINFO {
            cbSize: std::mem::size_of::<CURSORINFO>() as u32,
            ..Default::default()
        };
        GetCursorInfo(&mut now)?;
        // Hidden by a program, or by Windows while a finger is used.
        if now.flags != CURSOR_SHOWING || now.hCursor.is_invalid() {
            return Ok(());
        }
        let icon = HICON(now.hCursor.0);
        let mut about = ICONINFO::default();
        GetIconInfo(icon, &mut about)?;
        for bitmap in [about.hbmMask, about.hbmColor] {
            if !bitmap.is_invalid() {
                let _ = DeleteObject(bitmap.into());
            }
        }
        let x = now.ptScreenPos.x - area.left - about.xHotspot as i32;
        let y = now.ptScreenPos.y - area.top - about.yHotspot as i32;
        DrawIconEx(picture, x, y, icon, 0, 0, 0, None, DI_NORMAL)
    };
    // The program that owns it can replace it between two of these questions.
    attempt().or_else(|_| attempt()).or_else(|_| attempt())
}

struct ScreenDc(HDC);

impl Drop for ScreenDc {
    fn drop(&mut self) {
        unsafe { ReleaseDC(None, self.0) };
    }
}

struct MemoryDc(HDC);

impl Drop for MemoryDc {
    fn drop(&mut self) {
        let _ = unsafe { DeleteDC(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn primary() -> Option<Area> {
        let area = unsafe {
            let mut device = DISPLAY_DEVICEW {
                cb: std::mem::size_of::<DISPLAY_DEVICEW>() as u32,
                ..Default::default()
            };
            (0..16).find_map(|i| {
                let found = EnumDisplayDevicesW(None, i, &mut device, 0).as_bool();
                let name = String::from_utf16_lossy(&device.DeviceName);
                let area = display_area(name.trim_end_matches('\0')).ok()?;
                (found && (area.left, area.top) == (0, 0)).then_some(area)
            })
        };
        // A locked PC or a CI runner has nothing to copy.
        area.filter(|&area| match pixels(area, false) {
            Ok(_) => true,
            Err(why) => {
                eprintln!("skipped: {why}");
                false
            }
        })
    }

    #[test]
    fn the_whole_display_is_there_and_opaque() {
        let Some(area) = primary() else { return };
        let picture = pixels(area, true).unwrap();
        assert_eq!(picture.len(), (area.width * area.height * 4) as usize);
        assert!(picture.iter().skip(3).step_by(4).all(|&alpha| alpha == 255));
        let mut colours = (0..picture.len()).filter(|i| i % 4 != 3);
        assert!(colours.any(|i| picture[i] != 0), "all of it is black");
    }

    #[test]
    fn outside_the_desktop_is_an_error_and_not_black() {
        let Some(area) = primary() else { return };
        for wrong in [
            Area {
                left: 1 << 20,
                ..area
            },
            Area {
                top: -(1 << 20),
                ..area
            },
            Area { width: 0, ..area },
            Area {
                height: 1 << 20,
                ..area
            },
        ] {
            let error = pixels(wrong, false).unwrap_err();
            assert!(error.message().contains("not inside"), "{error}");
        }
    }

    #[test]
    fn a_display_that_is_not_there_is_an_error() {
        let error = display_area(r"\\.\DISPLAY99").unwrap_err();
        assert!(error.message().contains("DISPLAY99"), "{error}");
    }
}
