//! Whether this thread can see the desktop it is trying to capture.
//!
//! The Rust half of `rapidshot/util/desktop.py`, with the same messages.
//! `DuplicateOutput` reports both "protected content is on screen" and "you are
//! not on the input desktop" as a bare `E_ACCESSDENIED`; this is what tells the
//! two apart, so a locked workstation is not reported as a DRM player window.
//! A refusal can also come while this thread *is* on the input desktop, with
//! the session locked or the display asleep, so those are asked about too.
//!
//! It also follows the input desktop (`attach_thread_to_input_desktop`), which
//! is how a SYSTEM process in the user's session captures the lock screen, the
//! sign-in box, a UAC prompt and Ctrl+Alt+Del: all of them are the secure
//! desktop (`Winlogon`), and only SYSTEM may open it.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use windows::core::PWSTR;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Power::{
    PowerSettingRegisterNotification, PowerSettingUnregisterNotification,
    DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS, HPOWERNOTIFY, POWERBROADCAST_SETTING,
};
use windows::Win32::System::RemoteDesktop::{
    WTSFreeMemory, WTSQuerySessionInformationW, WTSSessionInfoEx, WTSINFOEXW, WTS_CURRENT_SESSION,
    WTS_SESSIONSTATE_LOCK, WTS_SESSIONSTATE_UNLOCK,
};
use windows::Win32::System::StationsAndDesktops::{
    CloseDesktop, GetThreadDesktop, GetUserObjectInformationW, OpenInputDesktop, SetThreadDesktop,
    DESKTOP_ACCESS_FLAGS, DESKTOP_CONTROL_FLAGS, HDESK, UOI_NAME,
};
use windows::Win32::System::SystemServices::GUID_CONSOLE_DISPLAY_STATE;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::WindowsAndMessaging::DEVICE_NOTIFY_CALLBACK;

const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_ALL: u32 = 0x1000_0000;

/// What the thread is attached to and what is receiving input.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DesktopState {
    pub thread_desktop: Option<String>,
    pub input_desktop: Option<String>,
    /// `Some(true)` only on a confirmed match; `None` when either name could
    /// not be read. A diagnostic that guesses is worse than one that abstains.
    pub is_input_desktop: Option<bool>,
    /// One line saying why capture cannot work from here, when it cannot.
    pub blocked_reason: Option<String>,
}

fn desktop_name(handle: HDESK) -> Option<String> {
    if handle.is_invalid() {
        return None;
    }
    let object = HANDLE(handle.0);
    let mut needed = 0u32;
    // The first call fails by design and reports the size it needs.
    let _ = unsafe { GetUserObjectInformationW(object, UOI_NAME, None, 0, Some(&mut needed)) };
    if needed == 0 {
        return None;
    }
    let mut buffer = vec![0u16; (needed as usize).div_ceil(2)];
    unsafe {
        GetUserObjectInformationW(
            object,
            UOI_NAME,
            Some(buffer.as_mut_ptr().cast()),
            needed,
            Some(&mut needed),
        )
    }
    .ok()?;
    let end = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..end]))
}

/// Whether this process's session is locked; `None` when Windows does not say.
fn session_locked() -> Option<bool> {
    let mut info = PWSTR::null();
    let mut size = 0u32;
    unsafe {
        WTSQuerySessionInformationW(
            None,
            WTS_CURRENT_SESSION,
            WTSSessionInfoEx,
            &mut info,
            &mut size,
        )
    }
    .ok()?;
    let flags = (size as usize >= std::mem::size_of::<WTSINFOEXW>()).then(|| unsafe {
        let info = info.0.cast::<WTSINFOEXW>().read_unaligned();
        info.Data.WTSInfoExLevel1.SessionFlags as u32
    });
    unsafe { WTSFreeMemory(info.0.cast()) };
    match flags? {
        WTS_SESSIONSTATE_LOCK => Some(true),
        WTS_SESSIONSTATE_UNLOCK => Some(false),
        _ => None,
    }
}

/// The display states Windows has delivered. Never freed, so a callback that is
/// late cannot find it gone.
static DISPLAY_STATE: Mutex<Option<u32>> = Mutex::new(None);
static DISPLAY_STATE_ARRIVED: Condvar = Condvar::new();

unsafe extern "system" fn display_state_received(
    _context: *const c_void,
    _kind: u32,
    setting: *const c_void,
) -> u32 {
    if !setting.is_null() {
        let state = unsafe {
            let data = &raw const (*setting.cast::<POWERBROADCAST_SETTING>()).Data;
            data.cast::<u32>().read_unaligned()
        };
        if let Ok(mut latest) = DISPLAY_STATE.lock() {
            *latest = Some(state);
            DISPLAY_STATE_ARRIVED.notify_all();
        }
    }
    0
}

/// Whether the display is asleep; `None` when Windows does not say. No call
/// returns it, but subscribing delivers the current value at once, on another
/// thread.
pub(crate) fn display_off() -> Option<bool> {
    // One at a time, so nobody reads the answer to somebody else's question.
    static ASKING: Mutex<()> = Mutex::new(());
    let _asking = ASKING.lock().ok()?;
    *DISPLAY_STATE.lock().ok()? = None;
    let subscription = DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS {
        Callback: Some(display_state_received),
        Context: std::ptr::null_mut(),
    };
    let mut handle = std::ptr::null_mut();
    let registered = unsafe {
        PowerSettingRegisterNotification(
            &GUID_CONSOLE_DISPLAY_STATE,
            DEVICE_NOTIFY_CALLBACK,
            HANDLE((&raw const subscription).cast_mut().cast()),
            &mut handle,
        )
    };
    if registered.is_err() {
        return None;
    }
    let state = DISPLAY_STATE.lock().ok().and_then(|latest| {
        DISPLAY_STATE_ARRIVED
            .wait_timeout_while(latest, Duration::from_millis(250), |s| s.is_none())
            .ok()
            .and_then(|(latest, _)| *latest)
    });
    let _ = unsafe { PowerSettingUnregisterNotification(HPOWERNOTIFY(handle as isize)) };
    state.map(|s| s == 0)
}

/// Why capture is refused on what is, by name, the right desktop.
fn session_blocked_reason(locked: Option<bool>, display_off: Option<bool>) -> Option<String> {
    let reason = if locked == Some(true) {
        "the workstation is locked, and Windows refuses Desktop Duplication once \
         the locked display goes to sleep. Unlock it and retry."
    } else if display_off == Some(true) {
        "the display is asleep, and Windows refuses Desktop Duplication until it \
         wakes. Keep the display awake for unattended capture."
    } else {
        return None;
    };
    Some(reason.to_owned())
}

/// Never fails: this runs while building an error message, and a diagnostic
/// that can itself fail would replace a misleading message with no message.
pub fn describe_desktop_access() -> DesktopState {
    let mut state = desktop_names();
    if state.blocked_reason.is_none() {
        state.blocked_reason = session_blocked_reason(session_locked(), display_off());
    }
    state
}

/// The part the window station answers: which desktops these are.
fn desktop_names() -> DesktopState {
    let thread_name = unsafe { GetThreadDesktop(GetCurrentThreadId()) }
        .ok()
        .and_then(desktop_name);

    // OpenInputDesktop fails outright when the input desktop is the secure one
    // (lock screen, UAC prompt, Ctrl+Alt+Del), which is exactly the case worth
    // naming.
    let input = unsafe {
        OpenInputDesktop(
            DESKTOP_CONTROL_FLAGS(0),
            false,
            DESKTOP_ACCESS_FLAGS(GENERIC_READ),
        )
    };
    let Ok(input) = input else {
        return DesktopState {
            thread_desktop: thread_name,
            input_desktop: None,
            is_input_desktop: Some(false),
            blocked_reason: Some(
                "the input desktop cannot be opened, which means the secure \
                 desktop is active — the workstation is locked, a UAC prompt \
                 is open, or Ctrl+Alt+Del is showing. Desktop Duplication \
                 cannot capture the secure desktop."
                    .to_owned(),
            ),
        };
    };
    let input_name = desktop_name(input);
    let _ = unsafe { CloseDesktop(input) };

    if let (Some(thread), Some(input)) = (&thread_name, &input_name) {
        if thread != input {
            return DesktopState {
                thread_desktop: thread_name.clone(),
                input_desktop: input_name.clone(),
                is_input_desktop: Some(false),
                blocked_reason: Some(format!(
                    "this thread is attached to desktop '{thread}' but '{input}' is \
                     receiving input. Desktop Duplication only works on the input \
                     desktop — a Session 0 service or a thread moved with \
                     SetThreadDesktop cannot capture the user's screen directly."
                )),
            };
        }
    }
    let is_input = match (&thread_name, &input_name) {
        (Some(t), Some(i)) => Some(t == i),
        _ => None,
    };
    DesktopState {
        thread_desktop: thread_name,
        input_desktop: input_name,
        is_input_desktop: is_input,
        blocked_reason: None,
    }
}

/// The desktop this thread is attached to, and so the one it captures.
pub fn thread_desktop_name() -> Option<String> {
    unsafe { GetThreadDesktop(GetCurrentThreadId()) }
        .ok()
        .and_then(desktop_name)
}

/// The desktop receiving input, or `None` when this process may not open it:
/// the secure desktop, to anything but SYSTEM.
pub fn input_desktop_name() -> Option<String> {
    let input = unsafe {
        OpenInputDesktop(
            DESKTOP_CONTROL_FLAGS(0),
            false,
            DESKTOP_ACCESS_FLAGS(GENERIC_READ),
        )
    }
    .ok()?;
    let name = desktop_name(input);
    let _ = unsafe { CloseDesktop(input) };
    name
}

/// The input desktop is not the one this thread captures. That is what lock,
/// sign-in, UAC and Ctrl+Alt+Del look like from a capture thread: an
/// expected event to follow (or wait out), not a fault to report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DesktopSwitch {
    /// The desktop this thread is attached to.
    pub thread_desktop: Option<String>,
    /// The desktop receiving input; `None` when this process cannot open it.
    pub input_desktop: Option<String>,
}

impl std::fmt::Display for DesktopSwitch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let from = self.thread_desktop.as_deref().unwrap_or("?");
        match &self.input_desktop {
            Some(to) => write!(f, "the input desktop is '{to}', this thread is on '{from}'"),
            None => write!(
                f,
                "the input desktop is the secure one (lock, sign-in, UAC or \
                 Ctrl+Alt+Del), which only SYSTEM can open; this thread is on '{from}'"
            ),
        }
    }
}

/// `Some` when the input desktop is not this thread's. `None` when they match
/// or either name cannot be read: a switch is only reported when it is seen.
pub fn desktop_switch() -> Option<DesktopSwitch> {
    let state = desktop_names();
    if state.is_input_desktop != Some(false) {
        return None;
    }
    Some(DesktopSwitch {
        thread_desktop: state.thread_desktop,
        input_desktop: state.input_desktop,
    })
}

thread_local! {
    /// The desktop handle this module attached the thread to. A thread's
    /// desktop handle must stay open while it is attached, and the previous
    /// one is closed once the thread has moved off it.
    static ATTACHED: Cell<Option<isize>> = const { Cell::new(None) };
}

/// Move the calling thread onto the input desktop if it is not already there.
/// `Ok(Some(name))` when it moved, `Ok(None)` when it was there already.
///
/// `SetThreadDesktop` refuses a thread that owns a window or a hook, so call
/// this from a thread that does neither: a capture thread, or an input thread
/// that only calls `SendInput`. Opening the secure desktop needs SYSTEM; for
/// anybody else that is the error, and capture has to wait for the user's
/// desktop to come back.
pub fn attach_thread_to_input_desktop() -> Result<Option<String>, String> {
    let input = unsafe {
        OpenInputDesktop(
            DESKTOP_CONTROL_FLAGS(0),
            false,
            DESKTOP_ACCESS_FLAGS(GENERIC_ALL),
        )
    }
    .map_err(|e| {
        format!(
            "OpenInputDesktop: {e} (the secure desktop opens only to SYSTEM, \
             so this is the lock, sign-in, UAC or Ctrl+Alt+Del screen)"
        )
    })?;
    let target = desktop_name(input);
    if target.is_some() && target == thread_desktop_name() {
        let _ = unsafe { CloseDesktop(input) };
        return Ok(None);
    }
    if let Err(e) = unsafe { SetThreadDesktop(input) } {
        let _ = unsafe { CloseDesktop(input) };
        return Err(format!(
            "SetThreadDesktop: {e} (a thread that owns a window or a hook cannot move)"
        ));
    }
    if let Some(previous) = ATTACHED.with(|a| a.replace(Some(input.0 as isize))) {
        let _ = unsafe { CloseDesktop(HDESK(previous as *mut std::ffi::c_void)) };
    }
    Ok(Some(target.unwrap_or_else(|| "?".to_owned())))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use windows::core::HSTRING;
    use windows::Win32::System::StationsAndDesktops::CreateDesktopW;

    /// Run `f` on a thread of its own, attached to a fresh desktop that is not
    /// the input desktop: the position a capture thread is in once the lock
    /// screen or a UAC prompt has taken over. Any user may create one.
    pub(crate) fn on_another_desktop<T: Send + 'static>(
        f: impl FnOnce(&str) -> T + Send + 'static,
    ) -> T {
        static N: AtomicU32 = AtomicU32::new(0);
        let name = format!(
            "rapidshot-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        );
        std::thread::spawn(move || {
            let desk = unsafe {
                CreateDesktopW(
                    &HSTRING::from(name.as_str()),
                    None,
                    None,
                    DESKTOP_CONTROL_FLAGS(0),
                    GENERIC_ALL,
                    None,
                )
            }
            .expect("CreateDesktopW");
            unsafe { SetThreadDesktop(desk) }.expect("SetThreadDesktop to the test desktop");
            f(&name)
        })
        .join()
        .unwrap()
    }

    #[test]
    fn the_input_desktop_is_not_a_switch() {
        assert_eq!(desktop_switch(), None);
        assert_eq!(thread_desktop_name().as_deref(), Some("Default"));
        assert_eq!(input_desktop_name().as_deref(), Some("Default"));
    }

    #[test]
    fn a_thread_on_another_desktop_sees_a_switch_and_can_follow_back() {
        on_another_desktop(|name| {
            assert_eq!(
                desktop_switch(),
                Some(DesktopSwitch {
                    thread_desktop: Some(name.to_owned()),
                    input_desktop: Some("Default".to_owned()),
                })
            );
            assert_eq!(
                attach_thread_to_input_desktop(),
                Ok(Some("Default".to_owned()))
            );
            assert_eq!(thread_desktop_name().as_deref(), Some("Default"));
            assert_eq!(desktop_switch(), None);
            // Already there: nothing moves, nothing is opened and kept.
            assert_eq!(attach_thread_to_input_desktop(), Ok(None));
        });
    }

    #[test]
    fn an_ordinary_session_is_not_blocked() {
        // The test runs on the interactive desktop, so this is the common case;
        // the blocked branches are exercised from Python by moving a thread to
        // a fresh desktop, which is how the Python version was measured.
        let state = desktop_names();
        assert_eq!(state.blocked_reason, None, "{state:?}");
        assert_eq!(state.is_input_desktop, Some(true), "{state:?}");
        assert_eq!(state.thread_desktop.as_deref(), Some("Default"));
    }

    #[test]
    fn the_session_and_the_display_give_the_same_answer_when_asked_again() {
        // What the answers are depends on the machine; a CI runner may have no
        // display to report on.
        let first = (session_locked(), display_off());
        for _ in 0..3 {
            assert_eq!((session_locked(), display_off()), first);
        }
    }

    #[test]
    fn a_lock_or_a_sleeping_display_explains_a_refusal_and_not_knowing_does_not() {
        let reason = |locked, off| session_blocked_reason(locked, off).unwrap_or_default();
        assert!(reason(Some(true), Some(true)).contains("workstation is locked"));
        assert!(reason(Some(true), None).contains("workstation is locked"));
        assert!(reason(Some(false), Some(true)).contains("display is asleep"));
        assert!(reason(None, Some(true)).contains("display is asleep"));
        assert_eq!(session_blocked_reason(Some(false), Some(false)), None);
        assert_eq!(session_blocked_reason(None, None), None);
    }
}
