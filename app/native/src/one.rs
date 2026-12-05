//! One app at a time, and the message box. The first start holds a named mutex for as long as it runs, its host's end
//! included. A second start brings the first one's window to the front and ends; if the first one has no window any
//! more (it is closing, and its host is stopping the engine), the second waits for it to end, then starts.
use core::ffi::c_void;
use std::ptr::null;

/// The window's class, by which a second start finds it.
pub const CLASS: &str = "Keyhole.App";
const MUTEX: &str = "Local\\Keyhole.App";
const ERROR_ALREADY_EXISTS: u32 = 183;
const SW_RESTORE: i32 = 9;

#[link(name = "kernel32")]
extern "system" {
    fn CreateMutexW(attributes: *const c_void, owned: i32, name: *const u16) -> *mut c_void;
    fn GetLastError() -> u32;
    fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
}

#[link(name = "user32")]
extern "system" {
    fn FindWindowW(class: *const u16, title: *const u16) -> *mut c_void;
    fn IsIconic(window: *mut c_void) -> i32;
    fn ShowWindow(window: *mut c_void, how: i32) -> i32;
    fn SetForegroundWindow(window: *mut c_void) -> i32;
    fn MessageBoxW(window: *mut c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// Whether this start goes on: true once it holds the app, false when it has brought the first one's window to the
/// front. The mutex is never released: it goes with this process.
pub fn hold() -> bool {
    // Safety: the strings are NUL-terminated UTF-16 that live through each call; the handles are the system's.
    unsafe {
        let mutex = CreateMutexW(null(), 1, wide(MUTEX).as_ptr());
        if mutex.is_null() || GetLastError() != ERROR_ALREADY_EXISTS {
            return true;
        }
        let window = FindWindowW(wide(CLASS).as_ptr(), null());
        if !window.is_null() {
            if IsIconic(window) != 0 {
                ShowWindow(window, SW_RESTORE);
            }
            SetForegroundWindow(window);
            return false;
        }
        // The first one is closing: it ends within crate::HOST_ENDS and a little more.
        WaitForSingleObject(mutex, 40_000);
        true
    }
}

/// A message box with this text and an OK button (an error's icon).
pub fn say(text: &str) {
    // Safety: both strings are NUL-terminated UTF-16 that live through the call; no owner window.
    unsafe { MessageBoxW(core::ptr::null_mut(), wide(text).as_ptr(), wide("Keyhole").as_ptr(), 0x10) };
}
