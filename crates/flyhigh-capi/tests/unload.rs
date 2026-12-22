// A host that loads the library, asks for the adapters and frees it again.
#![cfg(windows)]
use std::ffi::{c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
}

type AdaptersJson = unsafe extern "C" fn(*const c_void, *mut c_char, usize) -> i32;

/// Cargo leaves the library beside the test, in a sibling `<hash>/out` or in the profile's folder, by its version
/// and by what was built: the newest of them is this build's.
fn built_library() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let mut found = Vec::new();
    for dir in exe.ancestors().skip(1).take(5) {
        found.push(dir.join("flyhigh.dll"));
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            found.push(entry.path().join("out").join("flyhigh.dll"));
        }
    }
    let built = |p: &PathBuf| p.metadata().and_then(|m| m.modified()).ok();
    found.into_iter().filter(|p| p.is_file()).max_by_key(built).expect("flyhigh.dll is not built")
}

#[test]
fn the_library_stays_in_the_process_once_it_has_listed_the_adapters() {
    let dll = built_library();
    let name: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
    unsafe {
        let module = LoadLibraryW(name.as_ptr());
        assert!(!module.is_null(), "{} does not load", dll.display());
        let entry = GetProcAddress(module, c"fh_adapters_json".as_ptr());
        assert!(!entry.is_null());
        let adapters_json: AdaptersJson = std::mem::transmute(entry);
        let mut list = vec![0u8; 1 << 16];
        adapters_json(std::ptr::null(), list.as_mut_ptr().cast(), list.len());
        assert_ne!(FreeLibrary(module), 0);
        assert!(
            !GetModuleHandleW(name.as_ptr()).is_null(),
            "unloaded while the backends' threads and window class still point into it"
        );
    }
}
