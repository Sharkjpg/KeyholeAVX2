//! Reads tauri.conf.json and links in Keyhole.exe's icon and version (the Windows SDK's resource compiler).
fn main() {
    tauri_build::build()
}
