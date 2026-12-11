//! An update cut short (the PC went off while the old version moved the new one into place), finished before the
//! host starts. The update's moves are planned and made by app/host/update-install.mjs, which writes the plan to
//! .update\journal.json before the first move and marks it done after the last; its `tidy` finishes a plan left
//! unfinished, but only once the host has started, and a host whose files are half old and half new may not start at
//! all. So this program makes the moves that are left first, the same moves in the same order: each file still waiting
//! in .update\Keyhole-X.Y.Z takes its place, the file there first moved aside into .update\old, and then each file of
//! the old release that the new one has not (`gone`) is moved aside. It stops at the first move that fails and leaves
//! the rest to the host's `tidy`, which also marks the plan done and says so in the app's log. A plan that cannot be
//! read, or that names a path outside Keyhole's folder, is left as it is.
use std::fs;
use std::io;
use std::path::Path;

/// Finishes the moves of an update whose plan in `home`\.update is not marked done.
pub fn finish(home: &Path) {
    let dir = home.join(".update");
    let Ok(text) = fs::read_to_string(dir.join("journal.json")) else { return };
    let Ok(plan) = serde_json::from_str::<serde_json::Value>(&text) else { return };
    if plan["state"] != "swapping" {
        return;
    }
    let Some(version) = plan["version"].as_str().filter(|v| is_version(v)) else { return };
    let list = |key: &str| -> Option<Vec<String>> { plan[key].as_array()?.iter().map(|f| f.as_str().filter(|f| inside(f)).map(str::to_string)).collect() };
    let (Some(files), Some(gone)) = (list("files"), list("gone")) else { return };
    let (staged, old) = (dir.join(format!("Keyhole-{version}")), dir.join("old"));
    for f in &files {
        let (from, to, aside) = (staged.join(f), home.join(f), old.join(f));
        if !from.exists() {
            continue; // in place already
        }
        if to.exists() && (aside.exists() || moved(&to, &aside).is_err()) {
            return;
        }
        if moved(&from, &to).is_err() {
            return;
        }
    }
    for f in &gone {
        let (at, aside) = (home.join(f), old.join(f));
        if at.exists() && !aside.exists() && moved(&at, &aside).is_err() {
            return;
        }
    }
}

/// Moves a file, making the folder it goes into.
fn moved(from: &Path, to: &Path) -> io::Result<()> {
    if let Some(dir) = to.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::rename(from, to)
}

/// Whether `f` is a path that stays inside the folder it is taken from: not empty, not absolute, no drive or stream
/// (no `:`), and no `..`.
fn inside(f: &str) -> bool {
    !f.is_empty() && !Path::new(f).is_absolute() && !f.starts_with(['/', '\\']) && !f.contains(':') && !f.split(['/', '\\']).any(|part| part == "..")
}

/// Whether `v` is a version of three numbers, as the host writes it ("0.1.9").
fn is_version(v: &str) -> bool {
    let parts: Vec<&str> = v.split('.').collect();
    parts.len() == 3 && parts.iter().all(|n| (1..=6).contains(&n.len()) && n.bytes().all(|b| b.is_ascii_digit()))
}
