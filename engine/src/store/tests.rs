use super::{held, keep, lock_pieces, locks_whole, own_rooms, smaller, Experts, GetCurrentProcess, Packing, Place, Rooms, SetProcessWorkingSetSize, VirtualAlloc, VirtualFree, VirtualUnlock, PAGE};
use crate::kquants::Kq;

#[test]
fn lock_pieces_locks_up_to_the_given_limit() {
    const MB: usize = 1 << 20;
    let bytes = 80 * MB;
    unsafe {
        let ram = VirtualAlloc(std::ptr::null_mut(), bytes, 0x3000, 4);
        assert!(!ram.is_null());
        let got = lock_pieces(ram, bytes, Some((70 * MB) as u64), 0);
        #[cfg(target_os = "linux")]
        let allowed = super::memlock_limit().unwrap_or(u64::MAX).min((70 * MB) as u64) as usize;
        #[cfg(not(target_os = "linux"))]
        let allowed = 70 * MB;
        assert!(got <= allowed, "locked {got} past {allowed}");
        if allowed >= 70 * MB {
            assert_eq!(got, 68 * MB, "expected one 64 MiB chunk and one 4 MiB chunk");
        }
        if got > 0 {
            VirtualUnlock(ram, got);
        }
        if crate::server::park::available().is_some() {
            assert_eq!(lock_pieces(ram, bytes, None, u64::MAX - (1 << 30)), 0, "reserve must stop locking before exceeding free RAM");
        }
        VirtualFree(ram, 0, 0x8000);
    }
}

/// A bound on locked memory a little under the room asked for: a store of whole slots goes by pieces, one of experts at their own sizes takes less room.
#[test]
fn a_bound_on_locked_memory_decides_how_a_store_is_locked() {
    const GB: usize = 1 << 30;
    let whole = |limit: Option<usize>, own| locks_whole(limit.map(|l| l as u64), 20 * GB, 20 * GB, own);
    assert!(whole(None, false) && whole(None, true) && whole(Some(20 * GB), false) && whole(Some(20 * GB), true));
    assert!(!whole(Some(19 * GB), false) && whole(Some(19 * GB), true) && whole(Some(15 * GB), true));
    assert!(!whole(Some(14 * GB), false) && !whole(Some(14 * GB), true));
}

#[test]
fn a_store_that_cannot_be_locked_takes_less_room() {
    const GB: usize = 1 << 30;
    let (mut tried, mut now) = (vec![], 24 * GB);
    while let Some(less) = smaller(24 * GB, now) {
        tried.push(less / GB);
        now = less;
    }
    assert_eq!(tried, [23, 22, 21, 20, 19, 18]); // down to three quarters of the room asked for
    assert_eq!(smaller(GB, GB), None); // one GB: nothing less to take
    assert_eq!(smaller(GB / 2, GB / 2), None);
}

/// RAM that keeps each expert at its own size holds as many as fit it whichever they are: the largest are counted
/// first, and past every expert of the model, slots of the largest's size.
#[test]
fn ram_holds_experts_at_their_own_sizes() {
    const MB: usize = 1 << 20;
    let each = [MB, 3 * MB]; // two layers of 4 experts
    assert_eq!(held(&each, 4, 3 * MB, 5 * MB), 1); // one of 3 MB; the 2 MB left hold no second of them
    assert_eq!(held(&each, 4, 3 * MB, 12 * MB), 4);
    assert_eq!(held(&each, 4, 3 * MB, 14 * MB), 6);
    assert_eq!(held(&each, 4, 3 * MB, 16 * MB), 8); // every expert
    assert_eq!(held(&each, 4, 3 * MB, 22 * MB), 10);
    // Layers of one size: what slots of that size hold.
    assert_eq!(held(&[2 * MB; 3], 4, 2 * MB, 17 * MB), 8);
}

/// Only a file with a packing under 4 bits whose layers differ keeps each expert at its own size, and only where
/// that is asked for: the files of 4 bits and more keep whole slots, as before.
#[test]
fn only_files_under_four_bits_keep_experts_at_their_own_sizes() {
    let (four, mixed, low) = ([Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k], [Kq::Q5k, Kq::Q5k, Kq::Q6k], [Kq::Q3k, Kq::Q3k, Kq::Q2k]);
    assert!(!own_rooms(&[four, mixed], &[100, 200], true)); // UD-Q4_K_M's kind: layers that differ, 4 bits and more
    assert!(!own_rooms(&[low, low], &[100, 100], true)); // under 4 bits, every layer of one size
    assert!(own_rooms(&[four, low], &[200, 100], true));
    assert!(!own_rooms(&[four, low], &[200, 100], false)); // and only where it is asked for
}

/// What an expert takes by its layer: Qwen4-35B-A3B's 2,048 by 512 in IQ4_XS with its down in Q4_K, 1,703,936 bytes, and in RAM a page more a matrix; and
/// whether RAM may keep each at its own size, by the rule that a store opens by.
#[test]
fn an_experts_bytes_are_those_of_its_layer() {
    let model = |layers: &[[Kq; 3]]| Experts { experts: 256, per_token: 8, cols: 2048, ff: 512, act: None, rooms: Rooms::Largest, files: vec![],
        places: layers.iter().map(|k| k.map(|kq| Some(Place { packing: Packing::Kq(kq), file: 0, offset: 0 }))).collect() };
    let (four, low) = ([Kq::Iq4xs, Kq::Iq4xs, Kq::Q4k], [Kq::Iq3xxs, Kq::Iq3xxs, Kq::Q3k]);
    let bytes = [1_703_936, 1_703_936 + 3 * PAGE];
    assert_eq!(model(&[four, four]).sizes(), (vec![bytes; 2], false));
    let small = 2 * 401_408 + 450_560;
    assert_eq!(model(&[four, low]).sizes(), (vec![bytes, [small, small + 3 * PAGE]], true));
}

/// A lock writes to the pages it is given and to none beside them, in one piece and in many.
#[test]
fn a_lock_writes_to_its_own_pages_alone() {
    for pages in [1, 3, 9_000] {
        let bytes = (pages + 2) * PAGE;
        unsafe {
            let ram = VirtualAlloc(std::ptr::null_mut(), bytes, 0x3000, 4);
            assert!(!ram.is_null());
            let all = std::slice::from_raw_parts_mut(ram, bytes);
            all.fill(7);
            // The working set is the whole process's: the lock of a test beside this one may have it otherwise just now, and then this asks again.
            let lock = || {
                SetProcessWorkingSetSize(GetCurrentProcess(), bytes + (1 << 30), bytes + (2 << 30));
                keep(ram.add(PAGE), pages * PAGE)
            };
            let times = if cfg!(windows) { 100 } else { 1 };
            // Where the system lets a process lock less (Linux, 8 MiB as a rule) nothing is written.
            let kept = (0..times).any(|again| {
                std::thread::sleep(std::time::Duration::from_millis(20 * (again > 0) as u64));
                lock()
            });
            for (i, page) in all.chunks_exact(PAGE).enumerate() {
                let own = (1..=pages).contains(&i);
                assert!(page[1..].iter().all(|&b| b == 7) && (page[0] == 7 || own) && (page[0] == 0 || !own || !kept), "page {i} of {pages}: {}", page[0]);
            }
            assert!(kept || cfg!(target_os = "linux"));
            VirtualFree(ram, 0, 0x8000);
        }
    }
}

/// The Linux memory and file calls, on their own: no model and no GPU.
#[cfg(target_os = "linux")]
mod linux {
    use super::super::{memlock_limit, open_unbuffered, VirtualAlloc, VirtualFree, VirtualLock};

    /// A reservation's pages, as a slot that keeps only its expert's takes them and gives them back (`settle`).
    #[test]
    fn a_reservation_takes_and_gives_back_its_pages() {
        unsafe {
            let ram = VirtualAlloc(std::ptr::null_mut(), 1 << 20, 0x2000, 4);
            assert!(!ram.is_null());
            assert_eq!(VirtualAlloc(ram.add(4096), 8192, 0x1000, 4), ram.add(4096)); // pages inside it: the same address
            *ram.add(4096) = 7;
            assert_eq!(VirtualFree(ram.add(4096), 8192, 0x4000), 1);
            assert_eq!(*ram.add(4096), 0); // given back: a fresh page when it is next read
            assert_eq!(VirtualFree(ram, 0, 0x8000), 1);
        }
    }
    use std::os::unix::io::AsRawFd;

    #[test]
    fn an_allocation_is_zeroed_written_and_given_back() {
        unsafe {
            let ram = VirtualAlloc(std::ptr::null_mut(), 1 << 20, 0x3000, 4);
            assert!(!ram.is_null());
            assert_eq!(*ram, 0);
            *ram.add((1 << 20) - 1) = 7;
            assert_eq!(VirtualFree(ram, 0, 0x8000), 1);
        }
    }

    #[test]
    fn a_lock_past_the_limit_fails() {
        // Where the limit is raised past a gigabyte there is nothing cheap to ask for here.
        let Some(limit) = memlock_limit().filter(|l| *l < 1 << 30) else { return };
        let size = (limit as usize + 4096).next_multiple_of(4096);
        unsafe {
            let ram = VirtualAlloc(std::ptr::null_mut(), size, 0x3000, 4);
            assert!(!ram.is_null());
            assert_eq!(VirtualLock(ram, size), 0, "a lock past RLIMIT_MEMLOCK is a failure, not a success");
            VirtualFree(ram, 0, 0x8000);
        }
    }

    #[test]
    fn an_unbuffered_handle_carries_o_direct() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(".o-direct-test-{}", std::process::id()));
        std::fs::write(&path, vec![0u8; 8192]).unwrap();
        let file = open_unbuffered(&path).unwrap();
        let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
        let _ = std::fs::remove_file(&path);
        assert!(flags & libc::O_DIRECT != 0, "the handle is unbuffered where the filesystem takes it (flags {flags:#x})");
    }

    #[test]
    fn a_missing_file_is_its_own_error() {
        let e = open_unbuffered(std::path::Path::new("/nonexistent/keyhole-model.gguf")).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(libc::ENOENT));
    }
}
