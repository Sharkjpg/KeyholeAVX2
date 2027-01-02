//! Experts in memory that are no longer what the file has: each is found and put right, and a reply whose numbers they broke ends with an error, not the engine (`nemo/mend.rs`).

use super::packed::{how, mixed};
use super::*;
use crate::model::Broken;

fn broken(e: &io::Error) -> bool {
    e.get_ref().is_some_and(|why| why.is::<Broken>())
}

/// An expert of the stage that VRAM has, or that RAM has alone.
fn one(nemo: &Nemo, s: usize, vram: bool) -> u32 {
    (s as u32 * 12..(s as u32 + 1) * 12).find(|&id| (nemo.slot[id as usize] != NONE) == vram && (vram || nemo.store.holds(id))).unwrap()
}

/// Bytes of an expert in VRAM, from its `at`-th on.
fn over(nemo: &mut Nemo, id: u32, at: u64, bytes: &[u8]) {
    let s = id as usize / 12;
    let to = Slice { buf: Buf::Experts(s as u8), at: nemo.room.at(s, nemo.slot[id as usize]) + at, bytes: bytes.len() as u64 };
    nemo.exec.write(&[to], bytes);
}

/// One expert with other bytes in VRAM, one with other bytes in the matrix that RAM has as the file does, one in the matrix that stands by its columns.
fn found_and_put_right(twin: bool) {
    let small = mixed(&format!("mend-{twin}"), false, 6).small;
    let mut nemo = small.open(Opening { twin, ..how(&small, None, 5, 40) }, (64, 64, 0));
    let text = tokens(3, 60);
    let want = (read(&mut nemo, &text, 1), carried(&mut nemo));
    nemo.what_is_due().unwrap();
    nemo.all_landed();
    let here = (0..36).filter(|&id| nemo.slot[id] != NONE || nemo.store.holds(id as u32)).count();
    assert_eq!(nemo.held_against_the_file().unwrap(), (here, vec![]));
    let sound = nemo.mends();
    assert!(broken(&sound) && sound.to_string().contains("its experts in memory are sound"), "{sound}");

    let [a, b, c] = [one(&nemo, 0, true), one(&nemo, 1, false), one(&nemo, 2, false)];
    over(&mut nemo, a, 300, &[0xff; 8]);
    for (id, part) in [(b, UP), (c, DOWN)] {
        // Safety: a byte of the expert's own matrix, which nothing else uses now.
        unsafe { *nemo.store.place(id, part).add(77) ^= 0x5a };
    }
    let (looked, damaged) = nemo.held_against_the_file().unwrap();
    assert_eq!((looked, damaged.len()), (here, 3), "{damaged:?}");
    for (said, (id, whose)) in damaged.iter().zip([(a, "VRAM"), (b, "RAM"), (c, "RAM")]) {
        assert!(said.starts_with(&format!("stage {}'s expert {} in {whose}, ", id / 12, id % 12)), "{said}");
    }
    assert!(damaged[0].ends_with(", the first at 300") && damaged[1].contains("its first matrix 1 of ") && damaged[2].contains("its second"), "{damaged:?}");
    placed(&mut nemo, &small.path);
    assert_eq!(nemo.held_against_the_file().unwrap(), (here, vec![]));
    nemo.rewind(0);
    assert!((read(&mut nemo, &text, 1), carried(&mut nemo)) == want);
}

#[test]
fn what_is_not_the_files_is_found_and_put_right() {
    found_and_put_right(true);
}

#[test]
fn what_is_not_the_files_is_found_and_put_right_on_the_card() {
    if Gpu::of_a_test().is_some() {
        found_and_put_right(false);
    }
}

/// Every expert of a stage in VRAM with bytes that make its weights no numbers: a prompt and a written token end with an error that says so, whichever way the scores come to the
/// processor, and the same text has its numbers behind it.
fn a_reply_ends_and_the_next_has_its_numbers(twin: bool) {
    let small = mixed(&format!("breaks-{twin}"), false, 6).small;
    let mut nemo = small.open(Opening { twin, ..how(&small, None, 5, 40) }, (64, 64, 0));
    let text = tokens(4, 90);
    let want = read(&mut nemo, &text, 1);
    let spoils = |nemo: &mut Nemo| {
        nemo.what_is_due().unwrap();
        nemo.all_landed();
        let bytes = ledger::expert_bytes(&nemo.shape, 1) as usize;
        (12..24).filter(|&id| nemo.slot[id] != NONE).collect::<Vec<_>>().into_iter().for_each(|id| over(nemo, id as u32, 0, &vec![0xff; bytes]));
    };
    nemo.rewind(0);
    spoils(&mut nemo);
    let e = nemo.batch(&text, Rows::Last).unwrap_err();
    assert!(broken(&e) && e.to_string().contains("experts in memory were damaged and are loaded anew"), "{e}");
    for reach in [None, Some(3.0)] {
        nemo.rewind(0);
        assert!(bits(&nemo.batch(&text[..40], Rows::Last).unwrap()) == want[39 * VOCAB..40 * VOCAB]);
        nemo.reach = reach;
        spoils(&mut nemo);
        let e = text[40..].iter().find_map(|&token| nemo.write(token, &mut |_| (0, false)).err()).expect("a token that picks one of them");
        assert!(broken(&e), "{e}");
        nemo.reach = None;
        placed(&mut nemo, &small.path);
        nemo.rewind(0);
        assert!(read(&mut nemo, &text, 1) == want, "{reach:?}");
    }
}

#[test]
fn a_reply_with_broken_numbers_ends_and_the_engine_goes_on() {
    a_reply_ends_and_the_next_has_its_numbers(true);
}

#[test]
fn a_reply_with_broken_numbers_ends_and_the_engine_goes_on_on_the_card() {
    if Gpu::of_a_test().is_some() {
        a_reply_ends_and_the_next_has_its_numbers(false);
    }
}
