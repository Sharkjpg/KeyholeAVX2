//! Experts that leave VRAM beside a pass, by the card's copy engine, and those that come in behind the head's step (`Exec::aside`,
//! `Exec::copy_late`).

use super::head::Pair;
use super::room::wide;
use super::*;
use crate::nemo::card::copies_apart;
use crate::nemo::plan::MOVING;

/// Passes of one to four tokens, with the head's steps in between: what the copy engine left in RAM of every expert that goes is what the queue
/// reads in its slot, before and after those that come take the slots. How many it was, and the bits of the text's logits.
fn out_of_vram(pair: &Pair, how: Opening) -> (usize, Vec<u32>) {
    let text = tokens(71, 150);
    let mut nemo = pair.small.open(Opening { rows: 4, ..how }, (4, 8, 0));
    assert!(nemo.in_vram() < 30, "{} of 36 experts", nemo.in_vram());
    let (mut aside, mut rows) = (0, vec![]);
    let one = ledger::largest_expert(&nemo.shape);
    for turn in 0.. {
        let (at, count) = (nemo.pos(), 1 + turn % 4);
        if at + count > text.len() {
            break;
        }
        // The first of them goes before the late copies, and does what is due of the pass before.
        (0..turn % 3).for_each(|nth| _ = nemo.draft(text[at], nth).unwrap());
        nemo.run(&text[at..at + count], Rows::All, Kind::Written, &mut |_| true).unwrap();
        if let Some(half) = nemo.chosen.out {
            nemo.exec.ended();
            nemo.exec.settle(); // `aside_done` may take a run longer
            assert!(nemo.exec.aside_done());
            for (k, (_, down)) in nemo.chosen.pairs.clone().into_iter().enumerate() {
                let (stage, mut held) = (down as usize / 12, vec![]);
                let there = Slice { buf: Buf::Experts(stage as u8), at: nemo.room.at(stage, nemo.slot[down as usize]), bytes: ledger::expert_bytes(&nemo.shape, stage) };
                nemo.exec.read(&[there], &mut held);
                let out = nemo.exec.host(Slice { buf: Buf::Leaving, at: (half * MOVING + k) as u64 * one, ..there });
                assert!(held == out && held.iter().any(|&b| b != 0), "turn {turn}: expert {down}, the {k}th of its trades");
                aside += 1;
            }
        }
        rows.extend(bits(nemo.logits(0..count)));
        nemo.gave = Some(nemo.gives());
        nemo.ends(count, count, Kind::Written).unwrap();
    }
    placed(&mut nemo, &pair.small.path);
    (aside, rows)
}

#[test]
fn what_leaves_beside_a_pass_is_what_was_in_vram() {
    let pair = wide("aside", 6);
    let (aside, want) = out_of_vram(&pair, pair.how(1, 60));
    assert!(aside > 20, "{aside}");
    super::super::twin::APART.set(false);
    let (none, rows) = out_of_vram(&pair, pair.how(1, 60));
    super::super::twin::APART.set(true);
    assert!(none == 0 && rows == want);
    if let Some(gpu) = Gpu::of_a_test() {
        let (own, rows) = out_of_vram(&pair, Opening { twin: false, ..pair.how(1, 60) });
        assert!(rows == want);
        assert!(own > 20 || copies_apart(&gpu).is_err(), "{own}");
    }
}
