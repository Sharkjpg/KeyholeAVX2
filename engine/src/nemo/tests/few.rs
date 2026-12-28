//! The few logits that a pick can weigh in place of whole rows (`Rows::Few`): the same reply at every setting, and where they are not enough the
//! row itself.

use super::*;
use crate::sampling::Sampling;

/// A reply of `count` tokens behind a prompt, `drafts` behind each token: its tokens, the state it ends in, and how many of its picks were shown a
/// few logits and how many a whole row.
fn written(nemo: &mut Nemo, settings: Sampling, looks: bool, count: usize, drafts: &mut dyn FnMut(usize) -> Vec<u32>) -> (Vec<u32>, Vec<u8>, [usize; 2]) {
    nemo.rewind(0);
    nemo.batch(&tokens(51, 23), Rows::Last).unwrap();
    let (mut sampler, vocab) = (settings.sampler(5), nemo.shape.vocab);
    let (mut said, mut next, mut seen) = (vec![], 3, [0; 2]);
    while said.len() < count {
        nemo.reach = looks.then(|| sampler.reach().unwrap());
        let run = [&[next][..], &drafts(said.len())].concat();
        nemo.check(&run, &mut |row| {
            assert!(row.few.map_or(row.logits.len() == vocab, |few| !few.is_empty()));
            seen[row.few.is_none() as usize] += 1;
            said.push(next);
            next = sampler.pick_row(row).0;
            (next, said.len() < count)
        })
        .unwrap();
    }
    (said, carried(nemo), seen)
}

fn the_same_reply(small: &Small, how: Opening) -> [usize; 2] {
    let how = Opening { ctx: 200, rows: 64, logits: 4, ..how };
    let mut nemo = small.open(how, (4, 8, 0));
    nemo.lookup = None;
    let (mut next, mut all) = (any(52, 1 << 16), [0; 2]);
    let settings = |temperature, top_p, top_k, min_p| Sampling { temperature, top_p, top_k, min_p, penalties: crate::sampling::Penalties::NONE };
    for (settings, looks_near) in [
        (settings(0.0, 1.0, None, 0.0), true),
        (settings(1.0, 1.0, None, 0.005), true),
        (settings(0.2, 0.9, Some(5), 0.0), true),
        (settings(1.0, 1.0, None, 0.001), false), // further down than the card looks
        (settings(1.0, 0.95, Some(20), 0.0), false),
    ] {
        let want = written(&mut nemo, settings, false, 90, &mut |_| vec![]);
        assert_eq!(want.2, [0, 90], "nobody said how far down the picks look");
        let got = written(&mut nemo, settings, true, 90, &mut |at| {
            let (made, wrong) = ((next() as usize % 4).min(89 - at), next() as usize % 5); // the first that is no part of the text; from 3 on none
            (1..=made).map(|i| want.0[at + i] ^ (i > wrong) as u32).collect()
        });
        assert!(got.0 == want.0 && got.1 == want.1, "{settings:?}");
        assert!(looks_near || got.2 == [0, 90], "{settings:?}: {:?}", got.2);
        if looks_near {
            (all[0], all[1]) = (all[0] + got.2[0], all[1] + got.2[1]);
        }
    }
    all
}

/// With a vocabulary of 64 there is room for every token, with one of 1,024 seldom for all that are near.
#[test]
fn few_logits_leave_the_text_as_it_is() {
    let (small, large) = (Small::new("few", 6), dir("nemo-whole-few-large"));
    tiny::write_of(&large.join("small.gguf"), 1024, 6, 5);
    let large = Small::of(large);
    let mut hows = vec![how(3, 9)];
    hows.extend(crate::gpu::Gpu::of_a_test().map(|_| Opening { twin: false, ..how(3, 9) }));
    for how in hows {
        assert_eq!(the_same_reply(&small, how.clone()), [270, 0]);
        let seen = the_same_reply(&large, how);
        assert!(seen[1] > 0 && seen[0] + seen[1] == 270, "{seen:?}");
    }
}
