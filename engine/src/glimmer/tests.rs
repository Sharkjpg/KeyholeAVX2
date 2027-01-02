//! The model as a whole, on small made-up files (`tiny`).

use super::*;
use crate::model::{Model, Piece};

/// The small model with its draft model, for a context of so many positions: on the twin and exact, or on the card and as fast as that reads and writes.
fn small(ctx: usize, twin: bool) -> Glimmer {
    let [model, head] = tiny::files();
    let how = Opening { ctx, held: None, aside: None, room: None, rounds: !twin, writes: Some(!twin), left: 0, twin, head: Some(head.clone()) };
    open(model, &crate::gguf::read(model).unwrap(), how).unwrap()
}

fn tokens(seed: u32, count: u32) -> Vec<u32> {
    (1..=count).map(|i| (i * seed).wrapping_mul(0x9E37_79B9) >> 16).collect()
}

/// Puts a part of a chat's file into its place.
fn into(file: &mut [u8]) -> impl FnMut(u64, &[u8]) -> io::Result<()> + '_ {
    |at, part| {
        file[at as usize..][..part.len()].copy_from_slice(part);
        Ok(())
    }
}

/// A text parked in RAM, or kept as a chat's files, goes on with its own logits when it is taken back, and has gone back nowhere since: one that said it had
/// gone back to its beginning was written to the drive whole again at the chat's next save, and not its new end alone.
#[test]
fn a_text_taken_back_went_nowhere() {
    let mut m = small(256, true);
    let (text, other) = (tokens(3, 90), tokens(5, 50));
    m.read_on(&text[..70], 32).unwrap();
    let (mut parked, plan, end) = (Glimmer::park(&mut m), m.layout(), Glimmer::end(&m));
    let (mut rows, mut state) = (vec![0; plan.rows(70) as usize], vec![0; plan.state_bytes() as usize]);
    Glimmer::rows_out(&mut m, &plan, 0..18, &mut into(&mut rows)).unwrap();
    assert!(Glimmer::state_out(&mut m, None, &mut into(&mut state)).unwrap());
    let want = m.read(&text[70..], 16).unwrap();
    for place in ["RAM", "files"] {
        m.rewind(0);
        m.read_on(&other, 32).unwrap();
        match parked.take() {
            Some(parked) => m.unpark(parked.context(), 70).unwrap(),
            None => {
                let mut fill = |piece: Piece, out: &mut [u8]| {
                    let (file, at) = match piece {
                        Piece::Rows(at) => (&rows, at),
                        Piece::State(_, at) => (&state, at),
                    };
                    out.copy_from_slice(&file[at as usize..][..out.len()]);
                    Ok(())
                };
                Glimmer::take_saved(&mut m, &plan, &[end.clone()], &text[..70], &mut fill).unwrap();
            }
        }
        assert_eq!((Model::pos(&m), Model::went_back(&mut m)), (70, None), "out of {place}");
        assert!(m.read(&text[70..], 16).unwrap() == want, "out of {place}");
    }
}

/// A header whose numbers the kernels do not take is refused in a sentence. Some ended the engine in a panic, those of a draft model that only lay beside the
/// model's file too; others made nonsense without a word.
#[test]
fn a_header_with_other_numbers_is_refused() {
    let [model, head] = tiny::files();
    let (model, head) = (|| crate::gguf::read(model).unwrap(), || crate::gguf::read(head).unwrap());
    let shape = Shape::of(&model()).unwrap();
    let of = |g: &crate::gguf::Gguf| if g.ints.contains_key("dflash.block_size") { Head::of(g, &shape).map(drop) } else { Shape::of(g).map(drop) };
    assert_eq!((of(&model()), of(&head())), (Ok(()), Ok(())));
    for key in ["block_count", "context_length", "attention.head_count_kv", "attention.sliding_window", "conv_group_size", "selector_rank"] {
        for mut g in [model(), head()] {
            let Some((name, n)) = g.ints.iter_mut().find(|(name, _)| name.ends_with(&format!(".{key}"))) else { continue };
            let said = format!("the file's {name} is 0");
            *n = 0;
            // (The model's length of context is held against the draft model's: `head::fits`.)
            assert!(of(&g) == Err(said) || key == "context_length" && g.ints.contains_key("dflash.block_size"), "{key}");
        }
    }
    for key in ["attention.layer_norm_rms_epsilon", "rope.freq_base", "logit_scale", "final_logit_softcapping"] {
        for (mut g, wrong) in [(model(), f64::NAN), (model(), -1.0), (head(), 0.0), (head(), f64::INFINITY)] {
            let Some((name, v)) = g.floats.iter_mut().find(|(name, _)| name.ends_with(&format!(".{key}"))) else { continue };
            let said = format!("the file's {name} is {wrong}, not a number above 0");
            *v = wrong;
            assert_eq!(of(&g), Err(said));
        }
    }
    for (key, n) in [("block_count", 300), ("block_size", 48), ("feed_forward_length", 544), ("conv_group_size", 6), ("selector_rank", 8)] {
        let mut g = head();
        g.ints.insert(format!("{}.{key}", head::ARCH), n);
        assert_eq!(of(&g), Err("its numbers are none that the kernels take".into()), "{key}");
    }
    // Thirty-four blocks' inputs in one row, and a vocabulary that is too small.
    let mut g = head();
    g.arrays.insert("dflash.target_layers".into(), vec![1; 34]);
    g.tensors.get_mut("fc.weight").unwrap().dims[0] = 34 * 512;
    assert_eq!(of(&g), Err("tensor fc.weight has rows of 17408 weights, which the products do not divide into equal parts".into()));
    let mut g = model();
    ["token_embd.weight", "output.weight"].iter().for_each(|name| g.tensors.get_mut(*name).unwrap().dims[1] = 4096);
    assert_eq!(of(&g), Err("the embedding has 4096 rows, where the kernels take 64,516 to 262,144".into()));
}

/// A model of short rows loads on a card with matrix units too, where no reply can be written on them: the load ended in a panic.
#[test]
fn a_small_model_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    let mut m = small(256, false);
    assert!(m.run(&tokens(3, 16), true).unwrap().iter().all(|v| v.is_finite()) && !m.writes_short());
    m.close();
}

/// A context of any length loads. One of 6,000 tokens, whose blocks are no multiple of the eight that `join` asks for at once, ended the engine in a panic.
#[test]
fn a_context_of_any_length() {
    let mut m = small(6000, true);
    assert!(m.ctx() >= 6000);
    m.pos = 5950;
    assert!(m.run(&tokens(3, 16), true).unwrap().iter().all(|v| v.is_finite()));
}
