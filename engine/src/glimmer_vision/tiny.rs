//! A small made-up picture file for the tests, of the real one's kinds of tensors in its order: width 64 in four heads, six blocks (the fourth and
//! the last see all), windows of four patches a side, 128 hidden numbers, random weights in Q8_0.

use crate::gguf::{F32, Q8_0};
use crate::nemo_kernels::testing::numbers;
use crate::sources::testfile::{self, V};
use std::path::Path;

pub const WIDTH: usize = 64;
pub const SIDE: usize = 4;
pub const BLOCKS: usize = 6;

/// Writes the file; its rows are `out` numbers wide.
pub fn write(path: &Path, out: usize) {
    write_with(path, out, &[]);
}

/// Random units of Q8_0 whose weights are near `size`: the half float's exponent by that, its other bits and the codes by chance.
fn packed(seed: u64, count: usize, size: f32) -> Vec<u8> {
    let exponent = 15 + (size / 74.0).log2().floor() as i32;
    let of = numbers(seed, count / 32, 1.0);
    let codes = numbers(seed + 1000, count, 1.0);
    codes.chunks(32).zip(&of).flat_map(|(codes, of)| {
        let half = (exponent as u16) << 10 | (of.abs() * 5000.0) as u16 % 1024;
        half.to_le_bytes().into_iter().chain(codes.iter().map(|c| ((c * 60.0) as i32).clamp(-127, 127) as i8 as u8))
    }).collect()
}

/// `write` with these settings in place of its own.
pub fn write_with(path: &Path, out: usize, other: &[(&str, u32)]) {
    let (w, hidden, middle, out) = (WIDTH as u64, 128u64, 192u64, out as u64);
    let mut seed = 0;
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![];
    let floats = |v: Vec<f32>| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    // A matrix in Q8_0, a plain vector about `mean`, and a table of plain numbers near `size`.
    let mut put = |name: String, dims: Vec<u64>, typ: u32, mean: f32, size: f32| {
        seed += 1;
        let count = dims.iter().product::<u64>() as usize;
        let bytes = match typ {
            Q8_0 => packed(seed, count, size / (dims[0] as f32).sqrt()),
            _ => floats(numbers(seed, count, size).iter().map(|v| mean + v).collect()),
        };
        tensors.push((name, dims, typ, bytes));
    };
    for (i, dims) in [[4 * w, middle], [middle, middle], [middle, out]].into_iter().enumerate() {
        put(format!("mm.{i}.weight"), dims.to_vec(), Q8_0, 0.0, 1.0);
    }
    for b in [0, 1, 3, 2, 5, 4] {
        for (name, dims) in [("attn_k", [w, w]), ("attn_out", [w, w]), ("attn_q", [w, w]), ("attn_v", [w, w]), ("ffn_up", [w, hidden]), ("ffn_down", [hidden, w])] {
            put(format!("v.blk.{b}.{name}.bias"), vec![dims[1]], F32, 0.0, 0.3);
            put(format!("v.blk.{b}.{name}.weight"), dims.to_vec(), Q8_0, 0.0, 2.0);
        }
        for name in ["ln1", "ln2"] {
            put(format!("v.blk.{b}.{name}.bias"), vec![w], F32, 0.0, 0.2);
            put(format!("v.blk.{b}.{name}.weight"), vec![w], F32, 1.0, 0.2);
        }
    }
    for name in ["v.post_ln", "v.pre_ln"] {
        put(format!("{name}.bias"), vec![w], F32, 0.0, 0.2);
        put(format!("{name}.weight"), vec![w], F32, 1.0, 0.2);
    }
    put("v.patch_embd.weight".into(), vec![14, 14, 3, w], F32, 0.0, 0.05);
    put("v.patch_embd.weight.1".into(), vec![14, 14, 3, w], F32, 0.0, 0.05);
    put("v.position_embd.weight".into(), vec![w, (SIDE * SIDE) as u64], F32, 0.0, 0.5);
    let mut settings = vec![
        ("general.architecture", V::Str("clip")),
        ("clip.vision.projector_type", V::Str(super::PROJECTOR)),
        ("clip.vision.projection_dim", V::U32(out as u32)),
        ("clip.vision.patch_size", V::U32(14)),
        ("clip.vision.spatial_merge_size", V::U32(2)),
        ("clip.vision.embedding_length", V::U32(w as u32)),
        ("clip.vision.feed_forward_length", V::U32(hidden as u32)),
        ("clip.vision.block_count", V::U32(BLOCKS as u32)),
        ("clip.vision.attention.head_count", V::U32(4)),
        ("clip.vision.attention.layer_norm_epsilon", V::F32(1e-5)),
        ("clip.vision.image_mean", V::F32s(&[0.5, 0.5, 0.5])),
        ("clip.vision.image_std", V::F32s(&[0.5, 0.5, 0.5])),
    ];
    for (key, v) in other {
        settings.iter_mut().find(|s| s.0 == *key).expect("a setting of the file").1 = V::U32(*v);
    }
    let tensors: Vec<(&str, &[u64], u32, Option<Vec<u8>>)> = tensors.iter().map(|(name, dims, typ, bytes)| (name.as_str(), &dims[..], *typ, Some(bytes.clone()))).collect();
    testfile::write(path, &settings, &tensors);
}
