//! A small made-up model of this architecture as a file, for the tests, and its draft model: four blocks of width 512, every second of which sees all
//! positions and the others the last 256, random weights in Q8_0 and Q4_K, and the smallest vocabulary that the kernels take.

use super::{head, shape};
use crate::gguf::{F32, Q4_K, Q8_0};
use crate::kquants::Kq;
use crate::lora::f16_bits;
use crate::nemo_kernels::products::made::blocks;
use crate::nemo_kernels::testing::numbers;
use crate::sources::testfile::{self, V};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const VOCAB: usize = 65_536;

/// The model's file and the draft model's, written once for all tests of a process.
pub fn files() -> &'static [PathBuf; 2] {
    static FILES: OnceLock<[PathBuf; 2]> = OnceLock::new();
    FILES.get_or_init(|| {
        let dir = testfile::dir("glimmer");
        let files = ["model.gguf", "dflash.gguf"].map(|name| dir.join(name));
        write(&files[0]);
        write_head(&files[1]);
        files
    })
}

struct Made {
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    seed: u64,
}

impl Made {
    /// Random weights whose product with numbers near 1 comes out near 1.
    fn matrix(&mut self, name: String, typ: u32, [rows, cols]: [usize; 2]) {
        self.seed += 1;
        let (count, size) = (rows * cols, 1.0 / (cols as f32).sqrt());
        let bytes = match typ {
            Q4_K => blocks(Kq::Q4k, count / 256, self.seed, &[f16_bits(size / 200.0)]),
            _ => {
                // A half float for 32 random bytes, which are some 74 in size.
                let (codes, scale) = (numbers(self.seed, count, 74.0), f16_bits(size / 74.0).to_le_bytes());
                codes.chunks(32).flat_map(|codes| scale.into_iter().chain(codes.iter().map(|&c| c as i8 as u8))).collect()
            }
        };
        self.tensors.push((name, vec![cols as u64, rows as u64], typ, bytes));
    }

    fn floats(&mut self, name: String, dims: &[u64], mean: f32) {
        self.seed += 1;
        let v = numbers(self.seed, dims.iter().product::<u64>() as usize, 0.2);
        self.tensors.push((name, dims.to_vec(), F32, v.iter().flat_map(|v| (mean + v).to_le_bytes()).collect()));
    }

    fn file(&self, path: &Path, settings: &[(&str, V)]) {
        let tensors: Vec<(&str, &[u64], u32, Option<Vec<u8>>)> = self.tensors.iter().map(|(name, dims, typ, bytes)| (name.as_str(), &dims[..], *typ, Some(bytes.clone()))).collect();
        testfile::write(path, settings, &tensors);
    }
}

fn write(path: &Path) {
    use shape::{Matrix as M, Norm};
    let mut made = Made { tensors: vec![], seed: 0 };
    ["token_embd.weight", "output.weight"].iter().for_each(|name| made.matrix(name.to_string(), Q4_K, [VOCAB, 512]));
    made.floats("output_norm.weight".into(), &[512], 1.0);
    for b in 0..4 {
        for (m, size) in [(M::Q, [2048, 512]), (M::K, [128, 512]), (M::V, [128, 512]), (M::Gate, [2048, 512]), (M::O, [512, 2048]), (M::Open, [512, 512]), (M::Up, [512, 512]), (M::Down, [512, 512])] {
            made.matrix(m.name(b), Q8_0, size);
        }
        for n in Norm::ALL {
            made.floats(n.name(b), &[if matches!(n, Norm::Q | Norm::K) { 128 } else { 512 }], 1.0);
        }
    }
    let settings = [
        ("general.architecture", V::Str(shape::ARCH)),
        ("muse-glimmer.block_count", V::U32(4)),
        ("muse-glimmer.embedding_length", V::U32(512)),
        ("muse-glimmer.feed_forward_length", V::U32(512)),
        ("muse-glimmer.attention.head_count", V::U32(16)),
        ("muse-glimmer.attention.head_count_kv", V::U32(1)),
        ("muse-glimmer.attention.key_length", V::U32(128)),
        ("muse-glimmer.attention.value_length", V::U32(128)),
        ("muse-glimmer.attention.sliding_window_pattern", V::U32(2)),
        ("muse-glimmer.attention.sliding_window", V::U32(256)),
        ("muse-glimmer.attention.layer_norm_rms_epsilon", V::F32(1e-5)),
        ("muse-glimmer.context_length", V::U32(131_072)),
        ("muse-glimmer.rope.freq_base", V::F32(10_000.0)),
        ("muse-glimmer.logit_scale", V::F32(2.0)),
        ("muse-glimmer.final_logit_softcapping", V::F32(30.0)),
    ];
    made.file(path, &settings);
}

fn write_head(path: &Path) {
    use head::{Matrix as M, Norm};
    let mut made = Made { tensors: vec![], seed: 1000 };
    for b in 0..2 {
        for (m, size) in [(M::Q, [512, 512]), (M::K, [128, 512]), (M::V, [128, 512]), (M::O, [512, 512]), (M::Open, [512, 512]), (M::Up, [512, 512]), (M::Down, [512, 512]), (M::Mix, [128, 512]), (M::FeedMix, [128, 512])] {
            made.matrix(m.name(b), Q8_0, size);
        }
        for n in Norm::ALL {
            match n {
                Norm::Q | Norm::K => made.floats(n.name(b), &[128], 1.0),
                Norm::Base | Norm::FeedBase => made.floats(n.name(b), &[512, 2, 2], 0.0),
                _ => made.floats(n.name(b), &[512], 1.0),
            }
        }
    }
    [(M::Fuse, [512, 1024]), (M::Gate, [256, 512])].into_iter().for_each(|(m, size)| made.matrix(m.name(0), Q8_0, size));
    head::ENDS.iter().for_each(|name| made.floats(name.to_string(), &[512], 1.0));
    head::PAIRS.iter().for_each(|name| made.matrix(name.to_string(), Q4_K, [VOCAB, 256]));
    let settings = [
        ("general.architecture", V::Str(head::ARCH)),
        ("dflash.block_count", V::U32(2)),
        ("dflash.embedding_length", V::U32(512)),
        ("dflash.feed_forward_length", V::U32(512)),
        ("dflash.attention.head_count", V::U32(4)),
        ("dflash.attention.head_count_kv", V::U32(1)),
        ("dflash.attention.key_length", V::U32(128)),
        ("dflash.attention.sliding_window", V::U32(256)),
        ("dflash.attention.layer_norm_rms_epsilon", V::F32(1e-5)),
        ("dflash.context_length", V::U32(131_072)),
        ("dflash.rope.freq_base", V::F32(10_000.0)),
        ("dflash.block_size", V::U32(16)),
        ("dflash.conv_group_size", V::U32(16)),
        ("dflash.conv_kernel_size", V::U32(2)),
        ("dflash.selector_rank", V::U32(256)),
        ("dflash.selector_top_k", V::U32(16)),
        ("dflash.target_layers", V::I32s(&[1, 3])),
        ("tokenizer.ggml.mask_token_id", V::U32(7)),
    ];
    made.file(path, &settings);
}
