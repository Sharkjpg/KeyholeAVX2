//! The encoder whole, on the small made-up file: a picture's rows are the same bits however the work is cut, whoever computes and whatever goes
//! through the file with it; they are what the formulas say; and what cannot be done is an error that leaves the encoder ready.

use super::*;
use crate::mxfp4::half;
use crate::nemo::record::hash;
use crate::sources::testfile::dir;
use crate::vision::{Kind, compare, tests::png};

/// A picture of its own for each seed: a PNG.
fn picture(w: usize, h: usize, seed: usize) -> Vec<u8> {
    png(w, h, 3, &(0..3 * w * h).map(|i| ((i / 97 + seed) * (i % 89 + 3) * 31 % 256) as u8).collect::<Vec<u8>>())
}

fn held(files: &[Vec<u8>], cap: usize) -> Vec<([usize; 2], Vec<u8>)> {
    files.iter().map(|f| Kind::Muse.hold(f, cap).unwrap()).collect()
}

fn lent(held: &[([usize; 2], Vec<u8>)]) -> Vec<([usize; 2], &[u8])> {
    held.iter().map(|(grid, pixels)| (*grid, &pixels[..])).collect()
}

fn bits(rows: &[Vec<f32>]) -> Vec<u64> {
    rows.iter().map(|r| hash(r, &[])).collect()
}

/// Without a card, and with the one that the tests may use.
fn hands(gpu: &Option<Gpu>) -> Vec<Option<&Gpu>> {
    [None].into_iter().chain(gpu.iter().map(Some)).collect()
}

#[test]
fn rows_do_not_depend_on_how_the_work_is_cut() {
    let path = dir("muse-cut").join("small.gguf");
    tiny::write(&path, 256);
    let files = [picture(56, 28, 1), picture(100, 70, 2), picture(300, 500, 3), picture(1, 90, 4)];
    let held = held(&files, 400);
    assert_eq!(held.iter().map(|h| h.0).collect::<Vec<_>>(), [[2, 1], [3, 2], [11, 18], [1, 4]]);
    let gpu = Gpu::of_a_test();
    let mut want = None;
    for on in hands(&gpu) {
        for (slice, round) in [(1024, 80), (256, 80), (1024, 16), (64, 4)] {
            let mut vision = open(&path, on, 400).unwrap();
            assert_eq!(room(&path, 400).unwrap(), vision.encoder.memory);
            vision.encoder.cut(slice, round);
            let pictures = lent(&held);
            assert_eq!(vision.together(&[[2, 1], [3, 2], [11, 18], [1, 4]]), 4);
            let (all, _) = vision.encode(on, &pictures).unwrap();
            assert_eq!(all.iter().map(Vec::len).collect::<Vec<_>>(), [2, 6, 198, 4].map(|rows| 256 * rows));
            let alone: Vec<Vec<f32>> = pictures.iter().map(|p| vision.encode(on, &[*p]).unwrap().0.remove(0)).collect();
            assert_eq!(bits(&all), bits(&alone), "together and alone, slices of {slice}, rounds of {round}");
            assert_eq!(*want.get_or_insert(bits(&all)), bits(&all), "slices of {slice}, rounds of {round}, on a card: {}", on.is_some());
            assert!(all.iter().flatten().all(|v| v.is_finite()) && all[1][0] != all[1][256]);
        }
    }
}

/// The rows by a second writing of the whole encoder, in 64 bits, patch by patch as they lie in the picture: of pictures that go through the file
/// together, one of a single token, of one window, of many, strips either way.
#[test]
fn the_steps_make_the_encoder() {
    let path = dir("muse-whole").join("small.gguf");
    tiny::write(&path, 128);
    let files: Vec<Vec<u8>> = [(252, 168), (28, 28), (56, 56), (1, 700), (333, 17)].iter().map(|&(w, h)| picture(w, h, 9)).collect();
    let held = held(&files, 120);
    assert_eq!(held.iter().map(|h| h.0).collect::<Vec<_>>(), [[9, 6], [1, 1], [2, 2], [1, 25], [12, 1]]);
    let mut vision = open(&path, None, 120).unwrap();
    let mut all_pixels = vec![];
    let (rows, _) = vision.encode_watched(None, &lent(&held), &mut |what, _, v| if what == "pixels" { all_pixels.push(v.to_vec()) }).unwrap();

    let g = gguf::read(&path).unwrap();
    let raw = std::fs::read(&path).unwrap();
    let tensor = |name: &str| -> Vec<f64> {
        let t = &g.tensors[name];
        let bytes = &raw[t.offset as usize..][..t.bytes()];
        match t.typ {
            F32 => bytes.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).collect(),
            _ => bytes.chunks(34).flat_map(|b| b[2..].iter().map(|&c| half(u16::from_le_bytes([b[0], b[1]])) as f64 * (c as i8) as f64).collect::<Vec<_>>()).collect(),
        }
    };
    // W x, and its bias where the file has one.
    let times = |name: &str, x: &[f64], cols: usize| -> Vec<f64> {
        let (w, bias) = (tensor(&format!("{name}.weight")), g.tensors.contains_key(&format!("{name}.bias")).then(|| tensor(&format!("{name}.bias"))));
        x.chunks(cols).flat_map(|x| w.chunks(cols).enumerate().map(|(r, w)| w.iter().zip(x).map(|(w, x)| w * x).sum::<f64>() + bias.as_ref().map_or(0.0, |b| b[r])).collect::<Vec<f64>>()).collect()
    };
    let norm = |x: &[f64], name: &str| -> Vec<f64> {
        let (w, b) = (tensor(&format!("{name}.weight")), tensor(&format!("{name}.bias")));
        x.chunks(64).flat_map(|x| {
            let mean = x.iter().sum::<f64>() / 64.0;
            let f = (x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 64.0 + 1e-5).sqrt();
            x.iter().zip(&w).zip(&b).map(|((x, w), b)| (x - mean) / f * w + b).collect::<Vec<f64>>()
        }).collect()
    };
    let bent = |x: Vec<f64>| -> Vec<f64> { x.iter().map(|&v| kernels::gelu(v as f32) as f64).collect() };
    let (one, other, table) = (tensor("v.patch_embd.weight"), tensor("v.patch_embd.weight.1"), tensor("v.position_embd.weight"));
    for ((pixels, rows), (grid, _)) in all_pixels.iter().zip(&rows).zip(&held) {
        let [nx, ny] = *grid;
        let (gw, gh, n) = (2 * nx, 2 * ny, 4 * nx * ny);
        let mut x = vec![];
        for p in 0..n {
            let (r, c) = (p / gw, p % gw);
            let patch: Vec<f64> = (0..588).map(|i| pixels[((r * 14 + i % 196 / 14) * gw * 14 + c * 14 + i % 14) * 3 + i / 196] as f64).collect();
            // The table between its places' centres, held inside it.
            let at = |i: usize, n: usize| ((i as f64 + 0.5) * 4.0 / n as f64 - 0.5).clamp(0.0, 3.0);
            let (y, z) = (at(r, gh), at(c, gw));
            let (y0, z0) = (y.floor() as usize, z.floor() as usize);
            let place = |y: usize, z: usize, e: usize| table[(y.min(3) * 4 + z.min(3)) * 64 + e];
            for e in 0..64 {
                let (dy, dz) = (y - y0 as f64, z - z0 as f64);
                let learned = (1.0 - dy) * ((1.0 - dz) * place(y0, z0, e) + dz * place(y0, z0 + 1, e)) + dy * ((1.0 - dz) * place(y0 + 1, z0, e) + dz * place(y0 + 1, z0 + 1, e));
                x.push(patch.iter().enumerate().map(|(i, v)| v * (one[e * 588 + i] + other[e * 588 + i])).sum::<f64>() + learned);
            }
        }
        let mut x = norm(&x, "v.pre_ln");
        for b in 0..6 {
            let t = |name: &str| format!("v.blk.{b}.{name}");
            let y = norm(&x, &t("ln1"));
            let turned = |v: Vec<f64>| -> Vec<f64> {
                (0..v.len()).map(|i| {
                    let (p, e) = (i / 64, i % 16);
                    let place = if e < 8 { p % gw } else { p / gw } + 1;
                    let angle = place as f64 * 10000f64.powf(-((e % 8 / 2 * 2) as f64) / 8.0);
                    if e % 2 == 0 { v[i] * angle.cos() - v[i + 1] * angle.sin() } else { v[i - 1] * angle.sin() + v[i] * angle.cos() }
                }).collect()
            };
            let (q, k, v) = (turned(times(&t("attn_q"), &y, 64)), turned(times(&t("attn_k"), &y, 64)), times(&t("attn_v"), &y, 64));
            let window = |p: usize| [p / gw / 4, p % gw / 4];
            let mut a = vec![0f64; n * 64];
            for p in 0..n {
                let seen: Vec<usize> = (0..n).filter(|&j| b == 3 || b == 5 || window(j) == window(p)).collect();
                for h in 0..4 {
                    let of = |v: &[f64], p: usize| v[p * 64 + 16 * h..][..16].to_vec();
                    let e: Vec<f64> = seen.iter().map(|&j| (of(&q, p).iter().zip(of(&k, j)).map(|(q, k)| q * k).sum::<f64>() / 4.0).exp()).collect();
                    let all: f64 = e.iter().sum();
                    seen.iter().zip(&e).for_each(|(&j, e)| of(&v, j).iter().enumerate().for_each(|(i, v)| a[p * 64 + 16 * h + i] += e / all * v));
                }
            }
            x.iter_mut().zip(times(&t("attn_out"), &a, 64)).for_each(|(x, u)| *x += u);
            let hidden = bent(times(&t("ffn_up"), &norm(&x, &t("ln2")), 64));
            x.iter_mut().zip(times(&t("ffn_down"), &hidden, 128)).for_each(|(x, u)| *x += u);
        }
        let y = norm(&x, "v.post_ln");
        let mut merged = vec![];
        for t in 0..nx * ny {
            let corner = t / nx * 2 * gw + t % nx * 2;
            for c in 0..64 {
                merged.extend([corner, corner + 1, corner + gw, corner + gw + 1].map(|p| y[p * 64 + c]));
            }
        }
        let e = bent(times("mm.1", &bent(times("mm.0", &merged, 256)), 192));
        let want: Vec<f32> = times("mm.2", &e, 192).iter().map(|&v| v as f32).collect();
        let (all, ..) = compare(rows, &want, 128);
        assert!(rows.len() == want.len() && all < 5e-6, "{nx} x {ny} tokens: {all:e}");
    }
}

/// A file that ends before its weights do, pixels that are not the picture's: each an error in words, and the next picture is read as if nothing had
/// been.
#[test]
fn what_fails_leaves_the_encoder_ready() {
    let path = dir("muse-fails").join("small.gguf");
    tiny::write(&path, 64);
    let whole = std::fs::read(&path).unwrap();
    let (_, layout) = header(&path).unwrap();
    let held = held(&[picture(56, 56, 5)], 16);
    let gpu = Gpu::of_a_test();
    for on in hands(&gpu) {
        let mut vision = open(&path, on, 16).unwrap();
        let want = bits(&vision.encode(on, &lent(&held)).unwrap().0);
        let own = &held[0].1[..];
        for (pictures, says) in [(vec![([2, 3], own)], "is not one of"), (vec![([4, 4], own), ([2, 2], own)], "do not go through"), (vec![], "do not go through")] {
            let e = vision.encode(on, &pictures).map(|_| ()).unwrap_err().to_string();
            assert!(e.contains(says), "{e}");
        }
        // The read fails in the first block; in the second, with the first one's work under way; and in the fifth, which stands last in the file.
        for end in [layout.blocks[0][2].at + 100, layout.blocks[1][2].at + 500, layout.blocks[4][14].at + 200] {
            std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(end).unwrap();
            let e = vision.encode(on, &lent(&held)).map(|_| ()).unwrap_err();
            assert!(e.kind() == io::ErrorKind::UnexpectedEof && e.to_string().contains("small.gguf"), "{e}");
            std::fs::write(&path, &whole).unwrap();
            assert_eq!(bits(&vision.encode(on, &lent(&held)).unwrap().0), want);
        }
    }
}

#[test]
fn a_file_that_does_not_fit_is_refused_by_its_header() {
    let path = dir("muse-header").join("small.gguf");
    for (key, v, says) in [
        ("clip.vision.embedding_length", 96, "sizes are not ones"),
        ("clip.vision.attention.head_count", 16, "sizes are not ones"),
        ("clip.vision.patch_size", 16, "patches of 14"),
        ("clip.vision.projection_dim", 128, "mm.2.weight is Q8_0 [192, 64], where the encoder reads Q8_0 [192, 128]"),
        ("clip.vision.feed_forward_length", 192, "ffn_up.weight is Q8_0 [64, 128], where the encoder reads Q8_0 [64, 192]"),
        ("clip.vision.block_count", 7, "no tensor v.blk.6.ln1.weight"),
    ] {
        tiny::write_with(&path, 64, &[(key, v)]);
        let e = header(&path).map(|_| ()).unwrap_err().to_string();
        assert!(e.contains(says) && e.contains("small.gguf"), "{e}");
    }
    tiny::write(&path, 64);
    let (sizes, layout) = header(&path).unwrap();
    assert_eq!((sizes.blocks, sizes.side, sizes.middle, sizes.eps), (6, 4, 192, 1e-5));
    assert_eq!((0..6).map(|b| sizes.whole(b)).collect::<Vec<_>>(), [false, false, false, true, false, true]);
    // Each tensor of a block has its place in the memory, one behind another, whatever the file's order.
    assert!(layout.block.windows(2).all(|two| two[0].at + two[0].bytes <= two[1].at && two[1].at % ALIGN == 0));
    assert!(layout.blocks.iter().all(|b| b.iter().zip(&layout.block).all(|(span, place)| span.to == place.at && span.bytes <= place.bytes)));
    let of = crate::vision::header(&path).unwrap();
    assert_eq!((of.kind, of.width), (Kind::Muse, 64));
}

/// What is kept of a picture: its size by the rule, its pixels by Pillow's Lanczos, transparent ground as white.
#[test]
fn a_picture_is_held_as_its_pixels() {
    let rgb: Vec<u8> = (0..3 * 56 * 28).map(|i| (i * 37 % 256) as u8).collect();
    assert_eq!(hold(&png(56, 28, 3, &rgb), 1024), Some(([2, 1], rgb)));
    let (grid, pixels) = hold(&png(100, 70, 4, &[10, 20, 30, 0].repeat(7000)), 1024).unwrap();
    assert!(grid == [3, 2] && pixels.len() == 3 * 84 * 56 && pixels.iter().all(|&v| v == 255));
    assert_eq!(hold(b"no picture", 1024), None);
}
