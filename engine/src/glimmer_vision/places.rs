//! Where a picture's patches stand: its size in tokens, the order that its patches go through the encoder in, and what each has by its place, of the
//! learned table and of the turning.

use crate::lanes::Shared;
use crate::pixtral::encoder::Laid;
use crate::pixtral::size::UNIT;

/// The base of the turning's wavelengths. No setting of the file says it.
const BASE: f64 = 10000.0;

/// The tokens across and down of a picture of `w` by `h` pixels, at most `most` of them: of the whole numbers beside each side's own the pair whose
/// shape is nearest to the picture's, and of two that are as near the larger. That is llama.cpp's rule (`muse_glimmer_grid_size`), but for a strip
/// thinner than a token and longer than `most` of them: here it is cut to those, there it goes past them.
pub fn target(w: usize, h: usize, most: usize) -> [usize; 2] {
    let (w, h, most) = (w.max(1) as f64, h.max(1) as f64, most.max(1) as f64);
    let (mut down, mut across) = (h / UNIT as f64, w / UNIT as f64);
    let ratio = across / down;
    if down * across > most {
        down = (most / ratio).sqrt();
        across = down * ratio;
    }
    let mut best: Option<([f64; 2], f64)> = None;
    for ny in [down.floor(), down.ceil()] {
        for nx in [across.floor(), across.ceil()] {
            let off = (ny / nx - h / w).abs();
            if ny >= 1.0 && nx >= 1.0 && ny * nx <= most && best.is_none_or(|(b, least)| off < least || off == least && ny * nx > b[0] * b[1]) {
                best = Some(([nx, ny], off));
            }
        }
    }
    best.map_or(if across < 1.0 { [1.0, most] } else { [most, 1.0] }, |b| b.0).map(|n| n as usize)
}

/// The patches of a picture of so many across and down in their order, each [row, column]: window behind window, a window's line by line, the
/// windows squares of `side` patches counted from the picture's corner, or what its edges leave of them. And the windows.
pub fn windows([across, down]: [usize; 2], side: usize) -> (Vec<[usize; 2]>, Vec<Laid>) {
    let (mut order, mut windows) = (Vec::with_capacity(across * down), vec![]);
    for top in (0..down).step_by(side) {
        for left in (0..across).step_by(side) {
            let (high, wide) = (side.min(down - top), side.min(across - left));
            windows.push(Laid { across: wide, patches: high * wide, first: order.len() });
            order.extend((0..high * wide).map(|i| [top + i / wide, left + i % wide]));
        }
    }
    (order, windows)
}

/// The rows of the learned table, [side * side][width] line by line, for the patches `order` of a picture of so many across and down: bilinear
/// between the centres of its places.
pub fn resampled(table: &[f32], side: usize, [across, down]: [usize; 2], order: &[[usize; 2]]) -> Vec<f32> {
    let width = table.len() / (side * side);
    let taps = |i: usize, n: usize| {
        let at = (i as f64 + 0.5) * side as f64 / n as f64 - 0.5;
        let near = |v: f64| v.clamp(0.0, (side - 1) as f64) as usize;
        let low = near(at.floor());
        (low, near(at.floor() + 1.0), (at - low as f64).clamp(0.0, 1.0))
    };
    let mut out = vec![0f32; order.len() * width];
    let to = Shared(out.as_mut_ptr());
    crate::cpu::run(order.len(), &|p| {
        let ((y0, y1, dy), (x0, x1, dx)) = (taps(order[p][0], down), taps(order[p][1], across));
        let parts = [(y0, x0, (1.0 - dx) * (1.0 - dy)), (y0, x1, dx * (1.0 - dy)), (y1, x0, (1.0 - dx) * dy), (y1, x1, dx * dy)];
        let [a, b, c, d] = parts.map(|(y, x, by)| (&table[(y * side + x) * width..][..width], by as f32));
        // Safety: a row of its own for each task.
        let out = unsafe { std::slice::from_raw_parts_mut(to.at(p * width), width) };
        for (i, o) in out.iter_mut().enumerate() {
            *o = a.0[i] * a.1 + b.0[i] * b.1 + c.0[i] * c.1 + d.0[i] * d.1;
        }
    });
    out
}

/// By what each patch turns its queries and keys: [patch][head], a cosine and a sine for each pair of neighbours. Pair i of a head's first half turns
/// by the patch's column / BASE^(4 i / head), pair i of the second by its row, both counted from 1. In 64 bits, then rounded to 32.
pub fn turns(order: &[[usize; 2]], head: usize) -> Vec<f32> {
    let half = head / 2;
    let places = order.iter().flatten().max().map_or(0, |most| most + 1);
    let table: Vec<f32> = (1..=places).flat_map(|place| (0..half / 2).flat_map(move |i| {
        let angle = place as f64 * BASE.powf(-((2 * i) as f64) / half as f64);
        [angle.cos() as f32, angle.sin() as f32]
    })).collect();
    order.iter().flat_map(|&[r, c]| [c, r]).flat_map(|place| &table[place * half..][..half]).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixtral::kernels::in_windows;

    /// The sizes of `lab/glimmer_vision.py`'s `target`.
    #[test]
    fn sizes_are_the_references() {
        for (w, h, most, to) in SIZES {
            assert_eq!(target(w, h, most), to, "{w} x {h}, {most} tokens at most");
        }
        assert_eq!((target(0, 5, 1024), target(5, 0, 1024)), ([1, 1], [1, 1]));
    }

    #[test]
    fn no_picture_is_past_its_limit() {
        for most in [1, 2, 7, 64, 1024, 1536, 4096] {
            for (w, h) in [(1, 1), (1, 9000), (9000, 1), (27, 31), (55, 9), (1366, 768), (4032, 3024), (100_000, 30), (30, 100_000), (977, 31)] {
                let [nx, ny] = target(w, h, most);
                assert!(nx >= 1 && ny >= 1 && nx * ny <= most, "{w} x {h}, {most} at most: {nx} x {ny}");
            }
        }
    }

    #[test]
    fn patches_go_window_by_window() {
        for grid in [[10, 6], [4, 4], [2, 2], [32, 34], [84, 48], [2, 90]] {
            for side in [4, 32] {
                let (order, windows) = windows(grid, side);
                let mut next = 0;
                for w in &windows {
                    let own = &order[w.all()];
                    assert!(w.first == next && w.patches % 4 == 0 && w.patches % w.across == 0 && own.iter().all(|[r, c]| [r / side, c / side] == [own[0][0] / side, own[0][1] / side]));
                    next += w.patches;
                }
                assert_eq!(next, grid[0] * grid[1]);
                assert!(order.iter().enumerate().all(|(i, &place)| in_windows(place, grid, side) == i), "{grid:?} by {side}");
            }
        }
    }

    /// A table is itself at its own size, and at twice that a patch lies a quarter of the way from one of its places to the next.
    #[test]
    fn the_table_is_read_between_its_centres() {
        let table: Vec<f32> = (0..4 * 4 * 3).map(|i| (i * i % 47) as f32).collect();
        let order = |grid| windows(grid, 64).0;
        assert_eq!(resampled(&table, 4, [4, 4], &order([4, 4])), table);
        let twice = resampled(&table, 4, [8, 8], &order([8, 8]));
        let row = |v: &[f32], i: usize| v[3 * i..][..3].to_vec();
        for (patch, place) in [(0, 0), (7, 3), (56, 12), (63, 15)] {
            assert_eq!(row(&twice, patch), row(&table, place));
        }
        assert_eq!(row(&twice, 1), (0..3).map(|c| 0.75 * table[c] + 0.25 * table[3 + c]).collect::<Vec<_>>());
        assert_eq!(row(&twice, 8), (0..3).map(|c| 0.75 * table[c] + 0.25 * table[12 + c]).collect::<Vec<_>>());
    }

    #[test]
    fn columns_turn_the_first_half_and_rows_the_second() {
        let t = turns(&[[0, 0], [2, 5]], 96);
        assert_eq!(t.len(), 2 * 96);
        for (patch, pair, place, power) in [(0, 0, 1.0, 0.0), (1, 0, 6.0, 0.0), (1, 5, 6.0, 10.0), (1, 24, 3.0, 0.0), (1, 47, 3.0, 46.0)] {
            let angle: f64 = place * 10000f64.powf(-power / 48.0);
            assert_eq!(t[patch * 96 + 2 * pair..][..2], [angle.cos() as f32, angle.sin() as f32], "patch {patch}, pair {pair}");
        }
    }

    const SIZES: [(usize, usize, usize, [usize; 2]); 105] = [
        (1, 1, 16, [1, 1]), (1, 1, 256, [1, 1]), (1, 1, 1024, [1, 1]), (1, 1, 1536, [1, 1]), (1, 1, 4096, [1, 1]), (28, 28, 16, [1, 1]), (28, 28, 256, [1, 1]),
        (28, 28, 1024, [1, 1]), (28, 28, 1536, [1, 1]), (28, 28, 4096, [1, 1]), (56, 28, 16, [2, 1]), (56, 28, 256, [2, 1]), (56, 28, 1024, [2, 1]),
        (56, 28, 1536, [2, 1]), (56, 28, 4096, [2, 1]), (64, 64, 16, [3, 3]), (64, 64, 256, [3, 3]), (64, 64, 1024, [3, 3]), (64, 64, 1536, [3, 3]),
        (64, 64, 4096, [3, 3]), (100, 70, 16, [3, 2]), (100, 70, 256, [3, 2]), (100, 70, 1024, [3, 2]), (100, 70, 1536, [3, 2]), (100, 70, 4096, [3, 2]),
        (224, 224, 16, [4, 4]), (224, 224, 256, [8, 8]), (224, 224, 1024, [8, 8]), (224, 224, 1536, [8, 8]), (224, 224, 4096, [8, 8]), (300, 200, 16, [5, 3]),
        (300, 200, 256, [11, 7]), (300, 200, 1024, [11, 7]), (300, 200, 1536, [11, 7]), (300, 200, 4096, [11, 7]), (448, 112, 16, [8, 2]), (448, 112, 256, [16, 4]),
        (448, 112, 1024, [16, 4]), (448, 112, 1536, [16, 4]), (448, 112, 4096, [16, 4]), (390, 844, 16, [2, 5]), (390, 844, 256, [11, 23]), (390, 844, 1024, [14, 30]),
        (390, 844, 1536, [14, 30]), (390, 844, 4096, [14, 30]), (640, 384, 16, [5, 3]), (640, 384, 256, [20, 12]), (640, 384, 1024, [23, 14]),
        (640, 384, 1536, [23, 14]), (640, 384, 4096, [23, 14]), (1000, 1400, 16, [3, 4]), (1000, 1400, 256, [13, 18]), (1000, 1400, 1024, [27, 37]),
        (1000, 1400, 1536, [33, 46]), (1000, 1400, 4096, [36, 50]), (1240, 1754, 16, [3, 4]), (1240, 1754, 256, [13, 19]), (1240, 1754, 1024, [26, 38]),
        (1240, 1754, 1536, [33, 46]), (1240, 1754, 4096, [44, 62]), (1280, 800, 16, [5, 3]), (1280, 800, 256, [20, 12]), (1280, 800, 1024, [40, 25]),
        (1280, 800, 1536, [45, 28]), (1280, 800, 4096, [45, 28]), (1366, 768, 16, [5, 3]), (1366, 768, 256, [21, 12]), (1366, 768, 1024, [42, 24]),
        (1366, 768, 1536, [48, 27]), (1366, 768, 4096, [48, 27]), (1920, 1080, 16, [5, 3]), (1920, 1080, 256, [21, 12]), (1920, 1080, 1024, [42, 24]),
        (1920, 1080, 1536, [52, 29]), (1920, 1080, 4096, [69, 39]), (2560, 1440, 16, [5, 3]), (2560, 1440, 256, [21, 12]), (2560, 1440, 1024, [42, 24]),
        (2560, 1440, 1536, [52, 29]), (2560, 1440, 4096, [85, 48]), (3000, 20, 16, [16, 1]), (3000, 20, 256, [108, 1]), (3000, 20, 1024, [108, 1]),
        (3000, 20, 1536, [108, 1]), (3000, 20, 4096, [108, 1]), (20, 3000, 16, [1, 16]), (20, 3000, 256, [1, 108]), (20, 3000, 1024, [1, 108]),
        (20, 3000, 1536, [1, 108]), (20, 3000, 4096, [1, 108]), (4032, 3024, 16, [4, 3]), (4032, 3024, 256, [18, 14]), (4032, 3024, 1024, [36, 27]),
        (4032, 3024, 1536, [45, 34]), (4032, 3024, 4096, [73, 55]), (1, 4000, 16, [1, 16]), (1, 4000, 256, [1, 143]), (1, 4000, 1024, [1, 143]),
        (1, 4000, 1536, [1, 143]), (1, 4000, 4096, [1, 143]), (90000, 30, 16, [16, 1]), (90000, 30, 256, [256, 1]), (90000, 30, 1024, [1024, 1]),
        (90000, 30, 1536, [1536, 1]), (90000, 30, 4096, [3214, 1]),
    ];
}
