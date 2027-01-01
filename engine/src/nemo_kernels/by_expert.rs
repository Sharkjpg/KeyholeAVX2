//! The routed experts of a long run, by expert: `up` with the activation, `down`, both in order U. Where `super::experts` reads an
//! expert's weights anew for each position that picked it, a workgroup here reads them once for several of its positions.
//!
//! The CPU says what to compute: a **pair** is a row of the run and the row of the outputs that is its pick's, a **column** up to
//! `DEEP` pairs of one expert, a **helping** up to `COLUMNS` columns, whose hidden values lie one behind another in the order of
//! their pairs. An expert of more pairs takes several columns, in one helping or in several. The text is the product's
//! (`super::products`) for a column's expert and its pairs' vectors, so each output has the bits that the kernels by position give it.
//!
//! Where an expert's columns have pairs enough together their last matrix goes without the hidden values that are 0 (`super::zeros`): the
//! helping then has them as a **wide column** too, and `down` passes over them.

use super::experts::Two;
use super::products::{self, Around, End, Shape, Weights};
use super::{Access, Bound, Kernel, zeros};
use crate::lanes::{Matrix, product_all};
use crate::mma::rounded;
use crate::nemo::shape::Moe;
use std::sync::Arc;

/// Columns of a helping, and pairs of a column.
pub const COLUMNS: usize = 128;
pub const DEEP: usize = 16;
/// Pairs of a column of the 16-bit kernels (`up_sixteen`, `down_sixteen`).
pub const SIXTEEN_DEEP: usize = 64;
/// Wide columns of a helping.
pub const WIDE_COLUMNS: usize = 32;

/// How a workgroup divides a column. T multiply-adds a second of `up` and `down` on an RX 7900 GRE (`kbench nemo experts`), for 80 experts
/// of 16 positions each and for 128 of three: this shape 10.0 and 7.8, 2.3 and 2.0; `ahead` 10.5 and 5.6, 2.3 and 1.7; `Many` of 8
/// 9.5 and 5.6, 2.8 and 1.8; `Halves(8, 4)` 3.3 and 4.0, 2.4 and 2.1.
pub const SHAPE: Shape = Shape::Many { positions: 16, ahead: false };

/// The shape for a packing, of `SHAPE`'s rows and positions. In ggml's packings all units of a sum are asked for ahead:
/// on 80 experts of 16 positions `down` makes 7.3 T multiply-adds a second so for 3.4 in IQ3_S, 6.7 for 5.9 in IQ3_XXS, 6.4 for 3.6 in IQ2_S, 6.7 for
/// 4.8 in IQ2_XS and 7.6 for 6.8 in IQ2_XXS, and `up` 10.0 to 11.3 either way (`kbench nemo helpings`).
pub fn shape(weights: Weights) -> Shape {
    let Shape::Many { positions, .. } = SHAPE else { unreachable!("a thread a row") };
    Shape::Many { positions, ahead: matches!(weights, Weights::Kq(_)) }
}

/// How a stage's helpings are laid out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Laid {
    /// In columns of `DEEP` pairs.
    Narrow,
    /// And with wide columns beside them, where experts have pairs enough (`super::zeros`).
    Wide,
    /// In columns of `SIXTEEN_DEEP` pairs, for the 16-bit kernels.
    Sixteen,
}

impl Laid {
    pub fn deep(self) -> usize {
        if self == Laid::Sixteen { SIXTEEN_DEEP } else { DEEP }
    }

    /// The pairs' places that a column of so many takes: the 16-bit kernels take whole tiles of 16.
    pub fn places(self, pairs: usize) -> usize {
        if self == Laid::Sixteen { pairs.next_multiple_of(TILE) } else { pairs }
    }
}

/// Pairs of a tile (`products::halve`).
const TILE: usize = 16;

/// A row of the run, and the row of the outputs [row of the run][pick] where its result goes.
pub type Pair = [u32; 2];

/// Words of a helping with room for so many pairs: the columns, [the expert's slot (`super::experts`), its first pair, its pairs, whether a wide
/// column has them; in `Laid::Sixteen` the places of all columns' pairs in the first one] each; the wide columns, [the slot, its first pair, its pairs, its first squad (`super::zeros`)]; then the pairs.
pub const fn words(pairs: usize) -> usize {
    4 * (COLUMNS + WIDE_COLUMNS) + 2 * pairs
}

/// Writes a helping: of each column its expert's slot and its pairs, an expert's columns one behind another and full but for the last. With `wide` those
/// that have pairs enough together stand as wide columns too.
pub fn fill<'a>(helping: &mut [u32], columns: impl IntoIterator<Item = (u32, &'a [Pair])>, laid: Laid) {
    let (heads, pairs) = helping.split_at_mut(4 * (COLUMNS + WIDE_COLUMNS));
    let (mut all, mut first, mut used) = ([0; 4 * (COLUMNS + WIDE_COLUMNS)], 0, 0);
    for (n, (slot, own)) in columns.into_iter().enumerate() {
        assert!(n < COLUMNS && (1..=laid.deep()).contains(&own.len()), "column {n} of {} pairs", own.len());
        all[4 * n..][..3].copy_from_slice(&[slot, first as u32, own.len() as u32]);
        let places = laid.places(own.len());
        pairs[2 * first..][..2 * own.len()].copy_from_slice(own.as_flattened());
        // What is left of its last tile has the last pair again: a row that there is, for the kernel that brings the tiles' inputs.
        pairs[2 * (first + own.len())..][..2 * (places - own.len())].as_chunks_mut::<2>().0.fill(own[own.len() - 1]);
        (first, used) = (first + places, n + 1);
    }
    if laid == Laid::Sixteen {
        all[3] = first as u32;
    }
    let (narrow, broad) = all.split_at_mut(4 * COLUMNS);
    let (mut broad, mut squads) = (broad.chunks_exact_mut(4), 0);
    let whole = |c: &[u32]| c[2] as usize == DEEP;
    let experts = narrow[..4 * used].as_chunks_mut::<4>().0.chunk_by_mut(|a, b| a[0] == b[0] && whole(a));
    for some in experts.flat_map(|expert| expert.chunks_mut(zeros::WIDE / DEEP)) {
        let count: u32 = some.iter().map(|c| c[2]).sum();
        if laid != Laid::Wide || (count as usize) < zeros::LEAST {
            continue;
        }
        let Some(to) = broad.next() else { break };
        to.copy_from_slice(&[some[0][0], some[0][1], count, squads]);
        squads += count.div_ceil(8);
        some.iter_mut().for_each(|c| c[3] = 1);
    }
    heads.copy_from_slice(&all); // in one go, and the columns not used too: the memory may be one the CPU only writes well
}

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`, of which nothing is read | uniform |
/// | 1 | experts | read |
/// | 2 | a helping (`fill`) | read |
/// | 3 | z, [row of the run][latent] | read |
/// | 4 | hidden values, [pair][ff] | write |
///
/// Dispatch `groups(m.ff, shape)`.
pub fn up(m: Moe, of: Two, shape: Shape) -> Kernel {
    half(m, of, shape, false)
}

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`, of which nothing is read | uniform |
/// | 1 | experts | read |
/// | 2 | the helping | read |
/// | 3 | hidden values, [pair][ff] | read |
/// | 4 | each pick's output, [row of the run][pick][latent] | write |
///
/// Dispatch `groups(m.latent, shape)`.
pub fn down(m: Moe, of: Two, shape: Shape) -> Kernel {
    half(m, of, shape, true)
}

fn half(m: Moe, of: Two, shape: Shape, down: bool) -> Kernel {
    use Access::*;
    let weights = of[down as usize];
    assert!(![Shape::Row, Shape::Shared].contains(&shape) && DEEP % shape.positions() == 0, "{shape:?} for columns of {DEEP}");
    let (name, rows, cols, end) = if down { ("down", m.latent, m.ff, End::Plain) } else { ("up", m.ff, m.latent, End::Phi) };
    let at = if down { products::bytes(of[0], m.ff, m.latent) } else { 0 };
    let text = products::text(weights, rows, cols, end, shape, Around {
        bindings: &format!(
            "@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> helping: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

fn pair(k: u32) -> vec2<u32> {{
    let two = helping[{}u + k / 2u];
    return select(two.xy, two.zw, k % 2u == 1u);
}}
",
            COLUMNS + WIDE_COLUMNS
        ),
        place: &format!(
            "    let column = helping[group.z]; // the expert's slot, its first pair, its pairs, whether a wide column has them
    let first = group.x * T;
    if (first >= column.z{}) {{
        return;
    }}
    let tile = group.y;
    let m = column.x + {}u;
    for (var t = 0u; t < T; t++) {{
        let k = column.y + min(first + t, column.z - 1u); // past the column its last pair again, and not written
        xb[t] = {} * UNITS * 8u;
    }}
",
            if down { " || column.w != 0u" } else { "" },
            at / 16,
            if down { "k" } else { "pair(k).x" }
        ),
        write: &format!(
            "        let t = first + s % T;
        if (t < column.z) {{
            y[{} * ROWS + r] = #END#;
        }}
",
            if down { "pair(column.y + t).y" } else { "(column.y + t)" }
        ),
        vector: "",
        there: "",
    });
    let twin = move |b: &Bound, _: [u32; 3]| {
        let (heads, pairs) = b.u32s(2).split_at(4 * (COLUMNS + WIDE_COLUMNS));
        for column in heads[..4 * COLUMNS].chunks_exact(4).filter(|c| c[2] > 0 && !(down && c[3] > 0)) {
            let [slot, first, count] = [0, 1, 2].map(|i| column[i] as usize);
            let own = first..first + count;
            let x: Vec<f32> = own.clone().flat_map(|k| &b.f32s(3)[if down { k } else { pairs[2 * k] as usize } * cols..][..cols]).copied().collect();
            let mut y = vec![0.0; count * rows];
            let matrix = &b.bytes(1)[16 * slot + at..][..products::bytes(weights, rows, cols)];
            product_all(&Matrix::split(weights.kind(), rows, cols, matrix), count, &x, &mut y, end == End::Phi);
            for (k, y) in own.zip(y.chunks_exact(rows)) {
                let to = if down { pairs[2 * k + 1] as usize } else { k };
                // Safety: this call alone writes, one row after another.
                unsafe { b.f32s_mut(4, to * rows..(to + 1) * rows) }.copy_from_slice(y);
            }
        }
    };
    Kernel { name: format!("helping {name} {of:?} {rows}x{cols} {} {shape:?}", m.used), text, constants: vec![], access: vec![Uniform, Read, Read, Read, Write], twin: Arc::new(twin) }
}

/// NOT the same bits: `up` in 16 bits on AMD's matrix units (`mma::rounded`, KEYHOLE_READ16), for a helping laid as `Laid::Sixteen`.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | the helping's columns | read |
/// | 1 | experts | read |
/// | 2 | the pairs' z, what `gather` left for this packing | read |
/// | 3 | hidden values as 16-bit floats, laid for `down`'s packing, by tiles of 16 pairs | write |
/// | 4 | the helping's pairs | read |
///
/// Dispatch `sixteen_groups(m.ff)`.
pub fn up_sixteen(m: Moe, of: Two) -> Kernel {
    in_sixteen(m, of, false)
}

/// `down` likewise: binding 2 what `up_sixteen` left, binding 3 each pick's output, [row of the run][pick][latent]. Dispatch `sixteen_groups(m.latent)`.
pub fn down_sixteen(m: Moe, of: Two) -> Kernel {
    in_sixteen(m, of, true)
}

/// Whether both of a stage's matrices have such kernels.
pub fn takes_sixteen(m: Moe, of: Two) -> bool {
    m.latent % 256 == 0 && m.ff % 256 == 0 && of.into_iter().all(|w| products::in_sixteen(w).is_some())
}

/// The z of a helping's pairs as `products::halve` lays rows, for `up` or its tables: each column's groups read them once for every 64 rows of the matrix,
/// and from the rows of the run, which lie anywhere, each thread would ask for a line of the card's cache of its own.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | the helping's columns | read |
/// | 1 | its pairs | read |
/// | 2 | z, [row of the run][latent] | read |
/// | 3 | the pairs', by tiles | write |
///
/// Dispatch `products::tiled_groups(latent, pairs)`, for as many as a helping has room for.
pub fn gather(latent: usize, tables: bool) -> Kernel {
    use Access::*;
    let text = format!(
        "{}
@group(0) @binding(0) var<storage, read> columns: array<vec4<u32>, {COLUMNS}>;
@group(0) @binding(1) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> halves: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    if (group.y * 16u >= columns[0].w) {{
        return;
    }}
    let eight = group.x * 16u + lane % 16u;
    let at = pairs[group.y * 16u + lane / 16u].x * {}u;
{}    halves[(group.y * {}u + eight) * 16u + lane / 16u] = four;
}}
",
        rounded::NEAREST,
        latent / 4,
        products::eight_text(tables),
        latent / 8,
    );
    Kernel { name: format!("gather {latent}{}", if tables { " for tables" } else { "" }), text, constants: vec![], access: vec![Read, Read, Read, Write], twin: Arc::new(|_, _| unreachable!("16-bit kernels run on the card alone")) }
}

fn in_sixteen(m: Moe, of: Two, down: bool) -> Kernel {
    use Access::*;
    let packing = products::in_sixteen(of[down as usize]).expect("a packing with 16-bit kernels");
    let at = if down { products::bytes(of[0], m.ff, m.latent) } else { 0 };
    let (name, rows, cols) = if down { ("down", m.latent, m.ff) } else { ("up", m.ff, m.latent) };
    let text = rounded::pairs_marker(packing, rows, cols, at / 16, (!down).then(|| products::by_tables(of[1])));
    Kernel { name: format!("sixteen {name} {of:?} {rows}x{cols} {}", m.used), text, constants: vec![], access: vec![Read, Read, Read, Write, Read], twin: Arc::new(|_, _| unreachable!("16-bit kernels run on the card alone")) }
}

/// (tiles of the matrix's rows, columns): those that read a column's inputs stand beside each other.
pub fn sixteen_groups(rows: usize) -> [u32; 3] {
    [rows.div_ceil(64) as u32, COLUMNS as u32, 1]
}

/// (the parts of a column that a workgroup serves, tiles of the matrix's rows, columns): those that read the same weights run side by
/// side and find them in the card's cache. With the columns first `down` took twice as long on 80 experts, which fill that cache.
pub fn groups(rows: usize, shape: Shape) -> [u32; 3] {
    [(DEEP / shape.positions()) as u32, rows.div_ceil(shape.rows()) as u32, COLUMNS as u32]
}

#[cfg(test)]
mod tests {
    use super::super::experts;
    use super::super::products::made::{PACKED, matrix, vectors};
    use super::super::testing::{Room, floats, text_is_sound};
    use super::super::{NONE, Pos, picked_words};
    use super::*;
    use crate::gpu::Gpu;
    use crate::nemo::shape::Shape as Model;

    /// What stands where a kernel writes nothing.
    const LEFT: u32 = 0x7fc0_1234;
    const PAIRS: usize = 1280;
    const ALL: [Shape; 4] = [Shape::Halves(8, 4), Shape::Many { positions: 8, ahead: false }, SHAPE, Shape::Many { positions: 16, ahead: true }];
    /// Positions that picked each expert, by its slot.
    const PICKED: [usize; 7] = [1, 3, 4, 5, 16, 17, 1281];

    fn moe(latent: usize, ff: usize) -> Moe {
        Moe { latent, ff, used: 3, ..Model::small(6).moe }
    }

    /// Where expert `e` begins, as the kernels are told.
    fn place(m: Moe, of: Two, e: usize) -> u32 {
        (e * experts::bytes(m, of) / 16) as u32
    }

    fn weights(m: Moe, of: Two) -> Vec<u32> {
        (0..PICKED.len() as u64).flat_map(|s| [matrix(of[0], m.ff, m.latent, 2 * s + 1), matrix(of[1], m.latent, m.ff, 2 * s + 2)]).flatten().collect()
    }

    /// The rows' picks: the last expert is every row's second, the others are the first of rows here and there.
    fn picks(m: Moe, of: Two) -> (Vec<u32>, Vec<Vec<Pair>>) {
        let count = PICKED[6];
        let (mut picked, mut pairs) = (vec![NONE; count * picked_words(m.used)], vec![vec![]; PICKED.len()]);
        let mut pick = |row: usize, j: usize, e: usize| {
            picked[row * picked_words(m.used) + 2 * m.used + j] = place(m, of, e);
            pairs[e].push([row as u32, (row * m.used + j) as u32]);
        };
        (0..count).for_each(|row| pick(row, 1, 6));
        let mut row = 5;
        for (e, &rows) in PICKED[..6].iter().enumerate() {
            for _ in 0..rows {
                pick(row % count, if row % 2 == 0 { 0 } else { 2 }, e);
                row += 27;
            }
        }
        (picked, pairs)
    }

    /// Every pair in helpings of `PAIRS` pairs and `COLUMNS` columns at most, an expert's in several.
    fn helpings(m: Moe, of: Two, pairs: &[Vec<Pair>]) -> Vec<Vec<u32>> {
        let columns: Vec<(u32, &[Pair])> = pairs.iter().enumerate().flat_map(|(e, own)| own.chunks(DEEP).map(move |c| (place(m, of, e), c))).collect();
        columns
            .chunks(PAIRS / DEEP)
            .map(|some| {
                let mut helping = vec![0xdead; words(PAIRS)];
                fill(&mut helping, some.iter().copied(), Laid::Narrow);
                helping
            })
            .collect()
    }

    /// The outputs by position, by the kernels that serve a written token.
    fn by_position(m: Moe, of: Two, experts: &[u32], picked: &[u32], z: &[f32]) -> Vec<u32> {
        let count = PICKED[6];
        let pos = Pos { pos: 0, count: count as u32, ..Pos::default() };
        let mut up = Room::new(pos, [experts.to_vec(), picked.to_vec(), floats(z), vec![0; count * m.used * m.ff]]);
        up.twin(&experts::up(m, of), experts::groups(m, of, false, count));
        let mut down = Room::new(pos, [experts.to_vec(), picked.to_vec(), up.0.pop().unwrap(), vec![LEFT; count * m.used * m.latent]]);
        down.twin(&experts::down(m, of), experts::groups(m, of, true, count));
        down.0.pop().unwrap()
    }

    /// The outputs by expert, on the card (every kernel held to its twin) or on the twin.
    fn by_expert(m: Moe, of: Two, shape: Shape, experts: &[u32], pairs: &[Vec<Pair>], z: &[f32], gpu: Option<&Gpu>) -> Vec<u32> {
        let run = |kernel: Kernel, room: Vec<Vec<u32>>, groups: [u32; 3]| {
            let mut twin = Room::new(Pos::default(), room);
            let mut card = twin.clone();
            twin.twin(&kernel, groups);
            if let Some(gpu) = gpu {
                card.card(gpu, &kernel, groups);
                assert!(card == twin, "{}", kernel.name);
            }
            twin.0.pop().unwrap()
        };
        let mut outs = vec![LEFT; PICKED[6] * m.used * m.latent];
        for helping in helpings(m, of, pairs) {
            let hidden = run(up(m, of, shape), vec![experts.to_vec(), helping.clone(), floats(z), vec![LEFT; PAIRS * m.ff]], groups(m.ff, shape));
            outs = run(down(m, of, shape), vec![experts.to_vec(), helping, hidden, outs], groups(m.latent, shape));
        }
        outs
    }

    #[test]
    fn the_texts_make_kernels() {
        for m in [Model::nano().moe, Model::small(6).moe] {
            for shape in ALL {
                text_is_sound(&up(m, [Weights::Mxfp4; 2], shape));
                text_is_sound(&down(m, [Weights::Mxfp4; 2], shape));
            }
        }
        assert_eq!((groups(4096, ALL[0]), groups(768, SHAPE)), ([4, 256, 128], [1, 12, 128]));
    }

    #[test]
    fn a_helping() {
        let mut helping = vec![9; words(4)];
        fill(&mut helping, [(7, &[[1, 2]][..]), (3, &[[5, 6], [8, 9]][..])], Laid::Wide);
        assert_eq!(helping[..12], [7, 0, 1, 0, 3, 1, 2, 0, 0, 0, 0, 0]);
        assert_eq!(helping[4 * COLUMNS..], [&[0; 4 * WIDE_COLUMNS][..], &[1, 2, 5, 6, 8, 9, 9, 9]].concat());
    }

    /// An expert's columns as wide ones: up to four of them, where they have 44 pairs together, and never two experts' though they lie in one place one after the other.
    #[test]
    fn the_wide_columns_of_a_helping() {
        let pairs: Vec<Pair> = (0..400).map(|k| [k, 400 - k]).collect();
        let (mut columns, mut from) = (vec![], 0);
        for (slot, count) in [(7, 150), (9, 43), (2, 44), (2, 16), (5, 64)] {
            columns.extend(pairs[from..from + count].chunks(DEEP).map(|own| (slot, own)));
            from += count;
        }
        let of = |wide: bool| {
            let mut helping = vec![9; words(400)];
            fill(&mut helping, columns.iter().copied(), if wide { Laid::Wide } else { Laid::Narrow });
            helping
        };
        let (plain, wide) = (of(false), of(true));
        assert!(plain[4 * COLUMNS..][..4 * WIDE_COLUMNS].iter().all(|&w| w == 0) && plain[..4 * COLUMNS].chunks(4).all(|c| c[3] == 0));
        assert_eq!(wide[4 * COLUMNS..][..20], [7, 0, 64, 0, 7, 64, 64, 8, 2, 193, 44, 16, 5, 253, 64, 22, 0, 0, 0, 0]);
        let taken: Vec<u32> = wide[..4 * COLUMNS].chunks(4).map(|c| c[3]).collect();
        assert_eq!(taken[..22], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0]);
        assert!(wide.iter().zip(&plain).enumerate().all(|(i, (a, b))| a == b || i < 4 * COLUMNS && i % 4 == 3 || (4 * COLUMNS..4 * (COLUMNS + WIDE_COLUMNS)).contains(&i)));
    }

    /// Experts that 1 to 1,281 positions picked: the words that the kernels by position write, and nothing beside them.
    #[test]
    fn by_expert_and_by_position() {
        let gpu = Gpu::of_a_test();
        for (m, shapes) in [(moe(96, 160), &ALL[..]), (moe(768, 4096), &[SHAPE][..])] {
            if m.ff == 4096 && gpu.is_none() {
                continue; // the same statements on more numbers
            }
            let of = [Weights::Mxfp4; 2];
            let (experts, (picked, pairs), z) = (weights(m, of), picks(m, of), vectors(17, PICKED[6] * m.latent));
            assert!(pairs.iter().map(Vec::len).eq(PICKED));
            let want = by_position(m, of, &experts, &picked, &z);
            for &shape in shapes {
                assert!(by_expert(m, of, shape, &experts, &pairs, &z, gpu.as_ref()) == want, "{shape:?}, {} x {}", m.ff, m.latent);
            }
        }
    }

    /// The 16-bit kernels on a card that takes them: every pair's output within 1% of the outputs' size of the exact ones, and nothing written beside them.
    #[test]
    fn sixteen_bits_by_expert_are_near() {
        let Some(gpu) = Gpu::of_a_test().filter(rounded::fits) else { return };
        let m = moe(768, 4096);
        let z: Vec<f32> = vectors(17, PICKED[6] * m.latent).iter().map(|v| v.clamp(-8.0, 8.0)).collect();
        for of in [[PACKED[2], PACKED[3]], [PACKED[4], PACKED[1]], [PACKED[6], PACKED[5]], [Weights::Q8, PACKED[0]], [Weights::Mxfp4; 2]] {
            assert!(takes_sixteen(m, of));
            let (experts, (picked, pairs)) = (weights(m, of), picks(m, of));
            let want: Vec<f32> = by_position(m, of, &experts, &picked, &z).iter().map(|&w| f32::from_bits(w)).collect();
            let mut outs = vec![LEFT; PICKED[6] * m.used * m.latent];
            let columns: Vec<(u32, &[Pair])> = pairs.iter().enumerate().flat_map(|(e, own)| own.chunks(SIXTEEN_DEEP).map(move |c| (place(m, of, e), c))).collect();
            for some in columns.chunks(PAIRS / SIXTEEN_DEEP) {
                let mut helping = vec![0xdead; words(PAIRS)];
                fill(&mut helping, some.iter().copied(), Laid::Sixteen);
                let (heads, own) = helping.split_at(words(0));
                let run = |kernel: Kernel, x: Vec<u32>, y: Vec<u32>, rows: usize| {
                    let mut room = Room(vec![heads[..4 * COLUMNS].to_vec(), experts.clone(), x, y, own.to_vec()]);
                    room.card(&gpu, &kernel, sixteen_groups(rows));
                    room.0.swap_remove(3)
                };
                let mut tiles = Room(vec![heads[..4 * COLUMNS].to_vec(), own.to_vec(), floats(&z), vec![0; PAIRS * m.latent / 2]]);
                tiles.card(&gpu, &gather(m.latent, products::by_tables(of[0])), products::tiled_groups(m.latent, PAIRS));
                let hidden = run(up_sixteen(m, of), tiles.0.pop().unwrap(), vec![0; PAIRS * m.ff / 2], m.ff);
                outs = run(down_sixteen(m, of), hidden, outs, m.latent);
            }
            let size = (want.iter().filter(|v| !v.is_nan()).map(|&v| (v as f64).powi(2)).sum::<f64>() / want.iter().filter(|v| !v.is_nan()).count() as f64).sqrt();
            for (i, (want, got)) in want.iter().zip(outs.iter().map(|&w| f32::from_bits(w))).enumerate() {
                assert!(if want.to_bits() == LEFT { got.to_bits() == LEFT } else { ((want - got) as f64).abs() < 0.01 * size.max(want.abs() as f64) }, "{of:?}, number {i}: {got} for {want}, of a size of {size}");
            }
        }
    }

    /// The same of experts in ggml's packings, `up` in one and `down` in another.
    #[test]
    fn two_packings() {
        let gpu = Gpu::of_a_test();
        let m = moe(256, 512);
        let z = vectors(17, PICKED[6] * m.latent);
        for (i, of) in [[PACKED[2], PACKED[3]], [PACKED[4], PACKED[6]], [PACKED[7], PACKED[5]]].into_iter().enumerate() {
            let (experts, (picked, pairs)) = (weights(m, of), picks(m, of));
            let shape = shape(of[0]);
            assert_eq!((shape.rows(), shape.positions()), (SHAPE.rows(), SHAPE.positions()));
            let want = by_position(m, of, &experts, &picked, &z);
            assert!(by_expert(m, of, shape, &experts, &pairs, &z, gpu.as_ref()) == want, "{of:?}");
            assert!(i > 0 || by_expert(m, of, ALL[0], &experts, &pairs, &z, gpu.as_ref()) == want, "{of:?}");
        }
    }
}
