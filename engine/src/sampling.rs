//! The next token from the logits: the most likely one, or a draw with temperature, top-k and
//! top-p from a generator of our own, so that one seed gives one conversation.

/// The most likely token and its logit; of equal logits the last, as the fold this replaces
/// gave it (`max_by` over the enumerated logits by `total_cmp`, one float at a time).
pub fn most_likely(logits: &[f32]) -> (u32, f32) {
    // A logit's bits as an integer that sorts as `total_cmp` sorts floats, above its place in
    // the vocabulary: the largest of these is the last of the greatest. One reduction over
    // integers, which the compiler takes eight at a step where the processor has AVX-512, four
    // with AVX2. The largest is the same whichever way it is found.
    #[inline(always)]
    fn best(logits: &[f32]) -> i64 {
        logits.iter().enumerate().fold(i64::MIN, |most, (i, &l)| {
            let bits = l.to_bits() as i32;
            most.max((((bits ^ (((bits >> 31) as u32) >> 1) as i32) as i64) << 32) | i as i64)
        })
    }
    #[target_feature(enable = "avx512f")]
    unsafe fn wide(logits: &[f32]) -> i64 {
        best(logits)
    }
    #[target_feature(enable = "avx2")]
    unsafe fn wide2(logits: &[f32]) -> i64 {
        best(logits)
    }
    use crate::simd::{simd, Simd};
    // Safety: each is only called where the processor has what it is compiled for (simd).
    let most = match simd() {
        Simd::Avx512 => unsafe { wide(logits) },
        Simd::Avx2 => unsafe { wide2(logits) },
        Simd::Scalar => best(logits),
    };
    let at = (most & 0xffff_ffff) as usize;
    (at as u32, logits[at])
}

/// The places of the logits that are at least `floor`, in order: what a filter by
/// `l as f64 >= floor` over the whole vocabulary gave, one float at a time. Here 64 at a
/// time are held against the least f32 that is at least `floor`, which is the same test, and
/// only the few runs of 64 that hold such a logit are gone through one by one.
fn at_least(logits: &[f32], floor: f64) -> Vec<u32> {
    let least = least(floor);
    let mut places = vec![];
    for (run, some) in logits.chunks(64).enumerate() {
        if some.iter().fold(false, |any, &l| any | (l >= least)) {
            places.extend(some.iter().enumerate().filter(|(_, &l)| l >= least).map(|(i, _)| (run * 64 + i) as u32));
        }
    }
    places
}

/// The least f32 that is at least `floor`.
fn least(floor: f64) -> f32 {
    let least = floor as f32; // the nearest; if it is below `floor`, the next one up is the least
    match (least as f64) < floor {
        true => f32::from_bits(if least == 0.0 { 1 } else if least > 0.0 { least.to_bits() + 1 } else { least.to_bits() - 1 }),
        false => least,
    }
}

/// The `k`-th largest of the logits that are at least `least`, if `k` of them are. A run of 64 that
/// holds none above the `k` largest so far is passed over at once, as in `at_least`.
fn kth(logits: &[f32], least: f32, k: usize) -> Option<f32> {
    let mut most: Vec<f32> = Vec::with_capacity(k + 1); // the largest so far, largest first
    for some in logits.chunks(64) {
        let bar = if most.len() == k { most[k - 1] } else { least };
        if !some.iter().fold(false, |any, &l| any | (l > bar)) && most.len() == k {
            continue;
        }
        for &l in some.iter().filter(|&&l| l >= least) {
            if most.len() < k || l > most[k - 1] {
                most.insert(most.partition_point(|&m| m >= l), l);
                most.truncate(k);
            }
        }
    }
    (most.len() == k).then(|| most[k - 1])
}

pub struct Sampler {
    temperature: f64,
    top_p: f64,
    top_k: usize, // 0: no limit
    state: u64,   // splitmix64
}

impl Sampler {
    /// With none of `temperature`, `top_p` and `top_k` it always takes the most likely token. With
    /// some of them the others are neutral (temperature 1, top-p 1, no top-k). Temperature 0 is the
    /// most likely token too.
    pub fn new(temperature: Option<f64>, top_p: Option<f64>, top_k: Option<usize>, seed: u64) -> Sampler {
        let greedy = (temperature.is_none() && top_p.is_none() && top_k.is_none()) || temperature == Some(0.0);
        Sampler { temperature: if greedy { 0.0 } else { temperature.unwrap_or(1.0) }, top_p: top_p.unwrap_or(1.0), top_k: top_k.unwrap_or(0), state: seed }
    }

    /// Whether it always takes the most likely token.
    pub fn greedy(&self) -> bool {
        self.temperature == 0.0
    }

    /// A number in [0, 1).
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        self.pick_and_best(logits).0
    }

    /// `pick`, and the most likely token, which it finds on the way: a caller that counts how often the
    /// draw was the most likely token need not go through the logits again (a vocabulary of 248,320).
    pub fn pick_and_best(&mut self, logits: &[f32]) -> (u32, u32) {
        let (best, top) = most_likely(logits);
        if self.temperature == 0.0 {
            return (best, best);
        }
        // shortcut: tokens more than 25 temperatures below the best (weight under 1e-10) are left
        // out. That is not enough on its own: Qwen3.8-Flash-Next has 2,400 to 245,000 of its
        // 248,320 tokens within 25 of the best (results/qwen-served.md).
        let mut floor = top as f64 - 25.0 * self.temperature;
        // With top-k only the k heaviest can be drawn, so only the tokens near the k-th largest
        // logit are weighed and sorted. A token more than 1e-4 temperatures below it weighs less
        // than each of the k at or above it however the weights round (a logit's difference from
        // the best rounds by 3e-6 temperatures at most, a weight by some 1e-16 of itself), so the
        // k heaviest, their order and their weights are those of the whole sort.
        if let Some(kth) = (self.top_k > 0).then(|| kth(logits, least(floor), self.top_k)).flatten() {
            floor = floor.max(kth as f64 - 1e-4 * self.temperature);
        }
        let mut kept: Vec<(u32, f64)> = at_least(logits, floor).into_iter().map(|i| (i, ((logits[i as usize] - top) as f64 / self.temperature).exp())).collect();
        kept.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.top_k > 0 {
            kept.truncate(self.top_k); // top-k: the k most likely tokens, before top-p, as llama.cpp's chain has them
        }
        let total: f64 = kept.iter().map(|k| k.1).sum();
        // Top-p: the smallest set of the most likely tokens whose probability reaches `top_p`.
        let (mut mass, mut n) = (0.0, 0);
        while n < kept.len() && (n == 0 || mass < self.top_p * total) {
            mass += kept[n].1;
            n += 1;
        }
        let mut draw = self.uniform() * mass;
        for &(id, w) in &kept[..n] {
            draw -= w;
            if draw < 0.0 {
                return (id, best);
            }
        }
        (kept[n - 1].0, best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `most_likely` against the fold it replaced, on logits with ties, zeros of both signs,
    /// infinities and a NaN, wherever the greatest is.
    #[test]
    fn most_likely_is_the_last_of_the_greatest() {
        let old = |logits: &[f32]| logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, &l)| (i as u32, l.to_bits())).unwrap();
        let mut state = 7u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for round in 0..200 {
            let mut logits: Vec<f32> = (0..1 + next() % 3000).map(|_| (next() % 41) as f32 * 0.25 - 5.0).collect(); // few values: many ties
            for special in [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN, 1e-45, f32::MAX].iter().take(round % 9) {
                let at = next() as usize % logits.len();
                logits[at] = *special;
            }
            let (at, logit) = most_likely(&logits);
            assert_eq!((at, logit.to_bits()), old(&logits), "round {round}");
        }
    }

    /// `at_least` against the filter it replaced: floors between two floats, on one, at zero
    /// from both sides, past the largest, infinite and NaN.
    #[test]
    fn at_least_is_the_filter() {
        let old = |logits: &[f32], floor: f64| -> Vec<u32> { logits.iter().enumerate().filter(|(_, &l)| l as f64 >= floor).map(|(i, _)| i as u32).collect() };
        let mut state = 11u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let mut logits: Vec<f32> = (0..5000).map(|_| (next() % 2001) as f32 * 0.01 - 10.0).collect();
        for (i, special) in [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-45, -1e-45, f32::MAX, f32::MIN].into_iter().enumerate() {
            logits[7 + 131 * i] = special;
        }
        let mut floors: Vec<f64> = vec![0.0, -0.0, 1e-46, -1e-46, 1e-320, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 4e38, -4e38, f32::MAX as f64, f32::MIN as f64];
        for _ in 0..300 {
            let l = logits[next() as usize % logits.len()] as f64;
            floors.extend([l, l + 1e-12, l - 1e-12, l * (1.0 + 1e-9), (next() % 2001) as f64 * 0.01 - 10.0 + 1e-7]);
        }
        for floor in floors {
            assert_eq!(at_least(&logits, floor), old(&logits, floor), "floor {floor:e}");
        }
    }

    /// `pick` with top-k against the draw it replaced, which weighed and sorted every token within 25
    /// temperatures of the best: the same token for the same seed, on logits with ties and
    /// neighbouring floats at the k-th largest, zeros of both signs and infinities, at temperatures
    /// from 0.001 to 40.
    #[test]
    fn top_k_draws_as_the_whole_sort() {
        let whole = |s: &mut Sampler, logits: &[f32]| -> u32 {
            let (_, top) = most_likely(logits);
            let floor = top as f64 - 25.0 * s.temperature;
            let mut kept: Vec<(u32, f64)> = at_least(logits, floor).into_iter().map(|i| (i, ((logits[i as usize] - top) as f64 / s.temperature).exp())).collect();
            kept.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            kept.truncate(s.top_k);
            let total: f64 = kept.iter().map(|k| k.1).sum();
            let (mut mass, mut n) = (0.0, 0);
            while n < kept.len() && (n == 0 || mass < s.top_p * total) {
                mass += kept[n].1;
                n += 1;
            }
            let mut draw = s.uniform() * mass;
            for &(id, w) in &kept[..n] {
                draw -= w;
                if draw < 0.0 {
                    return id;
                }
            }
            kept[n - 1].0
        };
        let mut state = 5u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let mut seed = 0;
        for round in 0..300 {
            let mut logits: Vec<f32> = (0..1 + next() % 4000).map(|_| (next() % 160) as f32 * 0.125 - 10.0).collect(); // many ties
            for _ in 0..next() % 40 {
                let (from, to) = (next() as usize % logits.len(), next() as usize % logits.len());
                logits[to] = f32::from_bits(logits[from].to_bits() ^ 1); // a neighbouring float
            }
            for special in [0.0, -0.0, f32::NEG_INFINITY, -f32::NAN, f32::INFINITY].iter().take(round % 7) {
                let at = next() as usize % logits.len();
                logits[at] = *special;
            }
            for (t, p, k) in [(1.0, 0.95, 20), (1.0, 1.0, 1), (0.7, 0.5, 2), (0.05, 0.95, 5), (2.0, 0.95, 64), (1e-3, 1.0, 20), (40.0, 0.9, 7)] {
                seed += 1;
                let (mut a, mut b) = (Sampler::new(Some(t), Some(p), Some(k), seed), Sampler::new(Some(t), Some(p), Some(k), seed));
                for _ in 0..3 {
                    assert_eq!(a.pick(&logits), whole(&mut b, &logits), "round {round}, temperature {t}, top_p {p}, top_k {k}");
                }
            }
        }
    }

    #[test]
    fn seeded() {
        let logits: Vec<f32> = (0..50).map(|i| ((i * 7) % 11) as f32 * 0.3).collect();
        let run = |seed| {
            let mut s = Sampler::new(Some(1.0), None, None, seed);
            (0..40).map(|_| s.pick(&logits)).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }

    #[test]
    fn greedy_and_top_p() {
        let logits = [0.0, 3.0, 1.0, 2.5];
        assert_eq!(Sampler::new(None, None, None, 5).pick(&logits), 1);
        assert_eq!(Sampler::new(Some(0.0), Some(0.5), Some(20), 5).pick(&logits), 1);
        let mut s = Sampler::new(None, Some(0.01), None, 5); // only the most likely token is inside the smallest set
        assert!((0..20).all(|_| s.pick(&logits) == 1));
    }

    #[test]
    fn top_k() {
        let logits = [0.0, 3.0, 1.0, 2.9, 2.8];
        let mut s = Sampler::new(Some(1.0), None, Some(2), 3);
        let picks: Vec<u32> = (0..400).map(|_| s.pick(&logits)).collect();
        assert!(picks.iter().all(|&p| p == 1 || p == 3) && picks.contains(&1) && picks.contains(&3), "only the two most likely");
    }

    #[test]
    fn follows_the_probabilities() {
        let logits = [(0.75f32 / 0.25).ln(), 0.0]; // probabilities 0.75 and 0.25
        let mut s = Sampler::new(Some(1.0), Some(1.0), None, 9);
        let first = (0..4000).filter(|_| s.pick(&logits) == 0).count();
        assert!((2900..3100).contains(&first), "{first}");
    }
}
