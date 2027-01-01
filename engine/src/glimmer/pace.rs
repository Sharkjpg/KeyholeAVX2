//! How many guesses of the draft model a run takes. A guess that is not run cannot be right, and one that is run and wrong has cost its row: so a run
//! takes as many as bring the most tokens for its time, by how sure the draft model was of each and by what runs of each length have taken here.

use super::LENGTHS;

/// How often the draft model's likeliest token for a place was right, by how sure it was, where those before it were right: 77,447 places of seven replies
/// (programs, explanations, a riddle, an edit; most of them drawn at the file's own temperature), Muse Glimmer 1.5's IQ3_XXS file with its draft model in
/// Q4_K. Between them in proportion.
const RIGHT: [(f32, f32); 11] = [(0.25, 0.17), (0.38, 0.28), (0.5, 0.39), (0.6, 0.48), (0.7, 0.54), (0.8, 0.63), (0.89, 0.72), (0.947, 0.81), (0.979, 0.87), (0.9945, 0.925), (0.9998, 0.996)];

/// The candidates of a place that can be guesses, side by side. (With three of them runs of 16 rows wrote 0.5% fewer tokens each, over seven replies.)
pub(super) const RANKS: usize = 6;

/// How likely each of a place's likeliest candidates is right, by the draft model's own likelihoods: the first by `RIGHT`, and of what it leaves the others
/// some seven tenths by their shares of the draft model's rest, which the same places say as well as a function fitted to them.
pub(super) fn right(likely: [f32; RANKS]) -> [f64; RANKS] {
    let first = likeliest(likely[0]);
    let rest = (1.0 - likely[0] as f64).max(1e-9);
    std::array::from_fn(|i| if i == 0 { first } else { 0.7 * (1.0 - first) * (likely[i] as f64 / rest).min(1.0).powf(0.7) })
}

/// What runs of `LENGTHS` rows take, in ms on an RX 7900 GRE: elsewhere so much longer or shorter as the runs seen say.
const TOOK: [f64; LENGTHS.len()] = [22.0, 22.7, 24.5, 26.7, 28.9, 35.0, 41.3];
/// The same where their products go over the matrix units (`slabs::own`): there a run is bound by its matrices' bytes alone.
const TOOK_OWN: [f64; LENGTHS.len()] = [24.9, 25.0, 25.4, 25.7, 25.9, 26.3, 26.6];

/// Rows of a guess: few where the last run found few guesses right, more where it found this many. Where the products go over the matrix units always more: what
/// else a run finds right costs it next to nothing there (over seven replies 4.5% more tokens a second).
const FEW: usize = 8;
const MANY_FROM: usize = 5;

pub(super) struct Pace {
    /// ms that runs of each length are reckoned to take, and whether there was one: the first makes its kernels, and says nothing of the next.
    took: [f64; LENGTHS.len()],
    usual: [f64; LENGTHS.len()],
    seen: [bool; LENGTHS.len()],
    /// Tokens written a ms lately, with the guesses' time.
    rate: f64,
    /// The guesses of the last run that were right, and two more where all were.
    last: usize,
    own: bool,
}

fn likeliest(sure: f32) -> f64 {
    let i = RIGHT.iter().rposition(|r| r.0 <= sure).unwrap_or(0);
    let Some(next) = RIGHT.get(i + 1) else { return RIGHT[i].1 as f64 };
    let share = ((sure - RIGHT[i].0) / (next.0 - RIGHT[i].0)).max(0.0);
    (RIGHT[i].1 + share * (next.1 - RIGHT[i].1)) as f64
}

impl Pace {
    /// `own`: for runs whose products go over the matrix units.
    pub fn new(own: bool) -> Pace {
        let usual = if own { TOOK_OWN } else { TOOK };
        Pace { took: usual, usual, seen: [false; LENGTHS.len()], rate: 0.08, last: MANY_FROM, own }
    }

    /// The rows of the next guess, of at most `most`.
    pub fn rows(&self, most: usize) -> usize {
        if self.own || self.last >= MANY_FROM { most } else { FEW.min(most) }
    }

    /// How many of the guesses to run, `most` at most: `sure` says how likely each is right with all that it stands behind, the likeliest first.
    pub fn guesses(&self, sure: &[f64], most: usize) -> usize {
        let mut best = (f64::MIN, 0);
        for (i, rows) in LENGTHS.into_iter().enumerate() {
            let some = (rows - 1).min(sure.len()).min(most);
            let gain = 1.0 + sure[..some].iter().sum::<f64>() - self.rate * self.took[i];
            if gain > best.0 {
                best = (gain, some);
            }
            if some < rows - 1 {
                break;
            }
        }
        best.1
    }

    /// A run of so many guesses took `ran` ms, their making `guessed`, and `right` of them were right.
    pub fn wrote(&mut self, guesses: usize, right: usize, guessed: f64, ran: f64) {
        let i = LENGTHS.iter().position(|&n| n > guesses).expect("a run's length");
        if !std::mem::replace(&mut self.seen[i], true) {
            return;
        }
        // A run that another program held up counts for twice what was reckoned at the most; and what one length says of this card, the others
        // follow slowly, or one that was slow once would never be tried again.
        let by = ran.min(2.0 * self.took[i]) / self.took[i];
        self.took[i] *= 1.0 + 0.2 * (by - 1.0);
        let (here, usual) = (self.took[i] / self.usual[i], self.usual);
        for (j, took) in self.took.iter_mut().enumerate().filter(|(j, _)| *j != i) {
            *took += 0.02 * (here * usual[j] - *took);
        }
        self.rate += 0.05 * ((1 + right) as f64 / (guessed + ran) - self.rate);
        self.last = if right < guesses { right } else { guesses + 2 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_many_as_pay() {
        let pace = Pace::new(false);
        let line = |each: f64| (1..=15).map(|n| each.powi(n)).collect::<Vec<f64>>();
        assert_eq!(pace.guesses(&line(0.98), 15), 15);
        assert_eq!(pace.guesses(&line(0.98), 7), 7);
        assert!(pace.guesses(&line(0.2), 15) <= 1);
        assert_eq!(pace.guesses(&[], 15), 0);
        let falling: Vec<f64> = (0..15).map(|i| if i < 5 { 0.9 } else { 0.1 }).collect();
        assert_eq!(pace.guesses(&falling, 15), 7, "8 rows take little more than 6, and 12 much more");
        let own = Pace::new(true);
        assert_eq!([0.8, 0.5].map(|each| own.guesses(&line(each), 15)), [15, 7], "more rows take little more time on the matrix units");
    }

    #[test]
    fn how_likely_each_candidate_is_right() {
        assert!((likeliest(0.9999) - 0.996).abs() < 1e-6 && (likeliest(0.55) - 0.435).abs() < 1e-6 && (likeliest(0.1) - 0.17).abs() < 1e-6);
        let of = right([0.5, 0.25, 0.1, 0.0, 0.0, 0.0]);
        assert!((of[0] - 0.39).abs() < 1e-6 && (of[1] - 0.7 * 0.61 * 0.5f64.powf(0.7)).abs() < 1e-6 && of[2] < of[1] && of[2] > 0.1);
        assert!(right([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])[1] == 0.0);
        for sure in [0.2, 0.34, 0.6, 0.9, 0.999] {
            let rest = 1.0 - sure;
            assert!(right([sure, 0.6 * rest, 0.4 * rest, 0.0, 0.0, 0.0]).iter().sum::<f64>() <= 1.0, "{sure}");
        }
    }

    #[test]
    fn a_slower_card_and_a_reply_that_is_hard_to_guess() {
        let mut pace = Pace::new(false);
        assert_eq!(pace.rows(16), 16);
        pace.wrote(7, 1, 12.0, 5000.0); // its kernels were made
        assert_eq!(pace.took, TOOK);
        for _ in 0..300 {
            pace.wrote(7, 1, 12.0, 2.0 * TOOK[4]);
        }
        assert_eq!(pace.rows(16), 8);
        assert!((pace.took[5] / TOOK[5] - 2.0).abs() < 0.02, "a length not seen is reckoned by those that were");
        pace.wrote(5, 5, 12.0, 57.0);
        pace.wrote(5, 5, 12.0, 57.0);
        assert_eq!(pace.rows(16), 16);
        let mut own = Pace::new(true);
        own.wrote(15, 0, 6.0, 27.0);
        own.wrote(15, 0, 6.0, 27.0);
        assert_eq!(own.rows(16), 16);
    }
}
