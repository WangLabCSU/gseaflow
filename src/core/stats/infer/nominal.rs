//! NES and nominal P from one observation and its null scores.

use super::{Stats, estimate_nes_pvalue};

/// Accumulates null enrichment scores for one observed score.
#[derive(Debug, Clone)]
pub(super) struct Null {
    observed: f64,
    sum: f64,
    count: usize,
    tail: usize,
}

impl Null {
    /// Starts accumulating null draws for `observed`.
    pub(super) fn new(observed: f64) -> Self {
        Self {
            observed,
            sum: 0.0,
            count: 0,
            tail: 0,
        }
    }

    /// Records one null score. NaN draws and draws in the opposite direction are skipped.
    #[inline]
    pub(super) fn record(&mut self, value: f64) {
        if self.observed >= 0.0 {
            if value >= 0.0 {
                self.sum += value;
                self.count += 1;
                if value >= self.observed {
                    self.tail += 1;
                }
            }
        } else if self.observed <= 0.0 && value <= 0.0 {
            self.sum += value;
            self.count += 1;
            if value <= self.observed {
                self.tail += 1;
            }
        }
    }

    /// Adds another accumulator's totals to this accumulator.
    ///
    /// # Contract
    ///
    /// Both accumulators must have been initialized with the same observed ES.
    /// This requirement is not checked; merging different observations can
    /// produce incorrect NES and nominal P.
    pub(super) fn merge(&mut self, other: Self) {
        self.sum += other.sum;
        self.count += other.count;
        self.tail += other.tail;
    }

    /// Returns NES and nominal P, with NaN for unrequested FDR and FWER.
    /// A missing same-direction mean gives NaN NES and P = 1.
    /// A NaN observation gives NaN for both NES and P.
    pub(super) fn infer(self) -> Stats {
        let (nes, p_value) = estimate_nes_pvalue(self.observed, self.sum, self.count, self.tail);
        Stats {
            nes,
            p_value,
            fdr: f64::NAN,
            fwer: f64::NAN,
        }
    }
}

impl Extend<f64> for Null {
    /// Records null draws without retaining them.
    /// A NaN observation leaves the iterator unread.
    fn extend<I: IntoIterator<Item = f64>>(&mut self, values: I) {
        if self.observed.is_nan() {
            return;
        }
        for value in values {
            self.record(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn infer_leaves_cross_set_statistics_unrequested() {
        let mut test = Null::new(0.75);
        test.extend([0.5, 1.0, -0.5]);
        let result = test.infer();
        assert_eq!(result.nes, 1.0);
        assert_eq!(result.p_value, 2.0 / 3.0);
        assert!(result.fdr.is_nan());
        assert!(result.fwer.is_nan());
    }

    #[test]
    fn recording_for_a_nan_observation_leaves_the_accumulator_empty() {
        let mut null = Null::new(f64::NAN);
        null.record(-0.5);
        null.record(0.5);
        assert_eq!(null.sum, 0.0);
        assert_eq!(null.count, 0);
        assert_eq!(null.tail, 0);
    }

    #[test]
    fn merging_chunks_adds_same_direction_sums_counts_and_tails() {
        for direction in [1.0, -1.0] {
            let mut first = Null::new(direction * 0.75);
            first.extend([direction * 0.25, direction * 0.5, -direction, f64::NAN]);
            let mut second = Null::new(direction * 0.75);
            second.extend([direction * 0.75, direction, -direction, f64::NAN]);

            first.merge(second);

            assert_eq!(first.sum, direction * 2.5);
            assert_eq!(first.count, 4);
            assert_eq!(first.tail, 2);
            let statistics = first.infer();
            assert_eq!(statistics.nes, direction * 1.2);
            assert_eq!(statistics.p_value, 3.0 / 5.0);
        }
    }

    #[test]
    fn merging_an_empty_chunk_preserves_accumulated_draws() {
        let mut null = Null::new(0.75);
        null.extend([0.5, 1.0]);

        null.merge(Null::new(0.75));

        assert_eq!(null.sum, 1.5);
        assert_eq!(null.count, 2);
        assert_eq!(null.tail, 1);
    }

    #[test]
    fn merging_nan_observation_chunks_keeps_unavailable_statistics() {
        let mut first = Null::new(f64::NAN);
        first.record(1.0);
        let mut second = Null::new(f64::NAN);
        second.record(-1.0);

        first.merge(second);

        assert_eq!(first.count, 0);
        let statistics = first.infer();
        assert!(statistics.nes.is_nan());
        assert!(statistics.p_value.is_nan());
    }

    #[test]
    fn nes_uses_the_same_direction_mean_magnitude() {
        for (observed, expected) in [(0.75, 1.0), (-0.75, -1.0)] {
            let mut test = Null::new(observed);
            test.extend([0.5, 1.0, -0.5, -1.0]);
            let nes = test.infer().nes;
            assert_eq!(nes, expected);
        }
    }

    #[test]
    fn generated_draws_are_consumed_once_without_a_sample_collection() {
        let calls = Cell::new(0);
        let draws = (0..10_000).map(|_| {
            calls.set(calls.get() + 1);
            0.5
        });
        let mut test = Null::new(0.5);
        test.extend(draws);
        let statistics = test.infer();
        let result = (statistics.nes, statistics.p_value);
        assert_eq!(calls.get(), 10_000);
        assert_eq!(result, (1.0, 1.0));
    }

    #[test]
    fn borrowed_draws_remain_unchanged() {
        let draws = [0.5, 1.0, -0.5, -1.0];
        let mut test = Null::new(0.75);
        test.extend(draws.iter().copied());
        let nes = test.infer().nes;
        assert_eq!(nes, 1.0);
        assert_eq!(draws, [0.5, 1.0, -0.5, -1.0]);
    }

    #[test]
    fn nominal_p_adds_one_to_the_same_direction_tail_and_draw_count() {
        for (observed, draws) in [
            (0.5, [0.25, 0.5, 0.75, -0.5]),
            (-0.5, [-0.25, -0.5, -0.75, 0.5]),
        ] {
            let mut test = Null::new(observed);
            test.extend(draws);
            let p_value = test.infer().p_value;
            // Two equally or more extreme draws among three in this direction.
            assert_eq!(p_value, 3.0 / 4.0);
        }
    }

    #[test]
    fn nominal_p_is_positive_when_no_null_score_reaches_the_observation() {
        for (observed, draws) in [(1.0, [0.25, 0.5, -0.5]), (-1.0, [-0.25, -0.5, 0.5])] {
            let mut test = Null::new(observed);
            test.extend(draws);
            let p_value = test.infer().p_value;
            assert_eq!(p_value, 1.0 / 3.0);
        }
    }

    #[test]
    fn identical_draws_and_observation_have_unit_p_value() {
        for observed in [0.5, -0.5] {
            let mut test = Null::new(observed);
            test.extend(std::iter::repeat_n(observed, 10_000));
            let p_value = test.infer().p_value;
            assert_eq!(p_value, 1.0);
        }
    }

    #[test]
    fn missing_same_direction_draws_give_nan_nes_and_unit_p() {
        for (observed, draws) in [(1.0, [-0.5, -1.0]), (-1.0, [0.5, 1.0])] {
            let mut test = Null::new(observed);
            test.extend(draws);
            let Stats { nes, p_value, .. } = test.infer();
            assert!(nes.is_nan());
            assert_eq!(p_value, 1.0);
        }
    }

    #[test]
    fn empty_draws_give_nan_nes_and_unit_p() {
        for observed in [1.0, -1.0] {
            let mut test = Null::new(observed);
            test.extend(std::iter::empty());
            let Stats { nes, p_value, .. } = test.infer();
            assert!(nes.is_nan());
            assert_eq!(p_value, 1.0);
        }
    }

    #[test]
    fn zero_null_mean_preserves_the_nes_division_result() {
        let mut test = Null::new(1.0);
        test.extend([0.0, 0.0]);
        let Stats { nes, p_value, .. } = test.infer();
        assert_eq!(nes, f64::INFINITY);
        assert_eq!(p_value, 1.0 / 3.0);
    }

    #[test]
    fn nan_draws_are_skipped_in_the_mean_and_p_denominator() {
        for (observed, draws, expected_nes) in [
            (0.75, [f64::NAN, 0.5, f64::NAN, -0.5, 1.0], 1.0),
            (-0.75, [f64::NAN, -0.5, f64::NAN, 0.5, -1.0], -1.0),
        ] {
            let mut test = Null::new(observed);
            test.extend(draws);
            let statistics = test.infer();
            assert_eq!(
                (statistics.nes, statistics.p_value),
                (expected_nes, 2.0 / 3.0)
            );
        }
    }

    #[test]
    fn all_nan_draws_give_nan_nes_and_unit_p() {
        for observed in [1.0, -1.0] {
            let mut test = Null::new(observed);
            test.extend([f64::NAN, f64::NAN]);
            let Stats { nes, p_value, .. } = test.infer();
            assert!(nes.is_nan());
            assert_eq!(p_value, 1.0);
        }
    }

    #[test]
    fn nan_observations_do_not_read_the_draw_iterator() {
        let draws = std::iter::from_fn(|| panic!("an unavailable observation needs no draws"));
        let mut test = Null::new(f64::NAN);
        test.extend(draws);
        let Stats { nes, p_value, .. } = test.infer();
        assert!(nes.is_nan());
        assert!(p_value.is_nan());
    }

    #[test]
    fn zeros_contribute_to_both_direction_means_and_tails() {
        let mut test = Null::new(1.0);
        test.extend([0.0, 1.0, -1.0]);
        let statistics = test.infer();
        let positive = (statistics.nes, statistics.p_value);
        let mut test = Null::new(-1.0);
        test.extend([0.0, 1.0, -1.0]);
        let statistics = test.infer();
        let negative = (statistics.nes, statistics.p_value);
        assert_eq!(positive, (2.0, 2.0 / 3.0));
        assert_eq!(negative, (-2.0, 2.0 / 3.0));
    }

    #[test]
    fn either_signed_zero_observation_uses_the_nonnegative_tail() {
        for observed in [0.0, -0.0] {
            let mut test = Null::new(observed);
            test.extend([-0.5, -0.0, 0.0, 0.5]);
            let statistics = test.infer();
            let result = (statistics.nes, statistics.p_value);
            assert_eq!(result, (0.0, 1.0));
        }
    }

    #[test]
    fn an_overflowing_nes_quotient_is_not_replaced() {
        let mut test = Null::new(1.0);
        test.extend([f64::from_bits(1)]);
        let Stats { nes, p_value, .. } = test.infer();
        assert_eq!(nes, f64::INFINITY);
        assert_eq!(p_value, 0.5);
    }
}
