//! NES, nominal P, FDR, and FWER across gene sets.

use ndarray::{Array2, ArrayView2, ArrayViewMut1, Axis};
use rayon::prelude::*;

use super::{Stats, estimate_nes_pvalue};

/// Internal calculation helper for cross-gene set NES, P, FDR, and FWER.
// AcrossSet::infer returns before construction when there are no profiles, then
// allocates one row per profile and NonZeroUsize permutation columns. Observations
// come from that same profile sequence; columns are filled in projection order.
// The parent infer module therefore supplies a nonempty matrix with matching
// observations. This internal helper consumes those inputs without rechecking them.
#[derive(Debug, Clone)]
pub(super) struct AcrossSetsNull<I> {
    observed: I,
    values: Array2<f64>,
}

impl<I> AcrossSetsNull<I>
where
    I: IntoParallelIterator<Item = f64>,
    I::Iter: IndexedParallelIterator,
{
    /// Takes observations and a completed matrix of null ES without copying the matrix.
    /// Observations are consumed once, when [`Self::infer`] is called.
    ///
    /// # Safety
    ///
    /// `values` must have at least one row and at least one permutation column.
    /// Inference relies on nonempty columns when unwrapping its parallel reduction.
    ///
    /// # Contract
    ///
    /// `values` must contain one row per observation, in the same order. Each column
    /// must contain the gene sets' scores from the same permutation round, so FWER
    /// compares joint extremes.
    pub(super) unsafe fn new(observed: I, values: Array2<f64>) -> Self {
        Self { observed, values }
    }

    /// Consumes the scores and returns NES, nominal P, FDR, and FWER
    /// in observation order.
    /// FDR pools same-direction null NES counts across all gene sets and rounds.
    /// A NaN observation gives NaN statistics but keeps its usable null scores
    /// in cross-gene set references. NaN draws are skipped. Nominal P includes ties
    /// and a pseudocount of one.
    // This runs once after all draws. This code-generation hint avoided a
    // Redrawn regression in earlier full-workflow measurements.
    #[inline(never)]
    pub(super) fn infer(mut self) -> Vec<Stats> {
        // A row contains one set's null ES; each column identifies a permutation.
        // Processing a row produces both its observed NES/P and its null NES:
        // return the former in Stats and overwrite the row with the latter.
        // Both use this set's own null means, without allocating another matrix.
        // Indexed inputs pair each observation with its own row without an
        // observation buffer. Workers write disjoint rows; collect preserves
        // observation order and each row keeps its original summation order.
        let mut stats: Vec<_> = self
            .observed
            .into_par_iter()
            .zip(self.values.axis_iter_mut(Axis(0)).into_par_iter())
            .map(Self::infer_impl)
            .collect();
        // Stats now contains observed NES/P, and values contains null NES.
        // FDR pools these null NES; FWER takes extremes within each original
        // permutation column, so the columns must still represent joint draws.
        estimate_fdr_fwer(self.values.view(), &mut stats);
        stats
    }

    fn infer_impl((observed, mut values): (f64, ArrayViewMut1<'_, f64>)) -> Stats {
        let positive = observed >= 0.0;
        let mut sums = [0.0; 2];
        let mut counts = [0usize; 2];
        let mut tail = 0usize;
        // Index 0 accumulates nonnegative ES; index 1 nonpositive ES.
        // Keep both means because the null row can contain both signs,
        // even though the observation uses only one of them.
        // Zero contributes to both; NaN contributes to neither.
        for &value in &values {
            if value >= 0.0 {
                sums[0] += value;
                counts[0] += 1;
            }
            if value <= 0.0 {
                sums[1] += value;
                counts[1] += 1;
            }
            // Nominal P compares raw ES within this set, before the row
            // is normalized. Include null scores tied with the observation.
            if positive {
                if value >= observed {
                    tail += 1;
                }
            } else if value <= observed {
                tail += 1;
            }
        }
        // The observation's sign selects its NES denominator and P count.
        // A NaN observation gives NaN NES/P, but its null row still supplies
        // usable reference scores for other sets.
        let (sum, count) = if positive {
            (sums[0], counts[0])
        } else {
            (sums[1], counts[1])
        };
        let (nes, p_value) = estimate_nes_pvalue(observed, sum, count, tail);
        let means = [
            (sums[0] / counts[0] as f64).abs(),
            (sums[1] / counts[1] as f64).abs(),
        ];
        // Normalize each null ES by its own direction's mean magnitude.
        // Zero takes the nonnegative mean; a zero mean yields NaN for zero ES.
        // Keep the division result, overwrite ES in place, and retain the
        // permutation order needed for each column's FWER extremes.
        for value in &mut values {
            let mean = if *value >= 0.0 { means[0] } else { means[1] };
            *value /= mean;
        }
        Stats {
            nes,
            p_value,
            fdr: f64::NAN,
            fwer: f64::NAN,
        }
    }
}

fn estimate_fdr_fwer(values: ArrayView2<'_, f64>, stats: &mut [Stats]) {
    // stats contains the observed NES, which supply the comparison thresholds.
    // values contains null NES: one row per set, one column per permutation.
    // Each `score` read from a column below is a null NES, not an observation.
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    for (index, result) in stats.iter().enumerate() {
        if result.nes >= 0.0 {
            positive.push((index, result.nes));
        }
        if result.nes <= 0.0 {
            negative.push((index, result.nes));
        }
    }

    // Sort observations from most to least extreme: descending for positive
    // NES, ascending for negative NES. Equal NES share one inclusive observed
    // tail count below, so their input order does not affect FDR. total_cmp
    // distinguishes signed zeros while sorting; numeric equality groups them
    // together when counting ties.

    // Zero currently enters both groups, so the final negative-direction pass
    // can overwrite the FDR/FWER previously calculated for it on the positive side.
    positive.sort_by(|a, b| b.1.total_cmp(&a.1));
    negative.sort_by(|a, b| a.1.total_cmp(&b.1));
    let observed_counts = [positive.len(), negative.len()];
    // Keep NES contiguous for repeated binary searches. The parallel indices
    // identify where each threshold's final statistics will be written.
    let (positive_indices, positive): (Vec<_>, Vec<_>) = positive.into_iter().unzip();
    let (negative_indices, negative): (Vec<_>, Vec<_>) = negative.into_iter().unzip();
    // All two-element arrays use 0 for the nonnegative side and 1 for the
    // nonpositive side. thresholds[d][k] is an observed NES; indices[d][k]
    // identifies its original Stats entry after sorting.
    let thresholds = [positive, negative];
    let indices = [positive_indices, negative_indices];
    // A column is one joint permutation. Split only between columns so FWER
    // keeps every permutation's sets together. Workers accumulate integer bins;
    // merging them cannot change rounding or the order of the final results.
    // At most one histogram per worker-sized chunk is allocated, not per column.
    let chunk_size = values
        .ncols()
        .div_ceil(rayon::current_num_threads())
        .max(128);
    let counts = values
        .axis_chunks_iter(Axis(1), chunk_size)
        .into_par_iter()
        .map(|columns| {
            // fdr_counts[d][k] counts null NES whose FIRST reached threshold is at k.
            // These are bins, not yet the number of null NES reaching each threshold.
            // For observed thresholds [1.5, 1.0, 0.5], null NES 1.2 reaches 1.0 and 0.5,
            // but increments only bin 1. A later cumsum also includes it at threshold 0.5.
            // The extra bin at index len holds values reaching no threshold; it has no
            // corresponding observation and is excluded from the cumsum used for results.
            let mut fdr_counts = thresholds
                .each_ref()
                .map(|values| vec![0usize; values.len() + 1]);
            // FWER uses the same bins, but records one column maximum/minimum instead
            // of every null NES. Multiple sets reaching a threshold in one permutation
            // must contribute only once to its FWER count.
            let mut fwer_counts = thresholds
                .each_ref()
                .map(|values| vec![0usize; values.len() + 1]);
            // FDR divides by the total number of null NES in the same direction.
            // FWER divides by the number of permutations with at least one usable NES.
            let mut null_counts = [0usize; 2];
            let mut usable_iterations = 0usize;
            // Each column contains all sets' results from ONE permutation. Traversing
            // columns keeps that permutation's maximum/minimum together for FWER,
            // while FDR pools individual values regardless of their column.
            for column in columns.columns() {
                let mut maximum = f64::NEG_INFINITY;
                let mut minimum = f64::INFINITY;
                let mut has_null_score = false;
                for &score in column {
                    if score.is_nan() {
                        continue;
                    }
                    has_null_score = true;
                    maximum = maximum.max(score);
                    minimum = minimum.min(score);
                    // Count every non-NaN null NES in its direction's denominator,
                    // even if it reaches no observed threshold. Zero counts on both sides.
                    if score >= 0.0 {
                        null_counts[0] += 1;
                        // `nes` is an OBSERVED threshold; `score` is a NULL NES.
                        // Skip thresholds greater than score to find the first one it
                        // reaches. For score=1.2 and [1.5, 1.0, 0.5], the index is 1.
                        let first_reached = thresholds[0].partition_point(|&nes| score < nes);
                        fdr_counts[0][first_reached] += 1;
                    }
                    if score <= 0.0 {
                        null_counts[1] += 1;
                        // Negative NES reach a threshold by being <= it. For score=-1.2
                        // and [-1.5, -1.0, -0.5], the first reached index is also 1.
                        let first_reached = thresholds[1].partition_point(|&nes| score > nes);
                        fdr_counts[1][first_reached] += 1;
                    }
                }
                if has_null_score {
                    // FWER counts this permutation once per reached threshold, even if
                    // several sets in the column reach it. All-NaN columns contribute
                    // neither an extreme nor a permutation to the denominator.
                    usable_iterations += 1;
                    let positive = thresholds[0].partition_point(|&nes| maximum < nes);
                    let negative = thresholds[1].partition_point(|&nes| minimum > nes);
                    fwer_counts[0][positive] += 1;
                    fwer_counts[1][negative] += 1;
                }
            }
            (fdr_counts, fwer_counts, null_counts, usable_iterations)
        })
        .reduce_with(
            |(mut fdr, mut fwer, mut nulls, iterations),
             (next_fdr, next_fwer, next_nulls, next_iterations)| {
                for direction in 0..2 {
                    for (count, next) in fdr[direction].iter_mut().zip(&next_fdr[direction]) {
                        *count += next;
                    }
                    for (count, next) in fwer[direction].iter_mut().zip(&next_fwer[direction]) {
                        *count += next;
                    }
                    nulls[direction] += next_nulls[direction];
                }
                (fdr, fwer, nulls, iterations + next_iterations)
            },
        );

    // SAFETY: AcrossSetsNull::new requires a nonempty matrix. AcrossSet::infer
    // supplies NonZeroUsize permutation columns, and normalization only overwrites
    // elements without changing the shape. Thus this helper receives at least one
    // column. chunk_size is at least 128, so splitting columns produces at least
    // one chunk. map retains every chunk, and reduce_with therefore returns Some.
    let (fdr_counts, fwer_counts, null_counts, usable_iterations) =
        unsafe { counts.unwrap_unchecked() };

    for direction in 0..2 {
        let mut fdr_tail = 0usize;
        let mut fwer_tail = 0usize;
        let mut observed_tail = 0usize;
        // Cumsum converts first-reached bins into inclusive tail counts.
        // Example: thresholds [1.5, 1.0, 0.5], null NES [0.8, 1.5, 1.2, 0.4]
        // produce bins [1, 1, 1, 1]. The first three cumulative counts are
        // [1, 2, 3]: one null NES >= 1.5, two >= 1.0, three >= 0.5.
        // Accumulate into fdr_tail/fwer_tail and use each value immediately;
        // no cumulative array is created, and the bins themselves stay unchanged.
        for (rank, &index) in indices[direction].iter().enumerate() {
            // Count every observation reaching this threshold, including all
            // ties. For [1.5, 1.0, 1.0], both 1.0 thresholds have count 3,
            // not separate counts 2 and 3. Advance once per equal-value group
            // to keep this pass linear, including repeated infinities and zeros.
            if rank == observed_tail {
                let threshold = thresholds[direction][rank];
                observed_tail += 1;
                while observed_tail < observed_counts[direction]
                    && thresholds[direction][observed_tail] == threshold
                {
                    observed_tail += 1;
                }
            }
            fdr_tail += fdr_counts[direction][rank];
            fwer_tail += fwer_counts[direction][rank];

            let result = &mut stats[index];
            if null_counts[direction] > 0 {
                // The OBSERVED proportion includes all NES at least as extreme.
                // For [1.5, 1.0, 0.5], the proportion at threshold 1.0 is 2/3.
                let observed = observed_tail as f64 / observed_counts[direction] as f64;
                // The NULL proportion uses the pooled cumsum count. In the
                // example, threshold 1.0 has 2/4, so FDR = (2/4)/(2/3) = 0.75.
                // Counts are pooled across permutations before division; this
                // does not average separately calculated per-permutation ratios.
                let null = fdr_tail as f64 / null_counts[direction] as f64;
                result.fdr = (null / observed).min(1.0);
            }
            if usable_iterations > 0 {
                // FWER = permutations reaching this NES / usable permutations.
                result.fwer = fwer_tail as f64 / usable_iterations as f64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ndarray::{ShapeBuilder, array};
    use rayon::ThreadPoolBuilder;

    use super::*;

    #[test]
    fn parallel_inference_consumes_observations_once_in_result_order() {
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        pool.install(|| {
            let calls = AtomicUsize::new(0);
            let observed = [0.5, -0.5].into_par_iter().inspect(|_| {
                calls.fetch_add(1, Ordering::Relaxed);
            });
            // SAFETY: The two observations have two matching rows and two permutation columns.
            let reference =
                unsafe { AcrossSetsNull::new(observed, array![[0.5, -0.5], [0.25, -0.25]]) };
            assert_eq!(calls.load(Ordering::Relaxed), 0);

            let results = reference.infer();
            assert_eq!(calls.load(Ordering::Relaxed), 2);
            assert_eq!(results.len(), 2);
            assert_eq!(results[0].nes, 1.0);
            assert_eq!(results[1].nes, -2.0);
        });
    }

    #[test]
    fn parallel_rows_keep_observations_with_their_null_values_in_both_layouts() {
        let rows = [
            [0.25, 0.75, -0.5, f64::NAN],
            [0.25, -1.0, -3.0, f64::NAN],
            [0.5, 1.5, -4.0, f64::NAN],
        ];
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for column_major in [false, true] {
            let values = Array2::from_shape_fn((3, 4).set_f(column_major), |(row, column)| {
                rows[row][column]
            });

            let results = pool.install(|| {
                // SAFETY: values has three matching observation rows and four permutation columns.
                unsafe { AcrossSetsNull::new([0.75, -3.0, 1.0], values) }.infer()
            });

            assert_eq!(
                results
                    .iter()
                    .map(|stats| (stats.nes, stats.p_value, stats.fdr, stats.fwer))
                    .collect::<Vec<_>>(),
                [
                    (1.5, 2.0 / 3.0, 0.8, 1.0 / 3.0),
                    (-1.5, 2.0 / 3.0, 0.25, 1.0 / 3.0),
                    (1.0, 2.0 / 3.0, 0.6, 2.0 / 3.0),
                ]
            );
        }
    }

    #[test]
    fn fdr_pools_counts_across_rounds_with_different_direction_counts() {
        for sign in [1.0, -1.0] {
            let values = array![[0.25, 0.50, 0.75, -0.50], [0.125, -0.25, 0.375, 0.25],] * sign;
            // SAFETY: values has two matching observation rows and four permutation columns.
            let results =
                unsafe { AcrossSetsNull::new([0.75 * sign, 0.25 * sign], values) }.infer();

            assert_eq!(results[0].nes, 1.5 * sign);
            assert_eq!(results[1].nes, sign);
            assert_eq!(results[0].p_value, 0.5);
            assert_eq!(results[1].p_value, 0.75);
            // Of six same-direction null NES, two reach 1.5 and four reach 1.0.
            // Observed tail proportions are 1/2 and 2/2. Averaging the four
            // round proportions instead would give an FDR of 1/2 for set A.
            assert_eq!(results[0].fdr, 2.0 / 3.0);
            assert_eq!(results[1].fdr, 2.0 / 3.0);
            assert_eq!(results[0].fwer, 0.25);
            assert_eq!(results[1].fwer, 0.75);
        }
    }

    #[test]
    fn permutation_fdr_counts_ties_in_both_directions() {
        let values = array![
            [0.25, 1.75],
            [0.75, 1.25],
            [0.5, 1.5],
            [-0.25, -1.75],
            [-0.75, -1.25],
            [-0.5, -1.5],
        ];
        let mut statistics = [0.5, 1.0, 1.5, -0.5, -1.0, -1.5].map(|nes| Stats {
            nes,
            p_value: 0.5,
            fdr: f64::NAN,
            fwer: f64::NAN,
        });
        estimate_fdr_fwer(values.view(), &mut statistics);
        // Each direction contains six null values. Five reach 0.5 in magnitude,
        // three reach 1.0, and two reach 1.5. The observed proportions are 1,
        // 2/3, and 1/3.
        for (result, fdr) in statistics
            .iter()
            .zip([5.0 / 6.0, 0.75, 1.0, 5.0 / 6.0, 0.75, 1.0])
        {
            assert_eq!(result.fdr, fdr);
        }
    }

    #[test]
    fn tied_observed_nes_share_the_inclusive_tail_proportion() {
        let values = array![
            [0.25, 1.75],
            [0.75, 1.25],
            [0.5, 1.5],
            [-0.25, -1.75],
            [-0.75, -1.25],
            [-0.5, -1.5],
        ];
        let mut statistics = [1.0, 1.5, 1.0, -1.0, -1.5, -1.0].map(|nes| Stats {
            nes,
            p_value: 0.5,
            fdr: f64::NAN,
            fwer: f64::NAN,
        });

        estimate_fdr_fwer(values.view(), &mut statistics);

        // Each magnitude-1 threshold includes all three observations in its
        // direction. Both ties therefore give (3/6)/(3/3) = 0.5.
        for (result, fdr) in statistics.iter().zip([0.5, 1.0, 0.5, 0.5, 1.0, 0.5]) {
            assert_eq!(result.fdr, fdr);
        }
    }

    #[test]
    fn reordering_observations_keeps_each_thresholds_fdr() {
        let values = array![
            [0.25, 1.75],
            [0.75, 1.25],
            [0.5, 1.5],
            [-0.25, -1.75],
            [-0.75, -1.25],
            [-0.5, -1.5],
        ];
        let mut statistics = [-1.5, 1.0, -1.0, 1.5, 1.0, -1.0].map(|nes| Stats {
            nes,
            p_value: 0.5,
            fdr: f64::NAN,
            fwer: f64::NAN,
        });

        estimate_fdr_fwer(values.view(), &mut statistics);

        assert_eq!(
            statistics.map(|result| result.fdr),
            [1.0, 0.5, 0.5, 1.0, 0.5, 0.5]
        );
    }

    #[test]
    fn tied_infinite_nes_use_the_same_tail_count() {
        let values = array![
            [f64::INFINITY, 1.0],
            [f64::INFINITY, 1.0],
            [f64::NEG_INFINITY, -1.0],
            [f64::NEG_INFINITY, -1.0],
        ];
        let mut statistics = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ]
        .map(|nes| Stats {
            nes,
            p_value: 0.5,
            fdr: f64::NAN,
            fwer: f64::NAN,
        });

        estimate_fdr_fwer(values.view(), &mut statistics);

        assert_eq!(statistics.map(|result| result.fdr), [0.5; 4]);
    }

    #[test]
    fn zero_observations_count_in_the_negative_fdr_denominator() {
        let values = array![
            [0.0, 2.0, -1.0, -2.0],
            [-0.0, 2.0, -1.5, -1.5],
            [1.0, 1.0, -1.0, -1.0],
            [f64::NAN; 4],
        ];
        let mut statistics = [-0.0, 0.0, -2.0, f64::NAN].map(|nes| Stats {
            nes,
            p_value: 0.5,
            fdr: f64::NAN,
            fwer: f64::NAN,
        });

        estimate_fdr_fwer(values.view(), &mut statistics);

        // One of eight nonpositive null NES reaches -2. Both observed zeros
        // count with the negative observation, giving FDR = (1/8) / (1/3).
        assert_eq!(statistics[2].fdr, 3.0 / 8.0);
        assert_eq!(statistics[0].fdr, 1.0);
        assert_eq!(statistics[1].fdr, 1.0);
        assert!(statistics[3].fdr.is_nan());
    }

    #[test]
    fn permutation_fwer_counts_each_extreme_once_in_both_directions() {
        let values = array![[0.5, 1.0], [0.5, 1.5], [-0.5, -1.0], [-0.5, -1.5]];
        let mut statistics = [0.5, 1.0, -0.5, -1.0].map(|nes| Stats {
            nes,
            p_value: 0.5,
            fdr: f64::NAN,
            fwer: f64::NAN,
        });

        estimate_fdr_fwer(values.view(), &mut statistics);

        // Both columns reach magnitude 0.5; only the second reaches 1.0.
        for (result, fwer) in statistics.iter().zip([1.0, 0.5, 1.0, 0.5]) {
            assert_eq!(result.fwer, fwer);
        }
    }

    #[test]
    fn infer_combines_per_set_results_with_fdr_and_fwer() {
        let values = array![[0.5, 1.0, -0.5, -1.0], [1.0, -1.0, 0.5, -0.5]];
        // SAFETY: values has two matching observation rows and four permutation columns.
        let results = unsafe { AcrossSetsNull::new(vec![0.75, -0.75], values) }.infer();
        for (r, nes) in results.iter().zip([1.0, -1.0]) {
            assert_eq!(r.nes, nes);
            assert_eq!(r.p_value, 2.0 / 3.0);
            for stat in [r.fdr, r.fwer] {
                assert_eq!(stat, 0.5);
            }
        }
    }

    #[test]
    fn identical_observed_and_null_scores_are_not_significant() {
        for observed in [0.5, -0.5] {
            let values = Array2::from_elem((1, 3), observed);
            // SAFETY: The observation has one matching row and three permutation columns.
            let results = unsafe { AcrossSetsNull::new([observed], values) }.infer();

            assert_eq!(results[0].nes, observed.signum());
            assert_eq!(results[0].p_value, 1.0);
            assert_eq!(results[0].fdr, 1.0);
            assert_eq!(results[0].fwer, 1.0);
        }
    }

    #[test]
    fn nan_draws_are_skipped_without_excluding_their_sets_from_cross_set_references() {
        let values = array![[0.5, f64::NAN, -1.0], [0.5, 0.25, -0.5]];
        // SAFETY: values has two matching observation rows and three permutation columns.
        let results = unsafe { AcrossSetsNull::new(vec![0.5, 0.5], values) }.infer();
        assert_eq!(results[0].nes, 1.0);
        assert_eq!(results[0].p_value, 1.0);
        assert_eq!(results[0].fdr, 2.0 / 3.0);
        assert_eq!(results[0].fwer, 1.0 / 3.0);
        assert_eq!(results[1].nes, 4.0 / 3.0);
        assert_eq!(results[1].p_value, 2.0 / 3.0);
        assert_eq!(results[1].fdr, 2.0 / 3.0);
        assert_eq!(results[1].fwer, 1.0 / 3.0);
    }

    #[test]
    fn all_nan_columns_are_excluded_from_cross_set_denominators() {
        let values = array![[0.5, f64::NAN, -0.5], [0.25, f64::NAN, -0.25]];
        // SAFETY: values has two matching observation rows and three permutation columns.
        let results = unsafe { AcrossSetsNull::new(vec![0.5, -0.25], values) }.infer();
        for result in results {
            assert_eq!(result.fdr, 1.0);
            assert_eq!(result.fwer, 0.5);
        }
    }

    #[test]
    fn nan_observations_keep_their_valid_null_scores_in_cross_set_references() {
        for sign in [1.0, -1.0] {
            let values = array![[0.25, 0.75, -0.25, -0.75], [0.5, 0.5, -0.5, -0.5]] * sign;
            // SAFETY: values has two matching observation rows and four permutation columns.
            let results = unsafe { AcrossSetsNull::new([f64::NAN, 0.75 * sign], values) }.infer();

            assert!(results[0].nes.is_nan());
            assert!(results[0].p_value.is_nan());
            assert!(results[0].fdr.is_nan());
            assert!(results[0].fwer.is_nan());
            assert_eq!(results[1].nes, 1.5 * sign);
            assert_eq!(results[1].p_value, 1.0 / 3.0);
            // Only the first row reaches this threshold: one of four
            // same-direction null scores and one of four round extremes.
            assert_eq!(results[1].fdr, 0.25);
            assert_eq!(results[1].fwer, 0.25);
        }
    }

    #[test]
    fn a_missing_observed_direction_keeps_usable_null_values_in_cross_set_references() {
        let values = array![[0.5, 0.5], [1.0, -1.0]];
        // SAFETY: values has two matching observation rows and two permutation columns.
        let results = unsafe { AcrossSetsNull::new(vec![-1.0, 1.0], values) }.infer();
        assert!(results[0].nes.is_nan());
        assert_eq!(results[0].p_value, 1.0);
        assert!(results[0].fdr.is_nan());
        assert!(results[0].fwer.is_nan());
        assert_eq!(results[1].fdr, 1.0);
        assert_eq!(results[1].fwer, 1.0);
    }

    #[test]
    fn cross_set_infer_preserves_infinite_nes_when_the_mean_underflows() {
        for sign in [1.0, -1.0] {
            let values = array![[sign * f64::from_bits(1), 0.0]];
            // SAFETY: The observation has one matching row and two permutation columns.
            let results = unsafe { AcrossSetsNull::new([sign], values) }.infer();
            assert_eq!(results[0].nes, sign * f64::INFINITY);
            assert_eq!(results[0].p_value, 1.0 / 3.0);
            assert_eq!(results[0].fdr, 1.0);
            assert_eq!(results[0].fwer, 1.0);
        }
    }

    #[test]
    fn cross_set_nes_and_p_use_the_observations_direction() {
        for (observed, nes) in [(0.5, 4.0 / 3.0), (-1.0, -4.0 / 3.0)] {
            let values = array![[0.25, 0.5, -0.5, -1.0]];
            // SAFETY: The observation has one matching row and four permutation columns.
            let results = unsafe { AcrossSetsNull::new([observed], values) }.infer();
            assert_eq!(results[0].nes, nes);
            assert_eq!(results[0].p_value, 2.0 / 3.0);
        }
    }

    #[test]
    fn infinite_null_nes_count_toward_fdr_and_fwer() {
        let values = array![[f64::INFINITY, 1.0], [f64::NEG_INFINITY, -1.0]];
        let mut statistics = [2.0, -2.0].map(|nes| Stats {
            nes,
            p_value: 0.5,
            fdr: f64::NAN,
            fwer: f64::NAN,
        });

        estimate_fdr_fwer(values.view(), &mut statistics);

        for result in statistics {
            assert_eq!(result.fdr, 0.5);
            assert_eq!(result.fwer, 0.5);
        }
    }

    #[test]
    fn all_nan_null_values_give_nan_nes_and_unit_p_without_cross_set_references() {
        // SAFETY: The observation has one matching row and two permutation columns.
        let results =
            unsafe { AcrossSetsNull::new(vec![0.5], array![[f64::NAN, f64::NAN]]) }.infer();
        assert!(results[0].nes.is_nan());
        assert_eq!(results[0].p_value, 1.0);
        assert!(results[0].fdr.is_nan());
        assert!(results[0].fwer.is_nan());
    }

    #[test]
    fn cross_set_infer_counts_zero_in_both_direction_means() {
        for observed in [1.0, -1.0] {
            let values = array![[0.0, 1.0, -1.0]];
            // SAFETY: The observation has one matching row and three permutation columns.
            let results = unsafe { AcrossSetsNull::new([observed], values) }.infer();
            assert_eq!(results[0].nes, observed * 2.0);
            assert_eq!(results[0].p_value, 2.0 / 3.0);
            assert_eq!(results[0].fdr, 0.5);
        }
    }

    #[test]
    fn cross_set_normalization_uses_the_positive_mean_for_both_signed_zeros() {
        let values = array![[0.0, -0.0, -1.0]];
        // SAFETY: The observation has one matching row and three permutation columns.
        let results = unsafe { AcrossSetsNull::new([-1.0], values) }.infer();
        assert_eq!(results[0].nes, -3.0);
        assert_eq!(results[0].p_value, 0.5);
        // Both zeros divide by the zero positive mean and become NaN, so
        // only the negative score remains in the FDR and FWER references.
        assert_eq!(results[0].fdr, 1.0);
        assert_eq!(results[0].fwer, 1.0);
    }

    #[test]
    fn a_zero_mean_row_has_no_cross_set_reference_but_keeps_its_p_value() {
        // SAFETY: The observation has one matching row and two permutation columns.
        let results = unsafe { AcrossSetsNull::new(vec![1.0], array![[0.0, 0.0]]) }.infer();
        assert_eq!(results[0].nes, f64::INFINITY);
        assert_eq!(results[0].p_value, 1.0 / 3.0);
        assert!(results[0].fdr.is_nan());
        assert!(results[0].fwer.is_nan());
    }

    #[test]
    fn parallel_tail_counts_include_the_last_column_of_a_partial_chunk() {
        let values = Array2::from_shape_fn((2, 1025).f(), |(set, round)| {
            let magnitude = if round == 1024 { 2.0 } else { 1.0 };
            if set == 0 { magnitude } else { -magnitude }
        });
        let mut statistics = [2.0, -2.0].map(|nes| Stats {
            nes,
            p_value: 0.5,
            fdr: f64::NAN,
            fwer: f64::NAN,
        });
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        pool.install(|| estimate_fdr_fwer(values.view(), &mut statistics));

        // Only the last column reaches either observation. Omitting the short
        // final chunk would incorrectly give zero for both tails.
        for stats in statistics {
            assert_eq!(stats.fdr, 1.0 / 1025.0);
            assert_eq!(stats.fwer, 1.0 / 1025.0);
        }
    }

    #[test]
    fn parallel_tail_counts_respect_row_and_column_major_layouts() {
        let rounds = [
            [1.5, 0.5],
            [0.5, 1.5],
            [-0.5, -1.5],
            [-1.5, -0.5],
            [f64::NAN; 2],
        ];
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for column_major in [false, true] {
            let values = Array2::from_shape_fn((2, 257).set_f(column_major), |(set, round)| {
                rounds[round % rounds.len()][set]
            });
            let mut statistics = [1.5, -1.5].map(|nes| Stats {
                nes,
                p_value: 0.5,
                fdr: f64::NAN,
                fwer: f64::NAN,
            });

            pool.install(|| estimate_fdr_fwer(values.view(), &mut statistics));

            // Half of each sign's values reach its threshold. The final two
            // columns add positive extrema: 104 positive and 102 negative out
            // of 206 usable permutations. All-NaN columns do not count.
            assert_eq!(statistics[0].fdr, 0.5);
            assert_eq!(statistics[1].fdr, 0.5);
            assert_eq!(statistics[0].fwer, 52.0 / 103.0);
            assert_eq!(statistics[1].fwer, 51.0 / 103.0);
        }
    }

    #[test]
    fn inference_is_bitwise_identical_with_one_and_four_workers() {
        let rounds = [
            [0.25, 0.75],
            [0.75, 0.25],
            [-0.25, -0.75],
            [-0.75, -0.25],
            [f64::NAN; 2],
        ];
        let values = Array2::from_shape_fn((2, 1025).f(), |(set, round)| {
            rounds[round % rounds.len()][set]
        });
        let serial_pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let parallel_pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let serial = serial_pool.install(|| {
            // SAFETY: values has two matching observation rows and 1,025 permutation columns.
            unsafe { AcrossSetsNull::new([0.75, -0.75], values.clone()) }.infer()
        });
        let parallel = parallel_pool.install(|| {
            // SAFETY: values has two matching observation rows and 1,025 permutation columns.
            unsafe { AcrossSetsNull::new([0.75, -0.75], values) }.infer()
        });

        assert_eq!(serial.len(), 2);
        assert_eq!(parallel.len(), 2);
        assert_eq!(serial[0].nes, 1.5);
        assert_eq!(serial[1].nes, -1.5);
        for (serial, parallel) in serial.iter().zip(&parallel) {
            // Each sign has 410 draws, of which 205 reach the observation.
            assert_eq!(serial.p_value, 206.0 / 411.0);
            assert_eq!(serial.fdr, 0.5);
            assert_eq!(serial.fwer, 0.5);
            assert_eq!(serial.nes.to_bits(), parallel.nes.to_bits());
            assert_eq!(serial.p_value.to_bits(), parallel.p_value.to_bits());
            assert_eq!(serial.fdr.to_bits(), parallel.fdr.to_bits());
            assert_eq!(serial.fwer.to_bits(), parallel.fwer.to_bits());
        }
    }

    #[test]
    fn construction_takes_completed_scores_without_copying_the_matrix() {
        let values = array![[0.5, 0.5], [0.5, 0.5]];
        let pointer = values.as_ptr();
        // SAFETY: values has two matching observation rows and two permutation columns.
        let reference = unsafe { AcrossSetsNull::new([0.5, 1.0], values) };
        assert_eq!(reference.values.as_ptr(), pointer);
        assert_eq!(reference.values.dim(), (2, 2));
    }
}
