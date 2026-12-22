use super::EnrichmentProfile;

/// Prepared scoring data for one gene set, with its score and running curve.
///
/// Obtain observed walks from [`super::Enrichment::walks`], or sampled walks
/// from its [`redrawn`](super::Enrichment::redrawn),
/// [`shuffle`](super::Enrichment::shuffle), and
/// [`prefix`](super::Enrichment::prefix) methods.
/// Use [`Self::score`] for the enrichment score, or [`Self::profile`] for the
/// score, peak position, and complete curve. The walk owns its prepared data.
/// If any hit weights are infinite, those hits share a total increase of one
/// equally; finite-weight hits contribute zero and remain hits.
#[derive(Debug, Clone)]
pub struct EnrichmentWalk {
    total: usize,
    hits: Vec<usize>,
    increments: Option<Vec<f64>>,
    decrement: f64,
}

impl EnrichmentWalk {
    /// Computes hit increments and the decrease per missed position.
    /// Infinite hit weights share the upward contribution equally. Walks without
    /// hits or misses, or with all-zero hit weights, have unavailable increments.
    ///
    /// # Contract
    /// `hits` must be strictly increasing, with every position below `weights.len()`.
    /// `weights` must be nonnegative and contain no NaN; infinity is allowed.
    pub(super) fn new(weights: &[f64], hits: Vec<usize>) -> Self {
        let decrement = 1.0 / (weights.len() - hits.len()) as f64;
        let increments = Self::compute_increments(weights, &hits);
        Self {
            total: weights.len(),
            hits,
            increments,
            decrement,
        }
    }

    /// Computes increments at new hit positions, retaining the miss decrease.
    ///
    /// # Contract
    /// `weights.len()` must equal this ranking's length. The weights must be
    /// nonnegative and contain no NaN; infinity is allowed. `hits` must have the
    /// same length as the original positions, remain strictly increasing, and
    /// lie within `weights`.
    pub(super) fn with_repositioned_hits(&self, weights: &[f64], hits: Vec<usize>) -> Self {
        let increments = Self::compute_increments(weights, &hits);
        Self {
            total: self.total,
            hits,
            increments,
            decrement: self.decrement,
        }
    }

    fn compute_increments(weights: &[f64], hits: &[usize]) -> Option<Vec<f64>> {
        // Enrichment needs both hits and misses; their counts are enough to
        // rule out these walks without reading any weights.
        if hits.is_empty() || hits.len() == weights.len() {
            return None;
        }

        // Only hit weights contribute to the upward steps. Their maximum is
        // the common scale used below to avoid summing large weights directly.
        let scale = hits
            .iter()
            .map(|&i| {
                // SAFETY: new and with_repositioned_hits require hits below this
                // weights.len(). Their callers enumerate the paired ranking or
                // sample/permute positions within that same length. Both slices
                // remain shared and unchanged during this calculation.
                unsafe { *weights.get_unchecked(i) }
            })
            // The weight contract excludes NaN, so a comparison is sufficient.
            // This also keeps positive infinity as the maximum.
            .fold(
                0.0,
                |scale, weight| {
                    if weight > scale { weight } else { scale }
                },
            );
        if scale == 0.0 {
            // All hit weights are zero, so there is no upward contribution to normalize.
            return None;
        }
        if scale.is_infinite() {
            // Infinity does not retain relative magnitudes. By our scoring rule,
            // infinite-weight hits share the upward contribution equally; finite
            // hits contribute zero. This avoids both infinity / infinity and
            // infinity * 0, while keeping an increment for every hit.
            let infinite_count = hits
                .iter()
                .filter(|&&i| {
                    // SAFETY: i comes from the unchanged hits slice supplied by
                    // the constructors, where every position is below weights.len().
                    unsafe { weights.get_unchecked(i).is_infinite() }
                })
                .count();
            let infinite_increment = 1.0 / infinite_count as f64;
            return Some(
                hits.iter()
                    .map(|&i| {
                        // SAFETY: Counting infinite weights changed neither slice;
                        // each hit still indexes the same weights as in the max pass.
                        if unsafe { weights.get_unchecked(i).is_infinite() } {
                            infinite_increment
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            );
        }
        // Each scaled weight lies in [0, 1], and at least one is exactly 1.
        // The sum therefore stays positive even when the original weights are
        // subnormal, and cannot overflow as an unscaled sum of large weights can.
        let mut sum = 0.0;
        let mut increments: Vec<_> = hits
            .iter()
            .map(|&i| {
                // SAFETY: The constructor-supplied hits remain below weights.len().
                // Only sum and the new increments buffer change in this pass.
                let increment = unsafe { weights.get_unchecked(i) / scale };
                sum += increment;
                increment
            })
            .collect();
        // In exact arithmetic, (weight / scale) / sum equals weight / total hit
        // weight. These increments sum to one, subject to floating-point rounding.
        for increment in &mut increments {
            *increment /= sum;
        }
        Some(increments)
    }

    /// Returns zero-based hit positions in ranking order.
    pub fn hits(&self) -> &[usize] {
        &self.hits
    }

    /// Returns the number of hit positions, counting repeated gene identities.
    pub fn hit_count(&self) -> usize {
        self.hits.len()
    }

    /// Returns the number of ranking positions outside the gene set.
    pub fn miss_count(&self) -> usize {
        self.total - self.hits.len()
    }

    /// Returns the enrichment score and its zero-based peak position.
    ///
    /// Equal absolute peaks retain the first occurrence. Each run of misses is
    /// subtracted in one step, so rounding can differ from scanning the running
    /// curve, including the sign when opposite peaks have nearly equal magnitudes.
    /// Returns `(NaN, total)` when there are no hits, no misses, or only zero hit
    /// weights; `total` is the ranking length, not a valid peak position.
    #[inline]
    pub fn score(&self) -> (f64, usize) {
        let Some(increments) = self.increments.as_deref() else {
            return (f64::NAN, self.total);
        };
        let mut offset = 0;
        let mut minimum = 0.0f64;
        let mut maximum = 0.0f64;
        let mut minimum_at = 0;
        let mut maximum_at = 0;
        let mut score = 0.0f64;
        for (&hit, &increment) in self.hits.iter().zip(increments) {
            // A miss run can only lower the minimum; its starting score was
            // already considered for the maximum at the preceding hit.
            // A valid slice spans at most isize::MAX bytes, so the source f64
            // slice has at most isize::MAX / 8 elements. The gap is bounded by
            // that length; converting it to isize therefore preserves its value.
            // See https://doc.rust-lang.org/std/slice/fn.from_raw_parts.html#safety.
            // On x86-64 targets without unsigned 64-bit-to-f64 instructions,
            // signed conversion avoids extra instructions for unsigned conversion.
            score -= (hit - offset) as isize as f64 * self.decrement;
            if score < minimum {
                minimum = score;
                // A strict decrease requires at least one miss, so hit > 0.
                minimum_at = hit - 1;
            }
            score += increment;
            // Nonnegative hit increments can only raise the maximum.
            if score > maximum {
                maximum = score;
                maximum_at = hit;
            }
            offset = hit + 1;
        }
        // In exact arithmetic, trailing misses return the walk toward zero,
        // so they cannot produce a more extreme peak. The dense profile may
        // retain a rounding residual instead of ending at exactly zero.
        if maximum > -minimum || (maximum == -minimum && maximum_at < minimum_at) {
            (maximum, maximum_at)
        } else {
            (minimum, minimum_at)
        }
    }

    /// Returns the enrichment score, peak position, and complete running curve.
    ///
    /// With no hits, no misses, or only zero hit weights, returns a NaN score,
    /// a peak equal to the ranking length, and an empty running vector.
    /// The score and peak come from [`Self::score`]; the curve is accumulated one
    /// position at a time and may differ in rounding at or around the peak.
    #[inline]
    pub fn profile(&self) -> EnrichmentProfile {
        let (es, peak) = self.score();
        let Some(increments) = self.increments.as_deref() else {
            return EnrichmentProfile {
                es,
                peak,
                running: Vec::new(),
            };
        };
        let hits = &self.hits;
        let mut running = vec![-self.decrement; self.total];
        for (&hit, &increment) in hits.iter().zip(increments) {
            // SAFETY: new stores total = weights.len() with every hit below total;
            // with_repositioned_hits preserves that length and bounds new hits
            // by it. Neither field is mutated afterward. running has total elements,
            // and this temporary mutable borrow ends before the next iteration.
            unsafe {
                *running.get_unchecked_mut(hit) = increment;
            }
        }
        let mut score = 0.0_f64;
        for delta in &mut running {
            score += *delta;
            *delta = score;
        }
        EnrichmentProfile { es, peak, running }
    }
}

#[cfg(test)]
mod tests {
    use super::EnrichmentWalk;

    #[test]
    fn finite_hit_weights_are_normalized() {
        assert_eq!(
            EnrichmentWalk::compute_increments(&[4.0, 2.0, 2.0, 0.0], &[0, 1, 2]),
            Some(vec![0.5, 0.25, 0.25])
        );
    }

    #[test]
    fn empty_hits_have_no_increments() {
        assert_eq!(EnrichmentWalk::compute_increments(&[1.0, 2.0], &[]), None);
    }

    #[test]
    fn full_hits_have_no_increments() {
        assert_eq!(
            EnrichmentWalk::compute_increments(&[1.0, 2.0], &[0, 1]),
            None
        );
    }

    #[test]
    fn zero_hit_weights_have_no_increments() {
        assert_eq!(
            EnrichmentWalk::compute_increments(&[1.0, 0.0, 1.0, 0.0], &[1, 3]),
            None
        );
    }

    #[test]
    fn repositioned_hits_reuse_decrement_and_update_increments() {
        let weights = [4.0, 2.0, 2.0];
        let original = EnrichmentWalk::new(&weights, vec![0, 1]);
        let moved = original.with_repositioned_hits(&weights, vec![1, 2]);
        assert_eq!(original.decrement, 1.0);
        assert_eq!(moved.decrement, original.decrement);
        assert_eq!(original.increments, Some(vec![2.0 / 3.0, 1.0 / 3.0]));
        assert_eq!(moved.increments, Some(vec![0.5, 0.5]));
        assert_eq!(moved.total, 3);
        assert_eq!(moved.hits, [1, 2]);
    }

    #[test]
    fn infinite_hit_weights_share_increments_with_zero_for_finite_hits() {
        let weights = [f64::INFINITY, f64::MAX, f64::INFINITY, f64::INFINITY];
        let walk = EnrichmentWalk::new(&weights, vec![0, 1, 2]);
        assert_eq!(walk.increments, Some(vec![0.5, 0.0, 0.5]));
        assert_eq!(walk.hits, [0, 1, 2]);
        assert_eq!(walk.decrement, 1.0);
    }

    #[test]
    fn repositioning_can_restore_increments_to_an_unscorable_walk() {
        let weights = [0.0, 0.0, 3.0, 1.0];
        let original = EnrichmentWalk::new(&weights, vec![0, 1]);

        let moved = original.with_repositioned_hits(&weights, vec![2, 3]);

        assert_eq!(original.increments, None);
        assert_eq!(moved.increments, Some(vec![0.75, 0.25]));
    }

    #[test]
    fn repositioning_replaces_finite_increments_with_infinite_hit_shares() {
        let weights = [3.0, 1.0, f64::INFINITY, f64::INFINITY];
        let original = EnrichmentWalk::new(&weights, vec![0, 1]);

        let moved = original.with_repositioned_hits(&weights, vec![2, 3]);

        assert_eq!(moved.increments, Some(vec![0.5, 0.5]));
    }

    #[test]
    fn score_finds_the_negative_peak_before_a_hit() {
        let walk = EnrichmentWalk::new(&[7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], vec![4, 6]);
        assert_eq!(walk.score(), (-0.8, 3));
    }

    #[test]
    fn score_handles_consecutive_hits_at_the_start_of_the_ranking() {
        let walk = EnrichmentWalk::new(&[1.0; 6], vec![0, 1]);
        assert_eq!(walk.score(), (1.0, 1));
    }

    #[test]
    fn score_combines_misses_before_the_last_ranked_hit() {
        let walk = EnrichmentWalk::new(&[1.0; 5], vec![4]);

        assert_eq!(walk.score(), (-1.0, 3));
    }

    #[test]
    fn score_keeps_the_first_positive_peak_when_opposite_peaks_are_equal() {
        let walk = EnrichmentWalk::new(&[1.0; 4], vec![0, 3]);
        assert_eq!(walk.score(), (0.5, 0));
    }

    #[test]
    fn score_keeps_the_first_negative_peak_when_opposite_peaks_are_equal() {
        let walk = EnrichmentWalk::new(&[1.0; 4], vec![1, 2]);
        assert_eq!(walk.score(), (-0.5, 0));
    }

    #[test]
    fn profile_uses_the_sparse_peak_and_preserves_the_sequential_curve() {
        let walk = EnrichmentWalk::new(&[1.0; 9], vec![0, 4, 8]);
        let profile = walk.profile();
        // Merging each three-miss gap selects the negative 1/3 peak, although
        // the sequential curve has equal opposite peaks and reaches +1/3 first.
        assert_eq!(walk.score(), (-0.33333333333333337, 7));
        assert_eq!((profile.es, profile.peak), walk.score());
        assert_eq!(
            profile.running,
            [
                0.3333333333333333,
                0.16666666666666666,
                0.0,
                -0.16666666666666666,
                0.16666666666666666,
                0.0,
                -0.16666666666666666,
                -0.3333333333333333,
                0.0,
            ]
        );
    }

    #[test]
    fn score_finds_a_weighted_positive_peak_after_a_gap() {
        let walk = EnrichmentWalk::new(&[1.0, 8.0, 3.0, 7.0], vec![0, 2]);

        assert_eq!(walk.score(), (0.5, 2));
    }

    #[test]
    fn profile_accumulates_weighted_hits_and_misses_in_ranking_order() {
        let walk = EnrichmentWalk::new(&[3.0, 8.0, 1.0, 7.0], vec![0, 2]);

        let profile = walk.profile();

        assert_eq!(profile.running, [0.75, 0.25, 0.5, 0.0]);
    }

    #[test]
    fn profile_accumulates_trailing_misses_one_step_at_a_time() {
        let walk = EnrichmentWalk::new(&[4.0, 3.0, 2.0, 1.0], vec![0]);
        let profile = walk.profile();

        // Repeated subtraction of 1/3 retains the rounding residual at the end.
        assert_eq!(
            profile.running,
            [
                1.0,
                0.6666666666666667,
                0.3333333333333334,
                1.1102230246251565e-16
            ]
        );
        assert_eq!(profile.es, 1.0);
        assert_eq!(profile.peak, 0);
    }

    #[test]
    fn profile_keeps_the_first_of_equal_opposite_peaks() {
        let walk = EnrichmentWalk::new(&[1.0; 4], vec![1, 2]);
        let profile = walk.profile();

        assert_eq!(profile.running, [-0.5, 0.0, 0.5, 0.0]);
        assert_eq!(profile.es, -0.5);
        assert_eq!(profile.peak, 0);
    }

    #[test]
    fn zero_hit_weights_produce_a_profile_with_an_empty_running_curve() {
        let walk = EnrichmentWalk::new(&[3.0, 0.0, 0.0], vec![1, 2]);
        assert!(walk.score().0.is_nan());
        assert_eq!(walk.score().1, 3);
        let profile = walk.profile();
        assert!(profile.es.is_nan());
        assert_eq!(profile.peak, 3);
        assert!(profile.running.is_empty());
    }

    #[test]
    fn no_hits_produce_a_nan_score_and_an_empty_running_curve() {
        let walk = EnrichmentWalk::new(&[3.0, 2.0, 1.0], vec![]);
        assert!(walk.score().0.is_nan());
        assert_eq!(walk.score().1, 3);
        let profile = walk.profile();
        assert!(profile.es.is_nan());
        assert_eq!(profile.peak, 3);
        assert!(profile.running.is_empty());
    }

    #[test]
    fn no_misses_produce_a_nan_score_and_an_empty_running_curve() {
        let walk = EnrichmentWalk::new(&[3.0, 2.0, 1.0], vec![0, 1, 2]);
        assert!(walk.score().0.is_nan());
        assert_eq!(walk.score().1, 3);
        let profile = walk.profile();
        assert!(profile.es.is_nan());
        assert_eq!(profile.peak, 3);
        assert!(profile.running.is_empty());
    }

    #[test]
    fn an_empty_ranking_produces_a_nan_score_and_an_empty_running_curve() {
        let walk = EnrichmentWalk::new(&[], vec![]);
        assert!(walk.score().0.is_nan());
        assert_eq!(walk.score().1, 0);
        let profile = walk.profile();
        assert!(profile.es.is_nan());
        assert_eq!(profile.peak, 0);
        assert!(profile.running.is_empty());
    }

    #[test]
    fn a_single_infinite_hit_has_the_entire_positive_increment() {
        let walk = EnrichmentWalk::new(&[f64::INFINITY, 2.0, 1.0], vec![0]);
        assert_eq!(walk.score(), (1.0, 0));
        assert_eq!(walk.profile().running, [1.0, 0.5, 0.0]);
    }

    #[test]
    fn an_infinite_miss_does_not_change_the_finite_hit_increment() {
        let walk = EnrichmentWalk::new(&[f64::INFINITY, 2.0, 1.0], vec![1]);
        assert_eq!(walk.score(), (-0.5, 0));
        assert_eq!(walk.profile().running, [-0.5, 0.5, 0.0]);
    }

    #[test]
    fn infinite_hits_share_increments_and_finite_hits_remain_hits() {
        let weights = [f64::INFINITY, f64::MAX, 2.0, f64::INFINITY, 1.0];
        let walk = EnrichmentWalk::new(&weights, vec![0, 1, 3]);
        let profile = walk.profile();
        assert_eq!(walk.score(), (0.5, 0));
        assert_eq!(profile.running, [0.5, 0.5, 0.0, 0.5, 0.0]);
        assert_eq!(walk.hit_count(), 3);
        assert_eq!(walk.miss_count(), 2);
    }

    #[test]
    fn finite_hits_keep_zero_increments_after_a_negative_peak() {
        let weights = [9.0, f64::INFINITY, 4.0, f64::INFINITY, 2.0];
        let walk = EnrichmentWalk::new(&weights, vec![1, 2, 3, 4]);
        let profile = walk.profile();
        assert_eq!(walk.score(), (-1.0, 0));
        assert_eq!(profile.running, [-1.0, -0.5, -0.5, 0.0, 0.0]);
        assert_eq!(walk.hit_count(), 4);
        assert_eq!(walk.miss_count(), 1);
    }

    #[test]
    fn two_infinite_hits_share_the_increase_equally() {
        let walk = EnrichmentWalk::new(&[f64::INFINITY, 1.0, f64::INFINITY], vec![0, 2]);
        assert_eq!(walk.score(), (0.5, 0));
        assert_eq!(walk.profile().running, [0.5, -0.5, 0.0]);
    }

    #[test]
    fn summing_large_finite_weights_does_not_overflow_normalization() {
        let walk = EnrichmentWalk::new(&[1e308, 1e308, 1.0], vec![0, 1]);
        let profile = walk.profile();
        assert_eq!(walk.score().0, 1.0);
        assert_eq!(profile.es, 1.0);
        assert_eq!(profile.running, [0.5, 1.0, 0.0]);
    }

    #[test]
    fn subnormal_hit_weights_have_finite_scores_and_curves() {
        for weight in [f64::from_bits(1), 1e-320] {
            let walk = EnrichmentWalk::new(&[weight, weight, 0.0], vec![0, 1]);
            let profile = walk.profile();

            assert_eq!(walk.score().0, 1.0);
            assert_eq!(profile.es, 1.0);
            assert_eq!(profile.peak, 1);
            assert_eq!(profile.running, [0.5, 1.0, 0.0]);
        }
    }

    #[test]
    fn common_weight_scaling_preserves_unequal_hit_increments() {
        for scale in [1.0, 1e-320, 2.5e307] {
            let walk =
                EnrichmentWalk::new(&[4.0 * scale, 2.0 * scale, 2.0 * scale, 0.0], vec![0, 1, 2]);
            let profile = walk.profile();

            assert_eq!(walk.score().0, 1.0);
            assert_eq!(profile.es, 1.0);
            assert_eq!(profile.peak, 2);
            assert_eq!(profile.running, [0.5, 0.75, 1.0, 0.0]);
        }
    }

    #[test]
    fn missed_weights_do_not_affect_hit_scaling() {
        for missed_weight in [f64::MAX, f64::INFINITY] {
            let walk = EnrichmentWalk::new(&[missed_weight, 1e-320, 1e-320, 0.0], vec![1, 2]);
            let profile = walk.profile();

            assert_eq!(walk.score().0, -0.5);
            assert_eq!(profile.es, -0.5);
            assert_eq!(profile.peak, 0);
            assert_eq!(profile.running, [-0.5, 0.0, 0.5, 0.0]);
        }
    }
}
