use std::{cmp::Reverse, iter::FusedIterator, slice};

use rand::{Rng, seq::index::sample};

use super::EnrichmentWalk;

/// An iterator producing owned walks from one shared draw of ranking positions.
///
/// Created by [`super::super::Enrichment::prefix`]. Items follow the source gene set order.
/// Use [`Self::scores`] to collect scores without retaining the generated walks.
///
/// # Sampling
///
/// Let `N` be the ranking length and `K` the largest gene set hit count. Draw
/// `K` distinct positions uniformly from `0..N`, keeping their random order.
/// A gene set with `k` hits uses the first `k` drawn positions, then sorts those
/// positions into ranking order for scoring.
///
/// For example, one shared draw produces these samples:
///
/// ```text
/// Draw order: [3, 0, 5]
///
/// Hit count    Selected positions    Positions used for scoring
///     1              [3]                       [3]
///     2             [3, 0]                    [0, 3]
///     3            [3, 0, 5]                  [0, 3, 5]
/// ```
///
/// Every subset of `k` ranking positions has the same probability of being
/// selected. Each gene set therefore has the same sampling distribution as drawing
/// its positions separately, uniformly and without replacement.
///
/// Across gene sets, the samples are dependent: smaller samples are contained in
/// larger ones, and equal hit counts yield identical positions and scores.
/// Original gene set intersections are not preserved. Select the first `k`
/// positions in draw order; selecting them after sorting the entire draw would
/// favor positions near the start of the ranking.
///
/// Randomness is consumed when this iterator is created. Skipping or reversing
/// iteration does not change a gene set's sample; another call to
/// [`super::super::Enrichment::prefix`] draws a new shared sample.
/// A clone yields the same remaining samples.
#[derive(Debug, Clone)]
pub struct Prefix<'weights, 'walk> {
    weights: &'weights [f64],
    walks: slice::Iter<'walk, EnrichmentWalk>,
    draw: Vec<usize>,
}

impl<'weights, 'walk> Prefix<'weights, 'walk> {
    /// Samples positions once, then yields walks in the input slice's order.
    ///
    /// The number of sampled positions is the largest input hit count.
    /// This call advances `rng`; advancing the iterator uses no randomness.
    ///
    /// # Contract
    /// `weights` must be nonnegative and contain no NaN. Its length must match
    /// the ranking length of every item in `walks`.
    pub(in crate::core::enrichment) fn new<R: Rng + ?Sized>(
        weights: &'weights [f64],
        walks: &'walk [EnrichmentWalk],
        rng: &mut R,
    ) -> Self {
        let count = walks
            .iter()
            .map(EnrichmentWalk::hit_count)
            .max()
            .unwrap_or(0);
        // sample() returns distinct positions in uniformly shuffled order. This
        // has the distribution of the first K entries of a uniform permutation
        // of all N positions. Each ordered k-prefix has equally many completions,
        // so each unordered k-subset has probability 1 / C(N, k), where C is the
        // binomial coefficient. Keep the draw order to preserve this property
        // for every k <= K without generating a separate sample for each size.
        let draw = sample(rng, weights.len(), count).into_vec();
        Self {
            weights,
            walks: walks.iter(),
            draw,
        }
    }

    /// Returns the remaining ES values in order without advancing the iterator.
    ///
    /// Each value follows [`EnrichmentWalk::score`], including NaN for
    /// an unavailable score. Items already yielded or skipped are not included.
    pub fn scores(&self) -> Vec<f64> {
        // Collect (output index, &Walk) for the unconsumed items. These indices
        // refer to the returned Vec, even if iteration has already skipped items.
        // Sorting this temporary Vec leaves the source iterator unchanged.
        let mut indexed_walks: Vec<_> = self.walks.as_slice().iter().enumerate().collect();
        // retain() cannot restore removed positions, so process larger samples
        // first. Sorting also puts equal hit counts together for score reuse.
        indexed_walks.sort_unstable_by_key(|(_, walk)| Reverse(walk.hit_count()));
        let Some(&(_, largest)) = indexed_walks.first() else {
            return Vec::new();
        };

        // Only the largest remaining sample is needed. Keep each position's
        // original draw offset: a k-hit sample consists of offsets 0..k, even
        // after the positions are sorted. Work on a copy so repeated calls and
        // subsequent iteration still use the same original draw.
        // SAFETY: new stores exactly the maximum source hit count in self.draw.
        // self.walks can only lose items as it advances; the borrowed walks and
        // self.draw do not change. Thus largest.hit_count() <= self.draw.len().
        let mut draw: Vec<_> = unsafe { self.draw.get_unchecked(..largest.hit_count()) }
            .iter()
            .copied()
            .enumerate()
            .collect();
        // Sort positions once while retaining their draw offsets. For the draw
        // [3, 0, 5], the sorted (offset, hit) pairs are [(1, 0), (0, 3), (2, 5)].
        // Keeping offsets < 2 yields hits [0, 3]; keeping offsets < 1 yields [3].
        draw.sort_unstable_by_key(|&(_, hit)| hit);
        // Every output index occurs in exactly one group below and is assigned
        // its computed ES, including NaN for unavailable scores.
        let mut scores = vec![0.0; indexed_walks.len()];
        for group in
            indexed_walks.chunk_by(|(_, walk1), (_, walk2)| walk1.hit_count() == walk2.hit_count())
        {
            // SAFETY: slice::chunk_by yields nonempty groups, so index 0 exists.
            let base = unsafe { group.get_unchecked(0).1 };
            // Counts decrease between groups, so all offsets needed by this
            // sample are still present. Removing later offsets preserves the
            // sorted hit order and leaves exactly the first k original draws.
            draw.retain(|&(offset, _)| offset < base.hit_count());
            let hits = draw.iter().map(|&(_, hit)| hit).collect();
            // Equal hit counts select the same positions in this ranking, so
            // they share both the prepared increments and the resulting score.
            // The unchanged hit count also lets base reuse its miss decrement.
            let score = base.with_repositioned_hits(self.weights, hits).score().0;
            // Write back by the saved indices, undoing the temporary size order.
            for &(index, _) in group {
                // SAFETY: enumerate assigned 0..indexed_walks.len() before sorting.
                // Sorting and grouping retain those indices, and scores has that
                // exact length for the whole loop. Each mutable borrow ends here.
                unsafe {
                    *scores.get_unchecked_mut(index) = score;
                }
            }
        }
        scores
    }

    fn draw(&self, base: &EnrichmentWalk) -> EnrichmentWalk {
        // SAFETY: next/nth and next_back/nth_back pass a walk from the original
        // borrowed slice. new sized self.draw to that slice's maximum hit count,
        // so base.hit_count() <= self.draw.len(), even after skipping items.
        let mut hits = unsafe { self.draw.get_unchecked(..base.hit_count()) }.to_vec();
        // Sort only after selecting the first k sampled positions. Sorting the
        // shared draw first would bias smaller sets toward the ranking's start.
        hits.sort_unstable();
        base.with_repositioned_hits(self.weights, hits)
    }
}

impl Iterator for Prefix<'_, '_> {
    type Item = EnrichmentWalk;

    fn next(&mut self) -> Option<Self::Item> {
        self.nth(0)
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let base = self.walks.nth(n)?;
        Some(self.draw(base))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.walks.size_hint()
    }
}

impl DoubleEndedIterator for Prefix<'_, '_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.nth_back(0)
    }

    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let base = self.walks.nth_back(n)?;
        Some(self.draw(base))
    }
}

impl ExactSizeIterator for Prefix<'_, '_> {}

impl FusedIterator for Prefix<'_, '_> {}

#[cfg(test)]
mod tests {
    use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};

    use super::*;

    #[test]
    fn iteration_retains_source_hit_counts_in_order() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let walks = [vec![0, 1], vec![], vec![3]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let samples = Prefix::new(&weights, &walks, &mut ChaCha8Rng::seed_from_u64(17));

        let counts: Vec<_> = samples.map(|walk| walk.hit_count()).collect();
        assert_eq!(counts, [2, 0, 1]);
    }

    #[test]
    fn scores_use_one_shared_sample_per_round() {
        let weights = [1.0; 4];
        let walks = [vec![0], vec![0, 2], vec![3]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let mut rng = ChaCha8Rng::seed_from_u64(17);

        // The shared draws are [3, 2], then [0, 2].
        let first = Prefix::new(&weights, &walks, &mut rng).scores();
        assert_eq!(first, [-1.0, -1.0, -1.0]);
        let second = Prefix::new(&weights, &walks, &mut rng).scores();
        assert_eq!(second, [1.0, 0.5, 1.0]);
    }

    #[test]
    fn scores_preserve_set_order_and_share_equal_hit_counts() {
        let weights = [1.0; 5];
        let walks = [1, 2, 1, 3].map(|count| EnrichmentWalk::new(&weights, (0..count).collect()));
        let iter = Prefix {
            weights: &weights,
            walks: walks.iter(),
            draw: vec![4, 0, 1],
        };
        let scores = iter.scores();
        assert_eq!(scores[0], -1.0);
        assert_eq!(scores[1], 0.5);
        assert_eq!(scores[2], -1.0);
        assert_eq!(scores[3], 2.0 / 3.0);
    }

    #[test]
    fn scores_retain_valid_subsets_when_larger_draws_are_unscorable() {
        let weights = [f64::INFINITY, 4.0, 0.0, 2.0];
        let walks =
            [4, 1, 2, 0, 3, 2].map(|count| EnrichmentWalk::new(&weights, (0..count).collect()));
        let iter = Prefix {
            weights: &weights,
            walks: walks.iter(),
            draw: vec![2, 0, 1, 3],
        };
        let scores = iter.scores();
        assert_eq!(scores.len(), 6);
        for index in [0, 1, 3] {
            assert!(scores[index].is_nan());
        }
        for index in [2, 4, 5] {
            assert_eq!(scores[index], 1.0);
        }
    }

    #[test]
    fn batched_scores_match_each_original_draw_for_varied_sizes() {
        let weights = [f64::INFINITY, 0.0, f64::MAX, f64::from_bits(1), 2.0, 1.0];
        let walks = [3, 0, 6, 1, 5, 2, 4, 3]
            .map(|count| EnrichmentWalk::new(&weights, (0..count).collect()));
        for seed in 0..64 {
            let mut iter = Prefix::new(&weights, &walks, &mut ChaCha8Rng::seed_from_u64(seed));
            iter.nth(1).unwrap();
            iter.next_back().unwrap();
            let actual: Vec<_> = iter.scores().into_iter().map(f64::to_bits).collect();
            let expected: Vec<_> = iter.map(|walk| walk.score().0.to_bits()).collect();
            assert_eq!(actual, expected, "seed {seed}");
        }
    }

    #[test]
    fn scores_borrow_remaining_walks_without_advancing() {
        let weights = [1.0; 5];
        let walks =
            [3, 2, 1, 2, 3].map(|count| EnrichmentWalk::new(&weights, (0..count).collect()));
        let mut iter = Prefix {
            weights: &weights,
            walks: walks.iter(),
            draw: vec![4, 0, 1],
        };
        iter.nth(1).unwrap();
        iter.next_back().unwrap();
        assert_eq!(iter.scores(), [-1.0, 0.5]);
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.scores(), [-1.0, 0.5]);
        assert_eq!(iter.next().unwrap().score(), (-1.0, 3));
        assert_eq!(iter.scores(), [0.5]);
    }

    #[test]
    fn scores_keep_unavailable_entries() {
        let weights = [0.0; 3];
        let walks = [0, 1, 1, 3].map(|count| EnrichmentWalk::new(&weights, (0..count).collect()));
        let iter = Prefix::new(&weights, &walks, &mut ChaCha8Rng::seed_from_u64(17));
        let scores = iter.scores();
        assert_eq!(scores.len(), 4);
        assert!(scores.iter().all(|score| score.is_nan()));
    }

    #[test]
    fn scores_are_empty_after_exhaustion() {
        let weights = [1.0; 2];
        let walks = [EnrichmentWalk::new(&weights, vec![0])];
        let mut iter = Prefix::new(&weights, &walks, &mut ChaCha8Rng::seed_from_u64(17));
        iter.next().unwrap();
        assert!(iter.scores().is_empty());
    }

    #[test]
    fn each_set_uses_its_hit_count_from_the_shared_draw() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let walks = [2, 1, 2, 3].map(|count| EnrichmentWalk::new(&weights, (0..count).collect()));
        let iter = Prefix {
            weights: &weights,
            walks: walks.iter(),
            draw: vec![3, 0, 5],
        };
        let drawn: Vec<_> = iter.collect();
        assert_eq!(drawn[0].hits(), [0, 3]);
        assert_eq!(drawn[1].hits(), [3]);
        assert_eq!(drawn[2].hits(), [0, 3]);
        assert_eq!(drawn[3].hits(), [0, 3, 5]);
        assert_eq!(drawn[0].profile(), drawn[2].profile());
    }

    #[test]
    fn construction_samples_once_and_releases_the_rng_borrow() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let walks = [2, 4, 1].map(|count| EnrichmentWalk::new(&weights, (0..count).collect()));
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut reference_rng = rng.clone();
        let expected = sample(&mut reference_rng, 6, 4).into_vec();
        let mut iter = Prefix::new(&weights, &walks, &mut rng as &mut dyn rand::RngCore);
        assert_eq!(iter.draw, expected);
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
        iter.next_back().unwrap();
        iter.nth(1).unwrap();
        assert!(iter.next().is_none());
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
    }

    #[test]
    fn mixed_iteration_keeps_each_sets_selected_positions() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let walks: Vec<_> = (1..=5)
            .map(|count| EnrichmentWalk::new(&weights, (0..count).collect()))
            .collect();
        let mut iter = Prefix {
            weights: &weights,
            walks: walks.iter(),
            draw: vec![4, 1, 3, 0, 2],
        };
        assert_eq!(iter.size_hint(), (5, Some(5)));
        assert_eq!(iter.next_back().unwrap().hits(), [0, 1, 2, 3, 4]);
        assert_eq!(iter.nth(1).unwrap().hits(), [1, 4]);
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.nth_back(0).unwrap().hits(), [0, 1, 3, 4]);
        assert_eq!(iter.next().unwrap().hits(), [1, 3, 4]);
        assert_eq!(iter.len(), 0);
        assert!(iter.nth(usize::MAX).is_none());
        assert!(iter.next_back().is_none());
        assert!(iter.next().is_none());
    }

    #[test]
    fn no_sets_require_no_random_draw() {
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut reference_rng = rng.clone();
        let mut iter = Prefix::new(&[3.0, 2.0, 1.0], &[], &mut rng);
        assert_eq!(iter.len(), 0);
        assert!(iter.next().is_none());
        assert!(iter.scores().is_empty());
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
    }

    #[test]
    fn empty_and_full_sets_keep_their_hit_counts() {
        let weights = [3.0, 2.0, 1.0];
        let walks = [vec![], vec![0, 1, 2]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let drawn: Vec<_> =
            Prefix::new(&weights, &walks, &mut ChaCha8Rng::seed_from_u64(17)).collect();
        assert!(drawn[0].hits().is_empty());
        assert_eq!(drawn[1].hits(), [0, 1, 2]);
        assert!(drawn.iter().all(|walk| walk.score().0.is_nan()));
    }

    #[test]
    fn each_draw_uses_its_selected_zero_and_infinite_weights() {
        let weights = [f64::INFINITY, 4.0, 0.0, 2.0];
        let walks = [1, 2, 3].map(|count| EnrichmentWalk::new(&weights, (0..count).collect()));
        let mut iter = Prefix {
            weights: &weights,
            walks: walks.iter(),
            draw: vec![2, 0, 1],
        };
        assert!(iter.next().unwrap().score().0.is_nan());
        let two = iter.next().unwrap();
        assert_eq!(two.hits(), [0, 2]);
        assert_eq!(two.profile().running, [1.0, 0.5, 0.5, 0.0]);
        let three = iter.next().unwrap();
        assert_eq!(three.hits(), [0, 1, 2]);
        assert_eq!(three.profile().running, [1.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn an_empty_ranking_keeps_its_matched_empty_set() {
        let walks = [EnrichmentWalk::new(&[], vec![])];
        let mut iter = Prefix::new(&[], &walks, &mut ChaCha8Rng::seed_from_u64(17));
        assert_eq!(iter.len(), 1);
        let drawn = iter.next().unwrap();
        assert!(drawn.hits().is_empty());
        assert!(drawn.score().0.is_nan());
        assert!(iter.next().is_none());
    }

    #[test]
    fn a_drawn_walk_outlives_its_sources() {
        let drawn = {
            let weights = [3.0, 2.0, 1.0];
            let walks = [EnrichmentWalk::new(&weights, vec![1])];
            Prefix {
                weights: &weights,
                walks: walks.iter(),
                draw: vec![2],
            }
            .next()
            .unwrap()
        };
        assert_eq!(drawn.hits(), [2]);
        assert_eq!(drawn.score(), (-1.0, 1));
        assert_eq!(drawn.profile().running, [-0.5, -1.0, 0.0]);
    }
}
