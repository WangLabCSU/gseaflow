use std::{cmp::Reverse, slice};

use rand::{Rng, seq::index::sample};

use super::EnrichmentWalk;

/// A cursor producing sampled enrichment walks from one shared draw.
///
/// Created by [`super::super::Enrichment::prefix`]. Items follow the source gene set order
/// and borrow an internal hit-position buffer reused across steps.
/// Use [`Self::scores`] to collect enrichment scores without retaining generated walks.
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
/// Randomness is consumed when this sampler is created. Skipping or reversing
/// steps does not change a gene set's sample; another call to
/// [`super::super::Enrichment::prefix`] draws a new shared sample.
/// A clone yields the same remaining samples.
#[derive(Debug, Clone)]
pub struct Prefix<'weights, 'hits> {
    weights: &'weights [f64],
    hits: slice::Iter<'hits, Vec<usize>>,
    draw: Vec<usize>,
    buf: Vec<usize>,
}

impl<'weights, 'hits> Prefix<'weights, 'hits> {
    /// Samples positions once, then produces walks in the input slice's order.
    ///
    /// The number of sampled positions is the largest input hit count.
    /// This call advances `rng`; advancing the sampler uses no randomness.
    ///
    /// # Contract
    /// `weights` must be nonnegative and contain no NaN. Every hit count in
    /// `hits` must be at most `weights.len()`.
    pub(in crate::domain::enrichment) fn new<R: Rng + ?Sized>(
        weights: &'weights [f64],
        hits: &'hits [Vec<usize>],
        rng: &mut R,
    ) -> Self {
        let count = hits.iter().map(Vec::len).max().unwrap_or(0);
        // sample() returns distinct positions in uniformly shuffled order. This
        // has the distribution of the first K entries of a uniform permutation
        // of all N positions. Each ordered k-prefix has equally many completions,
        // so each unordered k-subset has probability 1 / C(N, k), where C is the
        // binomial coefficient. Keep the draw order to preserve this property
        // for every k <= K without generating a separate sample for each size.
        let draw = sample(rng, weights.len(), count).into_vec();
        Self {
            weights,
            hits: hits.iter(),
            draw,
            buf: Vec::new(),
        }
    }

    /// Returns the next sampled walk, borrowing an internal hit-position buffer.
    pub fn next_walk(&mut self) -> Option<EnrichmentWalk<'_>> {
        self.nth_walk(0)
    }

    /// Skips `n` gene sets and returns the next sampled walk.
    pub fn nth_walk(&mut self, n: usize) -> Option<EnrichmentWalk<'_>> {
        let count = self.hits.nth(n)?.len();
        Some(self.draw(count))
    }

    /// Returns the last remaining sampled walk, borrowing an internal hit-position buffer.
    pub fn next_walk_back(&mut self) -> Option<EnrichmentWalk<'_>> {
        self.nth_walk_back(0)
    }

    /// Skips `n` gene sets from the back and returns the next remaining sampled walk.
    pub fn nth_walk_back(&mut self, n: usize) -> Option<EnrichmentWalk<'_>> {
        let count = self.hits.nth_back(n)?.len();
        Some(self.draw(count))
    }

    /// Returns the number of remaining gene sets.
    pub fn len(&self) -> usize {
        self.hits.len()
    }

    /// Returns `true` if no gene sets remain.
    pub fn is_empty(&self) -> bool {
        self.hits.len() == 0
    }

    /// Returns the remaining ES values in order without advancing the sampler.
    ///
    /// Each value follows [`EnrichmentWalk::score`], including NaN for
    /// an unavailable score. Items already yielded or skipped are not included.
    pub fn scores(&self) -> Vec<f64> {
        // Collect (output index, hit count) for the unconsumed items. These indices
        // refer to the returned Vec, even if traversal has already skipped items.
        // Sorting this temporary Vec leaves the source iterator unchanged.
        let mut indexed: Vec<_> = self
            .hits
            .as_slice()
            .iter()
            .map(Vec::len)
            .enumerate()
            .collect();
        // retain() cannot restore removed positions, so process larger samples
        // first. Sorting also puts equal hit counts together for score reuse.
        indexed.sort_unstable_by_key(|&(_, count)| Reverse(count));
        let Some(&(_, largest)) = indexed.first() else {
            return Vec::new();
        };

        // Only the largest remaining sample is needed. Keep each position's
        // original draw offset: a k-hit sample consists of offsets 0..k, even
        // after the positions are sorted. Work on a copy so repeated calls and
        // subsequent steps still use the same original draw.
        // SAFETY: new stores exactly the maximum source hit count in self.draw.
        // self.hits can only lose items as it advances; the borrowed hits and
        // self.draw do not change. Thus largest <= self.draw.len().
        let mut draw: Vec<_> = unsafe { self.draw.get_unchecked(..largest) }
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
        let mut scores = vec![0.0; indexed.len()];
        let mut hits = Vec::with_capacity(largest);
        for group in indexed.chunk_by(|(_, a), (_, b)| a == b) {
            // SAFETY: slice::chunk_by yields nonempty groups, so index 0 exists.
            let count = unsafe { group.get_unchecked(0).1 };
            // Counts decrease between groups, so all offsets needed by this
            // sample are still present. Removing later offsets preserves the
            // sorted hit order and leaves exactly the first k original draws.
            draw.retain(|&(offset, _)| offset < count);
            hits.clear();
            hits.extend(draw.iter().map(|&(_, hit)| hit));
            let score = EnrichmentWalk::new(self.weights, &hits).score().0;
            // Write back by the saved indices, undoing the temporary size order.
            for &(index, _) in group {
                // SAFETY: enumerate assigned 0..indexed.len() before sorting.
                // Sorting and grouping retain those indices, and scores has that
                // exact length for the whole loop. Each mutable borrow ends here.
                unsafe {
                    *scores.get_unchecked_mut(index) = score;
                }
            }
        }
        scores
    }

    fn draw(&mut self, count: usize) -> EnrichmentWalk<'_> {
        self.buf.clear();
        // SAFETY: next/nth and next_back/nth_back pass a set from the original
        // borrowed slice. new sized self.draw to that slice's maximum hit count,
        // so count <= self.draw.len(), even after skipping items.
        self.buf
            .extend_from_slice(unsafe { self.draw.get_unchecked(..count) });
        // Sort only after selecting the first k sampled positions. Sorting the
        // shared draw first would bias smaller sets toward the ranking's start.
        self.buf.sort_unstable();
        EnrichmentWalk::new(self.weights, &self.buf)
    }
}

#[cfg(test)]
mod tests {
    use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};

    use super::*;

    #[test]
    fn iteration_retains_source_hit_counts_in_order() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let hits = [vec![0, 1], vec![], vec![3]];
        let mut samples = Prefix::new(&weights, &hits, &mut ChaCha8Rng::seed_from_u64(17));

        let mut counts = Vec::new();
        while let Some(walk) = samples.next_walk() {
            counts.push(walk.hit_count());
        }
        assert_eq!(counts, [2, 0, 1]);
    }

    #[test]
    fn scores_use_one_shared_sample_per_round() {
        let weights = [1.0; 4];
        let hits = [vec![0], vec![0, 2], vec![3]];
        let mut rng = ChaCha8Rng::seed_from_u64(17);

        // The shared draws are [3, 2], then [0, 2].
        let first = Prefix::new(&weights, &hits, &mut rng).scores();
        assert_eq!(first, [-1.0, -1.0, -1.0]);
        let second = Prefix::new(&weights, &hits, &mut rng).scores();
        assert_eq!(second, [1.0, 0.5, 1.0]);
    }

    #[test]
    fn scores_preserve_set_order_and_share_equal_hit_counts() {
        let weights = [1.0; 5];
        let hits = [1, 2, 1, 3].map(|count| (0..count).collect());
        let iter = Prefix {
            weights: &weights,
            hits: hits.iter(),
            draw: vec![4, 0, 1],
            buf: Vec::new(),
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
        let hits = [4, 1, 2, 0, 3, 2].map(|count| (0..count).collect());
        let iter = Prefix {
            weights: &weights,
            hits: hits.iter(),
            draw: vec![2, 0, 1, 3],
            buf: Vec::new(),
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
    fn scores_borrow_remaining_sets_without_advancing() {
        let weights = [1.0; 5];
        let hits = [3, 2, 1, 2, 3].map(|count| (0..count).collect());
        let mut iter = Prefix {
            weights: &weights,
            hits: hits.iter(),
            draw: vec![4, 0, 1],
            buf: Vec::new(),
        };
        iter.nth_walk(1).unwrap();
        iter.next_walk_back().unwrap();
        assert_eq!(iter.scores(), [-1.0, 0.5]);
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.scores(), [-1.0, 0.5]);
        let next_score = iter.next_walk().unwrap().score();
        assert_eq!(next_score, (-1.0, 3));
        assert_eq!(iter.scores(), [0.5]);
    }

    #[test]
    fn scores_keep_unavailable_entries() {
        let weights = [0.0; 3];
        let hits = [0, 1, 1, 3].map(|count| (0..count).collect());
        let iter = Prefix::new(&weights, &hits, &mut ChaCha8Rng::seed_from_u64(17));
        let scores = iter.scores();
        assert_eq!(scores.len(), 4);
        assert!(scores.iter().all(|score| score.is_nan()));
    }

    #[test]
    fn scores_are_empty_after_exhaustion() {
        let weights = [1.0; 2];
        let hits = [vec![0]];
        let mut iter = Prefix::new(&weights, &hits, &mut ChaCha8Rng::seed_from_u64(17));
        iter.next_walk().unwrap();
        assert!(iter.scores().is_empty());
    }

    #[test]
    fn each_set_uses_its_hit_count_from_the_shared_draw() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let hits = [2, 1, 2, 3].map(|count| (0..count).collect());
        let mut iter = Prefix {
            weights: &weights,
            hits: hits.iter(),
            draw: vec![3, 0, 5],
            buf: Vec::new(),
        };
        let mut drawn_hits = Vec::new();
        let mut profiles = Vec::new();
        while let Some(walk) = iter.next_walk() {
            drawn_hits.push(walk.hits().to_vec());
            profiles.push(walk.profile());
        }
        assert_eq!(drawn_hits[0], [0, 3]);
        assert_eq!(drawn_hits[1], [3]);
        assert_eq!(drawn_hits[2], [0, 3]);
        assert_eq!(drawn_hits[3], [0, 3, 5]);
        assert_eq!(profiles[0], profiles[2]);
    }

    #[test]
    fn construction_samples_once_and_releases_the_rng_borrow() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let hits = [2, 4, 1].map(|count| (0..count).collect());
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut reference_rng = rng.clone();
        let expected = sample(&mut reference_rng, 6, 4).into_vec();
        let mut iter = Prefix::new(&weights, &hits, &mut rng as &mut dyn rand::RngCore);
        assert_eq!(iter.draw, expected);
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
        iter.next_walk_back().unwrap();
        iter.nth_walk(1).unwrap();
        assert!(iter.next_walk().is_none());
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
    }

    #[test]
    fn mixed_iteration_keeps_each_sets_selected_positions() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let hits: Vec<_> = (1..=5).map(|count| (0..count).collect()).collect();
        let mut iter = Prefix {
            weights: &weights,
            hits: hits.iter(),
            draw: vec![4, 1, 3, 0, 2],
            buf: Vec::new(),
        };
        assert_eq!(iter.len(), 5);
        assert_eq!(iter.next_walk_back().unwrap().hits(), [0, 1, 2, 3, 4]);
        assert_eq!(iter.nth_walk(1).unwrap().hits(), [1, 4]);
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.nth_walk_back(0).unwrap().hits(), [0, 1, 3, 4]);
        assert_eq!(iter.next_walk().unwrap().hits(), [1, 3, 4]);
        assert!(iter.is_empty());
        assert!(iter.nth_walk(usize::MAX).is_none());
        assert!(iter.next_walk_back().is_none());
        assert!(iter.next_walk().is_none());
    }

    #[test]
    fn no_sets_require_no_random_draw() {
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut reference_rng = rng.clone();
        let mut iter = Prefix::new(&[3.0, 2.0, 1.0], &[], &mut rng);
        assert!(iter.is_empty());
        assert!(iter.next_walk().is_none());
        assert!(iter.scores().is_empty());
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
    }

    #[test]
    fn empty_and_full_sets_keep_their_hit_counts() {
        let weights = [3.0, 2.0, 1.0];
        let hits = [vec![], vec![0, 1, 2]];
        let mut iter = Prefix::new(&weights, &hits, &mut ChaCha8Rng::seed_from_u64(17));
        let first = iter.next_walk().unwrap();
        assert!(first.hits().is_empty());
        assert!(first.score().0.is_nan());
        let second = iter.next_walk().unwrap();
        assert_eq!(second.hits(), [0, 1, 2]);
        assert!(second.score().0.is_nan());
        assert!(iter.next_walk().is_none());
    }

    #[test]
    fn each_draw_uses_its_selected_zero_and_infinite_weights() {
        let weights = [f64::INFINITY, 4.0, 0.0, 2.0];
        let hits = [1, 2, 3].map(|count| (0..count).collect());
        let mut iter = Prefix {
            weights: &weights,
            hits: hits.iter(),
            draw: vec![2, 0, 1],
            buf: Vec::new(),
        };
        assert!(iter.next_walk().unwrap().score().0.is_nan());
        let two = iter.next_walk().unwrap();
        assert_eq!(two.hits(), [0, 2]);
        assert_eq!(two.profile().running, [1.0, 0.5, 0.5, 0.0]);
        let three = iter.next_walk().unwrap();
        assert_eq!(three.hits(), [0, 1, 2]);
        assert_eq!(three.profile().running, [1.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn an_empty_ranking_keeps_its_matched_empty_set() {
        let hits = [vec![]];
        let mut iter = Prefix::new(&[], &hits, &mut ChaCha8Rng::seed_from_u64(17));
        assert_eq!(iter.len(), 1);
        let walk = iter.next_walk().unwrap();
        assert!(walk.hits().is_empty());
        assert!(walk.score().0.is_nan());
        assert!(iter.next_walk().is_none());
    }
}
