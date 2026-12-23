use std::{iter::FusedIterator, slice};

use rand::{Rng, seq::index::sample};

use super::EnrichmentWalk;

/// An iterator yielding ES values from independently redrawn hit positions.
///
/// Created by [`super::super::Enrichment::redrawn`]. Each step draws new hit
/// positions into an internal buffer reused across calls; `nth` also draws
/// samples for the skipped gene sets.
/// Use [`Self::next_walk`] or [`Self::nth_walk`] when you also need the sampled
/// [`EnrichmentWalk`].
#[derive(Debug, Clone)]
pub struct Redrawn<'weights, 'hits, R> {
    weights: &'weights [f64],
    hits: slice::Iter<'hits, Vec<usize>>,
    rng: R,
    buf: Vec<usize>,
}

impl<'weights, 'hits, R: Rng> Redrawn<'weights, 'hits, R> {
    /// Yields independently redrawn ES values in the input slice's order.
    ///
    /// Sampling preserves each gene set's hit count and happens as the iterator advances,
    /// including for gene sets skipped by `nth`.
    /// Construction does not advance `rng`.
    /// The iterator retains `rng`; pass `&mut rng` to borrow a generator.
    ///
    /// # Contract
    /// `weights` must be nonnegative and contain no NaN. Every hit count in
    /// `hits` must be at most `weights.len()`.
    pub(in crate::domain::enrichment) fn new(
        weights: &'weights [f64],
        hits: &'hits [Vec<usize>],
        rng: R,
    ) -> Self {
        Self {
            weights,
            hits: hits.iter(),
            rng,
            buf: Vec::new(),
        }
    }

    /// Returns the next independently redrawn walk, borrowing an internal hit-position buffer.
    pub fn next_walk(&mut self) -> Option<EnrichmentWalk<'_>> {
        let count = self.hits.next()?.len();
        Some(self.redraw(count))
    }

    /// Skips `n` gene sets (advancing `rng` for each) and returns the next redrawn walk.
    pub fn nth_walk(&mut self, n: usize) -> Option<EnrichmentWalk<'_>> {
        for _ in 0..n {
            let count = self.hits.next()?.len();
            let _ = sample(&mut self.rng, self.weights.len(), count);
        }
        self.next_walk()
    }

    fn redraw(&mut self, count: usize) -> EnrichmentWalk<'_> {
        let drawn = sample(&mut self.rng, self.weights.len(), count);
        self.buf.clear();
        self.buf.extend(drawn.iter());
        self.buf.sort_unstable();
        EnrichmentWalk::new(self.weights, &self.buf)
    }
}

impl<R: Rng> Iterator for Redrawn<'_, '_, R> {
    type Item = f64;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.next_walk()?.score().0)
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        Some(self.nth_walk(n)?.score().0)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.hits.size_hint()
    }
}

impl<R: Rng> ExactSizeIterator for Redrawn<'_, '_, R> {}

impl<R: Rng> FusedIterator for Redrawn<'_, '_, R> {}

#[cfg(test)]
mod tests {
    use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};

    use super::*;

    #[test]
    fn iteration_retains_source_hit_counts_in_order() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let hits = [vec![0, 1], vec![], vec![3]];
        let mut samples = Redrawn::new(&weights, &hits, ChaCha8Rng::seed_from_u64(17));

        let mut counts = Vec::new();
        while let Some(walk) = samples.next_walk() {
            counts.push(walk.hit_count());
        }
        assert_eq!(counts, [2, 0, 1]);
    }

    #[test]
    fn cloning_chacha_iterator_repeats_remaining_draws_independently() {
        let weights = [1.0; 4];
        let hits = [vec![0], vec![0, 2], vec![3]];
        let mut original = Redrawn::new(&weights, &hits, ChaCha8Rng::seed_from_u64(17));
        assert_eq!(original.next_walk().unwrap().hits(), [3]);

        let cloned = original.clone();

        assert_eq!(collect_hits(original), [vec![0, 2], vec![2]]);
        assert_eq!(collect_hits(cloned), [vec![0, 2], vec![2]]);
    }

    #[test]
    fn successive_iterators_draw_new_positions_in_gene_set_order() {
        let weights = [1.0; 4];
        let hits = [vec![0], vec![0, 2], vec![3]];
        let mut rng = ChaCha8Rng::seed_from_u64(17);

        let first = collect_hits(Redrawn::new(&weights, &hits, &mut rng));
        let second = collect_hits(Redrawn::new(&weights, &hits, &mut rng));

        assert_eq!(first, [vec![3], vec![0, 2], vec![2]]);
        assert_eq!(second, [vec![2], vec![1, 3], vec![2]]);
    }

    #[test]
    fn identical_gene_sets_receive_separate_samples() {
        let weights = [1.0; 4];
        let hits = [vec![0, 2], vec![0, 2]];

        let positions = collect_hits(Redrawn::new(&weights, &hits, ChaCha8Rng::seed_from_u64(17)));

        assert_eq!(positions, [vec![2, 3], vec![0, 2]]);
    }

    #[test]
    fn constructing_redrawn_does_not_advance_rng() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let hits = [vec![0], vec![0, 1], vec![2]];
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut untouched = rng.clone();
        {
            let iter = Redrawn::new(&weights, &hits, &mut rng);
            assert_eq!(iter.len(), 3);
        }
        assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
    }

    #[test]
    fn redrawn_nth_preserves_sequential_draws_and_rng_state() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let hits: Vec<_> = (1..=5).map(|count| (0..count).collect()).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut reference_rng = rng.clone();
        let expected = collect_hits(Redrawn::new(&weights, &hits, &mut reference_rng));
        let score = {
            let mut iter = Redrawn::new(&weights, &hits, &mut rng);
            let walk = iter.nth_walk(1).unwrap();
            assert_eq!(walk.hits(), expected[1]);
            let score = walk.score().0;
            assert_eq!(iter.size_hint(), (3, Some(3)));
            assert_eq!(iter.next_walk().unwrap().hits(), expected[2]);
            assert_eq!(iter.len(), 2);
            assert!(iter.nth_walk(usize::MAX).is_none());
            assert_eq!(iter.len(), 0);
            assert!(iter.next_walk().is_none());
            score
        };
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
        assert!(score.is_finite());
    }

    #[test]
    fn an_empty_set_slice_does_not_consume_randomness() {
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut expected = rng.clone();
        assert!(Redrawn::new(&[2.0, 1.0], &[], &mut rng).next().is_none());
        assert_eq!(rng.random::<u64>(), expected.random::<u64>());
    }

    #[test]
    fn empty_rankings_keep_each_supplied_set() {
        let hits = [vec![], vec![]];
        let drawn = collect_hits(Redrawn::new(&[], &hits, ChaCha8Rng::seed_from_u64(17)));
        assert_eq!(drawn.len(), 2);
        assert!(drawn.iter().all(Vec::is_empty));
    }

    #[test]
    fn empty_and_full_sets_keep_their_hit_positions() {
        let weights = [2.0, 1.0];
        let hits = [vec![], vec![0, 1]];
        let drawn = collect_hits(Redrawn::new(&weights, &hits, ChaCha8Rng::seed_from_u64(17)));
        assert_eq!(drawn.len(), 2);
        assert_eq!(drawn[0], []);
        assert_eq!(drawn[1], [0, 1]);
    }

    #[test]
    fn redrawing_scores_at_the_sampled_positions() {
        let weights = [8.0, 4.0, 1.0, 1.0];
        let hits = [vec![0, 2]];
        let mut iter = Redrawn::new(&weights, &hits, ChaCha8Rng::seed_from_u64(17));

        let walk = iter.next_walk().unwrap();

        assert_eq!(walk.hits(), [2, 3]);
        assert_eq!(walk.profile().running, [-0.5, -1.0, -0.5, 0.0]);
    }

    #[test]
    fn iteration_matches_walk_scores_and_rng_advancement_bitwise() {
        let weights = [8.0, 4.0, 1.0, 3.0, 0.0];
        let hits = [vec![], vec![0, 2], vec![4], vec![0, 1, 2, 3, 4], vec![1, 3]];
        let mut rng_walks = ChaCha8Rng::seed_from_u64(17);
        let mut rng_scores = rng_walks.clone();

        let mut walks_iter = Redrawn::new(&weights, &hits, &mut rng_walks);
        let mut expected = Vec::new();
        while let Some(walk) = walks_iter.next_walk() {
            expected.push(walk.score().0);
        }
        let actual: Vec<_> = Redrawn::new(&weights, &hits, &mut rng_scores).collect();

        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.into_iter().zip(expected) {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        assert_eq!(rng_scores.random::<u64>(), rng_walks.random::<u64>());

        // Skipping via nth must also keep RNG advancement identical.
        let skipped_expected = Redrawn::new(&weights, &hits, &mut rng_walks)
            .nth_walk(2)
            .unwrap()
            .score()
            .0;
        let skipped_actual = Redrawn::new(&weights, &hits, &mut rng_scores)
            .nth(2)
            .unwrap();
        assert_eq!(skipped_actual.to_bits(), skipped_expected.to_bits());
        assert_eq!(rng_scores.random::<u64>(), rng_walks.random::<u64>());
    }

    fn collect_hits<R: Rng>(mut iter: Redrawn<'_, '_, R>) -> Vec<Vec<usize>> {
        let mut out = Vec::with_capacity(iter.len());
        while let Some(walk) = iter.next_walk() {
            out.push(walk.hits().to_vec());
        }
        out
    }
}
