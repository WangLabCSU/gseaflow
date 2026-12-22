use std::{iter::FusedIterator, slice};

use rand::{Rng, seq::index::sample};

use super::EnrichmentWalk;

/// An iterator producing owned walks with independently redrawn hit positions.
///
/// Created by [`super::super::Enrichment::redrawn`]. Each advance draws new hit
/// positions; `nth` also draws samples for the skipped gene sets.
#[derive(Debug, Clone)]
pub struct Redrawn<'weights, 'walk, R> {
    weights: &'weights [f64],
    walks: slice::Iter<'walk, EnrichmentWalk>,
    rng: R,
}

impl<'weights, 'walk, R: Rng> Redrawn<'weights, 'walk, R> {
    /// Returns independently redrawn walks in the input slice's order.
    ///
    /// Sampling preserves each gene set's hit count and happens as the iterator advances,
    /// including for gene sets skipped by `nth`.
    /// Construction does not advance `rng`.
    /// The iterator retains `rng`; pass `&mut rng` to borrow a generator.
    /// Each returned walk owns its data and can outlive the ranking.
    ///
    /// # Contract
    /// `weights` must be nonnegative and contain no NaN. Its length must match
    /// the ranking length of every item in `walks`.
    pub(in crate::domain::enrichment) fn new(
        weights: &'weights [f64],
        walks: &'walk [EnrichmentWalk],
        rng: R,
    ) -> Self {
        Self {
            weights,
            walks: walks.iter(),
            rng,
        }
    }

    fn redrawn(&mut self, base: &EnrichmentWalk) -> EnrichmentWalk {
        let mut hits = sample(&mut self.rng, self.weights.len(), base.hit_count()).into_vec();
        hits.sort_unstable();
        // Sampling without replacement preserves the source walk's hit count.
        base.with_repositioned_hits(self.weights, hits)
    }
}

impl<'weights, 'walk, R: Rng> Iterator for Redrawn<'weights, 'walk, R> {
    type Item = EnrichmentWalk;
    fn next(&mut self) -> Option<Self::Item> {
        let base = self.walks.next()?;
        Some(self.redrawn(base))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.walks.size_hint()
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
        let walks = [vec![0, 1], vec![], vec![3]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let samples = Redrawn::new(&weights, &walks, ChaCha8Rng::seed_from_u64(17));

        let counts: Vec<_> = samples.map(|walk| walk.hit_count()).collect();
        assert_eq!(counts, [2, 0, 1]);
    }

    #[test]
    fn cloning_chacha_iterator_repeats_remaining_draws_independently() {
        let weights = [1.0; 4];
        let walks = [vec![0], vec![0, 2], vec![3]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let mut original = Redrawn::new(&weights, &walks, ChaCha8Rng::seed_from_u64(17));
        assert_eq!(original.next().unwrap().hits(), [3]);

        let cloned = original.clone();

        assert_eq!(
            original
                .map(|walk| walk.hits().to_vec())
                .collect::<Vec<_>>(),
            [vec![0, 2], vec![2]]
        );
        assert_eq!(
            cloned.map(|walk| walk.hits().to_vec()).collect::<Vec<_>>(),
            [vec![0, 2], vec![2]]
        );
    }

    #[test]
    fn successive_iterators_draw_new_positions_in_gene_set_order() {
        let weights = [1.0; 4];
        let walks = [vec![0], vec![0, 2], vec![3]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let mut rng = ChaCha8Rng::seed_from_u64(17);

        let first: Vec<_> = Redrawn::new(&weights, &walks, &mut rng)
            .map(|walk| walk.hits().to_vec())
            .collect();
        let second: Vec<_> = Redrawn::new(&weights, &walks, &mut rng)
            .map(|walk| walk.hits().to_vec())
            .collect();

        assert_eq!(first, [vec![3], vec![0, 2], vec![2]]);
        assert_eq!(second, [vec![2], vec![1, 3], vec![2]]);
    }

    #[test]
    fn identical_gene_sets_receive_separate_samples() {
        let weights = [1.0; 4];
        let walks = [vec![0, 2], vec![0, 2]].map(|hits| EnrichmentWalk::new(&weights, hits));

        let positions: Vec<_> = Redrawn::new(&weights, &walks, ChaCha8Rng::seed_from_u64(17))
            .map(|walk| walk.hits().to_vec())
            .collect();

        assert_eq!(positions, [vec![2, 3], vec![0, 2]]);
    }

    #[test]
    fn constructing_redrawn_does_not_advance_rng() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let walks = [vec![0], vec![0, 1], vec![2]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut untouched = rng.clone();
        {
            let iter = Redrawn::new(&weights, &walks, &mut rng);
            assert_eq!(iter.len(), 3);
        }
        assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
    }

    #[test]
    fn redrawn_nth_preserves_sequential_draws_and_rng_state() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let walks: Vec<_> = (1..=5)
            .map(|count| EnrichmentWalk::new(&weights, (0..count).collect()))
            .collect();
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut reference_rng = rng.clone();
        let expected: Vec<_> = Redrawn::new(&weights, &walks, &mut reference_rng)
            .map(|hits| hits.hits().to_vec())
            .collect();
        let drawn = {
            let mut iter = Redrawn::new(&weights, &walks, &mut rng);
            let drawn = iter.nth(1).unwrap();
            assert_eq!(drawn.hits().to_vec(), expected[1]);
            assert_eq!(iter.size_hint(), (3, Some(3)));
            assert_eq!(iter.next().unwrap().hits().to_vec(), expected[2]);
            assert_eq!(iter.len(), 2);
            assert!(iter.nth(usize::MAX).is_none());
            assert_eq!(iter.len(), 0);
            assert!(iter.next().is_none());
            drawn
        };
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
        assert!(drawn.score().0.is_finite());
    }

    #[test]
    fn an_empty_walk_iterator_does_not_consume_randomness() {
        let weights = [2.0, 1.0];
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut expected = rng.clone();
        assert!(Redrawn::new(&weights, &[], &mut rng).next().is_none());
        assert_eq!(rng.random::<u64>(), expected.random::<u64>());
    }

    #[test]
    fn empty_rankings_keep_each_supplied_walk() {
        let weights = [];
        let walks = [
            EnrichmentWalk::new(&weights, vec![]),
            EnrichmentWalk::new(&weights, vec![]),
        ];
        let drawn: Vec<_> = Redrawn::new(&weights, &walks, ChaCha8Rng::seed_from_u64(17)).collect();
        assert_eq!(drawn.len(), 2);
        assert!(drawn.iter().all(|walk| walk.hits().is_empty()));
    }

    #[test]
    fn empty_and_full_walks_keep_their_hit_positions() {
        let weights = [2.0, 1.0];
        let walks = [
            EnrichmentWalk::new(&weights, vec![]),
            EnrichmentWalk::new(&weights, vec![0, 1]),
        ];
        let drawn: Vec<_> = Redrawn::new(&weights, &walks, ChaCha8Rng::seed_from_u64(17)).collect();
        assert_eq!(drawn.len(), 2);
        assert_eq!(drawn[0].hits(), []);
        assert_eq!(drawn[1].hits(), [0, 1]);
    }

    #[test]
    fn redrawing_recomputes_increments_at_the_sampled_positions() {
        let weights = [8.0, 4.0, 1.0, 1.0];
        let walks = [EnrichmentWalk::new(&weights, vec![0, 2])];

        let drawn = Redrawn::new(&weights, &walks, ChaCha8Rng::seed_from_u64(17))
            .next()
            .unwrap();

        assert_eq!(drawn.hits(), [2, 3]);
        assert_eq!(drawn.profile().running, [-0.5, -1.0, -0.5, 0.0]);
    }
}
