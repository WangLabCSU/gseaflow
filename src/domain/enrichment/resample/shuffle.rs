use std::{iter::FusedIterator, slice};

use rand::{Rng, seq::SliceRandom};

use super::EnrichmentWalk;

/// An iterator producing owned walks after a shared position permutation.
///
/// Created by [`super::super::Enrichment::shuffle`]. Each item can be scored with
/// [`EnrichmentWalk::score`] or [`EnrichmentWalk::profile`]. Reversing or skipping
/// items does not change the walk produced for a given gene set.
/// A clone yields the same remaining samples.
#[derive(Debug, Clone)]
pub struct Shuffle<'weights, 'walk> {
    weights: &'weights [f64],
    walks: slice::Iter<'walk, EnrichmentWalk>,
    shuffle: Vec<usize>,
}

impl<'weights, 'walk> Shuffle<'weights, 'walk> {
    /// Returns walks sharing one ranking-position permutation, in the input slice's order.
    ///
    /// This call shuffles all ranking positions with `rng`; advancing the
    /// iterator uses no randomness and does not keep the generator borrowed.
    ///
    /// # Contract
    /// `weights` must be nonnegative and contain no NaN. Its length must match
    /// the ranking length of every item in `walks`.
    pub(in crate::domain::enrichment) fn new<R: Rng + ?Sized>(
        weights: &'weights [f64],
        walks: &'walk [EnrichmentWalk],
        rng: &mut R,
    ) -> Self {
        let mut shuffle: Vec<_> = (0..weights.len()).collect();
        shuffle.shuffle(rng);
        Self {
            weights,
            walks: walks.iter(),
            shuffle,
        }
    }

    fn permute(&self, base: &EnrichmentWalk) -> EnrichmentWalk {
        let mut hits: Vec<_> = base
            .hits()
            .iter()
            .map(|&i| {
                // SAFETY: base comes from self.walks, whose ranking length equals
                // weights.len() under new's contract. Its hits are below that
                // length. new builds shuffle from 0..weights.len(), and neither
                // shuffling nor advancing the walk iterator changes its length.
                unsafe { *self.shuffle.get_unchecked(i) }
            })
            .collect();
        hits.sort_unstable();
        // shuffle permutes 0..weights.len(), so the mapped hits remain distinct,
        // in bounds and equal in number. Sorting restores their ranking order.
        base.with_repositioned_hits(self.weights, hits)
    }
}

impl<'weights, 'walk> Iterator for Shuffle<'weights, 'walk> {
    type Item = EnrichmentWalk;

    fn next(&mut self) -> Option<Self::Item> {
        self.nth(0)
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let base = self.walks.nth(n)?;
        Some(self.permute(base))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.walks.size_hint()
    }
}

impl DoubleEndedIterator for Shuffle<'_, '_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.nth_back(0)
    }

    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let base = self.walks.nth_back(n)?;
        Some(self.permute(base))
    }
}

impl ExactSizeIterator for Shuffle<'_, '_> {}

impl FusedIterator for Shuffle<'_, '_> {}

#[cfg(test)]
mod tests {
    use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};

    use super::*;

    #[test]
    fn iteration_retains_source_hit_counts_in_order() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let walks = [vec![0, 1], vec![], vec![3]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let samples = Shuffle::new(&weights, &walks, &mut ChaCha8Rng::seed_from_u64(17));

        let counts: Vec<_> = samples.map(|walk| walk.hit_count()).collect();
        assert_eq!(counts, [2, 0, 1]);
    }

    #[test]
    fn successive_iterators_use_new_shared_permutations() {
        let weights = [1.0; 4];
        let walks = [vec![0], vec![0, 2], vec![3]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let mut rng = ChaCha8Rng::seed_from_u64(17);

        let first: Vec<_> = Shuffle::new(&weights, &walks, &mut rng)
            .map(|walk| walk.hits().to_vec())
            .collect();
        let second: Vec<_> = Shuffle::new(&weights, &walks, &mut rng)
            .map(|walk| walk.hits().to_vec())
            .collect();

        assert_eq!(first, [vec![2], vec![2, 3], vec![0]]);
        assert_eq!(second, [vec![3], vec![2, 3], vec![1]]);
    }

    #[test]
    fn construction_shuffles_once_and_releases_the_rng_borrow() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let walks = [2, 4, 1].map(|count| EnrichmentWalk::new(&weights, (0..count).collect()));
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut reference_rng = rng.clone();
        let mut expected: Vec<_> = (0..6).collect();
        expected.shuffle(&mut reference_rng);
        let mut iter = Shuffle::new(&weights, &walks, &mut rng as &mut dyn rand::RngCore);
        assert_eq!(iter.shuffle, expected);
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
        iter.next_back().unwrap();
        iter.nth(1).unwrap();
        assert!(iter.next().is_none());
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
    }

    #[test]
    fn construction_permutes_every_ranking_position_once() {
        let weights = [1.0; 4];
        let walks =
            [vec![0], vec![1], vec![2], vec![3]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let mut rng = ChaCha8Rng::seed_from_u64(17);

        let positions: Vec<_> = Shuffle::new(&weights, &walks, &mut rng)
            .map(|walk| walk.hits()[0])
            .collect();

        assert_eq!(positions, [2, 1, 3, 0]);
    }

    #[test]
    fn one_permutation_preserves_shared_gene_positions() {
        let weights = [1.0; 4];
        let walks =
            [vec![0, 1], vec![1, 2], vec![0, 1]].map(|hits| EnrichmentWalk::new(&weights, hits));
        let iter = Shuffle {
            weights: &weights,
            walks: walks.iter(),
            shuffle: vec![2, 1, 3, 0],
        };

        let positions: Vec<_> = iter.map(|walk| walk.hits().to_vec()).collect();

        assert_eq!(positions, [vec![1, 2], vec![1, 3], vec![1, 2]]);
    }

    #[test]
    fn shared_permutation_is_unchanged_by_mixed_direction_iteration() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let walks: Vec<_> = (1..=5)
            .map(|count| EnrichmentWalk::new(&weights, (0..count).collect()))
            .collect();
        let mut iter = Shuffle {
            weights: &weights,
            walks: walks.iter(),
            shuffle: vec![5, 3, 1, 4, 0, 2],
        };
        assert_eq!(iter.next_back().unwrap().hits(), [0, 1, 3, 4, 5]);
        assert_eq!(iter.next().unwrap().hits(), [5]);
        assert_eq!(iter.size_hint(), (3, Some(3)));
        assert_eq!(iter.nth_back(1).unwrap().hits(), [1, 3, 5]);
        assert_eq!(iter.len(), 1);
        assert!(iter.nth_back(1).is_none());
        assert_eq!(iter.len(), 0);
        assert!(iter.next().is_none());
        assert!(iter.next_back().is_none());
    }

    #[test]
    fn empty_rankings_keep_each_supplied_walk() {
        let weights = [];
        let walks = [
            EnrichmentWalk::new(&weights, vec![]),
            EnrichmentWalk::new(&weights, vec![]),
        ];
        let drawn: Vec<_> =
            Shuffle::new(&weights, &walks, &mut ChaCha8Rng::seed_from_u64(17)).collect();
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
        let drawn: Vec<_> =
            Shuffle::new(&weights, &walks, &mut ChaCha8Rng::seed_from_u64(17)).collect();
        assert_eq!(drawn.len(), 2);
        assert_eq!(drawn[0].hits(), []);
        assert_eq!(drawn[1].hits(), [0, 1]);
    }

    #[test]
    fn shuffling_recomputes_increments_at_the_mapped_positions() {
        let weights = [8.0, 4.0, 1.0, 3.0];
        let walks = [EnrichmentWalk::new(&weights, vec![0, 2])];
        let mut iter = Shuffle {
            weights: &weights,
            walks: walks.iter(),
            shuffle: vec![2, 1, 3, 0],
        };

        let drawn = iter.next().unwrap();

        assert_eq!(drawn.hits(), [2, 3]);
        assert_eq!(drawn.profile().running, [-0.5, -1.0, -0.75, 0.0]);
    }
}
