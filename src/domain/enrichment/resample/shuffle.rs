use std::{iter::FusedIterator, slice};

use rand::{Rng, seq::SliceRandom};

use super::EnrichmentWalk;

/// An iterator yielding ES values after a shared position permutation.
///
/// Created by [`super::super::Enrichment::shuffle`]. Each step reuses an internal
/// hit-position buffer; use [`Self::next_walk`] or [`Self::nth_walk`] when you also
/// need the sampled [`EnrichmentWalk`]. Reversing or skipping items does not change
/// the sample produced for a given gene set.
/// A clone yields the same remaining samples.
#[derive(Debug, Clone)]
pub struct Shuffle<'weights, 'hits> {
    weights: &'weights [f64],
    hits: slice::Iter<'hits, Vec<usize>>,
    shuffle: Vec<usize>,
    buf: Vec<usize>,
}

impl<'weights, 'hits> Shuffle<'weights, 'hits> {
    /// Produces permuted samples sharing one ranking-position permutation,
    /// in the input slice's order.
    ///
    /// This call shuffles all ranking positions with `rng`; advancing the
    /// iterator uses no randomness and does not keep the generator borrowed.
    ///
    /// # Contract
    /// `weights` must be nonnegative and contain no NaN. Every position in
    /// `hits` must be below `weights.len()`.
    pub(in crate::domain::enrichment) fn new<R: Rng + ?Sized>(
        weights: &'weights [f64],
        hits: &'hits [Vec<usize>],
        rng: &mut R,
    ) -> Self {
        let mut shuffle: Vec<_> = (0..weights.len()).collect();
        shuffle.shuffle(rng);
        Self {
            weights,
            hits: hits.iter(),
            shuffle,
            buf: Vec::new(),
        }
    }

    /// Returns the next permuted walk, borrowing an internal hit-position buffer.
    pub fn next_walk(&mut self) -> Option<EnrichmentWalk<'_>> {
        self.nth_walk(0)
    }

    /// Skips `n` gene sets and returns the next permuted walk.
    pub fn nth_walk(&mut self, n: usize) -> Option<EnrichmentWalk<'_>> {
        let base = self.hits.nth(n)?;
        Some(self.permute(base))
    }

    /// Returns the last remaining permuted walk, borrowing an internal hit-position buffer.
    pub fn next_walk_back(&mut self) -> Option<EnrichmentWalk<'_>> {
        self.nth_walk_back(0)
    }

    /// Skips `n` gene sets from the back and returns the next remaining permuted walk.
    pub fn nth_walk_back(&mut self, n: usize) -> Option<EnrichmentWalk<'_>> {
        let base = self.hits.nth_back(n)?;
        Some(self.permute(base))
    }

    fn permute(&mut self, base: &[usize]) -> EnrichmentWalk<'_> {
        self.buf.clear();
        self.buf.extend(base.iter().map(|&i| {
            // SAFETY: Contract requires every hit position to be below weights.len().
            // new builds shuffle from 0..weights.len(), and its length does not change.
            unsafe { *self.shuffle.get_unchecked(i) }
        }));
        self.buf.sort_unstable();
        EnrichmentWalk::new(self.weights, &self.buf)
    }
}

impl Iterator for Shuffle<'_, '_> {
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

impl DoubleEndedIterator for Shuffle<'_, '_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        Some(self.next_walk_back()?.score().0)
    }

    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        Some(self.nth_walk_back(n)?.score().0)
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
        let hits = [vec![0, 1], vec![], vec![3]];
        let mut samples = Shuffle::new(&weights, &hits, &mut ChaCha8Rng::seed_from_u64(17));

        let mut counts = Vec::new();
        while let Some(walk) = samples.next_walk() {
            counts.push(walk.hit_count());
        }
        assert_eq!(counts, [2, 0, 1]);
    }

    #[test]
    fn successive_iterators_use_new_shared_permutations() {
        let weights = [1.0; 4];
        let hits = [vec![0], vec![0, 2], vec![3]];
        let mut rng = ChaCha8Rng::seed_from_u64(17);

        let first = collect_hits(Shuffle::new(&weights, &hits, &mut rng));
        let second = collect_hits(Shuffle::new(&weights, &hits, &mut rng));

        assert_eq!(first, [vec![2], vec![2, 3], vec![0]]);
        assert_eq!(second, [vec![3], vec![2, 3], vec![1]]);
    }

    #[test]
    fn one_permutation_preserves_shared_gene_positions() {
        let weights = [1.0; 4];
        let hits = [vec![0, 1], vec![1, 2], vec![0, 1]];
        let iter = Shuffle {
            weights: &weights,
            hits: hits.iter(),
            shuffle: vec![2, 1, 3, 0],
            buf: Vec::new(),
        };

        let positions = collect_hits(iter);

        assert_eq!(positions, [vec![1, 2], vec![1, 3], vec![1, 2]]);
    }

    #[test]
    fn construction_permutes_every_ranking_position_once() {
        let weights = [1.0; 4];
        let hits = [vec![0], vec![1], vec![2], vec![3]];
        let mut rng = ChaCha8Rng::seed_from_u64(17);

        let positions: Vec<_> = collect_hits(Shuffle::new(&weights, &hits, &mut rng))
            .into_iter()
            .map(|hits| hits[0])
            .collect();

        assert_eq!(positions, [2, 1, 3, 0]);
    }

    #[test]
    fn construction_shuffles_once_and_releases_the_rng_borrow() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let hits = [vec![0, 1], vec![2, 3], vec![4]];
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut reference_rng = rng.clone();
        let mut expected: Vec<_> = (0..6).collect();
        expected.shuffle(&mut reference_rng);
        let mut iter = Shuffle::new(&weights, &hits, &mut rng as &mut dyn rand::RngCore);
        assert_eq!(iter.shuffle, expected);
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
        iter.next_back().unwrap();
        iter.nth(1).unwrap();
        assert!(iter.next().is_none());
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
    }

    #[test]
    fn shared_permutation_is_unchanged_by_mixed_direction_iteration() {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let hits: Vec<_> = (1..=5).map(|count| (0..count).collect()).collect();
        let mut iter = Shuffle {
            weights: &weights,
            hits: hits.iter(),
            shuffle: vec![5, 3, 1, 4, 0, 2],
            buf: Vec::new(),
        };
        assert_eq!(iter.next_walk_back().unwrap().hits(), [0, 1, 3, 4, 5]);
        assert_eq!(iter.next_walk().unwrap().hits(), [5]);
        assert_eq!(iter.size_hint(), (3, Some(3)));
        assert_eq!(iter.nth_walk_back(1).unwrap().hits(), [1, 3, 5]);
        assert_eq!(iter.len(), 1);
        assert!(iter.nth_walk_back(1).is_none());
        assert_eq!(iter.len(), 0);
        assert!(iter.next_walk().is_none());
        assert!(iter.next_walk_back().is_none());
    }

    #[test]
    fn empty_rankings_keep_each_supplied_set() {
        let hits = [vec![], vec![]];
        let drawn = collect_hits(Shuffle::new(&[], &hits, &mut ChaCha8Rng::seed_from_u64(17)));
        assert_eq!(drawn.len(), 2);
        assert!(drawn.iter().all(Vec::is_empty));
    }

    #[test]
    fn empty_and_full_sets_keep_their_hit_positions() {
        let weights = [2.0, 1.0];
        let hits = [vec![], vec![0, 1]];
        let drawn = collect_hits(Shuffle::new(
            &weights,
            &hits,
            &mut ChaCha8Rng::seed_from_u64(17),
        ));
        assert_eq!(drawn.len(), 2);
        assert_eq!(drawn[0], []);
        assert_eq!(drawn[1], [0, 1]);
    }

    #[test]
    fn shuffling_scores_at_the_mapped_positions() {
        let weights = [8.0, 4.0, 1.0, 3.0];
        let hits = [vec![0, 2]];
        let mut iter = Shuffle {
            weights: &weights,
            hits: hits.iter(),
            shuffle: vec![2, 1, 3, 0],
            buf: Vec::new(),
        };

        let walk = iter.next_walk().unwrap();

        assert_eq!(walk.hits(), [2, 3]);
        assert_eq!(walk.profile().running, [-0.5, -1.0, -0.75, 0.0]);
    }

    #[test]
    fn iteration_matches_walk_scores_bitwise() {
        let weights = [8.0, 4.0, 1.0, 3.0, 0.0];
        let hits = [vec![], vec![0, 2], vec![4], vec![0, 1, 2, 3, 4], vec![1, 3]];
        let iter = Shuffle::new(&weights, &hits, &mut ChaCha8Rng::seed_from_u64(17));

        let mut walks_iter = iter.clone();
        let mut expected = Vec::new();
        while let Some(walk) = walks_iter.next_walk() {
            expected.push(walk.score().0);
        }
        let actual: Vec<_> = iter.clone().collect();
        let reversed: Vec<_> = iter.rev().collect();

        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().copied().zip(expected.iter().copied()) {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        for (rev, expected) in reversed.into_iter().zip(expected.into_iter().rev()) {
            if expected.is_nan() {
                assert!(rev.is_nan());
            } else {
                assert_eq!(rev.to_bits(), expected.to_bits());
            }
        }
    }

    fn collect_hits(mut iter: Shuffle<'_, '_>) -> Vec<Vec<usize>> {
        let mut out = Vec::with_capacity(iter.len());
        while let Some(walk) = iter.next_walk() {
            out.push(walk.hits().to_vec());
        }
        out
    }
}
