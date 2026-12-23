use rayon::iter::plumbing::{Consumer, ProducerCallback, UnindexedConsumer};
use rayon::prelude::*;
use rayon::slice;

use super::EnrichmentWalk;

/// A parallel iterator yielding observed walks in gene set insertion order.
///
/// Created by [`super::Enrichment::walks_par`].
#[derive(Debug, Clone)]
pub struct WalksPar<'a> {
    weights: &'a [f64],
    hits: slice::Iter<'a, Vec<usize>>,
}

impl<'a> WalksPar<'a> {
    /// Iterates over hit slices paired with `weights` for parallel processing.
    pub(super) fn new(weights: &'a [f64], hits: &'a [Vec<usize>]) -> Self {
        Self {
            weights,
            hits: hits.par_iter(),
        }
    }

    fn walks(self) -> impl IndexedParallelIterator<Item = EnrichmentWalk<'a>> {
        let weights = self.weights;
        self.hits
            .map(move |hits| EnrichmentWalk::new(weights, hits))
    }
}

impl<'a> ParallelIterator for WalksPar<'a> {
    type Item = EnrichmentWalk<'a>;

    fn drive_unindexed<C>(self, consumer: C) -> C::Result
    where
        C: UnindexedConsumer<Self::Item>,
    {
        self.walks().drive_unindexed(consumer)
    }

    fn opt_len(&self) -> Option<usize> {
        self.hits.opt_len()
    }
}

impl IndexedParallelIterator for WalksPar<'_> {
    fn drive<C>(self, consumer: C) -> C::Result
    where
        C: Consumer<Self::Item>,
    {
        self.walks().drive(consumer)
    }

    fn len(&self) -> usize {
        self.hits.len()
    }

    fn with_producer<CB>(self, callback: CB) -> CB::Output
    where
        CB: ProducerCallback<Self::Item>,
    {
        self.walks().with_producer(callback)
    }
}

#[cfg(test)]
mod tests {
    use rayon::ThreadPoolBuilder;

    use super::*;

    #[test]
    fn collect_borrows_hits_in_input_order() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let hits = [vec![3], vec![0], vec![2], vec![1]];
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let actual: Vec<_> = pool.install(|| WalksPar::new(&weights, &hits).collect());

        assert_eq!(actual.len(), 4);
        for (walk, expected) in actual.iter().zip(&hits) {
            assert!(std::ptr::eq(walk.hits(), expected.as_slice()));
        }
    }

    #[test]
    fn len_and_opt_len_report_the_borrowed_count() {
        let weights = [2.0, 1.0];
        let hits = [vec![0]];
        let iter = WalksPar::new(&weights, &hits);

        assert_eq!(iter.len(), 1);
        assert_eq!(iter.opt_len(), Some(1));
    }

    #[test]
    fn indexed_adapters_keep_the_selected_range_in_order() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let hits = [vec![0], vec![1], vec![2], vec![3]];

        let selected: Vec<_> = WalksPar::new(&weights, &hits)
            .skip(1)
            .take(2)
            .rev()
            .collect();

        assert_eq!(selected.len(), 2);
        assert!(std::ptr::eq(selected[0].hits(), hits[2].as_slice()));
        assert!(std::ptr::eq(selected[1].hits(), hits[1].as_slice()));
    }

    #[test]
    fn filter_preserves_the_selected_items_order() {
        let weights = [3.0, 2.0, 1.0];
        let hits = [vec![0], vec![1], vec![2]];

        let selected: Vec<_> = WalksPar::new(&weights, &hits)
            .filter(|walk| walk.hits()[0] != 1)
            .collect();

        assert_eq!(selected.len(), 2);
        assert!(std::ptr::eq(selected[0].hits(), hits[0].as_slice()));
        assert!(std::ptr::eq(selected[1].hits(), hits[2].as_slice()));
    }
}
