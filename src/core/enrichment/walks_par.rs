use rayon::iter::plumbing::{Consumer, ProducerCallback, UnindexedConsumer};
use rayon::prelude::*;
use rayon::slice;

use super::EnrichmentWalk;

/// A parallel iterator borrowing observed walks in gene set insertion order.
///
/// Created by [`super::Enrichment::walks_par`].
#[derive(Debug, Clone)]
pub struct WalksPar<'walk> {
    walks: slice::Iter<'walk, EnrichmentWalk>,
}

impl<'walk> WalksPar<'walk> {
    /// Borrows walks in slice order for parallel processing.
    pub(super) fn new(walks: &'walk [EnrichmentWalk]) -> Self {
        Self {
            walks: walks.par_iter(),
        }
    }
}

impl<'walk> ParallelIterator for WalksPar<'walk> {
    type Item = &'walk EnrichmentWalk;

    fn drive_unindexed<C>(self, consumer: C) -> C::Result
    where
        C: UnindexedConsumer<Self::Item>,
    {
        self.walks.drive_unindexed(consumer)
    }

    fn opt_len(&self) -> Option<usize> {
        self.walks.opt_len()
    }
}

impl IndexedParallelIterator for WalksPar<'_> {
    fn drive<C>(self, consumer: C) -> C::Result
    where
        C: Consumer<Self::Item>,
    {
        self.walks.drive(consumer)
    }

    fn len(&self) -> usize {
        self.walks.len()
    }

    fn with_producer<CB>(self, callback: CB) -> CB::Output
    where
        CB: ProducerCallback<Self::Item>,
    {
        self.walks.with_producer(callback)
    }
}

#[cfg(test)]
mod tests {
    use rayon::ThreadPoolBuilder;

    use super::*;

    #[test]
    fn collect_borrows_items_in_input_order() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let walks = [3, 0, 2, 1].map(|hit| EnrichmentWalk::new(&weights, vec![hit]));
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let actual: Vec<_> = pool.install(|| WalksPar::new(&walks).collect());

        assert_eq!(actual.len(), 4);
        for (item, expected) in actual.iter().zip(&walks) {
            assert!(std::ptr::eq(*item, expected));
        }
    }

    #[test]
    fn len_and_opt_len_report_the_borrowed_count() {
        let walks = [EnrichmentWalk::new(&[2.0, 1.0], vec![0])];
        let iter = WalksPar::new(&walks);

        assert_eq!(iter.len(), 1);
        assert_eq!(iter.opt_len(), Some(1));
    }

    #[test]
    fn indexed_adapters_keep_the_selected_range_in_order() {
        let weights = [4.0, 3.0, 2.0, 1.0];
        let walks = [0, 1, 2, 3].map(|hit| EnrichmentWalk::new(&weights, vec![hit]));

        let selected: Vec<_> = WalksPar::new(&walks).skip(1).take(2).rev().collect();

        assert_eq!(selected.len(), 2);
        assert!(std::ptr::eq(selected[0], &walks[2]));
        assert!(std::ptr::eq(selected[1], &walks[1]));
    }

    #[test]
    fn filter_preserves_the_selected_items_order() {
        let weights = [3.0, 2.0, 1.0];
        let walks = [0, 1, 2].map(|hit| EnrichmentWalk::new(&weights, vec![hit]));

        let selected: Vec<_> = WalksPar::new(&walks)
            .filter(|walk| walk.hits()[0] != 1)
            .collect();

        assert_eq!(selected.len(), 2);
        assert!(std::ptr::eq(selected[0], &walks[0]));
        assert!(std::ptr::eq(selected[1], &walks[2]));
    }
}
