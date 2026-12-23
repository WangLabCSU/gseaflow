use std::{iter::FusedIterator, slice};

use super::EnrichmentWalk;

/// An iterator yielding observed walks in gene set insertion order.
///
/// Created by [`super::Enrichment::walks`].
#[derive(Debug, Clone)]
pub struct Walks<'a> {
    weights: &'a [f64],
    hits: slice::Iter<'a, Vec<usize>>,
}

impl<'a> Walks<'a> {
    /// Iterates over hit slices paired with `weights`.
    pub(super) fn new(weights: &'a [f64], hits: &'a [Vec<usize>]) -> Self {
        Self {
            weights,
            hits: hits.iter(),
        }
    }
}

impl<'a> Iterator for Walks<'a> {
    type Item = EnrichmentWalk<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        self.nth(0)
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let hits = self.hits.nth(n)?;
        Some(EnrichmentWalk::new(self.weights, hits))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.hits.size_hint()
    }
}

impl DoubleEndedIterator for Walks<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.nth_back(0)
    }

    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let hits = self.hits.nth_back(n)?;
        Some(EnrichmentWalk::new(self.weights, hits))
    }
}

impl ExactSizeIterator for Walks<'_> {}

impl FusedIterator for Walks<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_iteration_borrows_hits_in_slice_order() {
        let weights = [3.0, 2.0, 1.0];
        let hits = [vec![0], vec![1], vec![2]];
        let mut iter = Walks::new(&weights, &hits);
        assert_eq!(iter.size_hint(), (3, Some(3)));
        for expected in &hits {
            assert!(std::ptr::eq(
                iter.next().unwrap().hits(),
                expected.as_slice()
            ));
        }
        assert_eq!(iter.len(), 0);
        assert!(iter.next().is_none());
    }

    #[test]
    fn mixed_direction_iteration_never_repeats_an_item() {
        let weights = [3.0, 2.0, 1.0];
        let hits = [vec![0], vec![1], vec![2]];
        let mut iter = Walks::new(&weights, &hits);
        assert!(std::ptr::eq(
            iter.next_back().unwrap().hits(),
            hits[2].as_slice()
        ));
        assert!(std::ptr::eq(
            iter.next().unwrap().hits(),
            hits[0].as_slice()
        ));
        assert_eq!(iter.len(), 1);
        assert!(std::ptr::eq(
            iter.next_back().unwrap().hits(),
            hits[1].as_slice()
        ));
        assert!(iter.next().is_none());
        assert!(iter.next_back().is_none());
    }

    #[test]
    fn nth_skips_items_from_the_front() {
        let weights = [3.0, 2.0, 1.0];
        let hits = [vec![0], vec![1], vec![2]];
        let mut iter = Walks::new(&weights, &hits);
        assert!(std::ptr::eq(
            iter.nth(1).unwrap().hits(),
            hits[1].as_slice()
        ));
        assert_eq!(iter.len(), 1);
        assert!(std::ptr::eq(
            iter.next().unwrap().hits(),
            hits[2].as_slice()
        ));
        assert!(iter.next().is_none());
    }

    #[test]
    fn nth_back_skips_items_from_the_back() {
        let weights = [3.0, 2.0, 1.0];
        let hits = [vec![0], vec![1], vec![2]];
        let mut iter = Walks::new(&weights, &hits);
        assert!(std::ptr::eq(
            iter.nth_back(1).unwrap().hits(),
            hits[1].as_slice()
        ));
        assert_eq!(iter.len(), 1);
        assert!(std::ptr::eq(
            iter.next_back().unwrap().hits(),
            hits[0].as_slice()
        ));
        assert!(iter.next_back().is_none());
    }
}
