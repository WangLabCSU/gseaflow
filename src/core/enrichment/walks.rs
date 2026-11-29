use std::{iter::FusedIterator, slice};

use super::EnrichmentWalk;

/// An iterator borrowing observed walks, in gene set insertion order.
///
/// Created by [`super::Enrichment::walks`].
#[derive(Debug, Clone)]
pub struct Walks<'walk> {
    walks: slice::Iter<'walk, EnrichmentWalk>,
}

impl<'walk> Walks<'walk> {
    /// Borrows walks in slice order.
    pub(super) fn new(walks: &'walk [EnrichmentWalk]) -> Self {
        Self {
            walks: walks.iter(),
        }
    }
}

impl<'walk> Iterator for Walks<'walk> {
    type Item = &'walk EnrichmentWalk;

    fn next(&mut self) -> Option<Self::Item> {
        self.nth(0)
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        self.walks.nth(n)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.walks.size_hint()
    }
}

impl DoubleEndedIterator for Walks<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.nth_back(0)
    }

    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        self.walks.nth_back(n)
    }
}

impl ExactSizeIterator for Walks<'_> {}

impl FusedIterator for Walks<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_iteration_borrows_items_in_slice_order() {
        let weights = [3.0, 2.0, 1.0];
        let walks = [0, 1, 2].map(|hit| EnrichmentWalk::new(&weights, vec![hit]));
        let mut iter = Walks::new(&walks);
        assert_eq!(iter.size_hint(), (3, Some(3)));
        for expected in &walks {
            assert!(std::ptr::eq(iter.next().unwrap(), expected));
        }
        assert_eq!(iter.len(), 0);
        assert!(iter.next().is_none());
    }

    #[test]
    fn mixed_direction_iteration_never_repeats_an_item() {
        let weights = [3.0, 2.0, 1.0];
        let walks = [0, 1, 2].map(|hit| EnrichmentWalk::new(&weights, vec![hit]));
        let mut iter = Walks::new(&walks);
        assert!(std::ptr::eq(iter.next_back().unwrap(), &walks[2]));
        assert!(std::ptr::eq(iter.next().unwrap(), &walks[0]));
        assert_eq!(iter.len(), 1);
        assert!(std::ptr::eq(iter.next_back().unwrap(), &walks[1]));
        assert!(iter.next().is_none());
        assert!(iter.next_back().is_none());
    }

    #[test]
    fn nth_skips_items_from_the_front() {
        let weights = [3.0, 2.0, 1.0];
        let walks = [0, 1, 2].map(|hit| EnrichmentWalk::new(&weights, vec![hit]));
        let mut iter = Walks::new(&walks);
        assert!(std::ptr::eq(iter.nth(1).unwrap(), &walks[1]));
        assert_eq!(iter.len(), 1);
        assert!(std::ptr::eq(iter.next().unwrap(), &walks[2]));
        assert!(iter.next().is_none());
    }

    #[test]
    fn nth_back_skips_items_from_the_back() {
        let weights = [3.0, 2.0, 1.0];
        let walks = [0, 1, 2].map(|hit| EnrichmentWalk::new(&weights, vec![hit]));
        let mut iter = Walks::new(&walks);
        assert!(std::ptr::eq(iter.nth_back(1).unwrap(), &walks[1]));
        assert_eq!(iter.len(), 1);
        assert!(std::ptr::eq(iter.next_back().unwrap(), &walks[0]));
        assert!(iter.next_back().is_none());
    }

    #[test]
    fn borrowed_item_outlives_its_iterator() {
        let walks = [EnrichmentWalk::new(&[2.0, 1.0], vec![0])];
        let walk = {
            let mut iter = Walks::new(&walks);
            iter.next().unwrap()
        };
        assert!(std::ptr::eq(walk, &walks[0]));
    }
}
