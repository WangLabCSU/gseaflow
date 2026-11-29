use std::cmp::Ordering;
use std::iter;

use crate::error::Error;

/// Gene metrics in stable descending numeric order, with NaN entries removed.
/// Duplicate gene identities and either infinity are allowed.
/// Genes and metrics have equal lengths, with corresponding entries at each index.
/// Equal metrics, including both signs of zero, retain their input order.
/// `G` is the stored identity, which may be owned or borrowed.
/// Borrowed identities must remain alive for the ranking's use.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneRanking<G> {
    genes: Vec<G>,
    metrics: Vec<f64>,
}

impl<'gene, G> GeneRanking<&'gene G> {
    /// Creates a ranking from corresponding gene and metric arrays.
    ///
    /// Borrows gene identities and leaves both input arrays unchanged. The ranking
    /// stores its own metrics, so the input metrics need not outlive the result.
    ///
    /// # Errors
    /// Returns an error if `genes` and `metrics` have different lengths.
    pub fn new(genes: &'gene [G], metrics: &[f64]) -> Result<Self, Error> {
        if genes.len() != metrics.len() {
            return Err(Error::ranking_length_mismatch(genes.len(), metrics.len()));
        }
        Ok(genes.iter().zip(metrics).collect())
    }
}

impl<G> GeneRanking<G> {
    /// Returns the number of ranked entries, counting repeated identities.
    pub fn len(&self) -> usize {
        self.metrics.len()
    }

    /// Returns whether the ranking contains no metrics.
    pub fn is_empty(&self) -> bool {
        self.metrics.is_empty()
    }

    /// Returns gene identities in ranking order.
    pub fn genes(&self) -> &'_ [G] {
        &self.genes
    }

    /// Returns metrics in ranking order.
    pub fn metrics(&self) -> &'_ [f64] {
        &self.metrics
    }

    /// Counts adjacent numerically equal metrics.
    /// A run of k equal metrics contributes k - 1 pairs; both signs of zero are equal.
    /// For example, metrics `[3, 3, 3, 1]` contain two tied pairs.
    pub fn tied_pairs(&self) -> usize {
        self.metrics
            .windows(2)
            .filter(|pair| pair[0] == pair[1])
            .count()
    }

    /// Iterates over borrowed `(gene, metric)` pairs in ranking order.
    pub fn iter(&self) -> iter::Zip<std::slice::Iter<'_, G>, std::slice::Iter<'_, f64>> {
        self.genes.iter().zip(self.metrics.iter())
    }

    /// Consumes the ranking and returns its genes and metrics without copying.
    pub fn into_parts(self) -> (Vec<G>, Vec<f64>) {
        (self.genes, self.metrics)
    }
}

impl<G> FromIterator<(G, f64)> for GeneRanking<G> {
    /// Collects a ranking, removing NaN entries and sorting the rest.
    fn from_iter<T: IntoIterator<Item = (G, f64)>>(iter: T) -> Self {
        // Keep the input item type while sorting. Convert to stored genes and metrics
        // only for retained entries, after their order is fixed.
        let mut entries: Vec<_> = iter.into_iter().filter(|entry| !entry.1.is_nan()).collect();

        // Numeric comparison keeps both signs of zero tied and preserves their order.
        entries.sort_by(|left, right| {
            let left_metric = left.1;
            let right_metric = right.1;
            if left_metric > right_metric {
                Ordering::Less
            } else if left_metric < right_metric {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        });
        let (genes, metrics) = entries.into_iter().unzip();
        GeneRanking { genes, metrics }
    }
}

impl<'metric, G> FromIterator<(G, &'metric f64)> for GeneRanking<G> {
    /// Collects gene identities and borrowed metrics, removing NaN entries and sorting the rest.
    fn from_iter<T: IntoIterator<Item = (G, &'metric f64)>>(iter: T) -> Self {
        iter.into_iter()
            .map(|(gene, metric)| (gene, *metric))
            .collect()
    }
}

impl<'item, G> FromIterator<&'item (G, f64)> for GeneRanking<&'item G> {
    /// Collects a ranking that borrows the genes, removing NaN entries and sorting the rest.
    fn from_iter<T: IntoIterator<Item = &'item (G, f64)>>(iter: T) -> Self {
        iter.into_iter().map(|x| (&x.0, x.1)).collect()
    }
}

impl<'item, 'metric, G> FromIterator<&'item (G, &'metric f64)> for GeneRanking<&'item G> {
    /// Collects a ranking that borrows the genes, removing NaN entries and sorting the rest.
    fn from_iter<T: IntoIterator<Item = &'item (G, &'metric f64)>>(iter: T) -> Self {
        iter.into_iter().map(|x| (&x.0, x.1)).collect()
    }
}

impl<G> IntoIterator for GeneRanking<G> {
    type Item = (G, f64);
    type IntoIter = iter::Zip<std::vec::IntoIter<G>, std::vec::IntoIter<f64>>;

    /// Consumes the ranking and yields owned `(gene, metric)` pairs in ranking order.
    fn into_iter(self) -> Self::IntoIter {
        self.genes.into_iter().zip(self.metrics)
    }
}

impl<'a, G> IntoIterator for &'a GeneRanking<G> {
    type Item = (&'a G, &'a f64);
    type IntoIter = iter::Zip<std::slice::Iter<'a, G>, std::slice::Iter<'a, f64>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_rejects_borrowed_arrays_with_different_lengths() {
        let genes = [String::from("A")];
        let metrics = [2.0, 1.0];

        let error = GeneRanking::new(&genes, &metrics).unwrap_err();

        assert_eq!(
            error.to_string(),
            "cannot match genes (1) to ranking metrics (2)"
        );
    }

    #[test]
    fn new_sorts_without_changing_input_ties_or_nan_positions() {
        let genes = ["0", "1", "2", "3", "4", "5", "6", "7", "8"].map(String::from);
        let metrics = [
            f64::NAN,
            2.0,
            f64::NAN,
            1.0,
            3.0,
            2.0,
            -0.0,
            0.0,
            f64::NEG_INFINITY,
        ];

        let ranking = GeneRanking::new(&genes, &metrics).unwrap();

        assert_eq!(
            ranking.genes(),
            [4, 1, 5, 3, 6, 7, 8].map(|index| &genes[index])
        );
        assert_eq!(
            ranking
                .metrics()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [3.0, 2.0, 2.0, 1.0, -0.0, 0.0, f64::NEG_INFINITY].map(f64::to_bits),
        );
        assert_eq!(
            metrics.map(f64::to_bits),
            [
                f64::NAN,
                2.0,
                f64::NAN,
                1.0,
                3.0,
                2.0,
                -0.0,
                0.0,
                f64::NEG_INFINITY
            ]
            .map(f64::to_bits),
        );
    }

    #[test]
    fn new_accepts_empty_arrays() {
        let ranking = GeneRanking::<&String>::new(&[], &[]).unwrap();
        assert!(ranking.genes.is_empty());
        assert!(ranking.metrics.is_empty());
    }

    #[test]
    fn new_removes_all_nan_entries() {
        let genes = [String::from("1"), String::from("2")];
        let ranking = GeneRanking::new(&genes, &[f64::NAN; 2]).unwrap();
        assert!(ranking.genes().is_empty());
        assert!(ranking.metrics().is_empty());
    }

    #[test]
    fn equality_treats_both_zero_signs_as_equal() {
        let tied: GeneRanking<String> = [(String::from("0"), 0.0), (String::from("1"), 0.0)]
            .into_iter()
            .collect();
        let mixed: GeneRanking<String> = [(String::from("0"), -0.0), (String::from("1"), 0.0)]
            .into_iter()
            .collect();

        assert_eq!(tied, mixed);
    }

    #[test]
    fn equality_distinguishes_gene_order_with_tied_metrics() {
        let forward: GeneRanking<String> = [(String::from("0"), 1.0), (String::from("1"), 1.0)]
            .into_iter()
            .collect();
        let reversed: GeneRanking<String> = [(String::from("1"), 1.0), (String::from("0"), 1.0)]
            .into_iter()
            .collect();

        assert_ne!(forward, reversed);
    }

    #[test]
    fn collecting_owned_pairs_sorts_metrics_in_descending_numeric_order() {
        let ranking: GeneRanking<String> = [
            (String::from("0"), 2.0),
            (String::from("1"), f64::NEG_INFINITY),
            (String::from("2"), -2.0),
            (String::from("3"), f64::INFINITY),
        ]
        .into_iter()
        .collect();
        assert_eq!(ranking.genes, ["3", "0", "2", "1"].map(String::from));
        assert_eq!(
            ranking.metrics,
            [f64::INFINITY, 2.0, -2.0, f64::NEG_INFINITY]
        );
    }

    #[test]
    fn collecting_owned_pairs_removes_nan_entries() {
        let ranking: GeneRanking<String> = [
            (String::from("0"), f64::NAN),
            (String::from("1"), 2.0),
            (String::from("2"), f64::NAN),
            (String::from("3"), -1.0),
        ]
        .into_iter()
        .collect();
        assert_eq!(ranking.genes, ["1", "3"].map(String::from));
        assert_eq!(ranking.metrics, [2.0, -1.0]);
    }

    #[test]
    fn collecting_owned_pairs_preserves_input_order_for_tied_metrics() {
        let ranking: GeneRanking<String> = [
            (String::from("0"), -0.0),
            (String::from("1"), 2.0),
            (String::from("2"), 0.0),
            (String::from("3"), 2.0),
        ]
        .into_iter()
        .collect();
        assert_eq!(ranking.genes, ["1", "3", "0", "2"].map(String::from));
        assert_eq!(
            ranking
                .metrics
                .iter()
                .map(|metric| metric.to_bits())
                .collect::<Vec<_>>(),
            [2.0, 2.0, -0.0, 0.0].map(f64::to_bits)
        );
    }

    #[test]
    fn collecting_owned_pairs_preserves_repeated_gene_identities() {
        let ranking: GeneRanking<String> = [
            (String::from("0"), 2.0),
            (String::from("1"), 1.0),
            (String::from("0"), -2.0),
        ]
        .into_iter()
        .collect();
        assert_eq!(ranking.genes, ["0", "1", "0"].map(String::from));
        assert_eq!(ranking.metrics, [2.0, 1.0, -2.0]);
    }

    #[test]
    fn collecting_empty_pairs_produces_an_empty_ranking() {
        let ranking: GeneRanking<String> = iter::empty::<(String, f64)>().collect();
        assert!(ranking.genes.is_empty());
        assert!(ranking.metrics.is_empty());
        assert!(ranking.is_empty());
        assert_eq!(ranking.len(), 0);
    }

    #[test]
    fn collecting_all_nan_pairs_produces_an_empty_ranking() {
        let ranking: GeneRanking<String> = [(String::from("0"), f64::NAN)].into_iter().collect();
        assert!(ranking.is_empty());
    }

    #[test]
    fn collecting_borrowed_pairs_sorts_descending() {
        let input = [
            (String::from("0"), f64::NEG_INFINITY),
            (String::from("1"), 3.0),
            (String::from("2"), f64::INFINITY),
            (String::from("3"), -2.0),
        ];
        let ranking: GeneRanking<_> = input.iter().collect();

        assert_eq!(ranking.genes, [2, 1, 3, 0].map(|index| &input[index].0));
        assert_eq!(
            ranking.metrics,
            [f64::INFINITY, 3.0, -2.0, f64::NEG_INFINITY]
        );
    }

    #[test]
    fn tied_pairs_counts_metric_runs_without_using_identity_or_absolute_values() {
        let ranking: GeneRanking<String> = [
            f64::NAN,
            3.0,
            1.0,
            3.0,
            -3.0,
            1.0,
            3.0,
            f64::NAN,
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
        ]
        .into_iter()
        .map(|metric| (String::from("0"), metric))
        .collect();
        // Runs of lengths 2, 3, 2, 2, 2 contribute 1 + 2 + 1 + 1 + 1.
        // Both zero signs are tied; nonzero metrics of opposite signs are distinct.
        assert_eq!(ranking.tied_pairs(), 6);
    }

    #[test]
    fn tied_pairs_is_zero_for_a_single_entry() {
        let singleton: GeneRanking<String> = [(String::from("0"), 1.0)].into_iter().collect();
        assert_eq!(singleton.tied_pairs(), 0);
    }

    #[test]
    fn tied_pairs_is_zero_for_an_empty_ranking() {
        let ranking = GeneRanking::<&String>::new(&[], &[]).unwrap();
        assert_eq!(ranking.tied_pairs(), 0);
    }

    #[test]
    fn iter_borrows_the_prepared_pairs_from_both_ends() {
        let ranking: GeneRanking<_> = ["1", "2", "0"]
            .map(String::from)
            .into_iter()
            .zip([3.0, 2.0, 1.0])
            .collect();
        let mut iter = ranking.iter();
        assert_eq!(iter.len(), 3);
        let (gene, metric) = iter.next().unwrap();
        assert!(std::ptr::eq(gene, &ranking.genes[0]));
        assert!(std::ptr::eq(metric, &ranking.metrics[0]));
        assert_eq!(
            iter.next_back(),
            Some((&ranking.genes[2], &ranking.metrics[2]))
        );
        assert_eq!(iter.len(), 1);
        assert_eq!(iter.next(), Some((&ranking.genes[1], &ranking.metrics[1])));
        assert_eq!(iter.next_back(), None);
    }

    #[test]
    fn borrowed_into_iterator_preserves_the_prepared_order() {
        let ranking: GeneRanking<_> = ["1", "2", "0"]
            .map(String::from)
            .into_iter()
            .zip([3.0, 2.0, 1.0])
            .collect();
        let pairs: Vec<_> = (&ranking)
            .into_iter()
            .map(|(gene, &metric)| (gene.clone(), metric))
            .collect();
        assert_eq!(
            pairs,
            [
                (String::from("1"), 3.0),
                (String::from("2"), 2.0),
                (String::from("0"), 1.0)
            ]
        );
    }

    #[test]
    fn consuming_into_iterator_returns_owned_pairs_in_prepared_order() {
        let ranking: GeneRanking<_> = ["1", "2", "0"]
            .map(String::from)
            .into_iter()
            .zip([3.0, 2.0, 1.0])
            .collect();
        let pairs: Vec<(String, f64)> = ranking.into_iter().collect();
        assert_eq!(
            pairs,
            [
                (String::from("1"), 3.0),
                (String::from("2"), 2.0),
                (String::from("0"), 1.0)
            ]
        );
    }

    #[test]
    fn into_parts_transfers_parallel_arrays_in_prepared_order() {
        let ranking: GeneRanking<String> = [
            (String::from("4"), -2.0),
            (String::from("1"), f64::NAN),
            (String::from("4"), 3.0),
            (String::from("2"), 1.0),
        ]
        .into_iter()
        .collect();
        let (gene, metric) = (&ranking).into_iter().next().unwrap();
        let genes_ptr = gene as *const String;
        let metrics_ptr = metric as *const f64;
        let (genes, metrics) = ranking.into_parts();
        assert_eq!(genes.as_ptr(), genes_ptr);
        assert_eq!(metrics.as_ptr(), metrics_ptr);
        assert_eq!(
            genes,
            [String::from("4"), String::from("2"), String::from("4")]
        );
        assert_eq!(metrics, [3.0, 1.0, -2.0]);
    }
}
