//! Ranked enrichment scores, profiles, and hit-position sampling.

use std::borrow::Borrow;
use std::hash::Hash;

use rand::Rng;
use rayon::prelude::*;

mod index;
mod phenotype;
mod resample;
mod vo;
mod walk;
mod walks;
mod walks_par;

pub use self::index::{IndexedRanking, IndexedStudy};
pub use self::phenotype::{
    AssayValues, Cosine, Euclidean, Log2Ratio, Manhattan, MeanDifference, Measure, Pearson,
    PhenotypeStudy, Ratio, SignalToNoise, Spearman, TTest, WelchT,
};
pub use self::resample::{Prefix, Redrawn, Shuffle};
pub use self::vo::{
    EnrichmentProfile, Exponent, GenePermutation, GeneRanking, GeneSet, Permutation,
    PhenotypePermutation,
};
pub use self::walk::EnrichmentWalk;
pub use self::walks::Walks;
pub use self::walks_par::WalksPar;

/// A weighted ranking with matched gene sets for enrichment scoring.
///
/// Call [`Self::project`] to match gene sets, then use [`Self::walks`] for
/// observed scores, [`Self::redrawn`] for independent hit samples,
/// [`Self::prefix`] for samples sharing the first drawn positions, or
/// [`Self::shuffle`] for a shared position permutation.
// The ranking weights are retained for sampling; prepared walks own their scoring data.
#[derive(Debug, Clone)]
pub struct Enrichment<G> {
    genes: Vec<G>,
    weights: Vec<f64>,
    walks: Vec<EnrichmentWalk>,
}

impl<G> Enrichment<G> {
    /// Prepares enrichment scoring for a ranking, initially without matched gene sets.
    ///
    /// Scoring follows the input ranking order, with weights `abs(metric)^exponent`.
    pub fn new(ranking: GeneRanking<G>, exponent: &Exponent) -> Self {
        let (genes, mut weights) = ranking.into_parts();
        for weight in &mut weights {
            *weight = weight.abs().powf(exponent.value());
        }
        Self {
            genes,
            weights,
            walks: Vec::new(),
        }
    }

    /// Matches `geneset` against the ranking for subsequent scoring and sampling.
    ///
    /// Each call adds one item to [`Self::walks`], [`Self::redrawn`],
    /// [`Self::prefix`], and [`Self::shuffle`], in call order, including gene sets with
    /// no hits or no misses.
    /// Matching the same gene set twice adds two items. Repeated gene identities in
    /// the ranking count as separate hit positions.
    /// Genes and members are matched through their common borrowed type `Q`.
    /// Specify `Q` when more than one borrowed type is possible, such as
    /// `project::<str, _>(geneset)` for `String` genes and `Box<str>` members.
    pub fn project<Q, M>(&mut self, geneset: &GeneSet<M>)
    where
        G: Borrow<Q>,
        M: Borrow<Q> + Eq + Hash,
        Q: Eq + Hash + ?Sized,
    {
        // G: Borrow<Q> lets project turn each &G into the &Q query accepted
        // by GeneSet::contains. With Q = T, std supplies both cases:
        //
        // G = T, M: Borrow<T>:
        //   gene: &T -> &T via impl<T: ?Sized> Borrow<T> for T.
        //   https://doc.rust-lang.org/std/borrow/trait.Borrow.html#impl-Borrow%3CT%3E-for-T
        //   An Enrichment<String> uses project::<String, String>(&set).
        //
        // G = &T, M: Borrow<T>:
        //   gene: &&T -> &T via impl<T: ?Sized> Borrow<T> for &T.
        //   https://doc.rust-lang.org/std/borrow/trait.Borrow.html#impl-Borrow%3CT%3E-for-%26T
        //   An Enrichment<&String> uses project::<String, String>(&set).
        //
        // Both examples use a GeneSet<String>. The borrow happens here;
        // contains receives &T and only needs M: Borrow<T> for its members.
        let hits = self
            .genes
            .iter()
            .enumerate()
            .filter_map(|(position, gene)| geneset.contains(gene.borrow()).then_some(position))
            .collect();
        // These positions enumerate the same ranking as weights. They are sorted,
        // unique and in bounds.
        self.walks.push(EnrichmentWalk::new(&self.weights, hits));
    }

    /// Matches `geneset` using the current Rayon pool and appends one walk.
    /// Matching and insertion follow [`Self::project`].
    pub fn project_par<Q, M>(&mut self, geneset: &GeneSet<M>)
    where
        G: Borrow<Q> + Sync,
        M: Borrow<Q> + Eq + Hash + Sync,
        Q: Eq + Hash + ?Sized,
    {
        // Uses the same borrowing and matching rules as project; see its
        // comments for the G = T and G = &T cases and std implementation links.
        // Matching is independent at each position.
        let hits = self
            .genes
            .par_iter()
            .with_min_len(1 << 10)
            .enumerate()
            .filter_map(|(position, gene)| geneset.contains(gene.borrow()).then_some(position))
            .collect();
        // The collected positions refer to this ranking's own weights.
        self.walks.push(EnrichmentWalk::new(&self.weights, hits));
    }

    /// Borrows walks in gene set insertion order.
    pub fn walks(&self) -> Walks<'_> {
        Walks::new(&self.walks)
    }

    /// Iterates over borrowed walks in parallel, retaining gene set insertion order.
    pub fn walks_par(&self) -> WalksPar<'_> {
        WalksPar::new(&self.walks)
    }

    /// Returns owned walks with independently drawn hit positions, without replacement.
    ///
    /// Gene sets keep their insertion order and hit counts. Sampling happens as the
    /// iterator advances, including for gene sets skipped by `nth`.
    /// Each item owns its data; call [`EnrichmentWalk::score`] or [`EnrichmentWalk::profile`].
    /// The iterator retains `rng`; pass `&mut rng` to borrow a generator.
    pub fn redrawn<R: Rng>(&self, rng: R) -> Redrawn<'_, '_, R> {
        Redrawn::new(&self.weights, &self.walks, rng)
    }

    /// Returns owned walks using the first sampled positions for each gene set's hit count.
    ///
    /// Results follow gene set insertion order. Gene sets with equal hit counts use
    /// the same positions; smaller draws are contained in larger draws.
    /// Call [`EnrichmentWalk::score`] or [`EnrichmentWalk::profile`] on each item.
    /// This call advances `rng`; consuming the iterator uses no randomness and
    /// does not keep the generator borrowed.
    pub fn prefix<R: Rng + ?Sized>(&self, rng: &mut R) -> Prefix<'_, '_> {
        Prefix::new(&self.weights, &self.walks, rng)
    }

    /// Returns owned walks sharing one ranking-position permutation.
    ///
    /// Preserves each gene set's hit count and the intersections between gene sets while
    /// keeping ranking weights fixed. Results follow gene set insertion order; call
    /// [`EnrichmentWalk::score`] or [`EnrichmentWalk::profile`] on each item.
    /// This call advances `rng`; consuming the returned iterator does not use it.
    pub fn shuffle<R: Rng + ?Sized>(&self, rng: &mut R) -> Shuffle<'_, '_> {
        Shuffle::new(&self.weights, &self.walks, rng)
    }

    /// Consumes the enrichment and returns its genes, weights, and projected walks.
    /// Genes and weights follow ranking order; walks follow gene set insertion order.
    pub fn into_parts(self) -> (Vec<G>, Vec<f64>, Vec<EnrichmentWalk>) {
        (self.genes, self.weights, self.walks)
    }
}

impl<'genes, G: Eq + Hash> Enrichment<&'genes G> {
    /// Prepares scoring from a ranking and its bound gene set index.
    /// Read [`IndexedRanking::metrics`] and [`IndexedRanking::tied_pairs`] before
    /// transferring the ranking here.
    pub fn from_index<T>(
        ranking: IndexedRanking<'_, '_, 'genes, '_, '_, G, T>,
        exponent: &Exponent,
    ) -> Self {
        let (index, ranking) = ranking.into_parts();
        let mut enrichment = Self::new(ranking, exponent);
        let mut hits: Vec<_> = index
            .set_sizes()
            .iter()
            .map(|&size| Vec::with_capacity(size))
            .collect();
        for (position, gene) in enrichment.genes.iter().enumerate() {
            // Each entry is visited once in ranking order. Appending its
            // position gives every gene set sorted, unique hits in the new weights.
            for &set in index.memberships(gene) {
                // SAFETY: Completed GeneSetIndex::project calls record consecutive
                // gene set numbers, with one set_sizes entry per number. hits was
                // built with that same length, so set < hits.len(). The index is
                // borrowed throughout this loop and cannot gain new gene sets.
                unsafe { hits.get_unchecked_mut(set) }.push(position);
            }
        }
        enrichment.walks = hits
            .into_iter()
            .map(|hits| EnrichmentWalk::new(&enrichment.weights, hits))
            .collect();
        enrichment
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use rayon::ThreadPoolBuilder;
    use rustc_hash::FxHashSet as HashSet;

    use super::*;
    use crate::tests::{scores, study_for_metrics};

    #[test]
    fn project_matches_members_through_their_borrowed_identity() {
        let ranking = [(101_u64, 3.0), (102, 2.0), (101, 1.0)]
            .into_iter()
            .collect();
        let mut enrichment = Enrichment::new(ranking, &Exponent::new(1.0).unwrap());
        let set = GeneSet::new("set".into(), HashSet::from_iter([Box::new(101_u64)]));

        enrichment.project(&set);

        assert_eq!(enrichment.walks[0].hits(), [0, 2]);
    }

    #[test]
    fn project_matches_borrowed_genes_to_independently_owned_members() {
        let genes = ["A", "B", "A"].map(String::from);
        let ranking = GeneRanking::new(&genes, &[3.0, 2.0, 1.0]).unwrap();
        let mut enrichment = Enrichment::new(ranking, &Exponent::new(1.0).unwrap());

        {
            let set = GeneSet::new("set".into(), HashSet::from_iter([String::from("A")]));
            enrichment.project::<String, _>(&set);
        }

        assert_eq!(enrichment.walks[0].hits(), [0, 2]);
    }

    #[test]
    fn project_par_matches_members_through_their_borrowed_identity() {
        let ranking = [(101_u64, 3.0), (102, 2.0), (101, 1.0)]
            .into_iter()
            .collect();
        let mut enrichment = Enrichment::new(ranking, &Exponent::new(1.0).unwrap());
        let set = GeneSet::new("set".into(), HashSet::from_iter([Box::new(101_u64)]));
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        pool.install(|| enrichment.project_par(&set));

        assert_eq!(enrichment.walks[0].hits(), [0, 2]);
    }

    #[test]
    fn project_par_appends_each_set_in_call_order_with_one_or_four_workers() {
        let sets = [
            GeneSet::new(
                "ends".into(),
                (["0", "2"].map(String::from)).into_iter().collect(),
            ),
            GeneSet::new("empty".into(), ([] as [String; 0]).into_iter().collect()),
            GeneSet::new(
                "again".into(),
                (["0", "2"].map(String::from)).into_iter().collect(),
            ),
        ];
        for workers in [1, 4] {
            let mut enrichment = Enrichment::new(scores(&[1.0; 4]), &Exponent::new(1.0).unwrap());
            enrichment.project::<String, _>(&GeneSet::new(
                "existing".into(),
                (["3"].map(String::from)).into_iter().collect(),
            ));
            let pool = ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();

            pool.install(|| {
                for geneset in &sets {
                    enrichment.project_par::<String, _>(geneset);
                }
            });

            assert_eq!(
                enrichment
                    .walks
                    .iter()
                    .map(|walk| walk.hits())
                    .collect::<Vec<_>>(),
                [&[3][..], &[0, 2], &[], &[0, 2]]
            );
        }
    }

    #[test]
    fn project_par_preserves_ranking_positions_across_chunks() {
        let mut enrichment =
            Enrichment::new(scores(&vec![1.0; 4097]), &Exponent::new(1.0).unwrap());
        let geneset = GeneSet::new(
            "spread".into(),
            (["4096", "3", "2048", "1024"].map(String::from))
                .into_iter()
                .collect(),
        );
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        pool.install(|| enrichment.project_par::<String, _>(&geneset));

        assert_eq!(enrichment.walks.len(), 1);
        assert_eq!(enrichment.walks[0].hits(), [3, 1024, 2048, 4096]);
    }

    #[test]
    fn into_parts_transfers_all_buffers_in_their_original_order() {
        let mut enrichment = Enrichment::new(scores(&[2.0, 1.0]), &Exponent::new(1.0).unwrap());
        for genes in [vec![String::from("1")], vec![], vec![String::from("0")]] {
            enrichment
                .project::<String, _>(&GeneSet::new(String::new(), (genes).into_iter().collect()));
        }
        let buffers = (
            enrichment.genes.as_ptr(),
            enrichment.weights.as_ptr(),
            enrichment.walks.as_ptr(),
        );
        let (genes, weights, walks) = enrichment.into_parts();
        assert_eq!((genes.as_ptr(), weights.as_ptr(), walks.as_ptr()), buffers);
        assert_eq!(genes, [String::from("0"), String::from("1")]);
        assert_eq!(weights, [2.0, 1.0]);
        assert_eq!(walks.len(), 3);
        assert_eq!(walks[0].hits(), [1]);
        assert!(walks[1].hits().is_empty());
        assert_eq!(walks[2].hits(), [0]);
    }

    #[test]
    fn weight_derivation_reuses_both_arrays_and_preserves_order() {
        for (exponent, expected) in [(1.0, [3.0, 0.0, 2.0]), (2.0, [9.0, 0.0, 4.0])] {
            let scores: GeneRanking<String> = [
                (String::from("0"), -2.0),
                (String::from("1"), 3.0),
                (String::from("2"), 0.0),
            ]
            .into_iter()
            .collect();
            let (gene, score) = scores.iter().next().unwrap();
            let genes_ptr = gene as *const String;
            let scores_ptr = score as *const f64;
            let data = Enrichment::new(scores, &Exponent::new(exponent).unwrap());
            assert_eq!(data.genes.as_ptr(), genes_ptr);
            assert_eq!(data.weights.as_ptr(), scores_ptr);
            assert_eq!(data.genes, ["1", "2", "0"].map(String::from));
            assert_eq!(data.weights, expected);
        }
    }

    #[test]
    fn new_squares_absolute_metrics() {
        let data = Enrichment::new(scores(&[2.0, 0.0, -1.0]), &Exponent::new(2.0).unwrap());
        assert_eq!(data.weights, [4.0, 0.0, 1.0]);
    }

    #[test]
    fn new_turns_both_infinite_metric_signs_into_positive_infinite_weights() {
        let data = Enrichment::new(
            scores(&[f64::INFINITY, 1.0, f64::NEG_INFINITY]),
            &Exponent::new(1.0).unwrap(),
        );
        assert_eq!(data.weights, [f64::INFINITY, 1.0, f64::INFINITY]);
    }

    #[test]
    fn new_preserves_exponent_overflow_as_infinite_weight() {
        let data = Enrichment::new(scores(&[f64::MAX, 1.0, 0.5]), &Exponent::new(2.0).unwrap());
        assert_eq!(data.weights, [f64::INFINITY, 1.0, 0.25]);
    }

    #[test]
    fn empty_ranking_retains_each_projected_set() {
        let sets = [
            GeneSet::new("empty".into(), (std::iter::empty::<String>()).collect()),
            GeneSet::new(
                "missing".into(),
                ([String::from("0")]).into_iter().collect(),
            ),
        ];
        let mut data = Enrichment::new(scores(&[]), &Exponent::new(1.0).unwrap());
        for set in &sets {
            data.project::<String, _>(set);
        }
        assert_eq!(data.genes.len(), 0);
        assert!(data.weights.is_empty());
        assert_eq!(data.walks().len(), 2);
        assert!(data.walks().all(|walk| walk.hits().is_empty()));
    }

    #[test]
    fn project_preserves_previous_matches_when_appending_empty_or_full_sets() {
        let mut data = Enrichment::new(scores(&[4.0, 3.0, 2.0, 1.0]), &Exponent::new(1.0).unwrap());
        data.project::<String, _>(&GeneSet::new(
            "".into(),
            ([String::from("0")]).into_iter().collect(),
        ));
        data.project::<String, _>(&GeneSet::new(
            "".into(),
            ([String::from("1"), String::from("3")])
                .into_iter()
                .collect(),
        ));
        let before: Vec<_> = data.walks().map(|walk| walk.hits().to_vec()).collect();

        for set in [
            GeneSet::new("".into(), (std::iter::empty::<String>()).collect()),
            GeneSet::new("".into(), ([String::from("99")]).into_iter().collect()),
            GeneSet::new("".into(), ((0..4).map(|index| index.to_string())).collect()),
        ] {
            data.project::<String, _>(&set);
            let after: Vec<_> = data
                .walks()
                .take(before.len())
                .map(|walk| walk.hits().to_vec())
                .collect();
            assert_eq!(after, before);
        }
        assert_eq!(data.walks().len(), 5);
        assert!(data.walks[2].hits().is_empty());
        assert!(data.walks[3].hits().is_empty());
        assert_eq!(data.walks[4].hits(), [0, 1, 2, 3]);
    }

    #[test]
    fn projecting_the_same_set_twice_keeps_both_entries() {
        let mut data = Enrichment::new(scores(&[3.0, 2.0, 1.0]), &Exponent::new(1.0).unwrap());
        let set = GeneSet::new("".into(), ([String::from("1")]).into_iter().collect());
        data.project::<String, _>(&set);
        data.project::<String, _>(&set);
        assert_eq!(data.walks().len(), 2);
        for walk in data.walks() {
            assert_eq!(walk.hits(), [1]);
        }
    }

    #[test]
    fn reranking_preserves_memberships_of_duplicate_genes_and_repeated_sets() {
        let genes = ["2", "0", "2", "1", "9"].map(String::from);
        let metrics = [1.0, 3.0, 2.0, 4.0, f64::NAN];
        let (study, measure) = study_for_metrics(&genes, &metrics);
        let mut indexed = IndexedStudy::new(&study);
        {
            let sets = [
                GeneSet::new(
                    "same".into(),
                    ([String::from("2"), String::from("2")])
                        .into_iter()
                        .collect(),
                ),
                GeneSet::new(
                    "same".into(),
                    ([String::from("2"), String::from("1")])
                        .into_iter()
                        .collect(),
                ),
                GeneSet::new(
                    "absent".into(),
                    ([String::from("99")]).into_iter().collect(),
                ),
                GeneSet::new("empty".into(), (std::iter::empty::<String>()).collect()),
            ];
            for set in &sets {
                indexed.project(set);
            }
        }
        let data = Enrichment::from_index(indexed.ranking(&measure), &Exponent::new(1.0).unwrap());
        assert_eq!(
            data.genes,
            ["1", "0", "2", "2"].map(String::from).each_ref()
        );
        let hits: Vec<_> = data.walks().map(|walk| walk.hits()).collect();
        assert_eq!(hits, [vec![2, 3], vec![0, 2, 3], vec![], vec![]]);
    }

    #[test]
    fn from_index_matches_positions_in_each_current_ranking() {
        struct SelectedMetric(usize);

        impl Measure<bool> for SelectedMetric {
            fn estimate(&self, values: &AssayValues<'_, '_, bool>) -> f64 {
                values.array()[self.0]
            }
        }

        let genes = ["0", "1", "2"].map(String::from);
        let values = array![[f64::NAN, 3.0], [2.0, 2.0], [1.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[true, false], values.view()).unwrap();
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new(
            "set".into(),
            ([String::from("0")]).into_iter().collect(),
        ));
        let first = Enrichment::from_index(
            indexed.ranking(&SelectedMetric(0)),
            &Exponent::new(1.0).unwrap(),
        );
        assert!(first.walks[0].hits().is_empty());

        let second = Enrichment::from_index(
            indexed.ranking(&SelectedMetric(1)),
            &Exponent::new(1.0).unwrap(),
        );
        assert_eq!(second.walks[0].hits(), [0]);
    }

    #[test]
    fn from_index_preserves_the_prepared_ranking_order() {
        let genes = ["0", "1", "2", "3", "4", "5"].map(String::from);
        let metrics = [-0.0, 0.0, 2.0, 2.0, f64::INFINITY, f64::NEG_INFINITY];
        let (study, measure) = study_for_metrics(&genes, &metrics);
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new(
            "set".into(),
            ([String::from("0"), String::from("2")])
                .into_iter()
                .collect(),
        ));
        let data = Enrichment::from_index(indexed.ranking(&measure), &Exponent::new(1.0).unwrap());
        assert_eq!(
            data.genes,
            ["4", "2", "3", "0", "1", "5"].map(String::from).each_ref()
        );
        assert_eq!(data.walks().next().unwrap().hits(), [1, 3]);
    }

    #[test]
    fn empty_source_genes_keep_every_indexed_set() {
        let sets = [
            GeneSet::new("empty".into(), (std::iter::empty::<String>()).collect()),
            GeneSet::new(
                "missing".into(),
                ([String::from("0")]).into_iter().collect(),
            ),
        ];
        let (study, measure) = study_for_metrics::<String>(&[], &[]);
        let mut indexed = IndexedStudy::new(&study);
        for set in &sets {
            indexed.project(set);
        }
        let data = Enrichment::from_index(indexed.ranking(&measure), &Exponent::new(1.0).unwrap());
        assert_eq!(data.walks().len(), 2);
        assert!(data.walks().all(|walk| walk.hits().is_empty()));
    }

    #[test]
    fn equal_rankings_use_the_sets_of_their_own_source_indices() {
        let genes = ["0", "1", "2"].map(String::from);
        let metrics = [3.0, 2.0, 1.0];
        let (study, measure) = study_for_metrics(&genes, &metrics);
        let mut first = IndexedStudy::new(&study);
        first.project(&GeneSet::new(
            "set".into(),
            ([String::from("0")]).into_iter().collect(),
        ));
        let mut second = IndexedStudy::new(&study);
        second.project(&GeneSet::new(
            "set".into(),
            ([String::from("2")]).into_iter().collect(),
        ));
        let first = Enrichment::from_index(first.ranking(&measure), &Exponent::new(1.0).unwrap());
        let second = Enrichment::from_index(second.ranking(&measure), &Exponent::new(1.0).unwrap());
        assert_eq!(first.walks().next().unwrap().hits(), [0]);
        assert_eq!(second.walks().next().unwrap().hits(), [2]);
    }
}
