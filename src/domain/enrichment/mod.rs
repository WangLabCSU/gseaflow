//! Ranked enrichment scores, profiles, and hit-position sampling.

use std::borrow::Borrow;
use std::collections::HashSet;
use std::hash::{BuildHasher, Hash};

use rand::Rng;
use rayon::prelude::*;

mod exponent;
mod profile;
mod resample;
mod walk;
mod walks;
mod walks_par;

pub use self::exponent::Exponent;
pub use self::profile::EnrichmentProfile;
pub use self::resample::{Prefix, Redrawn, Shuffle};
pub use self::walk::EnrichmentWalk;
pub use self::walks::Walks;
pub use self::walks_par::WalksPar;

use crate::domain::geneset::GeneSetIndex;
use crate::domain::ranking::GeneRanking;

/// A weighted ranking with matched gene sets for enrichment scoring.
///
/// Call [`Self::project`] to match gene sets, then use [`Self::walks`] for
/// observed scores, [`Self::redrawn`] for independent hit samples,
/// [`Self::prefix`] for samples sharing the first drawn positions, or
/// [`Self::shuffle`] for a shared position permutation.
#[derive(Debug, Clone)]
pub struct Enrichment<G> {
    genes: Vec<G>,
    weights: Vec<f64>,
    hit_sets: Vec<Vec<usize>>,
}

impl<G> Enrichment<G> {
    /// Prepares enrichment scoring for a ranking, initially without matched gene sets.
    ///
    /// Scoring follows the input ranking order, with weights `abs(metric)^exponent`.
    pub fn new(ranking: GeneRanking<G>, exponent: &Exponent) -> Self {
        let (genes, mut weights) = ranking.into_parts();
        let exponent = exponent.value();
        // Hoist common exponents out of the loop to avoid libm powf calls and
        // allow auto-vectorization; abs, squaring, and sqrt match powf for
        // +0.0, +inf, overflow, and NaN.
        if exponent == 1.0 {
            for weight in &mut weights {
                *weight = weight.abs();
            }
        } else if exponent == 2.0 {
            for weight in &mut weights {
                *weight *= *weight;
            }
        } else if exponent == 0.5 {
            for weight in &mut weights {
                *weight = weight.abs().sqrt();
            }
        } else {
            for weight in &mut weights {
                *weight = weight.abs().powf(exponent);
            }
        }
        Self {
            genes,
            weights,
            hit_sets: Vec::new(),
        }
    }

    /// Matches `members` against the ranking for subsequent scoring and sampling.
    ///
    /// Each call adds one item to [`Self::walks`], [`Self::redrawn`],
    /// [`Self::prefix`], and [`Self::shuffle`], in call order, including gene sets with
    /// no hits or no misses.
    /// Matching the same gene set twice adds two items. Repeated gene identities in
    /// the ranking count as separate hit positions.
    /// Genes and members are matched through their common borrowed type `Q`.
    /// Specify `Q` when more than one borrowed type is possible, such as
    /// `project::<str, _, _>(members)` for `String` genes and `Box<str>` members.
    pub fn project<Q, M, S>(&mut self, members: &HashSet<M, S>)
    where
        G: Borrow<Q>,
        M: Borrow<Q> + Eq + Hash,
        Q: Eq + Hash + ?Sized,
        S: BuildHasher,
    {
        // G: Borrow<Q> lets project turn each &G into the &Q query accepted
        // by HashSet::contains. With Q = T, std supplies both cases:
        //
        // G = T, M: Borrow<T>:
        //   gene: &T -> &T via impl<T: ?Sized> Borrow<T> for T.
        //   https://doc.rust-lang.org/std/borrow/trait.Borrow.html#impl-Borrow%3CT%3E-for-T
        //   An Enrichment<String> uses project::<String, _, _>(&set).
        //
        // G = &T, M: Borrow<T>:
        //   gene: &&T -> &T via impl<T: ?Sized> Borrow<T> for &T.
        //   https://doc.rust-lang.org/std/borrow/trait.Borrow.html#impl-Borrow%3CT%3E-for-%26T
        //   An Enrichment<&String> uses project::<String, _, _>(&set).
        //
        // Both examples use a HashSet<String>. The borrow happens here;
        // contains receives &T and only needs M: Borrow<T> for its members.
        let hits = self
            .genes
            .iter()
            .enumerate()
            .filter_map(|(position, gene)| members.contains(gene.borrow()).then_some(position))
            .collect();
        // These positions enumerate the same ranking as weights. They are sorted,
        // unique and in bounds.
        self.hit_sets.push(hits);
    }

    /// Matches `members` using the current Rayon pool and appends one hit vector.
    /// Matching and insertion follow [`Self::project`].
    pub fn project_par<Q, M, S>(&mut self, members: &HashSet<M, S>)
    where
        G: Borrow<Q> + Sync,
        M: Borrow<Q> + Eq + Hash + Sync,
        Q: Eq + Hash + ?Sized,
        S: BuildHasher + Sync,
    {
        // Uses the same borrowing and matching rules as project; see its
        // comments for the G = T and G = &T cases and std implementation links.
        // Matching is independent at each position.
        let hits = self
            .genes
            .par_iter()
            .with_min_len(1 << 10)
            .enumerate()
            .filter_map(|(position, gene)| members.contains(gene.borrow()).then_some(position))
            .collect();
        // The collected positions refer to this ranking's own weights.
        self.hit_sets.push(hits);
    }

    /// Iterates over observed walks in gene set insertion order.
    pub fn walks(&self) -> Walks<'_> {
        Walks::new(&self.weights, &self.hit_sets)
    }

    /// Iterates over observed walks in parallel, retaining gene set insertion order.
    pub fn walks_par(&self) -> WalksPar<'_> {
        WalksPar::new(&self.weights, &self.hit_sets)
    }

    /// Returns an iterator yielding ES values with independently drawn hit positions,
    /// without replacement.
    ///
    /// Gene sets keep their insertion order and hit counts. Sampling happens as the
    /// iterator advances, including for gene sets skipped by `nth`.
    /// Call [`Redrawn::next_walk`] when you also need the sampled [`EnrichmentWalk`].
    /// The iterator retains `rng`; pass `&mut rng` to borrow a generator.
    pub fn redrawn<R: Rng>(&self, rng: R) -> Redrawn<'_, '_, R> {
        Redrawn::new(&self.weights, &self.hit_sets, rng)
    }

    /// Returns a sampler using the first sampled positions for each gene set's hit count.
    ///
    /// Results follow gene set insertion order. Gene sets with equal hit counts use
    /// the same positions; smaller draws are contained in larger draws.
    /// Use [`Prefix::scores`] to collect ES values, or [`Prefix::next_walk`] to inspect
    /// each sampled [`EnrichmentWalk`].
    /// This call advances `rng`; advancing the sampler uses no randomness and
    /// does not keep the generator borrowed.
    pub fn prefix<R: Rng + ?Sized>(&self, rng: &mut R) -> Prefix<'_, '_> {
        Prefix::new(&self.weights, &self.hit_sets, rng)
    }

    /// Returns an iterator yielding ES values sharing one ranking-position permutation.
    ///
    /// Preserves each gene set's hit count and the intersections between gene sets while
    /// keeping ranking weights fixed. Results follow gene set insertion order; call
    /// [`Shuffle::next_walk`] when you also need the sampled [`EnrichmentWalk`].
    /// This call advances `rng`; advancing the returned iterator does not use it.
    pub fn shuffle<R: Rng + ?Sized>(&self, rng: &mut R) -> Shuffle<'_, '_> {
        Shuffle::new(&self.weights, &self.hit_sets, rng)
    }

    /// Consumes the enrichment and returns its genes, weights, and projected hit vectors.
    /// Genes and weights follow ranking order; hit vectors follow gene set insertion order.
    pub fn into_parts(self) -> (Vec<G>, Vec<f64>, Vec<Vec<usize>>) {
        (self.genes, self.weights, self.hit_sets)
    }
}

impl<'genes, G: Eq + Hash> Enrichment<&'genes G> {
    /// Prepares scoring from a gene set index and a ranking over those genes.
    /// Read [`GeneRanking::metrics`] and [`GeneRanking::tied_pairs`] before
    /// transferring the ranking here.
    pub fn from_index(
        index: &GeneSetIndex<'genes, G>,
        ranking: GeneRanking<&'genes G>,
        exponent: &Exponent,
    ) -> Self {
        let mut enrichment = Self::new(ranking, exponent);
        let mut hit_sets: Vec<_> = index
            .set_sizes()
            .iter()
            .map(|&size| Vec::with_capacity(size))
            .collect();
        for (position, gene) in enrichment.genes.iter().enumerate() {
            // Each entry is visited once in ranking order. Appending its
            // position gives every gene set sorted, unique hits in the new weights.
            for &set in index.memberships(gene) {
                // SAFETY: Completed GeneSetIndex::project calls record consecutive
                // gene set numbers, with one set_sizes entry per number. hit_sets was
                // built with that same length, so set < hit_sets.len(). The index is
                // borrowed throughout this loop and cannot gain new gene sets.
                unsafe { hit_sets.get_unchecked_mut(set) }.push(position);
            }
        }
        enrichment.hit_sets = hit_sets;
        enrichment
    }
}

#[cfg(test)]
mod tests {
    use rayon::ThreadPoolBuilder;

    use super::*;
    use crate::tests::scores;

    #[test]
    fn project_matches_members_through_their_borrowed_identity() {
        let ranking = [(101_u64, 3.0), (102, 2.0), (101, 1.0)]
            .into_iter()
            .collect();
        let mut enrichment = Enrichment::new(ranking, &Exponent::new(1.0).unwrap());
        let set = HashSet::from([Box::new(101_u64)]);

        enrichment.project(&set);

        assert_eq!(enrichment.hit_sets[0], [0, 2]);
    }

    #[test]
    fn project_matches_borrowed_genes_to_independently_owned_members() {
        let genes = ["A", "B", "A"].map(String::from);
        let ranking = GeneRanking::new(&genes, &[3.0, 2.0, 1.0]).unwrap();
        let mut enrichment = Enrichment::new(ranking, &Exponent::new(1.0).unwrap());

        {
            let set = HashSet::from([String::from("A")]);
            enrichment.project::<String, _, _>(&set);
        }

        assert_eq!(enrichment.hit_sets[0], [0, 2]);
    }

    #[test]
    fn project_par_matches_members_through_their_borrowed_identity() {
        let ranking = [(101_u64, 3.0), (102, 2.0), (101, 1.0)]
            .into_iter()
            .collect();
        let mut enrichment = Enrichment::new(ranking, &Exponent::new(1.0).unwrap());
        let set = HashSet::from([Box::new(101_u64)]);
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        pool.install(|| enrichment.project_par(&set));

        assert_eq!(enrichment.hit_sets[0], [0, 2]);
    }

    #[test]
    fn project_par_appends_each_set_in_call_order_with_one_or_four_workers() {
        let sets = [
            HashSet::from(["0", "2"].map(String::from)),
            HashSet::new(),
            HashSet::from(["0", "2"].map(String::from)),
        ];
        for workers in [1, 4] {
            let mut enrichment = Enrichment::new(scores(&[1.0; 4]), &Exponent::new(1.0).unwrap());
            enrichment.project::<String, _, _>(&HashSet::from([String::from("3")]));
            let pool = ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();

            pool.install(|| {
                for members in &sets {
                    enrichment.project_par::<String, _, _>(members);
                }
            });

            assert_eq!(
                enrichment.hit_sets,
                [vec![3], vec![0, 2], vec![], vec![0, 2]]
            );
        }
    }

    #[test]
    fn project_par_preserves_ranking_positions_across_chunks() {
        let mut enrichment =
            Enrichment::new(scores(&vec![1.0; 4097]), &Exponent::new(1.0).unwrap());
        let members = HashSet::from(["4096", "3", "2048", "1024"].map(String::from));
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        pool.install(|| enrichment.project_par::<String, _, _>(&members));

        assert_eq!(enrichment.hit_sets.len(), 1);
        assert_eq!(enrichment.hit_sets[0], [3, 1024, 2048, 4096]);
    }

    #[test]
    fn into_parts_transfers_all_buffers_in_their_original_order() {
        let mut enrichment = Enrichment::new(scores(&[2.0, 1.0]), &Exponent::new(1.0).unwrap());
        for genes in [vec![String::from("1")], vec![], vec![String::from("0")]] {
            enrichment.project::<String, _, _>(&genes.into_iter().collect::<HashSet<_>>());
        }
        let buffers = (
            enrichment.genes.as_ptr(),
            enrichment.weights.as_ptr(),
            enrichment.hit_sets.as_ptr(),
        );
        let (genes, weights, hit_sets) = enrichment.into_parts();
        assert_eq!(
            (genes.as_ptr(), weights.as_ptr(), hit_sets.as_ptr()),
            buffers
        );
        assert_eq!(genes, [String::from("0"), String::from("1")]);
        assert_eq!(weights, [2.0, 1.0]);
        assert_eq!(hit_sets, [vec![1], vec![], vec![0]]);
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
    fn new_handles_half_and_general_exponents_with_signed_zero_and_infinities() {
        let half = Enrichment::new(
            scores(&[f64::INFINITY, 4.0, -0.0, -9.0, f64::NEG_INFINITY]),
            &Exponent::new(0.5).unwrap(),
        );
        assert_eq!(half.weights, [f64::INFINITY, 2.0, 0.0, 3.0, f64::INFINITY]);
        assert!(half.weights[2].is_sign_positive());

        let general = Enrichment::new(scores(&[4.0, -0.0, -4.0]), &Exponent::new(1.5).unwrap());
        assert_eq!(general.weights, [8.0, 0.0, 8.0]);
        assert!(general.weights[1].is_sign_positive());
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
        let sets = [HashSet::new(), HashSet::from([String::from("0")])];
        let mut data = Enrichment::new(scores(&[]), &Exponent::new(1.0).unwrap());
        for set in &sets {
            data.project::<String, _, _>(set);
        }
        assert_eq!(data.genes.len(), 0);
        assert!(data.weights.is_empty());
        assert_eq!(data.walks().len(), 2);
        assert!(data.walks().all(|walk| walk.hits().is_empty()));
    }

    #[test]
    fn project_preserves_previous_matches_when_appending_empty_or_full_sets() {
        let mut data = Enrichment::new(scores(&[4.0, 3.0, 2.0, 1.0]), &Exponent::new(1.0).unwrap());
        data.project::<String, _, _>(&HashSet::from([String::from("0")]));
        data.project::<String, _, _>(&HashSet::from(["1", "3"].map(String::from)));
        let before: Vec<_> = data.walks().map(|walk| walk.hits().to_vec()).collect();

        for set in [
            HashSet::new(),
            HashSet::from([String::from("99")]),
            (0..4).map(|index| index.to_string()).collect(),
        ] {
            data.project::<String, _, _>(&set);
            let after: Vec<_> = data
                .walks()
                .take(before.len())
                .map(|walk| walk.hits().to_vec())
                .collect();
            assert_eq!(after, before);
        }
        assert_eq!(data.walks().len(), 5);
        assert!(data.hit_sets[2].is_empty());
        assert!(data.hit_sets[3].is_empty());
        assert_eq!(data.hit_sets[4], [0, 1, 2, 3]);
    }

    #[test]
    fn projecting_the_same_set_twice_keeps_both_entries() {
        let mut data = Enrichment::new(scores(&[3.0, 2.0, 1.0]), &Exponent::new(1.0).unwrap());
        let set = HashSet::from([String::from("1")]);
        data.project::<String, _, _>(&set);
        data.project::<String, _, _>(&set);
        assert_eq!(data.walks().len(), 2);
        for walk in data.walks() {
            assert_eq!(walk.hits(), [1]);
        }
    }

    #[test]
    fn reranking_preserves_memberships_of_duplicate_genes_and_repeated_sets() {
        let genes = ["2", "0", "2", "1", "9"].map(String::from);
        let metrics = [1.0, 3.0, 2.0, 4.0, f64::NAN];
        let mut index = GeneSetIndex::new(&genes);
        {
            let sets = [
                vec![String::from("2"), String::from("2")],
                vec![String::from("2"), String::from("1")],
                vec![String::from("99")],
                vec![],
            ];
            for set in &sets {
                index.project(set);
            }
        }
        let ranking = GeneRanking::new(&genes, &metrics).unwrap();
        let data = Enrichment::from_index(&index, ranking, &Exponent::new(1.0).unwrap());
        assert_eq!(
            data.genes,
            ["1", "0", "2", "2"].map(String::from).each_ref()
        );
        let hits: Vec<_> = data.walks().map(|walk| walk.hits()).collect();
        assert_eq!(hits, [vec![2, 3], vec![0, 2, 3], vec![], vec![]]);
    }

    #[test]
    fn from_index_matches_positions_in_each_current_ranking() {
        let genes = ["0", "1", "2"].map(String::from);
        let mut index = GeneSetIndex::new(&genes);
        index.project([String::from("0")]);
        let first = Enrichment::from_index(
            &index,
            GeneRanking::new(&genes, &[f64::NAN, 2.0, 1.0]).unwrap(),
            &Exponent::new(1.0).unwrap(),
        );
        assert!(first.hit_sets[0].is_empty());

        let second = Enrichment::from_index(
            &index,
            GeneRanking::new(&genes, &[3.0, 2.0, 1.0]).unwrap(),
            &Exponent::new(1.0).unwrap(),
        );
        assert_eq!(second.hit_sets[0], [0]);
    }

    #[test]
    fn from_index_preserves_the_prepared_ranking_order() {
        let genes = ["0", "1", "2", "3", "4", "5"].map(String::from);
        let metrics = [-0.0, 0.0, 2.0, 2.0, f64::INFINITY, f64::NEG_INFINITY];
        let mut index = GeneSetIndex::new(&genes);
        index.project(["0", "2"].map(String::from));
        let ranking = GeneRanking::new(&genes, &metrics).unwrap();
        let data = Enrichment::from_index(&index, ranking, &Exponent::new(1.0).unwrap());
        assert_eq!(
            data.genes,
            ["4", "2", "3", "0", "1", "5"].map(String::from).each_ref()
        );
        assert_eq!(data.walks().next().unwrap().hits(), [1, 3]);
    }

    #[test]
    fn empty_source_genes_keep_every_indexed_set() {
        let sets = [vec![], vec![String::from("0")]];
        let genes: [String; 0] = [];
        let mut index = GeneSetIndex::new(&genes);
        for set in &sets {
            index.project(set);
        }
        let ranking = GeneRanking::new(&genes, &[]).unwrap();
        let data = Enrichment::from_index(&index, ranking, &Exponent::new(1.0).unwrap());
        assert_eq!(data.walks().len(), 2);
        assert!(data.walks().all(|walk| walk.hits().is_empty()));
    }

    #[test]
    fn equal_rankings_use_the_sets_of_their_own_source_indices() {
        let genes = ["0", "1", "2"].map(String::from);
        let metrics = [3.0, 2.0, 1.0];
        let mut first = GeneSetIndex::new(&genes);
        first.project([String::from("0")]);
        let mut second = GeneSetIndex::new(&genes);
        second.project([String::from("2")]);
        let first = Enrichment::from_index(
            &first,
            GeneRanking::new(&genes, &metrics).unwrap(),
            &Exponent::new(1.0).unwrap(),
        );
        let second = Enrichment::from_index(
            &second,
            GeneRanking::new(&genes, &metrics).unwrap(),
            &Exponent::new(1.0).unwrap(),
        );
        assert_eq!(first.walks().next().unwrap().hits(), [0]);
        assert_eq!(second.walks().next().unwrap().hits(), [2]);
    }
}
