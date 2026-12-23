use std::hash::Hash;
use std::num::NonZeroUsize;

use super::infer::{AcrossSet, Infer, PerSet};
use super::{GseaProfile, PhenotypePermutation};
use crate::domain::enrichment::{Enrichment, Exponent};
use crate::domain::phenotype::{IndexedRanking, IndexedStudy, Measure};

/// Computes observed profiles and statistics using phenotype permutations.
#[derive(Debug)]
pub struct PhenotypePermuting<'indexed, 'study, 'genes, 'values, 'array, 'measure, G, M, T> {
    ranking: IndexedRanking<'indexed, 'study, 'genes, 'values, 'array, G, T>,
    measure: &'measure M,
    exponent: Exponent,
}

impl<'indexed, 'study, 'genes, 'values, 'array, 'measure, G: Eq + Hash, M: Measure<T>, T>
    PhenotypePermuting<'indexed, 'study, 'genes, 'values, 'array, 'measure, G, M, T>
{
    /// Computes the observed ranking with `measure` for the study's projected gene sets.
    /// Subsequent phenotype permutations use the same study, measure, and exponent.
    pub fn new(
        study: &'indexed IndexedStudy<'study, 'genes, 'values, 'array, G, T>,
        measure: &'measure M,
        exponent: Exponent,
    ) -> Self {
        Self {
            ranking: study.ranking(measure),
            measure,
            exponent,
        }
    }

    /// Borrows the observed ranking.
    pub fn ranking(&self) -> &IndexedRanking<'indexed, 'study, 'genes, 'values, 'array, G, T> {
        &self.ranking
    }

    /// Consumes the test and returns matched counts, observed profiles, and NES/P
    /// in projection order.
    /// Uses `permutation` to generate `iterations` rounds of null scores.
    /// FDR and FWER are NaN. Reuses the prepared observation and computes one
    /// ranking per permutation.
    /// Rounds use the current Rayon pool; the source phenotypes remain unchanged.
    /// Reproducibility requires a deterministic measure.
    pub fn run(
        self,
        permutation: &PhenotypePermutation,
        iterations: NonZeroUsize,
        seed: u64,
    ) -> Vec<GseaProfile>
    where
        G: Sync,
        M: Sync,
        T: Clone + Sync,
    {
        self.run_with(PerSet, permutation, iterations, seed)
    }

    /// Consumes the test and returns matched counts, observed profiles, and
    /// NES/P/FDR/FWER in projection order.
    /// Uses `permutation` to generate `iterations` rounds of null scores.
    /// Reuses the prepared observation and computes one ranking per permutation.
    /// Rounds use the current Rayon pool; the source phenotypes remain unchanged.
    /// Reproducibility requires a deterministic measure.
    pub fn run_across(
        self,
        permutation: &PhenotypePermutation,
        iterations: NonZeroUsize,
        seed: u64,
    ) -> Vec<GseaProfile>
    where
        G: Sync,
        M: Sync,
        T: Clone + Sync,
    {
        self.run_with(AcrossSet, permutation, iterations, seed)
    }

    fn run_with<S>(
        self,
        infer: S,
        permutation: &PhenotypePermutation,
        iterations: NonZeroUsize,
        seed: u64,
    ) -> Vec<GseaProfile>
    where
        G: Sync,
        M: Sync,
        S: Infer,
        T: Clone + Sync,
    {
        let Self {
            ranking,
            measure,
            exponent,
        } = self;
        let study = ranking.study();
        let (index, ranking) = ranking.into_parts();
        let enrichment = Enrichment::from_index(index, ranking, &exponent);
        match permutation {
            PhenotypePermutation::Shuffle => {
                infer.infer(&enrichment, iterations, seed, |mut rng| {
                    let (index, ranking) = study.shuffle_ranking(measure, &mut rng).into_parts();
                    let (_, _, walks) =
                        Enrichment::from_index(index, ranking, &exponent).into_parts();
                    walks.into_iter().map(|walk| walk.score().0)
                })
            }
        }
    }
}

impl<G, M, T> Clone for PhenotypePermuting<'_, '_, '_, '_, '_, '_, G, M, T> {
    fn clone(&self) -> Self {
        Self {
            ranking: self.ranking.clone(),
            measure: self.measure,
            exponent: self.exponent.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ndarray::array;
    use rustc_hash::FxHashSet as HashSet;

    use super::*;
    use crate::domain::geneset::GeneSet;
    use crate::domain::phenotype::{AssayValues, MeanDifference, PhenotypeStudy};
    use crate::domain::stats::Stats;

    #[test]
    fn new_caches_the_observed_ranking_for_repeated_access() {
        let calls = AtomicUsize::new(0);
        let genes = ["A", "B", "C"];
        let values = array![[0.0, 1.0], [0.0, 3.0], [0.0, 2.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let indexed = IndexedStudy::new(&study);
        let measure = CountedMeasure(&calls);

        let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(1.0).unwrap());
        let ranking = source.ranking();

        assert_eq!(ranking.genes(), [&"B", &"C", &"A"]);
        assert_eq!(ranking.metrics(), [3.0, 2.0, 1.0]);
        assert!(std::ptr::eq(source.ranking(), ranking));
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn run_uses_the_same_measure_for_observed_and_null_rankings() {
        struct SignedDifference(f64);

        impl Measure<bool> for SignedDifference {
            fn estimate(&self, values: &AssayValues<'_, '_, bool>) -> f64 {
                self.0 * MeanDifference.estimate(values)
            }
        }

        let genes = ["A", "B", "C"];
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new("ends".into(), HashSet::from_iter(["A", "C"])));

        // The seed retains the labels, so the same measure must give NES = +/-1.
        for (sign, expected_es) in [(1.0, 16.0 / 17.0), (-1.0, -16.0 / 17.0)] {
            let measure = SignedDifference(sign);
            let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(2.0).unwrap());

            let profiles = source.run(
                &PhenotypePermutation::Shuffle,
                NonZeroUsize::new(1).unwrap(),
                17,
            );

            assert_eq!(profiles.len(), 1);
            assert_eq!(profiles[0].enrichment.es, expected_es);
            assert_eq!(profiles[0].statistics.nes, sign);
        }
    }

    #[test]
    fn run_reuses_the_observation_and_computes_one_ranking_per_round() {
        let calls = AtomicUsize::new(0);
        let genes = ["A", "B", "C"];
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new("ends".into(), HashSet::from_iter(["A", "C"])));
        let measure = CountedMeasure(&calls);
        let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(2.0).unwrap());

        let profiles = source.run(
            &PhenotypePermutation::Shuffle,
            NonZeroUsize::new(1).unwrap(),
            17,
        );

        // Three genes are measured once for the observation and once for the draw.
        assert_eq!(calls.load(Ordering::Relaxed), 6);
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].enrichment.es, 16.0 / 17.0);
        assert_eq!(profiles[0].statistics.nes, 1.0);
        assert_eq!(profiles[0].statistics.p_value, 1.0);
        assert!(profiles[0].statistics.fdr.is_nan());
        assert!(profiles[0].statistics.fwer.is_nan());
    }

    #[test]
    fn run_across_uses_the_prepared_exponent_for_observed_and_null_scores() {
        let genes = ["A", "B", "C"];
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new("ends".into(), HashSet::from_iter(["A", "C"])));
        let source =
            PhenotypePermuting::new(&indexed, &MeanDifference, Exponent::new(2.0).unwrap());

        let profiles = source.run_across(
            &PhenotypePermutation::Shuffle,
            NonZeroUsize::new(1).unwrap(),
            17,
        );

        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].enrichment.es, 16.0 / 17.0);
        assert_eq!(
            profiles[0].statistics,
            Stats {
                nes: 1.0,
                p_value: 1.0,
                fdr: 1.0,
                fwer: 1.0,
            }
        );
    }

    #[test]
    fn clone_reuses_the_cached_observed_metrics() {
        let calls = AtomicUsize::new(0);
        let genes = ["A", "B", "C"];
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let indexed = IndexedStudy::new(&study);
        let measure = CountedMeasure(&calls);
        let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(1.0).unwrap());

        let cloned = source.clone();

        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!(cloned.ranking().metrics(), [4.0, 2.0, 1.0]);
        assert!(std::ptr::eq(cloned.measure, &measure));
    }

    struct CountedMeasure<'calls>(&'calls AtomicUsize);

    impl Measure<bool> for CountedMeasure<'_> {
        fn estimate(&self, values: &AssayValues<'_, '_, bool>) -> f64 {
            self.0.fetch_add(1, Ordering::Relaxed);
            MeanDifference.estimate(values)
        }
    }
}
