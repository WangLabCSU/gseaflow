use std::hash::Hash;
use std::num::NonZeroUsize;

use super::GseaProfile;
use super::infer::{AcrossSet, Infer, PerSet};
use crate::core::enrichment::{
    Enrichment, Exponent, IndexedRanking, IndexedStudy, Measure, PhenotypePermutation,
};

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
        let enrichment = Enrichment::from_index(ranking, &exponent);
        match permutation {
            PhenotypePermutation::Shuffle => {
                infer.infer(&enrichment, iterations, seed, |mut rng| {
                    let ranking = study.shuffle_ranking(measure, &mut rng);
                    let (_, _, walks) = Enrichment::from_index(ranking, &exponent).into_parts();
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
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ndarray::array;

    use super::*;
    use crate::core::enrichment::AssayValues;
    use crate::core::enrichment::{GeneSet, MeanDifference, PhenotypeStudy};
    use crate::core::stats::Stats;

    #[test]
    fn new_computes_the_observed_ranking_once_with_the_borrowed_measure() {
        let calls = Cell::new(0);
        let genes = ["0", "1", "2"].map(String::from);
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let measure = CountedMeasure(&calls);
        let indexed = IndexedStudy::new(&study);

        let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(2.0).unwrap());

        assert!(std::ptr::eq(source.ranking.study(), &indexed));
        assert!(std::ptr::eq(source.measure, &measure));
        assert_eq!(calls.get(), 3);
        assert_eq!(
            source.ranking.genes(),
            ["0", "1", "2"].map(String::from).each_ref()
        );
        assert_eq!(source.ranking.metrics(), [4.0, 2.0, 1.0]);
    }

    #[test]
    fn ranking_borrows_the_observed_metrics_without_recalculation() {
        let calls = Cell::new(0);
        let genes = ["0", "1", "2", "3"].map(String::from);
        let values = array![[0.0, 3.0], [0.0, -3.0], [0.0, 3.0], [0.0, f64::NAN]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let measure = CountedMeasure(&calls);
        let indexed = IndexedStudy::new(&study);
        let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(2.0).unwrap());

        let ranking = source.ranking();

        assert!(std::ptr::eq(ranking, &source.ranking));
        assert!(std::ptr::eq(source.ranking(), ranking));
        assert_eq!(
            ranking.genes(),
            ["0", "2", "1"].map(String::from).each_ref()
        );
        assert_eq!(ranking.metrics(), [3.0, 3.0, -3.0]);
        assert_eq!(calls.get(), 4);
    }

    #[test]
    fn run_uses_the_same_measure_for_observed_and_null_rankings() {
        struct SignedDifference(f64);

        impl Measure<bool> for SignedDifference {
            fn estimate(&self, values: &AssayValues<'_, '_, bool>) -> f64 {
                self.0 * MeanDifference.estimate(values)
            }
        }

        let genes = ["0", "1", "2"].map(String::from);
        let labels = [false, true];
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &labels, values.view()).unwrap();
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new(
            "ends".into(),
            (["0", "2"].map(String::from)).into_iter().collect(),
        ));

        // The same algorithm type can have different parameters. Both stages
        // must use the selected instance; this seed retains the observed labels.
        for (sign, expected_es, expected_nes) in
            [(1.0, 16.0 / 17.0, 1.0), (-1.0, -16.0 / 17.0, -1.0)]
        {
            let measure = SignedDifference(sign);
            let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(2.0).unwrap());

            let profiles = source.run(
                &PhenotypePermutation::Shuffle,
                NonZeroUsize::new(1).unwrap(),
                17,
            );

            assert_eq!(profiles.len(), 1);
            assert_eq!(profiles[0].enrichment.es, expected_es);
            assert_eq!(profiles[0].statistics.nes, expected_nes);
            assert_eq!(profiles[0].statistics.p_value, 1.0);
        }
        assert_eq!(labels, [false, true]);
    }

    struct CountedMeasure<'calls>(&'calls Cell<usize>);

    impl Measure<bool> for CountedMeasure<'_> {
        fn estimate(&self, values: &AssayValues<'_, '_, bool>) -> f64 {
            self.0.set(self.0.get() + 1);
            MeanDifference.estimate(values)
        }
    }

    #[test]
    fn per_set_run_returns_profiles_and_statistics_from_one_observed_ranking() {
        let calls = AtomicUsize::new(0);
        let genes = ["0", "1", "2"].map(String::from);
        let labels = [false, true];
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &labels, values.view()).unwrap();
        let measure = CountedParallelMeasure(&calls);
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new(
            "ends".into(),
            ([genes[0].clone(), genes[2].clone()]).into_iter().collect(),
        ));
        indexed.project(&GeneSet::new(
            "empty".into(),
            (std::iter::empty::<String>()).collect(),
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(2.0).unwrap());
        let profiles = source.run(
            &PhenotypePermutation::Shuffle,
            NonZeroUsize::new(1).unwrap(),
            17,
        );
        assert_eq!(calls.load(Ordering::Relaxed), 6);
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].hits, 2);
        assert_eq!(profiles[0].enrichment.es, 16.0 / 17.0);
        assert_eq!(profiles[0].enrichment.peak, 0);
        assert_eq!(profiles[0].enrichment.running.len(), 3);
        assert_eq!(profiles[0].statistics.nes, 1.0);
        assert_eq!(profiles[0].statistics.p_value, 1.0);
        assert!(profiles[0].statistics.fdr.is_nan());
        assert!(profiles[0].statistics.fwer.is_nan());
        assert_eq!(profiles[1].hits, 0);
        assert!(profiles[1].enrichment.es.is_nan());
        assert!(profiles[1].enrichment.running.is_empty());
        assert!(profiles[1].statistics.nes.is_nan());
        assert!(profiles[1].statistics.p_value.is_nan());
        assert_eq!(labels, [false, true]);
    }

    #[test]
    fn across_sets_run_uses_the_same_observation_for_profiles_and_all_statistics() {
        let calls = AtomicUsize::new(0);
        let genes = ["0", "1", "2"].map(String::from);
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let measure = CountedParallelMeasure(&calls);
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new(
            "ends".into(),
            ([genes[0].clone(), genes[2].clone()]).into_iter().collect(),
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(2.0).unwrap());
        let profiles = source.run_across(
            &PhenotypePermutation::Shuffle,
            NonZeroUsize::new(1).unwrap(),
            17,
        );
        assert_eq!(calls.load(Ordering::Relaxed), 6);
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].hits, 2);
        assert_eq!(profiles[0].enrichment.es, 16.0 / 17.0);
        assert_eq!(profiles[0].enrichment.peak, 0);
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
    fn run_uses_the_prepared_exponent_for_observed_and_null_scores() {
        let genes = ["0", "1", "2"].map(String::from);
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new(
            "ends".into(),
            ([genes[0].clone(), genes[2].clone()]).into_iter().collect(),
        ));

        for (exponent, expected_es) in [(1.0, 4.0 / 5.0), (2.0, 16.0 / 17.0), (1.0, 4.0 / 5.0)] {
            let source = PhenotypePermuting::new(
                &indexed,
                &MeanDifference,
                Exponent::new(exponent).unwrap(),
            );
            let profiles = source.run(
                &PhenotypePermutation::Shuffle,
                NonZeroUsize::new(1).unwrap(),
                17,
            );
            assert_eq!(profiles.len(), 1);
            assert_eq!(profiles[0].enrichment.es, expected_es);
            // This seed retains the observed labels, so matching weights give NES = 1.
            assert_eq!(profiles[0].statistics.nes, 1.0);
            assert_eq!(profiles[0].statistics.p_value, 1.0);
            assert!(profiles[0].statistics.fdr.is_nan());
            assert!(profiles[0].statistics.fwer.is_nan());
        }
    }

    #[test]
    fn run_across_uses_the_prepared_exponent_for_observed_and_null_scores() {
        let genes = ["0", "1", "2"].map(String::from);
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new(
            "ends".into(),
            ([genes[0].clone(), genes[2].clone()]).into_iter().collect(),
        ));

        for (exponent, expected_es) in [(1.0, 4.0 / 5.0), (2.0, 16.0 / 17.0)] {
            let source = PhenotypePermuting::new(
                &indexed,
                &MeanDifference,
                Exponent::new(exponent).unwrap(),
            );
            let profiles = source.run_across(
                &PhenotypePermutation::Shuffle,
                NonZeroUsize::new(1).unwrap(),
                17,
            );
            assert_eq!(profiles.len(), 1);
            assert_eq!(profiles[0].enrichment.es, expected_es);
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
    }

    #[test]
    fn an_explicit_clone_reuses_observed_metrics_for_another_run() {
        let calls = AtomicUsize::new(0);
        let genes = ["0", "1", "2"].map(String::from);
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let measure = CountedParallelMeasure(&calls);
        let mut indexed = IndexedStudy::new(&study);
        indexed.project(&GeneSet::new(
            "ends".into(),
            ([genes[0].clone(), genes[2].clone()]).into_iter().collect(),
        ));
        let source = PhenotypePermuting::new(&indexed, &measure, Exponent::new(2.0).unwrap());
        assert_eq!(calls.load(Ordering::Relaxed), 3);

        let nominal = source.clone().run(
            &PhenotypePermutation::Shuffle,
            NonZeroUsize::new(1).unwrap(),
            17,
        );
        assert_eq!(calls.load(Ordering::Relaxed), 6);
        assert_eq!(nominal[0].enrichment.es, 16.0 / 17.0);
        let across = source.run_across(
            &PhenotypePermutation::Shuffle,
            NonZeroUsize::new(1).unwrap(),
            17,
        );
        assert_eq!(calls.load(Ordering::Relaxed), 9);
        assert_eq!(across[0].enrichment.es, 16.0 / 17.0);
    }

    struct CountedParallelMeasure<'calls>(&'calls AtomicUsize);

    impl Measure<bool> for CountedParallelMeasure<'_> {
        fn estimate(&self, values: &AssayValues<'_, '_, bool>) -> f64 {
            self.0.fetch_add(1, Ordering::Relaxed);
            MeanDifference.estimate(values)
        }
    }
}
