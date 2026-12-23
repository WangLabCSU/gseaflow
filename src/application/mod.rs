//! Application layer: use-case orchestration, request configurations, and report DTOs.

use std::borrow::Borrow;
use std::hash::Hash;
use std::num::NonZeroUsize;

use ndarray::ArrayView2;

mod config;
mod report;

pub use self::config::{PhenotypeBinaryConfig, PhenotypeContinuousConfig, PrerankedConfig};
pub use self::report::{Diagnostic, GseaReport};

use self::config::PhenotypeConfig;
use crate::Error;
use crate::domain::enrichment::{Enrichment, Exponent};
use crate::domain::geneset::GeneSet;
use crate::domain::phenotype::{
    Cosine, Euclidean, IndexedStudy, Log2Ratio, Manhattan, MeanDifference, Measure, MetricBinary,
    MetricContinuous, Pearson, PhenotypeStudy, Ratio, SignalToNoise, Spearman, TTest, WelchT,
};
use crate::domain::ranking::GeneRanking;
use crate::domain::stats::{
    GenePermutation, GenePermuting, GseaProfile, Permutation, PhenotypePermuting,
};

pub(super) fn preranked_impl<G, M, S>(
    genes: &[G],
    metrics: &[f64],
    genesets: impl IntoIterator<Item = S> + Send,
    config: &PrerankedConfig,
) -> Result<GseaReport, Error>
where
    G: Eq + Hash + Sync,
    M: Borrow<G> + Eq + Hash + Sync,
    S: AsRef<GeneSet<M>>,
{
    rayon_install(config.threads(), || {
        let ranking = GeneRanking::new(genes, metrics)?;
        Ok(preranked(
            ranking,
            genesets,
            config.exponent(),
            config.permutation(),
            config.iterations(),
            config.seed(),
            config.correction(),
        ))
    })?
}

fn preranked<G, M, S>(
    ranking: GeneRanking<&G>,
    genesets: impl IntoIterator<Item = S>,
    exponent: &Exponent,
    permutation: &GenePermutation,
    iterations: NonZeroUsize,
    seed: u64,
    correction: bool,
) -> GseaReport
where
    G: Eq + Hash + Sync,
    M: Borrow<G> + Eq + Hash + Sync,
    S: AsRef<GeneSet<M>>,
{
    let diagnostic = Diagnostic::new(ranking.tied_pairs());
    let mut enrichment = Enrichment::new(ranking, exponent);
    let sets = genesets.into_iter();
    let mut geneset_ids = Vec::with_capacity(sets.size_hint().0);
    for geneset in sets {
        let geneset = geneset.as_ref();
        enrichment.project_par(geneset);
        geneset_ids.push(geneset.id().to_owned());
    }
    let source = GenePermuting::new(enrichment);
    let profiles = if correction {
        source.run_across(permutation, iterations, seed)
    } else {
        source.run(permutation, iterations, seed)
    };
    finish(geneset_ids, diagnostic, profiles)
}

pub(super) fn phenotype_binary_impl<G, M, S>(
    genes: &[G],
    labels: &[bool],
    array: ArrayView2<'_, f64>,
    genesets: impl IntoIterator<Item = S> + Send,
    config: &PhenotypeBinaryConfig,
) -> Result<GseaReport, Error>
where
    G: Eq + Hash + Sync,
    M: Borrow<G> + Eq + Hash + Sync,
    S: AsRef<GeneSet<M>>,
{
    rayon_install(config.threads(), || {
        let study = PhenotypeStudy::new(genes, labels, array)?;
        Ok(match config.measure() {
            MetricBinary::MeanDifference => {
                phenotype_with_measure(&study, genesets, config, &MeanDifference)
            }
            MetricBinary::WelchT => phenotype_with_measure(&study, genesets, config, &WelchT),
            MetricBinary::SignalToNoise => {
                phenotype_with_measure(&study, genesets, config, &SignalToNoise)
            }
            MetricBinary::TTest => phenotype_with_measure(&study, genesets, config, &TTest),
            MetricBinary::Ratio => phenotype_with_measure(&study, genesets, config, &Ratio),
            MetricBinary::Log2Ratio => phenotype_with_measure(&study, genesets, config, &Log2Ratio),
        })
    })?
}

pub(super) fn phenotype_continuous_impl<G, M, S>(
    genes: &[G],
    values: &[f64],
    array: ArrayView2<'_, f64>,
    genesets: impl IntoIterator<Item = S> + Send,
    config: &PhenotypeContinuousConfig,
) -> Result<GseaReport, Error>
where
    G: Eq + Hash + Sync,
    M: Borrow<G> + Eq + Hash + Sync,
    S: AsRef<GeneSet<M>>,
{
    rayon_install(config.threads(), || {
        let study = PhenotypeStudy::new(genes, values, array)?;
        Ok(match config.measure() {
            MetricContinuous::Pearson => phenotype_with_measure(&study, genesets, config, &Pearson),
            MetricContinuous::Spearman => {
                phenotype_with_measure(&study, genesets, config, &Spearman)
            }
            MetricContinuous::Cosine => phenotype_with_measure(&study, genesets, config, &Cosine),
            MetricContinuous::Euclidean => {
                phenotype_with_measure(&study, genesets, config, &Euclidean)
            }
            MetricContinuous::Manhattan => {
                phenotype_with_measure(&study, genesets, config, &Manhattan)
            }
        })
    })?
}

fn phenotype_with_measure<G, M, T, A, C, S>(
    study: &PhenotypeStudy<'_, '_, '_, G, T>,
    genesets: impl IntoIterator<Item = S>,
    config: &PhenotypeConfig<C>,
    measure: &A,
) -> GseaReport
where
    T: Clone + Sync,
    A: Measure<T> + Sync,
    G: Eq + Hash + Sync,
    M: Borrow<G> + Eq + Hash + Sync,
    S: AsRef<GeneSet<M>>,
{
    match config.permutation() {
        Permutation::Phenotype(permutation) => {
            let mut indexed = IndexedStudy::new(study);
            let geneset_ids = genesets
                .into_iter()
                .map(|geneset| {
                    let geneset = geneset.as_ref();
                    indexed.project(geneset);
                    geneset.id().to_owned()
                })
                .collect();
            let source = PhenotypePermuting::new(&indexed, measure, config.exponent().clone());
            let diagnostic = Diagnostic::new(source.ranking().tied_pairs());
            let profiles = if config.correction() {
                source.run_across(permutation, config.iterations(), config.seed())
            } else {
                source.run(permutation, config.iterations(), config.seed())
            };
            finish(geneset_ids, diagnostic, profiles)
        }
        Permutation::Gene(permutation) => {
            let ranking = study.ranking(measure);
            preranked(
                ranking,
                genesets,
                config.exponent(),
                permutation,
                config.iterations(),
                config.seed(),
                config.correction(),
            )
        }
    }
}

fn rayon_install<T: Send>(threads: usize, task: impl FnOnce() -> T + Send) -> Result<T, Error> {
    let threads = if threads == 0 {
        std::thread::available_parallelism().map_or(1, usize::from)
    } else {
        threads
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    Ok(pool.install(task))
}

fn finish(genesets: Vec<String>, diagnostic: Diagnostic, profiles: Vec<GseaProfile>) -> GseaReport {
    GseaReport {
        profiles: genesets.into_iter().zip(profiles).collect(),
        diagnostic,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ndarray::array;
    use rayon::ThreadPoolBuilder;
    use rustc_hash::FxHashSet as HashSet;

    use super::*;
    use crate::GenePermutation;
    use crate::domain::phenotype::{AssayValues, MeanDifference};

    #[test]
    fn preranked_impl_consumes_sets_inside_the_configured_pool() {
        let genes = ["0", "1"].map(String::from);
        let sets = [GeneSet::new("top".into(), HashSet::from_iter([&genes[0]]))];
        let calls = AtomicUsize::new(0);
        let input = sets.iter().inspect(|_| {
            assert_eq!(rayon::current_num_threads(), 3);
            calls.fetch_add(1, Ordering::Relaxed);
        });
        let mut config = PrerankedConfig::new();
        config.set_threads(3);
        config.set_iterations(1).unwrap();
        let caller = ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        let report =
            caller.install(|| preranked_impl(&genes, &[2.0, 1.0], input, &config).unwrap());

        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(report.profiles[0].0, "top");
        assert_eq!(report.profiles[0].1.enrichment.es, 1.0);
    }

    #[test]
    fn rayon_install_runs_the_task_in_the_requested_pool() {
        let workers = rayon_install(3, rayon::current_num_threads).unwrap();

        assert_eq!(workers, 3);
    }

    #[test]
    fn fixed_analysis_keeps_projection_order_and_ranking_diagnostics_together() {
        let genes = ["0", "1", "2"].map(String::from);
        let metrics = [2.0, 2.0, 1.0];
        let sets = [
            GeneSet::new("last".into(), HashSet::from_iter([&genes[2]])),
            GeneSet::new("first".into(), HashSet::from_iter([&genes[0]])),
        ];
        let mut config = PrerankedConfig::new();
        config.set_permutation(GenePermutation::Redrawn);
        config.set_iterations(4).unwrap();
        config.set_seed(73);
        config.set_threads(1);
        let result = preranked_impl(&genes, &metrics, &sets, &config).unwrap();
        assert_eq!(result.diagnostic.tied_pairs, 1);
        assert_eq!(result.profiles.len(), 2);
        assert_eq!(result.profiles[0].0, "last");
        assert_eq!(result.profiles[0].1.hits, 1);
        assert_eq!(result.profiles[0].1.enrichment.es, -1.0);
        assert_eq!(result.profiles[1].0, "first");
        assert_eq!(result.profiles[1].1.hits, 1);
        assert_eq!(result.profiles[1].1.enrichment.es, 1.0);
    }

    #[test]
    fn label_analysis_computes_one_observed_ranking_and_one_per_round() {
        let calls = AtomicUsize::new(0);
        let genes = ["0", "1", "2"].map(String::from);
        let values = array![[0.0, 2.0], [0.0, 2.0], [0.0, -1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let sets = [GeneSet::new("up".into(), HashSet::from_iter([&genes[0]]))];
        let mut config = PhenotypeBinaryConfig::new();
        config.set_iterations(4).unwrap();
        config.set_seed(73);
        config.set_threads(4);
        let result = phenotype_with_measure(&study, &sets, &config, &CountedMeasure(&calls));
        assert_eq!(calls.load(Ordering::Relaxed), 15);
        assert_eq!(result.diagnostic.tied_pairs, 1);
        assert_eq!(result.profiles[0].1.enrichment.es, 1.0);
    }

    struct CountedMeasure<'calls>(&'calls AtomicUsize);

    impl Measure<bool> for CountedMeasure<'_> {
        fn estimate(&self, values: &AssayValues<'_, '_, bool>) -> f64 {
            self.0.fetch_add(1, Ordering::Relaxed);
            MeanDifference.estimate(values)
        }
    }
}
