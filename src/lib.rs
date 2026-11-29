//! Gene set enrichment analysis (GSEA)
//!
//! Choose an analysis according to the available inputs.
//!
//! - [`preranked`] ranks supplied per-gene metric values.
//! - [`phenotype_binary`] calculates metrics by comparing two phenotype groups.
//! - [`phenotype_continuous`] calculates metrics against continuous phenotype values.
//!
//! Each analysis returns a [`GseaReport`] containing gene set scores, running
//! enrichment curves, permutation statistics, and diagnostics of the observed ranking.
//!
//! # Gene identifiers and gene sets
//!
//! The functions borrow your genes and measurement arrays. Passing `&genesets`
//! lets you reuse the gene sets too; passing `genesets` transfers ownership. You
//! can also pass an iterator, such as `genesets.iter().filter(...)`. The report
//! owns its results and can outlive all of these inputs.
//!
//! [`GeneSet::new`] takes a label and a [`HashSet`](std::collections::HashSet) of members. Identifiers can be
//! strings, integers or your own types. For genes of type `G`, use members that
//! implement `Borrow<G>`; both types need `Eq + Hash + Sync`. For example, `String`
//! genes work with `String`, `&String` and `Box<String>` members, even when they
//! come from separate storage. Matching uses their values.
//!
//! NaN metrics are left out of the ranking. Infinities and repeated identifiers
//! are kept, and equal metrics keep their input order. A hit is a ranked entry
//! whose gene belongs to the gene set. For example, `[A, A, B]` gives two hits for `{A}`.
//!
//! For binary phenotypes, each gene's group statistics skip NaN measurements.
//! Continuous metrics keep all samples; a NaN metric removes that gene from the
//! ranking. The selected metric is used for both the observed and shuffled
//! phenotypes. See the API docs for each metric's formula and missing-value rules.
//!
//! # Permutation method
//!
//! Gene permutations keep the ranking metrics fixed and randomly change which
//! genes occupy its positions. Phenotype permutations shuffle the sample labels
//! or values, then calculate a new ranking.
//!
//! | Method                            | What happens in each round                                       |
//! | --------------------------------- | ---------------------------------------------------------------- |
//! | [`GenePermutation::Prefix`]       | Uses the first `k` genes in a shared random order for `k` hits.  |
//! | [`GenePermutation::Shuffle`]      | Shares one gene-order permutation across all gene sets.          |
//! | [`GenePermutation::Redrawn`]      | Draws a new sample of positions independently for each gene set. |
//! | [`PhenotypePermutation::Shuffle`] | Shuffles phenotypes among samples and recalculates the metrics.  |
//!
//! [`GenePermutation::Prefix`] uses the shared-prefix sampling scheme from
//! FGSEA-simple. Its documentation links to the paper describing that method.
//!
//! Preranked GSEA defaults to gene `Shuffle`; phenotype GSEA defaults to
//! phenotype `Shuffle`. Use `config.set_permutation(...)` to choose another method.
//! Phenotype configurations also accept any of the gene permutation methods.
//!
//! The three gene methods preserve each gene set's hit count and give it the same
//! sampling distribution. The methods differ in how gene sets share a draw. `Prefix`
//! gives gene sets with the same hit count the same score, while `Shuffle` preserves their
//! intersections. This choice can affect FDR and FWER. Switching a phenotype
//! analysis to gene permutations also changes the null hypothesis, because the
//! observed ranking then stays fixed.
//!
//! With the same inputs, seed and dependency versions, results stay the same when
//! you change the thread count. Keep gene sets in the same order as well, because
//! their order can affect the statistical results.
//!
//! # Configuration
//!
//! Use [`PrerankedConfig`], [`PhenotypeBinaryConfig`] or
//! [`PhenotypeContinuousConfig`] according to your input. You can keep it and
//! change settings between calls.
//!
//! | Setting            | Default   | Customize                                      |
//! | ------------------ | --------- | ---------------------------------------------- |
//! | Random seed        | 0         | `set_seed(seed)`                               |
//! | Weight exponent    | 1         | `set_exponent(Exponent::new(p)?)`              |
//! | Permutation rounds | 1,000     | `set_iterations(n)?`                           |
//! | Threads            | Automatic | `set_threads(n)`                               |
//! | GSEA FDR and FWER  | Enabled   | `correction_enable()` / `correction_disable()` |
//!
//! The exponent must be finite and positive. The number of rounds must be greater
//! than zero; `set_iterations(0)` returns an error and leaves the previous setting
//! unchanged. For threads, zero uses the available parallelism and one uses a
//! single thread.
//!
//! For example, this configuration uses 10,000 rounds and computes NES and nominal
//! P without FDR or FWER.
//!
//! ```
//! use gseaflow::{Exponent, GenePermutation, PrerankedConfig};
//!
//! let mut config = PrerankedConfig::new();
//! config.set_seed(42);
//! config.set_iterations(10_000)?;
//! config.set_exponent(Exponent::new(1.5)?);
//! config.set_permutation(GenePermutation::Shuffle);
//! config.correction_disable();
//! # Ok::<(), gseaflow::Error>(())
//! ```
//!
//! # Examples
//!
//! ## Preranked GSEA
//!
//! Use [`preranked`] when you already have a metric for each gene. Supply genes
//! and metrics in matching order; the metrics do not need to be sorted.
//!
//! ```
//! use std::collections::HashSet;
//!
//! use gseaflow::{preranked, GeneSet, PrerankedConfig};
//!
//! let genes = ["TP53", "BRCA1", "EGFR", "MYC", "KRAS", "PTEN"];
//! let metrics = [3.0, 2.0, 1.0, -1.0, -2.0, -3.0];
//! let genesets = [GeneSet::new("top".into(), HashSet::from(["TP53", "BRCA1"]))];
//! let mut config = PrerankedConfig::new();
//! config.set_seed(42);
//! config.set_threads(2);
//! let result = preranked(&genes, &metrics, &genesets, &config)?;
//! assert_eq!(result.profiles[0].1.hits, 2);
//! # Ok::<(), gseaflow::Error>(())
//! ```
//!
//! ## Binary phenotype GSEA
//!
//! Use [`phenotype_binary`] to compare two groups. Each matrix row contains one
//! gene's measurements; `labels` assigns each column to the `false` or `true`
//! group. Here, Welch's t statistic ranks genes by their group difference.
//!
//! ```
//! use std::collections::HashSet;
//!
//! use gseaflow::{phenotype_binary, GeneSet, MetricBinary, PhenotypeBinaryConfig};
//! use ndarray::array;
//!
//! let genes = ["TP53", "BRCA1", "EGFR"];
//! let labels = [false, false, true, true];
//! let array = array![
//!     [1.0, 2.0, 5.0, 6.0],
//!     [2.0, 3.0, 6.0, 7.0],
//!     [7.0, 8.0, 2.0, 3.0],
//! ];
//! let genesets = [GeneSet::new("up".into(), HashSet::from(["TP53", "BRCA1"]))];
//! let mut config = PhenotypeBinaryConfig::new();
//! config.set_measure(MetricBinary::WelchT);
//! config.set_seed(42);
//! config.set_threads(2);
//! let report = phenotype_binary(&genes, &labels, array.view(), &genesets, &config)?;
//! assert_eq!(report.profiles[0].1.enrichment.es, 1.0);
//! # Ok::<(), gseaflow::Error>(())
//! ```
//!
//! ## Continuous phenotype GSEA
//!
//! Use [`phenotype_continuous`] when each sample has a numerical phenotype.
//! Each entry in `values` corresponds to a matrix column. This example uses
//! Spearman correlation to rank genes by association with those values.
//!
//! ```
//! use std::collections::HashSet;
//!
//! use gseaflow::{phenotype_continuous, GeneSet, MetricContinuous, PhenotypeContinuousConfig};
//! use ndarray::array;
//!
//! let genes = ["TP53", "BRCA1", "EGFR"];
//! let values = [0.1, 0.2, 0.3];
//! let array = array![[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [1.0, 3.0, 2.0]];
//! let genesets = [GeneSet::new("associated".into(), HashSet::from(["TP53"]))];
//! let mut config = PhenotypeContinuousConfig::new();
//! config.set_measure(MetricContinuous::Spearman);
//! config.set_seed(42);
//! config.set_threads(2);
//! let report = phenotype_continuous(&genes, &values, array.view(), &genesets, &config)?;
//! assert_eq!(report.profiles[0].1.enrichment.es, 1.0);
//! # Ok::<(), gseaflow::Error>(())
//! ```

use std::borrow::Borrow;
use std::hash::Hash;

use ndarray::ArrayView2;

mod config;
mod core;
mod error;
mod impls;
mod report;

pub use self::config::{
    MetricBinary, MetricContinuous, PhenotypeBinaryConfig, PhenotypeContinuousConfig,
    PrerankedConfig,
};
pub use self::core::enrichment::{
    EnrichmentProfile, Exponent, GenePermutation, GeneSet, Permutation, PhenotypePermutation,
};
pub use self::core::stats::{GseaProfile, Stats};
pub use self::error::Error;
pub use self::report::{Diagnostic, GseaReport};

/// Performs GSEA using supplied per-gene metric values.
///
/// `genes[i]` corresponds to `metrics[i]`; the inputs need not be sorted.
/// NaN metrics are omitted, and the remaining entries are ranked in descending
/// order.
///
/// `config` selects the weighting exponent, gene permutation method, and
/// statistical options. Returns one profile per input gene set, in input order,
/// together with diagnostics of the ranking. See [`EnrichmentProfile`] and
/// [`Stats`] for unavailable-result conventions.
///
/// # Errors
///
/// Returns an error if `genes` and `metrics` differ in length or workers cannot
/// be created.
///
/// # Examples
///
/// Gene sets can own members independently of the input genes:
///
/// ```
/// use std::collections::HashSet;
///
/// use gseaflow::{preranked, GeneSet, PrerankedConfig};
///
/// let genes = ["TP53", "BRCA1", "EGFR"].map(String::from);
/// let genesets = [GeneSet::new("top".into(), HashSet::from([String::from("TP53")]))];
/// let mut config = PrerankedConfig::new();
/// config.set_iterations(16)?;
/// let report = preranked(&genes, &[3.0, 2.0, 1.0], &genesets, &config)?;
/// assert_eq!(report.profiles[0].1.hits, 1);
/// # Ok::<(), gseaflow::Error>(())
/// ```
pub fn preranked<G, M, S>(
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
    impls::preranked_impl(genes, metrics, genesets, config)
}

/// Performs GSEA by comparing two phenotype groups.
///
/// Rows of `array` correspond to `genes`; columns correspond to `labels`.
/// The labels assign each sample to the `false` or `true` group. Any ndarray
/// matrix layout is accepted.
///
/// `config` selects a [`MetricBinary`] and a [`Permutation`] method. Phenotype
/// permutations shuffle group labels and recalculate the metrics; gene
/// permutations use the observed metrics. NaN metrics are omitted from each
/// ranking, and equal metrics retain their input order.
///
/// Returns one profile per input gene set, in input order, and diagnostics of
/// the observed ranking. See [`EnrichmentProfile`] and [`Stats`] for
/// unavailable-result conventions.
///
/// # Errors
///
/// Returns an error if the matrix dimensions do not match the genes and
/// labels, or workers cannot be created.
///
/// # Examples
///
/// ```
/// use std::collections::HashSet;
///
/// use gseaflow::{phenotype_binary, PhenotypeBinaryConfig, GeneSet, MetricBinary};
/// use ndarray::array;
///
/// let array = array![[1.0, 3.0, 5.0, 7.0], [8.0, 10.0, 2.0, 4.0]];
/// let genes = ["0", "1"];
/// let labels = [false, false, true, true];
/// let mut config = PhenotypeBinaryConfig::new();
/// config.set_seed(42);
/// config.set_measure(MetricBinary::WelchT);
/// let genesets = [GeneSet::new("up".into(), HashSet::from(["0"]))];
/// let result = phenotype_binary(&genes, &labels, array.view(), &genesets, &config)?;
/// assert_eq!(result.profiles[0].0, "up");
/// # Ok::<(), gseaflow::Error>(())
/// ```
pub fn phenotype_binary<G, M, S>(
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
    impls::phenotype_binary_impl(genes, labels, array, genesets, config)
}

/// Performs GSEA using continuous phenotype values.
///
/// Rows of `array` correspond to `genes`; columns correspond to `values`.
/// `values` contains one phenotype value per sample. Any ndarray matrix layout
/// is accepted.
///
/// `config` selects a [`MetricContinuous`] and a [`Permutation`] method.
/// Phenotype permutations shuffle phenotype values and recalculate the metrics;
/// gene permutations use the observed metrics. NaN metrics are omitted from
/// each ranking, and equal metrics retain their input order.
///
/// Returns one profile per input gene set, in input order, and diagnostics of
/// the observed ranking. See [`EnrichmentProfile`] and [`Stats`] for
/// unavailable-result conventions.
///
/// # Errors
///
/// Returns an error if the matrix dimensions do not match the genes and
/// phenotype values, or workers cannot be created.
///
/// # Examples
///
/// ```
/// use std::collections::HashSet;
///
/// use gseaflow::{phenotype_continuous, PhenotypeContinuousConfig, GeneSet, MetricContinuous};
/// use ndarray::array;
///
/// let genes = ["0", "1"];
/// let array = array![[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]];
/// let values = [0.1, 0.2, 0.3];
/// let mut config = PhenotypeContinuousConfig::new();
/// config.set_measure(MetricContinuous::Spearman);
/// config.set_iterations(100)?;
/// let genesets = [GeneSet::new("up".into(), HashSet::from(["0"]))];
/// let report = phenotype_continuous(&genes, &values, array.view(), &genesets, &config)?;
/// assert_eq!(report.profiles[0].1.enrichment.es, 1.0);
/// # Ok::<(), gseaflow::Error>(())
/// ```
pub fn phenotype_continuous<G, M, S>(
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
    impls::phenotype_continuous_impl(genes, values, array, genesets, config)
}

#[cfg(test)]
mod tests {
    use std::borrow::Borrow;
    use std::collections::HashSet;

    use ndarray::{ArrayView2, array};

    use super::core::enrichment::AssayValues;
    use super::core::enrichment::{Enrichment, GeneRanking, Measure, PhenotypeStudy};
    use super::*;

    #[test]
    fn preranked_matches_borrowed_members_with_owned_genes() {
        let genes = ["A", "A", "B", "C"].map(String::from);
        let members = [String::from("A"), String::from("absent")];
        let genesets = [GeneSet::new(
            "top".into(),
            HashSet::from(members.each_ref()),
        )];
        let mut config = PrerankedConfig::new();
        config.set_iterations(8).unwrap();
        config.set_threads(2);

        let report = preranked(&genes, &[4.0, 3.0, 2.0, 1.0], &genesets, &config).unwrap();

        assert_eq!(report.profiles[0].0, "top");
        assert_eq!(report.profiles[0].1.hits, 2);
        assert_eq!(report.profiles[0].1.enrichment.es, 1.0);
        assert_eq!(genesets[0].len(), 2);
    }

    #[test]
    fn preranked_accepts_owned_sets_and_reuses_borrowed_inputs() {
        let genes = ["low", "missing", "first", "second"].map(String::from);
        let metrics = vec![1.0, f64::NAN, 3.0, 3.0];
        let mut config = PrerankedConfig::new();
        config.set_iterations(2).unwrap();
        config.set_threads(1);
        config.set_seed(42);

        for _ in 0..2 {
            let report = preranked(
                &genes,
                &metrics,
                [GeneSet::new("top".into(), HashSet::from([&genes[2]]))],
                &config,
            )
            .unwrap();

            assert_eq!(report.diagnostic.tied_pairs, 1);
            assert_eq!(report.profiles[0].1.enrichment.es, 1.0);
            assert_eq!(report.profiles[0].1.enrichment.running, [1.0, 0.5, 0.0]);
        }
        assert_eq!(metrics[0], 1.0);
        assert!(metrics[1].is_nan());
        assert_eq!(&metrics[2..], &[3.0, 3.0]);
        assert_eq!(config.seed(), 42);
    }

    #[test]
    fn preranked_statistics_follow_geneset_input_order() {
        let genes = ["0", "1", "2", "3"].map(String::from).to_vec();
        let genesets = [
            GeneSet::new("z".into(), HashSet::from([&genes[0]])),
            GeneSet::new("a".into(), HashSet::from([&genes[0], &genes[2]])),
            GeneSet::new("m".into(), HashSet::from([&genes[3]])),
        ];
        let mut config = PrerankedConfig::new();
        config.set_seed(17);
        config.set_iterations(1).unwrap();
        config.set_threads(4);
        config.set_permutation(GenePermutation::Redrawn);
        let actual = preranked(&genes, &[1.0; 4], &genesets, &config).unwrap();
        assert_eq!(
            actual
                .profiles
                .iter()
                .map(|(label, _)| label.as_str())
                .collect::<Vec<_>>(),
            ["z", "a", "m"]
        );
        // This seed gives null ES [-1, 0.5, -2/3] for observed ES [1, 0.5, -1].
        let first = &actual.profiles[0].1.statistics;
        assert!(first.nes.is_nan());
        assert_eq!(first.p_value, 1.0);
        assert!(first.fdr.is_nan());
        assert!(first.fwer.is_nan());
        assert_eq!(
            actual.profiles[1].1.statistics,
            Stats {
                nes: 1.0,
                p_value: 1.0,
                fdr: 1.0,
                fwer: 1.0
            }
        );
        assert_eq!(
            actual.profiles[2].1.statistics,
            Stats {
                nes: -1.5,
                p_value: 0.5,
                fdr: 0.0,
                fwer: 0.0
            }
        );
    }

    #[test]
    fn preranked_rejects_mismatched_gene_and_metric_lengths() {
        let mut config = PrerankedConfig::new();
        config.set_threads(1);
        let error = preranked(
            &[String::from("A")],
            &[2.0, 1.0],
            std::iter::empty::<GeneSet<&String>>(),
            &config,
        )
        .unwrap_err();

        assert_eq!(
            error.to_string(),
            "cannot match genes (1) to ranking metrics (2)"
        );
    }

    #[test]
    fn preranked_uses_the_final_configured_exponent() {
        let genes = ["A", "B", "C"];
        let genesets = [GeneSet::new("ends".into(), HashSet::from(["A", "C"]))];
        let mut config = PrerankedConfig::new();
        config.set_threads(1);
        config.set_iterations(8).unwrap();
        config.set_exponent(Exponent::new(1000.0).unwrap());
        config.set_exponent(Exponent::new(2.0).unwrap());

        let report = preranked(&genes, &[4.0, 2.0, 1.0], &genesets, &config).unwrap();

        assert_eq!(report.profiles[0].1.enrichment.es, 16.0 / 17.0);
        assert_eq!(report.profiles[0].1.enrichment.peak, 0);
    }

    #[test]
    fn preranked_retains_unavailable_sets_in_input_order() {
        let genes = ["top", "zero", "missing"];
        let genesets = [
            GeneSet::new("absent".into(), HashSet::from(["missing"])),
            GeneSet::new("full".into(), HashSet::from(["top", "zero"])),
            GeneSet::new("repeated".into(), HashSet::from(["zero"])),
            GeneSet::new("repeated".into(), HashSet::from(["top"])),
        ];
        let mut config = PrerankedConfig::new();
        config.set_threads(1);
        config.set_iterations(8).unwrap();

        let report = preranked(&genes, &[3.0, 0.0, f64::NAN], &genesets, &config).unwrap();

        assert_eq!(report.profiles.len(), 4);
        for ((name, profile), (expected_name, hits)) in report.profiles.iter().zip([
            ("absent", 0),
            ("full", 2),
            ("repeated", 1),
            ("repeated", 1),
        ]) {
            assert_eq!(name, expected_name);
            assert_eq!(profile.hits, hits);
        }
        for (_, profile) in &report.profiles[..3] {
            assert!(profile.enrichment.es.is_nan());
            assert_eq!(profile.enrichment.peak, 2);
            assert!(profile.enrichment.running.is_empty());
            assert!(profile.statistics.nes.is_nan());
            assert!(profile.statistics.p_value.is_nan());
        }
        assert_eq!(report.profiles[3].1.enrichment.es, 1.0);
        assert_eq!(report.profiles[3].1.enrichment.running, [1.0, 0.0]);
    }

    #[test]
    fn preranked_retains_sets_for_an_empty_ranking() {
        let genesets = [GeneSet::new("absent".into(), HashSet::from(["A"]))];
        let mut config = PrerankedConfig::new();
        config.set_threads(1);
        config.set_iterations(1).unwrap();

        let report = preranked(&[] as &[&str], &[], &genesets, &config).unwrap();

        assert_eq!(report.profiles.len(), 1);
        assert_eq!(report.profiles[0].0, "absent");
        assert_eq!(report.profiles[0].1.hits, 0);
        assert!(report.profiles[0].1.enrichment.es.is_nan());
        assert!(report.profiles[0].1.enrichment.running.is_empty());
    }

    #[test]
    fn preranked_reports_metric_ties_without_any_genesets() {
        let genes = ["A", "B", "C", "missing"];
        let mut config = PrerankedConfig::new();
        config.set_threads(1);
        config.set_exponent(Exponent::new(2.0).unwrap());

        let report = preranked(
            &genes,
            &[2.0, 2.0, -2.0, f64::NAN],
            std::iter::empty::<GeneSet<&str>>(),
            &config,
        )
        .unwrap();

        assert!(report.profiles.is_empty());
        // Squaring makes all weights equal, but only the two original +2 metrics tie.
        assert_eq!(report.diagnostic.tied_pairs, 1);
    }

    #[test]
    fn preranked_nan_metrics_do_not_change_the_retained_ranking_or_draws() {
        let genesets = [
            GeneSet::new("up".into(), HashSet::from(["A", "missing"])),
            GeneSet::new("down".into(), HashSet::from(["C"])),
        ];
        let mut config = PrerankedConfig::new();
        config.set_threads(1);
        config.set_iterations(32).unwrap();

        let clean = preranked(&["A", "B", "C"], &[3.0, 2.0, 1.0], &genesets, &config).unwrap();
        let with_nan = preranked(
            &["C", "missing", "A", "B"],
            &[1.0, f64::NAN, 3.0, 2.0],
            &genesets,
            &config,
        )
        .unwrap();

        assert_eq!(with_nan, clean);
        assert_eq!(with_nan.profiles[0].1.enrichment.running, [1.0, 0.5, 0.0]);
    }

    #[test]
    fn preranked_infinite_weights_match_equal_finite_weights() {
        let genes = ["A", "B", "C", "D"];
        let genesets = [
            GeneSet::new("top".into(), HashSet::from(["A", "B"])),
            GeneSet::new("bottom".into(), HashSet::from(["C", "D"])),
        ];
        let mut config = PrerankedConfig::new();
        config.set_threads(1);
        config.set_iterations(32).unwrap();
        for permutation in [
            GenePermutation::Prefix,
            GenePermutation::Shuffle,
            GenePermutation::Redrawn,
        ] {
            config.set_permutation(permutation);
            let finite = preranked(&genes, &[1.0, 1.0, -1.0, -1.0], &genesets, &config).unwrap();
            let infinite = preranked(
                &genes,
                &[
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ],
                &genesets,
                &config,
            )
            .unwrap();

            assert_eq!(infinite, finite);
            assert_eq!(infinite.profiles[0].1.enrichment.es, 1.0);
            assert_eq!(infinite.profiles[1].1.enrichment.es, -1.0);
        }
    }

    #[test]
    fn preranked_disabling_correction_keeps_nes_and_nominal_p() {
        let genes = ["A", "B", "C", "D"];
        let genesets = [GeneSet::new("top".into(), HashSet::from(["A", "B"]))];
        let mut config = PrerankedConfig::new();
        config.set_threads(1);
        config.set_iterations(1025).unwrap();

        let corrected = preranked(&genes, &[3.0, 2.0, -1.0, -2.0], &genesets, &config).unwrap();
        config.correction_disable();
        let nominal = preranked(&genes, &[3.0, 2.0, -1.0, -2.0], &genesets, &config).unwrap();

        let actual = &nominal.profiles[0].1;
        let expected = &corrected.profiles[0].1;
        assert_eq!(actual.enrichment, expected.enrichment);
        // Chunked and full-row sums may differ in their last floating-point bits.
        assert!((actual.statistics.nes - expected.statistics.nes).abs() < 1e-12);
        assert_eq!(actual.statistics.p_value, expected.statistics.p_value);
        assert!(actual.statistics.fdr.is_nan());
        assert!(actual.statistics.fwer.is_nan());
    }

    #[test]
    fn preranked_results_do_not_depend_on_thread_count() {
        let genes = ["A", "B", "C", "D"];
        let genesets = [
            GeneSet::new("top".into(), HashSet::from(["A", "B"])),
            GeneSet::new("bottom".into(), HashSet::from(["C", "D"])),
        ];
        for permutation in [
            GenePermutation::Prefix,
            GenePermutation::Shuffle,
            GenePermutation::Redrawn,
        ] {
            for correction in [false, true] {
                let mut config = PrerankedConfig::new();
                config.set_permutation(permutation.clone());
                config.set_iterations(1025).unwrap();
                if !correction {
                    config.correction_disable();
                }
                config.set_threads(1);
                let serial =
                    preranked(&genes, &[3.0, 2.0, -1.0, -2.0], &genesets, &config).unwrap();
                config.set_threads(4);
                let parallel =
                    preranked(&genes, &[3.0, 2.0, -1.0, -2.0], &genesets, &config).unwrap();

                assert_eq!(parallel.diagnostic, serial.diagnostic);
                assert_eq!(parallel.profiles.len(), 2);
                for ((name, actual), (expected_name, expected)) in
                    parallel.profiles.iter().zip(&serial.profiles)
                {
                    assert_eq!(name, expected_name);
                    assert_eq!(actual.enrichment, expected.enrichment);
                    for (actual, expected) in [
                        (actual.statistics.nes, expected.statistics.nes),
                        (actual.statistics.p_value, expected.statistics.p_value),
                        (actual.statistics.fdr, expected.statistics.fdr),
                        (actual.statistics.fwer, expected.statistics.fwer),
                    ] {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn phenotype_binary_matches_members_from_independent_storage() {
        let genes = ["A", "B", "C"].map(String::from);
        let member = String::from("A");
        let genesets = [GeneSet::new("top".into(), HashSet::from([member]))];
        let array = array![[0.0, 3.0], [0.0, 2.0], [0.0, 1.0]];
        let mut config = PhenotypeBinaryConfig::new();
        config.set_iterations(8).unwrap();
        config.set_threads(2);

        let report =
            phenotype_binary(&genes, &[false, true], array.view(), &genesets, &config).unwrap();

        assert_eq!(report.profiles[0].0, "top");
        assert_eq!(report.profiles[0].1.hits, 1);
        assert_eq!(report.profiles[0].1.enrichment.es, 1.0);
    }

    #[test]
    fn phenotype_binary_uses_the_updated_exponent() {
        let genes = ["0", "1", "2"].map(String::from);
        let values = array![[0.0, 4.0], [0.0, 2.0], [0.0, 1.0]];

        let genesets = [GeneSet::new(
            "ends".into(),
            HashSet::from([&genes[0], &genes[2]]),
        )];
        let mut config = PhenotypeBinaryConfig::new();
        config.set_seed(42);
        config.set_threads(1);
        config.set_iterations(20).unwrap();
        config.set_exponent(Exponent::new(2.0).unwrap());

        let profiles = phenotype_binary(&genes, &[false, true], values.view(), &genesets, &config)
            .unwrap()
            .profiles;
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].0, "ends");
        assert_eq!(profiles[0].1.enrichment.es, 16.0 / 17.0);
        assert_eq!(profiles[0].1.enrichment.peak, 0);
    }

    #[test]
    fn phenotype_binary_statistics_follow_geneset_input_order() {
        let genes = ["0", "1", "2", "3"].map(String::from);
        let labels = [false, true];
        let values = array![[0.0, 3.0], [0.0, 2.0], [0.0, -1.0], [0.0, -2.0]];
        let genesets = [
            GeneSet::new("z".into(), HashSet::from([&genes[3]])),
            GeneSet::new("a".into(), HashSet::from([&genes[0], &genes[2]])),
        ];
        let mut config = PhenotypeBinaryConfig::new();
        config.set_seed(17);
        config.set_iterations(1).unwrap();
        config.set_threads(4);

        let result = phenotype_binary(&genes, &labels, values.view(), &genesets, &config).unwrap();
        // This seed keeps the labels: null ES equal the observed [-1, 3/4].
        assert_eq!(result.profiles.len(), 2);
        assert_eq!(result.profiles[0].0, "z");
        assert_eq!(result.profiles[0].1.enrichment.es, -1.0);
        assert_eq!(
            result.profiles[0].1.statistics,
            Stats {
                nes: -1.0,
                p_value: 1.0,
                fdr: 1.0,
                fwer: 1.0
            }
        );
        assert_eq!(result.profiles[1].0, "a");
        assert_eq!(result.profiles[1].1.enrichment.es, 3.0 / 4.0);
        assert_eq!(
            result.profiles[1].1.statistics,
            Stats {
                nes: 1.0,
                p_value: 1.0,
                fdr: 1.0,
                fwer: 1.0
            }
        );
    }

    #[test]
    fn phenotype_binary_uses_the_configured_measure_for_either_permutation_source() {
        let genes = ["A", "B", "C"];
        let labels = [false, false, true, true];
        let array = array![
            [0.0, 2.0, 4.0, 6.0],
            [0.0, 1.0, 4.0, 5.0],
            [0.0, 2.0, 1.0, 3.0]
        ];
        let genesets = [GeneSet::new("B".into(), HashSet::from(["B"]))];
        for (measure, es, ties) in [
            (MetricBinary::MeanDifference, -0.5, 1),
            (MetricBinary::WelchT, 1.0, 0),
        ] {
            for permutation in [
                Permutation::from(PhenotypePermutation::Shuffle),
                Permutation::from(GenePermutation::Prefix),
            ] {
                let mut config = PhenotypeBinaryConfig::new();
                config.set_measure(measure.clone());
                config.set_permutation(permutation);
                config.set_threads(1);
                config.set_iterations(8).unwrap();

                let report =
                    phenotype_binary(&genes, &labels, array.view(), &genesets, &config).unwrap();

                assert_eq!(report.profiles[0].1.enrichment.es, es);
                assert_eq!(report.diagnostic.tied_pairs, ties);
            }
        }
    }

    #[test]
    fn phenotype_binary_rejects_a_label_count_that_differs_from_columns() {
        let array = array![[1.0, 2.0, 3.0]];
        let mut config = PhenotypeBinaryConfig::new();
        config.set_threads(1);

        let error = phenotype_binary(
            &["A"],
            &[false, false, true, true],
            array.view(),
            std::iter::empty::<GeneSet<&str>>(),
            &config,
        )
        .unwrap_err();

        assert_eq!(
            error.to_string(),
            "cannot match phenotypes (4) to measurement columns (3)"
        );
    }

    #[test]
    fn phenotype_binary_retains_sets_when_welch_metrics_are_all_nan() {
        let array = array![[1.0, 3.0]];
        let genesets = [GeneSet::new("A".into(), HashSet::from(["A"]))];
        let mut config = PhenotypeBinaryConfig::new();
        config.set_threads(1);
        config.set_iterations(8).unwrap();
        config.set_measure(MetricBinary::WelchT);

        let report =
            phenotype_binary(&["A"], &[false, true], array.view(), &genesets, &config).unwrap();

        assert_eq!(report.profiles.len(), 1);
        assert_eq!(report.profiles[0].1.hits, 0);
        assert!(report.profiles[0].1.enrichment.es.is_nan());
        assert!(report.profiles[0].1.enrichment.running.is_empty());
    }

    #[test]
    fn phenotype_binary_skips_nan_draws_without_discarding_valid_draws() {
        let genes = ["A", "B", "C"];
        let array = array![
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 2.0, 2.0],
            [1.0, 1.0, 0.0, 0.0]
        ];
        let genesets = [GeneSet::new("up".into(), HashSet::from(["A", "B"]))];
        for correction in [false, true] {
            let mut config = PhenotypeBinaryConfig::new();
            config.set_threads(1);
            config.set_seed(42);
            config.set_iterations(32).unwrap();
            if !correction {
                config.correction_disable();
            }

            let report = phenotype_binary(
                &genes,
                &[false, false, true, true],
                array.view(),
                &genesets,
                &config,
            )
            .unwrap();

            // Mixed groups have zero metrics and NaN ES; unmixed groups give +1 or -1.
            assert_eq!(report.profiles[0].1.enrichment.es, 1.0);
            assert_eq!(report.profiles[0].1.statistics.nes, 1.0);
            assert_eq!(report.profiles[0].1.statistics.p_value, 1.0);
            if correction {
                assert_eq!(report.profiles[0].1.statistics.fdr, 1.0);
            } else {
                assert!(report.profiles[0].1.statistics.fdr.is_nan());
                assert!(report.profiles[0].1.statistics.fwer.is_nan());
            }
        }
    }

    #[test]
    fn phenotype_binary_gene_permutations_match_supplied_mean_differences() {
        let genes = ["A", "B", "C", "D"];
        let array = array![[0.0, 3.0], [0.0, 2.0], [0.0, -1.0], [0.0, -2.0]];
        let genesets = [GeneSet::new("ends".into(), HashSet::from(["A", "D"]))];
        for permutation in [
            GenePermutation::Prefix,
            GenePermutation::Shuffle,
            GenePermutation::Redrawn,
        ] {
            let mut config = PhenotypeBinaryConfig::new();
            config.set_threads(1);
            config.set_iterations(32).unwrap();
            config.set_exponent(Exponent::new(2.0).unwrap());
            config.set_permutation(permutation);

            let measured =
                phenotype_binary(&genes, &[false, true], array.view(), &genesets, &config).unwrap();
            let supplied = preranked(
                &genes,
                &[3.0, 2.0, -1.0, -2.0],
                &genesets,
                &config.into_preranked(),
            )
            .unwrap();

            assert_eq!(measured, supplied);
            assert_eq!(measured.profiles[0].1.enrichment.es, 9.0 / 13.0);
        }
    }

    #[test]
    fn phenotype_binary_accepts_zero_samples() {
        let genesets = [GeneSet::new("A".into(), HashSet::from(["A"]))];
        let array = ArrayView2::from_shape((1, 0), &[]).unwrap();
        let mut config = PhenotypeBinaryConfig::new();
        config.set_threads(1);
        config.set_iterations(1).unwrap();

        let report = phenotype_binary(&["A"], &[], array, &genesets, &config).unwrap();

        assert_eq!(report.profiles.len(), 1);
        assert_eq!(report.profiles[0].1.hits, 0);
        assert!(report.profiles[0].1.enrichment.es.is_nan());
        assert!(report.profiles[0].1.enrichment.running.is_empty());
    }

    #[test]
    fn phenotype_continuous_uses_the_configured_metric() {
        let genes = ["0", "1", "2"].map(String::from);
        let measurements = array![[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [1.0, 3.0, 2.0]];
        let genesets = [GeneSet::new("matching".into(), HashSet::from([&genes[0]]))];
        for (metric, expected) in [
            (MetricContinuous::Pearson, 1.0),
            (MetricContinuous::Spearman, 1.0),
            (MetricContinuous::Cosine, -1.0),
            (MetricContinuous::Euclidean, -1.0),
            (MetricContinuous::Manhattan, -1.0),
        ] {
            let mut config = PhenotypeContinuousConfig::new();
            config.set_measure(metric);
            config.set_iterations(4).unwrap();
            config.set_threads(1);
            let report = phenotype_continuous(
                &genes,
                &[1.0, 2.0, 4.0],
                measurements.view(),
                &genesets,
                &config,
            )
            .unwrap();
            assert_eq!(report.profiles[0].1.enrichment.es, expected);
        }
    }

    #[test]
    fn phenotype_continuous_results_do_not_depend_on_thread_count() {
        let genes = ["0", "1", "2"].map(String::from);
        let measurements = array![[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [1.0, 3.0, 2.0]];
        let genesets = [GeneSet::new("up".into(), HashSet::from([&genes[0]]))];
        for permutation in [
            Permutation::Phenotype(PhenotypePermutation::Shuffle),
            Permutation::Gene(GenePermutation::Prefix),
            Permutation::Gene(GenePermutation::Shuffle),
            Permutation::Gene(GenePermutation::Redrawn),
        ] {
            for correction in [false, true] {
                let mut config = PhenotypeContinuousConfig::new();
                config.set_permutation(permutation.clone());
                if correction {
                    config.correction_enable();
                } else {
                    config.correction_disable();
                }
                config.set_iterations(32).unwrap();
                config.set_seed(87);
                config.set_threads(1);

                let serial = phenotype_continuous(
                    &genes,
                    &[0.1, 0.2, 0.3],
                    measurements.view(),
                    &genesets,
                    &config,
                )
                .unwrap();
                config.set_threads(4);
                let parallel = phenotype_continuous(
                    &genes,
                    &[0.1, 0.2, 0.3],
                    measurements.view(),
                    &genesets,
                    &config,
                )
                .unwrap();
                let left = &serial.profiles[0].1;
                let right = &parallel.profiles[0].1;
                assert_eq!(left.enrichment.es, 1.0);
                assert_eq!(left.enrichment, right.enrichment);
                for (left, right) in [
                    (left.statistics.nes, right.statistics.nes),
                    (left.statistics.p_value, right.statistics.p_value),
                    (left.statistics.fdr, right.statistics.fdr),
                    (left.statistics.fwer, right.statistics.fwer),
                ] {
                    assert_eq!(left.to_bits(), right.to_bits());
                }
            }
        }
    }

    #[test]
    fn phenotype_continuous_rejects_a_gene_count_that_differs_from_rows() {
        let array = array![[1.0, 2.0], [3.0, 4.0]];
        let mut config = PhenotypeContinuousConfig::new();
        config.set_threads(1);

        let error = phenotype_continuous(
            &["A"],
            &[1.0, 2.0],
            array.view(),
            std::iter::empty::<GeneSet<&str>>(),
            &config,
        )
        .unwrap_err();

        assert_eq!(
            error.to_string(),
            "cannot match genes (1) to measurement rows (2)"
        );
    }

    pub(super) fn enrichment<'geneset, G: Eq + Hash, M: Borrow<G> + Eq + Hash + 'geneset>(
        scores: GeneRanking<G>,
        genesets: impl IntoIterator<Item = &'geneset GeneSet<M>>,
        exponent: Exponent,
    ) -> Enrichment<G> {
        let mut data = Enrichment::new(scores, &exponent);
        for set in genesets {
            data.project::<G, _>(set);
        }
        data
    }

    pub(super) fn scores(values: &[f64]) -> GeneRanking<String> {
        values
            .iter()
            .enumerate()
            .map(|(i, &score)| (i.to_string(), score))
            .collect()
    }

    pub(super) fn study_for_metrics<'genes, 'metrics, G>(
        genes: &'genes [G],
        metrics: &'metrics [f64],
    ) -> (
        PhenotypeStudy<'genes, 'static, 'metrics, G, bool>,
        impl Measure<bool>,
    ) {
        struct SuppliedMetric;

        impl Measure<bool> for SuppliedMetric {
            fn estimate(&self, values: &AssayValues<'_, '_, bool>) -> f64 {
                values.array()[0]
            }
        }

        let values = ArrayView2::from_shape((genes.len(), 1), metrics).unwrap();
        (
            PhenotypeStudy::new(genes, &[true], values).unwrap(),
            SuppliedMetric,
        )
    }
}
