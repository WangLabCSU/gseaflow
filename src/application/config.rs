use std::num::NonZeroUsize;

use crate::Error;
use crate::domain::enrichment::Exponent;
use crate::domain::phenotype::{MetricBinary, MetricContinuous};
use crate::domain::stats::{GenePermutation, Permutation, PhenotypePermutation};

macro_rules! impl_config {
    ($config:ident $(<$metric:ident>)?) => {
        impl_config!($config $(<$metric>)?, config);
    };
    ($config:ident $(<$metric:ident>)?, $($field:ident).+) => {
        impl $(<$metric>)? $config $(<$metric>)? {
            /// Creates a configuration with default settings.
            ///
            /// Uses seed 0, exponent 1, 1,000 permutation rounds, automatic thread
            /// selection, and GSEA FDR/FWER estimation.
            pub fn new() -> Self where Self: Default {
                Self::default()
            }

            /// Returns the random seed.
            pub fn seed(&self) -> u64 {
                self.$($field).+.seed
            }

            /// Sets the random seed for permutation sampling.
            pub fn set_seed(&mut self, seed: u64) {
                self.$($field).+.seed = seed;
            }

            /// Returns the exponent used to weight ranking metrics.
            pub fn exponent(&self) -> &Exponent {
                &self.$($field).+.exponent
            }

            /// Sets the exponent used in `abs(metric)^exponent`.
            pub fn set_exponent(&mut self, exponent: Exponent) {
                self.$($field).+.exponent = exponent;
            }

            /// Returns the number of permutation rounds.
            ///
            /// The returned count is always greater than zero.
            pub fn iterations(&self) -> NonZeroUsize {
                self.$($field).+.iterations
            }

            /// Sets the number of permutation rounds.
            ///
            /// # Errors
            ///
            /// Returns an error for zero rounds, leaving the previous count unchanged.
            pub fn set_iterations(&mut self, iterations: usize) -> Result<(), Error> {
                self.$($field).+.iterations =
                    NonZeroUsize::new(iterations).ok_or_else(Error::zero_iterations)?;
                Ok(())
            }

            /// Returns whether GSEA FDR and FWER estimation is enabled.
            ///
            /// See [`Self::correction_enable`] for the effect on returned statistics.
            pub fn correction(&self) -> bool {
                self.$($field).+.correction
            }

            /// Enables GSEA FDR and FWER estimation together.
            ///
            /// Enabled by default. Results include permutation-based estimates of
            /// the false discovery rate ([`Stats::fdr`](crate::Stats::fdr)) and
            /// family-wise error rate ([`Stats::fwer`](crate::Stats::fwer)).
            /// An unavailable estimate remains NaN.
            ///
            /// This does not replace the unadjusted nominal P in
            /// [`Stats::p_value`](crate::Stats::p_value).
            pub fn correction_enable(&mut self) {
                self.$($field).+.correction = true;
            }

            /// Disables GSEA FDR and FWER estimation.
            ///
            /// Both result fields are NaN. ES, NES and nominal P are still calculated.
            pub fn correction_disable(&mut self) {
                self.$($field).+.correction = false;
            }

            /// Returns the requested thread count, or zero for automatic selection.
            pub fn threads(&self) -> usize {
                self.$($field).+.threads
            }

            /// Sets the number of analysis threads.
            ///
            /// Zero selects the available parallelism; one uses a single thread.
            pub fn set_threads(&mut self, threads: usize) {
                self.$($field).+.threads = threads;
            }
        }
    };
}

/// Configuration for [`preranked`](crate::preranked) analysis.
///
/// Uses [`GenePermutation::Shuffle`] by default. Common defaults are described
/// by [`Self::new`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PrerankedConfig {
    config: Config,
    permutation: GenePermutation,
}

impl_config!(PrerankedConfig);

impl PrerankedConfig {
    /// Returns the selected gene permutation method.
    pub fn permutation(&self) -> &GenePermutation {
        &self.permutation
    }

    /// Selects the gene permutation method.
    ///
    /// Phenotype permutations cannot be selected for a fixed ranking.
    ///
    /// ```compile_fail
    /// use gseaflow::{PhenotypePermutation, PrerankedConfig};
    ///
    /// let mut config = PrerankedConfig::new();
    /// config.set_permutation(PhenotypePermutation::Shuffle);
    /// ```
    pub fn set_permutation(&mut self, permutation: GenePermutation) {
        self.permutation = permutation;
    }
}

/// Configuration for [`phenotype_binary`](crate::phenotype_binary) analysis.
///
/// Defaults to [`MetricBinary::MeanDifference`] with
/// [`PhenotypePermutation::Shuffle`].
///
/// ```compile_fail
/// use gseaflow::{PhenotypeBinaryConfig, MetricContinuous};
/// let mut config = PhenotypeBinaryConfig::new();
/// config.set_measure(MetricContinuous::Pearson);
/// ```
pub type PhenotypeBinaryConfig = PhenotypeConfig<MetricBinary>;

/// Configuration for [`phenotype_continuous`](crate::phenotype_continuous) analysis.
///
/// Defaults to [`MetricContinuous::Pearson`] with
/// [`PhenotypePermutation::Shuffle`].
///
/// ```compile_fail
/// use gseaflow::{PhenotypeContinuousConfig, MetricBinary};
/// let mut config = PhenotypeContinuousConfig::new();
/// config.set_measure(MetricBinary::TTest);
/// ```
pub type PhenotypeContinuousConfig = PhenotypeConfig<MetricContinuous>;

/// Parameters for a phenotype analysis using a selected family of metrics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PhenotypeConfig<M> {
    config: PhenotypeInnerConfig,
    measure: M,
}

/// Parameters for gene set analysis of phenotype measurements.
#[derive(Debug, Clone, PartialEq)]
struct PhenotypeInnerConfig {
    config: Config,
    permutation: Permutation,
}

impl Default for PhenotypeInnerConfig {
    fn default() -> Self {
        Self {
            config: Config::default(),
            permutation: PhenotypePermutation::default().into(),
        }
    }
}

impl_config!(PhenotypeConfig<M>, config.config);

impl<M> PhenotypeConfig<M> {
    /// Returns the selected ranking metric.
    pub fn measure(&self) -> &M {
        &self.measure
    }

    /// Selects the metric used for the observed and phenotype-permuted rankings.
    pub fn set_measure(&mut self, measure: M) {
        self.measure = measure;
    }

    /// Returns the selected permutation method.
    pub fn permutation(&self) -> &Permutation {
        &self.config.permutation
    }

    /// Selects the gene or phenotype permutation method.
    pub fn set_permutation(&mut self, permutation: impl Into<Permutation>) {
        self.config.permutation = permutation.into();
    }

    /// Converts to a fixed-ranking configuration, retaining the common parameters.
    ///
    /// Keeps gene permutations and replaces phenotype permutations with [`GenePermutation::Shuffle`].
    /// The ranking metric selection is discarded.
    pub fn into_preranked(self) -> PrerankedConfig {
        let permutation = match self.config.permutation {
            Permutation::Gene(permutation) => permutation,
            Permutation::Phenotype(_) => GenePermutation::default(),
        };
        PrerankedConfig {
            config: self.config.config,
            permutation,
        }
    }
}

impl<M> From<PhenotypeConfig<M>> for PrerankedConfig {
    /// Converts to a fixed-ranking configuration, retaining common parameters.
    /// Keeps gene permutations and replaces phenotype permutations with [`GenePermutation::Shuffle`].
    fn from(config: PhenotypeConfig<M>) -> Self {
        config.into_preranked()
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Config {
    seed: u64,
    exponent: Exponent,
    iterations: NonZeroUsize,
    correction: bool,
    threads: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 0,
            exponent: Exponent::new(1.0).unwrap(),
            // SAFETY: The constant 1000 is nonzero.
            iterations: unsafe { NonZeroUsize::new_unchecked(1000) },
            correction: true,
            threads: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preranked_defaults_to_shared_gene_shuffling() {
        assert_eq!(
            PrerankedConfig::new().permutation(),
            &GenePermutation::Shuffle
        );
    }

    #[test]
    fn default_iterations_are_one_thousand() {
        assert_eq!(PrerankedConfig::new().iterations().get(), 1000);
    }

    #[test]
    fn preranked_iterations_reject_zero_without_changing_the_count() {
        let mut config = PrerankedConfig::new();
        config.set_iterations(37).unwrap();

        assert!(config.set_iterations(0).is_err());
        assert_eq!(config.iterations().get(), 37);
    }

    #[test]
    fn phenotype_iterations_reject_zero_without_changing_the_count() {
        let mut config = PhenotypeBinaryConfig::new();
        config.set_iterations(53).unwrap();

        assert!(config.set_iterations(0).is_err());
        assert_eq!(config.iterations().get(), 53);
    }

    #[test]
    fn binary_measure_defaults_to_mean_difference() {
        assert_eq!(
            PhenotypeBinaryConfig::new().measure(),
            &MetricBinary::MeanDifference
        );
    }

    #[test]
    fn set_measure_selects_the_binary_comparison() {
        let mut config = PhenotypeBinaryConfig::new();

        config.set_measure(MetricBinary::WelchT);

        assert_eq!(config.measure(), &MetricBinary::WelchT);
    }

    #[test]
    fn continuous_measure_defaults_to_pearson() {
        assert_eq!(
            PhenotypeContinuousConfig::new().measure(),
            &MetricContinuous::Pearson
        );
    }

    #[test]
    fn continuous_iterations_reject_zero_without_changing_the_count() {
        let mut config = PhenotypeContinuousConfig::new();
        config.set_iterations(23).unwrap();

        assert!(config.set_iterations(0).is_err());
        assert_eq!(config.iterations().get(), 23);
    }

    #[test]
    fn into_preranked_preserves_the_selected_gene_permutation() {
        let mut config = PhenotypeBinaryConfig::new();
        config.set_permutation(GenePermutation::Prefix);

        let config = config.into_preranked();

        assert_eq!(config.permutation(), &GenePermutation::Prefix);
    }

    #[test]
    fn from_phenotype_replaces_phenotype_permutation_and_preserves_common_parameters() {
        let mut config = PhenotypeBinaryConfig::new();
        config.set_measure(MetricBinary::WelchT);
        config.set_permutation(PhenotypePermutation::Shuffle);
        config.set_seed(73);
        config.set_exponent(Exponent::new(2.0).unwrap());
        config.set_iterations(42).unwrap();
        config.correction_disable();
        config.set_threads(4);

        let config: PrerankedConfig = config.into();

        assert_eq!(config.permutation(), &GenePermutation::Shuffle);
        assert_eq!(config.seed(), 73);
        assert_eq!(config.exponent().value(), 2.0);
        assert_eq!(config.iterations().get(), 42);
        assert!(!config.correction());
        assert_eq!(config.threads(), 4);
    }
}
