//! Ranking metrics for binary and continuous phenotypes.

mod binary;
mod continuous;

pub use self::binary::{Log2Ratio, MeanDifference, Ratio, SignalToNoise, TTest, WelchT};
pub use self::continuous::{Cosine, Euclidean, Manhattan, Pearson, Spearman};

use crate::core::enrichment::AssayValues;

/// Computes a ranking metric for one gene and its phenotype values.
/// Implementations define how sample sizes and nonfinite measurements affect the metric.
pub trait Measure<T> {
    /// Returns the metric for the measurements and their phenotype values.
    /// NaN metrics are omitted when collected into a ranking; infinities are retained.
    fn estimate(&self, assay: &AssayValues<'_, '_, T>) -> f64;
}

impl<T, M: Measure<T> + ?Sized> Measure<T> for &M {
    fn estimate(&self, assay: &AssayValues<'_, '_, T>) -> f64 {
        M::estimate(self, assay)
    }
}
