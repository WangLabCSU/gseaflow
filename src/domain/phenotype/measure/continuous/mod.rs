//! Ranking metrics for continuous phenotype values.

mod cosine;
mod euclidean;
mod manhattan;
mod pearson;
mod spearman;

pub use self::cosine::Cosine;
pub use self::euclidean::Euclidean;
pub use self::manhattan::Manhattan;
pub use self::pearson::Pearson;
pub use self::spearman::Spearman;

use super::{AssayValues, Measure};

/// Ranking metrics relating gene measurements to continuous phenotype values.
///
/// All metrics are ranked in descending order. For distance metrics, larger
/// values mean greater dissimilarity. Samples with NaN values are not removed;
/// a resulting NaN metric excludes that gene from the ranking.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum MetricContinuous {
    /// Pearson correlation between measurements and phenotype values.
    /// A NaN input, fewer than two samples, or a constant vector produces NaN.
    #[default]
    Pearson,
    /// Spearman rank correlation between measurements and phenotype values.
    /// Ties receive their average rank, including repeated infinities.
    /// A NaN input, fewer than two samples, or a constant vector produces NaN.
    Spearman,
    /// Cosine distance, `1 - dot(x, y) / (norm(x) * norm(y))`.
    /// A NaN input, no samples, or a zero vector produces NaN.
    Cosine,
    /// Euclidean distance between measurements and phenotype values.
    /// A NaN input produces NaN; no samples produces zero.
    Euclidean,
    /// Manhattan distance between measurements and phenotype values.
    /// A NaN input produces NaN; no samples produces zero.
    Manhattan,
}
