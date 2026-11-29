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
