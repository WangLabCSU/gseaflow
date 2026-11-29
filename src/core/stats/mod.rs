//! Observed enrichment profiles and permutation-based statistics.

mod gene;
mod infer;
mod phenotype;
mod vo;

pub use self::gene::GenePermuting;
pub use self::phenotype::PhenotypePermuting;
pub use self::vo::{GseaProfile, Stats};
