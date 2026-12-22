//! Observed enrichment profiles and permutation-based statistics.

mod gene;
mod infer;
mod permutation;
mod phenotype;
mod profile;

pub use self::gene::GenePermuting;
pub use self::permutation::{GenePermutation, Permutation, PhenotypePermutation};
pub use self::phenotype::PhenotypePermuting;
pub use self::profile::{GseaProfile, Stats};
