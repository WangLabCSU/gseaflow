//! Domain layer: gene rankings, phenotype metrics, enrichment scoring, and statistical inference.

// Keep domain operations available even when the public services do not use them.
#![allow(dead_code)]

/// Enrichment scores, curves, gene set indexing, and randomized hit positions.
pub(super) mod enrichment;
/// Phenotype studies and ranking metrics for binary and continuous phenotypes.
pub(super) mod phenotype;
/// Gene identities, gene sets, weighting exponents, and sorted rankings.
pub(super) mod ranking;
/// Observed enrichment profiles and permutation-based statistical inference.
pub(super) mod stats;
