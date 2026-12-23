//! Domain layer: gene sets, rankings, phenotype studies, enrichment scoring, and statistics.

// Keep domain operations available even when the public services do not use them.
#![allow(dead_code)]

/// Enrichment scores, curves, weighting exponents, and randomized hit positions.
pub(super) mod enrichment;
/// Labelled gene sets and gene-to-set membership indexes.
pub(super) mod geneset;
/// Phenotype studies and ranking metrics for binary and continuous phenotypes.
pub(super) mod phenotype;
/// Sorted per-gene metric rankings.
pub(super) mod ranking;
/// Observed enrichment profiles and permutation-based statistical inference.
pub(super) mod stats;
