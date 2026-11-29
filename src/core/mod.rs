//! Gene ranking, enrichment scoring, null statistics, and their value objects.

// Keep core operations available even when the public services do not use them.
#![allow(dead_code)]

/// Enrichment scores, curves, and randomized hit positions.
pub(super) mod enrichment;
/// Observed enrichment profiles and permutation-based statistical inference.
pub(super) mod stats;
