//! Enrichment profiles and statistics.

use crate::domain::enrichment::EnrichmentProfile;

/// Enrichment profile and permutation statistics for one gene set.
#[derive(Debug, Clone, PartialEq)]
pub struct GseaProfile {
    /// Number of ranked entries belonging to this gene set.
    ///
    /// Each occurrence of a repeated gene identifier counts separately.
    pub hits: usize,
    /// Enrichment score, peak position, and running curve.
    pub enrichment: EnrichmentProfile,
    /// Permutation statistics. Unavailable or unrequested values are NaN.
    pub statistics: Stats,
}

/// Enrichment statistics estimated from permutation scores.
///
/// NES and nominal P use this gene set's own null scores. FDR and FWER use
/// normalized scores across gene sets and are NaN when correction is disabled.
/// NaN null scores are omitted from the estimates without drawing replacements.
#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    /// Normalized enrichment score (NES).
    ///
    /// Divides the observed ES by the mean magnitude of this gene set's null ES in
    /// the same direction. Nonnegative observations use nonnegative null ES;
    /// negative observations use nonpositive null ES.
    /// NaN when that mean is missing or the observed ES is NaN.
    pub nes: f64,
    /// Unadjusted nominal P value for this gene set.
    ///
    /// Uses `(tail + 1) / (count + 1)`, where `count` is the number of null ES in
    /// the observation's direction and `tail` counts those at least as extreme
    /// as the observed ES. Direction follows [`nes`](Self::nes).
    /// Equals 1 when there are no same-direction null scores, and NaN when
    /// the observed ES is NaN.
    pub p_value: f64,
    /// Permutation-based false discovery rate at the observed NES.
    ///
    /// Divides the pooled same-direction null tail proportion by the
    /// same-direction observed tail proportion, capped at 1. Both tails include
    /// ties, so equal NES values receive the same FDR. For zero NES, the
    /// nonpositive estimate takes precedence when available.
    /// NaN when disabled, NES is NaN, or no same-direction null NES are available.
    pub fdr: f64,
    /// Fraction of permutation rounds reaching this NES in at least one gene set.
    ///
    /// Uses each round's maximum null NES for positive observations, and its
    /// minimum for negative or zero observations. Ties count; no pseudocount is
    /// added. Rounds without any non-NaN null NES are omitted.
    /// NaN when disabled, NES is NaN, or no usable rounds remain.
    pub fwer: f64,
}
