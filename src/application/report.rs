use crate::domain::stats::GseaProfile;

/// Gene set results and ranking diagnostics from one GSEA analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct GseaReport {
    /// Gene set labels paired with their results, in input order.
    ///
    /// Contains one entry per input gene set, including gene sets with unavailable scores.
    pub profiles: Vec<(String, GseaProfile)>,
    /// Properties of the observed ranking.
    pub diagnostic: Diagnostic,
}

/// Diagnostics of the observed ranking metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostic {
    /// Number of adjacent equal metrics in the observed ranking.
    ///
    /// A run of `k` equal metrics contributes `k - 1` pairs; for example,
    /// `[3, 3, 3, 1]` contains two tied pairs. Both signs of zero compare equal.
    pub tied_pairs: usize,
}

impl Diagnostic {
    /// Creates diagnostics from the observed ranking's tied-pair count.
    pub(super) fn new(tied_pairs: usize) -> Self {
        Self { tied_pairs }
    }
}
