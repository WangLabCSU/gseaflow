/// The enrichment score and running curve for one gene set.
///
/// Positions refer to the descending metric ranking after NaN metrics have
/// been omitted. The reported score and peak can differ from extrema selected
/// directly from the curve because of floating-point rounding.
///
/// Hit weights are `abs(metric)^exponent`. If any are infinite, the total
/// increase of one is shared equally among those hits. Finite-weight hits
/// contribute zero increase and still count as hits.
#[derive(Debug, Clone, PartialEq)]
pub struct EnrichmentProfile {
    /// Signed enrichment score (ES), measuring the greatest deviation from zero.
    ///
    /// Positive scores indicate concentration near the top of the ranking;
    /// negative scores indicate concentration near the bottom.
    /// NaN when the ranking has no hits, no misses, or only zero hit weights.
    pub es: f64,
    /// Zero-based position of the peak selected for [`es`](Self::es).
    ///
    /// Equal absolute peaks select the first occurrence. An unavailable score
    /// uses the ranking length, which is not a valid position.
    pub peak: usize,
    /// Running enrichment score after each ranked entry.
    ///
    /// Empty when the enrichment score cannot be calculated.
    pub running: Vec<f64>,
}
