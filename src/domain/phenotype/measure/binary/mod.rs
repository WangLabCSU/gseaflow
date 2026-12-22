//! Ranking metrics for two phenotype groups.

mod log2_ratio;
mod mean_difference;
mod ratio;
mod signal_to_noise;
mod t_test;
mod welch_t;

pub use self::log2_ratio::Log2Ratio;
pub use self::mean_difference::MeanDifference;
pub use self::ratio::Ratio;
pub use self::signal_to_noise::SignalToNoise;
pub use self::t_test::TTest;
pub use self::welch_t::WelchT;

use super::{AssayValues, Measure};

/// Ranking metrics for comparing two phenotype groups.
///
/// Group 1 contains samples labelled `true`; group 0 contains samples labelled
/// `false`. Each gene is evaluated separately, omitting NaN measurements from
/// its group statistics. A gene with a NaN metric is omitted from the ranking.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum MetricBinary {
    /// Mean of the true-labelled group minus mean of the false-labelled group.
    /// An empty group produces NaN.
    #[default]
    MeanDifference,
    /// Difference of group means divided by `sqrt(s1²/n1 + s0²/n0)`.
    /// `s²` is the sample variance and `n` the non-NaN measurement count in each group.
    /// Fewer than two non-NaN measurements in either group produces NaN.
    WelchT,
    /// Difference of group means divided by the sum of their standard deviations.
    /// Each standard deviation is at least 20% of the absolute group mean,
    /// or 0.2 when the mean is within 1e-9 of zero. An empty group produces NaN;
    /// a group with one measurement uses this lower bound.
    SignalToNoise,
    /// Welch's t statistic with the standard-deviation lower bound described
    /// by [`Self::SignalToNoise`]. An empty group produces NaN;
    /// a group with one measurement uses this lower bound.
    TTest,
    /// Mean of the true-labelled group divided by the mean of the false-labelled group.
    /// An empty group produces NaN.
    Ratio,
    /// Base-two logarithm of the true-to-false group mean ratio.
    /// An empty group or a negative ratio produces NaN; a zero ratio produces negative infinity.
    Log2Ratio,
}

// Broad's default FIX_LOW rule floors the standard deviation at 20% of the
// absolute group mean, or 0.2 when the mean is within 1e-9 of zero.
fn adjusted_stddev(mean: f64, squared_deviations: f64, count: usize) -> f64 {
    let deviation = if count < 2 {
        0.0
    } else {
        (squared_deviations / (count - 1) as f64).sqrt()
    };
    let floor = if mean.abs() <= 1e-9 {
        0.2
    } else {
        0.2 * mean.abs()
    };
    if deviation.is_nan() || floor.is_nan() {
        f64::NAN
    } else {
        deviation.max(floor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjusted_stddev_uses_an_absolute_floor_near_zero() {
        assert_eq!(adjusted_stddev(1e-12, 0.0, 2), 0.2);
    }

    #[test]
    fn adjusted_stddev_uses_twenty_percent_of_a_nonzero_mean() {
        assert_eq!(adjusted_stddev(10.0, 0.0, 2), 2.0);
    }

    #[test]
    fn adjusted_stddev_uses_the_mean_floor_for_a_single_measurement() {
        assert_eq!(adjusted_stddev(10.0, 0.0, 1), 2.0);
    }

    #[test]
    fn adjusted_stddev_keeps_nan_deviations_undefined() {
        assert!(adjusted_stddev(10.0, f64::NAN, 2).is_nan());
    }
}
