use super::{AssayValues, Measure, adjusted_stddev};

/// Welch's t statistic with the standard-deviation floor described by [`super::SignalToNoise`].
/// Skips NaN measurements. A group with no remaining measurements produces NaN.
/// A group with one remaining measurement uses the standard-deviation floor.
#[derive(Debug, Clone)]
pub struct TTest;

impl Measure<bool> for TTest {
    fn estimate(&self, assay: &AssayValues<'_, '_, bool>) -> f64 {
        let (count0, count1) = assay.counts();
        let (mean0, mean1) = assay.means();
        let (sum0, sum1) = assay.squared_deviations();
        let sd0 = adjusted_stddev(mean0, sum0, count0);
        let sd1 = adjusted_stddev(mean1, sum1, count1);
        (mean1 - mean0) / (sd0 * sd0 / count0 as f64 + sd1 * sd1 / count1 as f64).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn uses_sample_variances_and_each_groups_size() {
        let assay = array![1.0, 2.0, 3.0, 4.0, 6.0, 8.0];
        let input = AssayValues::new(assay.view(), &[false, false, false, true, true, true]);
        assert_eq!(TTest.estimate(&input), 4.0 / (5.0_f64 / 3.0).sqrt());
    }

    #[test]
    fn omits_nan_from_sample_variances_and_sample_sizes() {
        let measurements = array![1.0, 2.0, 3.0, f64::NAN, 4.0, 6.0, 8.0, f64::NAN];
        let assay = AssayValues::new(
            measurements.view(),
            &[false, false, false, false, true, true, true, true],
        );

        assert_eq!(TTest.estimate(&assay), 4.0 / (5.0_f64 / 3.0).sqrt());
    }

    #[test]
    fn a_group_with_only_missing_measurements_returns_nan() {
        let measurements = array![f64::NAN, f64::NAN, 4.0, 6.0];
        let assay = AssayValues::new(measurements.view(), &[false, false, true, true]);

        assert!(TTest.estimate(&assay).is_nan());
    }

    #[test]
    fn an_empty_group_returns_nan() {
        let measurements = array![3.0, 5.0];
        let assay = AssayValues::new(measurements.view(), &[true, true]);

        assert!(TTest.estimate(&assay).is_nan());
    }

    #[test]
    fn constant_groups_use_a_corrected_standard_error() {
        let assay = array![10.0, 10.0, 20.0, 20.0];
        let input = AssayValues::new(assay.view(), &[false, false, true, true]);
        assert_eq!(TTest.estimate(&input), 10.0 / 10.0_f64.sqrt());
    }

    #[test]
    fn one_valid_measurement_per_group_uses_the_standard_deviation_floor() {
        let measurements = array![10.0, f64::NAN, 20.0, f64::NAN];
        let assay = AssayValues::new(measurements.view(), &[false, false, true, true]);

        // One sample in each group gives sqrt(2²/1 + 4²/1).
        assert_eq!(TTest.estimate(&assay), 10.0 / 20.0_f64.sqrt());
    }
}
