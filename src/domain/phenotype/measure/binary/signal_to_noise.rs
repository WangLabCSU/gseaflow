use super::{AssayValues, Measure, adjusted_stddev};

/// Difference of group means divided by the sum of their standard deviations.
/// Floors each standard deviation at 20% of the absolute group mean, or 0.2
/// when the mean is within 1e-9 of zero. Skips NaN measurements;
/// a group with no remaining measurements produces NaN.
/// A group with one remaining measurement uses the standard-deviation floor.
#[derive(Debug, Clone)]
pub struct SignalToNoise;

impl Measure<bool> for SignalToNoise {
    fn estimate(&self, assay: &AssayValues<'_, '_, bool>) -> f64 {
        let (count0, count1) = assay.counts();
        let (mean0, mean1) = assay.means();
        let (sum0, sum1) = assay.squared_deviations();
        (mean1 - mean0)
            / (adjusted_stddev(mean0, sum0, count0) + adjusted_stddev(mean1, sum1, count1))
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn divides_the_mean_difference_by_the_sum_of_sample_deviations() {
        let assay = array![1.0, 2.0, 3.0, 4.0, 6.0, 8.0];
        let input = AssayValues::new(assay.view(), &[false, false, false, true, true, true]);
        assert_eq!(SignalToNoise.estimate(&input), 4.0 / 3.0);
    }

    #[test]
    fn omits_nan_from_group_means_and_sample_deviations() {
        let measurements = array![1.0, 2.0, 3.0, f64::NAN, 4.0, 6.0, 8.0, f64::NAN];
        let assay = AssayValues::new(
            measurements.view(),
            &[false, false, false, false, true, true, true, true],
        );

        assert_eq!(SignalToNoise.estimate(&assay), 4.0 / 3.0);
    }

    #[test]
    fn a_group_with_only_missing_measurements_returns_nan() {
        let measurements = array![f64::NAN, f64::NAN, 4.0, 6.0];
        let assay = AssayValues::new(measurements.view(), &[false, false, true, true]);

        assert!(SignalToNoise.estimate(&assay).is_nan());
    }

    #[test]
    fn an_empty_group_returns_nan() {
        let measurements = array![3.0, 5.0];
        let assay = AssayValues::new(measurements.view(), &[true, true]);

        assert!(SignalToNoise.estimate(&assay).is_nan());
    }

    #[test]
    fn constant_groups_use_the_low_variance_correction() {
        let assay = array![10.0, 10.0, 20.0, 20.0];
        let input = AssayValues::new(assay.view(), &[false, false, true, true]);
        assert_eq!(SignalToNoise.estimate(&input), 10.0 / 6.0);
    }

    #[test]
    fn one_valid_measurement_per_group_uses_the_standard_deviation_floor() {
        let measurements = array![10.0, f64::NAN, 20.0, f64::NAN];
        let assay = AssayValues::new(measurements.view(), &[false, false, true, true]);

        // The two standard-deviation floors are 2 and 4.
        assert_eq!(SignalToNoise.estimate(&assay), 10.0 / 6.0);
    }
}
