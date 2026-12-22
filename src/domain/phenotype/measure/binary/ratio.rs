use super::{AssayValues, Measure};

/// Ratio of the true-group mean to the false-group mean.
/// Skips NaN measurements. A group with no remaining measurements produces NaN.
#[derive(Debug, Clone)]
pub struct Ratio;

impl Measure<bool> for Ratio {
    fn estimate(&self, assay: &AssayValues<'_, '_, bool>) -> f64 {
        let (mean0, mean1) = assay.means();
        mean1 / mean0
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn divides_the_true_group_mean_by_the_false_group_mean() {
        let assay = array![1.0, 3.0, 4.0, 8.0];
        let input = AssayValues::new(assay.view(), &[false, false, true, true]);
        assert_eq!(Ratio.estimate(&input), 3.0);
    }

    #[test]
    fn omits_nan_from_group_means_with_different_sample_counts() {
        let measurements = array![1.0, 3.0, f64::NAN, 4.0, 6.0, 8.0];
        let assay = AssayValues::new(
            measurements.view(),
            &[false, false, false, true, true, true],
        );

        assert_eq!(Ratio.estimate(&assay), 3.0);
    }

    #[test]
    fn a_group_with_only_missing_measurements_returns_nan() {
        let measurements = array![f64::NAN, f64::NAN, 4.0, 6.0];
        let assay = AssayValues::new(measurements.view(), &[false, false, true, true]);

        assert!(Ratio.estimate(&assay).is_nan());
    }

    #[test]
    fn an_empty_group_returns_nan() {
        let measurements = array![3.0, 5.0];
        let assay = AssayValues::new(measurements.view(), &[true, true]);

        assert!(Ratio.estimate(&assay).is_nan());
    }

    #[test]
    fn a_zero_reference_mean_retains_infinity() {
        let assay = array![0.0, 0.0, 2.0, 4.0];
        let input = AssayValues::new(assay.view(), &[false, false, true, true]);
        assert_eq!(Ratio.estimate(&input), f64::INFINITY);
    }
}
