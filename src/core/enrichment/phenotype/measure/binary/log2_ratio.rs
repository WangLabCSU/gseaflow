use super::{AssayValues, Measure};

/// Base-two logarithm of the true-to-false group mean ratio.
/// Skips NaN measurements. A group with no remaining measurements produces NaN.
/// A negative ratio produces NaN and a zero ratio produces negative infinity.
#[derive(Debug, Clone)]
pub struct Log2Ratio;

impl Measure<bool> for Log2Ratio {
    fn estimate(&self, assay: &AssayValues<'_, '_, bool>) -> f64 {
        let (mean0, mean1) = assay.means();
        (mean1 / mean0).log2()
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn takes_the_base_two_logarithm_of_the_class_ratio() {
        let assay = array![1.0, 3.0, 4.0, 12.0];
        let input = AssayValues::new(assay.view(), &[false, false, true, true]);
        assert_eq!(Log2Ratio.estimate(&input), 2.0);
    }

    #[test]
    fn omits_nan_from_group_means_with_different_sample_counts() {
        let measurements = array![1.0, 3.0, f64::NAN, 4.0, 8.0, 12.0];
        let assay = AssayValues::new(
            measurements.view(),
            &[false, false, false, true, true, true],
        );

        assert_eq!(Log2Ratio.estimate(&assay), 2.0);
    }

    #[test]
    fn a_group_with_only_missing_measurements_returns_nan() {
        let measurements = array![f64::NAN, f64::NAN, 4.0, 6.0];
        let assay = AssayValues::new(measurements.view(), &[false, false, true, true]);

        assert!(Log2Ratio.estimate(&assay).is_nan());
    }

    #[test]
    fn an_empty_group_returns_nan() {
        let assay = array![3.0, 5.0];
        let input = AssayValues::new(assay.view(), &[true, true]);
        assert!(Log2Ratio.estimate(&input).is_nan());
    }
}
