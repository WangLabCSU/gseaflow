use super::{AssayValues, Measure};

/// Difference of group means divided by sqrt(s1²/n1 + s0²/n0), using sample variances.
/// Skips NaN measurements. Fewer than two remaining measurements in either group produces NaN.
#[derive(Debug, Clone)]
pub struct WelchT;

impl Measure<bool> for WelchT {
    fn estimate(&self, assay: &AssayValues<'_, '_, bool>) -> f64 {
        let (mean0, mean1) = assay.means();
        let (count0, count1) = assay.counts();
        let (sum0, sum1) = assay.squared_deviations();
        let variance0 = sum0 / (count0 as f64 - 1.0) / count0 as f64;
        let variance1 = sum1 / (count1 as f64 - 1.0) / count1 as f64;
        (mean1 - mean0) / (variance0 + variance1).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{ArrayView1, array};

    use super::*;

    #[test]
    fn uses_each_groups_sample_variance_and_size() {
        let value = WelchT.estimate(&AssayValues::new(
            array![1.0, 3.0, 5.0, 7.0, 9.0].view(),
            &[false, false, true, true, true],
        ));
        // Means are 2 and 7; sample variances are 2 and 4.
        let expected = 5.0 / (2.0_f64 / 2.0 + 4.0 / 3.0).sqrt();
        assert!((value - expected).abs() < 1e-12);
    }

    #[test]
    fn returns_nan_if_either_group_is_a_singleton() {
        for labels in [
            &[false, true][..],
            &[false, true, true][..],
            &[false, false, true][..],
        ] {
            let assay = [1.0, 3.0, 5.0];
            assert!(
                WelchT
                    .estimate(&AssayValues::new(
                        ArrayView1::from(&assay[..labels.len()]),
                        labels
                    ))
                    .is_nan()
            );
        }
    }

    #[test]
    fn empty_groups_return_nan() {
        for labels in [&[][..], &[false, false][..], &[true, true][..]] {
            let assay = [1.0, 3.0];
            assert!(
                WelchT
                    .estimate(&AssayValues::new(
                        ArrayView1::from(&assay[..labels.len()]),
                        labels
                    ))
                    .is_nan()
            );
        }
    }

    #[test]
    fn unequal_constant_groups_return_signed_infinity() {
        assert_eq!(
            WelchT.estimate(&AssayValues::new(
                array![0.0, 0.0, 1.0, 1.0].view(),
                &[false, false, true, true]
            )),
            f64::INFINITY
        );
        assert_eq!(
            WelchT.estimate(&AssayValues::new(
                array![1.0, 1.0, 0.0, 0.0].view(),
                &[false, false, true, true]
            )),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn equal_constant_groups_return_nan() {
        assert!(
            WelchT
                .estimate(&AssayValues::new(
                    array![1.0, 1.0, 1.0, 1.0].view(),
                    &[false, false, true, true]
                ))
                .is_nan()
        );
    }

    #[test]
    fn missing_measurements_can_leave_a_group_with_too_few_samples() {
        for index in 0..4 {
            let mut assay = array![1.0, 3.0, 5.0, 7.0];
            assay[index] = f64::NAN;
            assert!(
                WelchT
                    .estimate(&AssayValues::new(assay.view(), &[false, false, true, true]))
                    .is_nan()
            );
        }
    }

    #[test]
    fn omits_nan_from_means_variances_and_sample_sizes() {
        let measurements = array![1.0, f64::NAN, 3.0, 5.0, 7.0, 9.0];
        let assay = AssayValues::new(
            measurements.view(),
            &[false, false, false, true, true, true],
        );
        // Two valid measurements in the false group, three in the true group.
        let expected = 5.0 / (2.0_f64 / 2.0 + 4.0 / 3.0).sqrt();

        assert!((WelchT.estimate(&assay) - expected).abs() < 1e-12);
    }

    #[test]
    fn infinite_measurements_leave_variances_undefined() {
        for infinity in [f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                WelchT
                    .estimate(&AssayValues::new(
                        array![1.0, 3.0, 5.0, infinity].view(),
                        &[false, false, true, true]
                    ))
                    .is_nan()
            );
        }
    }
}
