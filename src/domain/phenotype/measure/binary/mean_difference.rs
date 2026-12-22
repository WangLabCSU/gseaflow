use super::{AssayValues, Measure};

/// Mean of the true-labelled group minus mean of the false-labelled group.
/// Skips NaN measurements. A group with no remaining measurements produces NaN.
#[derive(Debug, Clone)]
pub struct MeanDifference;

impl Measure<bool> for MeanDifference {
    fn estimate(&self, assay: &AssayValues<'_, '_, bool>) -> f64 {
        let (mean0, mean1) = assay.means();
        mean1 - mean0
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{ArrayView1, array};

    use super::*;

    #[test]
    fn subtracts_false_group_mean_from_true_group_mean() {
        assert_eq!(
            MeanDifference.estimate(&AssayValues::new(
                array![1.0, 3.0, 5.0, 7.0].view(),
                &[false, false, true, true]
            )),
            4.0
        );
    }

    #[test]
    fn accepts_one_sample_per_group() {
        assert_eq!(
            MeanDifference.estimate(&AssayValues::new(array![1.0, 3.0].view(), &[false, true])),
            2.0
        );
    }

    #[test]
    fn accepts_a_singleton_against_a_larger_group() {
        assert_eq!(
            MeanDifference.estimate(&AssayValues::new(
                array![1.0, 3.0, 5.0].view(),
                &[false, true, true]
            )),
            3.0
        );
    }

    #[test]
    fn empty_groups_return_nan() {
        for labels in [&[][..], &[false, false][..], &[true, true][..]] {
            let assay = [1.0, 3.0];
            assert!(
                MeanDifference
                    .estimate(&AssayValues::new(
                        ArrayView1::from(&assay[..labels.len()]),
                        labels
                    ))
                    .is_nan()
            );
        }
    }

    #[test]
    fn nan_measurements_are_omitted_from_group_means() {
        let measurements = array![1.0, 3.0, f64::NAN, 5.0, 7.0, f64::NAN];
        let assay = AssayValues::new(
            measurements.view(),
            &[false, false, false, true, true, true],
        );

        assert_eq!(MeanDifference.estimate(&assay), 4.0);
    }

    #[test]
    fn a_group_with_only_missing_measurements_returns_nan() {
        let measurements = array![f64::NAN, f64::NAN, 5.0, 7.0];
        let assay = AssayValues::new(measurements.view(), &[false, false, true, true]);

        assert!(MeanDifference.estimate(&assay).is_nan());
    }

    #[test]
    fn retains_an_infinite_group_mean_in_the_difference() {
        for infinity in [f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                MeanDifference.estimate(&AssayValues::new(
                    array![1.0, 3.0, 5.0, infinity].view(),
                    &[false, false, true, true]
                )),
                infinity
            );
        }
    }
}
