use super::{AssayValues, Measure};

/// Euclidean distance between measurements and continuous phenotype values.
/// Inputs participate unchanged. A NaN input produces NaN; an empty input produces zero.
#[derive(Debug, Clone)]
pub struct Euclidean;

impl Measure<f64> for Euclidean {
    fn estimate(&self, assay: &AssayValues<'_, '_, f64>) -> f64 {
        assay
            .iter()
            .map(|(&value, &phenotype)| (value, phenotype))
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn distance_is_the_square_root_of_squared_differences() {
        let measurements = array![4.0, 6.0];
        let assay = AssayValues::new(measurements.view(), &[1.0, 2.0]);
        assert_eq!(Euclidean.estimate(&assay), 5.0);
    }

    #[test]
    fn a_missing_value_produces_nan() {
        let measurements = array![f64::NAN, 2.0];
        let assay = AssayValues::new(measurements.view(), &[1.0, f64::NAN]);
        assert!(Euclidean.estimate(&assay).is_nan());
    }
}
