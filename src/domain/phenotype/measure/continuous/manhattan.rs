use super::{AssayValues, Measure};

/// Manhattan distance between measurements and continuous phenotype values.
/// Inputs participate unchanged. A NaN input produces NaN; an empty input produces zero.
#[derive(Debug, Clone)]
pub struct Manhattan;

impl Measure<f64> for Manhattan {
    fn estimate(&self, assay: &AssayValues<'_, '_, f64>) -> f64 {
        assay
            .iter()
            .map(|(&value, &phenotype)| (value, phenotype))
            .map(|(x, y)| (x - y).abs())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn distance_sums_absolute_differences() {
        let measurements = array![4.0, -2.0];
        let assay = AssayValues::new(measurements.view(), &[1.0, 2.0]);
        assert_eq!(Manhattan.estimate(&assay), 7.0);
    }

    #[test]
    fn a_missing_value_produces_nan() {
        let measurements = array![f64::NAN, 2.0];
        let assay = AssayValues::new(measurements.view(), &[1.0, f64::NAN]);
        assert!(Manhattan.estimate(&assay).is_nan());
    }
}
