use super::{AssayValues, Measure};

/// Cosine distance, `1 - dot(x, y) / (norm(x) * norm(y))`, as used by Java GSEA.
/// Inputs participate unchanged. A NaN input, an empty input, or a zero vector
/// produces NaN. Rounding can leave a small nonzero distance for identical directions.
#[derive(Debug, Clone)]
pub struct Cosine;

impl Measure<f64> for Cosine {
    fn estimate(&self, assay: &AssayValues<'_, '_, f64>) -> f64 {
        let (product, squares_x, squares_y) = assay
            .iter()
            .map(|(&value, &phenotype)| (value, phenotype))
            .fold(
                (0.0, 0.0, 0.0),
                |(product, squares_x, squares_y), (x, y)| {
                    (product + x * y, squares_x + x * x, squares_y + y * y)
                },
            );
        1.0 - product / (squares_x.sqrt() * squares_y.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn opposite_directions_have_distance_two() {
        let measurements = array![3.0, 4.0];
        let assay = AssayValues::new(measurements.view(), &[-3.0, -4.0]);
        assert_eq!(Cosine.estimate(&assay), 2.0);
    }

    #[test]
    fn a_missing_measurement_produces_nan() {
        let measurements = array![3.0, f64::NAN, 4.0];
        let assay = AssayValues::new(measurements.view(), &[3.0, 100.0, 4.0]);
        assert!(Cosine.estimate(&assay).is_nan());
    }

    #[test]
    fn zero_norm_produces_nan() {
        let measurements = array![0.0, 0.0];
        let assay = AssayValues::new(measurements.view(), &[1.0, 2.0]);
        assert!(Cosine.estimate(&assay).is_nan());
    }
}
