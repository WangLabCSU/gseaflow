use super::{AssayValues, Measure};

/// Pearson correlation between measurements and continuous phenotype values.
/// Measurements and phenotypes participate unchanged. A NaN input, fewer than
/// two pairs, or a constant vector produces NaN.
#[derive(Debug, Clone)]
pub struct Pearson;

impl Measure<f64> for Pearson {
    fn estimate(&self, assay: &AssayValues<'_, '_, f64>) -> f64 {
        correlation(assay.iter().map(|(&value, &phenotype)| (value, phenotype)))
    }
}

pub(super) fn correlation(pairs: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    let mut mean_x = 0.0;
    let mut mean_y = 0.0;
    // Update each mean without summing all measurements first, which could
    // overflow even when the mean is representable. This does not prevent
    // overflow in differences or centered products for extreme magnitudes.
    for (index, (value, phenotype)) in pairs.clone().enumerate() {
        let count = (index + 1) as f64;
        mean_x += (value - mean_x) / count;
        mean_y += (phenotype - mean_y) / count;
    }
    // Center first to avoid subtracting two large raw sums of squares.
    // The common sample-variance divisor cancels from the correlation.
    let (cross, squares_x, squares_y) = pairs.fold(
        (0.0, 0.0, 0.0),
        |(cross, squares_x, squares_y), (value, phenotype)| {
            let x = value - mean_x;
            let y = phenotype - mean_y;
            (cross + x * y, squares_x + x * x, squares_y + y * y)
        },
    );
    cross / (squares_x.sqrt() * squares_y.sqrt())
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn a_missing_value_produces_nan() {
        let measurements = array![1.0, 99.0, f64::NAN, 2.0, 3.0];
        let values = [6.0, f64::NAN, 99.0, 4.0, 2.0];
        let assay = AssayValues::new(measurements.view(), &values);
        assert!(Pearson.estimate(&assay).is_nan());
    }

    #[test]
    fn correlation_preserves_small_variation_around_a_large_offset() {
        let pairs = [(1e12 + 1.0, 2.0), (1e12 + 2.0, 4.0), (1e12 + 3.0, 6.0)];
        assert!((correlation(pairs.into_iter()) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn constant_vectors_have_undefined_correlation() {
        let pairs = [(1.0, 2.0), (1.0, 4.0)];
        assert!(correlation(pairs.into_iter()).is_nan());
    }

    #[test]
    fn fewer_than_two_pairs_have_undefined_correlation() {
        assert!(correlation([].into_iter()).is_nan());
        assert!(correlation([(1.0, 2.0)].into_iter()).is_nan());
    }
}
