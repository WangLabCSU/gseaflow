use super::pearson::correlation;
use super::{AssayValues, Measure};

/// Spearman correlation between measurements and continuous phenotype values.
/// Ties receive their average rank, including repeated infinities.
/// A NaN input, fewer than two pairs, or a constant vector produces NaN.
#[derive(Debug, Clone)]
pub struct Spearman;

impl Measure<f64> for Spearman {
    fn estimate(&self, assay: &AssayValues<'_, '_, f64>) -> f64 {
        let mut measurements = Vec::with_capacity(assay.array.len());
        let mut values = Vec::with_capacity(assay.values.len());
        for (index, (&value, &phenotype)) in assay.iter().enumerate() {
            // A missing observation makes the metric undefined; no samples are
            // dropped. Ranking NaN itself would produce a number instead.
            if value.is_nan() || phenotype.is_nan() {
                return f64::NAN;
            }
            measurements.push((index, value));
            values.push((index, phenotype));
        }
        let measurements = average_ranks(&mut measurements);
        let values = average_ranks(&mut values);
        correlation(measurements.iter().copied().zip(values.iter().copied()))
    }
}

fn average_ranks(values: &mut [(usize, f64)]) -> Vec<f64> {
    values.sort_unstable_by(|(_, a), (_, b)| a.total_cmp(b));
    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    while start < values.len() {
        let mut end = start + 1;
        // Numeric equality groups both signed zeros and repeated infinities.
        // Subtraction cannot identify tied infinities: infinity minus infinity
        // is NaN, so compare the values directly.
        while end < values.len() && values[end].1 == values[start].1 {
            end += 1;
        }
        let rank = (start as f64 + end as f64 + 1.0) / 2.0;
        for &(index, _) in &values[start..end] {
            ranks[index] = rank;
        }
        start = end;
    }
    ranks
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn ties_receive_average_ranks() {
        let measurements = array![10.0, 10.0, 30.0, 40.0];
        let assay = AssayValues::new(measurements.view(), &[1.0, 2.0, 2.0, 4.0]);
        // Ranks [1.5, 1.5, 3, 4] and [1, 2.5, 2.5, 4] have correlation 5/6.
        assert!((Spearman.estimate(&assay) - 5.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn a_missing_measurement_produces_nan() {
        let measurements = array![10.0, f64::NAN, 20.0, 30.0];
        let assay = AssayValues::new(measurements.view(), &[3.0, 100.0, 2.0, 1.0]);
        assert!(Spearman.estimate(&assay).is_nan());
    }

    #[test]
    fn constant_measurements_produce_nan() {
        let measurements = array![1.0, 1.0, 1.0];
        let assay = AssayValues::new(measurements.view(), &[1.0, 2.0, 3.0]);
        assert!(Spearman.estimate(&assay).is_nan());
    }

    #[test]
    fn average_ranks_group_repeated_infinities_and_signed_zeros() {
        let mut values = [
            (0, f64::INFINITY),
            (1, -0.0),
            (2, f64::NEG_INFINITY),
            (3, 0.0),
            (4, f64::INFINITY),
        ];
        assert_eq!(average_ranks(&mut values), [4.5, 2.5, 1.0, 2.5, 4.5]);
    }
}
