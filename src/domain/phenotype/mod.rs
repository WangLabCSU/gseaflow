//! Gene rankings from categorical and continuous phenotypes.

use ndarray::{ArrayView1, ArrayView2};
use rand::{Rng, seq::SliceRandom};

mod indexed;
mod measure;

pub use self::indexed::{IndexedRanking, IndexedStudy};
pub use self::measure::{
    Cosine, Euclidean, Log2Ratio, Manhattan, MeanDifference, Measure, MetricBinary,
    MetricContinuous, Pearson, Ratio, SignalToNoise, Spearman, TTest, WelchT,
};

use crate::domain::ranking::GeneRanking;
use crate::error::Error;

/// Computes gene rankings from measurements and phenotype values.
/// NaN metrics are omitted; the remaining values are ranked in stable descending
/// order, retaining infinities and repeated gene identities.
#[derive(Debug)]
pub struct PhenotypeStudy<'genes, 'values, 'array, G, T> {
    genes: &'genes [G],
    values: &'values [T],
    array: ArrayView2<'array, f64>,
}

impl<'genes, 'values, 'array, G, T> PhenotypeStudy<'genes, 'values, 'array, G, T> {
    /// Borrows genes, measurements and phenotypes.
    ///
    /// Rows of `array` follow `genes`; columns follow `values`.
    /// The matrix can have any layout.
    ///
    /// # Errors
    /// Returns an error if the row count differs from the number of genes
    /// or the column count differs from the number of phenotypes.
    pub fn new(
        genes: &'genes [G],
        values: &'values [T],
        array: ArrayView2<'array, f64>,
    ) -> Result<Self, Error> {
        if genes.len() != array.nrows() {
            return Err(Error::gene_count_mismatch(genes.len(), array.nrows()));
        }
        if values.len() != array.ncols() {
            return Err(Error::phenotype_count_mismatch(values.len(), array.ncols()));
        }
        Ok(Self {
            genes,
            values,
            array,
        })
    }

    /// Returns gene identities in measurement-row order.
    pub fn genes(&self) -> &'genes [G] {
        self.genes
    }

    /// Computes the observed ranking using `measure`, borrowing gene identities and owning the calculated metrics.
    pub fn ranking<M>(&self, measure: &M) -> GeneRanking<&'genes G>
    where
        M: Measure<T> + ?Sized,
    {
        self.ranking_with_values(self.values, measure)
    }

    /// Computes a ranking using `measure` with shuffled phenotypes.
    ///
    /// Shuffles a temporary copy of the phenotype values and advances `rng`.
    /// The source phenotypes are unchanged. The result borrows gene identities and owns its metrics.
    pub fn shuffle_ranking<M, R>(&self, measure: &M, rng: &mut R) -> GeneRanking<&'genes G>
    where
        M: Measure<T> + ?Sized,
        R: Rng + ?Sized,
        T: Clone,
    {
        let mut values = self.values.to_vec();
        values.shuffle(rng);
        self.ranking_with_values(&values, measure)
    }

    fn ranking_with_values<M>(&self, values: &[T], measure: &M) -> GeneRanking<&'genes G>
    where
        M: Measure<T> + ?Sized,
    {
        // Construction fixes one phenotype per matrix column. Both the original
        // phenotypes and their shuffled copy have that length, as does every row.
        let metrics = self
            .array
            .rows()
            .into_iter()
            .map(|array| measure.estimate(&AssayValues::new(array, values)));
        // Construction pairs each gene with one measurement row. Shuffling
        // phenotypes changes the comparison, but not that correspondence.
        self.genes.iter().zip(metrics).collect()
    }
}

impl<G, T> Clone for PhenotypeStudy<'_, '_, '_, G, T> {
    fn clone(&self) -> Self {
        Self {
            genes: self.genes,
            values: self.values,
            array: self.array,
        }
    }
}

/// Borrowed measurements and their corresponding phenotype values.
/// Each measurement has one phenotype: bool phenotypes identify two groups, while f64 phenotypes
/// describe a continuous phenotype.
/// A measure receives this view through [`Measure::estimate`].
#[derive(Debug, Clone)]
pub struct AssayValues<'array, 'values, T> {
    array: ArrayView1<'array, f64>,
    values: &'values [T],
}

impl<'array, 'values, T> AssayValues<'array, 'values, T> {
    /// Borrows measurements and their phenotypes in sample order.
    ///
    /// # Contract
    /// Each measurement must have one corresponding phenotype.
    fn new(array: ArrayView1<'array, f64>, values: &'values [T]) -> Self {
        Self { array, values }
    }

    /// Returns the phenotype values in sample order.
    pub fn values(&self) -> &'values [T] {
        self.values
    }

    /// Borrows the measurement view in sample order.
    pub fn array(&self) -> &ArrayView1<'array, f64> {
        &self.array
    }

    /// Iterates over borrowed `(value, phenotype)` pairs in sample order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&f64, &T)> + DoubleEndedIterator + Clone {
        self.array.iter().zip(self.values)
    }
}

impl AssayValues<'_, '_, bool> {
    /// Returns the mean of the false group, followed by the mean of the true group.
    /// Skips NaN measurements. A group with no remaining measurements has a NaN mean.
    pub fn means(&self) -> (f64, f64) {
        let mut sums = (0.0, 0.0);
        let mut counts = (0usize, 0usize);
        for (&value, &label) in self.iter().filter(|(value, _)| !value.is_nan()) {
            if label {
                sums.1 += value;
                counts.1 += 1;
            } else {
                sums.0 += value;
                counts.0 += 1;
            }
        }
        (sums.0 / counts.0 as f64, sums.1 / counts.1 as f64)
    }

    /// Returns the sum of the false group, followed by the sum of the true group.
    /// Skips NaN measurements. A group with no remaining measurements has a NaN sum.
    pub fn sums(&self) -> (f64, f64) {
        let mut sums = (0.0, 0.0);
        let mut seen = (false, false);
        for (&value, &label) in self.iter().filter(|(value, _)| !value.is_nan()) {
            if label {
                sums.1 += value;
                seen.1 = true;
            } else {
                sums.0 += value;
                seen.0 = true;
            }
        }
        if !seen.0 {
            sums.0 = f64::NAN;
        }
        if !seen.1 {
            sums.1 = f64::NAN;
        }
        sums
    }

    /// Returns the sample count of the false group, followed by that of the true group.
    /// Skips NaN measurements; infinite measurements are included.
    pub fn counts(&self) -> (usize, usize) {
        let mut counts = (0, 0);
        for (_, &label) in self.iter().filter(|(value, _)| !value.is_nan()) {
            if label {
                counts.1 += 1;
            } else {
                counts.0 += 1;
            }
        }
        counts
    }

    /// Returns each group's sum of squared deviations from its mean, false group first.
    /// Skips NaN measurements. A group with no remaining measurements has a NaN sum.
    pub fn squared_deviations(&self) -> (f64, f64) {
        self.squared_deviations_with_counts().0
    }

    /// Returns each group's sample standard deviation, false group first.
    /// Skips NaN measurements. A group with fewer than two remaining measurements
    /// has a NaN standard deviation.
    pub fn standard_deviations(&self) -> (f64, f64) {
        let (variance0, variance1) = self.variances();
        (variance0.sqrt(), variance1.sqrt())
    }

    /// Returns each group's sample variance, false group first.
    /// Uses n−1 as the divisor, where n is the group's non-NaN measurement count.
    /// A group with fewer than two remaining measurements has a NaN variance.
    pub fn variances(&self) -> (f64, f64) {
        let (squared_sums, counts) = self.squared_deviations_with_counts();
        (
            squared_sums.0 / counts.0.saturating_sub(1) as f64,
            squared_sums.1 / counts.1.saturating_sub(1) as f64,
        )
    }

    #[inline]
    fn squared_deviations_with_counts(&self) -> ((f64, f64), (usize, usize)) {
        let means = self.means();
        let mut squared_sums = (0.0, 0.0);
        let mut counts = (0, 0);
        for (&value, &label) in self.iter().filter(|(value, _)| !value.is_nan()) {
            if label {
                squared_sums.1 += (value - means.1).powi(2);
                counts.1 += 1;
            } else {
                squared_sums.0 += (value - means.0).powi(2);
                counts.0 += 1;
            }
        }
        if counts.0 == 0 {
            squared_sums.0 = f64::NAN;
        }
        if counts.1 == 0 {
            squared_sums.1 = f64::NAN;
        }
        (squared_sums, counts)
    }

    /// Returns each group's minimum measurement, false group first.
    /// Skips NaN measurements. A group with no remaining measurements has a NaN minimum.
    pub fn mins(&self) -> (f64, f64) {
        let mut minima = (f64::NAN, f64::NAN);
        for (&value, &label) in self.iter() {
            if label {
                minima.1 = minima.1.min(value);
            } else {
                minima.0 = minima.0.min(value);
            }
        }
        minima
    }

    /// Returns each group's maximum measurement, false group first.
    /// Skips NaN measurements. A group with no remaining measurements has a NaN maximum.
    pub fn maxs(&self) -> (f64, f64) {
        let mut maxima = (f64::NAN, f64::NAN);
        for (&value, &label) in self.iter() {
            if label {
                maxima.1 = maxima.1.max(value);
            } else {
                maxima.0 = maxima.0.max(value);
            }
        }
        maxima
    }

    /// Returns each group's median, false group first.
    /// Skips NaN measurements. For an even number of measurements, returns the
    /// arithmetic mean of the two middle values. An empty group has a NaN median.
    pub fn medians(&self) -> (f64, f64) {
        let mut groups = (Vec::new(), Vec::new());
        for (&value, &label) in self.iter().filter(|(value, _)| !value.is_nan()) {
            if label {
                groups.1.push(value);
            } else {
                groups.0.push(value);
            }
        }
        let mut medians = (f64::NAN, f64::NAN);
        for (group, median) in [
            (&mut groups.0, &mut medians.0),
            (&mut groups.1, &mut medians.1),
        ] {
            if group.is_empty() {
                continue;
            }
            let even = group.len() % 2 == 0;
            let middle = group.len() / 2;
            // NaN measurements were omitted, so all remaining pairs are comparable.
            let (lower, upper_middle, _) =
                group.select_nth_unstable_by(middle, |a, b| a.partial_cmp(b).unwrap());
            *median = *upper_middle;
            if even {
                let mut lower_middle = f64::NEG_INFINITY;
                for &value in lower.iter() {
                    lower_middle = lower_middle.max(value);
                }
                // The midpoint stays finite for finite middle values even when
                // adding them before dividing by two would overflow.
                *median = lower_middle.midpoint(*upper_middle);
            }
        }
        medians
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, array, s};
    use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};

    use super::*;

    #[test]
    fn assay_values_borrow_strided_measurements_and_their_labels() {
        let measurements = array![1.0, 99.0, 3.0, 99.0, 5.0, 99.0];
        let labels = [false, true, true];
        let values = AssayValues::new(measurements.slice(s![..;2]), &labels);

        assert_eq!(
            values.array().iter().copied().collect::<Vec<_>>(),
            [1.0, 3.0, 5.0]
        );
        assert_eq!(values.array().as_ptr(), measurements.as_ptr());
        assert_eq!(values.array().strides(), &[2]);
        assert!(std::ptr::eq(values.values(), labels.as_slice()));
    }

    #[test]
    fn assay_values_iter_keeps_labels_paired_with_strided_values_from_both_ends() {
        let measurements = array![1.0, 99.0, 3.0, 99.0];
        let labels = [false, true];
        let values = AssayValues::new(measurements.slice(s![..;2]), &labels);
        let mut iter = values.iter();

        assert_eq!(iter.len(), 2);
        assert_eq!(iter.next_back(), Some((&3.0, &true)));
        assert_eq!(iter.len(), 1);
        assert_eq!(iter.next(), Some((&1.0, &false)));
        assert_eq!(iter.next(), None);
    }

    #[test]
    fn means_return_false_then_true_group_averages() {
        let measurements = array![1.0, 3.0, 5.0, 7.0, 9.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true, true]);

        assert_eq!(values.means(), (2.0, 7.0));
    }

    #[test]
    fn means_are_nan_for_empty_groups() {
        let measurements = array![];
        let values = AssayValues::new(measurements.view(), &[]);

        let (mean0, mean1) = values.means();
        assert!(mean0.is_nan());
        assert!(mean1.is_nan());
    }

    #[test]
    fn means_preserve_singleton_groups() {
        let measurements = array![2.0, 5.0];
        let values = AssayValues::new(measurements.view(), &[false, true]);

        assert_eq!(values.means(), (2.0, 5.0));
    }

    #[test]
    fn means_preserve_small_differences_around_a_large_offset() {
        let measurements = array![1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0];
        let values = AssayValues::new(measurements.view(), &[false, false, false]);

        assert_eq!(values.means().0, 1e12 + 2.0);
    }

    #[test]
    fn means_retain_infinity_when_the_group_sum_overflows() {
        let measurements = array![f64::MAX, f64::MAX];
        let values = AssayValues::new(measurements.view(), &[true, true]);

        assert_eq!(values.means().1, f64::INFINITY);
    }

    #[test]
    fn means_skip_nan_measurements_when_averaging_each_group() {
        let measurements = array![1.0, f64::NAN, 3.0, 5.0, 7.0, f64::NAN];
        let values = AssayValues::new(
            measurements.view(),
            &[false, false, false, true, true, true],
        );

        assert_eq!(values.means(), (2.0, 6.0));
    }

    #[test]
    fn means_are_nan_for_groups_with_only_missing_measurements() {
        let measurements = array![f64::NAN, f64::NAN, 3.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true]);

        let (mean0, mean1) = values.means();
        assert!(mean0.is_nan());
        assert_eq!(mean1, 3.0);
    }

    #[test]
    fn means_retain_an_infinite_measurement() {
        let measurements = array![1.0, f64::INFINITY, 3.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true]);

        assert_eq!(values.means(), (f64::INFINITY, 3.0));
    }

    #[test]
    fn sums_follow_groups_and_respect_measurement_strides() {
        let measurements = array![1.0, 99.0, 3.0, 99.0, 5.0, 99.0];
        let values = AssayValues::new(measurements.slice(s![..;2]), &[true, false, true]);

        assert_eq!(values.sums(), (3.0, 6.0));
    }

    #[test]
    fn sums_are_nan_for_empty_groups() {
        let measurements = array![];
        let values = AssayValues::new(measurements.view(), &[]);

        let (sum0, sum1) = values.sums();
        assert!(sum0.is_nan());
        assert!(sum1.is_nan());
    }

    #[test]
    fn sums_skip_nan_and_retain_infinite_measurements() {
        let measurements = array![1.0, f64::NAN, 3.0, f64::INFINITY];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true]);

        assert_eq!(values.sums(), (1.0, f64::INFINITY));
    }

    #[test]
    fn sums_are_nan_for_groups_with_only_missing_measurements() {
        let measurements = array![f64::NAN, 3.0, f64::NAN];
        let values = AssayValues::new(measurements.view(), &[false, true, false]);

        let (sum0, sum1) = values.sums();
        assert!(sum0.is_nan());
        assert_eq!(sum1, 3.0);
    }

    #[test]
    fn sums_preserve_zero_from_nonempty_groups() {
        let measurements = array![1.0, -1.0, 5.0, -5.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true]);

        assert_eq!(values.sums(), (0.0, 0.0));
    }

    #[test]
    fn sums_preserve_nan_created_by_opposite_infinities() {
        let measurements = array![f64::INFINITY, f64::NEG_INFINITY, 3.0, 5.0];
        let values = AssayValues::new(measurements.view(), &[false, false, false, true]);

        let (sum0, sum1) = values.sums();
        assert!(sum0.is_nan());
        assert_eq!(sum1, 5.0);
    }

    #[test]
    fn counts_skip_nan_and_include_infinite_measurements() {
        let measurements = array![1.0, f64::NAN, 3.0, 5.0, f64::INFINITY];
        let values = AssayValues::new(measurements.view(), &[false, true, false, true, true]);

        assert_eq!(values.counts(), (2, 2));
    }

    #[test]
    fn counts_respect_measurement_strides_when_skipping_nan() {
        let measurements = array![1.0, 99.0, f64::NAN, 99.0, 3.0, 99.0];
        let values = AssayValues::new(measurements.slice(s![..;2]), &[false, true, false]);

        assert_eq!(values.counts(), (2, 0));
    }

    #[test]
    fn counts_are_zero_for_empty_groups() {
        let measurements = array![];
        let values = AssayValues::new(measurements.view(), &[]);

        assert_eq!(values.counts(), (0, 0));
    }

    #[test]
    fn squared_deviations_follow_each_groups_mean() {
        let measurements = array![1.0, 3.0, 5.0, 7.0, 9.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true, true]);

        assert_eq!(values.squared_deviations(), (2.0, 8.0));
    }

    #[test]
    fn squared_deviations_skip_missing_measurements_in_both_groups() {
        let measurements = array![1.0, f64::NAN, 3.0, 5.0, 7.0, f64::NAN, 9.0];
        let values = AssayValues::new(
            measurements.view(),
            &[false, false, false, true, true, true, true],
        );

        assert_eq!(values.squared_deviations(), (2.0, 8.0));
    }

    #[test]
    fn squared_deviations_preserve_variation_around_a_large_offset() {
        let measurements = array![1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0];
        let values = AssayValues::new(measurements.view(), &[false, false, false]);

        assert_eq!(values.squared_deviations().0, 2.0);
    }

    #[test]
    fn squared_deviations_are_nan_for_empty_groups() {
        let measurements = array![];
        let values = AssayValues::new(measurements.view(), &[]);

        let (sum0, sum1) = values.squared_deviations();
        assert!(sum0.is_nan());
        assert!(sum1.is_nan());
    }

    #[test]
    fn squared_deviations_are_nan_for_groups_with_only_missing_measurements() {
        let measurements = array![f64::NAN, f64::NAN, 3.0, 5.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true]);

        let (sum0, sum1) = values.squared_deviations();
        assert!(sum0.is_nan());
        assert_eq!(sum1, 2.0);
    }

    #[test]
    fn squared_deviations_preserve_zero_for_constant_nonempty_groups() {
        let measurements = array![2.0, 2.0, 5.0, 5.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true]);

        assert_eq!(values.squared_deviations(), (0.0, 0.0));
    }

    #[test]
    fn squared_deviations_respect_measurement_strides() {
        let measurements = array![1.0, 99.0, 5.0, 99.0, 3.0, 99.0, 9.0, 99.0];
        let values = AssayValues::new(measurements.slice(s![..;2]), &[false, true, false, true]);

        assert_eq!(values.squared_deviations(), (2.0, 8.0));
    }

    #[test]
    fn squared_deviations_propagate_an_infinite_measurement() {
        let measurements = array![1.0, f64::INFINITY, 3.0, 5.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true]);

        let (sum0, sum1) = values.squared_deviations();
        assert!(sum0.is_nan());
        assert_eq!(sum1, 2.0);
    }

    #[test]
    fn standard_deviations_return_the_square_roots_of_sample_variances() {
        let measurements = array![1.0, 3.0, 5.0, 7.0, 9.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true, true]);

        assert_eq!(values.standard_deviations(), (2.0_f64.sqrt(), 2.0));
    }

    #[test]
    fn standard_deviations_require_two_valid_measurements_in_each_group() {
        let measurements = array![f64::NAN, 5.0];
        let values = AssayValues::new(measurements.view(), &[false, true]);

        let (deviation0, deviation1) = values.standard_deviations();
        assert!(deviation0.is_nan());
        assert!(deviation1.is_nan());
    }

    #[test]
    fn variances_divide_each_centered_sum_by_its_sample_count_minus_one() {
        let measurements = array![1.0, 3.0, 5.0, 7.0, 9.0];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true, true]);

        assert_eq!(values.variances(), (2.0, 4.0));
    }

    #[test]
    fn variances_omit_nan_from_centered_sums_and_sample_counts() {
        let measurements = array![1.0, f64::NAN, 3.0, 5.0, 7.0, 9.0];
        let values = AssayValues::new(
            measurements.view(),
            &[false, false, false, true, true, true],
        );

        assert_eq!(values.variances(), (2.0, 4.0));
    }

    #[test]
    fn variances_require_two_valid_measurements_in_each_group() {
        let measurements = array![f64::NAN, 5.0];
        let values = AssayValues::new(measurements.view(), &[false, true]);

        let (variance0, variance1) = values.variances();
        assert!(variance0.is_nan());
        assert!(variance1.is_nan());
    }

    #[test]
    fn mins_skip_nan_and_retain_infinite_measurements() {
        let measurements = array![f64::NAN, 3.0, f64::NEG_INFINITY, f64::INFINITY, 7.0, 2.0];
        let values = AssayValues::new(
            measurements.view(),
            &[false, false, false, true, true, true],
        );

        assert_eq!(values.mins(), (f64::NEG_INFINITY, 2.0));
    }

    #[test]
    fn mins_are_nan_for_empty_or_all_missing_groups() {
        let measurements = array![f64::NAN];
        let values = AssayValues::new(measurements.view(), &[false]);

        let (minimum0, minimum1) = values.mins();
        assert!(minimum0.is_nan());
        assert!(minimum1.is_nan());
    }

    #[test]
    fn maxs_skip_nan_and_retain_infinite_measurements() {
        let measurements = array![f64::NAN, 3.0, f64::NEG_INFINITY, f64::INFINITY, 7.0, 2.0];
        let values = AssayValues::new(
            measurements.view(),
            &[false, false, false, true, true, true],
        );

        assert_eq!(values.maxs(), (3.0, f64::INFINITY));
    }

    #[test]
    fn maxs_are_nan_for_empty_or_all_missing_groups() {
        let measurements = array![f64::NAN];
        let values = AssayValues::new(measurements.view(), &[false]);

        let (maximum0, maximum1) = values.maxs();
        assert!(maximum0.is_nan());
        assert!(maximum1.is_nan());
    }

    #[test]
    fn medians_handle_odd_and_even_group_sizes_after_skipping_nan() {
        let measurements = array![9.0, 10.0, 1.0, 2.0, f64::NAN, 8.0, 5.0, 4.0];
        let values = AssayValues::new(
            measurements.view(),
            &[false, true, false, true, false, true, false, true],
        );

        assert_eq!(values.medians(), (5.0, 6.0));
    }

    #[test]
    fn medians_of_equal_finite_extremes_do_not_overflow() {
        let measurements = array![f64::MAX, f64::MAX, -f64::MAX, -f64::MAX];
        let values = AssayValues::new(measurements.view(), &[false, false, true, true]);

        assert_eq!(values.medians(), (f64::MAX, -f64::MAX));
    }

    #[test]
    fn medians_are_nan_for_empty_or_all_missing_groups() {
        let measurements = array![f64::NAN];
        let values = AssayValues::new(measurements.view(), &[false]);

        let (median0, median1) = values.medians();
        assert!(median0.is_nan());
        assert!(median1.is_nan());
    }

    #[test]
    fn medians_include_infinite_measurements_in_the_order() {
        let measurements = array![
            f64::NEG_INFINITY,
            3.0,
            f64::INFINITY,
            f64::INFINITY,
            f64::INFINITY
        ];
        let values = AssayValues::new(measurements.view(), &[false, false, false, true, true]);

        assert_eq!(values.medians(), (3.0, f64::INFINITY));
    }

    #[test]
    fn ranking_keeps_genes_attached_to_their_measurement_rows() {
        let genes = ["9", "3", "7"].map(String::from);
        let values = array![
            [1.0, 3.0, 5.0, 7.0],
            [8.0, 10.0, 2.0, 4.0],
            [0.0, 2.0, 2.0, 4.0]
        ];
        let study =
            PhenotypeStudy::new(&genes, &[false, false, true, true], values.view()).unwrap();
        let ranking = study.ranking(&MeanDifference);
        assert_eq!(
            ranking.genes(),
            ["9", "7", "3"].map(String::from).each_ref()
        );
        assert_eq!(ranking.metrics(), [4.0, 2.0, -6.0]);
    }

    #[test]
    fn ranking_uses_logical_rows_of_a_column_major_matrix() {
        let genes = [String::from("9"), String::from("3")];
        let values = array![[1.0, 8.0], [3.0, 10.0], [5.0, 2.0], [7.0, 4.0]].reversed_axes();
        let study =
            PhenotypeStudy::new(&genes, &[false, false, true, true], values.view()).unwrap();
        assert!(!study.array.is_standard_layout());
        let ranking = study.ranking(&MeanDifference);
        assert_eq!(ranking.genes(), genes.each_ref());
        assert_eq!(ranking.metrics(), [4.0, -6.0]);
    }

    #[test]
    fn undefined_metrics_remove_only_their_corresponding_genes() {
        let genes = ["0", "1", "2", "3"].map(String::from);
        let values = array![[1.0, 1.0], [0.0, 1.0], [1.0, 0.0], [f64::NAN, 1.0]];
        let study = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let ranking = study.ranking(&MeanDifference);
        assert_eq!(
            ranking.genes(),
            ["1", "0", "2"].map(String::from).each_ref()
        );
        assert_eq!(ranking.metrics(), [1.0, 0.0, -1.0]);
    }

    #[test]
    fn infinite_comparisons_keep_their_genes_and_signs() {
        let genes = ["0", "1", "2"].map(String::from);
        let values = array![
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0]
        ];
        let study =
            PhenotypeStudy::new(&genes, &[false, false, true, true], values.view()).unwrap();
        let ranking = study.ranking(&WelchT);
        assert_eq!(
            ranking.genes(),
            [String::from("1"), String::from("2")].each_ref()
        );
        assert_eq!(ranking.metrics(), [f64::INFINITY, f64::NEG_INFINITY]);
    }

    #[test]
    fn repeated_permutations_keep_the_source_labels() {
        let genes = [String::from("9"), String::from("3")];
        let values = array![[1.0, 3.0, 5.0, 7.0], [7.0, 5.0, 3.0, 1.0]];
        let labels = [false, false, true, true];
        let study = PhenotypeStudy::new(&genes, &labels, values.view()).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut reference_rng = rng.clone();
        for _ in 0..32 {
            let mut shuffled = labels;
            shuffled.shuffle(&mut reference_rng);
            let expected: f64 = values
                .row(0)
                .iter()
                .zip(shuffled)
                .map(|(&value, label)| if label { value / 2.0 } else { -value / 2.0 })
                .sum();
            let ranking = study.shuffle_ranking(&MeanDifference, &mut rng);
            let expected_genes = if expected >= 0.0 { [9, 3] } else { [3, 9] };
            assert_eq!(
                ranking.genes(),
                expected_genes.map(|index| index.to_string()).each_ref()
            );
            assert_eq!(ranking.metrics(), [expected.abs(), -expected.abs()]);
        }
        assert_eq!(study.values, labels);
        assert_eq!(study.ranking(&MeanDifference).metrics(), [4.0, -4.0]);
        assert_eq!(rng.random::<u64>(), reference_rng.random::<u64>());
    }

    #[test]
    fn shuffle_ranking_uses_the_selected_measure() {
        let genes = [String::from("0")];
        let values = array![[5.0, 5.0, 5.0, 5.0]];
        let labels = [false, false, true, true];
        let mean = PhenotypeStudy::new(&genes, &labels, values.view()).unwrap();
        let welch = PhenotypeStudy::new(&genes, &labels, values.view()).unwrap();
        let mut mean_rng = ChaCha8Rng::seed_from_u64(17);
        let mut welch_rng = mean_rng.clone();
        assert_eq!(
            mean.shuffle_ranking(&MeanDifference, &mut mean_rng)
                .metrics(),
            [0.0]
        );
        assert!(
            welch
                .shuffle_ranking(&WelchT, &mut welch_rng)
                .metrics()
                .is_empty()
        );
        assert_eq!(mean_rng.random::<u64>(), welch_rng.random::<u64>());
    }

    #[test]
    fn gene_count_must_match_matrix_rows() {
        let genes = [String::from("0")];
        let values = Array2::zeros((2, 2));
        let error = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "cannot match genes (1) to measurement rows (2)"
        );
    }

    #[test]
    fn label_count_must_match_matrix_columns() {
        let genes = [String::from("0")];
        let values = Array2::ones((1, 3));
        let error = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "cannot match phenotypes (2) to measurement columns (3)"
        );
    }

    #[test]
    fn group_sizes_are_left_to_the_comparison() {
        let genes = [String::from("0")];
        let values = array![[1.0, 3.0]];
        let singleton = PhenotypeStudy::new(&genes, &[false, true], values.view()).unwrap();
        let empty = PhenotypeStudy::new(&genes, &[false, false], values.view()).unwrap();
        assert_eq!(singleton.ranking(&MeanDifference).metrics(), [2.0]);
        assert!(empty.ranking(&MeanDifference).metrics().is_empty());
    }

    #[test]
    fn zero_samples_leave_all_undefined_rows_out_of_the_ranking() {
        let genes = [String::from("0"), String::from("1")];
        let values = Array2::zeros((2, 0));
        let study = PhenotypeStudy::new(&genes, &[], values.view()).unwrap();
        assert!(study.ranking(&MeanDifference).metrics().is_empty());
    }

    #[test]
    fn ranking_keeps_repeated_identities_in_measurement_row_order_for_ties() {
        let genes = ["2", "0", "2"].map(String::from);
        let labels = [false, false, true, true];
        let values = array![
            [1.0, 3.0, 5.0, 7.0],
            [8.0, 10.0, 2.0, 4.0],
            [0.0, 2.0, 4.0, 6.0]
        ];
        let study = PhenotypeStudy::new(&genes, &labels, values.view()).unwrap();
        let ranking = study.ranking(&MeanDifference);
        assert_eq!(
            ranking.genes(),
            ["2", "2", "0"].map(String::from).each_ref()
        );
        assert_eq!(ranking.metrics(), [4.0, 4.0, -6.0]);
    }

    #[test]
    fn genes_with_undefined_observed_metrics_can_return_in_shuffle_rankings() {
        struct FirstLabel;
        impl Measure<bool> for FirstLabel {
            fn estimate(&self, values: &AssayValues<'_, '_, bool>) -> f64 {
                if values.values[0] {
                    values.array[0]
                } else {
                    f64::NAN
                }
            }
        }
        let genes = [String::from("8")];
        let labels = [false, true];
        let values = array![[5.0, 7.0]];
        let study = PhenotypeStudy::new(&genes, &labels, values.view()).unwrap();
        assert!(study.ranking(&FirstLabel).metrics().is_empty());

        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut recovered = false;
        for _ in 0..32 {
            let ranking = study.shuffle_ranking(&FirstLabel, &mut rng);
            if !ranking.is_empty() {
                assert_eq!(ranking.genes(), genes.each_ref());
                assert_eq!(ranking.metrics(), [5.0]);
                recovered = true;
            }
        }
        assert!(recovered);
        assert!(study.ranking(&FirstLabel).metrics().is_empty());
    }

    #[test]
    fn empty_measurement_inputs_produce_empty_observed_and_shuffle_rankings() {
        let labels = [false, true];
        let values = Array2::zeros((0, 2));
        let study = PhenotypeStudy::<u64, _>::new(&[], &labels, values.view()).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        for ranking in [
            study.ranking(&MeanDifference),
            study.shuffle_ranking(&MeanDifference, &mut rng),
        ] {
            assert!(ranking.is_empty());
        }
    }
}
