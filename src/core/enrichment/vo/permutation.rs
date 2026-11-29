/// Methods for permuting genes relative to ranking metric values.
///
/// Metric values and weights stay fixed. Let `N` be the number of ranked entries
/// after NaN metrics are omitted, and `k` the number of those entries belonging
/// to a particular gene set. Every method preserves `k`; members absent from
/// the ranking do not count. Repeated gene identifiers count as separate entries.
///
/// One round generates a random sample for every gene set. Each method gives
/// every subset of `k` ranked entries the same chance of selection, so the
/// null distributions for individual gene sets agree. The dependence between
/// gene sets differs, which affects joint statistics such as FDR and FWER.
///
/// Each round draws afresh. A sample can recur in later rounds; these methods
/// do not enumerate all possible permutations.
///
/// Defaults to [`Self::Shuffle`].
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum GenePermutation {
    /// Uses an independent gene permutation for each gene set.
    ///
    /// # Sampling
    ///
    /// For each gene set, draw `k` distinct entries uniformly from the full ranking,
    /// without replacement. Score the selected entries in ranking order using
    /// the unchanged metric values and weights. This gives the same sample
    /// distribution as independently permuting all genes for that gene set.
    ///
    /// Each gene set draws from all `N` entries, including entries selected for other
    /// gene sets. Thus samples may overlap, but their original intersections are not
    /// preserved. Equal `k` does not require equal samples or scores.
    ///
    /// The following example shows one possible round.
    ///
    /// ```text
    /// Ranking: [A, B, C, D, E, F]
    ///
    /// Gene set    Observed members    k    Sample in ranking order
    /// S1          {A, C}              2    [B, F]
    /// S2          {C, E, F}           3    [A, C, D]
    /// ```
    ///
    /// The observed gene sets share `C`; the two samples in this round share no entry.
    Redrawn,
    /// Uses the same gene permutation for every gene set, preserving their intersections.
    ///
    /// # Sampling
    ///
    /// Draw one uniform permutation of all `N` ranked entries. Reassign genes to
    /// ranking positions according to that permutation, leaving the metric value
    /// at each position unchanged. Use this same assignment to score every gene set.
    ///
    /// Each gene set retains its members. A gene shared by multiple gene sets moves
    /// to the same new position in all of them, so their intersection sizes are
    /// preserved. No two entries move to the same position.
    ///
    /// The following example shows one possible round.
    ///
    /// ```text
    /// Ranking position:    0  1  2  3  4  5
    /// Metric value:        6  5  4  3  2  1
    /// Observed genes:      A  B  C  D  E  F
    /// Permuted genes:      D  A  F  C  B  E
    ///
    /// Gene set    Members      Observed positions    Permuted positions
    /// S1          {A, C}       [0, 2]                [1, 3]
    /// S2          {C, E, F}    [2, 4, 5]             [2, 3, 5]
    /// ```
    ///
    /// Both gene sets still share `C`, now at position 3. A new common permutation
    /// is drawn in the next round.
    #[default]
    Shuffle,
    /// Uses prefixes of one shared random gene order to generate random gene sets.
    ///
    /// This follows the shared-prefix sampling scheme used by fgsea,
    /// described in [Korotkevich et al., *Fast gene set enrichment analysis*](https://www.biorxiv.org/content/10.1101/060012v2).
    ///
    /// # Sampling
    ///
    /// Let `K` be the largest `k` among the gene sets. Once per round, draw `K`
    /// distinct entries uniformly from the full ranking without replacement,
    /// keeping their random draw order. A gene set with `k` ranked members uses the
    /// first `k` drawn entries. Score that sample in ranking order with the
    /// unchanged metric values and weights.
    ///
    /// In the following example, one shared draw produces all of the samples.
    ///
    /// ```text
    /// Ranking:    [A, B, C, D, E, F]
    /// Draw order: [D, A, F]
    ///
    /// k    Selected prefix    Sample in ranking order
    /// 1    [D]                [D]
    /// 2    [D, A]             [A, D]
    /// 3    [D, A, F]          [A, D, F]
    /// ```
    ///
    /// Prefixes are selected before arranging the samples in ranking order.
    /// Sorting the entire draw first would favor genes near the ranking's top
    /// for smaller gene sets. The random draw order instead makes every subset of
    /// `k` entries equally likely, as in [`Self::Redrawn`].
    ///
    /// Within a round, equal `k` gives identical samples and scores, and smaller
    /// samples are contained in larger ones. Original gene set intersections
    /// are not preserved. The next round uses a new shared draw.
    Prefix,
}

/// Methods for permuting phenotypes across samples.
///
/// Ranking metrics are recalculated after each permutation.
/// Defaults to [`Self::Shuffle`].
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum PhenotypePermutation {
    /// Shuffles phenotypes among all samples.
    ///
    /// # Sampling
    ///
    /// Once per round, draw a uniform permutation of the samples and reassign
    /// their phenotype values accordingly. Every original phenotype value is
    /// used once. Measurement columns stay fixed, and every gene uses the same
    /// reassigned phenotypes to calculate its metric.
    ///
    /// For binary phenotypes, this preserves group sizes while changing which
    /// samples belong to each group. For continuous phenotypes, it preserves
    /// the values while changing which sample each value describes.
    ///
    /// The following example applies the same sample permutation to binary and
    /// continuous phenotypes.
    ///
    /// ```text
    /// Sample:                  S1     S2     S3     S4
    /// Phenotype taken from:    S3     S1     S4     S2
    ///
    /// Binary, before:          false  false  true   true
    /// Binary, after:           true   false  true   false
    ///
    /// Continuous, before:      0.2    0.5    1.1    2.0
    /// Continuous, after:       1.1    0.2    2.0    0.5
    /// ```
    ///
    /// Recalculate all gene metrics, omit NaN metrics, rank the remaining genes,
    /// and score every gene set against that ranking. Ranking length and matched
    /// member counts can therefore differ from the observed ranking. The next
    /// round uses a new sample permutation; an earlier assignment may recur.
    #[default]
    Shuffle,
}

/// The permutation method used to generate null enrichment scores.
///
/// # Examples
///
/// ```
/// use gseaflow::{GenePermutation, Permutation};
///
/// let permutation: Permutation = GenePermutation::Shuffle.into();
/// assert_eq!(permutation, Permutation::Gene(GenePermutation::Shuffle));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum Permutation {
    /// Permutes genes relative to the observed ranking metric values.
    Gene(GenePermutation),
    /// Permutes phenotypes across samples and recalculates the ranking metrics.
    Phenotype(PhenotypePermutation),
}

impl From<GenePermutation> for Permutation {
    fn from(permutation: GenePermutation) -> Self {
        Self::Gene(permutation)
    }
}

impl From<PhenotypePermutation> for Permutation {
    fn from(permutation: PhenotypePermutation) -> Self {
        Self::Phenotype(permutation)
    }
}
