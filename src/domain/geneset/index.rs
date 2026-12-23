//! Reuses gene set matching across rankings of a fixed gene sequence.
//!
//! When metrics change across rankings, gene order and NaN omissions can change
//! while gene identities and gene set memberships stay fixed. Project gene sets
//! once into a [`GeneSetIndex`], then pair the index with each ranking.

use std::borrow::Borrow;
use std::hash::Hash;

use rustc_hash::FxHashMap as HashMap;

use super::GeneSet;

/// Gene set membership over a fixed source gene sequence.
///
/// Each call to [`Self::project`] or [`Self::project_set`] assigns the next gene
/// set number. Query [`Self::memberships`] with a gene identity to find those gene
/// set numbers, even when a later ranking moves or omits other genes. Matching
/// records identities; the positions in a particular ranking are determined when
/// that ranking is used.
///
/// For source genes `[A, B, A, C]`, projecting `{A, C}` followed by `{A, B}`
/// gives memberships `A -> [0, 1]`, `B -> [1]`, `C -> [0]`. Both gene set sizes are 3
/// because the two occurrences of A count separately in the source sequence.
/// Duplicate members within a single projected gene set are counted once.
/// This object borrows the source genes and does not retain the input gene sets.
#[derive(Debug)]
pub struct GeneSetIndex<'genes, G> {
    // Each identity maps to (occurrences in genes, projected set numbers).
    // Counting occurrences once avoids duplicating a set number for repeated IDs.
    memberships: HashMap<&'genes G, (usize, Vec<usize>)>,
    // Counts refer to the full source sequence. A ranking that drops NaN metrics
    // can have fewer hits; these counts still provide sufficient initial capacity.
    set_sizes: Vec<usize>,
}

impl<'genes, G: Eq + Hash> GeneSetIndex<'genes, G> {
    /// Indexes `genes`, initially without any projected gene sets.
    pub fn new(genes: &'genes [G]) -> Self {
        let mut memberships: HashMap<&G, (usize, Vec<usize>)> = HashMap::default();
        for gene in genes {
            memberships.entry(gene).or_default().0 += 1;
        }
        Self {
            memberships,
            set_sizes: Vec::new(),
        }
    }

    /// Records a gene set's membership for identities in the fixed gene sequence.
    ///
    /// Each call adds a gene set in call order, including empty or repeated gene sets.
    /// Duplicate members within `members` are deduplicated automatically; repeated
    /// gene identities in the source sequence count separately at their respective indices.
    /// Members are matched through `Borrow<G>`.
    /// The input sequence is not retained or borrowed after this call.
    pub fn project<M>(&mut self, members: impl IntoIterator<Item = M>)
    where
        M: Borrow<G>,
    {
        let set = self.set_sizes.len();
        let mut size = 0;
        for member in members {
            self.record_member(member.borrow(), set, &mut size);
        }
        self.set_sizes.push(size);
    }

    /// Records a labelled [`GeneSet`] and returns its owned label.
    pub fn project_set(&mut self, geneset: impl GeneSet<G>) -> String {
        let id = geneset.id().to_owned();
        let set = self.set_sizes.len();
        let mut size = 0;
        geneset.visit_members(|member| self.record_member(member, set, &mut size));
        self.set_sizes.push(size);
        id
    }

    #[inline]
    fn record_member(&mut self, member: &G, set: usize, size: &mut usize) {
        // get_mut<Q> accepts &Q, with:
        //   K = &'genes G (the stored key type)
        //   K: Borrow<Q>  (the lookup requirement)
        //   Q = G        (member.borrow() returns &G under M: Borrow<G>)
        // Thus the key must satisfy &'genes G: Borrow<G>, which std provides
        // through impl<T: ?Sized> Borrow<T> for &T.
        if let Some((count, sets)) = self.memberships.get_mut(member)
            && sets.last() != Some(&set)
        {
            *size += *count;
            sets.push(set);
        }
    }

    /// Returns the number of projected gene sets.
    pub fn set_count(&self) -> usize {
        self.set_sizes.len()
    }

    /// Returns matched source-position counts in projection order.
    /// Repeated identities contribute once per occurrence in the source sequence.
    /// A ranking that omits genes can have fewer hits than these source counts.
    pub fn set_sizes(&self) -> &[usize] {
        &self.set_sizes
    }

    /// Returns indices of the projected gene sets containing `gene`.
    /// Returned indices refer to the order of calls to [`Self::project`].
    /// Genes outside the fixed sequence have no recorded memberships.
    pub fn memberships(&self, gene: &G) -> &[usize] {
        self.memberships
            .get(gene)
            .map_or(&[], |(_, sets)| sets.as_slice())
    }
}

impl<G> Clone for GeneSetIndex<'_, G> {
    fn clone(&self) -> Self {
        Self {
            memberships: self.memberships.clone(),
            set_sizes: self.set_sizes.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_indexes_fixed_genes_without_projecting_any_sets() {
        let genes = ["2", "0", "2"].map(String::from);
        let index = GeneSetIndex::new(&genes);
        assert!(index.set_sizes().is_empty());
        for gene in &genes {
            assert!(index.memberships(gene).is_empty());
        }
    }

    #[test]
    fn index_projects_custom_members_through_borrow() {
        #[derive(PartialEq, Eq, Hash)]
        struct Accession(u64);

        impl Borrow<u64> for Accession {
            fn borrow(&self) -> &u64 {
                &self.0
            }
        }

        let genes = [101_u64, 102, 101];
        let mut index = GeneSetIndex::new(&genes);

        index.project([Accession(101)]);

        assert_eq!(index.set_sizes(), [2]);
        assert_eq!(index.memberships(&101), [0]);
        assert_eq!(index.memberships(&102), []);
    }

    #[test]
    fn project_deduplicates_repeated_members_within_one_set() {
        let genes = ["A", "B", "A"];
        let mut index = GeneSetIndex::new(&genes);

        index.project(["A", "A", "B", "A"]);

        assert_eq!(index.set_sizes(), [3]);
        assert_eq!(index.memberships(&"A"), [0]);
        assert_eq!(index.memberships(&"B"), [0]);
    }

    #[test]
    fn later_projections_append_memberships_without_changing_previous_sets() {
        let genes = ["0", "1", "2"].map(String::from);
        let mut index = GeneSetIndex::new(&genes);
        index.project([String::from("0"), String::from("1")]);
        assert_eq!(index.set_sizes(), [2]);
        assert_eq!(index.memberships(&String::from("0")), [0]);
        assert_eq!(index.memberships(&String::from("1")), [0]);
        assert!(index.memberships(&String::from("2")).is_empty());

        index.project([String::from("1"), String::from("2")]);
        assert_eq!(index.set_sizes(), [2, 2]);
        assert_eq!(index.memberships(&String::from("0")), [0]);
        assert_eq!(index.memberships(&String::from("1")), [0, 1]);
        assert_eq!(index.memberships(&String::from("2")), [1]);
    }

    #[test]
    fn projection_counts_each_position_of_a_repeated_gene_identity() {
        let genes = ["2", "0", "2", "1", "9"].map(String::from);
        let mut index = GeneSetIndex::new(&genes);
        index.project([String::from("2")]);
        assert_eq!(index.set_sizes(), [2]);
        assert_eq!(index.memberships(&String::from("2")), [0]);
        assert!(index.memberships(&String::from("0")).is_empty());
        assert!(index.memberships(&String::from("9")).is_empty());
    }

    #[test]
    fn projections_keep_sets_with_the_same_label_separate() {
        let genes = ["0", "1", "2"].map(String::from);
        let mut index = GeneSetIndex::new(&genes);
        assert_eq!(index.project_set(("same", [String::from("0")])), "same");
        assert_eq!(
            index.project_set(("same", [String::from("0"), String::from("2")])),
            "same"
        );
        assert_eq!(index.set_sizes(), [1, 2]);
        assert_eq!(index.memberships(&String::from("0")), [0, 1]);
        assert_eq!(index.memberships(&String::from("2")), [1]);
    }

    #[test]
    fn empty_gene_sequence_preserves_the_number_of_sets() {
        let mut index = GeneSetIndex::<String>::new(&[]);
        index.project(std::iter::empty::<String>());
        index.project([String::from("0")]);
        assert_eq!(index.set_sizes(), [0, 0]);
    }

    #[test]
    fn projection_ignores_genes_outside_the_fixed_sequence() {
        let genes = ["0", "2"].map(String::from);
        let mut index = GeneSetIndex::new(&genes);
        index.project([0, 1, 2, 3, usize::MAX].map(|index| index.to_string()));
        assert_eq!(index.set_sizes(), [2]);
        assert_eq!(index.memberships(&String::from("0")), [0]);
        assert_eq!(index.memberships(&String::from("2")), [0]);
        assert!(index.memberships(&String::from("1")).is_empty());
        assert!(index.memberships(&String::from("3")).is_empty());
        assert!(index.memberships(&(usize::MAX).to_string()).is_empty());
    }

    #[test]
    fn memberships_use_gene_identities_independently_of_their_positions() {
        let genes = ["TP53", "BRCA1", "TP53"];
        let mut index = GeneSetIndex::new(&genes);
        index.project(["TP53", "absent"]);
        index.project(["BRCA1", "TP53"]);

        assert_eq!(index.set_sizes, [2, 3]);
        assert_eq!(index.memberships(&"TP53"), [0, 1]);
        assert_eq!(index.memberships(&"BRCA1"), [1]);
        assert_eq!(index.memberships(&"absent"), []);
    }
}
