//! Reuses gene set matching across rankings of a fixed gene sequence.
//!
//! When metrics change across rankings, gene order and NaN omissions can change
//! while gene identities and gene set memberships stay fixed. Project gene sets
//! once into a [`GeneSetIndex`], then pair the index with each ranking.

use std::borrow::Borrow;
use std::hash::Hash;
use std::{mem, ptr};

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
// Internal layout for `genes = ["TP53", "BRCA1", "TP53"]`,
// projected with set 0 = {"TP53"} and set 1 = {"BRCA1", "TP53"}:
//
//   genes (borrowed, e.g. 0x1000, stride 24):
//     pos:       0            1            2
//     addr:    0x1000       0x1018       0x1030
//             +------------+------------+------------+
//     val:    |   "TP53"   |  "BRCA1"   |   "TP53"   |
//             +------------+------------+------------+
//                   |            |            |
//                   v            v            v
//   slots:       [  0,           1,           0  ]   (position -> unique slot)
//                   |            |            |
//                   +------+-----+------------+
//                          |     |
//   lookup (FxHashMap):    |     |
//     "TP53"  --> slot 0   |     |
//     "BRCA1" --> slot 1   |     |
//                          v     v
//   memberships (one entry per unique gene: (count, set indices)):
//     slot 0: (2, [0, 1])   <- "TP53"
//     slot 1: (1, [1])      <- "BRCA1"
//
//   set_sizes: [2, 3]
//
// Lookup in `memberships(gene)`:
//   - Fast path (no hashing): if `gene`'s address falls on an element of `genes`,
//     compute `position = (addr - start) / stride`, then `slots[position] -> memberships[slot]`.
//   - Fallback path: otherwise query `lookup.get(gene) -> memberships[slot]`.
#[derive(Debug)]
pub struct GeneSetIndex<'genes, G> {
    // Source slice used to recognize borrowed elements from this sequence in O(1).
    genes: &'genes [G],
    // Maps each unique gene identity to its slot index in `memberships`.
    lookup: HashMap<&'genes G, usize>,
    // For each position in `genes`, its slot index in `memberships`.
    // Repeated gene identities share the same slot.
    slots: Vec<usize>,
    // Each unique identity stores (occurrences in genes, projected set numbers).
    // Counting occurrences once avoids duplicating a set number for repeated IDs.
    memberships: Vec<(usize, Vec<usize>)>,
    // Counts refer to the full source sequence. A ranking that drops NaN metrics
    // can have fewer hits; these counts still provide sufficient initial capacity.
    set_sizes: Vec<usize>,
}

impl<'genes, G: Eq + Hash> GeneSetIndex<'genes, G> {
    /// Indexes `genes`, initially without any projected gene sets.
    pub fn new(genes: &'genes [G]) -> Self {
        let mut lookup = HashMap::with_capacity_and_hasher(genes.len(), Default::default());
        let mut slots = Vec::with_capacity(genes.len());
        let mut memberships: Vec<(usize, Vec<usize>)> = Vec::with_capacity(genes.len());
        for gene in genes {
            let slot = *lookup.entry(gene).or_insert_with(|| {
                let slot = memberships.len();
                memberships.push((0, Vec::new()));
                slot
            });
            memberships[slot].0 += 1;
            slots.push(slot);
        }
        Self {
            genes,
            lookup,
            slots,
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
        // get<Q> accepts &Q, with:
        //   K = &'genes G (the stored key type)
        //   K: Borrow<Q>  (the lookup requirement)
        //   Q = G        (member.borrow() returns &G under M: Borrow<G>)
        // Thus the key must satisfy &'genes G: Borrow<G>, which std provides
        // through impl<T: ?Sized> Borrow<T> for &T.
        if let Some(&slot) = self.lookup.get(member) {
            // SAFETY: new inserts only valid indices into self.memberships, and
            // self.memberships never shrinks.
            let (count, sets) = unsafe { self.memberships.get_unchecked_mut(slot) };
            if sets.last() != Some(&set) {
                *size += *count;
                sets.push(set);
            }
        }
    }

    /// Returns indices of the projected gene sets containing `gene`.
    /// Returned indices refer to the order of calls to [`Self::project`].
    /// Genes outside the fixed sequence have no recorded memberships.
    #[inline]
    pub fn memberships(&self, gene: &G) -> &[usize] {
        // Fast path: when `gene` is a reference to an element of `self.genes`
        // (e.g. from GeneRanking<&'genes G>), map its offset directly to its slot
        // without hashing. Pure integer address arithmetic avoids comparing
        // pointers from unrelated allocations.
        let stride = mem::size_of::<G>();
        if stride > 0 {
            let start = self.genes.as_ptr().addr();
            let addr = ptr::from_ref(gene).addr();
            if let Some(byte_offset) = addr.checked_sub(start)
                && byte_offset < mem::size_of_val(self.genes)
                && byte_offset % stride == 0
            {
                let position = byte_offset / stride;
                // SAFETY: byte_offset < self.genes.len() * stride guarantees
                // position < self.genes.len() == self.slots.len().
                let slot = unsafe { *self.slots.get_unchecked(position) };
                // SAFETY: new records only existing membership indices in slots,
                // and projection never removes a membership entry.
                return unsafe { self.memberships.get_unchecked(slot).1.as_slice() };
            }
        }
        self.lookup.get(gene).map_or(&[], |&slot| {
            // SAFETY: new inserts only valid indices into self.memberships, and
            // self.memberships never shrinks.
            unsafe { self.memberships.get_unchecked(slot).1.as_slice() }
        })
    }
}

impl<G> GeneSetIndex<'_, G> {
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
}

impl<G> Clone for GeneSetIndex<'_, G> {
    fn clone(&self) -> Self {
        Self {
            genes: self.genes,
            lookup: self.lookup.clone(),
            slots: self.slots.clone(),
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

    #[test]
    fn memberships_matches_both_source_elements_and_separate_copies() {
        let genes = ["TP53", "BRCA1", "TP53"].map(String::from);
        let mut index = GeneSetIndex::new(&genes);
        index.project([String::from("TP53")]);
        index.project([String::from("BRCA1"), String::from("TP53")]);

        assert_eq!(index.memberships(&genes[0]), [0, 1]);
        assert_eq!(index.memberships(&genes[1]), [1]);
        assert_eq!(index.memberships(&genes[2]), [0, 1]);
        assert_eq!(index.memberships(&String::from("TP53")), [0, 1]);
        assert_eq!(index.memberships(&String::from("BRCA1")), [1]);
        assert_eq!(index.memberships(&String::from("absent")), []);
    }

    #[test]
    fn memberships_supports_zero_sized_gene_types() {
        #[derive(PartialEq, Eq, Hash)]
        struct Unit;

        let genes = [Unit, Unit];
        let mut index = GeneSetIndex::new(&genes);
        index.project([Unit]);

        assert_eq!(index.set_sizes(), [2]);
        assert_eq!(index.memberships(&genes[0]), [0]);
        assert_eq!(index.memberships(&Unit), [0]);
    }
}
