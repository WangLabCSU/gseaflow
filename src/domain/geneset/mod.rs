//! Labelled gene sets and gene-to-set membership indexes.

use std::borrow::Borrow;
use std::hash::Hash;

use rustc_hash::FxHashSet as HashSet;

mod index;

pub use self::index::GeneSetIndex;

/// A labelled gene set.
///
/// Members may own their identifiers or borrow them. Enrichment analysis uses
/// the members to identify genes in a ranking and returns the label with the result.
#[derive(Debug, Clone)]
pub struct GeneSet<M> {
    id: String,
    members: HashSet<M>,
}

impl<M> GeneSet<M> {
    /// Creates a gene set from its label and members.
    ///
    /// Takes ownership of `id` and `members`.
    ///
    /// # Examples
    ///
    /// ```
    /// use gseaflow::GeneSet;
    /// use rustc_hash::FxHashSet as HashSet;
    ///
    /// let members = HashSet::from_iter(["TP53", "BRCA1"]);
    /// let geneset = GeneSet::new("example".into(), members);
    /// assert_eq!(geneset.len(), 2);
    /// ```
    pub fn new(id: String, members: HashSet<M>) -> Self {
        Self { id, members }
    }

    /// Returns the number of distinct members.
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Returns whether the gene set has no members.
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Returns the label used to identify this gene set in analysis results.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Returns an iterator over the members in an unspecified order.
    pub fn members(&self) -> impl Iterator<Item = &M> {
        self.members.iter()
    }

    /// Returns `true` if `gene` matches a member of this gene set.
    ///
    /// The query can be any borrowed representation supported by the member type.
    /// Its [`Hash`] and [`Eq`] behavior must agree with the member type's.
    ///
    /// # Examples
    ///
    /// ```
    /// use gseaflow::GeneSet;
    /// use rustc_hash::FxHashSet as HashSet;
    ///
    /// let geneset = GeneSet::new("example".into(), HashSet::from_iter([String::from("TP53")]));
    /// assert!(geneset.contains("TP53"));
    /// assert!(!geneset.contains("BRCA1"));
    /// ```
    pub fn contains<Q>(&self, gene: &Q) -> bool
    where
        M: Borrow<Q> + Eq + Hash,
        Q: Eq + Hash + ?Sized,
    {
        self.members.contains(gene)
    }
}

impl<M> AsRef<GeneSet<M>> for GeneSet<M> {
    fn as_ref(&self) -> &GeneSet<M> {
        self
    }
}

impl<M: Eq + Hash> PartialEq for GeneSet<M> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.members == other.members
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_keeps_the_supplied_members_without_rebuilding_the_set() {
        let members = HashSet::from_iter([String::from("TP53")]);
        let member = members.iter().next().unwrap() as *const String;

        let set = GeneSet::new("set".into(), members);

        assert_eq!(set.id(), "set");
        assert!(std::ptr::eq(set.members().next().unwrap(), member));
    }

    #[test]
    fn new_keeps_borrowed_member_text() {
        let name = String::from("TP53");
        let members = HashSet::from_iter([name.as_str()]);

        let set = GeneSet::new("set".into(), members);

        let member = *set.members().next().unwrap();
        assert_eq!(member, "TP53");
        assert_eq!(member.as_ptr(), name.as_ptr());
    }

    #[test]
    fn contains_matches_a_borrowed_query_against_an_owned_member() {
        let geneset = GeneSet::new("set".into(), HashSet::from_iter([String::from("TP53")]));

        assert!(geneset.contains("TP53"));
        assert!(!geneset.contains("BRCA1"));
    }

    #[test]
    fn equality_compares_members_independently_of_insertion_order() {
        let first = GeneSet::new("set".into(), HashSet::from_iter([1, 2]));
        let same = GeneSet::new("set".into(), HashSet::from_iter([2, 1]));
        let different = GeneSet::new("set".into(), HashSet::from_iter([1, 3]));

        assert_eq!(first, same);
        assert_ne!(first, different);
    }

    #[test]
    fn equality_distinguishes_labels() {
        let first = GeneSet::new("first".into(), HashSet::from_iter([1]));
        let second = GeneSet::new("second".into(), HashSet::from_iter([1]));

        assert_ne!(first, second);
    }
}
