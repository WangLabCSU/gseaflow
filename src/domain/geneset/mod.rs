//! Labelled gene sets and gene-to-set membership indexes.

use std::borrow::Borrow;

mod index;

pub use self::index::GeneSetIndex;

mod private {
    pub trait Sealed {}
}

/// A labelled gene set accepted by GSEA entry points.
///
/// This trait is sealed and implemented for `(K, V)` and `&(K, V)` pairs where
/// `K: AsRef<str>` supplies the gene set label and `V` (or `&V`) iterates over
/// gene identifiers implementing `Borrow<G>`.
///
/// This allows callers to pass standard collections directly without wrapping
/// or copying, including:
///
/// - `&HashMap<String, HashSet<String>>` and `HashMap<String, Vec<String>>`
/// - `&BTreeMap<String, BTreeSet<String>>`
/// - `Vec<(String, HashSet<String>)>` and `&Vec<(String, Vec<String>)>`
/// - `[("pathway", ["TP53", "BRCA1"])]` and `&[("pathway", ["TP53", "BRCA1"])]`
///
/// Duplicate members within a gene set are deduplicated automatically.
///
/// # Ordering
///
/// Standard [`HashMap`](std::collections::HashMap) iteration order is randomized
/// per process, which affects report order and can affect
/// [`GenePermutation::Redrawn`](crate::GenePermutation::Redrawn) results. Pass a
/// [`BTreeMap`](std::collections::BTreeMap), `Vec`, or slice when deterministic
/// cross-process ordering is needed.
///
/// # Examples
///
/// ```
/// use std::collections::{HashMap, HashSet};
///
/// use gseaflow::{preranked, PrerankedConfig};
///
/// let genes = ["TP53", "BRCA1", "EGFR"].map(String::from);
/// let mut genesets = HashMap::new();
/// genesets.insert(
///     String::from("top"),
///     HashSet::from([String::from("TP53")]),
/// );
/// let mut config = PrerankedConfig::new();
/// config.set_iterations(16)?;
/// let report = preranked(&genes, &[3.0, 2.0, 1.0], &genesets, &config)?;
/// assert_eq!(report.profiles[0].0, "top");
/// assert_eq!(report.profiles[0].1.hits, 1);
/// # Ok::<(), gseaflow::Error>(())
/// ```
pub trait GeneSet<G>: private::Sealed {
    /// Returns the label used to identify this gene set in analysis results.
    fn id(&self) -> &str;

    #[doc(hidden)]
    fn visit_members(self, visit: impl FnMut(&G));
}

impl<K, V> private::Sealed for (K, V) {}

impl<G, K, V, M> GeneSet<G> for (K, V)
where
    K: AsRef<str>,
    V: IntoIterator<Item = M>,
    M: Borrow<G>,
{
    fn id(&self) -> &str {
        self.0.as_ref()
    }

    fn visit_members(self, mut visit: impl FnMut(&G)) {
        for member in self.1 {
            visit(member.borrow());
        }
    }
}

impl<K, V> private::Sealed for &(K, V) {}

impl<'a, G, K, V, M> GeneSet<G> for &'a (K, V)
where
    K: AsRef<str>,
    &'a V: IntoIterator<Item = &'a M>,
    M: Borrow<G> + 'a,
{
    fn id(&self) -> &str {
        self.0.as_ref()
    }

    fn visit_members(self, mut visit: impl FnMut(&G)) {
        for member in &self.1 {
            visit(member.borrow());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

    use super::*;

    fn collect_set<G: Clone>(set: impl GeneSet<G>) -> (String, Vec<G>) {
        let id = set.id().to_owned();
        let mut members = Vec::new();
        set.visit_members(|gene| members.push(gene.clone()));
        (id, members)
    }

    #[test]
    fn accepts_borrowed_and_owned_hash_maps_and_btree_maps() {
        let map: HashMap<String, HashSet<String>> =
            HashMap::from([(String::from("set"), HashSet::from([String::from("TP53")]))]);
        let (id, members) = collect_set::<String>(map.iter().next().unwrap());
        assert_eq!(id, "set");
        assert_eq!(members, ["TP53"]);

        let btree: BTreeMap<String, BTreeSet<String>> =
            BTreeMap::from([(String::from("set"), BTreeSet::from([String::from("TP53")]))]);
        let (id, members) = collect_set::<String>(btree.iter().next().unwrap());
        assert_eq!(id, "set");
        assert_eq!(members, ["TP53"]);

        let (id, members) = collect_set::<String>(map.into_iter().next().unwrap());
        assert_eq!(id, "set");
        assert_eq!(members, ["TP53"]);
    }

    #[test]
    fn accepts_borrowed_and_owned_tuple_slices() {
        let sets = [(String::from("set"), vec![String::from("TP53")])];
        let (id, members) = collect_set::<String>(&sets[0]);
        assert_eq!(id, "set");
        assert_eq!(members, ["TP53"]);

        let (id, members) = collect_set::<&str>(("set", ["TP53", "BRCA1"]));
        assert_eq!(id, "set");
        assert_eq!(members, ["TP53", "BRCA1"]);
    }
}
