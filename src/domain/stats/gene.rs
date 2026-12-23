use std::num::NonZeroUsize;

use super::infer::{AcrossSet, Infer, PerSet};
use super::{GenePermutation, GseaProfile};
use crate::domain::enrichment::Enrichment;

/// Computes observed profiles and statistics using gene permutations.
#[derive(Debug, Clone)]
pub struct GenePermuting<G> {
    enrichment: Enrichment<G>,
}

impl<G: Sync> GenePermuting<G> {
    /// Consumes a prepared enrichment for subsequent analyses.
    pub fn new(enrichment: Enrichment<G>) -> Self {
        Self { enrichment }
    }

    /// Returns matched counts, observed profiles, and NES/P in projection order.
    /// Uses `permutation` to generate `iterations` rounds of null scores.
    /// FDR and FWER are NaN. The same method and seed repeat the draws.
    /// Rounds use the current Rayon pool without changing the ranking or gene sets.
    pub fn run(
        &self,
        permutation: &GenePermutation,
        iterations: NonZeroUsize,
        seed: u64,
    ) -> Vec<GseaProfile> {
        self.run_with(PerSet, permutation, iterations, seed)
    }

    /// Returns matched counts, observed profiles, and NES/P/FDR/FWER in projection order.
    /// Uses `permutation` to generate `iterations` rounds of null scores.
    /// The same method and seed repeat the draws. Rounds use the current Rayon
    /// pool without changing the ranking or projected gene sets.
    pub fn run_across(
        &self,
        permutation: &GenePermutation,
        iterations: NonZeroUsize,
        seed: u64,
    ) -> Vec<GseaProfile> {
        self.run_with(AcrossSet, permutation, iterations, seed)
    }

    fn run_with<S: Infer>(
        &self,
        infer: S,
        permutation: &GenePermutation,
        iterations: NonZeroUsize,
        seed: u64,
    ) -> Vec<GseaProfile> {
        match permutation {
            GenePermutation::Prefix => {
                infer.infer(&self.enrichment, iterations, seed, |mut rng| {
                    self.enrichment.prefix(&mut rng).scores().into_iter()
                })
            }
            GenePermutation::Redrawn => infer.infer(&self.enrichment, iterations, seed, |rng| {
                self.enrichment.redrawn(rng).map(|walk| walk.score().0)
            }),
            GenePermutation::Shuffle => {
                infer.infer(&self.enrichment, iterations, seed, |mut rng| {
                    self.enrichment.shuffle(&mut rng).map(|walk| walk.score().0)
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::enrichment::Exponent;
    use crate::domain::geneset::GeneSet;
    use crate::domain::stats::Stats;
    use crate::tests::{enrichment, scores};

    #[test]
    fn position_rounds_keep_unavailable_scores() {
        let sets = [vec![0], vec![], vec![0, 1]].map(|genes| {
            GeneSet::new(
                String::new(),
                (genes.into_iter().map(|index| index.to_string())).collect(),
            )
        });
        for permutation in [
            GenePermutation::Redrawn,
            GenePermutation::Shuffle,
            GenePermutation::Prefix,
        ] {
            let source = GenePermuting::new(enrichment(
                scores(&[0.0; 2]),
                &sets,
                Exponent::new(1.0).unwrap(),
            ));
            let profiles = source.run(&permutation, NonZeroUsize::new(2).unwrap(), 17);
            assert_eq!(profiles.len(), 3);
            for GseaProfile {
                enrichment: profile,
                statistics,
                ..
            } in profiles
            {
                assert!(profile.es.is_nan());
                assert!(statistics.nes.is_nan());
                assert!(statistics.p_value.is_nan());
            }
        }
    }

    #[test]
    fn per_set_run_pairs_observed_profiles_with_nominal_statistics() {
        let sets = [vec![0], vec![0, 2], vec![3]].map(|genes| {
            GeneSet::new(
                String::new(),
                (genes.into_iter().map(|index| index.to_string())).collect(),
            )
        });
        let source = GenePermuting::new(enrichment(
            scores(&[1.0; 4]),
            &sets,
            Exponent::new(1.0).unwrap(),
        ));
        let profiles = source.run(&GenePermutation::Redrawn, NonZeroUsize::new(1).unwrap(), 17);
        assert_eq!(profiles.len(), 3);
        assert_eq!(
            profiles
                .iter()
                .map(|profile| (profile.hits, profile.enrichment.es))
                .collect::<Vec<_>>(),
            [(1, 1.0), (2, 0.5), (1, -1.0)]
        );
        // The null round is [-1, 0.5, -2/3], in the same projection order.
        assert!(profiles[0].statistics.nes.is_nan());
        assert_eq!(profiles[0].statistics.p_value, 1.0);
        assert_eq!(
            (profiles[1].statistics.nes, profiles[1].statistics.p_value),
            (1.0, 1.0)
        );
        assert_eq!(
            (profiles[2].statistics.nes, profiles[2].statistics.p_value),
            (-1.5, 0.5)
        );
        for GseaProfile {
            enrichment: profile,
            statistics,
            ..
        } in &profiles
        {
            assert_eq!(profile.running.len(), 4);
            assert!(statistics.fdr.is_nan());
            assert!(statistics.fwer.is_nan());
        }
    }

    #[test]
    fn run_selects_the_hit_permutation_for_each_call() {
        let sets = [vec![0], vec![0, 2], vec![3]].map(|genes| {
            GeneSet::new(
                String::new(),
                (genes.into_iter().map(|index| index.to_string())).collect(),
            )
        });
        let source = GenePermuting::new(enrichment(
            scores(&[1.0; 4]),
            &sets,
            Exponent::new(1.0).unwrap(),
        ));

        // For the last set, the three null scores are -2/3, +1, and -1.
        // Repeating Redrawn after the other methods uses the same original data.
        for (permutation, nes, p_value) in [
            (GenePermutation::Redrawn, -1.5, 0.5),
            (GenePermutation::Shuffle, f64::NAN, 1.0),
            (GenePermutation::Prefix, -1.0, 1.0),
            (GenePermutation::Redrawn, -1.5, 0.5),
        ] {
            let profiles = source.run(&permutation, NonZeroUsize::new(1).unwrap(), 17);
            assert_eq!(profiles.len(), 3);
            assert_eq!(profiles[2].enrichment.es, -1.0);
            let actual = &profiles[2].statistics;
            if nes.is_nan() {
                assert!(actual.nes.is_nan());
            } else {
                assert_eq!(actual.nes, nes);
            }
            assert_eq!(actual.p_value, p_value);
            assert!(actual.fdr.is_nan());
            assert!(actual.fwer.is_nan());
        }
    }

    #[test]
    fn across_sets_run_adds_fdr_and_fwer_to_the_same_profiles() {
        let sets = [vec![0], vec![0, 2], vec![3]].map(|genes| {
            GeneSet::new(
                String::new(),
                (genes.into_iter().map(|index| index.to_string())).collect(),
            )
        });
        let source = GenePermuting::new(enrichment(
            scores(&[1.0; 4]),
            &sets,
            Exponent::new(1.0).unwrap(),
        ));
        let profiles =
            source.run_across(&GenePermutation::Redrawn, NonZeroUsize::new(1).unwrap(), 17);
        assert_eq!(profiles.len(), 3);
        assert_eq!(
            profiles
                .iter()
                .map(|profile| (profile.hits, profile.enrichment.es))
                .collect::<Vec<_>>(),
            [(1, 1.0), (2, 0.5), (1, -1.0)]
        );
        assert!(profiles[0].statistics.nes.is_nan());
        assert!(profiles[0].statistics.fdr.is_nan());
        assert!(profiles[0].statistics.fwer.is_nan());
        assert_eq!(
            profiles[1].statistics,
            Stats {
                nes: 1.0,
                p_value: 1.0,
                fdr: 1.0,
                fwer: 1.0
            }
        );
        assert_eq!(
            profiles[2].statistics,
            Stats {
                nes: -1.5,
                p_value: 0.5,
                fdr: 0.0,
                fwer: 0.0
            }
        );
    }

    #[test]
    fn run_across_uses_the_requested_hit_permutation() {
        let sets = [vec![0], vec![0, 2], vec![3]].map(|genes| {
            GeneSet::new(
                String::new(),
                (genes.into_iter().map(|index| index.to_string())).collect(),
            )
        });
        let source = GenePermuting::new(enrichment(
            scores(&[1.0; 4]),
            &sets,
            Exponent::new(1.0).unwrap(),
        ));

        for (permutation, expected) in [
            (GenePermutation::Redrawn, [-1.5, 0.5, 0.0, 0.0]),
            (
                GenePermutation::Shuffle,
                [f64::NAN, 1.0, f64::NAN, f64::NAN],
            ),
            (GenePermutation::Prefix, [-1.0, 1.0, 1.0, 1.0]),
        ] {
            let profiles = source.run_across(&permutation, NonZeroUsize::new(1).unwrap(), 17);
            assert_eq!(profiles.len(), 3);
            assert_eq!(profiles[2].enrichment.es, -1.0);
            let actual = &profiles[2].statistics;
            for (actual, expected) in [actual.nes, actual.p_value, actual.fdr, actual.fwer]
                .into_iter()
                .zip(expected)
            {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}
