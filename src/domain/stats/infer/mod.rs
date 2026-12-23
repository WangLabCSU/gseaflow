//! Observed profiles and statistics from permutation draws.

use std::num::NonZeroUsize;

use ndarray::{Array2, Axis, ShapeBuilder};
use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
use rayon::prelude::*;

mod across;
mod nominal;

use self::across::AcrossSetsNull;
use self::nominal::Null;
use super::{GseaProfile, Stats};
use crate::domain::enrichment::{Enrichment, EnrichmentProfile};

// A generic method lets one statistics strategy accept all concrete draw types.
pub(super) trait Infer {
    /// Returns matched counts, observed profiles, and statistics in projection order.
    /// Runs `iterations` permutation rounds in the current Rayon pool.
    ///
    /// # Contract
    ///
    /// Each iterator returned by `draw` must represent one permutation round and
    /// yield one null ES per projected gene set, in the enrichment's projection order.
    fn infer<G, F, I>(
        self,
        enrichment: &Enrichment<G>,
        iterations: NonZeroUsize,
        seed: u64,
        draw: F,
    ) -> Vec<GseaProfile>
    where
        F: Fn(ChaCha8Rng) -> I + Sync,
        I: Iterator<Item = f64>;
}

/// Computes NES and nominal P. FDR and FWER are NaN.
#[derive(Debug, Clone)]
pub(super) struct PerSet;

impl Infer for PerSet {
    fn infer<G, F, I>(
        self,
        enrichment: &Enrichment<G>,
        iterations: NonZeroUsize,
        seed: u64,
        draw: F,
    ) -> Vec<GseaProfile>
    where
        F: Fn(ChaCha8Rng) -> I + Sync,
        I: Iterator<Item = f64>,
    {
        let profiles = enrichment_profiles(enrichment);
        if profiles.is_empty() {
            return Vec::new();
        }
        // Each chunk keeps one Null accumulator per gene set. Cap the chunk
        // count at 128 to bound that storage, and use at least 1,024 rounds per
        // full chunk to limit scheduling and merging overhead. These are tuning
        // choices, not GSEA requirements. Worker-independent boundaries keep
        // floating-point grouping unchanged when the thread count changes.
        let chunk_size = (1usize << 10).max(iterations.get().div_ceil(1 << 7));
        let chunks: Vec<Vec<Null>> = (0..iterations.get())
            .into_par_iter()
            .fold_chunks(
                chunk_size,
                || {
                    profiles
                        .iter()
                        .map(|(_, profile)| Null::new(profile.es))
                        .collect::<Vec<_>>()
                },
                |mut nulls, round| {
                    // F is the concrete closure selected by the facade before this
                    // loop; calling it neither switches sampling modes nor uses dyn.
                    for (null, score) in nulls.iter_mut().zip(draw(round_rng(seed, round))) {
                        null.record(score);
                    }
                    nulls
                },
            )
            .collect();

        // Reduce reuses the first chunk's buffer, preserving chunk order so
        // scheduling cannot change floating-point addition. Every chunk was
        // initialized from the same profiles, so corresponding observations match.
        let nulls = chunks.into_iter().reduce(|mut nulls, chunk| {
            for (null, partial) in nulls.iter_mut().zip(chunk) {
                null.merge(partial);
            }
            nulls
        });

        // SAFETY: NonZeroUsize makes 0..iterations.get() nonempty, and chunk_size
        // is at least 1 << 10. fold_chunks emits an accumulator even for a partial
        // final chunk. collect retains every chunk without filtering, so reduce
        // receives a nonempty iterator and returns Some, regardless of worker count.
        let nulls = unsafe { nulls.unwrap_unchecked() };
        profiles
            .into_iter()
            .zip(nulls)
            .map(|((hits, enrichment), null)| GseaProfile {
                hits,
                enrichment,
                statistics: null.infer(),
            })
            .collect()
    }
}

/// Computes NES, nominal P, FDR, and FWER.
#[derive(Debug, Clone)]
pub(super) struct AcrossSet;

impl Infer for AcrossSet {
    fn infer<G, F, I>(
        self,
        enrichment: &Enrichment<G>,
        iterations: NonZeroUsize,
        seed: u64,
        draw: F,
    ) -> Vec<GseaProfile>
    where
        F: Fn(ChaCha8Rng) -> I + Sync,
        I: Iterator<Item = f64>,
    {
        let profiles = enrichment_profiles(enrichment);
        if profiles.is_empty() {
            return Vec::new();
        }
        // Both observations and rows follow these same profiles. The positive
        // round count fixes the columns before any scores are generated.
        let mut values = Array2::from_elem((profiles.len(), iterations.get()).f(), f64::NAN);
        values
            .axis_iter_mut(Axis(1))
            .into_par_iter()
            .enumerate()
            .for_each(|(round, mut column)| {
                for (value, score) in column.iter_mut().zip(draw(round_rng(seed, round))) {
                    *value = score;
                }
            });
        // SAFETY: Empty profiles returned above, and iterations is NonZeroUsize,
        // so values has at least one row and one column. Observations follow the
        // same profiles as the rows; each column holds one draw in projection order.
        let null = unsafe {
            AcrossSetsNull::new(profiles.par_iter().map(|(_, profile)| profile.es), values)
        };
        let statistics = null.infer();
        profiles
            .into_iter()
            .zip(statistics)
            .map(|((hits, enrichment), statistics)| GseaProfile {
                hits,
                enrichment,
                statistics,
            })
            .collect()
    }
}

fn enrichment_profiles<G>(enrichment: &Enrichment<G>) -> Vec<(usize, EnrichmentProfile)> {
    if rayon::current_num_threads() == 1 {
        enrichment
            .walks()
            .map(|walk| (walk.hit_count(), walk.profile()))
            .collect()
    } else {
        enrichment
            .walks_par()
            .map(|walk| (walk.hit_count(), walk.profile()))
            .collect()
    }
}

fn round_rng(seed: u64, round: usize) -> ChaCha8Rng {
    // Absolute round numbers preserve streams across worker counts.
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(round as u64);
    rng
}

/// Calculates NES and nominal P from the observation's same-direction totals.
/// `sum` and `count` cover those draws; `tail` counts equally or more extreme draws.
/// A NaN observation gives `(NaN, NaN)`.
fn estimate_nes_pvalue(observed: f64, sum: f64, count: usize, tail: usize) -> (f64, f64) {
    if observed.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    // Empty input gives a NaN mean. Keep the division result without replacing
    // infinities; nominal P depends only on the counts.
    let nes = observed / (sum / count as f64).abs();
    let p_value = (tail as f64 + 1.0) / (count as f64 + 1.0);
    (nes, p_value)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use rayon::ThreadPoolBuilder;

    use super::*;
    use crate::domain::enrichment::Exponent;
    use crate::domain::geneset::GeneSet;
    use crate::tests::{enrichment, scores};

    #[test]
    fn parallel_profiles_follow_projection_order() {
        let sets = [
            GeneSet::new(
                "bottom".into(),
                (["2"].map(String::from)).into_iter().collect(),
            ),
            GeneSet::new(
                "top".into(),
                (["0"].map(String::from)).into_iter().collect(),
            ),
            GeneSet::new(
                "ends".into(),
                (["0", "2"].map(String::from)).into_iter().collect(),
            ),
        ];
        let enrichment = enrichment(scores(&[3.0, 2.0, 1.0]), &sets, Exponent::new(1.0).unwrap());
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let results = pool.install(|| enrichment_profiles(&enrichment));

        assert_eq!(
            results
                .iter()
                .map(|(hits, profile)| (*hits, profile.es, profile.peak))
                .collect::<Vec<_>>(),
            [(1, -1.0, 1), (1, 1.0, 0), (2, 0.75, 0)]
        );
    }

    #[test]
    fn per_set_includes_every_round_including_the_last_partial_chunk() {
        let sets = [vec![0], vec![3], vec![]].map(|genes| {
            GeneSet::new(
                String::new(),
                (genes.into_iter().map(|index| index.to_string())).collect(),
            )
        });
        let enrichment = enrichment(scores(&[1.0; 4]), &sets, Exponent::new(1.0).unwrap());
        let visits: Vec<_> = (0..2001).map(|_| AtomicUsize::new(0)).collect();
        let profiles = PerSet.infer(&enrichment, NonZeroUsize::new(2001).unwrap(), 17, |rng| {
            let round = rng.get_stream() as usize;
            visits[round].fetch_add(1, Ordering::Relaxed);
            match round % 3 {
                0 => [0.5, -0.5, 1.0],
                1 => [1.0, -1.0, -1.0],
                _ => [f64::NAN; 3],
            }
            .into_iter()
        });

        assert!(
            visits
                .iter()
                .all(|count| count.load(Ordering::Relaxed) == 1)
        );
        assert_eq!(profiles.len(), 3);
        // Each direction has 667 draws of magnitude 0.5 and 667 of 1.0.
        assert_eq!(profiles[0].enrichment.es, 1.0);
        assert_eq!(profiles[0].statistics.nes, 4.0 / 3.0);
        assert_eq!(profiles[0].statistics.p_value, 668.0 / 1335.0);
        assert_eq!(profiles[1].enrichment.es, -1.0);
        assert_eq!(profiles[1].statistics.nes, -4.0 / 3.0);
        assert_eq!(profiles[1].statistics.p_value, 668.0 / 1335.0);
        assert!(profiles[2].enrichment.es.is_nan());
        assert!(profiles[2].statistics.nes.is_nan());
        assert!(profiles[2].statistics.p_value.is_nan());
    }

    #[test]
    fn across_set_scores_each_round_once_including_the_last() {
        let sets = [vec![0], vec![3]].map(|genes| {
            GeneSet::new(
                String::new(),
                (genes.into_iter().map(|index| index.to_string())).collect(),
            )
        });
        let enrichment = enrichment(scores(&[1.0; 4]), &sets, Exponent::new(1.0).unwrap());
        let visits: Vec<_> = (0..2001).map(|_| AtomicUsize::new(0)).collect();
        let profiles = AcrossSet.infer(&enrichment, NonZeroUsize::new(2001).unwrap(), 17, |rng| {
            let round = rng.get_stream() as usize;
            visits[round].fetch_add(1, Ordering::Relaxed);
            match round % 3 {
                0 => [0.5, -0.5],
                1 => [1.0, -1.0],
                _ => [f64::NAN; 2],
            }
            .into_iter()
        });
        assert!(
            visits
                .iter()
                .all(|visits| visits.load(Ordering::Relaxed) == 1)
        );
        for (profile, nes) in profiles.iter().zip([4.0 / 3.0, -4.0 / 3.0]) {
            let statistics = &profile.statistics;
            assert_eq!(statistics.nes, nes);
            assert_eq!(statistics.p_value, 668.0 / 1335.0);
            assert_eq!(statistics.fdr, 0.5);
            assert_eq!(statistics.fwer, 0.5);
        }
    }

    #[test]
    fn per_set_without_projected_sets_does_not_draw() {
        let enrichment = enrichment(
            scores(&[1.0; 4]),
            &[] as &[GeneSet<String>],
            Exponent::new(1.0).unwrap(),
        );
        let profiles = PerSet.infer(
            &enrichment,
            NonZeroUsize::new(2001).unwrap(),
            17,
            |_| -> std::iter::Empty<f64> { panic!("no projected sets need null scores") },
        );

        assert!(profiles.is_empty());
    }

    #[test]
    fn across_set_without_projected_sets_does_not_draw() {
        let enrichment = enrichment(
            scores(&[1.0; 4]),
            &[] as &[GeneSet<String>],
            Exponent::new(1.0).unwrap(),
        );
        let profiles = AcrossSet.infer(
            &enrichment,
            NonZeroUsize::new(2001).unwrap(),
            17,
            |_| -> std::iter::Empty<f64> { panic!("no projected sets need null scores") },
        );

        assert!(profiles.is_empty());
    }
}
