/// An error in analysis inputs, configuration, or worker creation.
///
/// The display message describes the failure. An underlying error, when
/// present, is available through [`std::error::Error::source`].
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct Error {
    repr: ErrorRepr,
}

impl Error {
    pub(super) fn zero_iterations() -> Self {
        Self {
            repr: ErrorRepr::ZeroIterations,
        }
    }

    pub(super) fn invalid_exponent(value: f64) -> Self {
        Self {
            repr: ErrorRepr::InvalidExponent { value },
        }
    }

    pub(super) fn ranking_length_mismatch(genes: usize, metrics: usize) -> Self {
        Self {
            repr: ErrorRepr::RankingLengthMismatch { genes, metrics },
        }
    }

    pub(super) fn gene_count_mismatch(genes: usize, rows: usize) -> Self {
        Self {
            repr: ErrorRepr::GeneCountMismatch { genes, rows },
        }
    }

    pub(super) fn phenotype_count_mismatch(phenotypes: usize, columns: usize) -> Self {
        Self {
            repr: ErrorRepr::PhenotypeCountMismatch {
                phenotypes,
                columns,
            },
        }
    }
}

impl From<rayon::ThreadPoolBuildError> for Error {
    fn from(source: rayon::ThreadPoolBuildError) -> Self {
        Self {
            repr: ErrorRepr::WorkerCreation { source },
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum ErrorRepr {
    #[error("cannot use zero permutation rounds: expected at least one")]
    ZeroIterations,
    #[error("cannot use exponent {value}: expected a finite positive value")]
    InvalidExponent { value: f64 },
    #[error("cannot match genes ({genes}) to ranking metrics ({metrics})")]
    RankingLengthMismatch { genes: usize, metrics: usize },
    #[error("cannot match genes ({genes}) to measurement rows ({rows})")]
    GeneCountMismatch { genes: usize, rows: usize },
    #[error("cannot match phenotypes ({phenotypes}) to measurement columns ({columns})")]
    PhenotypeCountMismatch { phenotypes: usize, columns: usize },
    #[error("cannot create analysis workers: {source}")]
    WorkerCreation {
        #[source]
        source: rayon::ThreadPoolBuildError,
    },
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;
    use std::io;

    use super::*;

    #[test]
    fn zero_iterations_describes_the_required_count() {
        assert_eq!(
            Error::zero_iterations().to_string(),
            "cannot use zero permutation rounds: expected at least one"
        );
    }

    #[test]
    fn display_describes_the_rejected_values() {
        for (error, expected) in [
            (
                Error::invalid_exponent(-2.0),
                "cannot use exponent -2: expected a finite positive value",
            ),
            (
                Error::ranking_length_mismatch(2, 3),
                "cannot match genes (2) to ranking metrics (3)",
            ),
            (
                Error::gene_count_mismatch(2, 3),
                "cannot match genes (2) to measurement rows (3)",
            ),
            (
                Error::phenotype_count_mismatch(4, 3),
                "cannot match phenotypes (4) to measurement columns (3)",
            ),
        ] {
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn invalid_exponent_preserves_the_original_float() {
        for value in [0.0, -0.0, -2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = Error::invalid_exponent(value);

            let ErrorRepr::InvalidExponent { value: rejected } = error.repr else {
                panic!("expected an invalid exponent");
            };
            assert_eq!(rejected.to_bits(), value.to_bits());
        }
    }

    #[test]
    fn from_thread_pool_error_preserves_the_original_error_chain() {
        let source = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .spawn_handler(|_| Err(io::Error::from(io::ErrorKind::PermissionDenied)))
            .build()
            .unwrap_err();
        let error = Error::from(source);

        let source = error.source().unwrap();
        assert!(source.is::<rayon::ThreadPoolBuildError>());
        let cause = source
            .source()
            .unwrap()
            .downcast_ref::<io::Error>()
            .unwrap();
        assert_eq!(cause.kind(), io::ErrorKind::PermissionDenied);
    }
}
