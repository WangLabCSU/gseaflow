use std::fmt;

use crate::error::Error;

/// The exponent `p` used to weight ranking metrics as `abs(metric)^p`.
///
/// The exponent must be finite and greater than zero.
#[derive(Debug, Clone, PartialEq)]
pub struct Exponent(f64);

impl Exponent {
    /// Creates a weighting exponent.
    ///
    /// # Errors
    ///
    /// Returns an error for zero, negative, NaN, or infinite values.
    pub fn new(value: f64) -> Result<Self, Error> {
        if !value.is_finite() || value <= 0.0 {
            return Err(Error::invalid_exponent(value));
        }
        Ok(Self(value))
    }

    /// Returns the exponent.
    pub fn value(&self) -> f64 {
        self.0
    }
}

impl fmt::Display for Exponent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl TryFrom<f64> for Exponent {
    type Error = Error;
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<Exponent> for f64 {
    fn from(exponent: Exponent) -> Self {
        exponent.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponent_rejects_nonpositive_and_nonfinite_values() {
        for p in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Exponent::new(p).is_err());
            assert!(Exponent::try_from(p).is_err());
        }
    }

    #[test]
    fn exponent_accepts_positive_finite_values() {
        for p in [f64::from_bits(1), 0.5, 1.0, 2.0, f64::MAX] {
            assert_eq!(Exponent::new(p).unwrap().value(), p);
        }
    }
}
