use thiserror::Error;

use crate::AlignmentError;

/// Error that resulted from composing two processors using [`Processor::then`](crate::Processor::then).
///
/// [`Self::First`] and [`Self::Second`] hold the error of the processor that failed. [`Self::Alignment`] means that
/// both processors succeeded, but the second one reported an input extent that differs from the output extent of the
/// first.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum CompositionError<First, Second> {
    #[error(transparent)]
    First(First),

    #[error(transparent)]
    Second(Second),

    #[error(transparent)]
    Alignment(#[from] AlignmentError),
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_composition_error() {
        let mismatch = AlignmentError::ExtentMismatch { expected: 8, actual: 7 };
        let range = AlignmentError::InvalidRange { range: 3..9, extent: 8 };
        let error = CompositionError::<_, AlignmentError>::First(range.clone());
        assert_eq!(error.to_string(), range.to_string());
        let error = CompositionError::<AlignmentError, _>::Second(range.clone());
        assert_eq!(error.to_string(), range.to_string());
        let error = CompositionError::<AlignmentError, AlignmentError>::from(mismatch.clone());
        assert_eq!(error, CompositionError::Alignment(mismatch.clone()));
        assert_eq!(error.to_string(), mismatch.to_string());
    }
}
