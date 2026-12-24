//! Crate-level error types of `ryft-models`.

use ryft_checkpoints::CheckpointError;
use ryft_core::{DataType, ProgramError};
use ryft_sequences::renderers::{JsonError, RendererError};
use ryft_sequences::tokenizers::TokenizerError;
use thiserror::Error;

// TODO(eaplatanios): Review this module.

/// Error returned when the configuration of a model is invalid or cannot be parsed. Every model family returns it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum ConfigurationError {
    #[error("invalid model configuration JSON: {message}")]
    InvalidJson { message: String },

    #[error("invalid model configuration: {message}")]
    Invalid { message: String },
}

/// Checks that `compute_type` is `F32` or `BF16`, the two compute types that every model family supports.
pub(crate) fn validate_compute_type(compute_type: DataType) -> Result<(), ConfigurationError> {
    if !matches!(compute_type, DataType::F32 | DataType::BF16) {
        return Err(ConfigurationError::Invalid {
            message: format!("expected `f32` or `bf16` computation but got `{compute_type}`"),
        });
    }
    Ok(())
}

/// Error returned by `ryft-models`, which aggregates the errors of its modules and of the Ryft crates that programs
/// combine with them. Every module returns its own error type, and this type is for callers that combine several of
/// them (e.g., a program that reads a configuration, imports a checkpoint, renders a conversation, and evaluates a
/// model).
#[derive(Clone, Debug, PartialEq, Error)]
pub enum Error {
    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),

    #[error(transparent)]
    Configuration(#[from] ConfigurationError),

    #[error(transparent)]
    Json(#[from] JsonError),

    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Renderer(#[from] RendererError),

    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_configuration_error() {
        let error = ConfigurationError::InvalidJson { message: "EOF while parsing".to_string() };
        assert_eq!(error.to_string(), "invalid model configuration JSON: EOF while parsing");
        let error = ConfigurationError::Invalid { message: "head size must be positive".to_string() };
        assert_eq!(error.to_string(), "invalid model configuration: head size must be positive");
        assert_eq!(Error::from(error.clone()), Error::Configuration(error));
    }

    #[test]
    fn test_validate_compute_type() {
        assert_eq!(validate_compute_type(DataType::F32), Ok(()));
        assert_eq!(validate_compute_type(DataType::BF16), Ok(()));
        assert_eq!(
            validate_compute_type(DataType::F16),
            Err(ConfigurationError::Invalid {
                message: "expected `f32` or `bf16` computation but got `f16`".to_string(),
            }),
        );
    }

    #[test]
    fn test_error() {
        // Module errors convert into the crate error and keep their messages.
        let error = Error::from(JsonError::Invalid { message: "empty".to_string() });
        assert_eq!(error.to_string(), "invalid JSON: empty");
        assert_eq!(error, Error::Json(JsonError::Invalid { message: "empty".to_string() }));

        let error = Error::from(CheckpointError::UnknownArray { name: "weights".to_string() });
        assert_eq!(error.to_string(), "unknown checkpoint array `weights`");
    }
}
