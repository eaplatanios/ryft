//! Save small values such as training configurations, iterator positions or step counters as JSON.
//!
//! Pass [`JsonHandler::default`](Default::default) to [`Context::new`](crate::Context::new) to save a single value in
//! `state/metadata`. Pass `()` to [`Context::load`](crate::Context::load) to read it back.
//!
//! To save a configuration alongside model weights, pair it with the same handler under the name `config` in
//! [`Checkpointables`](crate::Checkpointables). The handler writes `config/metadata`. To use `config/settings.json`
//! instead, pass just `"settings.json"` to [`JsonHandler::new`].

use crate::handlers::{CheckpointableHandler, CheckpointableLoader, CheckpointableSaver};
use crate::metadata::{read_json, write_json};
use crate::paths::is_child_name;
use crate::{CheckpointError, CheckpointPath, MultiprocessingOptions};

/// Stores one [`serde_json::Value`] as pretty-printed JSON. Only the primary process writes the file. To read it,
/// use the same file name and pass `()` to [`CheckpointableLoader::load`]. The file describes the entire value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JsonHandler {
    /// Name of the JSON file in the checkpointable directory.
    filename: String,
}

impl JsonHandler {
    /// File name used by [`Self::default`] when you do not specify one.
    pub const DEFAULT_FILENAME: &str = "metadata";

    /// Creates a handler that stores `filename` directly inside the named value's directory.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] unless `filename` is a single normal path component. For example,
    /// `config.json` is valid, but `../config.json` and `settings/config.json` are not.
    pub fn new(filename: &str) -> Result<Self, CheckpointError> {
        if !is_child_name(filename) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("expected a single path component for the JSON file name, got `{filename}`"),
            });
        }
        Ok(Self { filename: filename.to_string() })
    }

    /// Returns the name of the JSON file in the checkpointable directory.
    #[inline]
    pub fn filename(&self) -> &str {
        &self.filename
    }
}

impl Default for JsonHandler {
    #[inline]
    fn default() -> Self {
        Self { filename: Self::DEFAULT_FILENAME.to_string() }
    }
}

impl CheckpointableHandler for JsonHandler {
    #[inline]
    fn name(&self) -> String {
        "JsonHandler".to_string()
    }
}

impl CheckpointableSaver<serde_json::Value> for JsonHandler {
    #[inline]
    fn save(
        &self,
        directory: &CheckpointPath,
        checkpointable: &serde_json::Value,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        // A single JSON file represents the whole value. Letting replicas write it too would race the primary.
        if !multiprocessing.is_primary() {
            return Ok(());
        }
        write_json(&directory.join(&self.filename), checkpointable)
    }
}

impl CheckpointableLoader<()> for JsonHandler {
    type Output = serde_json::Value;

    #[inline]
    fn load(&self, directory: &CheckpointPath, input: ()) -> Result<Self::Output, CheckpointError> {
        let () = input;
        read_json(&directory.join(&self.filename))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use pretty_assertions::assert_eq;
    use serde_json::json;
    use tempfile::tempdir;

    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;

    use super::*;

    #[test]
    fn test_json_handler_new() {
        assert_eq!(JsonHandler::new("config.json").unwrap().filename(), "config.json");
        assert_eq!(JsonHandler::default().filename(), "metadata");
        assert_eq!(JsonHandler::default().name(), "JsonHandler");

        // The file must stay directly inside this value's directory on both Unix and Windows.
        for filename in ["", ".", "..", "/config", "../config", "a/b", r"a\b", "a\0b"] {
            assert_eq!(
                JsonHandler::new(filename),
                Err(CheckpointError::InvalidArgument {
                    message: format!("expected a single path component for the JSON file name, got `{filename}`"),
                }),
            );
        }
    }

    #[test]
    fn test_json_handler_save() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = JsonHandler::new("state.json").unwrap();
        let checkpointable = json!({"step": 3, "names": ["a", "b"]});

        assert_eq!(handler.save(&directory, &checkpointable, &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(
            fs::read_to_string(temporary.path().join("state.json")).unwrap(),
            serde_json::to_string_pretty(&checkpointable).unwrap(),
        );
        assert_eq!(handler.load(&directory, ()), Ok(checkpointable));

        // A secondary process must leave the directory untouched.
        let secondary = MultiprocessingOptions::new(1, 2).unwrap();
        assert_eq!(JsonHandler::new("other.json").unwrap().save(&directory, &json!(1), &secondary), Ok(()));
        assert!(!temporary.path().join("other.json").exists());
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_json_handler_save_object_store() {
        let directory = test_object_store_root().join("checkpointable");
        let handler = JsonHandler::default();
        let checkpointable = json!({"remote": true});
        assert_eq!(handler.save(&directory, &checkpointable, &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(directory.list(), Ok(vec!["metadata".to_string()]));
        assert_eq!(handler.load(&directory, ()), Ok(checkpointable));
    }

    #[test]
    fn test_json_handler_load() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = JsonHandler::default();
        let path = temporary.path().join("metadata");
        assert!(matches!(
            handler.load(&directory, ()),
            Err(CheckpointError::Io { path: missing, .. }) if missing == path.display().to_string(),
        ));

        fs::write(&path, "{").unwrap();
        assert!(matches!(
            handler.load(&directory, ()),
            Err(CheckpointError::InvalidFile { path: invalid, .. }) if invalid == path.display().to_string(),
        ));
    }
}
