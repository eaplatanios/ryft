//! Save small values such as training configurations, iterator positions or step counters as JSON.
//!
//! Pass [`JsonHandler::default`](Default::default) to [`Context::new`](crate::Context::new) to save a single value in
//! `state/metadata`. Pass `()` to [`Context::load`](crate::Context::load) to read it back.
//!
//! To save a configuration alongside model weights, pair it with the same handler under the name `config` in
//! [`Checkpointables`](crate::Checkpointables). The handler writes `config/metadata`. To use `config/settings.json`
//! instead, pass just `"settings.json"` to [`JsonHandler::new`].

use std::marker::PhantomData;

use serde::Serialize;
use serde::de::DeserializeOwned;

use ryft_core::FileSystemPath;
use ryft_core::filesystems::is_child_name;

use crate::handlers::{CheckpointableHandler, CheckpointableLoader, CheckpointableSaver};
use crate::metadata::{read_json, write_json};
use crate::{CheckpointError, MultiprocessingOptions};

#[cfg(feature = "xla")]
use crate::contexts::CheckpointTransferContext;
#[cfg(feature = "xla")]
use crate::metadata::decode_json;

/// Stores a [`Serialize`](trait@Serialize) value as pretty-printed JSON. Only the primary process writes the file.
/// To read the value as [`serde_json::Value`], use the same file name and pass `()` to [`CheckpointableLoader::load`].
/// To read a typed configuration directly, pass [`PhantomData::<T>`](PhantomData) for a [`DeserializeOwned`] type
/// `T`. This preserves the file name and line number when the stored JSON does not match the requested type.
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

impl<T: ?Sized + Serialize> CheckpointableSaver<T> for JsonHandler {
    fn save(
        &self,
        directory: &FileSystemPath,
        checkpointable: &T,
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

    fn load(&self, directory: &FileSystemPath, input: ()) -> Result<Self::Output, CheckpointError> {
        let () = input;
        self.load(directory, PhantomData)
    }
}

impl<T: DeserializeOwned> CheckpointableLoader<PhantomData<T>> for JsonHandler {
    type Output = T;

    fn load(&self, directory: &FileSystemPath, input: PhantomData<T>) -> Result<T, CheckpointError> {
        let _ = input;
        let path = directory.join(&self.filename);

        #[cfg(feature = "xla")]
        if let Some(broadcast) = directory.context().broadcast() {
            return decode_json(&path, &broadcast.read_json(&path)?);
        }

        read_json(&path)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use pretty_assertions::assert_eq;
    use serde_json::json;
    use tempfile::tempdir;

    use ryft_core::FileSystemError;

    #[cfg(feature = "object-store")]
    use crate::tests::test_object_store_root;

    use super::*;

    #[test]
    fn test_json_handler_new() {
        assert_eq!(JsonHandler::new("config.json").unwrap().filename(), "config.json");
        assert_eq!(
            JsonHandler::new("../config"),
            Err(CheckpointError::InvalidArgument {
                message: "expected a single path component for the JSON file name, got `../config`".to_string(),
            }),
        );
    }

    #[test]
    fn test_json_handler_default() {
        let handler = JsonHandler::default();
        assert_eq!(handler.filename(), "metadata");
        assert_eq!(handler.name(), "JsonHandler");
    }

    #[test]
    fn test_json_handler_save() {
        #[derive(Serialize)]
        struct Config<'s> {
            step: u64,
            names: &'s [&'s str],
        }

        let temporary = tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let handler = JsonHandler::new("state.json").unwrap();
        let checkpointable = Config { step: 3, names: &["a", "b"] };

        assert_eq!(handler.save(&directory, &checkpointable, &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(
            fs::read_to_string(temporary.path().join("state.json")).unwrap(),
            serde_json::to_string_pretty(&checkpointable).unwrap(),
        );
        assert_eq!(handler.load(&directory, ()), Ok(json!({"step": 3, "names": ["a", "b"]})));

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
        let directory = FileSystemPath::from(temporary.path());
        let handler = JsonHandler::default();
        let path = temporary.path().join("metadata");
        assert!(matches!(
            handler.load(&directory, ()),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path: missing, .. }))
                if missing == path.display().to_string(),
        ));

        fs::write(&path, "{").unwrap();
        assert!(matches!(
            handler.load(&directory, ()),
            Err(CheckpointError::InvalidFile { path: invalid, .. }) if invalid == path.display().to_string(),
        ));
    }

    #[test]
    fn test_json_handler_load_typed() {
        let temporary = tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let handler = JsonHandler::new("counter.json").unwrap();
        let path = directory.join("counter.json");
        path.write(u128::MAX.to_string().as_bytes()).unwrap();
        assert_eq!(handler.load(&directory, PhantomData::<u128>), Ok(u128::MAX));
        assert!(matches!(
            handler.load(&directory, PhantomData::<u8>),
            Err(CheckpointError::InvalidFile { path: invalid, .. }) if invalid == path.to_string(),
        ));
    }
}
