//! A [`Publication`] makes several files visible in one step, so that no reader finds a directory with only some of
//! them. [`FileSystemPath::publication`] starts one for a directory. Write the files below [`Publication::directory`]
//! and call [`Publication::finish`]:
//!
//! ```rust
//! # use ryft_core::{FileSystemError, FileSystemPath};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let root = tempfile::tempdir()?;
//! let directory = FileSystemPath::from(root.path()).join("model");
//! let publication = directory.publication()?;
//! publication.directory().join("config.json").write(b"{}")?;
//! publication.directory().join("weights").write(b"0123")?;
//! assert!(!directory.exists()?);
//!
//! publication.finish()?;
//! assert_eq!(directory.list()?, ["config.json", "weights"]);
//! # Ok(())
//! # }
//! ```
//!
//! Dropping a publication discards its files. A process that stops before it finishes or drops the publication can
//! leave them behind in storage, but readers never see them under the path of the directory.
//!
//! On a file system with atomic renames, such as a local disk, the publication writes into a sibling whose name ends in
//! [`PUBLICATION_SUFFIX`] and renames it. The directory itself must not exist when the publication finishes. The next
//! publication for the same directory removes a sibling that an interrupted one left behind, so only one process can
//! publish a directory at a time.
//!
//! Other file systems can implement [`publication`](crate::FileSystem::publication) themselves. For example,
//! `HuggingFaceFileSystem` turns it into one commit. There, [`Publication::directory`] has the path of the directory
//! itself and shows the files that already exist below it. The new files join them, and removing one takes effect with
//! the commit.
//!
//! Object stores cannot make several objects visible at once. They return [`FileSystemError::Unsupported`], so write
//! a marker file last instead and let readers wait for it.

use std::mem;

use crate::filesystems::{FileSystemError, FileSystemPath};

/// Suffix of the sibling that holds the files of an unfinished [`Publication`] on a file system with atomic renames.
pub const PUBLICATION_SUFFIX: &str = ".ryft-publication";

/// Files below one directory that become visible together. Dropping an unfinished publication discards its files and
/// ignores any errors.
pub trait Publication: Send {
    /// Returns the directory to write to until [`Self::finish`]. It can receive files right away. Its path and its file
    /// system can both differ from those of the published directory, so derive the paths of all files from this one.
    fn directory(&self) -> &FileSystemPath;

    /// Makes all files visible at once. Finish the writers of these files first.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if the destination of a rename exists and [`FileSystemError::Conflict`] if other
    /// changes prevent a commit. A storage error such as a lost response can leave the outcome unknown. The unpublished
    /// files are discarded after a failure, and [`FileSystemError::Recovery`] reports that this failed as well.
    fn finish(self: Box<Self>) -> Result<(), FileSystemError>;

    /// Discards all files and reports any errors, which dropping the publication would ignore.
    ///
    /// # Errors
    ///
    /// Returns an error if the file system cannot remove the files.
    fn discard(self: Box<Self>) -> Result<(), FileSystemError>;

    /// Releases the publication without removing a shared working directory. Use this after losing contact with
    /// another writer that may still be using the directory. Wait for all writers to stop before cleaning it up or
    /// starting another publication at the same path.
    ///
    /// The default drops the publication, which is sufficient when only this process has access to its files.
    fn abandon(self: Box<Self>) {}
}

/// [`Publication`] that writes to a sibling of the published directory and renames it.
pub(super) struct RenamedDirectory {
    /// Temporary sibling that receives the files.
    directory: FileSystemPath,

    /// Path of the published directory.
    destination: FileSystemPath,

    /// Whether [`Drop`] still has to remove [`Self::directory`].
    pending: bool,
}

impl RenamedDirectory {
    /// Creates the sibling after removing one that an interrupted publication left behind.
    pub(super) fn new(destination: FileSystemPath) -> Result<Self, FileSystemError> {
        let Some(name) = destination.path().file_name() else {
            return Err(FileSystemError::InvalidArgument {
                message: format!("cannot publish `{destination}`, which does not end in a directory name"),
            });
        };

        // The next publication of the sibling without the suffix would remove the published directory.
        if name.to_ascii_lowercase().as_encoded_bytes().ends_with(PUBLICATION_SUFFIX.as_bytes()) {
            return Err(FileSystemError::InvalidArgument {
                message: format!(
                    "cannot publish `{destination}`, which ends in the reserved suffix `{PUBLICATION_SUFFIX}`"
                ),
            });
        }

        // A case-insensitive lookup can find another directory with a differently capitalized name. Verify the exact
        // spelling in the parent listing before deleting anything. Joining `.` also handles a bare relative path.
        let directory = destination.with_name_suffix(PUBLICATION_SUFFIX);
        if directory.exists()? {
            let siblings = directory.parent().unwrap().join(".").list()?;
            let name = directory.file_name();
            if directory.filesystem().is_symlink(directory.path())?
                || !directory.is_directory()?
                || !siblings.iter().any(|sibling| Some(sibling.as_str()) == name)
            {
                return Err(FileSystemError::Io {
                    path: directory.to_string(),
                    message: "the path is reserved for publications but something else exists there".to_string(),
                });
            }
            directory.remove()?;
        }

        directory.create_directory()?;
        Ok(Self { directory, destination, pending: true })
    }

    /// Removes the sibling unless a rename or an earlier call already did.
    fn remove(&mut self) -> Result<(), FileSystemError> {
        if mem::take(&mut self.pending) && self.directory.exists()? { self.directory.remove() } else { Ok(()) }
    }
}

impl Publication for RenamedDirectory {
    fn directory(&self) -> &FileSystemPath {
        &self.directory
    }

    fn finish(mut self: Box<Self>) -> Result<(), FileSystemError> {
        // A rename can also report an error after it has succeeded, such as a failed synchronization.
        match self.directory.rename(&self.destination) {
            Ok(()) => {
                self.pending = false;
                Ok(())
            }
            Err(error) => Err(error.with_recovery(self.remove())),
        }
    }

    fn discard(mut self: Box<Self>) -> Result<(), FileSystemError> {
        self.remove()
    }

    fn abandon(mut self: Box<Self>) {
        self.pending = false;
    }
}

impl Drop for RenamedDirectory {
    fn drop(&mut self) {
        // Only an explicit discard can report a cleanup failure.
        drop(self.remove());
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_renamed_directory_new_errors() {
        let root = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(root.path());
        let path = root.join("..");
        assert_eq!(
            path.publication().err(),
            Some(FileSystemError::InvalidArgument {
                message: format!("cannot publish `{path}`, which does not end in a directory name"),
            }),
        );

        let path = root.join("model.RYFT-PUBLICATION");
        assert_eq!(
            path.publication().err(),
            Some(FileSystemError::InvalidArgument {
                message: format!("cannot publish `{path}`, which ends in the reserved suffix `.ryft-publication`"),
            }),
        );

        let directory = root.join("model");
        // A file cannot be the remainder of a publication, so it has to stay.
        let reserved = root.join("model.ryft-publication");
        reserved.write(b"notes").unwrap();
        assert_eq!(
            directory.publication().err(),
            Some(FileSystemError::Io {
                path: reserved.to_string(),
                message: "the path is reserved for publications but something else exists there".to_string(),
            }),
        );
        assert_eq!(reserved.read(), Ok(b"notes".to_vec()));
    }

    #[test]
    fn test_renamed_directory_finish() {
        let root = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(root.path());
        let directory = root.join("model");
        let publication = directory.publication().unwrap();
        assert_eq!(publication.directory(), &root.join("model.ryft-publication"));
        publication.directory().join("nested").create_directory().unwrap();
        publication.directory().join("nested/weights").write(b"0123").unwrap();
        assert_eq!(directory.exists(), Ok(false));

        assert_eq!(publication.finish(), Ok(()));
        assert_eq!(root.list(), Ok(vec!["model".to_string()]));
        assert_eq!(directory.join("nested/weights").read(), Ok(b"0123".to_vec()));
    }

    #[test]
    fn test_renamed_directory_finish_existing_destination() {
        let root = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(root.path());

        // The destination can appear while the files are written.
        let directory = root.join("model");
        let publication = directory.publication().unwrap();
        directory.create_directory().unwrap();
        assert_eq!(
            publication.finish(),
            Err(FileSystemError::Io {
                path: directory.to_string(),
                message: "the destination already exists".to_string(),
            }),
        );
        assert_eq!(root.list(), Ok(vec!["model".to_string()]));
    }

    #[test]
    fn test_renamed_directory_discard() {
        let root = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(root.path());
        let directory = root.join("model");
        directory.join("nested").create_directory().unwrap();

        // Discarding files leaves the published directory intact.
        let publication = directory.publication().unwrap();
        publication.directory().join("weights").write(b"4567").unwrap();
        assert_eq!(publication.discard(), Ok(()));
        assert_eq!(root.list(), Ok(vec!["model".to_string()]));

        let publication = directory.publication().unwrap();
        publication.directory().join("weights").write(b"4567").unwrap();

        // Dropping an unfinished publication has the same effect as discarding it.
        drop(publication);
        assert_eq!(root.list(), Ok(vec!["model".to_string()]));
        assert_eq!(directory.list(), Ok(vec!["nested".to_string()]));
    }

    #[test]
    fn test_renamed_directory_abandon() {
        let root = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(root.path());
        let publication = root.join("model").publication().unwrap();
        let file = publication.directory().join("stale");
        file.write(b"0").unwrap();
        publication.abandon();
        assert_eq!(file.read(), Ok(b"0".to_vec()));

        // The trailing separator must not turn the temporary directory into a child.
        let directory = root.join("model/");
        let publication = directory.publication().unwrap();
        publication.directory().join("weights").write(b"1").unwrap();
        assert_eq!(publication.finish(), Ok(()));
        assert_eq!(directory.list(), Ok(vec!["weights".to_string()]));
    }
}
