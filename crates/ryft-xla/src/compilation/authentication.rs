//! Authentication of native code stored in a [`DiskCache`].
//!
//! The cache may be shared with other users. The signing key lives separately, by default in the user's private Ryft
//! directory. Machines that share entries through a [remote directory](DiskCache::with_remote_directory) need the same
//! key, which [`DiskCache::with_key_file`] provides. Anyone with the key can produce valid entries, so the accounts
//! that can read it, their home directories, and their compilers must be trusted. Authentication covers the purpose,
//! exact compilation key, and complete payload. The caller still checks that the authenticated result is compatible
//! with the current invocation.

use std::io::{Error, ErrorKind};
use std::path::Path;

#[cfg(all(unix, not(test)))]
use std::env::home_dir;
#[cfg(unix)]
use std::fs::{DirBuilder, File};
#[cfg(unix)]
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};

use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;

#[cfg(unix)]
use tempfile::NamedTempFile;

use ryft_core::DiskCache;

/// The consumer that may decode an authenticated record.
#[derive(Copy, Clone)]
pub(crate) enum Purpose {
    /// A complete executable and its invocation metadata.
    Executable,

    /// A kernel artifact selected before XLA compilation.
    Kernel,
}

/// A secret shared by the compiler processes that trust each other's entries. Never serialize it or include it in
/// diagnostics.
pub(crate) struct CacheKey {
    /// Random key material for HMAC-SHA-256.
    secret: [u8; 32],
}

impl CacheKey {
    /// Loads the key from the [key file](DiskCache::key_file) of `cache`. Without one, loads or initializes the local
    /// key of the user. Unavailable or insecure storage disables authenticated caching.
    #[cfg(all(unix, not(test)))]
    pub(crate) fn load(cache: &DiskCache) -> Option<Self> {
        match cache.key_file() {
            Some(path) => Self::load_file(path, cache).ok(),
            None => Self::load_in(&home_dir()?, cache),
        }
    }

    /// Platforms without a supported private key store can still compile locally.
    #[cfg(all(not(unix), not(test)))]
    pub(crate) fn load(_cache: &DiskCache) -> Option<Self> {
        None
    }

    /// Loads the key from the file at `path`, which the caller supplied for `cache`. Unlike the local key, the file is
    /// never created and can be a symbolic link, as in the secrets that container platforms mount.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, if it is in the directory of `cache`, if other users can access it,
    /// or if it does not contain a key. The error names the file but never includes its contents.
    #[cfg(unix)]
    pub(crate) fn load_file(path: &Path, cache: &DiskCache) -> Result<Self, Error> {
        let invalid = |kind: ErrorKind, message: &str| {
            Error::new(
                kind,
                format!("cannot use the key file `{}` of the compilation cache: {message}", path.display()),
            )
        };

        let unreadable = |error: Error| invalid(error.kind(), &error.to_string());

        let resolved = path.canonicalize().map_err(unreadable)?;
        if resolved.starts_with(cache.directory().canonicalize().map_err(unreadable)?) {
            return Err(invalid(ErrorKind::InvalidInput, "it must not be in the directory of the cache"));
        }

        // Opening a named pipe without this flag would wait for a writer.
        let file = File::options().read(true).custom_flags(libc::O_NONBLOCK).open(resolved);
        let file = file.map_err(unreadable)?;
        let metadata = file.metadata().map_err(unreadable)?;
        if !metadata.is_file() || metadata.uid() != effective_user() || metadata.mode() & 0o077 != 0 {
            return Err(invalid(ErrorKind::PermissionDenied, "it must be a regular file that only you can access"));
        }

        let key = if metadata.len() == 32 { Self::read(file) } else { None };
        key.ok_or_else(|| invalid(ErrorKind::InvalidData, "it must contain exactly 32 random bytes"))
    }

    /// Platforms without file ownership and permissions cannot protect a key file.
    #[cfg(not(unix))]
    pub(crate) fn load_file(_path: &Path, _cache: &DiskCache) -> Result<Self, Error> {
        Err(Error::new(ErrorKind::Unsupported, "key files for the compilation cache are only supported on Unix"))
    }

    /// Opens only user-owned storage under a trusted home. An existing unsafe or malformed key is never overwritten.
    #[cfg(unix)]
    fn load_in(home: &Path, cache: &DiskCache) -> Option<Self> {
        let user = effective_user();
        let metadata = home.symlink_metadata().ok()?;
        if !home.is_absolute() || !metadata.is_dir() || metadata.uid() != user || metadata.mode() & 0o022 != 0 {
            return None;
        }

        let directory = home.canonicalize().ok()?.join(".ryft");
        if directory.starts_with(cache.directory().canonicalize().ok()?) {
            return None;
        }

        if let Err(error) = DirBuilder::new().mode(0o700).create(&directory)
            && error.kind() != ErrorKind::AlreadyExists
        {
            return None;
        }

        let metadata = directory.symlink_metadata().ok()?;
        if !metadata.is_dir() || metadata.uid() != user || metadata.mode() & 0o777 != 0o700 {
            return None;
        }

        let path = directory.join("cache.key");
        let mut options = File::options();
        options.read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        let file = match options.open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                // Publish a complete key without replacing another process's winning key. Every contender reads
                // back the same file and applies the same ownership and permission checks.
                let mut secret = [0; 32];
                getrandom::fill(&mut secret).ok()?;
                let mut temporary = NamedTempFile::new_in(&directory).ok()?;
                temporary.write_all(&secret).ok()?;
                if let Err(error) = temporary.persist_noclobber(&path)
                    && error.error.kind() != ErrorKind::AlreadyExists
                {
                    return None;
                }
                options.open(path).ok()?
            }
            Err(_) => return None,
        };

        let metadata = file.metadata().ok()?;
        if !metadata.is_file()
            || metadata.uid() != user
            || metadata.mode() & 0o777 != 0o600
            || metadata.nlink() != 1
            || metadata.len() != 32
        {
            return None;
        }

        Self::read(file)
    }

    /// Reads the secret from a `file` whose length and permissions the caller has checked.
    #[cfg(unix)]
    fn read(mut file: File) -> Option<Self> {
        let mut secret = [0; 32];
        file.read_exact(&mut secret).ok()?;

        // A zero-filled file can have the right length even if its contents were lost before reaching storage.
        (secret != [0; 32]).then_some(Self { secret })
    }

    /// Prepends the authentication tag to trusted compiler output.
    pub(crate) fn seal(&self, purpose: Purpose, key: &[u8], bytes: &[u8]) -> Vec<u8> {
        let tag = self.authenticate(purpose, key, bytes).finalize().into_bytes();
        [tag.as_slice(), bytes].concat()
    }

    /// Returns the original payload only after verifying the complete record against the expected purpose and key.
    pub(crate) fn open<'b>(&self, purpose: Purpose, key: &[u8], bytes: &'b [u8]) -> Option<&'b [u8]> {
        let (tag, payload) = bytes.split_at_checked(32)?;
        self.authenticate(purpose, key, payload).verify_slice(tag).ok()?;
        Some(payload)
    }

    /// Versioned prefixes separate the two consumers. The length fixes the boundary between the key and payload.
    fn authenticate(&self, purpose: Purpose, key: &[u8], bytes: &[u8]) -> Hmac<Sha256> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.secret).unwrap();
        mac.update(match purpose {
            Purpose::Executable => b"ryft:xla:executable:v1",
            Purpose::Kernel => b"ryft:xla:kernel:v1",
        });
        mac.update(&(key.len() as u64).to_le_bytes());
        mac.update(key);
        mac.update(bytes);
        mac
    }
}

/// Returns the user whose permissions this process has.
#[cfg(unix)]
fn effective_user() -> u32 {
    // SAFETY: Reading the effective user ID takes no arguments and has no preconditions.
    unsafe { libc::geteuid() }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::fs::{Permissions, hard_link, remove_file, rename, set_permissions, write};
    #[cfg(unix)]
    use std::os::unix::fs::{PermissionsExt, symlink};
    #[cfg(unix)]
    use std::sync::Barrier;
    #[cfg(unix)]
    use std::thread::scope;

    use hex::encode;
    use pretty_assertions::assert_eq;

    #[cfg(unix)]
    use tempfile::{TempDir, tempdir};

    use super::*;

    impl CacheKey {
        /// Unit tests use a separate key in place of the local key of the user. Storage tests exercise the real loader
        /// with temporary home directories.
        pub(crate) fn load(cache: &DiskCache) -> Option<Self> {
            match cache.key_file() {
                Some(path) => Self::load_file(path, cache).ok(),
                None => Some(Self::for_test()),
            }
        }

        /// A deterministic key for testing local cache entries without accessing the user's home directory.
        pub(crate) fn for_test() -> Self {
            Self { secret: [0; 32] }
        }
    }

    /// Keeps the test key separate from the disk cache without changing the process environment.
    #[cfg(unix)]
    fn storage() -> (TempDir, DiskCache) {
        let home = tempdir().unwrap();
        set_permissions(home.path(), Permissions::from_mode(0o700)).unwrap();
        let cache = DiskCache::open(home.path().join("cache")).unwrap();
        (home, cache)
    }

    #[cfg(unix)]
    #[test]
    fn test_cache_key_load() {
        let (home, cache) = storage();
        let barrier = Barrier::new(4);
        let records = scope(|scope| {
            let writers = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        CacheKey::load_in(home.path(), &cache).unwrap().seal(Purpose::Kernel, b"key", b"artifact")
                    })
                })
                .collect::<Vec<_>>();
            writers.into_iter().map(|writer| writer.join().unwrap()).collect::<Vec<_>>()
        });

        let directory = home.path().join(".ryft");
        let path = directory.join("cache.key");
        assert_eq!(directory.metadata().unwrap().mode() & 0o777, 0o700);
        assert_eq!(path.metadata().unwrap().mode() & 0o777, 0o600);
        let reader = CacheKey::load_in(home.path(), &cache).unwrap();
        for record in &records {
            assert_eq!(reader.open(Purpose::Kernel, b"key", record), Some(b"artifact".as_slice()));
        }

        let (other, _) = storage();
        let independent = CacheKey::load_in(other.path(), &cache).unwrap();
        assert_eq!(independent.open(Purpose::Kernel, b"key", &records[0]), None);
        remove_file(path).unwrap();
        let rotated = CacheKey::load_in(home.path(), &cache).unwrap();
        assert_eq!(rotated.open(Purpose::Kernel, b"key", &records[0]), None);
    }

    #[cfg(unix)]
    #[test]
    fn test_cache_key_load_file() {
        let (home, cache) = storage();
        let path = home.path().join("shared.key");
        write(&path, [7; 32]).unwrap();
        set_permissions(&path, Permissions::from_mode(0o400)).unwrap();
        let record = CacheKey { secret: [7; 32] }.seal(Purpose::Executable, b"key", b"program");
        let key = CacheKey::load_file(&path, &cache).unwrap();
        assert_eq!(key.open(Purpose::Executable, b"key", &record), Some(b"program".as_slice()));

        // Container platforms mount secrets as symbolic links.
        let alias = home.path().join("alias");
        symlink(&path, &alias).unwrap();
        let key = CacheKey::load_file(&alias, &cache).unwrap();
        assert_eq!(key.open(Purpose::Executable, b"key", &record), Some(b"program".as_slice()));
    }

    #[cfg(unix)]
    #[test]
    fn test_cache_key_load_file_rejects_invalid_files() {
        let (home, cache) = storage();
        let error = |path: &Path| {
            let error = CacheKey::load_file(path, &cache).err().unwrap();
            let prefix = format!("cannot use the key file `{}` of the compilation cache: ", path.display());
            (error.kind(), error.to_string().strip_prefix(&prefix).unwrap().to_string())
        };

        let path = home.path().join("shared.key");
        assert_eq!(error(&path).0, ErrorKind::NotFound);
        let unprotected = "it must be a regular file that only you can access".to_string();
        assert_eq!(error(home.path()), (ErrorKind::PermissionDenied, unprotected.clone()));
        write(&path, [7; 32]).unwrap();
        set_permissions(&path, Permissions::from_mode(0o640)).unwrap();
        assert_eq!(error(&path), (ErrorKind::PermissionDenied, unprotected));

        set_permissions(&path, Permissions::from_mode(0o600)).unwrap();
        let malformed = (ErrorKind::InvalidData, "it must contain exactly 32 random bytes".to_string());
        for contents in [vec![], vec![7; 31], vec![7; 33], vec![0; 32]] {
            write(&path, contents).unwrap();
            assert_eq!(error(&path), malformed);
        }

        let path = cache.directory().join("shared.key");
        write(&path, [7; 32]).unwrap();
        set_permissions(&path, Permissions::from_mode(0o600)).unwrap();
        let misplaced = "it must not be in the directory of the cache".to_string();
        assert_eq!(error(&path), (ErrorKind::InvalidInput, misplaced));
    }

    #[cfg(unix)]
    #[test]
    fn test_cache_key_load_rejects_unprotected_storage() {
        let (home, cache) = storage();
        let directory = home.path().join(".ryft");
        let path = directory.join("cache.key");
        let shared = DiskCache::open(home.path()).unwrap();
        assert!(CacheKey::load_in(home.path(), &shared).is_none());
        assert!(!directory.exists());

        set_permissions(home.path(), Permissions::from_mode(0o770)).unwrap();
        assert!(CacheKey::load_in(home.path(), &cache).is_none());
        set_permissions(home.path(), Permissions::from_mode(0o700)).unwrap();
        let key = CacheKey::load_in(home.path(), &cache).unwrap();
        let record = key.seal(Purpose::Executable, b"key", b"program");
        set_permissions(&directory, Permissions::from_mode(0o755)).unwrap();
        assert!(CacheKey::load_in(home.path(), &cache).is_none());
        set_permissions(&directory, Permissions::from_mode(0o700)).unwrap();
        set_permissions(&path, Permissions::from_mode(0o640)).unwrap();
        assert!(CacheKey::load_in(home.path(), &cache).is_none());
        set_permissions(&path, Permissions::from_mode(0o600)).unwrap();
        let restored = CacheKey::load_in(home.path(), &cache).unwrap();
        assert_eq!(restored.open(Purpose::Executable, b"key", &record), Some(b"program".as_slice()));

        for length in [0, 31, 32, 33] {
            write(&path, vec![0u8; length]).unwrap();
            assert!(CacheKey::load_in(home.path(), &cache).is_none());
            assert_eq!(path.metadata().unwrap().len(), length as u64);
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_cache_key_load_rejects_links() {
        let (home, cache) = storage();
        let directory = home.path().join(".ryft");
        let path = directory.join("cache.key");
        let alias = home.path().join("alias");
        CacheKey::load_in(home.path(), &cache).unwrap();

        symlink(&directory, &alias).unwrap();
        assert!(CacheKey::load_in(home.path(), &DiskCache::open(&alias).unwrap()).is_none());
        remove_file(&alias).unwrap();
        hard_link(&path, &alias).unwrap();
        assert!(CacheKey::load_in(home.path(), &cache).is_none());
        remove_file(&alias).unwrap();
        rename(&path, &alias).unwrap();
        symlink(&alias, &path).unwrap();
        assert!(CacheKey::load_in(home.path(), &cache).is_none());
        remove_file(&path).unwrap();
        rename(&alias, &path).unwrap();
        rename(&directory, &alias).unwrap();
        symlink(&alias, &directory).unwrap();
        assert!(CacheKey::load_in(home.path(), &cache).is_none());
    }

    #[test]
    fn test_cache_key_seal() {
        let key = CacheKey::for_test();
        let bytes = key.seal(Purpose::Executable, b"key", b"program");
        assert_eq!(encode(&bytes[..32]), "14940060b219335e179d7edf475931514b290c3de57cb88c44ccbc9138e22722");
        assert_eq!(&bytes[32..], b"program");
    }

    #[test]
    fn test_cache_key_open() {
        let key = CacheKey::for_test();
        let mut bytes = key.seal(Purpose::Executable, b"key", b"program");
        assert_eq!(key.open(Purpose::Executable, b"key", &bytes), Some(b"program".as_slice()));
        assert_eq!(key.open(Purpose::Kernel, b"key", &bytes), None);
        assert_eq!(key.open(Purpose::Executable, b"new", &bytes), None);
        assert_eq!(key.open(Purpose::Executable, b"key", b"program"), None);
        assert_eq!(key.open(Purpose::Executable, b"key", &bytes[..38]), None);

        // Moving a byte across the key boundary preserves the concatenation of the key and payload.
        let shifted = [&bytes[..32], b"yprogram"].concat();
        assert_eq!(key.open(Purpose::Executable, b"ke", &shifted), None);
        bytes[0] ^= 1;
        assert_eq!(key.open(Purpose::Executable, b"key", &bytes), None);
        bytes[0] ^= 1;
        bytes[38] ^= 1;
        assert_eq!(key.open(Purpose::Executable, b"key", &bytes), None);
    }
}
