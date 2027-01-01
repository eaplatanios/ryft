//! Use [`HuggingFaceFileSystem`] to read and write the files of a model or dataset repository on the
//! [Hugging Face Hub](https://huggingface.co) without a local copy of the repository. Enable the `hugging-face`
//! feature.
//!
//! ```rust,no_run
//! # use std::sync::Arc;
//! # use ryft_core::{FileSystemPath, HuggingFaceFileSystem};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let filesystem = HuggingFaceFileSystem::dataset("openai/gsm8k")?.with_revision("main");
//! let root = FileSystemPath::new(Arc::new(filesystem), "");
//! assert_eq!(root.join("main").list()?, ["test-00000-of-00001.parquet", "train-00000-of-00001.parquet"]);
//!
//! // Read the first four bytes of a file.
//! assert_eq!(root.join("main/test-00000-of-00001.parquet").read_range(0..4)?, b"PAR1");
//! # Ok(())
//! # }
//! ```
//!
//! # Revisions
//!
//! A revision is a branch, a tag or a commit. The first operation looks up its commit and lists all files of the
//! repository at that commit. This takes one request per 1,000 files and directories. Later operations use the same
//! commit until this file system or one of its clones changes a file or finds a conflict in
//! [`FileSystem::compare_and_swap`]. Use [`HuggingFaceFileSystem::pinned`] to keep reading the same files across those
//! changes. Create another file system to see changes by other clients.
//!
//! [`HuggingFaceFileSystem::commit`] returns the commit. Record it if you want to read the same files again later.
//!
//! # Writing Files
//!
//! Every change is a commit. Use [`HuggingFaceFileSystem::begin_commit`] to choose the message and publish several
//! files together. The returned [`Publication`] starts at the root of the repository.
//!
//! ```rust,no_run
//! # use ryft_core::{HuggingFaceFileSystem, RepositoryVisibility};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let filesystem = HuggingFaceFileSystem::model("team/classifier")?.with_token_from_environment()?;
//! filesystem.create_repository(RepositoryVisibility::Private)?;
//!
//! let publication = filesystem.begin_commit("Upload the first version")?;
//! publication.directory().join("config.json").write(b"{}")?;
//! publication.directory().join("labels.txt").write(b"cat")?;
//! publication.finish()?;
//! assert_eq!(filesystem.files()?, ["config.json", "labels.txt"]);
//! # Ok(())
//! # }
//! ```
//!
//! Outside of a publication, each write and each removal creates its own commit. After a commit, the file system and
//! its clones read from it. The first operation then lists the files again.
//!
//! The Hub rejects a commit with [`FileSystemError::Conflict`] if someone else has changed the branch since the commit
//! that the file system reads. Create another file system to continue from the updated branch. If the Hub does not
//! answer a request for a commit, the file system checks whether the commit exists before it tries again.
//!
//! [`FileSystem::compare_and_swap`] only depends on the contents of its own file. After a conflict, the file
//! system and its clones move to the latest commit of the branch, and the operation starts again. It only returns
//! [`FileSystemError::Conflict`] if the file itself is different there, or after five attempts if the branch keeps
//! changing. In both cases, reading the file returns its contents at the latest commit. A [`Publication`] that started
//! before the move fails with a conflict, because it depends on all files of its commit.
//!
//! Call [`HuggingFaceFileSystem::with_pull_request`] to open a pull request instead of changing the branch. You cannot
//! change files if the revision is a commit.
//!
//! The Hub stores most files in [Xet](https://huggingface.co/docs/hub/xet), which splits them into chunks and only
//! receives those that it does not have yet. A file of more than 16 MiB goes there while you write it. Its commit then
//! only refers to it, so you cannot read it before that. A commit keeps up to 64 MiB of smaller files in memory, in
//! addition to small text files, which are part of its last request. The [memory limits](TransferContext) of an
//! operation do not include these buffers. A canceled or failed upload leaves the repository unchanged.
//!
//! # Access Tokens
//!
//! Private and gated repositories need an [access token](https://huggingface.co/docs/hub/security-tokens),
//! and the Hub allows more requests with one. Pass it to [`HuggingFaceFileSystem::with_token`], or let
//! [`HuggingFaceFileSystem::with_token_from_environment`] read it from `HF_TOKEN`. The file system never looks for a
//! token by itself. It does not include the token in errors or debug output, and it only sends the token to the Hub.
//! The Hub redirects most downloads to other hosts, which receive a signed address instead. Xet receives a temporary
//! token that the Hub creates for each upload. Changing files needs a token with write access to the repository.
//!
//! # Requests
//!
//! Each range of up to 16 MiB takes one request, and larger ranges are split into parts of that size. The first
//! read of a file takes another request to find the address of its contents, which later reads use until it expires.
//! [`FileSystem::read_ranges_into`] combines adjacent ranges. Every read issues up to eight requests at once, which
//! makes large files much faster to read than a single request does. Use [`HuggingFaceFileSystem::with_concurrency`]
//! to change this limit.
//!
//! The Hub limits the number of requests in each window of five minutes. If it rejects one for this reason, the file
//! system waits until the next window begins. It also retries after lost connections and temporary server errors, and
//! continues an interrupted download with the first missing byte. An operation fails if five attempts in a row do.
//! A read with a [`TransferContext`] can be canceled while it waits.
//!
//! Calls block the calling thread. In async code, move them to a blocking task so that other tasks can keep running.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{Debug, Formatter};
use std::io::{Error as IoError, Write};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use std::{env, iter, mem};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::{TryStreamExt, stream};
use lru::LruCache;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue, LINK, RANGE, RETRY_AFTER};
use reqwest::{Client, Error as ClientError, Method, Request, Response, StatusCode, Url};
use serde::Deserialize;
use serde::de::{DeserializeOwned, IgnoredAny};
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use tempfile::TempDir;
use tokio::time::sleep;
use xet::XetError;
use xet::xet_session::{Sha256Policy, XetConfig, XetFileMetadata, XetSessionBuilder, XetStreamUpload, XetUploadCommit};

use crate::filesystems::publications::Publication;
use crate::filesystems::runtimes::BlockingRuntime;
use crate::filesystems::transfers::TransferContext;
use crate::filesystems::{
    DirectoryEntry, FileSystem, FileSystemError, FileSystemPath, FileWriter, ListingMode, StorageLocation,
    buffer_range, child_names, read_buffer, read_ranges, validate_range, validate_read_length,
};

/// Address of the Hub.
const ENDPOINT: &str = "https://huggingface.co";

/// Summary for changes made through the file system API.
const DEFAULT_COMMIT_MESSAGE: &str = "Update files using Ryft";

/// Branch on which the Hub stores the Parquet conversion of a dataset.
const CONVERSION_REVISION: &str = "refs/convert/parquet";

/// Number of file addresses to remember. Each one takes about 1 KiB.
const ADDRESS_CACHE_SIZE: NonZeroUsize = NonZeroUsize::new(16 << 10).unwrap();

/// Largest number of bytes to request at once.
const PART_SIZE: usize = 16 << 20;

/// Largest file to keep in memory until the commit. The Hub never accepts files of this size in a commit request,
/// so larger ones do not need its decision.
const MAXIMUM_BUFFER_SIZE: usize = 16 << 20;

/// Total size of the files to keep in memory before asking the Hub which of them can go to the content store.
const MAXIMUM_PENDING_SIZE: usize = 64 << 20;

/// Number of bytes that the Hub needs to detect the type of a file.
const SAMPLE_SIZE: usize = 512;

/// Largest number of files in one question about how to upload them.
const FILES_PER_REQUEST: usize = 256;

/// Number of failures in a row after which an operation gives up.
const MAXIMUM_ATTEMPT_COUNT: u32 = 5;

/// Delay before the second attempt. It doubles with each further attempt.
const RETRY_DELAY: Duration = Duration::from_secs(1);

/// Longest delay to accept from the server. The Hub counts requests in windows of five minutes.
const MAXIMUM_RETRY_DELAY: Duration = Duration::from_secs(10 * 60);

/// Longest time between two checks for cancellation while waiting.
const CANCELLATION_INTERVAL: Duration = Duration::from_millis(100);

/// Time to wait for a connection.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Time to wait for the next part of a response.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Time to wait for the Hub to create a commit.
const COMMIT_TIMEOUT: Duration = Duration::from_secs(10 * 60);

/// Reads the files of one repository on the Hugging Face Hub at one commit and creates new commits. Clones share their
/// connections, the list of files and the latest commit that one of them created. See the [module documentation](self)
/// for revisions, writing files, access tokens and requests.
#[derive(Clone)]
pub struct HuggingFaceFileSystem {
    /// Client for all requests except those that create a commit.
    client: Client,

    /// Address of the Hub.
    endpoint: Url,

    /// Kind of the repository as it appears in addresses, which is `models` or `datasets`.
    kind: &'static str,

    /// Name of the repository, including its owner.
    name: String,

    /// Branch, tag or commit to read.
    revision: String,

    /// Value of the authorization header, if any. It is marked as sensitive, which hides it from debug output.
    token: Option<HeaderValue>,

    /// Whether to open a pull request with the first commit.
    pull_request: bool,

    /// Maximum number of simultaneous range reads per batch.
    concurrency: usize,

    /// Total size of the gaps a path can include in a single gather.
    maximum_extra_read_bytes: usize,

    /// Largest number of bytes to request at once.
    part_size: usize,

    /// Delay before the second attempt of a request.
    retry_delay: Duration,

    /// Current state of the revision. The lock is held while loading the list of files, so that concurrent operations
    /// wait instead of listing the repository again.
    head: Arc<Mutex<Head>>,

    /// Held while creating a commit, so that clones do not create conflicting ones.
    commits: Arc<Mutex<()>>,

    /// Runtime that drives the client.
    runtime: BlockingRuntime,
}

impl HuggingFaceFileSystem {
    /// Creates a file system for the `main` branch of the model repository `name`, such as `openai/gpt-oss-20b`.
    /// This does not send any request.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if the HTTP client cannot be created.
    pub fn model<N: Into<String>>(name: N) -> Result<Self, FileSystemError> {
        Self::new("models", name.into())
    }

    /// Creates a file system for the `main` branch of the dataset repository `name`, such as `openai/gsm8k`.
    /// This does not send any request.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if the HTTP client cannot be created.
    pub fn dataset<N: Into<String>>(name: N) -> Result<Self, FileSystemError> {
        Self::new("datasets", name.into())
    }

    /// Opens the repository in a `location` that starts with `hf://`. Also returns the path within the repository.
    pub(super) fn parse(location: &str) -> Result<(Self, PathBuf), FileSystemError> {
        let parts = location.strip_prefix("hf://").unwrap_or(location).split('/').collect::<Vec<_>>();
        let (kind, parts) = match parts.as_slice() {
            ["datasets", parts @ ..] => ("datasets", parts),
            parts => ("models", parts),
        };

        let invalid_location = || FileSystemError::InvalidArgument {
            message: format!(
                "`{location}` does not have the form `hf://owner/name@revision/path` or \
                 `hf://datasets/owner/name@revision/path`, where each `/` in the revision is `%2F`",
            ),
        };

        // The Hub also has spaces and buckets, which this file system does not support. The revision `refs` is only the
        // beginning of a name such as `refs/pr/1`, whose other parts would become the path.
        let [owner, name, path @ ..] = parts else { return Err(invalid_location()) };
        let (name, revision) = name.split_once('@').unwrap_or((name, "main"));
        if ["", "spaces", "buckets"].contains(owner) || name.is_empty() || ["", "refs"].contains(&revision) {
            return Err(invalid_location());
        }

        let mut filesystem = Self::new(kind, format!("{owner}/{name}"))?.with_revision(revision.replace("%2F", "/"));
        if env::var_os("HF_TOKEN").is_some_and(|token| !token.is_empty()) {
            filesystem = filesystem.with_token_from_environment()?;
        }

        Ok((filesystem, path.iter().collect()))
    }

    /// Creates a file system for the repository `name` of the given `kind`.
    fn new(kind: &'static str, name: String) -> Result<Self, FileSystemError> {
        let client = Self::client(READ_TIMEOUT)
            .map_err(|error| FileSystemError::Io { path: name.clone(), message: describe(error) })?;
        let runtime = BlockingRuntime::new()
            .map_err(|error| FileSystemError::Io { path: name.clone(), message: error.to_string() })?;
        Ok(Self {
            client,
            endpoint: Url::parse(ENDPOINT).unwrap(),
            kind,
            name,
            revision: "main".to_string(),
            token: None,
            pull_request: false,
            concurrency: 8,
            maximum_extra_read_bytes: 0,
            part_size: PART_SIZE,
            retry_delay: RETRY_DELAY,
            head: Arc::default(),
            commits: Arc::default(),
            runtime,
        })
    }

    /// Reads the files at `revision`, which can be a branch, a tag or the full hash of a commit. The default is `main`.
    pub fn with_revision<R: Into<String>>(mut self, revision: R) -> Self {
        self.revision = revision.into();
        self.head = Arc::default();
        self
    }

    /// Sends the access `token` with every request to the Hub.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::InvalidArgument`] if an HTTP header cannot contain the token.
    pub fn with_token(mut self, token: &str) -> Result<Self, FileSystemError> {
        let mut token = HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| {
            FileSystemError::InvalidArgument { message: "the access token has an invalid character".to_string() }
        })?;
        token.set_sensitive(true);
        self.token = Some(token);
        self.head = Arc::default();
        Ok(self)
    }

    /// Sends the access token in the environment variable `HF_TOKEN` with every request to the Hub.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::InvalidArgument`] if the variable is not set or if an HTTP header cannot contain the
    /// token.
    pub fn with_token_from_environment(self) -> Result<Self, FileSystemError> {
        let token = env::var("HF_TOKEN").map_err(|_| FileSystemError::InvalidArgument {
            message: "the environment variable `HF_TOKEN` does not have a valid value".to_string(),
        })?;
        self.with_token(token.trim())
    }

    /// Sends requests to `endpoint` instead of `https://huggingface.co`, for example to use a mirror of the Hub. This
    /// host also receives the access token.
    ///
    /// The dataset viewer, which [`Self::parquet_conversion`] uses, must be at the subdomain `datasets-server` of the
    /// host. If the host is an IP address, it must answer these requests itself.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::InvalidArgument`] if `endpoint` is not an HTTP address.
    pub fn with_endpoint(mut self, endpoint: &str) -> Result<Self, FileSystemError> {
        self.endpoint = Url::parse(endpoint)
            .ok()
            .filter(|endpoint| matches!(endpoint.scheme(), "http" | "https"))
            .ok_or_else(|| FileSystemError::InvalidArgument {
                message: format!("`{endpoint}` is not a valid HTTP address"),
            })?;
        self.head = Arc::default();
        Ok(self)
    }

    /// Opens a pull request with the next commit instead of changing the branch if `pull_request` is `true`. Later
    /// commits of this file system and its clones go to the same pull request. [`Self::pull_request`] returns its
    /// address.
    pub fn with_pull_request(mut self, pull_request: bool) -> Self {
        self.pull_request = pull_request;
        self.head = Arc::default();
        self
    }

    /// Limits the number of concurrent requests of each read. The default is eight. Zero has the same effect as one.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
        self
    }

    /// Lets a path fetch up to `bytes` in gaps between successive ranges in a single
    /// [`read_ranges_into`](crate::filesystems::FileSystemPath::read_ranges_into) call. The default of zero reads only
    /// the requested bytes.
    pub fn with_maximum_extra_read_bytes(mut self, bytes: usize) -> Self {
        self.maximum_extra_read_bytes = bytes;
        self
    }

    /// Returns the name of the repository, including its owner.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the hash of the commit that this file system reads.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if the repository or the revision does not exist or cannot be accessed.
    pub fn commit(&self) -> Result<String, FileSystemError> {
        // Copy the hash first because loading the snapshot needs the same lock.
        let commit = self.head().commit.clone();
        commit.map_or_else(|| Ok(self.snapshot()?.commit.clone()), Ok)
    }

    /// Returns the address of the pull request that this file system or one of its clones has opened, if any.
    pub fn pull_request(&self) -> Option<String> {
        self.head().pull_request.clone()
    }

    /// Returns a read-only view of the current commit. Use it when several reads must agree, such as when building
    /// an index and then reading the files at the offsets in that index. The view shares the connections, file list
    /// and cached download addresses, but later writes through this file system or its clones leave the view unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if the repository or the revision cannot be accessed.
    pub fn pinned(&self) -> Result<Self, FileSystemError> {
        let snapshot = self.snapshot()?;
        let mut pinned = self.clone().with_revision(snapshot.commit.clone());
        pinned.pull_request = false;
        pinned.head().snapshot = Some(snapshot);
        Ok(pinned)
    }

    /// Creates the repository on the Hub. This is never done automatically.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Conflict`] if the repository exists already. Returns [`FileSystemError::Io`] if the
    /// access token does not allow this or if the request fails. The repository can exist after a lost response.
    pub fn create_repository(&self, visibility: RepositoryVisibility) -> Result<(), FileSystemError> {
        let mut url = self.endpoint.clone();
        url.path_segments_mut().unwrap().pop_if_empty().extend(["api", "repos", "create"]);
        let mut body = json!({
            "type": self.kind.trim_end_matches('s'),
            "name": self.name,
            "private": visibility == RepositoryVisibility::Private,
        });
        if let Some((owner, name)) = self.name.split_once('/') {
            body["organization"] = owner.into();
            body["name"] = name.into();
        }

        // Do not try again after a lost response, because the repository would then exist for the wrong reason.
        let mut request = Request::new(Method::POST, url);
        request.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        *request.body_mut() = Some(body.to_string().into());
        let response = async { Ok(self.send(&self.client, &self.name, request).await.map(drop)) };
        self.runtime.block_on(response)?.map_err(|error| match error.status {
            Some(StatusCode::CONFLICT) => FileSystemError::Conflict { path: self.name.clone() },
            _ => error.source,
        })
    }

    /// Returns the paths of all files in the repository, sorted by their bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if the repository or the revision does not exist or cannot be accessed.
    pub fn files(&self) -> Result<Vec<String>, FileSystemError> {
        Ok(self.snapshot()?.files.keys().cloned().collect())
    }

    /// Returns the Git hash of the file at `path`, which is one of [`Self::files`]. It identifies the contents of the
    /// file, so it stays the same in later commits until the file changes. This does not download the file.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if the file does not exist or if the repository or the revision cannot be
    /// accessed.
    pub fn blob_id(&self, path: &str) -> Result<String, FileSystemError> {
        let snapshot = self.snapshot()?;
        let file = snapshot.files.get(path).ok_or_else(|| io_error(Path::new(path), "no such file"))?;
        Ok(file.blob_id.clone())
    }

    /// Returns the metadata at the start of the model or dataset card, or [`None`] if the repository has no metadata.
    /// Only define the fields of `T` that you need.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::InvalidFile`] if the metadata is not a valid `T`, and [`FileSystemError::Io`] if the
    /// repository or the revision does not exist or cannot be accessed.
    pub fn card<T: DeserializeOwned>(&self) -> Result<Option<T>, FileSystemError> {
        let snapshot = self.snapshot()?;
        let card = snapshot.card.as_ref().map(T::deserialize).transpose();
        card.map_err(|error| FileSystemError::InvalidFile { path: "README.md".to_string(), message: error.to_string() })
    }

    /// Returns a file system for the [Parquet files](https://huggingface.co/docs/dataset-viewer/parquet) that the Hub
    /// created from this commit of a dataset. It has the same settings as this one.
    ///
    /// The files of each split are in the directory `configuration/split`, or in `configuration/partial-split` if the
    /// Hub converted only the beginning of a large split.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Unsupported`] if the Hub has only converted another commit. It usually converts the
    /// latest commit on the `main` branch. Returns [`FileSystemError::Io`] if it cannot convert the dataset at all.
    pub fn parquet_conversion(&self) -> Result<Self, FileSystemError> {
        let commit = self.commit()?;
        let mut viewer = self.viewer();
        viewer.set_path("parquet");
        viewer.query_pairs_mut().append_pair("dataset", &self.name);

        let (headers, _) = self.runtime.block_on(self.request::<IgnoredAny>(&viewer, None))?;
        let converted = headers.get("x-revision").and_then(|revision| revision.to_str().ok()).unwrap_or("unknown");
        if converted != commit {
            return Err(FileSystemError::Unsupported {
                path: self.name.clone(),
                message: format!("the Hub converted the commit {converted} to Parquet but not {commit}"),
            });
        }

        Ok(self.clone().with_revision(CONVERSION_REVISION))
    }

    /// Starts a [`Publication`] at the root of the repository. [`Publication::finish`] commits all of its changes
    /// with `message` as the summary. The message applies only to this commit. For the default summary, use
    /// [`FileSystemPath::publication`] on any directory.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Unsupported`] for a fixed commit and [`FileSystemError::Io`] if the repository or
    /// revision cannot be accessed.
    pub fn begin_commit<M: Into<String>>(&self, message: M) -> Result<Box<dyn Publication>, FileSystemError> {
        let root = Path::new("");
        let commit = HuggingFaceCommit::new(self, root)?;
        Ok(Box::new(HuggingFacePublication::new(commit, root, &TransferContext::default(), message.into())))
    }

    /// Creates an HTTP client that gives up if the server does not send anything for `timeout`.
    fn client(timeout: Duration) -> Result<Client, ClientError> {
        Client::builder().connect_timeout(CONNECT_TIMEOUT).read_timeout(timeout).referer(false).build()
    }

    /// Returns whether the revision is the hash of a commit.
    fn reads_fixed_commit(&self) -> bool {
        self.revision.len() == 40 && self.revision.bytes().all(|byte| byte.is_ascii_hexdigit())
    }

    /// Returns the branch that receives the next commit.
    fn branch(&self) -> String {
        self.head().branch.clone().unwrap_or_else(|| self.revision.clone())
    }

    /// Returns whether the next commit opens a pull request.
    fn opens_pull_request(&self) -> bool {
        self.pull_request && self.head().pull_request.is_none()
    }

    /// Continues from the new `commit`, along with the address of the `pull_request` that it opened, if any.
    fn advance(&self, commit: String, pull_request: Option<String>) {
        let mut head = self.head();
        head.commit = Some(commit);
        head.snapshot = None;
        if let Some(pull_request) = pull_request {
            // The address ends with the number of the pull request, which also identifies its branch.
            head.branch = pull_request.rsplit('/').next().map(|number| format!("refs/pr/{number}"));
            head.pull_request = Some(pull_request);
        }
    }

    /// Continues from the latest commit of the branch. Returns whether it is not the given `commit`.
    fn refresh(&self, commit: &str) -> Result<bool, FileSystemError> {
        // Clones must not create a commit between the request and the update, which would then go back to an older one.
        let _guard = self.commits.lock().unwrap_or_else(PoisonError::into_inner);
        let latest = self.runtime.block_on(self.load_revision(&self.branch()))?.commit;
        let is_new = latest != commit;
        let mut head = self.head();
        if head.commit.as_ref() != Some(&latest) {
            head.commit = Some(latest);
            head.snapshot = None;
        }
        Ok(is_new)
    }

    /// Locks the state of the revision.
    fn head(&self) -> MutexGuard<'_, Head> {
        self.head.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns the contents of the repository. The first call requests them from the Hub.
    fn snapshot(&self) -> Result<Arc<Snapshot>, FileSystemError> {
        let mut head = self.head();
        if let Some(snapshot) = &head.snapshot {
            return Ok(Arc::clone(snapshot));
        }

        let revision = head.commit.as_ref().unwrap_or(&self.revision);
        let snapshot = Arc::new(self.runtime.block_on(self.load_snapshot(revision))?);
        head.commit = Some(snapshot.commit.clone());
        head.snapshot = Some(Arc::clone(&snapshot));
        Ok(snapshot)
    }

    /// Requests the commit of the `revision` and the metadata of its card from the Hub.
    async fn load_revision(&self, revision: &str) -> Result<Revision, FileSystemError> {
        let mut url = self.address(["api", self.kind], ["revision", revision]);
        url.query_pairs_mut().append_pair("expand[]", "sha").append_pair("expand[]", "cardData");
        Ok(self.request(&url, None).await?.1)
    }

    /// Requests the commit of the `revision`, the metadata of the card and the list of files from the Hub.
    async fn load_snapshot(&self, revision: &str) -> Result<Snapshot, FileSystemError> {
        /// File or directory in a listing.
        #[derive(Deserialize)]
        struct Entry {
            /// Path within the repository.
            path: String,

            /// Kind of the entry, which is `file` for files.
            #[serde(rename = "type")]
            kind: String,

            /// Size in bytes.
            size: u64,

            /// Hash that Git computes from the contents.
            oid: String,
        }

        let Revision { commit, card } = self.load_revision(revision).await?;

        let mut files = BTreeMap::new();
        let mut url = self.address(["api", self.kind], ["tree", &commit]);
        url.query_pairs_mut().append_pair("recursive", "true");
        loop {
            let (headers, entries) = self.request::<Vec<Entry>>(&url, None).await?;
            let entries = entries.into_iter().filter(|entry| entry.kind == "file");
            files.extend(entries.map(|entry| (entry.path, SnapshotFile { size: entry.size, blob_id: entry.oid })));
            match next_page(&headers) {
                Some(next) => url = url.join(next).map_err(|error| self.error(error))?,
                None => break,
            }
        }

        Ok(Snapshot { commit, card, files, addresses: Mutex::new(LruCache::new(ADDRESS_CACHE_SIZE)) })
    }

    /// Identifies a file at `commit` across clients of the same repository.
    fn location(&self, path: &Path, commit: &str) -> Result<StorageLocation, FileSystemError> {
        let mut location = [self.kind, &self.name, commit].iter().collect::<PathBuf>();
        location.extend(child_names(path)?);
        Ok(StorageLocation::new(Arc::new(self.clone()), location).with_storage_id(self.endpoint.as_str()))
    }

    /// Reads a range or the entire file from one snapshot, even if another clone publishes a change during the read.
    fn read_file(&self, path: &Path, range: Option<Range<u64>>) -> Result<Vec<u8>, FileSystemError> {
        let file = self.snapshot()?.file(path)?;
        let range = range.unwrap_or(0..file.size);
        let length = validate_range(path, &range)?;
        file.validate_range(path, &range)?;

        let mut bytes = read_buffer(path.display(), length)?;
        self.read_file_ranges(path, &file, &mut iter::once(range), &mut bytes, &TransferContext::default())?;
        Ok(bytes)
    }

    /// Divides the ranges of one version of a file among concurrent requests.
    fn read_file_ranges(
        &self,
        path: &Path,
        file: &RemoteFile,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        let ranges = read_ranges(path, ranges, buffer).map(|range| {
            let (range, bytes) = range?;
            file.validate_range(path, &range)?;

            let offsets = (range.start..).step_by(self.part_size);
            Ok(stream::iter(offsets.zip(bytes.chunks_mut(self.part_size)).map(Ok)))
        });

        let requests =
            stream::iter(ranges).try_flatten().try_for_each_concurrent(self.concurrency, |(offset, bytes)| {
                self.read_into(path, file, offset, bytes, context)
            });
        self.runtime.block_on(requests)
    }

    /// Fills `buffer` with the bytes that start at `offset` of the `file` at `path`.
    async fn read_into(
        &self,
        path: &Path,
        file: &RemoteFile,
        offset: u64,
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        let mut attempt = 0;
        let mut written = 0;
        while written < buffer.len() {
            let start = written;
            if let Err(error) = self.download(path, file, offset, buffer, &mut written, context).await {
                if written > start {
                    attempt = 0;
                }
                attempt += 1;
                self.wait(error, attempt, context).await?;
            }
        }

        Ok(())
    }

    /// Makes one attempt to fill `buffer` after its first `written` bytes, which are already available. Updates
    /// `written` even if the attempt fails.
    async fn download(
        &self,
        path: &Path,
        file: &RemoteFile,
        offset: u64,
        buffer: &mut [u8],
        written: &mut usize,
        context: &TransferContext,
    ) -> Result<(), RequestError> {
        let label = path.display().to_string();
        let range = offset + *written as u64..offset + buffer.len() as u64;
        let cached = file.snapshot.addresses.lock().unwrap().get(&file.name).cloned();
        let mut response = if let Some(address) = cached {
            self.send(&self.client, &label, range_request(address, &range)).await.map_err(|error| {
                // The address has probably expired. Request a new one immediately.
                file.snapshot.addresses.lock().unwrap().pop(&file.name);
                RequestError { delay: Some(error.delay.unwrap_or_default()), ..error }
            })?
        } else {
            let prefix = (self.kind != "models").then_some(self.kind);
            let suffix = ["resolve", &file.snapshot.commit].into_iter().chain(file.name.split('/'));
            let request = range_request(self.address(prefix, suffix), &range);
            let response = self.send(&self.client, &label, request).await?;
            file.snapshot.addresses.lock().unwrap().put(file.name.clone(), response.url().clone());
            response
        };

        if response.status() != StatusCode::PARTIAL_CONTENT {
            return Err(io_error(path, "the server ignored the requested byte range").into());
        }

        while let Some(part) = response.chunk().await.map_err(|error| self.connection_error(&label, error))? {
            context.validate_not_canceled()?;
            let end = *written + part.len();
            if end > buffer.len() {
                validate_read_length(path, buffer.len(), end)?;
            }

            buffer[*written..end].copy_from_slice(&part);
            *written = end;
        }

        validate_read_length(path, buffer.len(), *written)?;
        Ok(())
    }

    /// Requests the JSON value at `url`, along with the headers of the response. Sends `body` to the server if there is
    /// one. Repeats the request after temporary failures.
    async fn request<T: DeserializeOwned>(
        &self,
        url: &Url,
        body: Option<&Value>,
    ) -> Result<(HeaderMap, T), FileSystemError> {
        let request = async || {
            let mut request = Request::new(if body.is_some() { Method::POST } else { Method::GET }, url.clone());
            if let Some(body) = body {
                request.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
                *request.body_mut() = Some(body.to_string().into());
            }
            let response = self.send(&self.client, &self.name, request).await?;
            Ok((response.headers().clone(), self.json(response).await?))
        };

        let mut attempt = 0;
        loop {
            match request().await {
                Ok(result) => return Ok(result),
                Err(error) => {
                    attempt += 1;
                    self.wait(error, attempt, &TransferContext::default()).await?;
                }
            }
        }
    }

    /// Reads the JSON value in the body of `response`.
    async fn json<T: DeserializeOwned>(&self, response: Response) -> Result<T, RequestError> {
        let bytes = response.bytes().await.map_err(|error| self.connection_error(&self.name, error))?;
        Ok(serde_json::from_slice(&bytes).map_err(|error| self.error(error))?)
    }

    /// Sends `request` with `client` once. Follows redirects. The client drops the access token if one leads to another
    /// host. Errors refer to the resource as `path`.
    async fn send(&self, client: &Client, path: &str, mut request: Request) -> Result<Response, RequestError> {
        let origin = request.url().origin();
        if let Some(token) = &self.token
            && (origin == self.endpoint.origin() || origin == self.viewer().origin())
        {
            request.headers_mut().insert(AUTHORIZATION, token.clone());
        }

        let response = client.execute(request).await.map_err(|error| self.connection_error(path, error))?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }

        let mut message = format!("the server returned the status {status}");
        if let Some(reason) = response.headers().get("x-error-message").and_then(|reason| reason.to_str().ok()) {
            message.push_str(&format!(" ({reason})"));
        }
        if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
            message.push_str(". The repository does not exist or requires an access token with more permissions");
        }

        let delay = match status {
            StatusCode::TOO_MANY_REQUESTS => Some(retry_delay(response.headers()).max(self.retry_delay)),
            StatusCode::REQUEST_TIMEOUT
            | StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT => Some(self.retry_delay),
            _ => None,
        };
        Err(RequestError {
            source: FileSystemError::Io { path: path.to_string(), message },
            status: Some(status),
            delay,
        })
    }

    /// Waits before the next attempt after `attempt` failures in a row. Returns the error if there should not be one.
    async fn wait(&self, error: RequestError, attempt: u32, context: &TransferContext) -> Result<(), FileSystemError> {
        let Some(delay) = error.delay.filter(|delay| *delay <= MAXIMUM_RETRY_DELAY) else {
            return Err(error.source);
        };
        if attempt >= MAXIMUM_ATTEMPT_COUNT {
            return Err(error.source);
        }

        // Wake up regularly to check whether the operation was canceled.
        let mut remaining = if delay.is_zero() { delay } else { delay.max(self.retry_delay * 2u32.pow(attempt - 1)) };
        while !remaining.is_zero() {
            context.validate_not_canceled()?;
            let step = remaining.min(CANCELLATION_INTERVAL);
            sleep(step).await;
            remaining -= step;
        }

        Ok(())
    }

    /// Returns the address of a resource that belongs to the repository. `prefix` and `suffix` are the parts of the
    /// path before and after its name.
    fn address<'o>(
        &'o self,
        prefix: impl IntoIterator<Item = &'o str>,
        suffix: impl IntoIterator<Item = &'o str>,
    ) -> Url {
        let mut url = self.endpoint.clone();
        url.path_segments_mut()
            .unwrap()
            .pop_if_empty()
            .extend(prefix)
            .extend(self.name.split('/'))
            .extend(suffix);
        url
    }

    /// Returns the address of the dataset viewer.
    fn viewer(&self) -> Url {
        let mut viewer = self.endpoint.clone();
        if let Some(domain) = self.endpoint.domain() {
            viewer.set_host(Some(&format!("datasets-server.{domain}"))).unwrap();
        }
        viewer
    }

    /// Returns a failure of the repository as a whole.
    fn error<M: ToString>(&self, message: M) -> FileSystemError {
        FileSystemError::Io { path: self.name.clone(), message: message.to_string() }
    }

    /// Returns a failed connection as an error that allows another attempt.
    fn connection_error(&self, path: &str, error: ClientError) -> RequestError {
        let source = FileSystemError::Io { path: path.to_string(), message: describe(error) };
        RequestError { source, status: None, delay: Some(self.retry_delay) }
    }
}

impl Debug for HuggingFaceFileSystem {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HuggingFaceFileSystem")
            .field("endpoint", &self.endpoint.as_str())
            .field("kind", &self.kind)
            .field("name", &self.name)
            .field("revision", &self.revision)
            .field("token", &self.token)
            .field("pull_request", &self.pull_request)
            .field("concurrency", &self.concurrency)
            .field("maximum_extra_read_bytes", &self.maximum_extra_read_bytes)
            .finish()
    }
}

impl FileSystem for HuggingFaceFileSystem {
    fn supports_atomic_renames(&self) -> bool {
        false
    }

    fn supports_publications(&self) -> bool {
        true
    }

    fn maximum_extra_read_bytes(&self) -> usize {
        self.maximum_extra_read_bytes
    }

    fn storage_location(&self, path: &Path) -> Result<StorageLocation, FileSystemError> {
        self.location(path, &self.commit()?)
    }

    fn exists(&self, path: &Path) -> Result<bool, FileSystemError> {
        let name = child_names(path)?.join("/");
        let snapshot = self.snapshot()?;
        Ok(snapshot.files.contains_key(&name) || is_directory(&snapshot.files, &name))
    }

    fn is_directory(&self, path: &Path) -> Result<bool, FileSystemError> {
        let name = child_names(path)?.join("/");
        Ok(is_directory(&self.snapshot()?.files, &name))
    }

    fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, FileSystemError> {
        let name = child_names(path)?.join("/");
        let snapshot = self.snapshot()?;
        let files = descendants(&snapshot.files, &name).map(|(path, file)| (path, file.size));
        list_files(path, mode, &name, files)
    }

    /// Checks `path` and does nothing else, because repositories do not contain empty directories.
    fn create_directory(&self, path: &Path) -> Result<(), FileSystemError> {
        child_names(path).map(drop)
    }

    fn remove(&self, path: &Path) -> Result<(), FileSystemError> {
        let commit = HuggingFaceCommit::new(self, path)?;
        commit.remove(path)?;
        commit.publish(Some(&commit.base.commit), DEFAULT_COMMIT_MESSAGE, &TransferContext::default())
    }

    fn rename(&self, from: &Path, to: &Path) -> Result<(), FileSystemError> {
        let _ = to;
        Err(FileSystemError::Unsupported {
            path: from.display().to_string(),
            message: "files on the Hugging Face Hub cannot be renamed".to_string(),
        })
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, FileSystemError> {
        self.read_file(path, None)
    }

    fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, FileSystemError> {
        self.read_file(path, Some(range))
    }

    fn read_range_into(
        &self,
        path: &Path,
        offset: u64,
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        let range = buffer_range(path, offset, buffer.len())?;
        self.read_ranges_into(path, &mut iter::once(range), buffer, context)
    }

    fn read_ranges_into(
        &self,
        path: &Path,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        context.validate_not_canceled()?;
        let file = self.snapshot()?.file(path)?;
        self.read_file_ranges(path, &file, ranges, buffer, context)
    }

    fn size(&self, path: &Path) -> Result<u64, FileSystemError> {
        Ok(self.snapshot()?.file(path)?.size)
    }

    fn write(&self, path: &Path, bytes: &[u8], context: &TransferContext) -> Result<(), FileSystemError> {
        let commit = HuggingFaceCommit::new(self, path)?;
        commit.write(path, bytes, context)?;
        commit.publish(None, DEFAULT_COMMIT_MESSAGE, context)
    }

    fn compare_and_swap(
        &self,
        path: &Path,
        expected: Option<&[u8]>,
        replacement: &[u8],
    ) -> Result<(), FileSystemError> {
        let context = TransferContext::default();
        let mut attempt = 0;
        loop {
            let commit = HuggingFaceCommit::new(self, path)?;
            let current = if commit.exists(path)? { Some(commit.read(path)?) } else { None };
            let result = if current.as_deref() == expected {
                commit.write(path, replacement, &context)?;
                commit.publish(Some(&commit.base.commit), DEFAULT_COMMIT_MESSAGE, &context)
            } else {
                Err(FileSystemError::Conflict { path: path.display().to_string() })
            };

            // The branch can have moved since this file system loaded it, and the Hub then rejects the commit even if
            // the changes are to other files. Compare the file again at the latest commit.
            attempt += 1;
            match result {
                Err(FileSystemError::Conflict { .. })
                    if self.refresh(&commit.base.commit)? && attempt < MAXIMUM_ATTEMPT_COUNT => {}
                result => return result,
            }
        }
    }

    fn writer(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn FileWriter>, FileSystemError> {
        Ok(Box::new(HuggingFaceFileWriter::new(&HuggingFaceCommit::new(self, path)?, path, true, context)?))
    }

    fn publication(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn Publication>, FileSystemError> {
        let commit = HuggingFaceCommit::new(self, path)?;
        Ok(Box::new(HuggingFacePublication::new(commit, path, context, DEFAULT_COMMIT_MESSAGE.to_string())))
    }
}

/// Who can see a repository that [`HuggingFaceFileSystem::create_repository`] creates.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum RepositoryVisibility {
    /// Only its owner and the members of the organization that owns it.
    #[default]
    Private,

    /// Everyone.
    Public,
}

/// Changes that become one commit. It is also a file system that shows the repository with these changes. Clones share
/// them.
///
/// The request for a commit contains small text files and refers to all others in the content store by their digest.
/// The Hub decides about each file that is small enough to keep in memory. Larger ones always go to the content store.
#[derive(Clone)]
struct HuggingFaceCommit {
    /// Repository to change.
    repository: HuggingFaceFileSystem,

    /// Repository contents that the changes apply to.
    base: Arc<Snapshot>,

    /// Changes so far.
    changes: Arc<Mutex<HuggingFaceCommitChanges>>,

    /// Connection to the content store after the first upload.
    uploads: Arc<Mutex<Option<XetUploads>>>,
}

impl HuggingFaceCommit {
    /// Starts without any changes. `path` is the path that the caller wants to change, for diagnostics.
    fn new(repository: &HuggingFaceFileSystem, path: &Path) -> Result<Self, FileSystemError> {
        if repository.reads_fixed_commit() {
            return Err(FileSystemError::Unsupported {
                path: path.display().to_string(),
                message: "the revision is a commit, which never changes. Use a branch instead".to_string(),
            });
        }

        let base = repository.snapshot()?;
        let changes = HuggingFaceCommitChanges {
            base: Arc::clone(&base),
            files: BTreeMap::new(),
            pending_size: 0,
            failure: None,
        };
        Ok(Self {
            repository: repository.clone(),
            base,
            changes: Arc::new(Mutex::new(changes)),
            uploads: Arc::default(),
        })
    }

    /// Creates the commit and lets the file system read from it. Without changes, there is no commit.
    ///
    /// The Hub only accepts the commit if nobody else has changed the branch since `parent`, which is the commit that
    /// the file system reads by default.
    fn publish(&self, parent: Option<&str>, message: &str, context: &TransferContext) -> Result<(), FileSystemError> {
        let repository = &self.repository;

        // Serialize commits by clones until the response has updated the shared head. An unconditional write can
        // follow another write, but a publication, removal or conditional write depends on the files it saw.
        let _guard = repository.commits.lock().unwrap_or_else(PoisonError::into_inner);
        context.validate_not_canceled()?;
        let mut changes = self.lock();
        if changes.files.is_empty() {
            return Ok(());
        }

        let current = repository.commit()?;
        if parent.is_some_and(|parent| parent != current) {
            return Err(FileSystemError::Conflict { path: repository.name.clone() });
        }

        self.classify(&mut changes)?;
        if let Some(uploads) = &*self.uploads.lock().unwrap() {
            let commit = async { uploads.commit.commit().await.map_err(|error| self.upload_error(error)) };
            repository.runtime.block_on(commit)?;
        }

        let (url, opens_pull_request) = self.address("commit");
        let mut body = Vec::new();
        let header = json!({ "summary": message, "description": "", "parentCommit": current });
        for line in [json!({ "key": "header", "value": header })]
            .into_iter()
            .chain(changes.files.iter().map(|(path, change)| change.operation(path)))
        {
            serde_json::to_writer(&mut body, &line).map_err(|error| repository.error(error))?;
            body.push(b'\n');
        }

        // Sending a large commit and creating it can both take longer than the other requests may.
        let client =
            HuggingFaceFileSystem::client(COMMIT_TIMEOUT).map_err(|error| repository.error(describe(error)))?;
        let mut attempt = 0;
        loop {
            let error = match repository.runtime.block_on(async { Ok(self.send(&client, &url, &body).await) })? {
                Ok(()) => return Ok(()),
                Err(error) => error,
            };

            // The Hub rejects a commit if the branch has moved. If an earlier attempt failed without a clear answer,
            // our own commit could have moved it.
            let conflict = matches!(error.status, Some(StatusCode::CONFLICT | StatusCode::PRECONDITION_FAILED));
            if conflict && attempt == 0 {
                return Err(FileSystemError::Conflict { path: repository.name.clone() });
            }
            if !conflict && error.delay.is_none() {
                return Err(error.source);
            }

            // The new branch of a pull request has an unknown name, so there is no safe way to try again.
            if opens_pull_request && error.status != Some(StatusCode::TOO_MANY_REQUESTS) {
                return Err(FileSystemError::Recovery {
                    source: Box::new(error.source),
                    recovery: Box::new(repository.error("the Hub may already have opened a pull request")),
                });
            }

            attempt += 1;
            let retry =
                if conflict { Ok(()) } else { repository.runtime.block_on(repository.wait(error, attempt, context)) };
            match self.find(&current, &changes) {
                Ok(Some(commit)) => {
                    repository.advance(commit, None);
                    return Ok(());
                }
                Ok(None) if conflict => return Err(FileSystemError::Conflict { path: repository.name.clone() }),
                Ok(None) => retry?,
                Err(error) => return retry.and(Err(error)),
            }
        }
    }

    /// Makes one attempt to create the commit and lets the file system read from it.
    async fn send(&self, client: &Client, url: &Url, body: &[u8]) -> Result<(), RequestError> {
        /// Response of the Hub.
        #[derive(Deserialize)]
        struct CommitResponse {
            /// Hash of the commit.
            #[serde(rename = "commitOid")]
            commit: String,

            /// Address of the new pull request, if any.
            #[serde(rename = "pullRequestUrl")]
            pull_request: Option<String>,
        }

        let mut request = Request::new(Method::POST, url.clone());
        request.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"));
        *request.body_mut() = Some(body.to_vec().into());
        let response = self.repository.send(client, &self.repository.name, request).await?;
        let CommitResponse { commit, pull_request } = self.repository.json(response).await?;
        self.repository.advance(commit, pull_request);
        Ok(())
    }

    /// Checks whether the branch has all the changes after a commit request without a clear answer. Returns its latest
    /// commit if it does and [`None`] if the branch is still at `parent`.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Conflict`] if the branch has moved without these changes.
    fn find(&self, parent: &str, changes: &HuggingFaceCommitChanges) -> Result<Option<String>, FileSystemError> {
        /// File in the repository.
        #[derive(Deserialize)]
        struct Entry {
            /// Path within the repository.
            path: String,

            /// Hash that Git computes from the contents.
            oid: String,

            /// Information about a file in the content store.
            lfs: Option<Upload>,
        }

        /// File in the content store.
        #[derive(Deserialize)]
        struct Upload {
            /// SHA-256 digest of the file.
            oid: String,
        }

        let repository = &self.repository;
        repository.runtime.block_on(async {
            let commit = repository.load_revision(&repository.branch()).await?.commit;
            if commit == parent {
                return Ok(None);
            }

            let url = repository.address(["api", repository.kind], ["paths-info", &commit]);
            let paths = changes.files.keys().collect::<Vec<_>>();
            let (_, entries) = repository.request::<Vec<Entry>>(&url, Some(&json!({ "paths": paths }))).await?;
            let entries = entries.into_iter().map(|entry| (entry.path.clone(), entry)).collect::<BTreeMap<_, _>>();
            let complete = changes.files.iter().all(|(path, change)| match (change, entries.get(path)) {
                (HuggingFaceFileChange::Write(bytes) | HuggingFaceFileChange::Inline(bytes), Some(entry)) => {
                    let header = format!("blob {}\0", bytes.len());
                    entry.oid == hex::encode(Sha1::new().chain_update(header).chain_update(bytes).finalize())
                }
                (HuggingFaceFileChange::Upload { digest, .. }, Some(entry)) => {
                    entry.lfs.as_ref().is_some_and(|upload| upload.oid == *digest)
                }
                (HuggingFaceFileChange::Remove, entry) => entry.is_none(),
                _ => false,
            });
            if complete { Ok(Some(commit)) } else { Err(FileSystemError::Conflict { path: repository.name.clone() }) }
        })
    }

    /// Asks the Hub where the files in memory belong and uploads those that do not fit into the commit request.
    fn classify(&self, changes: &mut HuggingFaceCommitChanges) -> Result<(), FileSystemError> {
        if changes.failure.is_none() {
            changes.failure = self.upload_pending(changes).err();
        }
        changes.failure.clone().map_or(Ok(()), Err)
    }

    /// Implements [`Self::classify`]. Files can lose their contents after a failure.
    fn upload_pending(&self, changes: &mut HuggingFaceCommitChanges) -> Result<(), FileSystemError> {
        /// Response of the Hub.
        #[derive(Deserialize)]
        struct Response {
            /// Decision for each file.
            files: Vec<Decision>,
        }

        /// How to upload a file.
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Decision {
            /// Path within the repository.
            path: String,

            /// Either `regular` or `lfs`. The latter stands for the content store.
            upload_mode: String,
        }

        // The Hub does not accept empty files in its content store.
        let repository = &self.repository;
        let mut files = Vec::new();
        for (path, change) in &mut changes.files {
            match change {
                HuggingFaceFileChange::Write(bytes) if bytes.is_empty() => {
                    *change = HuggingFaceFileChange::Inline(Vec::new())
                }
                HuggingFaceFileChange::Write(bytes) => {
                    let sample = STANDARD.encode(&bytes[..bytes.len().min(SAMPLE_SIZE)]);
                    files.push(json!({ "path": path, "size": bytes.len(), "sample": sample }));
                }
                _ => {}
            }
        }

        let (url, _) = self.address("preupload");
        let mut uploads = Vec::new();
        for files in files.chunks(FILES_PER_REQUEST) {
            let body = json!({ "files": files });
            let (_, response) = repository.runtime.block_on(repository.request::<Response>(&url, Some(&body)))?;
            for Decision { path, upload_mode } in response.files {
                let change = changes.files.get_mut(&path);
                let Some(HuggingFaceFileChange::Write(bytes)) = change else {
                    return Err(repository.error(format!("unexpected upload decision for '{path}'")));
                };
                if bytes.is_empty() {
                    return Err(repository.error(format!("duplicate upload decision for '{path}'")));
                }

                changes.pending_size -= bytes.len();
                let bytes = mem::take(bytes);
                match upload_mode.as_str() {
                    "regular" => {
                        changes.files.insert(path, HuggingFaceFileChange::Inline(bytes));
                    }
                    "lfs" => uploads.push((path, bytes)),
                    _ => return Err(repository.error(format!("unknown upload mode '{upload_mode}' for '{path}'"))),
                }
            }
        }

        if changes.pending_size != 0 {
            return Err(repository.error("the Hub did not specify how to upload all pending files"));
        }

        if uploads.is_empty() {
            return Ok(());
        }

        let commit = self.uploads()?;
        let error = |error| self.upload_error(error);
        repository.runtime.block_on(async {
            let mut handles = Vec::with_capacity(uploads.len());
            for (path, bytes) in uploads {
                handles.push((path, commit.upload_bytes(bytes, Sha256Policy::Compute, None).await.map_err(error)?));
            }
            for (path, handle) in handles {
                let metadata = handle.finalize_ingestion().await.map_err(error)?;
                changes.files.insert(path, self.uploaded_file(metadata)?);
            }
            Ok(())
        })
    }

    /// Returns the change for a file that is now in the content store.
    fn uploaded_file(&self, metadata: XetFileMetadata) -> Result<HuggingFaceFileChange, FileSystemError> {
        let file = metadata.xet_info;
        let (Some(digest), Some(size)) = (file.sha256, file.file_size) else {
            return Err(self.repository.error("missing digest or size for the uploaded file"));
        };

        Ok(HuggingFaceFileChange::Upload { digest, size })
    }

    /// Returns the connection to the content store and opens it if necessary.
    fn uploads(&self) -> Result<XetUploadCommit, FileSystemError> {
        let mut uploads = self.uploads.lock().unwrap();
        if let Some(uploads) = &*uploads {
            return Ok(uploads.commit.clone());
        }

        let directory = tempfile::tempdir().map_err(|error| self.repository.error(error))?;
        let config = XetConfig::builder_from_env().telemetry_enabled(false).build();
        let session = XetSessionBuilder::new_with_config(config).with_cache_dir(directory.path()).build();

        // The Hub returns the address of the content store along with a token for it, which expires after some time.
        // Only the requests for new tokens contain the access token.
        let headers = self.repository.token.iter().map(|token| (AUTHORIZATION, token.clone())).collect::<HeaderMap>();
        let (url, _) = self.address("xet-write-token");
        let builder =
            session.and_then(|session| session.new_upload_commit()).map_err(|error| self.upload_error(error))?;
        let commit = async { builder.with_token_refresh_url(url, headers).build().await };
        let commit = async { commit.await.map_err(|error| self.upload_error(error)) };
        let commit = self.repository.runtime.block_on(commit)?;
        Ok(uploads.insert(XetUploads { commit, _directory: directory }).commit.clone())
    }

    /// Returns the address for an `action` that prepares or creates the commit, and whether the commit opens a pull
    /// request.
    fn address(&self, action: &str) -> (Url, bool) {
        let repository = &self.repository;
        let mut url = repository.address(["api", repository.kind], [action, &repository.branch()]);
        let opens_pull_request = repository.opens_pull_request();
        if opens_pull_request {
            url.query_pairs_mut().append_pair("create_pr", "1");
        }
        (url, opens_pull_request)
    }

    /// Records the `change` of the file `name`.
    fn insert(&self, name: String, change: HuggingFaceFileChange) -> Result<(), FileSystemError> {
        // Another writer can create a parent file or a child between opening and finishing this writer.
        let mut changes = self.lock();
        if !changes.files.is_empty() {
            changes.validate_file(&name)?;
        }

        changes.insert(name, change);
        if changes.pending_size > MAXIMUM_PENDING_SIZE {
            self.classify(&mut changes)?;
        }
        Ok(())
    }

    /// Locks the changes.
    fn lock(&self) -> MutexGuard<'_, HuggingFaceCommitChanges> {
        self.changes.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns a failure of the content store.
    fn upload_error(&self, error: XetError) -> FileSystemError {
        self.repository.error(format!("cannot upload files to the content store: {error}"))
    }
}

impl Debug for HuggingFaceCommit {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HuggingFaceCommit")
            .field("repository", &self.repository)
            .finish_non_exhaustive()
    }
}

impl FileSystem for HuggingFaceCommit {
    fn supports_atomic_renames(&self) -> bool {
        false
    }

    fn maximum_extra_read_bytes(&self) -> usize {
        self.repository.maximum_extra_read_bytes()
    }

    fn storage_location(&self, path: &Path) -> Result<StorageLocation, FileSystemError> {
        self.repository.location(path, &self.base.commit)
    }

    fn exists(&self, path: &Path) -> Result<bool, FileSystemError> {
        let name = child_names(path)?.join("/");
        let changes = self.lock();
        Ok(changes.size(&name).is_some() || changes.is_directory(&name))
    }

    fn is_directory(&self, path: &Path) -> Result<bool, FileSystemError> {
        let name = child_names(path)?.join("/");
        Ok(self.lock().is_directory(&name))
    }

    fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, FileSystemError> {
        let name = child_names(path)?.join("/");
        let changes = self.lock();
        list_files(path, mode, &name, changes.descendants(&name))
    }

    fn create_directory(&self, path: &Path) -> Result<(), FileSystemError> {
        child_names(path).map(drop)
    }

    fn remove(&self, path: &Path) -> Result<(), FileSystemError> {
        let name = child_names(path)?.join("/");
        let mut changes = self.lock();
        let names = if changes.size(&name).is_some() {
            vec![name]
        } else {
            changes.descendants(&name).map(|(path, _)| path.to_string()).collect()
        };

        if names.is_empty() {
            return Err(io_error(path, "no such file or directory"));
        }

        for name in names {
            changes.insert(name, HuggingFaceFileChange::Remove);
        }

        Ok(())
    }

    fn rename(&self, from: &Path, to: &Path) -> Result<(), FileSystemError> {
        self.repository.rename(from, to)
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, FileSystemError> {
        self.read_range(path, 0..self.size(path)?)
    }

    fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, FileSystemError> {
        let mut bytes = read_buffer(path.display(), validate_range(path, &range)?)?;
        self.read_range_into(path, range.start, &mut bytes, &TransferContext::default())?;
        Ok(bytes)
    }

    fn read_range_into(
        &self,
        path: &Path,
        offset: u64,
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        let range = buffer_range(path, offset, buffer.len())?;
        self.read_ranges_into(path, &mut iter::once(range), buffer, context)
    }

    fn read_ranges_into(
        &self,
        path: &Path,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        context.validate_not_canceled()?;
        let name = child_names(path)?.join("/");
        let changes = self.lock();
        match changes.files.get(&name) {
            None => {
                // Let other writers record changes while the original file downloads.
                drop(changes);
                let file = self.base.file(path)?;
                self.repository.read_file_ranges(path, &file, ranges, buffer, context)
            }
            Some(HuggingFaceFileChange::Write(contents) | HuggingFaceFileChange::Inline(contents)) => {
                read_ranges(path, ranges, buffer).try_for_each(|request| {
                    let (range, bytes) = request?;
                    let source = contents.get(range.start as usize..range.end as usize);
                    bytes.copy_from_slice(source.ok_or_else(|| {
                        let size = contents.len();
                        io_error(path, format!("byte range {range:?} exceeds the file size of {size} bytes"))
                    })?);
                    Ok(())
                })
            }
            Some(HuggingFaceFileChange::Upload { .. }) => Err(FileSystemError::Unsupported {
                path: path.display().to_string(),
                message: "a large file cannot be read before its commit".to_string(),
            }),
            Some(HuggingFaceFileChange::Remove) => Err(io_error(path, "no such file")),
        }
    }

    fn size(&self, path: &Path) -> Result<u64, FileSystemError> {
        let name = child_names(path)?.join("/");
        self.lock().size(&name).ok_or_else(|| io_error(path, "no such file"))
    }

    fn write(&self, path: &Path, bytes: &[u8], context: &TransferContext) -> Result<(), FileSystemError> {
        let mut writer = Box::new(HuggingFaceFileWriter::new(self, path, false, context)?);
        writer.append(bytes)?;
        writer.finish()
    }

    fn writer(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn FileWriter>, FileSystemError> {
        Ok(Box::new(HuggingFaceFileWriter::new(self, path, false, context)?))
    }
}

/// Changes of a [`HuggingFaceCommit`].
struct HuggingFaceCommitChanges {
    /// Original files. A commit only stores the changes, even for a repository with millions of files.
    base: Arc<Snapshot>,

    /// Change of each path. This does not include files that were created and then removed.
    files: BTreeMap<String, HuggingFaceFileChange>,

    /// Bytes awaiting a decision from the Hub.
    pending_size: usize,

    /// First failed upload. The commit would be incomplete, so nothing can publish it anymore.
    failure: Option<FileSystemError>,
}

impl HuggingFaceCommitChanges {
    /// Looks up a file after applying the changes to its path.
    fn size(&self, name: &str) -> Option<u64> {
        match self.files.get(name) {
            Some(HuggingFaceFileChange::Remove) => None,
            Some(change) => Some(change.size()),
            None => self.base.files.get(name).map(|file| file.size),
        }
    }

    /// Returns whether `name` is the root or has at least one file below it.
    fn is_directory(&self, name: &str) -> bool {
        name.is_empty() || self.descendants(name).next().is_some()
    }

    /// Visits each file under `name` once, giving changes precedence over the original files.
    fn descendants(&self, name: &str) -> impl Iterator<Item = (&str, u64)> {
        let unchanged = descendants(&self.base.files, name)
            .filter(|(path, _)| !self.files.contains_key(*path))
            .map(|(path, file)| (path, file.size));
        let changed = descendants(&self.files, name).filter_map(|(path, change)| match change {
            HuggingFaceFileChange::Remove => None,
            change => Some((path, change.size())),
        });

        unchanged.chain(changed)
    }

    /// Rejects a file whose name conflicts with a directory or whose parent is a file.
    fn validate_file(&self, name: &str) -> Result<(), FileSystemError> {
        if self.is_directory(name) {
            return Err(io_error(Path::new(name), "a directory with this name exists"));
        }
        if name.match_indices('/').any(|(end, _)| self.size(&name[..end]).is_some()) {
            return Err(io_error(Path::new(name), "the parent is not a directory"));
        }

        Ok(())
    }

    /// Records the latest change, canceling a new file if the caller removed it before publication.
    fn insert(&mut self, name: String, change: HuggingFaceFileChange) {
        if let Some(HuggingFaceFileChange::Write(bytes)) = self.files.remove(&name) {
            self.pending_size -= bytes.len();
        }

        match &change {
            HuggingFaceFileChange::Write(bytes) => self.pending_size += bytes.len(),
            HuggingFaceFileChange::Inline(_) | HuggingFaceFileChange::Upload { .. } => {}
            HuggingFaceFileChange::Remove if !self.base.files.contains_key(&name) => return,
            HuggingFaceFileChange::Remove => {}
        }

        self.files.insert(name, change);
    }
}

/// Change of one file.
enum HuggingFaceFileChange {
    /// Write these bytes. The Hub has not decided yet where they belong.
    Write(Vec<u8>),

    /// Write these bytes as part of the commit request.
    Inline(Vec<u8>),

    /// Refer to a file in the content store.
    Upload {
        /// SHA-256 digest of the file in hexadecimal.
        digest: String,

        /// Size in bytes.
        size: u64,
    },

    /// Remove the file.
    Remove,
}

impl HuggingFaceFileChange {
    /// Returns the size of the file after the commit.
    fn size(&self) -> u64 {
        match self {
            Self::Write(bytes) | Self::Inline(bytes) => bytes.len() as u64,
            Self::Upload { size, .. } => *size,
            Self::Remove => 0,
        }
    }

    /// Returns the operation on the file at `path` that a commit request contains.
    fn operation(&self, path: &str) -> Value {
        match self {
            Self::Write(bytes) | Self::Inline(bytes) => {
                let value = json!({ "path": path, "content": STANDARD.encode(bytes), "encoding": "base64" });
                json!({ "key": "file", "value": value })
            }
            Self::Upload { digest, size } => {
                json!({ "key": "lfsFile", "value": { "path": path, "algo": "sha256", "oid": digest, "size": size } })
            }
            Self::Remove => json!({ "key": "deletedFile", "value": { "path": path } }),
        }
    }
}

/// Connection to the content store of the Hub.
struct XetUploads {
    /// Group of uploads. The content store only keeps them once the whole group is complete.
    commit: XetUploadCommit,

    /// Temporary files of the client. They describe the uploaded chunks but do not contain them.
    _directory: TempDir,
}

impl Drop for XetUploads {
    fn drop(&mut self) {
        // This has no effect on a complete group.
        drop(self.commit.abort());
    }
}

/// Streams one file of a [`HuggingFaceCommit`]. A file that does not fit into the buffer goes to the content store in
/// parts.
struct HuggingFaceFileWriter {
    /// Commit that receives the file.
    commit: HuggingFaceCommit,

    /// Path within the repository.
    name: String,

    /// Operation that the file belongs to.
    context: TransferContext,

    /// Bytes that have not been uploaded yet.
    bytes: Vec<u8>,

    /// Upload of the file once it does not fit into the buffer.
    upload: Option<XetStreamUpload>,

    /// First failure, which prevents a later write or [`FileWriter::finish`] from completing the file.
    failure: Option<FileSystemError>,

    /// Whether the file is the only change of the commit, which [`FileWriter::finish`] then publishes.
    publish: bool,
}

impl HuggingFaceFileWriter {
    /// Starts to write the file at `path`. Set `publish` to `true` if it is the only change of the commit.
    fn new(
        commit: &HuggingFaceCommit,
        path: &Path,
        publish: bool,
        context: &TransferContext,
    ) -> Result<Self, FileSystemError> {
        let name = child_names(path)?.join("/");
        commit.lock().validate_file(&name)?;
        Ok(Self {
            commit: commit.clone(),
            name,
            context: context.clone(),
            bytes: Vec::new(),
            upload: None,
            failure: None,
            publish,
        })
    }

    /// Adds `bytes` to the end of the file.
    fn append(&mut self, mut bytes: &[u8]) -> Result<(), FileSystemError> {
        while !bytes.is_empty() {
            if self.bytes.len() == MAXIMUM_BUFFER_SIZE {
                self.upload_buffer()?;
            }
            let count = bytes.len().min(MAXIMUM_BUFFER_SIZE - self.bytes.len());
            self.bytes.extend_from_slice(&bytes[..count]);
            bytes = &bytes[count..];
        }
        Ok(())
    }

    /// Sends the buffer to the content store and leaves it empty.
    fn upload_buffer(&mut self) -> Result<(), FileSystemError> {
        self.context.validate_not_canceled()?;
        let bytes = mem::take(&mut self.bytes);
        let commit = &self.commit;
        let uploads = if self.upload.is_none() { Some(commit.uploads()?) } else { None };
        let upload = &mut self.upload;
        commit.repository.runtime.block_on(async {
            let error = |error| commit.upload_error(error);
            if let Some(uploads) = uploads {
                *upload = Some(uploads.upload_stream(None, Sha256Policy::Compute).await.map_err(error)?);
            }
            upload.as_ref().unwrap().write(bytes).await.map_err(error)
        })
    }
}

impl Write for HuggingFaceFileWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self.failure.is_none() {
            self.failure = self.append(bytes).err();
        }
        self.failure.clone().map_or(Ok(bytes.len()), |error| Err(IoError::other(error)))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        // Keep the last bytes, because a file that fits into the buffer does not need the content store.
        Ok(())
    }
}

impl FileWriter for HuggingFaceFileWriter {
    fn finish(mut self: Box<Self>) -> Result<(), FileSystemError> {
        if let Some(error) = self.failure.take() {
            return Err(error);
        }

        self.context.validate_not_canceled()?;
        if self.upload.is_some() {
            self.upload_buffer()?;
        }
        let change = match self.upload.take() {
            Some(upload) => {
                let metadata = async { upload.finish().await.map_err(|error| self.commit.upload_error(error)) };
                self.commit.uploaded_file(self.commit.repository.runtime.block_on(metadata)?)?
            }
            None => HuggingFaceFileChange::Write(mem::take(&mut self.bytes)),
        };
        self.commit.insert(mem::take(&mut self.name), change)?;
        if self.publish {
            self.commit.publish(None, DEFAULT_COMMIT_MESSAGE, &self.context)?;
        }

        Ok(())
    }
}

impl Drop for HuggingFaceFileWriter {
    fn drop(&mut self) {
        // The commit fails if it contains an incomplete upload.
        if let Some(upload) = self.upload.take() {
            upload.abort();
        }
    }
}

/// [`Publication`] that creates one commit.
struct HuggingFacePublication {
    /// Commit that collects the files.
    commit: HuggingFaceCommit,

    /// Published directory on the file system of the commit.
    directory: FileSystemPath,

    /// Summary of this commit on the Hub.
    message: String,
}

impl HuggingFacePublication {
    /// Starts a publication of the directory at `path`, whose files `commit` collects.
    fn new(commit: HuggingFaceCommit, path: &Path, context: &TransferContext, message: String) -> Self {
        let directory = FileSystemPath::new(Arc::new(commit.clone()), path).with_context(context);
        Self { commit, directory, message }
    }
}

impl Publication for HuggingFacePublication {
    fn directory(&self) -> &FileSystemPath {
        &self.directory
    }

    fn finish(self: Box<Self>) -> Result<(), FileSystemError> {
        self.commit.publish(Some(&self.commit.base.commit), &self.message, self.directory.context())
    }

    fn discard(self: Box<Self>) -> Result<(), FileSystemError> {
        Ok(())
    }
}

/// State of the revision that a [`HuggingFaceFileSystem`] reads. All fields are empty before the first operation.
#[derive(Default)]
struct Head {
    /// Hash of the commit to read.
    commit: Option<String>,

    /// Contents of the repository at that commit. A new commit removes them until the next operation needs them.
    snapshot: Option<Arc<Snapshot>>,

    /// Branch of the pull request, which receives later commits.
    branch: Option<String>,

    /// Address of the pull request.
    pull_request: Option<String>,
}

/// Response of the Hub to a request for a revision.
#[derive(Deserialize)]
struct Revision {
    /// Hash of the commit.
    #[serde(rename = "sha")]
    commit: String,

    /// Metadata of the model or dataset card, if any.
    #[serde(rename = "cardData")]
    card: Option<Value>,
}

/// Contents of a repository at one commit.
struct Snapshot {
    /// Hash of the commit.
    commit: String,

    /// Metadata of the model or dataset card, if any.
    card: Option<Value>,

    /// Files by their paths within the repository.
    files: BTreeMap<String, SnapshotFile>,

    /// Addresses of the files that were read last. Reading from them does not need a redirect. They are often signed
    /// and expire after some time, so they must not appear in errors or debug output.
    addresses: Mutex<LruCache<String, Url>>,
}

impl Snapshot {
    /// Returns the file at `path`, keeping its revision and cached addresses alive during the download.
    fn file(self: &Arc<Self>, path: &Path) -> Result<RemoteFile, FileSystemError> {
        let name = child_names(path)?.join("/");
        match self.files.get(&name) {
            Some(file) => Ok(RemoteFile { snapshot: Arc::clone(self), name, size: file.size }),
            None => Err(io_error(path, "no such file")),
        }
    }
}

/// Metadata of a file in a [`Snapshot`].
struct SnapshotFile {
    /// Size in bytes.
    size: u64,

    /// Hash that Git computes from the contents.
    blob_id: String,
}

/// File in a [`Snapshot`] to read.
struct RemoteFile {
    /// Snapshot that contains the file.
    snapshot: Arc<Snapshot>,

    /// Path within the repository.
    name: String,

    /// Size in bytes.
    size: u64,
}

impl RemoteFile {
    /// Rejects reads past the end of this file before allocating a buffer or sending a request.
    fn validate_range(&self, path: &Path, range: &Range<u64>) -> Result<(), FileSystemError> {
        if range.end > self.size {
            return Err(io_error(path, format!("byte range {range:?} exceeds the file size of {} bytes", self.size)));
        }

        Ok(())
    }
}

/// A failed attempt to complete a request.
struct RequestError {
    /// Failure to report if there is no other attempt.
    source: FileSystemError,

    /// Status of the response, or [`None`] if there was no complete response.
    status: Option<StatusCode>,

    /// Shortest delay before another attempt, or [`None`] if it would fail as well.
    delay: Option<Duration>,
}

impl From<FileSystemError> for RequestError {
    fn from(source: FileSystemError) -> Self {
        Self { source, status: None, delay: None }
    }
}

/// Attaches `path` to a failure as [`FileSystemError::Io`].
fn io_error<M: ToString>(path: &Path, message: M) -> FileSystemError {
    FileSystemError::Io { path: path.display().to_string(), message: message.to_string() }
}

/// Returns whether `name` is the root or a directory that contains some of the `files`.
fn is_directory(files: &BTreeMap<String, SnapshotFile>, name: &str) -> bool {
    name.is_empty() || descendants(files, name).next().is_some()
}

/// Returns all files below `name` with their full paths.
fn descendants<'o, T>(
    files: &'o BTreeMap<String, T>,
    name: &str,
) -> impl Iterator<Item = (&'o str, &'o T)> + use<'o, T> {
    let prefix = if name.is_empty() { String::new() } else { format!("{name}/") };
    files
        .range(prefix.clone()..)
        .map_while(move |(path, file)| path.starts_with(&prefix).then_some((path.as_str(), file)))
}

/// Lists the immediate children of `path` from the full paths of all its descendants.
fn list_files<'o>(
    path: &Path,
    mode: ListingMode,
    name: &str,
    files: impl Iterator<Item = (&'o str, u64)>,
) -> Result<Vec<DirectoryEntry>, FileSystemError> {
    let offset = if name.is_empty() { 0 } else { name.len() + 1 };
    let mut children = files
        .map(|(path, size)| match path[offset..].split_once('/') {
            Some((directory, _)) => DirectoryEntry::new(directory, None),
            None => DirectoryEntry::new(&path[offset..], Some(size)),
        })
        .collect::<Vec<_>>();
    if mode == ListingMode::Strict && !name.is_empty() && children.is_empty() {
        return Err(io_error(path, "no such directory"));
    }

    children.sort_by(|left, right| left.name().cmp(right.name()));
    children.dedup();
    Ok(children)
}

/// Returns a request for the bytes in `range` of the resource at `url`.
fn range_request(url: Url, range: &Range<u64>) -> Request {
    let mut request = Request::new(Method::GET, url);
    let range = HeaderValue::from_str(&format!("bytes={}-{}", range.start, range.end - 1));
    request.headers_mut().insert(RANGE, range.unwrap());
    request
}

/// Describes `error` and its causes without the address of the request, which can contain a signature.
fn describe(error: ClientError) -> String {
    let error = error.without_url();
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(error) = source {
        message.push_str(&format!(": {error}"));
        source = error.source();
    }
    message
}

/// Returns the address of the next page from the `Link` header of a listing, if there is one.
fn next_page(headers: &HeaderMap) -> Option<&str> {
    let links = headers.get(LINK)?.to_str().ok()?;
    let link = links.split(',').find(|link| link.contains("rel=\"next\""))?;
    Some(link.split_once('<')?.1.split_once('>')?.0)
}

/// Returns how long to wait after the server rejected a request because of its rate limit, or zero if it did not say.
///
/// The Hub sends a header such as `RateLimit: "api";r=0;t=55`, where `t` is the time until the next window in seconds.
fn retry_delay(headers: &HeaderMap) -> Duration {
    let header = |name| headers.get(name).and_then(|value: &HeaderValue| value.to_str().ok());
    let seconds = header(RETRY_AFTER.as_str())
        .or_else(|| header("ratelimit")?.split(';').find_map(|part| part.trim().strip_prefix("t=")))
        .and_then(|seconds| seconds.parse().ok());
    Duration::from_secs(seconds.unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io::{BufRead, BufReader, Read};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    use pretty_assertions::assert_eq;
    use sha2::Sha256;
    use tokio::runtime::Builder;

    use super::*;

    /// Commit of the test repository.
    const COMMIT: &str = "740312add88f781978c0658806c59bc2815b9866";

    /// Files of the test repository.
    const FILES: [(&str, &[u8]); 5] = [
        ("README.md", b"---"),
        ("data-old.jsonl", b"{}"),
        ("data/a b%.jsonl", b"0123456789"),
        ("data/train/0.jsonl", b"zero"),
        ("empty", b""),
    ];

    /// Request that a [`TestServer`] received.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct TestRequest {
        /// Path and query.
        target: String,

        /// First and last byte of the requested range.
        range: Option<(usize, usize)>,

        /// Value of the authorization header.
        token: Option<String>,

        /// Contents of the request, which are empty unless it creates something.
        body: Vec<u8>,
    }

    /// HTTP server on a port that the operating system chose.
    struct TestServer {
        /// Address of the server.
        address: String,

        /// Tells the listener to exit when it accepts the next connection.
        stopped: Arc<AtomicBool>,

        /// All requests so far.
        requests: Arc<Mutex<Vec<TestRequest>>>,
    }

    impl TestServer {
        /// Starts a server that answers each request with the bytes that `handler` returns.
        fn new<H: 'static + Fn(&TestRequest) -> Vec<u8> + Send + Sync>(handler: H) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = format!("http://{}", listener.local_addr().unwrap());
            let handler = Arc::new(handler);
            let requests = Arc::new(Mutex::new(Vec::new()));
            let log = Arc::clone(&requests);
            let stopped = Arc::new(AtomicBool::new(false));
            let stop = Arc::clone(&stopped);
            thread::spawn(move || {
                for stream in listener.incoming() {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }

                    let (handler, log) = (Arc::clone(&handler), Arc::clone(&log));
                    thread::spawn(move || {
                        let mut stream = stream.unwrap();
                        let mut reader = BufReader::new(&stream);
                        let lines = reader.by_ref().lines().map_while(Result::ok);
                        let lines = lines.take_while(|line| !line.is_empty()).collect::<Vec<_>>();
                        let Some(target) = lines.first().and_then(|line| line.split(' ').nth(1)) else { return };
                        let header = |name| lines.iter().find_map(|line| line.strip_prefix(name)).map(str::to_string);
                        let range = header("range: bytes=").map(|range| {
                            let (first, last) = range.split_once('-').unwrap();
                            (first.parse().unwrap(), last.parse().unwrap())
                        });
                        let length = header("content-length: ").map_or(0, |length| length.parse().unwrap());
                        let mut body = vec![0; length];
                        reader.read_exact(&mut body).unwrap();
                        let token = header("authorization: ");
                        let request = TestRequest { target: target.to_string(), range, token, body };
                        log.lock().unwrap().push(request.clone());
                        stream.write_all(&handler(&request)).unwrap();
                    });
                }
            });
            Self { address, stopped, requests }
        }

        /// Returns the requests since the last call.
        fn take_requests(&self) -> Vec<TestRequest> {
            mem::take(&mut *self.requests.lock().unwrap())
        }

        /// Returns the paths and queries of the requests since the last call.
        fn take_targets(&self) -> Vec<String> {
            self.take_requests().into_iter().map(|request| request.target).collect()
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            // Wake the listener so that it can close the socket even if there were no requests.
            self.stopped.store(true, Ordering::Release);
            drop(TcpStream::connect(self.address.trim_start_matches("http://")));
        }
    }

    /// What a [`TestRepository`] does with a request for a commit.
    enum TestResponse {
        /// Returns this status without creating the commit.
        Status(&'static str),

        /// Creates the commit but closes the connection without a response.
        Lost,

        /// Lets another process create a commit with an additional file first and closes the connection.
        Overtaken,
    }

    /// Files of one commit. Those with a digest are in the content store.
    type TestFiles = BTreeMap<String, (Vec<u8>, Option<String>)>;

    /// Model repository `team/model` on a server that stands in for the Hub, along with a content store that accepts
    /// all uploads. The Hub puts files whose names end in `.bin` into the content store.
    struct TestRepository {
        /// Server that stands in for the Hub.
        hub: TestServer,

        /// Server that stands in for the content store.
        store: TestServer,

        /// Files of all commits in the order of their creation.
        commits: Arc<Mutex<Vec<TestFiles>>>,

        /// Unusual responses to the next requests for a commit.
        responses: Arc<Mutex<VecDeque<TestResponse>>>,
    }

    impl TestRepository {
        /// Starts a repository with one commit.
        fn new() -> Self {
            Self::with_store(|request| match request.target.as_str() {
                "/v1/shards" => response("200 OK", &[], br#"{"result":1}"#),
                target if target.starts_with("/v1/xorbs/") => response("200 OK", &[], br#"{"was_inserted":true}"#),
                _ => response("404 Not Found", &[], b""),
            })
        }

        /// Starts a repository whose content store answers requests with `store`.
        fn with_store<H: 'static + Fn(&TestRequest) -> Vec<u8> + Send + Sync>(store: H) -> Self {
            let files = [("README.md", b"---".as_slice()), ("data/a.txt", b"a"), ("data/b.txt", b"b")];
            let files = files.map(|(path, contents)| (path.to_string(), (contents.to_vec(), None)));
            let commits = Arc::new(Mutex::new(vec![TestFiles::from(files)]));
            let responses = Arc::new(Mutex::new(VecDeque::new()));
            let store = TestServer::new(store);
            let (state, planned, store_address) = (commits.clone(), responses.clone(), store.address.clone());
            let hub = TestServer::new(move |request| {
                let mut commits = state.lock().unwrap();
                let path = request.target.split('?').next().unwrap();
                let (action, rest) = match path.strip_prefix("/api/models/team/model/") {
                    Some(rest) => rest.split_once('/').unwrap(),
                    None => ("resolve", path.strip_prefix("/team/model/resolve/").unwrap()),
                };
                let files = |commits: &[TestFiles]| {
                    let index = usize::from_str_radix(rest.split('/').next().unwrap(), 16).unwrap();
                    commits[index].clone()
                };
                let entry = |(path, (contents, digest)): (&String, &(Vec<u8>, Option<String>))| {
                    let header = format!("blob {}\0", contents.len());
                    let oid = hex::encode(Sha1::new().chain_update(header).chain_update(contents).finalize());
                    let lfs = digest.as_ref().map(|digest| json!({ "oid": digest }));
                    json!({ "type": "file", "path": path, "size": contents.len(), "oid": oid, "lfs": lfs })
                };
                let body = match action {
                    "revision" => json!({ "sha": format!("{:040x}", commits.len() - 1) }),
                    "tree" => files(&commits).iter().map(entry).collect(),
                    "paths-info" => {
                        let body = serde_json::from_slice::<Value>(&request.body).unwrap();
                        let paths = body["paths"].as_array().unwrap();
                        files(&commits).iter().filter(|(path, _)| paths.contains(&json!(path))).map(entry).collect()
                    }
                    "preupload" => {
                        let body = serde_json::from_slice::<Value>(&request.body).unwrap();
                        let files = body["files"].as_array().unwrap().iter().map(|file| {
                            let path = file["path"].as_str().unwrap();
                            let upload_mode = if path.ends_with(".bin") { "lfs" } else { "regular" };
                            json!({ "path": path, "uploadMode": upload_mode })
                        });
                        json!({ "files": files.collect::<Vec<_>>() })
                    }
                    "xet-write-token" => {
                        json!({ "accessToken": "temporary", "exp": 4_000_000_000u64, "casUrl": store_address })
                    }
                    "commit" => {
                        let planned = planned.lock().unwrap().pop_front();
                        match planned {
                            Some(TestResponse::Status(status)) => return response(status, &[], b""),
                            Some(TestResponse::Overtaken) => {
                                let mut files = commits.last().unwrap().clone();
                                files.insert("other.txt".to_string(), (b"other".to_vec(), None));
                                commits.push(files);
                                return Vec::new();
                            }
                            _ => {}
                        }
                        let lines = request.body.split(|byte| *byte == b'\n').filter(|line| !line.is_empty());
                        let lines = lines.map(|line| serde_json::from_slice::<Value>(line).unwrap());
                        let mut files = commits.last().unwrap().clone();
                        for line in lines {
                            let value = &line["value"];
                            let text = |name: &str| value[name].as_str().unwrap().to_string();
                            match line["key"].as_str().unwrap() {
                                "header" if text("parentCommit") != format!("{:040x}", commits.len() - 1) => {
                                    return response("412 Precondition Failed", &[], b"");
                                }
                                "header" => {}
                                "file" => {
                                    files.insert(text("path"), (STANDARD.decode(text("content")).unwrap(), None));
                                }
                                "lfsFile" => {
                                    let contents = vec![0; value["size"].as_u64().unwrap() as usize];
                                    files.insert(text("path"), (contents, Some(text("oid"))));
                                }
                                _ => drop(files.remove(&text("path")).unwrap()),
                            }
                        }
                        commits.push(files);
                        if matches!(planned, Some(TestResponse::Lost)) {
                            return Vec::new();
                        }
                        let pull_request = request.target.ends_with("?create_pr=1");
                        let pull_request = pull_request.then_some("https://huggingface.co/team/model/discussions/7");
                        json!({ "commitOid": format!("{:040x}", commits.len() - 1), "pullRequestUrl": pull_request })
                    }
                    _ => {
                        let (_, path) = rest.split_once('/').unwrap();
                        let (first, last) = request.range.unwrap();
                        let contents = &files(&commits)[path].0;
                        return response("206 Partial Content", &[], &contents[first..=last]);
                    }
                };
                response("200 OK", &[], body.to_string().as_bytes())
            });
            Self { hub, store, commits, responses }
        }

        /// Opens the `main` branch of the repository.
        fn filesystem(&self) -> HuggingFaceFileSystem {
            let filesystem = HuggingFaceFileSystem::model("team/model").unwrap();
            let mut filesystem = filesystem.with_endpoint(&self.hub.address).unwrap();
            filesystem.retry_delay = Duration::from_millis(1);
            filesystem
        }

        /// Returns the hash of the commit at `index`.
        fn commit(&self, index: usize) -> String {
            format!("{index:040x}")
        }

        /// Returns the files of all commits.
        fn commits(&self) -> Vec<TestFiles> {
            self.commits.lock().unwrap().clone()
        }

        /// Answers the next requests for a commit with `responses`.
        fn respond<const N: usize>(&self, responses: [TestResponse; N]) {
            self.responses.lock().unwrap().extend(responses);
        }

        /// Returns the bodies of the requests for a commit since the last call that takes requests.
        fn take_commit_requests(&self) -> Vec<Vec<Value>> {
            let requests = self.hub.take_requests().into_iter().filter(|request| request.target.contains("/commit/"));
            let lines = |request: TestRequest| {
                let lines = request.body.split(|byte| *byte == b'\n').filter(|line| !line.is_empty());
                lines.map(|line| serde_json::from_slice(line).unwrap()).collect()
            };
            requests.map(lines).collect()
        }
    }

    /// Returns the bytes of an HTTP response with the given `status`, such as `200 OK`.
    fn response(status: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
        let mut bytes = format!("HTTP/1.1 {status}\r\nconnection: close\r\ncontent-length: {}\r\n", body.len());
        headers.iter().for_each(|(name, value)| bytes.push_str(&format!("{name}: {value}\r\n")));
        [bytes.as_bytes(), b"\r\n", body].concat()
    }

    /// Returns the bytes of [`FILES`] that `request` asks for. The address of a file ends with its index.
    fn download(request: &TestRequest) -> Vec<u8> {
        let index = request.target.rsplit('/').next().unwrap().parse::<usize>().unwrap();
        let (first, last) = request.range.unwrap();
        response("206 Partial Content", &[], &FILES[index].1[first..=last])
    }

    /// Returns a file system for a repository with [`FILES`], along with the server that stands in for the Hub and the
    /// one that it redirects downloads to. The Hub lists two files per page. Attempts follow each other immediately.
    fn test_hub<D: 'static + Fn(&TestRequest) -> Vec<u8> + Send + Sync>(
        download: D,
    ) -> (HuggingFaceFileSystem, TestServer, TestServer) {
        let downloads = TestServer::new(download);
        let download_address = downloads.address.clone();
        let hub = TestServer::new(move |request| {
            let (path, query) = request.target.split_once('?').unwrap_or((&request.target, ""));
            if path == format!("/api/datasets/team/data/tree/{COMMIT}") {
                let page = query.strip_prefix("cursor=").map_or(0, |page| page.parse::<usize>().unwrap());
                let directory = format!("directory-{page}");
                let mut entries = vec![json!({ "type": "directory", "path": directory, "size": 0, "oid": "unused" })];
                entries.extend(FILES.chunks(2).nth(page).unwrap().iter().map(
                    |(path, contents)| json!({ "type": "file", "path": path, "size": contents.len(), "oid": "unused" }),
                ));
                let next = format!("<{path}?cursor={}>; rel=\"next\"", page + 1);
                let headers = if page < 2 { vec![("link", next.as_str())] } else { Vec::new() };
                return response("200 OK", &headers, json!(entries).to_string().as_bytes());
            }

            if path.starts_with("/api/datasets/team/data/revision/") {
                let body = json!({ "sha": COMMIT, "cardData": { "license": "mit", "tags": ["test"] } }).to_string();
                return response("200 OK", &[], body.as_bytes());
            }

            let name = path.strip_prefix(&format!("/datasets/team/data/resolve/{COMMIT}/"));
            let name = name.map(|name| name.replace("%20", " ").replace("%25", "%"));
            match FILES.iter().position(|(path, _)| Some(*path) == name.as_deref()) {
                Some(index) => {
                    let location = format!("{download_address}/signed/{index}");
                    response("302 Found", &[("location", &location)], b"")
                }
                None => response("404 Not Found", &[("x-error-message", "Repository not found")], b""),
            }
        });
        let mut filesystem = HuggingFaceFileSystem::dataset("team/data").unwrap().with_endpoint(&hub.address).unwrap();
        filesystem.retry_delay = Duration::from_millis(1);
        (filesystem, hub, downloads)
    }

    #[test]
    fn test_hugging_face_file_system_model() {
        let filesystem = HuggingFaceFileSystem::model("openai/gpt-oss-20b").unwrap();
        assert_eq!(filesystem.name(), "openai/gpt-oss-20b");
        assert_eq!(
            format!("{filesystem:?}"),
            "HuggingFaceFileSystem { endpoint: \"https://huggingface.co/\", kind: \"models\", \
             name: \"openai/gpt-oss-20b\", revision: \"main\", token: None, \
             pull_request: false, concurrency: 8, maximum_extra_read_bytes: 0 }",
        );
        assert_eq!(
            filesystem.address(["api", filesystem.kind], ["revision", "main"]).as_str(),
            "https://huggingface.co/api/models/openai/gpt-oss-20b/revision/main",
        );
        assert_eq!(filesystem.viewer().as_str(), "https://datasets-server.huggingface.co/");
    }

    #[test]
    fn test_hugging_face_file_system_parse() {
        let check = |location, kind: &str, revision: &str, directory| {
            let path = FileSystemPath::parse(location).unwrap();
            let filesystem = format!("{:?}", path.filesystem());
            assert_eq!(path.path(), Path::new(directory));
            assert!(filesystem.contains(&format!("kind: \"{kind}\", name: \"a/b\", revision: \"{revision}\"")));
        };
        check("hf://a/b", "models", "main", "");
        check("hf://a/b@v1/c/d", "models", "v1", "c/d");
        check("hf://datasets/a/b/c", "datasets", "main", "c");
        check("hf://datasets/a/b@refs%2Fpr%2F1/c", "datasets", "refs/pr/1", "c");

        for location in [
            "hf://a",
            "hf://datasets/a",
            "hf://a/@v1",
            "hf://a/b@/c",
            "hf:///b",
            "hf://spaces/a/b",
            "hf://a/b@refs/pr/1",
        ] {
            assert_eq!(
                FileSystemPath::parse(location),
                Err(FileSystemError::InvalidArgument {
                    message: format!(
                        "`{location}` does not have the form `hf://owner/name@revision/path` or \
                         `hf://datasets/owner/name@revision/path`, where each `/` in the revision is `%2F`",
                    ),
                }),
            );
        }
    }

    #[test]
    fn test_hugging_face_file_system_with_revision() {
        let (filesystem, hub, _downloads) = test_hub(download);
        assert_eq!(filesystem.commit(), Ok(COMMIT.to_string()));
        assert_eq!(
            hub.take_targets(),
            [
                "/api/datasets/team/data/revision/main?expand%5B%5D=sha&expand%5B%5D=cardData".to_string(),
                format!("/api/datasets/team/data/tree/{COMMIT}?recursive=true"),
                format!("/api/datasets/team/data/tree/{COMMIT}?cursor=1"),
                format!("/api/datasets/team/data/tree/{COMMIT}?cursor=2"),
            ],
        );

        // Another revision does not share the commit or the files, but a clone does.
        let other = filesystem.clone().with_revision("refs/pr/1");
        assert_eq!(filesystem.clone().commit(), Ok(COMMIT.to_string()));
        assert_eq!(hub.take_targets(), Vec::<String>::new());
        assert_eq!(other.commit(), Ok(COMMIT.to_string()));
        assert_eq!(
            hub.take_targets()[0],
            "/api/datasets/team/data/revision/refs%2Fpr%2F1?expand%5B%5D=sha&expand%5B%5D=cardData",
        );
    }

    #[test]
    fn test_hugging_face_file_system_with_token() {
        let (filesystem, hub, downloads) = test_hub(|request| match request.target.as_str() {
            "/signed/3" => response("403 Forbidden", &[], b""),
            _ => download(request),
        });
        let filesystem = filesystem.with_token("secret").unwrap();
        assert!(format!("{filesystem:?}").contains("token: Some(Sensitive)"));

        // Read through a redirect and then from the address that the Hub returned.
        let path = Path::new("data/a b%.jsonl");
        assert_eq!(filesystem.read_range(path, 0..2), Ok(b"01".to_vec()));
        assert_eq!(filesystem.read_range(path, 2..4), Ok(b"23".to_vec()));
        assert_eq!(filesystem.parquet_conversion().map(drop).unwrap_err().to_string().contains("secret"), false);
        let requests = hub.take_requests();
        assert_eq!(requests.len(), 6);
        assert!(requests.iter().all(|request| request.token.as_deref() == Some("Bearer secret")));
        let requests = downloads.take_requests();
        assert_eq!(requests.len(), 2);
        assert!(requests.iter().all(|request| request.token.is_none()));

        // The signed address does not appear in errors either.
        assert_eq!(
            filesystem.read(Path::new("data/train/0.jsonl")),
            Err(FileSystemError::Io {
                path: "data/train/0.jsonl".to_string(),
                message: "the server returned the status 403 Forbidden. The repository does not exist or requires an \
                          access token with more permissions"
                    .to_string(),
            }),
        );
        assert_eq!(
            filesystem.with_token("secret\n").unwrap_err().to_string(),
            "invalid file system argument: the access token has an invalid character",
        );
    }

    #[test]
    fn test_hugging_face_file_system_with_endpoint() {
        let filesystem = HuggingFaceFileSystem::dataset("team/data").unwrap();
        let mirror = filesystem.clone().with_endpoint("https://example.com/hub/").unwrap();
        assert_eq!(
            mirror.address(["datasets"], ["resolve"]).as_str(),
            "https://example.com/hub/datasets/team/data/resolve"
        );
        for endpoint in ["example.com", "file:///hub"] {
            assert_eq!(
                filesystem.clone().with_endpoint(endpoint).unwrap_err(),
                FileSystemError::InvalidArgument { message: format!("`{endpoint}` is not a valid HTTP address") },
            );
        }
    }

    #[test]
    fn test_hugging_face_file_system_with_pull_request() {
        let hub = TestRepository::new();
        let filesystem = hub.filesystem().with_pull_request(true);
        assert_eq!(filesystem.pull_request(), None);
        for index in 0..2 {
            let path = format!("{index}.bin");
            assert_eq!(filesystem.write(Path::new(&path), b"0", &TransferContext::default()), Ok(()));
        }

        let address = "https://huggingface.co/team/model/discussions/7";
        assert_eq!(filesystem.pull_request().as_deref(), Some(address));
        let targets =
            hub.hub.take_targets().into_iter().filter(|target| {
                ["preupload", "xet-write-token", "commit"].contains(&target.split('/').nth(5).unwrap())
            });
        assert_eq!(
            targets.collect::<Vec<_>>(),
            [
                "/api/models/team/model/preupload/main?create_pr=1",
                "/api/models/team/model/xet-write-token/main?create_pr=1",
                "/api/models/team/model/commit/main?create_pr=1",
                "/api/models/team/model/preupload/refs%2Fpr%2F7",
                "/api/models/team/model/xet-write-token/refs%2Fpr%2F7",
                "/api/models/team/model/commit/refs%2Fpr%2F7",
            ],
        );

        // A second request could open a second pull request.
        let hub = TestRepository::new();
        hub.respond([TestResponse::Lost]);
        let filesystem = hub.filesystem().with_pull_request(true);
        let error = filesystem.write(Path::new("a.txt"), b"a", &TransferContext::default()).unwrap_err();
        assert!(matches!(
            error,
            FileSystemError::Recovery { recovery, .. }
                if recovery.to_string().ends_with("the Hub may already have opened a pull request"),
        ));
        assert_eq!(hub.take_commit_requests().len(), 1);
    }

    #[test]
    fn test_hugging_face_file_system_with_concurrency() {
        let filesystem = HuggingFaceFileSystem::dataset("team/data").unwrap();
        assert_eq!(filesystem.clone().with_concurrency(4).concurrency, 4);
        assert_eq!(filesystem.with_concurrency(0).concurrency, 1);
    }

    #[test]
    fn test_hugging_face_file_system_with_maximum_extra_read_bytes() {
        let (filesystem, _hub, downloads) = test_hub(download);
        let path = FileSystemPath::new(Arc::new(filesystem.with_maximum_extra_read_bytes(2)), "data/a b%.jsonl");
        let mut bytes = [0; 4];
        assert_eq!(path.read_ranges_into(&mut [0..2, 4..6].into_iter(), &mut bytes), Ok(()));
        assert_eq!(&bytes, b"0145");
        assert_eq!(downloads.take_requests().iter().map(|request| request.range).collect::<Vec<_>>(), [Some((0, 5))]);
    }

    #[test]
    fn test_hugging_face_file_system_commit() {
        let (filesystem, hub, _downloads) = test_hub(download);
        let missing = HuggingFaceFileSystem::dataset("team/other").unwrap().with_endpoint(&hub.address).unwrap();
        let error = FileSystemError::Io {
            path: "team/other".to_string(),
            message: "the server returned the status 404 Not Found (Repository not found)".to_string(),
        };
        assert_eq!(missing.commit(), Err(error));

        // Concurrent operations share one listing.
        hub.take_requests();
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| assert_eq!(filesystem.commit(), Ok(COMMIT.to_string())));
            }
        });
        assert_eq!(hub.take_requests().len(), 4);
    }

    #[test]
    fn test_hugging_face_file_system_pinned() {
        let hub = TestRepository::new();
        let filesystem = hub.filesystem();
        let pinned = filesystem.pinned().unwrap();
        let path = Path::new("README.md");
        assert_eq!(filesystem.write(path, b"updated", &TransferContext::default()), Ok(()));

        assert_eq!(pinned.commit(), Ok(hub.commit(0)));
        assert_eq!(pinned.read(path), Ok(b"---".to_vec()));
        assert_eq!(filesystem.read(path), Ok(b"updated".to_vec()));
        assert_eq!(
            pinned.remove(path),
            Err(FileSystemError::Unsupported {
                path: "README.md".to_string(),
                message: "the revision is a commit, which never changes. Use a branch instead".to_string(),
            }),
        );
    }

    #[test]
    fn test_hugging_face_file_system_create_repository() {
        let hub = TestServer::new(|request| {
            let body = serde_json::from_slice::<Value>(&request.body).unwrap();
            match body["name"].as_str().unwrap() {
                "new" => response("200 OK", &[], b"{}"),
                "existing" => response("409 Conflict", &[], b""),
                _ => response("503 Service Unavailable", &[], b""),
            }
        });
        let create = |name: &str, visibility| {
            let filesystem = HuggingFaceFileSystem::model(name).unwrap().with_endpoint(&hub.address).unwrap();
            filesystem.create_repository(visibility)
        };
        assert_eq!(create("team/new", RepositoryVisibility::default()), Ok(()));
        assert_eq!(create("new", RepositoryVisibility::Public), Ok(()));
        let requests = hub.take_requests();
        assert_eq!(requests[0].target, "/api/repos/create");
        let bodies = requests.iter().map(|request| serde_json::from_slice(&request.body).unwrap());
        assert_eq!(
            bodies.collect::<Vec<Value>>(),
            [
                json!({ "type": "model", "organization": "team", "name": "new", "private": true }),
                json!({ "type": "model", "name": "new", "private": false }),
            ],
        );

        // A second attempt could not tell whether the first one created the repository.
        let error = FileSystemError::Conflict { path: "team/existing".to_string() };
        assert_eq!(create("team/existing", RepositoryVisibility::Private), Err(error));
        assert!(matches!(create("team/broken", RepositoryVisibility::Private), Err(FileSystemError::Io { .. })));
        assert_eq!(hub.take_requests().len(), 2);
    }

    #[test]
    fn test_hugging_face_file_system_files() {
        let (filesystem, _hub, _downloads) = test_hub(download);
        assert_eq!(filesystem.files(), Ok(FILES.map(|(path, _)| path.to_string()).to_vec()));
    }

    #[test]
    fn test_hugging_face_file_system_blob_id() {
        let hub = TestRepository::new();
        let filesystem = hub.filesystem();
        let [first, second] = ["data/a.txt", "data/b.txt"].map(|path| filesystem.blob_id(path).unwrap());
        assert_eq!(first, "2e65efe2a145dda7ee51d1741299f848e5bf752e");

        // Only the hash of the changed file is different in the next commit.
        assert_eq!(filesystem.write(Path::new("data/b.txt"), b"c", &TransferContext::default()), Ok(()));
        assert_eq!(filesystem.blob_id("data/a.txt"), Ok(first));
        assert_ne!(filesystem.blob_id("data/b.txt"), Ok(second));
        assert_eq!(filesystem.blob_id("data"), Err(io_error(Path::new("data"), "no such file")));
    }

    #[test]
    fn test_hugging_face_file_system_card() {
        /// Metadata with one of the available fields.
        #[derive(Debug, PartialEq, Deserialize)]
        struct Card {
            /// License of the repository.
            license: String,
        }

        let (filesystem, _hub, _downloads) = test_hub(download);
        assert_eq!(filesystem.card(), Ok(Some(Card { license: "mit".to_string() })));
        assert_eq!(
            filesystem.card::<BTreeMap<String, String>>(),
            Err(FileSystemError::InvalidFile {
                path: "README.md".to_string(),
                message: "invalid type: sequence, expected a string".to_string(),
            }),
        );
    }

    #[test]
    fn test_hugging_face_file_system_parquet_conversion() {
        let conversion = |converted: &'static str| {
            let server = TestServer::new(move |request| match request.target.as_str() {
                "/parquet?dataset=team%2Fdata" => response("200 OK", &[("x-revision", converted)], b"{}"),
                "/api/datasets/team/data/revision/refs%2Fconvert%2Fparquet?expand%5B%5D=sha&expand%5B%5D=cardData" => {
                    response("200 OK", &[], br#"{"sha":"converted"}"#)
                }
                target if target.contains("/revision/") => response("200 OK", &[], br#"{"sha":"original"}"#),
                _ => response("200 OK", &[], b"[]"),
            });
            HuggingFaceFileSystem::dataset("team/data")
                .unwrap()
                .with_endpoint(&server.address)
                .unwrap()
                .parquet_conversion()
                .and_then(|converted| converted.commit())
        };
        assert_eq!(conversion("original"), Ok("converted".to_string()));
        assert_eq!(
            conversion("other").unwrap_err(),
            FileSystemError::Unsupported {
                path: "team/data".to_string(),
                message: "the Hub converted the commit other to Parquet but not original".to_string(),
            },
        );
    }

    #[test]
    fn test_hugging_face_file_system_begin_commit() {
        let hub = TestRepository::new();
        let filesystem = hub.filesystem();
        let publication = filesystem.begin_commit("Upload the model").unwrap();
        let root = FileSystemPath::new(Arc::new(filesystem), "");
        let directory = publication.directory().join("data");
        directory.join("a.txt").write(b"new").unwrap();
        directory.join("b.txt").remove().unwrap();
        directory.join("weights.bin").write(b"0123").unwrap();
        directory.join("temporary").write(b"").unwrap();
        directory.join("temporary").remove().unwrap();
        directory.join("empty.bin").write(b"").unwrap();

        // Only the publication shows the changes, and the Hub does not know about them.
        assert_eq!(directory.list(), Ok(["a.txt", "empty.bin", "weights.bin"].map(str::to_string).to_vec()));
        assert_eq!(directory.join("a.txt").read(), Ok(b"new".to_vec()));
        assert_eq!(directory.join("weights.bin").read_range(1..3), Ok(b"12".to_vec()));
        assert_eq!(root.join("data").list(), Ok(["a.txt", "b.txt"].map(str::to_string).to_vec()));
        assert!(
            hub.hub
                .take_targets()
                .iter()
                .all(|target| target.contains("/revision/") || target.contains("/tree/"))
        );

        assert_eq!(publication.finish(), Ok(()));
        assert_eq!(
            hub.take_commit_requests(),
            [[
                json!({
                    "key": "header",
                    "value": { "summary": "Upload the model", "description": "", "parentCommit": hub.commit(0) },
                }),
                json!({ "key": "file", "value": { "path": "data/a.txt", "content": "bmV3", "encoding": "base64" } }),
                json!({ "key": "deletedFile", "value": { "path": "data/b.txt" } }),
                json!({ "key": "file", "value": { "path": "data/empty.bin", "content": "", "encoding": "base64" } }),
                json!({
                    "key": "lfsFile",
                    "value": {
                        "path": "data/weights.bin",
                        "algo": "sha256",
                        "oid": hex::encode(Sha256::digest(b"0123")),
                        "size": 4,
                    },
                }),
            ]],
        );
        assert_eq!(root.join("data").list(), Ok(["a.txt", "empty.bin", "weights.bin"].map(str::to_string).to_vec()));
        assert_eq!(root.join("data/a.txt").read(), Ok(b"new".to_vec()));

        // A custom message belongs to one commit, even when the same file system is reused.
        root.join("another.txt").write(b"next").unwrap();
        assert_eq!(hub.take_commit_requests()[0][0]["value"]["summary"], "Update files using Ryft");
    }

    #[test]
    fn test_hugging_face_file_system_storage_location() {
        let (filesystem, hub, _downloads) = test_hub(download);
        let other = HuggingFaceFileSystem::dataset("team/data").unwrap().with_endpoint(&hub.address).unwrap();
        let root = filesystem.storage_location(Path::new("")).unwrap();
        assert!(root.is_ancestor_of(&other.storage_location(Path::new("/data")).unwrap()));

        let elsewhere = other.with_endpoint(&hub.address.replace("127.0.0.1", "localhost")).unwrap();
        assert!(!root.contains(&elsewhere.storage_location(Path::new("data")).unwrap()));
    }

    #[test]
    fn test_hugging_face_file_system_exists() {
        let (filesystem, _hub, _downloads) = test_hub(download);
        for path in ["", "/", "README.md", "data", "data/train", "data/train/0.jsonl", "empty"] {
            assert_eq!(filesystem.exists(Path::new(path)), Ok(true), "{path}");
        }
        for path in ["dat", "data/train/0", "README.md/file"] {
            assert_eq!(filesystem.exists(Path::new(path)), Ok(false), "{path}");
        }
        assert_eq!(
            filesystem.exists(Path::new("data/..")),
            Err(FileSystemError::Io {
                path: "data/..".to_string(),
                message: "path has a component that the file system cannot represent".to_string(),
            }),
        );
    }

    #[test]
    fn test_hugging_face_file_system_is_directory() {
        let (filesystem, _hub, _downloads) = test_hub(download);
        assert_eq!(filesystem.is_directory(Path::new("")), Ok(true));
        assert_eq!(filesystem.is_directory(Path::new("data")), Ok(true));
        assert_eq!(filesystem.is_directory(Path::new("README.md")), Ok(false));
        assert_eq!(filesystem.is_directory(Path::new("missing")), Ok(false));
    }

    #[test]
    fn test_hugging_face_file_system_list() {
        let (filesystem, _hub, _downloads) = test_hub(download);
        for mode in [ListingMode::Discovery, ListingMode::Strict] {
            // The name of a directory comes before longer names, unlike the paths of its files.
            assert_eq!(
                filesystem.list(Path::new(""), mode),
                Ok(vec![
                    DirectoryEntry::new("README.md", Some(3)),
                    DirectoryEntry::new("data", None),
                    DirectoryEntry::new("data-old.jsonl", Some(2)),
                    DirectoryEntry::new("empty", Some(0)),
                ]),
            );
            assert_eq!(
                filesystem.list(Path::new("data"), mode),
                Ok(vec![DirectoryEntry::new("a b%.jsonl", Some(10)), DirectoryEntry::new("train", None)]),
            );
        }

        for path in ["missing", "README.md"] {
            assert_eq!(filesystem.list(Path::new(path), ListingMode::Discovery), Ok(Vec::new()));
            assert_eq!(
                filesystem.list(Path::new(path), ListingMode::Strict),
                Err(FileSystemError::Io { path: path.to_string(), message: "no such directory".to_string() }),
            );
        }
    }

    #[test]
    fn test_hugging_face_file_system_remove() {
        let hub = TestRepository::new();
        let filesystem = hub.filesystem();
        assert_eq!(filesystem.remove(Path::new("data")), Ok(()));
        assert_eq!(filesystem.files(), Ok(vec!["README.md".to_string()]));
        assert_eq!(
            filesystem.remove(Path::new("data")),
            Err(FileSystemError::Io { path: "data".to_string(), message: "no such file or directory".to_string() }),
        );
        assert_eq!(hub.commits().len(), 2);
    }

    #[test]
    fn test_hugging_face_file_system_rename() {
        let filesystem = HuggingFaceFileSystem::dataset("team/data").unwrap();
        assert!(!filesystem.supports_atomic_renames());
        assert!(filesystem.supports_publications());
        assert_eq!(
            filesystem.rename(Path::new("file"), Path::new("other")),
            Err(FileSystemError::Unsupported {
                path: "file".to_string(),
                message: "files on the Hugging Face Hub cannot be renamed".to_string(),
            }),
        );
    }

    #[test]
    fn test_hugging_face_file_system_read_range() {
        let (filesystem, hub, downloads) = test_hub(download);
        let path = FileSystemPath::new(Arc::new(filesystem), "data/a b%.jsonl");
        assert_eq!(path.size(), Ok(10));
        hub.take_requests();
        assert_eq!(path.read(), Ok(b"0123456789".to_vec()));
        assert_eq!(path.read_range(3..5), Ok(b"34".to_vec()));

        // Only the first read asks the Hub for the address of the file.
        assert_eq!(hub.take_targets(), [format!("/datasets/team/data/resolve/{COMMIT}/data/a%20b%25.jsonl")]);
        let ranges = downloads.take_requests().iter().map(|request| request.range).collect::<Vec<_>>();
        assert_eq!(ranges, [Some((0, 9)), Some((3, 4))]);

        // Empty and invalid ranges do not need a request.
        assert_eq!(path.read_range(10..10), Ok(Vec::new()));
        assert_eq!(path.parent().unwrap().parent().unwrap().join("empty").read(), Ok(Vec::new()));
        assert_eq!(
            path.read_range(8..11),
            Err(FileSystemError::Io {
                path: path.to_string(),
                message: "byte range 8..11 exceeds the file size of 10 bytes".to_string(),
            }),
        );
        let missing = path.join("missing");
        assert_eq!(
            missing.read(),
            Err(FileSystemError::Io { path: missing.to_string(), message: "no such file".to_string() }),
        );
        assert_eq!(hub.take_requests().len() + downloads.take_requests().len(), 0);
    }

    #[test]
    fn test_hugging_face_file_system_read_range_async() {
        let (filesystem, _hub, _downloads) = test_hub(download);
        let runtime = Builder::new_current_thread().build().unwrap();
        let bytes = runtime.block_on(async move { filesystem.read_range(Path::new("data/a b%.jsonl"), 1..3) });
        assert_eq!(bytes, Ok(b"12".to_vec()));
    }

    #[test]
    fn test_hugging_face_file_system_read_range_retries() {
        // The attempts fail with a temporary error, a rate limit and a connection that closes after two bytes.
        let attempt = AtomicUsize::new(0);
        let (filesystem, hub, downloads) = test_hub(move |request| match attempt.fetch_add(1, Ordering::Relaxed) {
            0 => response("503 Service Unavailable", &[], b""),
            1 => response("429 Too Many Requests", &[("ratelimit", "\"resolvers\";r=0;t=0")], b""),
            2 => {
                let mut bytes = download(request);
                bytes.truncate(bytes.len() - 6);
                bytes
            }
            _ => download(request),
        });
        let path = Path::new("data/a b%.jsonl");
        assert_eq!(filesystem.read_range(path, 1..9), Ok(b"12345678".to_vec()));
        let ranges = downloads.take_requests().iter().map(|request| request.range).collect::<Vec<_>>();
        assert_eq!(ranges, [Some((1, 8)), Some((1, 8)), Some((1, 8)), Some((3, 8))]);

        // The last attempt continues the download at the address that the third one received.
        let targets = hub.take_targets();
        assert_eq!(targets.iter().filter(|target| target.contains("/resolve/")).count(), 3);
    }

    #[test]
    fn test_hugging_face_file_system_read_range_failure() {
        let (filesystem, _hub, downloads) = test_hub(|request| match request.target.as_str() {
            "/signed/2" => response("500 Internal Server Error", &[], b""),
            _ => response("200 OK", &[], b"zero"),
        });
        assert_eq!(
            filesystem.read(Path::new("data/a b%.jsonl")),
            Err(FileSystemError::Io {
                path: "data/a b%.jsonl".to_string(),
                message: "the server returned the status 500 Internal Server Error".to_string(),
            }),
        );
        assert_eq!(downloads.take_requests().len(), 5);
        assert_eq!(
            filesystem.read(Path::new("data/train/0.jsonl")),
            Err(FileSystemError::Io {
                path: "data/train/0.jsonl".to_string(),
                message: "the server ignored the requested byte range".to_string(),
            }),
        );
        assert_eq!(downloads.take_requests().len(), 1);
    }

    #[test]
    fn test_hugging_face_file_system_read_range_expired_address() {
        let attempt = AtomicUsize::new(0);
        let (mut filesystem, hub, _downloads) =
            test_hub(move |request| match attempt.fetch_add(1, Ordering::Relaxed) {
                1 => response("403 Forbidden", &[], b""),
                _ => download(request),
            });

        // A rejected address must not cause a delay.
        filesystem.retry_delay = Duration::from_secs(3600);
        let path = Path::new("data/a b%.jsonl");
        assert_eq!(filesystem.read_range(path, 0..2), Ok(b"01".to_vec()));
        assert_eq!(filesystem.read_range(path, 2..4), Ok(b"23".to_vec()));
        assert_eq!(hub.take_targets().iter().filter(|target| target.contains("/resolve/")).count(), 2);
    }

    #[test]
    fn test_hugging_face_file_system_read_range_canceled() {
        let context = TransferContext::default();
        let (filesystem, _hub, _downloads) = test_hub({
            let context = context.clone();
            move |_| {
                context.cancel();
                response("429 Too Many Requests", &[("retry-after", "300")], b"")
            }
        });
        let path = Path::new("data/a b%.jsonl");
        assert_eq!(filesystem.read_range_into(path, 0, &mut [0; 4], &context), Err(FileSystemError::Canceled));
    }

    #[test]
    fn test_hugging_face_file_system_read_range_parts() {
        let (mut filesystem, _hub, downloads) = test_hub(download);
        filesystem.part_size = 4;
        let path = FileSystemPath::new(Arc::new(filesystem), "data/a b%.jsonl");
        assert_eq!(path.read_range(1..10), Ok(b"123456789".to_vec()));
        let mut ranges = downloads.take_requests().iter().map(|request| request.range).collect::<Vec<_>>();
        ranges.sort();
        assert_eq!(ranges, [Some((1, 4)), Some((5, 8)), Some((9, 9))]);
    }

    #[test]
    fn test_hugging_face_file_system_read_ranges_into() {
        let (filesystem, _hub, downloads) = test_hub(download);
        let path = FileSystemPath::new(Arc::new(filesystem.with_concurrency(2)), "data/a b%.jsonl");
        let mut bytes = [0; 7];
        assert_eq!(path.read_ranges_into(&mut [8..10, 0..2, 2..3, 5..7].into_iter(), &mut bytes), Ok(()));
        assert_eq!(&bytes, b"8901256");
        let mut ranges = downloads.take_requests().iter().map(|request| request.range).collect::<Vec<_>>();
        ranges.sort();
        assert_eq!(ranges, [Some((0, 2)), Some((5, 6)), Some((8, 9))]);
    }

    #[test]
    fn test_hugging_face_file_system_write() {
        // Clones read from the new commit, but another file system keeps its own.
        let hub = TestRepository::new();
        let filesystem = hub.filesystem();
        let (clone, other) = (filesystem.clone(), hub.filesystem());
        assert_eq!(other.commit(), Ok(hub.commit(0)));
        assert_eq!(filesystem.write(Path::new("README.md"), b"new", &TransferContext::default()), Ok(()));
        assert_eq!(clone.commit(), Ok(hub.commit(1)));
        assert_eq!(clone.read(Path::new("README.md")), Ok(b"new".to_vec()));
        assert_eq!(other.read(Path::new("README.md")), Ok(b"---".to_vec()));

        // The other file system does not know the current commit.
        let error = FileSystemError::Conflict { path: "team/model".to_string() };
        assert_eq!(other.write(Path::new("README.md"), b"other", &TransferContext::default()), Err(error));

        // Clones can write at the same time.
        thread::scope(|scope| {
            for index in 0..4 {
                let clone = &clone;
                scope.spawn(move || {
                    let path = format!("{index}.txt");
                    assert_eq!(clone.write(Path::new(&path), b"text", &TransferContext::default()), Ok(()));
                });
            }
        });
        assert_eq!(hub.commits().len(), 6);
        assert_eq!(filesystem.files().unwrap().len(), 7);
    }

    #[test]
    fn test_hugging_face_file_system_write_commit_revision() {
        // This does not need a request.
        let filesystem = HuggingFaceFileSystem::dataset("team/data").unwrap().with_revision(COMMIT);
        let error = FileSystemError::Unsupported {
            path: "file".to_string(),
            message: "the revision is a commit, which never changes. Use a branch instead".to_string(),
        };
        let path = FileSystemPath::new(Arc::new(filesystem), "file");
        assert_eq!(path.write(b"data"), Err(error.clone()));
        assert_eq!(path.remove(), Err(error.clone()));
        assert_eq!(path.publication().map(drop), Err(error));
    }

    #[test]
    fn test_hugging_face_file_system_compare_and_swap() {
        let hub = TestRepository::new();
        let (first, second) = (hub.filesystem(), hub.filesystem());
        let path = Path::new("latest");
        let conflict = |path: &str| Err(FileSystemError::Conflict { path: path.to_string() });
        assert_eq!(second.commit(), Ok(hub.commit(0)));
        assert_eq!(first.compare_and_swap(path, Some(b"0"), b"1"), conflict("latest"));
        assert_eq!(first.compare_and_swap(path, None, b"1"), Ok(()));
        assert_eq!(first.compare_and_swap(path, None, b"2"), conflict("latest"));
        assert_eq!(first.compare_and_swap(path, Some(b"1"), b"2"), Ok(()));
        assert_eq!(first.read(path), Ok(b"2".to_vec()));

        // Another process only finds out from the Hub that the file exists by now. It can then read the file.
        assert_eq!(second.compare_and_swap(path, None, b"3"), conflict("latest"));
        assert_eq!(second.read(path), Ok(b"2".to_vec()));
        assert_eq!(hub.commits().len(), 3);
    }

    #[test]
    fn test_hugging_face_file_system_compare_and_swap_after_other_changes() {
        let hub = TestRepository::new();
        let (first, second) = (hub.filesystem(), hub.filesystem());
        let (path, other_path) = (Path::new("latest"), Path::new("other"));
        assert_eq!(second.commit(), Ok(hub.commit(0)));
        assert_eq!(first.compare_and_swap(path, None, b"1"), Ok(()));

        // Changes to other files are not a conflict, and the commit keeps them.
        assert_eq!(second.compare_and_swap(other_path, None, b"2"), Ok(()));
        assert_eq!(second.read(path), Ok(b"1".to_vec()));
        assert_eq!(first.compare_and_swap(path, Some(b"1"), b"3"), Ok(()));
        assert_eq!(first.read(other_path), Ok(b"2".to_vec()));

        // The file can also have the expected contents only in a later commit.
        assert_eq!(second.compare_and_swap(path, Some(b"3"), b"4"), Ok(()));
        assert_eq!(hub.commits().len(), 5);

        // The branch changes during every attempt.
        hub.take_commit_requests();
        hub.respond([const { TestResponse::Overtaken }; MAXIMUM_ATTEMPT_COUNT as usize]);
        let error = FileSystemError::Conflict { path: "team/model".to_string() };
        assert_eq!(second.compare_and_swap(path, Some(b"4"), b"5"), Err(error));
        assert_eq!(hub.take_commit_requests().len(), 5);
        assert_eq!(second.read(path), Ok(b"4".to_vec()));
    }

    #[test]
    fn test_hugging_face_file_system_writer() {
        let hub = TestRepository::new();
        let filesystem = hub.filesystem();
        let mut writer = filesystem.writer(Path::new("notes.txt"), &TransferContext::default()).unwrap();
        writer.write_all(b"first ").unwrap();
        writer.write_all(b"second").unwrap();
        assert_eq!(hub.commits().len(), 1);
        assert_eq!(writer.finish(), Ok(()));
        assert_eq!(filesystem.read(Path::new("notes.txt")), Ok(b"first second".to_vec()));

        // There is no commit without `finish`.
        drop(filesystem.writer(Path::new("other.txt"), &TransferContext::default()).unwrap());
        assert_eq!(hub.commits().len(), 2);
    }

    #[test]
    fn test_hugging_face_file_system_publication() {
        let hub = TestRepository::new();
        let root = FileSystemPath::new(Arc::new(hub.filesystem()), "");
        assert_eq!(root.publication().unwrap().finish(), Ok(()));

        // Discarding a publication with pending files also leaves the repository unchanged.
        let publication = root.publication().unwrap();
        publication.directory().join("discarded").write(b"").unwrap();
        assert_eq!(publication.discard(), Ok(()));
        assert_eq!(hub.commits().len(), 1);
    }

    #[test]
    #[ignore = "reads a public repository on the Hugging Face Hub"]
    fn test_hugging_face_file_system_public_repository() {
        let filesystem = HuggingFaceFileSystem::dataset("openai/gsm8k").unwrap().with_revision(COMMIT);
        assert_eq!(filesystem.commit(), Ok(COMMIT.to_string()));
        let root = FileSystemPath::new(Arc::new(filesystem), "");
        assert_eq!(root.join("README.md").read().unwrap().len(), 7935);

        // The Hub stores larger files on another host.
        let file = root.join("main/test-00000-of-00001.parquet");
        assert_eq!(file.read_range(0..4), Ok(b"PAR1".to_vec()));
        assert_eq!(file.read_range(file.size().unwrap() - 4..file.size().unwrap()), Ok(b"PAR1".to_vec()));
    }

    #[test]
    fn test_hugging_face_commit_publish_conflict() {
        let hub = TestRepository::new();
        let root = FileSystemPath::new(Arc::new(hub.filesystem()), "");
        let publication = root.publication().unwrap();
        publication.directory().join("a.txt").write(b"a").unwrap();
        hub.filesystem().write(Path::new("b.txt"), b"b", &TransferContext::default()).unwrap();
        assert_eq!(publication.finish(), Err(FileSystemError::Conflict { path: "team/model".to_string() }));
        assert_eq!(hub.commits().len(), 2);
    }

    #[test]
    fn test_hugging_face_commit_publish_after_clone_writes() {
        let hub = TestRepository::new();
        let root = FileSystemPath::new(Arc::new(hub.filesystem()), "");
        let publication = root.publication().unwrap();
        let original = publication.directory().join("README.md");
        root.join("README.md").write(b"updated").unwrap();

        // A publication reads and updates the same revision, even if a clone has advanced the branch.
        assert_eq!(original.read(), Ok(b"---".to_vec()));
        original.write(b"replacement").unwrap();
        assert_eq!(publication.finish(), Err(FileSystemError::Conflict { path: "team/model".to_string() }));
        assert_eq!(root.join("README.md").read(), Ok(b"updated".to_vec()));
        assert_eq!(hub.take_commit_requests().len(), 1);
    }

    #[test]
    fn test_hugging_face_commit_publish_retries() {
        // Send the request again only if the first one has not created the commit.
        let hub = TestRepository::new();
        let filesystem = hub.filesystem();
        let publish = |contents: &[u8]| {
            let publication = FileSystemPath::new(Arc::new(filesystem.clone()), "").publication().unwrap();
            publication.directory().join("a.txt").write(contents).unwrap();
            publication.directory().join("a.bin").write(contents).unwrap();
            if publication.directory().join("README.md").exists().unwrap() {
                publication.directory().join("README.md").remove().unwrap();
            }
            publication.finish()
        };
        hub.respond([TestResponse::Status("503 Service Unavailable"), TestResponse::Lost]);
        assert_eq!(publish(b"first"), Ok(()));
        assert_eq!(hub.take_commit_requests().len(), 2);
        assert_eq!(hub.commits().len(), 2);
        assert_eq!(filesystem.commit(), Ok(hub.commit(1)));

        // Another process can create a commit in the meantime.
        hub.respond([TestResponse::Overtaken]);
        let conflict = FileSystemError::Conflict { path: "team/model".to_string() };
        assert_eq!(publish(b"second"), Err(conflict));
        assert_eq!(hub.take_commit_requests().len(), 1);
        assert_eq!(hub.commits().len(), 3);
    }

    #[test]
    fn test_hugging_face_commit_publish_failure() {
        // The Hub rejects the commit for another reason or never answers.
        let hub = TestRepository::new();
        let filesystem = hub.filesystem();
        let write = || filesystem.write(Path::new("a.txt"), b"a", &TransferContext::default());
        let error = |status: &str| {
            let message = format!("the server returned the status {status}");
            Err(FileSystemError::Io { path: "team/model".to_string(), message })
        };
        hub.respond([TestResponse::Status("400 Bad Request")]);
        assert_eq!(write(), error("400 Bad Request"));
        assert_eq!(hub.take_commit_requests().len(), 1);
        hub.respond([const { TestResponse::Status("502 Bad Gateway") }; 5]);
        assert_eq!(write(), error("502 Bad Gateway"));
        assert_eq!(hub.take_commit_requests().len(), 5);

        // The next attempt starts from the same commit.
        assert_eq!(write(), Ok(()));
        assert_eq!(hub.commits().len(), 2);
    }

    #[test]
    fn test_hugging_face_commit_publish_canceled() {
        let hub = TestRepository::new();
        let context = TransferContext::default();
        let root = FileSystemPath::new(Arc::new(hub.filesystem()), "").with_context(&context);
        let publication = root.publication().unwrap();
        publication.directory().join("a.txt").write(b"a").unwrap();
        assert!(context.cancel());
        assert_eq!(publication.finish(), Err(FileSystemError::Canceled));
        assert_eq!(hub.commits().len(), 1);
    }

    #[test]
    fn test_hugging_face_commit_upload_pending() {
        let hub = TestServer::new(|request| match request.target.as_str() {
            path if path.contains("/revision/") => response("200 OK", &[], br#"{"sha":"original"}"#),
            path if path.contains("/tree/") => response("200 OK", &[], b"[]"),
            path if path.contains("/preupload/") => response("200 OK", &[], br#"{"files":[]}"#),
            _ => response("400 Bad Request", &[], b""),
        });
        let filesystem = HuggingFaceFileSystem::model("team/model").unwrap().with_endpoint(&hub.address).unwrap();
        let publication = filesystem.begin_commit("Upload the model").unwrap();
        publication.directory().join("a.bin").write(b"a").unwrap();

        // An incomplete response leaves the commit without an upload decision for a.bin.
        assert_eq!(
            publication.finish(),
            Err(FileSystemError::Io {
                path: "team/model".to_string(),
                message: "the Hub did not specify how to upload all pending files".to_string(),
            }),
        );
        assert!(hub.take_targets().iter().all(|target| !target.contains("/commit/")));
    }

    #[test]
    fn test_hugging_face_commit_upload_failure() {
        // The content store has some of the data, but the Hub never receives a request for the commit.
        let hub = TestRepository::with_store(|request| match request.target.as_str() {
            "/v1/shards" => response("400 Bad Request", &[], b""),
            target if target.starts_with("/v1/xorbs/") => response("200 OK", &[], br#"{"was_inserted":true}"#),
            _ => response("404 Not Found", &[], b""),
        });
        let filesystem = hub.filesystem().with_token("secret").unwrap();
        let error = filesystem.write(Path::new("a.bin"), b"0123", &TransferContext::default()).unwrap_err();
        assert!(error.to_string().contains("cannot upload files to the content store"), "{error}");
        assert!(!format!("{error:?}").contains("secret") && !format!("{error:?}").contains("temporary"), "{error}");
        assert_eq!(hub.take_commit_requests().len(), 0);
        assert_eq!(filesystem.commit(), Ok(hub.commit(0)));
    }

    #[test]
    fn test_hugging_face_commit_upload_token() {
        let hub = TestRepository::new();
        let filesystem = hub.filesystem().with_token("secret").unwrap();
        assert_eq!(filesystem.write(Path::new("a.bin"), b"0123", &TransferContext::default()), Ok(()));
        let requests = hub.hub.take_requests();
        assert!(requests.iter().all(|request| request.token.as_deref() == Some("Bearer secret")));
        let requests = hub.store.take_requests();
        assert!(requests.len() >= 2);
        assert!(requests.iter().all(|request| request.token.as_deref() == Some("Bearer temporary")));
        assert!(requests.iter().all(|request| !request.body.windows(6).any(|bytes| bytes == b"secret")));
    }

    #[test]
    fn test_hugging_face_file_writer() {
        // This file does not fit into the buffer, so its upload starts before the commit.
        let hub = TestRepository::new();
        let root = FileSystemPath::new(Arc::new(hub.filesystem()), "");
        let contents = (0..MAXIMUM_BUFFER_SIZE as u32 / 4 + 5).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let publication = root.publication().unwrap();
        let path = publication.directory().join("large.txt");
        let mut writer = path.writer().unwrap();
        contents.chunks(5 << 20).for_each(|bytes| writer.write_all(bytes).unwrap());
        writer.finish().unwrap();
        assert_eq!(path.size(), Ok(contents.len() as u64));
        assert_eq!(
            path.read_range(0..1),
            Err(FileSystemError::Unsupported {
                path: "large.txt".to_string(),
                message: "a large file cannot be read before its commit".to_string(),
            }),
        );

        // An unfinished writer does not prevent the commit.
        let mut writer = publication.directory().join("unfinished.txt").writer().unwrap();
        writer.write_all(&contents).unwrap();
        // Abort only this file and let the earlier upload finish.
        drop(writer);
        assert_eq!(publication.finish(), Ok(()));
        let (stored, digest) = hub.commits()[1]["large.txt"].clone();
        assert_eq!(stored.len(), contents.len());
        assert_eq!(digest, Some(hex::encode(Sha256::digest(&contents))));
        assert!(!hub.commits()[1].contains_key("unfinished.txt"));
    }

    #[test]
    fn test_hugging_face_file_writer_directory() {
        let hub = TestRepository::new();
        let publication = FileSystemPath::new(Arc::new(hub.filesystem()), "").publication().unwrap();
        let error = |path: &str, message: &str| {
            Err(FileSystemError::Io { path: path.to_string(), message: message.to_string() })
        };
        let directory = publication.directory();
        assert_eq!(directory.join("data").write(b""), error("data", "a directory with this name exists"));
        assert_eq!(directory.write(b""), error("", "a directory with this name exists"));
        let path = directory.join("data/a.txt/b.txt");
        assert_eq!(path.write(b""), error("data/a.txt/b.txt", "the parent is not a directory"));
        assert_eq!(directory.join("missing").remove(), error("missing", "no such file or directory"));

        let writer = directory.join("new/file").writer().unwrap();
        directory.join("new").write(b"").unwrap();
        assert_eq!(writer.finish(), error("new/file", "the parent is not a directory"));
    }

    #[test]
    fn test_next_page() {
        let mut headers = HeaderMap::new();
        assert_eq!(next_page(&headers), None);
        headers.insert(
            LINK,
            HeaderValue::from_static("<https://a/first>; rel=\"first\", <https://a/b?c=1>; rel=\"next\""),
        );
        assert_eq!(next_page(&headers), Some("https://a/b?c=1"));
        headers.insert(LINK, HeaderValue::from_static("<https://a/first>; rel=\"first\""));
        assert_eq!(next_page(&headers), None);
    }

    #[test]
    fn test_retry_delay() {
        let mut headers = HeaderMap::new();
        assert_eq!(retry_delay(&headers), Duration::ZERO);
        headers.insert("ratelimit", HeaderValue::from_static("\"api\";r=0;t=55"));
        assert_eq!(retry_delay(&headers), Duration::from_secs(55));
        headers.insert(RETRY_AFTER, HeaderValue::from_static("3"));
        assert_eq!(retry_delay(&headers), Duration::from_secs(3));
        headers.insert(RETRY_AFTER, HeaderValue::from_static("Wed, 21 Oct 2026 07:28:00 GMT"));
        assert_eq!(retry_delay(&headers), Duration::ZERO);
    }
}
