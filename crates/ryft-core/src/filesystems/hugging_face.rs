//! Use [`HuggingFaceFileSystem`] to read the files of a model or dataset repository on the
//! [Hugging Face Hub](https://huggingface.co) without downloading the repository first. Enable the `hugging-face`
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
//! commit, so a file never changes while you read it, even if someone updates the branch. Clones share this result.
//! Create another file system to see the updated branch.
//!
//! [`HuggingFaceFileSystem::commit`] returns the commit. Record it if you want to read the same files again later.
//!
//! The file system is read-only. Every function that would change a file returns [`FileSystemError::Unsupported`].
//!
//! # Access Tokens
//!
//! Private and gated repositories need an [access token](https://huggingface.co/docs/hub/security-tokens),
//! and the Hub allows more requests with one. Pass it to [`HuggingFaceFileSystem::with_token`], or let
//! [`HuggingFaceFileSystem::with_token_from_environment`] read it from `HF_TOKEN`. The file system never looks for a
//! token by itself. It does not include the token in errors or debug output, and it only sends the token to the Hub.
//! The Hub redirects most downloads to other hosts, which receive a signed address instead.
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
use std::env;
use std::error::Error;
use std::fmt::{Debug, Formatter};
use std::iter;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::{TryStreamExt, stream};
use lru::LruCache;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue, LINK, RANGE, RETRY_AFTER};
use reqwest::{Client, Error as ClientError, Response, StatusCode, Url};
use serde::Deserialize;
use serde::de::{DeserializeOwned, IgnoredAny};
use serde_json::Value;
use tokio::time::sleep;

use crate::filesystems::runtimes::BlockingRuntime;
use crate::filesystems::transfers::TransferContext;
use crate::filesystems::{
    DirectoryEntry, FileSystem, FileSystemError, FileWriter, ListingMode, StorageLocation, buffer_range, child_names,
    read_buffer, read_ranges, validate_range, validate_read_length,
};

/// Address of the Hub.
const ENDPOINT: &str = "https://huggingface.co";

/// Branch on which the Hub stores the Parquet conversion of a dataset.
const CONVERSION_REVISION: &str = "refs/convert/parquet";

/// Number of file addresses to remember. Each one takes about 1 KiB.
const ADDRESS_CACHE_SIZE: NonZeroUsize = NonZeroUsize::new(16 << 10).unwrap();

/// Largest number of bytes to request at once.
const PART_SIZE: usize = 16 << 20;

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

/// Reads the files of one repository on the Hugging Face Hub at one commit. Clones share their connections and the list
/// of files. See the [module documentation](self) for revisions, access tokens and requests.
#[derive(Clone)]
pub struct HuggingFaceFileSystem {
    /// Client for all requests.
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

    /// Maximum number of simultaneous range reads per batch.
    concurrency: usize,

    /// Total size of the gaps a path can include in a single gather.
    maximum_extra_read_bytes: usize,

    /// Largest number of bytes to request at once.
    part_size: usize,

    /// Delay before the second attempt of a request.
    retry_delay: Duration,

    /// Contents of the repository after the first operation. The lock is held while loading them, so that concurrent
    /// operations wait instead of listing the repository again.
    snapshot: Arc<Mutex<Option<Arc<Snapshot>>>>,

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

    /// Creates a file system for the repository `name` of the given `kind`.
    fn new(kind: &'static str, name: String) -> Result<Self, FileSystemError> {
        let client = Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(READ_TIMEOUT)
            .referer(false)
            .build()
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
            concurrency: 8,
            maximum_extra_read_bytes: 0,
            part_size: PART_SIZE,
            retry_delay: RETRY_DELAY,
            snapshot: Arc::default(),
            runtime,
        })
    }

    /// Reads the files at `revision`, which can be a branch, a tag or the full hash of a commit. The default is `main`.
    pub fn with_revision<R: Into<String>>(mut self, revision: R) -> Self {
        self.revision = revision.into();
        self.snapshot = Arc::default();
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
        self.snapshot = Arc::default();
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
        self.snapshot = Arc::default();
        Ok(self)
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
        Ok(self.snapshot()?.commit.clone())
    }

    /// Returns the paths of all files in the repository, sorted by their bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if the repository or the revision does not exist or cannot be accessed.
    pub fn files(&self) -> Result<Vec<String>, FileSystemError> {
        Ok(self.snapshot()?.files.keys().cloned().collect())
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

        let (headers, _) = self.runtime.block_on(self.get::<IgnoredAny>(&viewer))?;
        let converted = headers.get("x-revision").and_then(|revision| revision.to_str().ok()).unwrap_or("unknown");
        if converted != commit {
            return Err(FileSystemError::Unsupported {
                path: self.name.clone(),
                message: format!("the Hub converted the commit {converted} to Parquet but not {commit}"),
            });
        }

        Ok(self.clone().with_revision(CONVERSION_REVISION))
    }

    /// Returns the contents of the repository. The first call requests them from the Hub.
    fn snapshot(&self) -> Result<Arc<Snapshot>, FileSystemError> {
        let mut snapshot = self.snapshot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(snapshot) = &*snapshot {
            return Ok(Arc::clone(snapshot));
        }

        let loaded = Arc::new(self.runtime.block_on(self.load_snapshot())?);
        *snapshot = Some(Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Requests the commit of the revision, the metadata of the card and the list of files from the Hub.
    async fn load_snapshot(&self) -> Result<Snapshot, FileSystemError> {
        /// Response to a request for a revision.
        #[derive(Deserialize)]
        struct Revision {
            /// Hash of the commit.
            sha: String,

            /// Metadata of the card.
            #[serde(rename = "cardData")]
            card: Option<Value>,
        }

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
        }

        let mut url = self.address(["api", self.kind], ["revision", &self.revision]);
        url.query_pairs_mut().append_pair("expand[]", "sha").append_pair("expand[]", "cardData");
        let (_, Revision { sha: commit, card }) = self.get::<Revision>(&url).await?;

        let mut files = BTreeMap::new();
        let mut url = self.address(["api", self.kind], ["tree", &commit]);
        url.query_pairs_mut().append_pair("recursive", "true");
        loop {
            let (headers, entries) = self.get::<Vec<Entry>>(&url).await?;
            let entries = entries.into_iter().filter(|entry| entry.kind == "file");
            files.extend(entries.map(|entry| (entry.path, entry.size)));
            match next_page(&headers) {
                Some(next) => url = url.join(next).map_err(|error| self.error(error))?,
                None => break,
            }
        }

        Ok(Snapshot { commit, card, files, addresses: Mutex::new(LruCache::new(ADDRESS_CACHE_SIZE)) })
    }

    /// Returns the file at `path`.
    fn file(&self, path: &Path) -> Result<RemoteFile, FileSystemError> {
        let name = child_names(path)?.join("/");
        let snapshot = self.snapshot()?;
        match snapshot.files.get(&name) {
            Some(&size) => Ok(RemoteFile { snapshot, name, size }),
            None => Err(io_error(path, "no such file")),
        }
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
            self.send(&label, &address, Some(range)).await.map_err(|error| {
                // The address has probably expired. Request a new one immediately.
                file.snapshot.addresses.lock().unwrap().pop(&file.name);
                RequestError { delay: Some(error.delay.unwrap_or_default()), ..error }
            })?
        } else {
            let prefix = (self.kind != "models").then_some(self.kind);
            let suffix = ["resolve", &file.snapshot.commit].into_iter().chain(file.name.split('/'));
            let response = self.send(&label, &self.address(prefix, suffix), Some(range)).await?;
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

    /// Requests the JSON value at `url`, along with the headers of the response. Repeats the request after temporary
    /// failures.
    async fn get<T: DeserializeOwned>(&self, url: &Url) -> Result<(HeaderMap, T), FileSystemError> {
        let request = async || {
            let response = self.send(&self.name, url, None).await?;
            let headers = response.headers().clone();
            let bytes = response.bytes().await.map_err(|error| self.connection_error(&self.name, error))?;
            let value = serde_json::from_slice(&bytes).map_err(|error| self.error(error))?;
            Ok((headers, value))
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

    /// Sends one request for a `range` of the resource at `url`, or for all of it. Follows redirects. The client drops
    /// the access token if one leads to another host. Errors refer to the resource as `path`.
    async fn send(&self, path: &str, url: &Url, range: Option<Range<u64>>) -> Result<Response, RequestError> {
        let mut request = self.client.get(url.clone());
        if let Some(token) = &self.token
            && (url.origin() == self.endpoint.origin() || url.origin() == self.viewer().origin())
        {
            request = request.header(AUTHORIZATION, token.clone());
        }
        if let Some(range) = range {
            request = request.header(RANGE, format!("bytes={}-{}", range.start, range.end - 1));
        }

        let response = request.send().await.map_err(|error| self.connection_error(path, error))?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }

        let mut message = format!("the server returned the status {status}");
        if let Some(reason) = response.headers().get("x-error-message").and_then(|reason| reason.to_str().ok()) {
            message.push_str(&format!(" ({reason})"));
        }
        if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
            message.push_str(". The repository does not exist or requires an access token with permission to read it");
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
        Err(RequestError { source: FileSystemError::Io { path: path.to_string(), message }, delay })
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
    fn address<'s>(
        &'s self,
        prefix: impl IntoIterator<Item = &'s str>,
        suffix: impl IntoIterator<Item = &'s str>,
    ) -> Url {
        let mut url = self.endpoint.clone();
        let mut segments = url.path_segments_mut().unwrap();
        segments.pop_if_empty().extend(prefix).extend(self.name.split('/')).extend(suffix);
        drop(segments);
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
        RequestError { source, delay: Some(self.retry_delay) }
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
            .field("concurrency", &self.concurrency)
            .field("maximum_extra_read_bytes", &self.maximum_extra_read_bytes)
            .finish()
    }
}

impl FileSystem for HuggingFaceFileSystem {
    fn supports_atomic_renames(&self) -> bool {
        false
    }

    fn maximum_extra_read_bytes(&self) -> usize {
        self.maximum_extra_read_bytes
    }

    fn storage_location(&self, path: &Path) -> Result<StorageLocation, FileSystemError> {
        let mut location = [self.kind, &self.name, &self.commit()?].iter().collect::<PathBuf>();
        location.extend(child_names(path)?);
        Ok(StorageLocation::new(Arc::new(self.clone()), location).with_storage_id(self.endpoint.as_str()))
    }

    fn exists(&self, path: &Path) -> Result<bool, FileSystemError> {
        let name = child_names(path)?.join("/");
        let snapshot = self.snapshot()?;
        Ok(snapshot.files.contains_key(&name) || snapshot.is_directory(&name))
    }

    fn is_directory(&self, path: &Path) -> Result<bool, FileSystemError> {
        let name = child_names(path)?.join("/");
        Ok(self.snapshot()?.is_directory(&name))
    }

    fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, FileSystemError> {
        let name = child_names(path)?.join("/");
        let snapshot = self.snapshot()?;
        if mode == ListingMode::Strict && !snapshot.is_directory(&name) {
            return Err(io_error(path, "no such directory"));
        }

        // Git does not allow a file and a directory with the same name, so the children of each name are identical.
        let mut children = snapshot
            .descendants(&name)
            .map(|(path, size)| match path.split_once('/') {
                Some((directory, _)) => DirectoryEntry::new(directory, None),
                None => DirectoryEntry::new(path, Some(size)),
            })
            .collect::<Vec<_>>();
        children.sort_by(|left, right| left.name().cmp(right.name()));
        children.dedup();
        Ok(children)
    }

    fn create_directory(&self, path: &Path) -> Result<(), FileSystemError> {
        Err(read_only_error(path))
    }

    fn remove(&self, path: &Path) -> Result<(), FileSystemError> {
        Err(read_only_error(path))
    }

    fn rename(&self, from: &Path, to: &Path) -> Result<(), FileSystemError> {
        let _ = to;
        Err(read_only_error(from))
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
        let file = self.file(path)?;
        let ranges = read_ranges(path, ranges, buffer).map(|range| {
            let (range, bytes) = range?;
            if range.end > file.size {
                let message = format!("byte range {:?} exceeds the file size of {} bytes", range, file.size);
                return Err(io_error(path, message));
            }

            let offsets = (range.start..).step_by(self.part_size);
            Ok(stream::iter(offsets.zip(bytes.chunks_mut(self.part_size)).map(Ok)))
        });
        let requests =
            stream::iter(ranges).try_flatten().try_for_each_concurrent(self.concurrency, |(offset, bytes)| {
                self.read_into(path, &file, offset, bytes, context)
            });
        self.runtime.block_on(requests)
    }

    fn size(&self, path: &Path) -> Result<u64, FileSystemError> {
        Ok(self.file(path)?.size)
    }

    fn write(&self, path: &Path, bytes: &[u8], context: &TransferContext) -> Result<(), FileSystemError> {
        let _ = (bytes, context);
        Err(read_only_error(path))
    }

    fn writer(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn FileWriter>, FileSystemError> {
        let _ = context;
        Err(read_only_error(path))
    }
}

/// Contents of a repository at one commit.
struct Snapshot {
    /// Hash of the commit.
    commit: String,

    /// Metadata of the model or dataset card, if any.
    card: Option<Value>,

    /// Size of each file by its path within the repository.
    files: BTreeMap<String, u64>,

    /// Addresses of the files that were read last. Reading from them does not need a redirect. They are often signed
    /// and expire after some time, so they must not appear in errors or debug output.
    addresses: Mutex<LruCache<String, Url>>,
}

impl Snapshot {
    /// Returns whether `name` is the root or a directory.
    fn is_directory(&self, name: &str) -> bool {
        name.is_empty() || self.descendants(name).next().is_some()
    }

    /// Returns the path of each file in the directory `name`, relative to that directory, along with its size.
    fn descendants(&self, name: &str) -> impl Iterator<Item = (&str, u64)> {
        let prefix = if name.is_empty() { String::new() } else { format!("{name}/") };
        self.files
            .range(prefix.clone()..)
            .map_while(move |(path, size)| Some((path.strip_prefix(&prefix)?, *size)))
    }
}

/// File in a [`Snapshot`].
struct RemoteFile {
    /// Snapshot that contains the file.
    snapshot: Arc<Snapshot>,

    /// Path within the repository.
    name: String,

    /// Size in bytes.
    size: u64,
}

/// A failed attempt to complete a request.
struct RequestError {
    /// Failure to report if there is no other attempt.
    source: FileSystemError,

    /// Shortest delay before another attempt, or [`None`] if it would fail as well.
    delay: Option<Duration>,
}

impl From<FileSystemError> for RequestError {
    fn from(source: FileSystemError) -> Self {
        Self { source, delay: None }
    }
}

/// Attaches `path` to a failure as [`FileSystemError::Io`].
fn io_error<M: ToString>(path: &Path, message: M) -> FileSystemError {
    FileSystemError::Io { path: path.display().to_string(), message: message.to_string() }
}

/// Returns the error for an attempt to change `path`.
fn read_only_error(path: &Path) -> FileSystemError {
    FileSystemError::Unsupported {
        path: path.display().to_string(),
        message: "files on the Hugging Face Hub are read-only".to_string(),
    }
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
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use pretty_assertions::assert_eq;
    use serde_json::json;
    use tokio::runtime::Builder;

    use crate::filesystems::FileSystemPath;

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
    }

    /// HTTP server on a port that the operating system chose. It runs until the test process ends.
    struct TestServer {
        /// Address of the server.
        address: String,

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
            thread::spawn(move || {
                for stream in listener.incoming() {
                    let (handler, log) = (Arc::clone(&handler), Arc::clone(&log));
                    thread::spawn(move || {
                        let mut stream = stream.unwrap();
                        let lines = BufReader::new(&stream).lines().map_while(Result::ok);
                        let lines = lines.take_while(|line| !line.is_empty()).collect::<Vec<_>>();
                        let Some(target) = lines.first().and_then(|line| line.split(' ').nth(1)) else { return };
                        let header = |name| lines.iter().find_map(|line| line.strip_prefix(name)).map(str::to_string);
                        let range = header("range: bytes=").map(|range| {
                            let (first, last) = range.split_once('-').unwrap();
                            (first.parse().unwrap(), last.parse().unwrap())
                        });
                        let request =
                            TestRequest { target: target.to_string(), range, token: header("authorization: ") };
                        log.lock().unwrap().push(request.clone());
                        stream.write_all(&handler(&request)).unwrap();
                    });
                }
            });
            Self { address, requests }
        }

        /// Returns the requests since the last call.
        fn take_requests(&self) -> Vec<TestRequest> {
            std::mem::take(&mut *self.requests.lock().unwrap())
        }

        /// Returns the paths and queries of the requests since the last call.
        fn take_targets(&self) -> Vec<String> {
            self.take_requests().into_iter().map(|request| request.target).collect()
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
                let mut entries = vec![json!({ "type": "directory", "path": format!("directory-{page}"), "size": 0 })];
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
             name: \"openai/gpt-oss-20b\", revision: \"main\", token: None, concurrency: 8, \
             maximum_extra_read_bytes: 0 }",
        );
        assert_eq!(
            filesystem.address(["api", filesystem.kind], ["revision", "main"]).as_str(),
            "https://huggingface.co/api/models/openai/gpt-oss-20b/revision/main",
        );
        assert_eq!(filesystem.viewer().as_str(), "https://datasets-server.huggingface.co/");
    }

    #[test]
    fn test_hugging_face_file_system_with_revision() {
        let (filesystem, hub, _) = test_hub(download);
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
                          access token with permission to read it"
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
    fn test_hugging_face_file_system_with_concurrency() {
        let filesystem = HuggingFaceFileSystem::dataset("team/data").unwrap();
        assert_eq!(filesystem.clone().with_concurrency(4).concurrency, 4);
        assert_eq!(filesystem.with_concurrency(0).concurrency, 1);
    }

    #[test]
    fn test_hugging_face_file_system_with_maximum_extra_read_bytes() {
        let (filesystem, _, downloads) = test_hub(download);
        let path = FileSystemPath::new(Arc::new(filesystem.with_maximum_extra_read_bytes(2)), "data/a b%.jsonl");
        let mut bytes = [0; 4];
        assert_eq!(path.read_ranges_into(&mut [0..2, 4..6].into_iter(), &mut bytes), Ok(()));
        assert_eq!(&bytes, b"0145");
        assert_eq!(downloads.take_requests().iter().map(|request| request.range).collect::<Vec<_>>(), [Some((0, 5))]);
    }

    #[test]
    fn test_hugging_face_file_system_commit() {
        let (filesystem, hub, _) = test_hub(download);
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
    fn test_hugging_face_file_system_files() {
        let (filesystem, _, _) = test_hub(download);
        assert_eq!(filesystem.files(), Ok(FILES.map(|(path, _)| path.to_string()).to_vec()));
    }

    #[test]
    fn test_hugging_face_file_system_card() {
        /// Metadata with one of the available fields.
        #[derive(Debug, PartialEq, Deserialize)]
        struct Card {
            /// License of the repository.
            license: String,
        }

        let (filesystem, _, _) = test_hub(download);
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
        };
        assert_eq!(conversion("original").unwrap().commit(), Ok("converted".to_string()));
        assert_eq!(
            conversion("other").unwrap_err(),
            FileSystemError::Unsupported {
                path: "team/data".to_string(),
                message: "the Hub converted the commit other to Parquet but not original".to_string(),
            },
        );
    }

    #[test]
    fn test_hugging_face_file_system_storage_location() {
        let (filesystem, hub, _) = test_hub(download);
        let other = HuggingFaceFileSystem::dataset("team/data").unwrap().with_endpoint(&hub.address).unwrap();
        let root = filesystem.storage_location(Path::new("")).unwrap();
        assert!(root.is_ancestor_of(&other.storage_location(Path::new("/data")).unwrap()));

        let elsewhere = other.with_endpoint(&hub.address.replace("127.0.0.1", "localhost")).unwrap();
        assert!(!root.contains(&elsewhere.storage_location(Path::new("data")).unwrap()));
    }

    #[test]
    fn test_hugging_face_file_system_exists() {
        let (filesystem, _, _) = test_hub(download);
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
        let (filesystem, _, _) = test_hub(download);
        assert_eq!(filesystem.is_directory(Path::new("")), Ok(true));
        assert_eq!(filesystem.is_directory(Path::new("data")), Ok(true));
        assert_eq!(filesystem.is_directory(Path::new("README.md")), Ok(false));
        assert_eq!(filesystem.is_directory(Path::new("missing")), Ok(false));
    }

    #[test]
    fn test_hugging_face_file_system_list() {
        let (filesystem, _, _) = test_hub(download);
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
    fn test_hugging_face_file_system_write() {
        // None of these functions sends a request.
        let filesystem = HuggingFaceFileSystem::dataset("team/data").unwrap();
        assert!(!filesystem.supports_atomic_renames());
        let path = FileSystemPath::new(Arc::new(filesystem), "file");
        let error = FileSystemError::Unsupported {
            path: "file".to_string(),
            message: "files on the Hugging Face Hub are read-only".to_string(),
        };
        assert_eq!(path.write(b"data"), Err(error.clone()));
        assert_eq!(path.writer().map(drop), Err(error.clone()));
        assert_eq!(path.create_directory(), Err(error.clone()));
        assert_eq!(path.remove(), Err(error.clone()));
        assert_eq!(path.rename(&path.join("other")), Err(error));
        assert!(matches!(path.compare_and_swap(None, b""), Err(FileSystemError::Unsupported { .. })));
        assert!(matches!(path.shared_writer().map(drop), Err(FileSystemError::Unsupported { .. })));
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
        let (filesystem, _, _) = test_hub(download);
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
        let (filesystem, _, downloads) = test_hub(|request| match request.target.as_str() {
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
        let (mut filesystem, hub, _) = test_hub(move |request| match attempt.fetch_add(1, Ordering::Relaxed) {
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
        let (filesystem, _, _) = test_hub({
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
        let (mut filesystem, _, downloads) = test_hub(download);
        filesystem.part_size = 4;
        let path = FileSystemPath::new(Arc::new(filesystem), "data/a b%.jsonl");
        assert_eq!(path.read_range(1..10), Ok(b"123456789".to_vec()));
        let mut ranges = downloads.take_requests().iter().map(|request| request.range).collect::<Vec<_>>();
        ranges.sort();
        assert_eq!(ranges, [Some((1, 4)), Some((5, 8)), Some((9, 9))]);
    }

    #[test]
    fn test_hugging_face_file_system_read_ranges_into() {
        let (filesystem, _, downloads) = test_hub(download);
        let path = FileSystemPath::new(Arc::new(filesystem.with_concurrency(2)), "data/a b%.jsonl");
        let mut bytes = [0; 7];
        assert_eq!(path.read_ranges_into(&mut [8..10, 0..2, 2..3, 5..7].into_iter(), &mut bytes), Ok(()));
        assert_eq!(&bytes, b"8901256");
        let mut ranges = downloads.take_requests().iter().map(|request| request.range).collect::<Vec<_>>();
        ranges.sort();
        assert_eq!(ranges, [Some((0, 2)), Some((5, 6)), Some((8, 9))]);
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
