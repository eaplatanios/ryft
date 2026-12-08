use std::time::Duration;

use thiserror::Error;

/// Failure reported by a [`CompilationArtifactExchange`] implementation.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CompilationArtifactExchangeError {
    #[error("compilation artifact exchange timed out")]
    TimedOut,

    #[error("compilation artifact exchange is incompatible: {message}")]
    Incompatible { message: String },

    #[error("compilation artifact exchange failed: {message}")]
    Failed { message: String },

    #[error("compilation artifact exchange leader failed: {message}")]
    LeaderFailed { message: String },
}

impl CompilationArtifactExchangeError {
    /// Returns whether the exchange may succeed when it is repeated for the same key. A timeout and a transport failure
    /// are transient. An incompatibility, which includes a published record that this process cannot use, and a
    /// terminal failure that the leader published are not, because the record for a key never changes once it is
    /// published.
    #[inline]
    pub fn is_transient(&self) -> bool {
        matches!(self, Self::TimedOut | Self::Failed { .. })
    }
}

/// Error returned by a compilation whose [`CompilationArtifactExchangePolicy`] requires sharing when the exchange did
/// not supply or accept the artifact. It travels through [`ProgramError::Custom`](crate::ProgramError::Custom), so
/// that callers can recover it using [`ProgramError::downcast_custom`](crate::ProgramError::downcast_custom) and
/// decide whether to repeat the compilation.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
#[error("compilation artifact exchange requirement was not satisfied: {message}")]
pub struct CompilationArtifactExchangeRequirementError {
    /// Description of the requirement that was not satisfied.
    pub message: String,

    /// Whether repeating the compilation may satisfy the requirement, which is the case for timeouts and transport
    /// failures and not for incompatibilities, terminal leader failures, or domains that cannot share artifacts.
    pub is_transient: bool,
}

/// Exchanges serialized compiled programs between processes participating in a distributed job. Core treats keys and
/// artifacts as opaque bytes. Backends must encode the complete compilation identity in keys, using identical bytes
/// for matching compilations across processes. They must serialize every piece of invocation metadata and reject
/// artifacts that are incompatible with the local runtime. For each compilation, one process is the
/// [`artifact_exchange_leader`](crate::CompilationCacheDomain::artifact_exchange_leader) that compiles and publishes,
/// and every other process that compiles the same program is a follower that receives. Processes that do not take part
/// in a compilation never call this exchange for it.
pub trait CompilationArtifactExchange: Send + Sync {
    /// Returns the zero-based index of this process.
    fn process_index(&self) -> usize;

    /// Returns the number of processes participating in the exchange.
    fn process_count(&self) -> usize;

    /// Validates this process's compatibility with `leader`, the index of the leader process for `key`, before the
    /// leader compiles the program or a follower waits for its artifact. Every process that calls this function for
    /// `key` passes the same `leader`, and this process is that leader exactly when `leader` is its own index.
    /// Followers may wait up to `timeout` for the leader's compatibility announcement, and a zero `timeout` looks it up
    /// without waiting. A process calls this function only for compilations that miss its in-memory cache. Processes
    /// may therefore call it for different keys and in different orders, skip a key that another process compiles, or
    /// call it again for a key whose program they evicted. Implementations must address each round by `key` rather than
    /// by call order, and the leader must not wait for followers. Implementations should compare `key`, the process
    /// count, and any launch or backend compatibility identity that the transport owns. The default validates only the
    /// local process coordinates and the leader index so that simple transports remain usable.
    fn validate_compatibility(
        &self,
        key: &[u8],
        leader: usize,
        timeout: Duration,
    ) -> Result<(), CompilationArtifactExchangeError> {
        let _ = key;
        let _ = timeout;
        if self.process_count() == 0 {
            return Err(CompilationArtifactExchangeError::Incompatible {
                message: "exchange process count must be greater than zero".to_string(),
            });
        }

        if self.process_index() >= self.process_count() {
            return Err(CompilationArtifactExchangeError::Incompatible {
                message: "exchange process index is outside the configured process count".to_string(),
            });
        }

        if leader >= self.process_count() {
            return Err(CompilationArtifactExchangeError::Incompatible {
                message: "exchange leader index is outside the configured process count".to_string(),
            });
        }

        Ok(())
    }

    /// Publishes `artifact` for `key` so that follower processes can receive it. Publication must not wait for
    /// followers to receive the artifact, because a follower may never call [`Self::receive`] for `key`. The first
    /// record published for `key` is authoritative. A later publication for `key` keeps it, so every process that
    /// receives `key` receives the same record, including a process that published another one. Implementations judge
    /// the record that `key` already holds before the artifact that a publication offers, so a publisher and a receiver
    /// of `key` report the same outcome. The publication succeeds when the record is an artifact that this process can
    /// receive, whatever it offers. When the record is a terminal failure, which includes one that was published while
    /// this publication was in progress, it returns [`CompilationArtifactExchangeError::LeaderFailed`] as a receiver of
    /// `key` would, so that the publisher never reports an artifact that no process can receive.
    fn publish(&self, key: &[u8], artifact: &[u8]) -> Result<(), CompilationArtifactExchangeError>;

    /// Publishes a terminal leader failure for `key` so that followers do not wait until their deadline. The leader
    /// calls this function whenever it cannot publish an artifact for `key`, which includes failed compilations,
    /// compiled programs that cannot be serialized, and artifacts that [`Self::publish`] rejects with an error that is
    /// not transient. It does not call this function after a transient publication failure, because the failure could
    /// not be replaced once the artifact can be published. Transports that cannot represent terminal failures may keep
    /// the default no-op behavior, in which case followers follow their configured timeout policy.
    #[inline]
    fn publish_failure(&self, key: &[u8], message: &str) -> Result<(), CompilationArtifactExchangeError> {
        let _ = key;
        let _ = message;
        Ok(())
    }

    /// Waits up to `timeout` to receive an artifact published for `key`. `Ok(None)` means that no artifact became
    /// available before the deadline. A zero `timeout` looks `key` up without waiting, so it returns an artifact that
    /// was already published and `Ok(None)` otherwise. Transport failures are returned as
    /// [`CompilationArtifactExchangeError::Failed`]. A published record that this process cannot use (e.g., one of
    /// another protocol version or one that fails its integrity check) is returned as
    /// [`CompilationArtifactExchangeError::Incompatible`], because the record never changes and reading it again cannot
    /// succeed. A terminal failure published by the leader is returned as
    /// [`CompilationArtifactExchangeError::LeaderFailed`]. A follower calls this function only when it cannot restore
    /// the artifact from a cheaper tier, so a follower whose persistent cache already holds the artifact never receives
    /// it. Implementations must therefore not require every follower to receive each published artifact, which rules
    /// out transports that implement [`Self::publish`] and this function as a collective operation such as a broadcast
    /// in which every process must take part.
    fn receive(&self, key: &[u8], timeout: Duration) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError>;
}

/// Policy controlling the distributed exchange of compiled artifacts.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CompilationArtifactExchangePolicy {
    /// Never publish or receive compilation artifacts.
    #[default]
    Disabled,

    /// Prefer an exchanged artifact and allow local compilation when the exchange is unavailable or fails.
    /// Leaders may keep their compiled programs when serialization or publication fails.
    PreferSharing {
        /// Maximum time that followers wait for the leader.
        timeout: Duration,
    },

    /// Require a compatible exchanged artifact on followers and fail on exchange errors, including serialization
    /// or publication failures on the leader.
    RequireSharing {
        /// Maximum time that followers wait for the leader.
        timeout: Duration,
    },
}

impl CompilationArtifactExchangePolicy {
    /// Returns the follower deadline, or [`None`] when this policy disables the exchange.
    #[inline]
    pub fn timeout(self) -> Option<Duration> {
        match self {
            Self::Disabled => None,
            Self::PreferSharing { timeout } | Self::RequireSharing { timeout } => Some(timeout),
        }
    }

    /// Returns whether a process may compile locally after the exchange could not supply or publish an artifact.
    #[inline]
    pub fn permits_local_fallback(self) -> bool {
        match self {
            Self::Disabled | Self::PreferSharing { .. } => true,
            Self::RequireSharing { .. } => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// Exchange with fixed process coordinates that implements only the required functions, so tests observe the
    /// default implementations of the optional ones.
    struct TestExchange {
        process_index: usize,
        process_count: usize,
    }

    impl CompilationArtifactExchange for TestExchange {
        fn process_index(&self) -> usize {
            self.process_index
        }

        fn process_count(&self) -> usize {
            self.process_count
        }

        fn publish(&self, _key: &[u8], _artifact: &[u8]) -> Result<(), CompilationArtifactExchangeError> {
            Ok(())
        }

        fn receive(
            &self,
            _key: &[u8],
            _timeout: Duration,
        ) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError> {
            Ok(None)
        }
    }

    #[test]
    fn test_compilation_artifact_exchange_error_display() {
        for (error, message) in [
            (CompilationArtifactExchangeError::TimedOut, "compilation artifact exchange timed out"),
            (
                CompilationArtifactExchangeError::Incompatible { message: "launch identities differ".to_string() },
                "compilation artifact exchange is incompatible: launch identities differ",
            ),
            (
                CompilationArtifactExchangeError::Failed { message: "connection reset".to_string() },
                "compilation artifact exchange failed: connection reset",
            ),
            (
                CompilationArtifactExchangeError::LeaderFailed { message: "backend compilation failed".to_string() },
                "compilation artifact exchange leader failed: backend compilation failed",
            ),
        ] {
            let diagnostic: &dyn std::error::Error = &error;
            assert_eq!(diagnostic.to_string(), message);
            assert!(diagnostic.source().is_none());
        }
    }

    #[test]
    fn test_compilation_artifact_exchange_error_is_transient() {
        // Only failures that say nothing about the record for a key can go away when the exchange is repeated.
        let message = || "expected failure".to_string();
        assert!(CompilationArtifactExchangeError::TimedOut.is_transient());
        assert!(CompilationArtifactExchangeError::Failed { message: message() }.is_transient());
        assert!(!CompilationArtifactExchangeError::Incompatible { message: message() }.is_transient());
        assert!(!CompilationArtifactExchangeError::LeaderFailed { message: message() }.is_transient());
    }

    #[test]
    fn test_compilation_artifact_exchange_requirement_error_display() {
        let error = CompilationArtifactExchangeRequirementError {
            message: "timed out waiting for a compilation artifact".to_string(),
            is_transient: true,
        };
        assert_eq!(
            error.to_string(),
            "compilation artifact exchange requirement was not satisfied: timed out waiting for a compilation artifact",
        );
    }

    #[test]
    fn test_compilation_artifact_exchange_validate_compatibility() {
        // The default checks only the process coordinates and the leader index, so it accepts any key and timeout and
        // any leader among the processes, including this process and another one.
        let timeout = Duration::from_secs(1);
        let exchange = |process_index, process_count| TestExchange { process_index, process_count };
        assert_eq!(exchange(0, 1).validate_compatibility(b"", 0, Duration::ZERO), Ok(()));
        assert_eq!(exchange(1, 2).validate_compatibility(b"key", 0, timeout), Ok(()));
        assert_eq!(exchange(1, 3).validate_compatibility(b"key", 1, timeout), Ok(()));
        assert_eq!(exchange(2, 3).validate_compatibility(b"key", 1, timeout), Ok(()));

        // An empty exchange reports its process count before the index that it cannot contain.
        assert_eq!(
            exchange(0, 0).validate_compatibility(b"key", 0, timeout),
            Err(CompilationArtifactExchangeError::Incompatible {
                message: "exchange process count must be greater than zero".to_string(),
            }),
        );
        assert_eq!(
            exchange(2, 2).validate_compatibility(b"key", 0, timeout),
            Err(CompilationArtifactExchangeError::Incompatible {
                message: "exchange process index is outside the configured process count".to_string(),
            }),
        );
        assert_eq!(
            exchange(1, 2).validate_compatibility(b"key", 2, timeout),
            Err(CompilationArtifactExchangeError::Incompatible {
                message: "exchange leader index is outside the configured process count".to_string(),
            }),
        );
    }

    #[test]
    fn test_compilation_artifact_exchange_publish_failure() {
        // Transports that cannot represent terminal failures keep the default, which accepts every notification.
        let exchange = TestExchange { process_index: 0, process_count: 2 };
        assert_eq!(exchange.publish_failure(b"key", "backend compilation failed"), Ok(()));
    }

    #[test]
    fn test_compilation_artifact_exchange_policy_default() {
        assert_eq!(CompilationArtifactExchangePolicy::default(), CompilationArtifactExchangePolicy::Disabled);
    }

    #[test]
    fn test_compilation_artifact_exchange_policy_timeout() {
        let timeout = Duration::from_millis(10);
        assert_eq!(CompilationArtifactExchangePolicy::Disabled.timeout(), None);
        assert_eq!(CompilationArtifactExchangePolicy::PreferSharing { timeout }.timeout(), Some(timeout));
        assert_eq!(CompilationArtifactExchangePolicy::RequireSharing { timeout }.timeout(), Some(timeout));
    }

    #[test]
    fn test_compilation_artifact_exchange_policy_permits_local_fallback() {
        let timeout = Duration::from_millis(10);
        assert!(CompilationArtifactExchangePolicy::Disabled.permits_local_fallback());
        assert!(CompilationArtifactExchangePolicy::PreferSharing { timeout }.permits_local_fallback());
        assert!(!CompilationArtifactExchangePolicy::RequireSharing { timeout }.permits_local_fallback());
    }
}
