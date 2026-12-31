//! Bounded execution of the tools of a CUDA toolkit.
//!
//! The cuTile and native compilers run different assemblers of the same toolkit. Both give a tool a private directory,
//! a fixed environment and a deadline, and both must stop everything that the tool started before they read its output.
//! [`ProcessLimits`] provides these steps, and each compiler converts [`ProcessError`] into its own error type.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
#[cfg(unix)]
use std::process::Child;
#[cfg(any(unix, windows))]
use std::process::{Command, ExitStatus, Stdio};

use sha2::{Digest, Sha256};

#[cfg(windows)]
use process_wrap::std::{ChildWrapper, CommandWrap, JobObject};

/// Failure to inspect, run or read the output of a tool.
#[derive(Debug)]
pub(crate) enum ProcessError {
    /// A directory or a special file has the path of a tool or library.
    NotRegularFile {
        /// Path of the file.
        path: PathBuf,
    },

    /// The file cannot be opened or started.
    Unavailable {
        /// Path of the file.
        path: PathBuf,

        /// Reason that the operating system reported.
        source: io::Error,
    },

    /// The tool failed, exceeded a limit or was canceled.
    Failed {
        /// Failure as the predicate of a sentence about the tool.
        reason: String,

        /// Captured standard output.
        stdout: String,

        /// Captured standard error.
        stderr: String,
    },

    /// An output file is missing, too large or not a regular file.
    InvalidOutput {
        /// Violated expectation.
        message: String,
    },

    /// The host cannot isolate the processes that a tool starts.
    #[cfg(not(any(unix, windows)))]
    Unsupported,

    /// The file system failed.
    Io(io::Error),
}

impl From<io::Error> for ProcessError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Cancellation and deadline that all steps of one invocation share.
///
/// The limits are cooperative. A blocking system call or the cleanup of a process can delay the return of an error.
#[derive(Copy, Clone)]
pub(crate) struct ProcessLimits<'c> {
    /// Request of the caller to stop.
    cancellation: &'c AtomicBool,

    /// Time at which the invocation has failed.
    deadline: Instant,
}

impl<'c> ProcessLimits<'c> {
    /// Creates limits.
    pub(crate) fn new(cancellation: &'c AtomicBool, deadline: Instant) -> Self {
        Self { cancellation, deadline }
    }

    /// Checks cancellation and the remaining wall-clock budget before starting work or launching a tool.
    pub(crate) fn validate(self) -> Result<(), ProcessError> {
        let reason = if self.cancellation.load(Ordering::Acquire) {
            "canceled before launch"
        } else if Instant::now() >= self.deadline {
            "timed out"
        } else {
            return Ok(());
        };
        Err(ProcessError::Failed { reason: reason.into(), stdout: String::new(), stderr: String::new() })
    }

    /// Digests `path` in bounded chunks without starting any process, honoring cancellation and the deadline before
    /// every read. The identity describes the same open file.
    pub(crate) fn digest_regular_file(self, path: &Path) -> Result<(String, FileIdentity), ProcessError> {
        self.validate()?;
        let mut options = File::options();
        options.read(true);

        // A FIFO must not block the probe waiting for a writer before we can inspect the open descriptor.
        #[cfg(unix)]
        options.custom_flags(libc::O_NONBLOCK);

        let mut file =
            options.open(path).map_err(|source| ProcessError::Unavailable { path: path.to_owned(), source })?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(ProcessError::NotRegularFile { path: path.to_owned() });
        }

        let identity = FileIdentity::from_metadata(&metadata)?;
        let mut digest = Sha256::new();
        let mut buffer = vec![0; 1 << 20];

        loop {
            self.validate()?;
            match file.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => digest.update(&buffer[..count]),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error.into()),
            }
        }

        Ok((hex::encode(digest.finalize()), identity))
    }

    /// Runs `tool` and its descendants in a Unix process group or Windows job with bounded diagnostic capture. Returns
    /// the standard output and the standard error.
    ///
    /// The tool starts in `directory` with an empty environment, except that `PATH` names its own directory and
    /// temporary files go to `directory`. On Windows it also inherits `SystemRoot`.
    #[cfg(any(unix, windows))]
    pub(crate) fn run(
        self,
        tool: &Path,
        directory: &Path,
        arguments: &[&str],
        maximum_diagnostic_bytes: usize,
    ) -> Result<(String, String), ProcessError> {
        self.validate()?;
        let stdout_path = directory.join("stdout.log");
        let stderr_path = directory.join("stderr.log");
        let stdout_writer = File::create(&stdout_path)?;
        let stderr_writer = File::create(&stderr_path)?;

        // Keep both read handles across the invocation, including when the tool removes a log's directory entry.
        let stdout_reader = File::open(&stdout_path)?;
        let stderr_reader = File::open(&stderr_path)?;

        let mut command = Command::new(tool);
        command
            .args(arguments)
            .current_dir(directory)
            .env_clear()
            .env("PATH", tool.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("/")))
            .stdin(Stdio::null())
            .stdout(stdout_writer)
            .stderr(stderr_writer);

        self.validate()?;

        // On Windows, `process-wrap` assigns the suspended compiler to a job before it can spawn descendants. Its Unix
        // `try_wait` can reap the leader too early, so we use `waitid` with `WNOWAIT` to keep the group ID reserved
        // until we signal the group.
        #[cfg(unix)]
        let child = command.env("TMPDIR", directory).process_group(0).spawn();
        #[cfg(windows)]
        let child = {
            command.env("TEMP", directory).env("TMP", directory);
            if let Some(root) = std::env::var_os("SystemRoot") {
                command.env("SystemRoot", root);
            }

            CommandWrap::from(command).wrap(JobObject).spawn()
        };

        let outcome = supervise(
            child.map_err(|source| ProcessError::Unavailable { path: tool.to_owned(), source })?,
            || {
                if self.cancellation.load(Ordering::Acquire) {
                    return Ok(Some("canceled"));
                }

                let size = stdout_reader.metadata()?.len().max(stderr_reader.metadata()?.len());
                Ok((size > maximum_diagnostic_bytes as u64).then_some("exceeded the diagnostic capture limit"))
            },
            self.deadline,
            #[cfg(unix)]
            terminate_group,
        );

        let mut reasons = Vec::new();
        match outcome {
            Ok(status) if status.success() => {}
            Ok(status) => reasons.push(format!("exited with `{status}`")),
            Err(reason) => reasons.push(reason),
        }

        let read = |file: File, name: &str, reasons: &mut Vec<String>| {
            let mut bytes = Vec::new();
            let limit = maximum_diagnostic_bytes;
            if let Err(error) = file.take(limit as u64 + 1).read_to_end(&mut bytes) {
                reasons.push(format!("failed to read {name}: {error}"));
            }

            // Replacement characters can expand invalid UTF-8. Never return clipped output as a success, since the
            // version probe could then accept a truncated version number and cache it.
            let mut text = String::from_utf8_lossy(&bytes).into_owned();
            if text.len() > limit {
                let message = "exceeded the diagnostic capture limit";
                if !reasons.iter().any(|reason| reason.starts_with(message)) {
                    reasons.push(message.into());
                }
                text.truncate(text.floor_char_boundary(limit));
            }
            text
        };

        let stdout = read(stdout_reader, "stdout", &mut reasons);
        let stderr = read(stderr_reader, "stderr", &mut reasons);
        if !reasons.is_empty() {
            return Err(ProcessError::Failed { reason: reasons.join(", "), stdout, stderr });
        }

        Ok((stdout, stderr))
    }

    /// Reports that process isolation is unavailable on this host.
    #[cfg(not(any(unix, windows)))]
    pub(crate) fn run(
        self,
        tool: &Path,
        directory: &Path,
        arguments: &[&str],
        maximum_diagnostic_bytes: usize,
    ) -> Result<(String, String), ProcessError> {
        let _ = (tool, directory, arguments, maximum_diagnostic_bytes);
        Err(ProcessError::Unsupported)
    }
}

/// Host metadata sampled from the descriptor that supplied a tool's digest. Only the digest belongs to the relocatable
/// configuration key.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct FileIdentity {
    /// Device and inode distinguish a replacement that retained the same size and modification time.
    #[cfg(unix)]
    file: (u64, u64),

    /// Status change time in seconds and nanoseconds, including in-place updates.
    #[cfg(unix)]
    changed: (i64, i64),

    /// Creation time helps distinguish Windows files replaced with the same size and modification time.
    #[cfg(windows)]
    created: SystemTime,

    /// Last modification time of the file contents.
    modified: SystemTime,

    /// Size of the file in bytes.
    bytes: u64,
}

impl FileIdentity {
    /// Records identity independently of access time, which changes during normal use.
    pub(crate) fn from_metadata(metadata: &fs::Metadata) -> io::Result<Self> {
        Ok(Self {
            #[cfg(unix)]
            file: (metadata.dev(), metadata.ino()),
            #[cfg(unix)]
            changed: (metadata.ctime(), metadata.ctime_nsec()),
            #[cfg(windows)]
            created: metadata.created()?,
            modified: metadata.modified()?,
            bytes: metadata.len(),
        })
    }
}

/// Sends `SIGKILL` to the child's process group while the child still reserves its process group identifier.
#[cfg(unix)]
fn terminate_group(pid: u32) -> io::Result<()> {
    let Ok(pgid) = libc::pid_t::try_from(pid) else {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    };
    if pgid <= 1 {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    }

    // SAFETY: The owned child was spawned as its own process group leader via `process_group(0)` and `pgid > 1`.
    if unsafe { libc::kill(-pgid, libc::SIGKILL) } == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();

    // Darwin excludes zombies when counting members eligible for a group signal and reports `EPERM` when no live
    // members remain. Preserve an actual permission error on a live process group.
    #[cfg(target_os = "macos")]
    if error.raw_os_error() == Some(libc::EPERM) && wait_for_group_exit(pgid)? {
        return Ok(());
    }

    if error.raw_os_error() == Some(libc::ESRCH) { Ok(()) } else { Err(error) }
}

/// Darwin can reject the signal while the leader is exiting, before `waitid` reports its exit. Give the sole remaining
/// leader up to 5 ms to finish. The supervisor keeps it unreaped, reserving the group ID.
#[cfg(target_os = "macos")]
fn wait_for_group_exit(pgid: libc::pid_t) -> io::Result<bool> {
    let deadline = Instant::now() + Duration::from_millis(5);
    loop {
        // Check membership after observing exit so the leader cannot spawn a descendant after the last check.
        let exited = has_exited(pgid as u32)?;
        let mut members = [0 as libc::pid_t; 64];

        // SAFETY: `__error` returns this thread's `errno` slot, and `members` is a writable `pid_t` buffer of
        // `size_of_val(&members)` bytes. `libproc` maps a failed `proc_listpids` call to `0`, so clearing `errno`
        // distinguishes an empty process group from a failed `proc_listpgrppids` call.
        let (count, list_errno) = unsafe {
            *libc::__error() = 0;
            let count = libc::proc_listpgrppids(pgid, members.as_mut_ptr().cast(), size_of_val(&members) as i32);
            (count, *libc::__error())
        };

        match (list_errno, count) {
            (0, 0) => return Ok(true),
            (0, 1) if members[0] == pgid => {}
            _ => return Ok(false),
        }

        let now = Instant::now();
        if exited || now >= deadline {
            return Ok(exited);
        }

        std::thread::sleep(Duration::from_micros(100).min(deadline - now));
    }
}

/// Observes termination without reaping the child so its identifier stays reserved until the group is signaled.
#[cfg(unix)]
fn has_exited(pid: u32) -> io::Result<bool> {
    #[allow(clippy::useless_conversion)]
    let id = libc::id_t::from(pid);

    // SAFETY: A zeroed `siginfo_t` is a valid output buffer and `waitid` sets `si_signo` when a child has exited.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };

    // SAFETY: `id` identifies our child and `WNOWAIT` leaves it available to the `Child` owner for reaping.
    let result = unsafe { libc::waitid(libc::P_PID, id, &mut info, libc::WEXITED | libc::WNOHANG | libc::WNOWAIT) };
    if result == 0 { Ok(info.si_signo != 0) } else { Err(io::Error::last_os_error()) }
}

/// Supervises one Unix process group or Windows job. A child still running after the reaping grace window keeps a
/// background owner until its eventual exit.
#[cfg(any(unix, windows))]
fn supervise(
    #[cfg(unix)] mut child: Child,
    #[cfg(windows)] mut child: Box<dyn ChildWrapper>,
    mut stop: impl FnMut() -> io::Result<Option<&'static str>>,
    deadline: Instant,
    #[cfg(unix)] terminate: impl FnOnce(u32) -> io::Result<()>,
) -> Result<ExitStatus, String> {
    // Version queries often finish in less than a millisecond. Back off to the usual polling interval during longer
    // compilations, always observing the same deadline and cancellation and diagnostic limits.
    let mut interval = Duration::from_micros(100);
    let reason = loop {
        // Observe only the leader here. Waiting for the entire job would let a stray descendant keep a completed
        // invocation alive until its deadline.
        #[cfg(unix)]
        let exited = has_exited(child.id());

        #[cfg(windows)]
        let exited = child.inner_mut().try_wait().map(|status| status.is_some());
        let exited = match exited {
            Ok(exited) => exited,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => false,
            #[cfg(unix)]
            Err(error) if error.raw_os_error() == Some(libc::ECHILD) => {
                // Another process-wide reaper may have taken ownership, so never signal an unreserved numeric
                // identifier.
                return Err(format!("lost child ownership: {error}"));
            }
            Err(error) => break Some(format!("failed while observing child: {error}")),
        };

        // Check ownership before acting on a timeout. An exit first observed after the deadline is still late.
        if Instant::now() >= deadline {
            break Some("timed out".to_owned());
        }

        if exited {
            break None;
        }

        match stop() {
            Ok(Some(reason)) => break Some(reason.to_owned()),
            Err(error) => break Some(format!("failed while observing diagnostics: {error}")),
            Ok(None) => {
                std::thread::sleep(interval.min(deadline.saturating_duration_since(Instant::now())));
                interval = (interval * 2).min(Duration::from_millis(5));
            }
        }
    };

    // Terminate remaining descendants even after a normal exit, then wait for cleanup before reading the output.
    let mut reasons: Vec<_> = reason.into_iter().collect();

    #[cfg(unix)]
    if let Err(error) = terminate(child.id()) {
        reasons.push(format!("failed to send `SIGKILL` to process group: {error}"));
    }

    #[cfg(windows)]
    if let Err(error) = child.start_kill() {
        reasons.push(format!("failed to terminate compiler job: {error}"));
    }

    let reap_deadline = Instant::now() + Duration::from_millis(100);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if reasons.is_empty() => return Ok(status),
            Ok(Some(_)) => return Err(reasons.join(", ")),
            Err(error) if error.kind() != io::ErrorKind::Interrupted => {
                reasons.push(format!("failed while reaping child: {error}"));
                return Err(reasons.join(", "));
            }
            Ok(None) | Err(_) if Instant::now() < reap_deadline => {
                std::thread::sleep(
                    Duration::from_millis(5).min(reap_deadline.saturating_duration_since(Instant::now())),
                );
            }
            Ok(None) | Err(_) => {
                std::thread::spawn(move || {
                    // The tool can outlive the grace window if termination fails.
                    while let Err(error) = child.wait() {
                        if error.kind() != io::ErrorKind::Interrupted {
                            break;
                        }
                    }
                });

                if reasons.is_empty() {
                    reasons.push("timed out".into());
                }

                return Err(reasons.join(", "));
            }
        }
    }
}

/// Reads a regular output file under its own hard ceiling while preserving the filename for tool diagnostics.
pub(crate) fn read_output_file(directory: &Path, name: &str, limit: usize) -> Result<Vec<u8>, ProcessError> {
    let path = directory.join(name);
    let entry = fs::symlink_metadata(&path)
        .map_err(|error| ProcessError::InvalidOutput { message: format!("cannot open `{name}`: {error}") })?;
    if !entry.is_file() {
        return Err(ProcessError::InvalidOutput { message: format!("`{name}` is not a regular file") });
    }

    let mut options = File::options();
    options.read(true);

    #[cfg(unix)]
    options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);

    let file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(ProcessError::InvalidOutput { message: format!("`{name}` is not a regular file") });
    }

    if metadata.len() > limit as u64 {
        return Err(ProcessError::InvalidOutput { message: format!("`{name}` exceeds its {limit} byte limit") });
    }

    let mut bytes = Vec::new();
    file.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(ProcessError::InvalidOutput { message: format!("`{name}` exceeds its {limit} byte limit") });
    }

    Ok(bytes)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    #[cfg(unix)]
    use std::ffi::CString;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    #[cfg(unix)]
    use std::sync::mpsc;

    use pretty_assertions::assert_eq;

    #[cfg(windows)]
    use indoc::indoc;

    use super::*;

    /// Cancellation flag of tests that never cancel.
    static NOT_CANCELED: AtomicBool = AtomicBool::new(false);

    /// Diagnostic limit of tests that do not reach it.
    const LIMIT: usize = 1 << 20;

    /// Writes an executable shell fixture at a path selected explicitly by the test, and returns once it can run.
    ///
    /// A process that another test thread forks while this one writes the fixture inherits the descriptor of the
    /// fixture until it executes its own program, and Linux refuses to execute a file that is open for writing. The
    /// fixture is therefore started with `--version` until that succeeds.
    #[cfg(unix)]
    pub(crate) fn script(path: &Path, body: &str) {
        fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match Command::new(path).arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status() {
                Err(error) if error.kind() == io::ErrorKind::ExecutableFileBusy && Instant::now() < deadline => {
                    std::thread::yield_now();
                }
                status => {
                    assert!(status.unwrap().success(), "failed to run fixture `{}`", path.display());
                    break;
                }
            }
        }
    }

    /// Creates a temporary directory and returns it with its canonicalized path, which is the one that tools observe.
    pub(crate) fn directory() -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let path = fs::canonicalize(directory.path()).unwrap();
        (directory, path)
    }

    /// Runs `script` with the system shell in `directory`.
    #[cfg(unix)]
    fn run(directory: &Path, script: &str, maximum_diagnostic_bytes: usize) -> Result<(String, String), ProcessError> {
        let limits = ProcessLimits::new(&NOT_CANCELED, Instant::now() + Duration::from_secs(30));
        limits.run(Path::new("/bin/sh"), directory, &["-c", script], maximum_diagnostic_bytes)
    }

    #[cfg(unix)]
    #[test]
    fn test_process_limits_digest_regular_file_rejects_fifo() {
        let (_guard, path) = directory();
        let fifo = path.join("tileiras");
        let name = CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();

        // SAFETY: The NUL-terminated path names a new entry inside our temporary directory.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let tool = fifo.clone();
        let (sender, receiver) = mpsc::channel();
        let probe = std::thread::spawn(move || {
            let limits = ProcessLimits::new(&NOT_CANCELED, Instant::now() + Duration::from_secs(5));
            sender.send(limits.digest_regular_file(&tool)).unwrap();
        });
        let result = receiver.recv_timeout(Duration::from_secs(5));
        if result.is_err() {
            // Release a reader blocked in a regressed open before joining it.
            let _writer = File::options().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo).unwrap();
        }
        probe.join().unwrap();
        assert!(matches!(
            result.unwrap(),
            Err(ProcessError::NotRegularFile { path }) if path == fifo,
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_process_limits_run() {
        let (_guard, directory) = directory();
        assert_eq!(
            run(&directory, "printf stdout; printf stderr >&2", LIMIT).unwrap(),
            ("stdout".into(), "stderr".into()),
        );

        // The tool receives its own directory as the search path and the invocation directory as `TMPDIR`.
        assert_eq!(
            run(&directory, r#"printf '%s %s %s' "$PATH" "$TMPDIR" "${HOME-unset}""#, LIMIT).unwrap(),
            (format!("/bin {} unset", directory.display()), String::new()),
        );

        let error = run(&directory, "printf partial; printf diagnostic >&2; exit 7", LIMIT).unwrap_err();
        match error {
            ProcessError::Failed { reason, stdout, stderr } => {
                assert_eq!(reason, "exited with `exit status: 7`");
                assert_eq!(stdout, "partial");
                assert_eq!(stderr, "diagnostic");
            }
            error => panic!("unexpected error: {error:?}"),
        }

        // Diagnostics from a failed invocation do not carry over to the next invocation.
        assert_eq!(run(&directory, "printf recovered", LIMIT).unwrap(), ("recovered".into(), String::new()));
    }

    #[cfg(windows)]
    #[test]
    fn test_process_limits_run() {
        let directory = tempfile::tempdir().unwrap();
        let directory = directory.path();
        let shell = PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join("System32/cmd.exe");
        let run = |timeout| {
            let limits = ProcessLimits::new(&NOT_CANCELED, Instant::now() + timeout);
            limits.run(&shell, directory, &["/d", "/c", "tool.cmd"], LIMIT)
        };

        // The child holds its stdout file open until the job is terminated, even after the leader exits.
        fs::write(directory.join("child.cmd"), "@echo off\r\n:wait\r\nif exist tool.cmd goto wait\r\n").unwrap();
        fs::write(
            directory.join("tool.cmd"),
            indoc! {r#"
                @echo off
                if defined CUDA_PATH exit /b 1
                if not "%TEMP%"=="%TMP%" exit /b 2
                if /i not "%TEMP%"=="%CD%" exit /b 3
                echo ready
                start "" /b "%SystemRoot%\System32\cmd.exe" /d /c child.cmd >held.log
            "#},
        )
        .unwrap();
        let output = run(Duration::from_secs(5)).unwrap();
        assert_eq!(output, ("ready\r\n".into(), String::new()));
        fs::remove_file(directory.join("held.log")).unwrap();

        fs::write(directory.join("tool.cmd"), "@echo off\r\ncall child.cmd\r\n").unwrap();
        let error = run(Duration::from_millis(200)).unwrap_err();
        fs::remove_file(directory.join("tool.cmd")).unwrap();
        assert!(matches!(error, ProcessError::Failed { reason, .. } if reason == "timed out"));
    }

    #[cfg(unix)]
    #[test]
    fn test_process_limits_run_retains_unlinked_diagnostics() {
        let (_guard, directory) = directory();
        let script = "rm stdout.log stderr.log; printf out; printf err >&2; exit 7";
        let error = run(&directory, script, LIMIT).unwrap_err();
        assert!(matches!(
            error,
            ProcessError::Failed { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str())
                    == ("exited with `exit status: 7`", "out", "err"),
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_process_limits_run_diagnostic_limit() {
        let (_guard, directory) = directory();
        assert_eq!(run(&directory, "printf abc", 3).unwrap(), ("abc".into(), "".into()));

        // Keep stdout at the limit so the supervisor cannot terminate the child before it writes to stderr.
        assert!(matches!(
            run(&directory, "printf abc; printf wxyz >&2", 3),
            Err(ProcessError::Failed { reason, stdout, stderr })
                if reason == "exceeded the diagnostic capture limit" && stdout == "abc" && stderr == "wxy",
        ));

        // The raw byte limit splits the final `é`.
        assert!(matches!(
            run(&directory, "printf 'abé' >&2", 3),
            Err(ProcessError::Failed { reason, stdout, stderr })
                if reason == "exceeded the diagnostic capture limit" && stdout.is_empty() && stderr == "ab",
        ));

        // All eleven bytes fit before decoding. A clipped version would incorrectly identify a different toolkit.
        assert!(matches!(
            run(&directory, r"printf '\377 V13.3.123'", 11),
            Err(ProcessError::Failed { reason, stdout, stderr })
                if reason == "exceeded the diagnostic capture limit"
                    && stdout == "\u{fffd} V13.3.1"
                    && stderr.is_empty(),
        ));

        // A running child that writes past the limit is terminated mid-execution without waiting for its sleep.
        let start = Instant::now();
        assert!(matches!(
            run(&directory, "printf abcd; /bin/sleep 30", 3),
            Err(ProcessError::Failed { reason, stdout, stderr })
                if reason == "exceeded the diagnostic capture limit" && stdout == "abc" && stderr.is_empty(),
        ));
        assert!(start.elapsed() < Duration::from_secs(10));
    }

    #[cfg(unix)]
    #[test]
    fn test_process_limits_run_missing_tool() {
        let (_guard, directory) = directory();
        let missing = directory.join("missing");
        let limits = ProcessLimits::new(&NOT_CANCELED, Instant::now() + Duration::from_secs(5));
        assert!(matches!(
            limits.run(&missing, &directory, &[], LIMIT),
            Err(ProcessError::Unavailable { path, source })
                if path == missing && source.kind() == io::ErrorKind::NotFound,
        ));

        // A bare tool name has an empty parent path, so `PATH` falls back to `/` instead of searching `directory`.
        script(&directory.join("bare-tool"), "exit 0");
        assert!(matches!(
            limits.run(Path::new("bare-tool"), &directory, &[], LIMIT),
            Err(ProcessError::Unavailable { path, source })
                if path == Path::new("bare-tool") && source.kind() == io::ErrorKind::NotFound,
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_process_limits_run_timeout() {
        let (_guard, directory) = directory();

        // A zero remaining timeout fails immediately before spawning the child process.
        let marker = directory.join("spawned");
        let expired = ProcessLimits::new(&NOT_CANCELED, Instant::now());
        let zero_error = expired.run(Path::new("/bin/sh"), &directory, &["-c", ": > spawned"], LIMIT).unwrap_err();
        assert!(matches!(
            zero_error,
            ProcessError::Failed { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("timed out", "", ""),
        ));
        assert!(!marker.exists());

        // A timeout can interrupt the shell before it writes anything. Exercise partial diagnostics on cancellation
        // below, where the child signals when it has finished writing.
        let limits = ProcessLimits::new(&NOT_CANCELED, Instant::now() + Duration::from_millis(100));
        assert!(matches!(
            limits.run(Path::new("/bin/sh"), &directory, &["-c", "exec /bin/sleep 30"], LIMIT),
            Err(ProcessError::Failed { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("timed out", "", ""),
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_process_limits_run_cancellation() {
        let (_guard, directory) = directory();
        let cancellation = Arc::new(AtomicBool::new(true));
        let run = |script| {
            let limits = ProcessLimits::new(&cancellation, Instant::now() + Duration::from_secs(5));
            limits.run(Path::new("/bin/sh"), &directory, &["-c", script], LIMIT)
        };
        let error = run("exit 99").unwrap_err();
        assert!(matches!(
            error,
            ProcessError::Failed { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("canceled before launch", "", ""),
        ));

        cancellation.store(false, Ordering::Release);
        let signal = cancellation.clone();
        let ready = directory.join("ready");
        let thread = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !ready.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            signal.store(true, Ordering::Release);
            assert!(ready.exists());
        });

        let script = "printf partial; printf failure >&2; : > ready; exec /bin/sleep 30";
        let error = run(script).unwrap_err();
        thread.join().unwrap();

        assert!(matches!(
            error,
            ProcessError::Failed { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("canceled", "partial", "failure"),
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_process_limits_run_terminates_descendants() {
        let (_guard, directory) = directory();
        let fifo = directory.join("descendant.fifo");
        let fifo_c_string = CString::new(fifo.to_str().unwrap()).unwrap();

        // SAFETY: `fifo_c_string` is a valid NUL-terminated path inside our private temporary directory.
        assert_eq!(unsafe { libc::mkfifo(fifo_c_string.as_ptr(), 0o600) }, 0);
        let mut reader = fs::OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open(&fifo).unwrap();

        let (stdout, stderr) = run(
            &directory,
            "(exec 3>descendant.fifo; : > ready; /bin/sleep 30; : > survived) & \
             while [ ! -f ready ]; do /bin/sleep 0.005; done; printf done",
            LIMIT,
        )
        .unwrap();
        assert_eq!((stdout.as_str(), stderr.as_str()), ("done", ""));

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match reader.read(&mut [0u8; 1]) {
                Ok(0) => break,
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "background descendant still holds FIFO write descriptor");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => panic!("unexpected FIFO read error: {error}"),
            }
        }
        assert!(!directory.join("survived").exists());
    }

    #[cfg(unix)]
    #[test]
    fn test_terminate_group_rejects_invalid_pids() {
        for pid in [0, 1, u32::MAX] {
            assert_eq!(terminate_group(pid).unwrap_err().raw_os_error(), Some(libc::EINVAL));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_wait_for_group_exit() {
        // Keeping stdin open prevents the leader from exiting during the entire grace interval.
        let mut child = Command::new("/bin/cat").stdin(Stdio::piped()).process_group(0).spawn().unwrap();
        let pgid = libc::pid_t::try_from(child.id()).unwrap();
        assert!(!wait_for_group_exit(pgid).unwrap());

        drop(child.stdin.take());

        let deadline = Instant::now() + Duration::from_secs(5);
        while !has_exited(child.id()).unwrap() {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }

        assert!(wait_for_group_exit(pgid).unwrap());
        assert!(child.wait().unwrap().success());
    }

    #[cfg(unix)]
    #[test]
    fn test_supervise_exit_observed_after_deadline() {
        let child = Command::new("/bin/sh").args(["-c", "exit 0"]).process_group(0).spawn().unwrap();
        let deadline = Instant::now();

        // Wait without reaping so the first observation in the supervisor sees both exit and timeout.
        while !has_exited(child.id()).unwrap() {
            assert!(deadline.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        let result = supervise(child, || Ok(None), deadline, terminate_group);
        assert_eq!(result.unwrap_err(), "timed out");
    }

    #[cfg(unix)]
    #[test]
    fn test_supervise_reaps_after_failed_termination() {
        // Keep the child alive until the supervisor hands it to the reaper, regardless of scheduling delays.
        let mut child = Command::new("/bin/cat").stdin(Stdio::piped()).process_group(0).spawn().unwrap();
        let input = child.stdin.take().unwrap();
        let pid = child.id();
        let (sender, receiver) = mpsc::channel();

        let supervisor = std::thread::spawn(move || {
            let result = supervise(
                child,
                || Ok(None),
                Instant::now(),
                |child_pid| {
                    assert_eq!(child_pid, pid);
                    Err(io::Error::from_raw_os_error(libc::EPERM))
                },
            );
            sender.send(result).unwrap();
        });

        let result = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        supervisor.join().unwrap();
        assert_eq!(
            result.unwrap_err(),
            format!(
                "timed out, failed to send `SIGKILL` to process group: {}",
                io::Error::from_raw_os_error(libc::EPERM),
            ),
        );
        assert!(!has_exited(pid).unwrap());

        drop(input);
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            match has_exited(pid) {
                Err(error) if error.raw_os_error() == Some(libc::ECHILD) => return,
                Ok(_) => std::thread::sleep(Duration::from_millis(10)),
                result => panic!("unexpected child state: {result:?}"),
            }
        }
        panic!("background reaper still owns the completed child");
    }

    #[test]
    fn test_read_output_file() {
        let (_guard, directory) = directory();
        fs::write(directory.join("artifact.bin"), b"abcd").unwrap();

        assert_eq!(read_output_file(&directory, "artifact.bin", 4).unwrap(), b"abcd");
        assert!(matches!(
            read_output_file(&directory, "artifact.bin", 3),
            Err(ProcessError::InvalidOutput { message }) if message == "`artifact.bin` exceeds its 3 byte limit",
        ));
        fs::create_dir(directory.join("subdir")).unwrap();
        assert!(matches!(
            read_output_file(&directory, "subdir", 16),
            Err(ProcessError::InvalidOutput { message }) if message == "`subdir` is not a regular file",
        ));
        assert!(matches!(
            read_output_file(&directory, "missing.bin", 16),
            Err(ProcessError::InvalidOutput { message }) if message.starts_with("cannot open `missing.bin`: "),
        ));
    }
}
