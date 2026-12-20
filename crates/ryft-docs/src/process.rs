//! Running commands with a timeout, measuring their wall time and memory, and measuring the size of the directory trees
//! that they produce.

use std::collections::HashMap;
use std::io::{self, Read};
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
#[cfg(not(windows))]
use std::process::Child;
#[cfg(unix)]
use std::sync::atomic::{AtomicI32, Ordering};

use serde::Serialize;

#[cfg(windows)]
use process_wrap::std::{ChildWrapper, CommandWrap, JobObject};

use crate::Error;

/// How many characters of a failing command's standard error a diagnostic repeats.
const ERROR_TAIL: usize = 6000;

/// The time allowed for each command, unless `--timeout` changes it.
pub(crate) const COMMAND_TIMEOUT: Duration = Duration::from_secs(600);

/// How often [`run`] samples the memory of a measured process tree.
const SAMPLE_INTERVAL: Duration = Duration::from_millis(250);

/// How long [`run`] sleeps between two checks of whether its command has ended.
const POLL_INTERVAL: Duration = Duration::from_millis(20);

/// How long to wait for the terminated command before a background thread takes over reaping it.
const REAP_TIMEOUT: Duration = Duration::from_millis(100);

/// The signal that interrupted the CLI. The signal handler only sets this flag. The thread that owns the child can
/// then stop its group while it still owns the group identifier.
#[cfg(unix)]
static INTERRUPT: AtomicI32 = AtomicI32::new(0);

/// The job owns every process that the command starts, including those that outlive the initial process.
#[cfg(windows)]
type Child = Box<dyn ChildWrapper>;

/// Defers interruption while the CLI can have a command in a separate process group. The preview server restores
/// normal signal handling before accepting connections, when it no longer starts any commands.
#[cfg(unix)]
pub(crate) fn defer_interrupts(defer: bool) -> Result<(), Error> {
    /// Records the signal so the command's owner can stop its children outside the signal handler.
    extern "C" fn interrupt(signal: libc::c_int) {
        INTERRUPT.store(signal, Ordering::Relaxed);
    }

    let handler = if defer { interrupt as *const () as libc::sighandler_t } else { libc::SIG_DFL };
    for signal in [libc::SIGINT, libc::SIGTERM] {
        // SAFETY: The standalone CLI owns these dispositions. The handler has the C signal ABI, runs for the life of
        // the process and performs only a lock-free atomic store.
        if unsafe { libc::signal(signal, handler) } == libc::SIG_ERR {
            let error = io::Error::last_os_error();
            return Err(Error::check(format!("could not configure signal `{signal}`: {error}")));
        }
    }
    Ok(())
}

/// Returns the conventional shell status for a signal that interrupted this invocation.
#[cfg(unix)]
pub(crate) fn interrupted_status() -> Option<u8> {
    let signal = INTERRUPT.load(Ordering::Relaxed);
    (signal != 0).then_some(128 + signal as u8)
}

/// The wall time and peak memory of one command, as written to the `--report` file.
#[derive(Serialize)]
pub(crate) struct Measurement {
    /// The label that the caller of [`run`] gave the command.
    label: String,

    /// The wall time of the command in seconds, rounded to hundredths.
    seconds: f64,

    /// The largest sampled sum of the resident memory of the command and all of its descendants.
    peak_tree_resident_bytes: u64,

    /// The exit code of the command, or `-1` when a signal ended it.
    exit_code: i32,
}

/// Runs `command` and returns its exit code, standard output and standard error. A process that a signal ended reports
/// the exit code `-1`. The timeout covers the command and both output pipes. On timeout or a capture failure, the
/// checker stops the Unix process group or Windows job, including descendants that inherited a pipe.
///
/// When `measurements` is given, this appends the wall time and the peak resident memory summed over the whole process
/// tree, sampled four times per second, under the given label. The sum matters because Cargo runs several compilers at
/// once.
pub(crate) fn run(
    command: &mut Command,
    timeout: Duration,
    measurements: Option<(&mut Vec<Measurement>, &str)>,
) -> Result<(i32, String, String), Error> {
    #[cfg(unix)]
    if interrupted_status().is_some() {
        return Err(Error::check("interrupted before starting the next command"));
    }

    let description = std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(|part| part.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(" ");
    let started = Instant::now();
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);
    #[cfg(not(windows))]
    let child = command.spawn();
    #[cfg(windows)]
    let child = {
        // Assign the suspended process to its job before it can start any children. The wrapper takes ownership of the
        // command for the duration of the spawn.
        let mut wrapper = CommandWrap::from(std::mem::replace(command, Command::new("")));
        let child = wrapper.wrap(JobObject).spawn();
        *command = wrapper.into_command();
        child
    };
    let mut child = child.map_err(|error| Error::check(format!("`{description}` could not start: {error}")))?;

    let mut peak = 0;
    let sample = measurements.is_some().then_some(&mut peak);
    let (code, stdout, stderr) = match collect(&mut child, started, timeout, sample) {
        Ok(result) => result,
        Err(error) => {
            let mut message = match error.kind() {
                io::ErrorKind::TimedOut => format!("`{description}` exceeded its {timeout:?} timeout"),
                io::ErrorKind::Interrupted => format!("`{description}` was interrupted"),
                _ => format!("could not collect the result of `{description}`: {error}"),
            };

            // A different reaper may own the child now. Never signal a group after losing its identifier.
            #[cfg(unix)]
            if error.raw_os_error() == Some(libc::ECHILD) {
                return Err(Error::check(message));
            }
            if let Err(error) = stop(child) {
                message.push_str(&format!(", cleanup failed: {error}"));
            }
            return Err(Error::check(message));
        }
    };

    if let Some((measurements, label)) = measurements {
        measurements.push(Measurement {
            label: label.to_string(),
            seconds: (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            peak_tree_resident_bytes: peak,
            exit_code: code,
        });
    }
    Ok((code, stdout, stderr))
}

/// Returns the last [`ERROR_TAIL`] characters of a command's error output, or all of it when it is shorter, for a
/// diagnostic to repeat.
pub(crate) fn tail(text: &str) -> &str {
    let count = text.chars().count();
    match text.char_indices().nth(count.saturating_sub(ERROR_TAIL)) {
        Some((start, _)) => &text[start..],
        None => text,
    }
}

/// Returns the sum of the file sizes and the sum of the bytes allocated on disk for everything under `path`.
///
/// A symbolic link counts as a file of its own and is never followed, so a link to a directory cannot count a tree
/// twice or make the walk loop.
pub(crate) fn directory_bytes(path: &Path) -> Result<(u64, u64), Error> {
    let mut apparent = 0;
    let mut allocated = 0;
    let mut pending = vec![path.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).map_err(Error::io(&directory))? {
            let entry = entry.map_err(Error::io(&directory))?;
            let metadata = entry.metadata().map_err(Error::io(&directory))?;
            if metadata.is_dir() {
                pending.push(entry.path());
            } else {
                apparent += metadata.len();
                allocated += allocated_bytes(&metadata);
            }
        }
    }
    Ok((apparent, allocated))
}

/// Drains both pipes concurrently. Leave the child unreaped until both reach the end, even if the child has exited. On
/// Unix this reserves its process group identifier for cleanup while descendants can still hold either pipe.
fn collect(
    child: &mut Child,
    started: Instant,
    timeout: Duration,
    mut peak: Option<&mut u64>,
) -> io::Result<(i32, String, String)> {
    #[cfg(not(windows))]
    let (stdout, stderr) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    #[cfg(windows)]
    let (stdout, stderr) = (child.stdout().take().unwrap(), child.stderr().take().unwrap());

    let mut readers = [
        Some(thread::Builder::new().spawn(move || read_all(stdout, started, timeout))?),
        Some(thread::Builder::new().spawn(move || read_all(stderr, started, timeout))?),
    ];
    let mut output = [String::new(), String::new()];
    let mut last_sample: Option<Instant> = None;
    loop {
        #[cfg(unix)]
        if interrupted_status().is_some() {
            return Err(io::ErrorKind::Interrupted.into());
        }

        // Finish every fallible read before reaping the child. After a successful wait, the group identifier could
        // already name another command.
        for (reader, text) in readers.iter_mut().zip(&mut output) {
            if reader.as_ref().is_some_and(thread::JoinHandle::is_finished) {
                *text = reader.take().unwrap().join().map_err(|_| io::Error::other("output reader panicked"))??;
            }
        }
        if readers.iter().all(Option::is_none)
            && let Some(status) = finish(child)?
        {
            let [stdout, stderr] = output;
            return Ok((status.code().unwrap_or(-1), stdout, stderr));
        }

        // Check for completed work first. The last poll or memory sample can consume the remaining time even when
        // the child and both readers finished in time.
        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }

        if let Some(peak) = peak.as_deref_mut()
            && last_sample.is_none_or(|sample| sample.elapsed() >= SAMPLE_INTERVAL)
        {
            *peak = (*peak).max(process_tree_resident_bytes(child.id(), remaining.min(SAMPLE_INTERVAL)));
            last_sample = Some(Instant::now());
            continue;
        }
        thread::sleep(POLL_INTERVAL.min(timeout.saturating_sub(started.elapsed())));
    }
}

/// Reaps a command once it has exited and both pipes have closed. A background worker can close both pipes and keep
/// running. On macOS and Linux, observe the exit without reaping the leader so the group is still ours to stop.
/// On Windows the job wrapper checks all members in `try_wait`.
fn finish(child: &mut Child) -> io::Result<Option<ExitStatus>> {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let flags = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
        // SAFETY: Zero initializes the PID field if this platform leaves the output untouched for a running child.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: The child has not been reaped and the output points to one writable signal information record.
        if unsafe { libc::waitid(libc::P_PID, child.id(), &mut info, flags) } == -1 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: After a successful wait for a child exit, the PID is the reported child or zero for no exit.
        if unsafe { info.si_pid() } == 0 {
            return Ok(None);
        }
        if let Err(error) = stop_group(child) {
            // macOS reports EPERM when the unreaped leader is the only member left. At this point the leader has
            // exited. A timeout with a live leader must still report a failed group signal.
            if !cfg!(target_os = "macos") || error.raw_os_error() != Some(libc::EPERM) {
                return Err(error);
            }
        }
    }
    child.try_wait()
}

/// Reads one pipe under the command's deadline. Polling lets the reader stop even if a writer leaves the Unix process
/// group. On Windows the job owns all writers and terminating it closes their handles.
fn read_all(
    #[cfg(unix)] mut pipe: impl Read + AsRawFd,
    #[cfg(not(unix))] mut pipe: impl Read,
    started: Instant,
    timeout: Duration,
) -> io::Result<String> {
    let mut bytes = Vec::new();
    let mut buffer = [0; 16 * 1024];
    loop {
        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        #[cfg(unix)]
        {
            let mut descriptor = libc::pollfd { fd: pipe.as_raw_fd(), events: libc::POLLIN, revents: 0 };
            let milliseconds = i32::try_from(remaining.as_millis()).unwrap_or(i32::MAX).max(1);
            // SAFETY: The pipe owns the descriptor throughout the call and `poll` may write exactly one entry.
            match unsafe { libc::poll(&mut descriptor, 1, milliseconds) } {
                -1 => {
                    let error = io::Error::last_os_error();
                    if error.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(error);
                }
                0 => continue,
                _ => {}
            }
        }
        match pipe.read(&mut buffer) {
            Ok(0) => return Ok(String::from_utf8_lossy(&bytes).into_owned()),
            Ok(count) => bytes.extend_from_slice(&buffer[..count]),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

/// Stops the command's process group before the leader can be reaped and its identifier reused.
#[cfg(unix)]
fn stop_group(child: &Child) -> io::Result<()> {
    let group = libc::pid_t::try_from(child.id()).unwrap();
    // SAFETY: The child started its own group with `process_group(0)` and has not been reaped.
    if unsafe { libc::killpg(group, libc::SIGKILL) } == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::ESRCH) => Ok(()),
        _ => Err(error),
    }
}

/// Stops the command and its descendants, and bounds the time the caller spends reaping the child.
fn stop(mut child: Child) -> io::Result<()> {
    #[cfg(unix)]
    let result = stop_group(&child).map_err(|error| match child.kill() {
        Ok(()) => error,
        Err(fallback) => io::Error::other(format!("group signal failed ({error}), child: {fallback}")),
    });
    #[cfg(windows)]
    let result = child.start_kill();
    #[cfg(not(any(unix, windows)))]
    let result = child.kill();

    let started = Instant::now();
    while started.elapsed() < REAP_TIMEOUT {
        match child.try_wait() {
            Ok(Some(_)) => return result,
            Ok(None) => {}
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
        thread::sleep(Duration::from_millis(5));
    }

    // A slow or failed termination must not block the caller. Keep ownership until the child can be reaped.
    thread::Builder::new().spawn(move || {
        if let Err(error) = child.wait() {
            eprintln!("could not reap a stopped command: {error}");
        }
    })?;
    result
}

/// Returns the summed resident memory in bytes of `root` and all of its descendants, as `ps` reports it.
///
/// Measurement is best effort, so this returns 0 when `ps` cannot run, and a report then shows a peak of 0.
fn process_tree_resident_bytes(root: u32, timeout: Duration) -> u64 {
    let mut command = Command::new("ps");
    command.args(["-axo", "pid=,ppid=,rss="]);

    // Do not measure the sampler itself. A stalled `ps` must not hold up the command's deadline.
    let Ok((0, listing, _)) = run(&mut command, timeout, None) else {
        return 0;
    };
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut resident_bytes = HashMap::new();
    for line in listing.lines() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if let [process, parent, kilobytes] = fields[..]
            && let (Ok(process), Ok(parent), Ok(kilobytes)) =
                (process.parse::<u32>(), parent.parse::<u32>(), kilobytes.parse::<u64>())
        {
            children.entry(parent).or_default().push(process);
            resident_bytes.insert(process, kilobytes * 1024);
        }
    }
    let mut total = 0;
    let mut pending = vec![root];
    while let Some(process) = pending.pop() {
        total += resident_bytes.get(&process).copied().unwrap_or(0);
        pending.extend(children.get(&process).into_iter().flatten());
    }
    total
}

/// Returns the bytes that a file occupies on disk.
#[cfg(unix)]
fn allocated_bytes(metadata: &std::fs::Metadata) -> u64 {
    // `st_blocks` counts 512-byte units, whatever the block size of the file system.
    metadata.blocks() * 512
}

/// Returns the bytes that a file occupies on disk. Without block counts this is its size.
#[cfg(not(unix))]
fn allocated_bytes(metadata: &std::fs::Metadata) -> u64 {
    metadata.len()
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::ffi::CString;
    #[cfg(unix)]
    use std::fs::File;
    #[cfg(unix)]
    use std::os::unix::fs::{OpenOptionsExt, symlink};

    use pretty_assertions::assert_eq;

    use super::*;

    /// A byte followed by end of file proves the descendant opened the extra pipe and stopped holding it.
    #[cfg(unix)]
    fn assert_descendant_stopped(script: &str, expected_exit: Option<i32>) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("held");
        let name = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: The name is a NUL-terminated path in the test's own temporary directory.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let mut reader = File::options().read(true).custom_flags(libc::O_NONBLOCK).open(path).unwrap();

        let mut command = Command::new("sh");
        command.current_dir(directory.path()).args(["-c", script]);
        let started = Instant::now();
        let result = run(&mut command, Duration::from_millis(500), None);
        match expected_exit {
            Some(code) => assert_eq!(result.unwrap(), (code, String::new(), String::new())),
            None => assert!(matches!(
                result,
                Err(Error::Check { message }) if message == format!("`sh -c {script}` exceeded its 500ms timeout"),
            )),
        }

        let mut byte = [0];
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(&byte, b"x");
        loop {
            assert!(started.elapsed() < Duration::from_secs(3), "the descendant retained its pipe");
            match reader.read(&mut byte) {
                Ok(0) => break,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(5)),
                result => panic!("unexpected pipe read: {result:?}"),
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_defer_interrupts() {
        // Install signal handlers only in a separate copy of this test. Other tests in the parent can run commands
        // concurrently without observing the interruption.
        const CHILD: &str = "RYFT_DOCS_TEST_INTERRUPT";
        if std::env::var_os(CHILD).is_some() {
            defer_interrupts(true).unwrap();
            assert_eq!(interrupted_status(), None);
            let script = "kill -INT \"$PPID\"; exec sleep 10";
            let mut command = Command::new("sh");
            command.args(["-c", script]);
            assert!(matches!(
                run(&mut command, Duration::from_secs(3), None),
                Err(Error::Check { message }) if message == format!("`sh -c {script}` was interrupted"),
            ));
            assert_eq!(interrupted_status(), Some(130));
            return;
        }

        let mut test = Command::new(std::env::current_exe().unwrap());
        test.env(CHILD, "1").args(["--exact", "process::tests::test_defer_interrupts"]);
        let (code, stdout, stderr) = run(&mut test, Duration::from_secs(5), None).unwrap();
        assert_eq!(code, 0, "{stdout}{stderr}");
        assert!(stdout.contains("1 passed"), "{stdout}");
        assert_eq!(interrupted_status(), None);
    }

    #[cfg(unix)]
    #[test]
    fn test_run() {
        let mut command = Command::new("sh");
        command.args(["-c", "echo out; echo err >&2; exit 3"]);
        let mut measurements = Vec::new();
        let result = run(&mut command, Duration::from_secs(60), Some((&mut measurements, "shell"))).unwrap();
        assert_eq!(result, (3, "out\n".to_string(), "err\n".to_string()));
        assert_eq!(measurements.len(), 1);
        assert_eq!(measurements[0].label, "shell");
        assert_eq!(measurements[0].exit_code, 3);
    }

    #[cfg(unix)]
    #[test]
    fn test_run_captures_both_pipes() {
        // The shell and its descendant each write more than a pipe can hold. Preserve the shell's own exit code.
        let mut command = Command::new("sh");
        command.args(["-c", "(printf %131072s err >&2) & printf %131072s out; exit 7"]);
        let result = run(&mut command, Duration::from_secs(5), None).unwrap();
        let padding = " ".repeat(131_072 - 3);
        assert_eq!(result, (7, format!("{padding}out"), format!("{padding}err")));
    }

    #[cfg(unix)]
    #[test]
    fn test_run_timeout() {
        let mut command = Command::new("sleep");
        command.arg("5");
        assert!(matches!(
            run(&mut command, Duration::from_millis(100), None),
            Err(Error::Check { message }) if message == "`sleep 5` exceeded its 100ms timeout",
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_run_timeout_with_descendant() {
        // The shell is still waiting when the timeout expires.
        assert_descendant_stopped("(printf x >&3; exec sleep 10) 3>held & wait", None);
    }

    #[cfg(unix)]
    #[test]
    fn test_run_timeout_after_pipes_close() {
        // Reaching the end of both pipes does not mean the shell or its descendant has exited.
        assert_descendant_stopped("exec >/dev/null 2>&1; (printf x >&3; exec sleep 10) 3>held & wait", None);
    }

    #[cfg(unix)]
    #[test]
    fn test_run_timeout_after_child_exits() {
        // The shell exits successfully, but the descendant keeps only the standard error pipe open.
        assert_descendant_stopped("(printf x >&3; exec sleep 10) 3>held >/dev/null & exit 0", None);
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn test_run_stops_background_worker_after_exit() {
        // The leader closes both output pipes and exits. The worker inherits only the additional descriptor.
        assert_descendant_stopped("exec 3>held; sleep 10 >/dev/null 2>&1 & printf x >&3; exit 7", Some(7));
    }

    #[test]
    fn test_run_missing_program() {
        let mut command = Command::new("ryft-docs-no-such-program");
        command.arg("argument");
        assert!(matches!(
            run(&mut command, Duration::from_secs(60), None),
            Err(Error::Check { message })
                if message.starts_with("`ryft-docs-no-such-program argument` could not start: "),
        ));
    }

    #[test]
    fn test_tail() {
        assert_eq!(tail("short"), "short");
        let long = format!("{}{}", "a".repeat(10), "é".repeat(ERROR_TAIL));
        assert_eq!(tail(&long), "é".repeat(ERROR_TAIL));
    }

    #[test]
    fn test_directory_bytes() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("nested")).unwrap();
        std::fs::write(directory.path().join("a.txt"), "abc").unwrap();
        std::fs::write(directory.path().join("nested").join("b.txt"), "defg").unwrap();
        let (apparent, allocated) = directory_bytes(directory.path()).unwrap();
        assert_eq!(apparent, 7);
        let first = std::fs::metadata(directory.path().join("a.txt")).unwrap();
        let second = std::fs::metadata(directory.path().join("nested").join("b.txt")).unwrap();
        assert_eq!(allocated, allocated_bytes(&first) + allocated_bytes(&second));
    }

    #[cfg(unix)]
    #[test]
    fn test_directory_bytes_symbolic_links() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("nested")).unwrap();
        std::fs::write(directory.path().join("nested").join("a.txt"), "abc").unwrap();

        // A link back to the root would make a walk that follows links count `a.txt` without end.
        let link = directory.path().join("nested").join("root");
        symlink(directory.path(), &link).unwrap();
        let link = std::fs::symlink_metadata(&link).unwrap();
        let (apparent, _) = directory_bytes(directory.path()).unwrap();
        assert_eq!(apparent, 3 + link.len());
    }
}
