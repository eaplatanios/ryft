//! Running commands with a timeout, measuring their wall time and memory, and measuring the size of the directory trees
//! that they produce.

use std::collections::HashMap;
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::Error;

/// How many characters of a failing command's standard error a diagnostic repeats.
const ERROR_TAIL: usize = 6000;

/// The time allowed for each command, unless `--timeout` changes it.
pub(crate) const COMMAND_TIMEOUT: Duration = Duration::from_secs(600);

/// How often [`run`] samples the memory of a measured process tree.
const SAMPLE_INTERVAL: Duration = Duration::from_millis(250);

/// How long [`run`] sleeps between two checks of whether its command has ended.
const POLL_INTERVAL: Duration = Duration::from_millis(20);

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

/// Runs `command` and returns its exit code, standard output and standard error. The timeout applies to this command
/// alone. A process that a signal ended reports the exit code `-1`.
///
/// When `measurements` is given, this appends the wall time and the peak resident memory summed over the whole process
/// tree, sampled four times per second, under the given label. The sum matters because Cargo runs several compilers at
/// once.
pub(crate) fn run(
    command: &mut Command,
    timeout: Duration,
    measurements: Option<(&mut Vec<Measurement>, &str)>,
) -> Result<(i32, String, String), Error> {
    let description = std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(|part| part.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(" ");
    let started = Instant::now();
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| Error::check(format!("`{description}` could not start: {error}")))?;

    // Both pipes are drained on their own threads, so that a command that fills one of them cannot block.
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let stdout = thread::spawn(move || read_all(stdout));
    let stderr = thread::spawn(move || read_all(stderr));

    let measuring = measurements.is_some();
    let mut peak = 0;
    let mut last_sample: Option<Instant> = None;
    let status = loop {
        let status = child
            .try_wait()
            .map_err(|error| Error::check(format!("could not wait for `{description}`: {error}")))?;
        if let Some(status) = status {
            break status;
        }
        if started.elapsed() > timeout {
            child.kill().map_err(|error| Error::check(format!("could not stop `{description}`: {error}")))?;
            child.wait().map_err(|error| Error::check(format!("could not stop `{description}`: {error}")))?;
            return Err(Error::check(format!("`{description}` exceeded its {timeout:?} timeout")));
        }
        if measuring && last_sample.is_none_or(|sample| sample.elapsed() >= SAMPLE_INTERVAL) {
            peak = peak.max(process_tree_resident_bytes(child.id()));
            last_sample = Some(Instant::now());
        }
        thread::sleep(POLL_INTERVAL);
    };
    let code = status.code().unwrap_or(-1);
    let stdout = stdout.join().unwrap();
    let stderr = stderr.join().unwrap();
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

/// Reads a pipe to its end, replacing invalid UTF-8.
fn read_all(mut pipe: impl Read) -> String {
    let mut bytes = Vec::new();
    // A read error ends the output early. The exit status still reports how the command ended.
    if pipe.read_to_end(&mut bytes).is_err() {
        bytes.extend_from_slice(b"\n<output truncated by a read error>\n");
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Returns the summed resident memory in bytes of `root` and all of its descendants, as `ps` reports it.
///
/// Measurement is best effort, so this returns 0 when `ps` cannot run, and a report then shows a peak of 0.
fn process_tree_resident_bytes(root: u32) -> u64 {
    let Ok(listing) = Command::new("ps").args(["-axo", "pid=,ppid=,rss="]).stderr(Stdio::null()).output() else {
        return 0;
    };
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut resident_bytes = HashMap::new();
    for line in String::from_utf8_lossy(&listing.stdout).lines() {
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
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;

    use super::*;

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
    fn test_run_timeout() {
        let mut command = Command::new("sleep");
        command.arg("5");
        assert!(matches!(
            run(&mut command, Duration::from_millis(100), None),
            Err(Error::Check { message }) if message == "`sleep 5` exceeded its 100ms timeout",
        ));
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
