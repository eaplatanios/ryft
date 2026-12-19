//! Running commands with a timeout and measuring their wall time and memory.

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

/// How much of a failing command's standard error a diagnostic repeats.
pub(crate) const ERROR_TAIL: usize = 6000;

/// The wall time and peak memory of one command, as written to the `--report` file.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Measurement {
    label: String,
    seconds: f64,
    peak_tree_rss_bytes: u64,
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
    let display = describe(command);
    let started = Instant::now();
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| Error::check(format!("`{display}` could not start: {error}")))?;

    // Both pipes are drained on their own threads, so that a command that fills one of them cannot block.
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let stdout = thread::spawn(move || read_all(stdout));
    let stderr = thread::spawn(move || read_all(stderr));

    let measuring = measurements.is_some();
    let mut peak = 0;
    let mut last_sample: Option<Instant> = None;
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|error| Error::check(format!("`{display}`: {error}")))? {
            break status;
        }
        if started.elapsed() > timeout {
            child.kill().map_err(|error| Error::check(format!("could not stop `{display}`: {error}")))?;
            child.wait().map_err(|error| Error::check(format!("could not stop `{display}`: {error}")))?;
            return Err(Error::check(format!("`{display}` exceeded its {}-second timeout", timeout.as_secs())));
        }
        if measuring && last_sample.is_none_or(|sample| sample.elapsed() >= Duration::from_millis(250)) {
            peak = peak.max(process_tree_rss(child.id()));
            last_sample = Some(Instant::now());
        }
        thread::sleep(Duration::from_millis(20));
    };
    let code = status.code().unwrap_or(-1);
    let stdout = stdout.join().unwrap();
    let stderr = stderr.join().unwrap();
    if let Some((measurements, label)) = measurements {
        measurements.push(Measurement {
            label: label.to_string(),
            seconds: (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            peak_tree_rss_bytes: peak,
            exit_code: code,
        });
    }
    Ok((code, stdout, stderr))
}

/// Returns the last characters of a command's error output, which diagnostics repeat.
pub(crate) fn tail(text: &str) -> &str {
    let count = text.chars().count();
    match text.char_indices().nth(count.saturating_sub(ERROR_TAIL)) {
        Some((start, _)) => &text[start..],
        None => text,
    }
}

/// Returns the sum of the file sizes and the bytes allocated on disk for everything under `path`.
pub(crate) fn directory_bytes(path: &Path) -> Result<(u64, u64), Error> {
    let mut apparent = 0;
    let mut allocated = 0;
    let mut pending = vec![path.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).map_err(Error::io(&directory))? {
            let entry = entry.map_err(Error::io(&directory))?;
            let metadata = entry.path().symlink_metadata().map_err(Error::io(&entry.path()))?;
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

/// Renders a command and its arguments for diagnostics.
fn describe(command: &Command) -> String {
    std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(|part| part.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(" ")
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
fn process_tree_rss(root: u32) -> u64 {
    let Ok(listing) = Command::new("ps").args(["-axo", "pid=,ppid=,rss="]).stderr(Stdio::null()).output() else {
        return 0;
    };
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut rss = HashMap::new();
    for line in String::from_utf8_lossy(&listing.stdout).lines() {
        let fields = line.split_whitespace().filter_map(|field| field.parse::<u64>().ok()).collect::<Vec<_>>();
        if let [pid, parent, kilobytes] = fields[..] {
            children.entry(parent as u32).or_default().push(pid as u32);
            rss.insert(pid as u32, kilobytes * 1024);
        }
    }
    let mut total = 0;
    let mut pending = vec![root];
    while let Some(pid) = pending.pop() {
        total += rss.get(&pid).copied().unwrap_or(0);
        pending.extend(children.get(&pid).into_iter().flatten());
    }
    total
}

/// Returns the bytes that a file occupies on disk.
#[cfg(unix)]
fn allocated_bytes(metadata: &std::fs::Metadata) -> u64 {
    metadata.blocks() * 512
}

/// Returns the bytes that a file occupies on disk. Without block counts this is its size.
#[cfg(not(unix))]
fn allocated_bytes(metadata: &std::fs::Metadata) -> u64 {
    metadata.len()
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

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

    #[test]
    fn test_run_timeout() {
        let mut command = Command::new("sleep");
        command.arg("5");
        assert!(matches!(
            run(&mut command, Duration::from_millis(100), None),
            Err(Error::Check { message }) if message == "`sleep 5` exceeded its 0-second timeout",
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
        assert!(allocated >= apparent);
    }
}
