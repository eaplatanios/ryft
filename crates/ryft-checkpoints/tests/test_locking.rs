//! Checks local conditional writes between two processes. Run the same test on two clients of a shared file system
//! to check whether the mount enforces locks across hosts. See `USAGE.md` for the launch commands.

use std::fs::{self, File, TryLockError};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};
use std::{env, thread};

use pretty_assertions::assert_eq;

use ryft_checkpoints::{CheckpointError, FileSystem, LocalFileSystem};

/// Waits for the other writer to create a directory. Directory creation signals progress independently of the file
/// locks under test.
fn wait_for(marker: &Path) {
    let deadline = Instant::now() + Duration::from_secs(90);
    while !marker.try_exists().unwrap() {
        assert!(Instant::now() < deadline, "timed out waiting for {}", marker.display());
        thread::sleep(Duration::from_millis(25));
    }
}

/// Runs one of two writers. Both keep the original lock open across replacements and take turns testing exclusion.
fn run_writer(directory: &Path, writer: u8) {
    let record = directory.join("record");
    let sibling = directory.join("record.ryft-lock");
    let pending = directory.join("record.ryft-pending");
    let mut expected = [0, 0];
    if writer == 0 {
        fs::create_dir(directory).unwrap();
        LocalFileSystem.compare_and_swap(&record, None, &expected).unwrap();
        fs::create_dir(directory.join("ready")).unwrap();
    } else {
        wait_for(&directory.join("ready"));
        fs::create_dir(directory.join("joined")).unwrap();
    }

    // Neither writer may replace the record until both have observed the same bytes and verified contention.
    let lock = File::options().write(true).open(&sibling).unwrap();
    for holder in [0, 1] {
        let held = directory.join(format!("held-{holder}"));
        let blocked = directory.join(format!("blocked-{holder}"));
        if writer == holder {
            lock.try_lock().unwrap();
            fs::create_dir(held).unwrap();
            wait_for(&blocked);

            // Leave a partial write for the next writer to reclaim.
            fs::write(&pending, b"partial").unwrap();
            lock.unlock().unwrap();
        } else {
            wait_for(&held);
            assert!(matches!(lock.try_lock(), Err(TryLockError::WouldBlock)));
            assert_eq!(fs::read(&record).unwrap(), expected);
            fs::create_dir(blocked).unwrap();
        }

        // Exactly one writer must create each marker. Two successes or two conflicts would reuse a name.
        let won = directory.join(format!("won-{holder}"));
        let lost = directory.join(format!("lost-{holder}"));
        let replacement = [holder + 1, writer];
        match LocalFileSystem.compare_and_swap(&record, Some(&expected), &replacement) {
            Ok(()) => {
                expected = replacement;
                fs::create_dir(won).unwrap();
                wait_for(&lost);
            }
            Err(error) => {
                assert_eq!(error, CheckpointError::Conflict { path: record.display().to_string() });
                expected = [holder + 1, 1 - writer];
                fs::create_dir(lost).unwrap();
                wait_for(&won);
            }
        }
        assert_eq!(fs::read(&record).unwrap(), expected);
        assert_eq!(fs::metadata(&sibling).unwrap().len(), 0);
        assert!(!pending.try_exists().unwrap());
    }
}

#[test]
fn test_local_file_system_compare_and_swap_across_processes() {
    let directory = tempfile::tempdir().unwrap();
    let run = directory.path().join("run");
    let mut peer = Command::new(env::current_exe().unwrap())
        .args(["--ignored", "--exact", "test_local_file_system_compare_and_swap_shared"])
        .env("RYFT_LOCK_DIRECTORY", &run)
        .env("RYFT_LOCK_WRITER", "1")
        .spawn()
        .unwrap();
    run_writer(&run, 0);
    assert!(peer.wait().unwrap().success());
}

#[test]
#[ignore = "requires two writers on a shared file system"]
fn test_local_file_system_compare_and_swap_shared() {
    let directory = env::var_os("RYFT_LOCK_DIRECTORY").expect("set RYFT_LOCK_DIRECTORY to a fresh path");
    let writer = match env::var("RYFT_LOCK_WRITER").as_deref() {
        Ok("0") => 0,
        Ok("1") => 1,
        _ => panic!("set RYFT_LOCK_WRITER to 0 or 1"),
    };
    run_writer(Path::new(&directory), writer);
}
