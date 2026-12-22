# Core Integration Tests

## Validate Conditional Writes

The [locking test](test_locking.rs) checks that only one of two writers can replace the same version of a record. Each
writer takes a turn holding the lock. The other writer must see the previous record and fail to acquire that lock. After
each race, both writers check the winning bytes, the empty lock file and the removal of a partial write.

### Local Check

Run the following command from the repository root. The Windows CI job runs the same tests, including recovery after a
sharing violation and release of a lock when a process exits. It also checks concurrent edits of a checkpoint.

```sh
timeout 600 cargo test --locked -p ryft-core --lib --test test_locking -- \
    test_local_file_system_compare_and_swap test_lock_record_process_exit test_lock_error
```

### Two Clients of a Shared File System

Use two hosts with the same checkout and the NFS or SMB mount options that the writers will use. Both clients need
permission to create directories and to read, write, rename and remove files in the same scratch directory. Build on
both hosts first.

```sh
timeout 600 cargo test --locked -p ryft-core --test test_locking --no-run
```

Choose a new directory name under the scratch directory. Writer 0 creates it. Use the path to that same directory on
each client, even if the mount points differ. Set `RYFT_LOCK_WRITER` to `0` on one host and `1` on the other. Start both
commands within 90 seconds of each other.

```sh
export RYFT_LOCK_DIRECTORY=/mnt/shared/scratch/ryft-lock-run-1
export RYFT_LOCK_WRITER=0
timeout 600 cargo test --locked -p ryft-core --test test_locking -- \
    --ignored --exact test_local_file_system_compare_and_swap_shared
```

For a Windows client running writer 1 in PowerShell, use the corresponding share path. Set the job timeout to ten
minutes in the runner.

```powershell
$env:RYFT_LOCK_DIRECTORY = '\\server\share\scratch\ryft-lock-run-1'
$env:RYFT_LOCK_WRITER = '1'
cargo test --locked -p ryft-core --test test_locking -- `
    --ignored --exact test_local_file_system_compare_and_swap_shared
```

Both hosts must report one passing test. A timeout can mean that the other writer failed or that a directory change was
invisible to the other client. Check both logs before using the mount for concurrent writes. Remove the run directory
after both processes exit. Use a fresh name for each run.

A local run checks contention between processes on one host. Repeat the two-host check for each client, server and mount
configuration. The test does not cover server failover or recovery after a network partition.
