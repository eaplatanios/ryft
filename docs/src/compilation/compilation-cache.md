# Compilation Cache

Compiling a function with XLA can take longer than running it. A session keeps recently compiled executables in its
_compilation cache_ so that another dispatcher in the same session can reuse them. A _disk cache_ adds a persistent
level below the in-memory cache. A later process can then restore an executable instead of compiling the program again.

This chapter separates the two kinds of reuse. You will run one program that computes the energy of a signal with two
dispatchers, writes the executable to a disk cache and then starts itself as a second process that restores it. The
statistics it prints show where each executable came from. The chapter assumes that you know the dispatchers, hits and
misses of [Just-In-Time Compilation](just-in-time-compilation.md) and applies to the XLA backend only.

## Example

Use `ryft` with its `xla` feature and `tempfile` for a fresh cache directory. For a persistent hit, both processes must
have access to the same signing key on Unix, as [Trusted Storage](#trusted-storage) explains.

```toml
{{#include ../../generated/compilation-cache-processes.toml}}
```

The program removes its temporary directory at the end. On Unix, Ryft creates a private signing key at
`~/.ryft/cache.key` if needed. That key survives the run so that other processes can use the cache.

```rust
{{#include ../../examples/compilation_cache/processes.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/compilation_cache/processes.rs:run}}

{{#include ../../examples/compilation_cache/processes.rs:main}}
```

Run `cargo run` and compare the `session cache` lines. With a shared signing key, the second process reuses the first
process's executable. Otherwise both processes report `persistent hits = 0, compilations = 1`.

```text
{{#include ../../examples/compilation_cache/processes_output.txt}}
```

## How the Cache Works

### Reuse in One Process

Each dispatcher keeps its own versions. The first call of each dispatcher is a miss and the second is a hit, so the
statistics of both dispatchers are the same in both processes. A miss does not mean a compilation, though, as [Dispatch
Misses and XLA Compilations](just-in-time-compilation.md#dispatch-misses-and-xla-compilations) showed. On a miss, the
dispatcher traces and lowers the function and asks the session for an executable. The session looks the program up by
its [`CompilationKey`](../api/ryft_xla/compilation/keys/struct.CompilationKey.html), which covers the complete StableHLO
program together with its compilation options, input and output types and devices.

In the first process, the first dispatcher finds nothing and the session compiles the program, which is the one
compilation in the output. The second dispatcher traces the same function and produces the same key, so the session
returns the executable it already holds. That is the one memory hit, and the two specializations share one executable.

The session's [`compilation_cache()`](../api/ryft_xla/sessions/struct.Session.html#method.compilation_cache) returns
the cache that all handles of the session share, and its
[`statistics()`](../api/ryft/struct.CompilationCacheStatistics.html) count memory hits, persistent hits, compilations
and the time spent in each. The in-memory cache keeps up to 8,192 executables by default, and
[`Session::clear_cache`](../api/ryft_xla/sessions/struct.Session.html#method.clear_cache) empties it without touching
the disk.

### A Persistent Hit in Another Process

The first session writes each new executable through to the disk cache, as a compressed file named after the SHA-256
digest of its persistent key with the extension `.executable`. The program counts one such file before it starts the
second process.

The second process builds its session with
[`disk_cache_from_env()`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.disk_cache_from_env), which reads
the directory from `RYFT_COMPILATION_CACHE_DIR`, and the first process set that variable for it. Its in-memory cache
starts empty, so the first dispatcher's request misses in memory. The session then finds the entry on disk, checks
it, and restores the executable without compiling. The output reports one persistent hit and no compilations. The
second dispatcher hits in memory, as it did in the first process.

To see the write threshold at work, remove `.with_write_thresholds(Duration::ZERO, 0)` and the import of `Duration`. If
`energy` compiles in less than the default threshold of one second, the first process reports `executables on disk = 0`
and the second process compiles again. A slower compilation can still produce a persistent hit. Restore the zero
thresholds before trying the next experiment.

## Cache Settings

| Setting | Effect |
|---|---|
| [`SessionBuilder::disk_cache(cache)`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.disk_cache) | Writes new executables through to `cache` and restores them from it. |
| [`SessionBuilder::disk_cache_from_env()`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.disk_cache_from_env) | Opens the directory in `RYFT_COMPILATION_CACHE_DIR` when the session is built, or keeps the cache in memory when neither directory is set. An invalid location or a remote directory without a local one makes `build` return `Error::Io`. |
| [`DiskCache::open(directory)`](../api/ryft/struct.DiskCache.html#method.open) | Creates the directory if needed. The cache has no size limit. |
| [`DiskCache::with_max_bytes(directory, bytes)`](../api/ryft/struct.DiskCache.html#method.with_max_bytes) or `RYFT_COMPILATION_CACHE_MAX_BYTES` | Evicts the least recently used entries after a write that brings the cache above `bytes`. Reads and writes both count as uses. |
| [`DiskCache::with_write_thresholds(duration, size)`](../api/ryft/struct.DiskCache.html#method.with_write_thresholds) | Writes only executables that took at least `duration` to compile and whose serialized size is at least `size` bytes. The defaults are one second and zero bytes. Reads are not affected. |
| [`DiskCache::with_remote_directory(directory)`](../api/ryft/struct.DiskCache.html#method.with_remote_directory) or `RYFT_COMPILATION_CACHE_REMOTE_DIR` | Shares the entries through a second directory, such as `s3://bucket/compilations`. See [Sharing Entries Between Machines](#sharing-entries-between-machines). |
| [`DiskCache::with_key_file(path)`](../api/ryft/struct.DiskCache.html#method.with_key_file) or `RYFT_COMPILATION_CACHE_KEY_FILE` | Signs and checks entries with the key in the file at `path` in place of `~/.ryft/cache.key`. See [Trusted Storage](#trusted-storage). |
| [`SessionBuilder::compilation_cache(cache)`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.compilation_cache) | Replaces the in-memory cache, for example with one of another [capacity](../api/ryft/struct.CompilationCache.html#method.with_capacity) or with an [event reporter](../api/ryft/struct.CompilationCache.html#method.with_event_reporter) that receives every lookup, compilation and write. |

Compiled Triton and cuTile kernels are stored in the same directory as auxiliary entries of at most 64 MiB, and a
change to the surrounding program can reuse a stored kernel. The
[XLA README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#reusing-compilations-across-processes)
describes that path. This guide did not check it.

## Compatibility Checks

An executable is only valid for the program, compiler and devices it was compiled for, so the persistent key records
all of them:

- the digest of the StableHLO module without its debug locations, and the compilation options,
- the input and output types and the mapping between program values and executable arguments,
- the mesh and the device assignment, by position where the platform can run an executable on other devices of the
  same kinds,
- the PJRT platform name and version and the kinds of the devices,
- the `ryft-xla` package version, the OpenXLA and JAX revisions, the number of the native build and the canonical form
  of `XLA_FLAGS`.

On CPU, CUDA and ROCm, a change in device IDs alone can still give a persistent hit. The device kinds must match at each
position in the mesh. When the session loads the executable, PJRT binds it to the devices of the new request. On other
platforms, the device IDs must also match.

Before loading an executable, the session checks the recorded metadata against its own target and the requested program.
A mismatch, a failed checksum or a failed authentication counts as a miss. The session compiles the program as if there
were no entry. The `persistent_errors` statistic counts read and write failures.

## Invalidation

Start with `XLA_FLAGS` unset. Add `.env("XLA_FLAGS", "--xla_cpu_enable_fast_math=true")` just before `.status()?` in the
command that starts the second process. Predict whether the second process will reuse the executable. Fast math can
change the code XLA generates, so the flag changes the key. The second process reports
`persistent hits = 0, compilations = 1` even though the first executable is still on disk.

Now replace that added call with `.env("XLA_FLAGS", "--xla_dump_to=dumps")`. The child runs in the temporary directory,
so any dumps go there. The second process can reuse the executable and reports one persistent hit. Ryft sorts the flags
and filters out diagnostic settings such as the dump path. It also omits the corresponding option overrides from the
persistent key. [Configuration Flags](../xla/configuration-flags.md) shows why an override can still cause a miss in
memory.

Local changes to Ryft can leave the package version, both upstream revisions and the build number unchanged. Use a
fresh cache directory when testing such changes or when you need XLA to compile again. Old entries stay on disk until
you delete them or the cache evicts them. Set a size limit with `with_max_bytes` to evict old entries automatically.
`Session::clear_cache` leaves the disk cache intact.

## Trusted Storage

A cached executable is native code that the session loads and runs, so the cache must not accept entries from someone
else. On Unix, Ryft creates a random key in `~/.ryft/cache.key` the first time it needs one, and it signs every
executable it writes with HMAC-SHA-256 over the purpose of the entry, its compilation key and its contents. The
`~/.ryft` directory must have mode `0700` and the key mode `0600`, and the key must not live inside the cache directory.
Ryft checks that you own the home directory and that neither the group nor other users can write to it. An entry without
a valid signature, a modified entry and an entry signed with another key are all misses. If the key cannot be created or
read, the session still compiles, but it does not restore executables from the disk.

The signature only proves that a process with your key wrote the entry. It does not encrypt the code, and it does not
cover tuning or profiling records. Keep the home directory and the key private, and put the cache in a directory that
only you can write. Platforms other than Unix have no key store, so their sessions do not restore executables from a
disk cache.

To share a key, put the same 32 random bytes in a private file on each machine and set
`RYFT_COMPILATION_CACHE_KEY_FILE` to its path. Use a regular file that you own outside the local cache directory,
with mode `0600`. Anyone with the key can supply native code that your processes run. An explicit key file that is
unreadable, insecure or the wrong size makes the session build fail. Only Unix supports explicit key files.

## Sharing Entries Between Machines

A remote directory lets several machines reuse the same executables. On a local miss, the cache checks the remote
directory and keeps a local copy of any entry it downloads. If both lookups miss, the session compiles the program.
New entries that meet the [write thresholds](../api/ryft/struct.DiskCache.html#method.with_write_thresholds) go to
both directories. Adding a remote directory does not upload existing local entries.

For Amazon S3, enable the `s3` feature of `ryft` and build the session with `disk_cache_from_env()`. The bucket must
exist. Create the key once and copy it privately to every machine.

```bash
(set -C && umask 077 && head -c 32 /dev/urandom > "$HOME/compilations.key")
```

Set these variables before starting each process, substituting your bucket and region.

```bash
export RYFT_COMPILATION_CACHE_DIR="$HOME/.cache/compilations"
export RYFT_COMPILATION_CACHE_REMOTE_DIR=s3://bucket/compilations
export RYFT_COMPILATION_CACHE_KEY_FILE="$HOME/compilations.key"
export AWS_REGION=us-east-1
```

[`FileSystemPath::parse`](../api/ryft_core/filesystems/struct.FileSystemPath.html#method.parse) lists the supported
locations and credentials. For S3, grant `s3:GetObject` and `s3:ListBucket` for lookups and `s3:PutObject` for uploads.
Without `s3:ListBucket`, S3 reports a missing entry as a failure and the cache stops using the remote directory.

All machines need the same key. After a key change, a local entry with an old signature triggers recompilation even
if the remote directory already has a replacement. Start with a fresh local directory to reuse those replacements.
[Compatibility Checks](#compatibility-checks) apply to remote entries as well, so a job on two nodes does not reuse an
executable that was compiled for one node.

Tuning and profiling records are shared as well. They have no signature, so only let people whom you trust write to the
bucket.

Remote I/O failures never fail a compilation. For executables, the `persistent_errors` statistic counts them and an
[event reporter](../api/ryft/struct.CompilationCache.html#method.with_event_reporter) receives the error messages.
If a lookup cannot reach the remote directory, that cache stops sending requests. A failed upload alone leaves
lookups enabled. Time spent waiting for lookups counts against the kernel tuning budget. The cache size limit applies
only to the local directory. Use a bucket lifecycle rule to delete old entries.

## Further Examples

- [Exporting Functions](exporting-functions.md) serializes a portable StableHLO module that a compatible consumer can
  compile for its own devices.
- [Dynamic Shapes and Padding](dynamic-shapes-and-padding.md) reduces the number of distinct programs, and with it the
  number of cache entries, for inputs of variable length.
- [`DiskCache`](../api/ryft/struct.DiskCache.html) documents the format of the entries and the eviction rules.
