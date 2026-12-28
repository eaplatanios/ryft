# Sequence Benchmarks

Run from the repository root with the workspace Rust toolchain. The default suite needs no model files. It compares
the first and repeated calls for encoding, decoding, rendering, response parsing, alignment and annotation queries.
Enable `benchmark-allocations` to collect memory statistics for repeated calls in a separate build.

```sh
cargo bench --locked -p ryft-sequences --bench sequences
cargo bench --locked -p ryft-sequences --bench sequences --features benchmark-allocations
```

## Select a Workload

Pass positional arguments after `--` to run one case. For example, compare encoding 64 distinct documents against
encoding the same documents after a warmup pass. Capture the JSON record on standard output. The brief summary goes to
standard error.

```sh
cargo bench --locked -p ryft-sequences --bench sequences -- fresh single synthetic 64 5 > fresh.json
cargo bench --locked -p ryft-sequences --bench sequences -- repeated single synthetic 64 5 > repeated.json
cargo bench --locked -p ryft-sequences --bench sequences --features benchmark-allocations -- fresh single synthetic 64 5
cargo bench --locked -p ryft-sequences --bench sequences -- stream tekken short 1 20 parse plain irregular
cargo bench --locked -p ryft-sequences --bench sequences -- stream ranked short 1 20 parse plain irregular
cargo bench --locked -p ryft-sequences --bench sequences -- fresh synthetic multilingual 1 5 literal aligned
cargo bench --locked -p ryft-sequences --bench sequences -- batch ranked synthetic 64 5 parse aligned
cargo bench --locked -p ryft-sequences --bench sequences --features parallel -- \
    batch ranked synthetic 64 5 parse aligned word 4
```

The first three arguments are required. Supply all preceding arguments to change an optional one.

| Argument   | Values                                                                                                 |
| ---------- | ------------------------------------------------------------------------------------------------------ |
| Operation  | `load`, `first`, `fresh`, `repeated`, `mixed`, `stream` or `batch`                                     |
| Model      | `synthetic`, `single`, `double`, `triple`, `unbounded`, `tekken`, `ranked` or an absolute file path    |
| Corpus     | `synthetic`, `short`, `multilingual`, `long`, `digits`, `empty` or an absolute path to a local file    |
| Documents  | Defaults to 64 for `synthetic`, all documents for a local file and one otherwise                       |
| Trials     | Positive integer, default 5                                                                            |
| Mode       | `literal` (default) or `parse`                                                                         |
| Output     | `plain` (default) or `aligned`. Loading and streaming support only `plain`                             |
| Chunks     | `word` (default), `scalar`, `fixed` (128 scalars) or `irregular` (1, 17, 3, 251, 32 scalar cycle)      |
| Workers    | Omit for serial execution. A positive count selects a worker pool for `batch` with `parallel` enabled   |

The `synthetic` model is the default suite's byte-level tokenizer. The four digit variants add direct matches for `11`,
`111` and `1111` and use CL100K splitting with a digit limit of one, two, three or any number. The `tekken` and `ranked`
models share a byte vocabulary, a pattern and one special token. The first loads Tekken JSON and the second passes the
same inputs directly to `BytePairEncodingTokenizer::from_ranks`. A local model named `tekken.json` uses the Tekken
loader. Other paths use the Hugging Face loader. The benchmark never downloads a file or modifies its contents.

The synthetic corpus uses a deterministic sequence of indexed identifiers alongside code, multilingual text and special
tokens. The other built-in corpora repeat a fixed document. A local `.json` corpus holds a JSON array of UTF-8 strings,
one per document, including empty strings. Other corpus paths supply one UTF-8 document. A count selects the first
documents in order. To compare source trees, save an array in sorted path order before editing, record the paths and
revisions, and reuse that array for both binaries.

## Read the Results

Each trial starts with a new tokenizer except when measuring batches. `load` measures construction from preloaded JSON,
ignores the corpus and reports the definition size. For `ranked` it measures construction from prepared vectors and
counts the bytes of the pattern, ordinary entries and special strings. Compare construction times directly because the
byte counts differ.

`first` encodes just the first document. `fresh` visits each document once. `repeated` runs an untimed encoding pass on
the same tokenizer first. Use one document for a fully repeated input. Large corpora can evict entries during the
warmup. `mixed` warms up on “Hello there” and replaces every other document with that prompt, beginning with the first.
`stream` concatenates the documents without separators, then encodes one continuous stream. The other operations treat
each document independently. The benchmark compares ordinary and aligned IDs on a separate tokenizer before measuring
encoding. It also checks the concatenated stream output.

`batch` reuses one tokenizer and one encoder. The chunk selector serves as a placeholder before the worker count. The
timing build records pool construction in `pool_startup_ns` when workers are requested. It records the first call in
`first_batch_ns` and checks its IDs, offsets, document slices and any local alignments against independent encodings.
The remaining trials include dispatch, encoding and final assembly in document order. Compare them with `repeated` on
the same corpus to measure the cost of a warmed loop. Use `fresh` for a comparison with the first batch. The `threads`
field gives the requested pool size or one for serial execution. The encoder can run small or skewed batches serially
even when a pool is available.

The JSON record includes the arguments, generator version and base64-encoded SHA-256 digests of the model and ordered
documents. Both ranked models use the same Tekken definition for the model digest. For encoding, `token_ids_sha256`
covers each document's token count followed by its IDs as little-endian 64-bit integers, computed before timing.
Repeated byte and document counts exclude the first occurrence of each distinct document. The timer covers encoding and
output construction through the final result, excluding destruction. Throughput uses decimal MB and the median trial
time. For small calls, use many trials for latency percentiles and multiple copies of the short document for throughput.
With five trials the 95th percentile is just the slowest pass. Streaming records time to first non-empty output in
separate trials. A null sample means there was no output. The longest suffix after the last emitted token bounds pending
input from above because a pattern may drop text.

The allocation build counts allocations and reallocations, peak live bytes above the starting size, bytes released by
dropping the result and net growth after dropping it. Growth can be negative if a cache evicts data or if dropping the
ranked tokenizer frees the input vectors. The `pool_startup_memory` and `first_batch_memory` records keep their results
alive, so growth includes the pool and the first batch respectively. Compare the timing builds separately from these
instrumented runs. Alternate the two binaries on the same inputs, save raw samples and record the compiler, machine,
flags, lockfile, model revision and any local fixture transformations with the results.
