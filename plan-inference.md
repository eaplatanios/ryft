# Ryft inference engine

Build one embedded Rust engine for interactive deployment and reinforcement learning (RL). The first milestone
loads the released Inkling 2 Mini checkpoint, streams text from text and image prompts, and returns action scores
that a learner can replay. A reduced model closes the training loop alongside checkpoint bring-up.

[Architecture](#5-target-system-architecture) · [Sequence state](#7-core-domain-model) ·
[Scheduling](#9-scheduler-design) · [Execution](#10-execution-profiles-and-xla-strategy) ·
[RL](#13-rl-and-agentic-integration)

[Milestones](#17-first-milestone-and-execution-plan) · [Benchmarks](#18-benchmark-and-acceptance-strategy) ·
[Size estimate](#21-implementation-size-estimate) · [Model inventory](plan-inkling-2-mini.md) ·
[Kernel readiness](#kernel-readiness-for-m1) · [Kernel comparison](#service-qualification-for-the-kernel-comparison) ·
[Post-M1 kernel work](#post-m1-kernel-optimization)

## 1. Architecture decision

Use one host scheduler, one sequence-state service and a bounded family of compiled Ryft/XLA steps. The host
admits work, reserves state, publishes results and installs policies. Keep weights, active metadata, page tables,
routing and next-token feedback on device. Pass actual lengths, page IDs and active rows as data. Reuse Ryft's
kernel infrastructure to specialize a step for its platform and workload.

Share the model definition, logical parameters and scoring semantics. Training can differentiate the full-sequence
model. Serving binds packed weights and advances one or more input tokens per sequence. Specialize decode, prefill
and verification independently behind that operation. The scheduler sees a costed catalog of warmed profiles.
It never needs a model's layer graph or a provider's page addresses.

| Decision | Interactive deployment | RL rollouts |
|---|---|---|
| Admit | Session with deadlines and a continuation budget | Trajectory or group with credits and a lag bound |
| Schedule | Protect first-token and next-token deadlines | Finish usable groups before they become stale |
| Publish | Contiguous accepted output with a resumable cursor | Actions with the exact context and behavior policy that produced them |
| Optimize | Sessions meeting latency objectives per GPU-second | Time to consume a fixed number of groups and useful actions per GPU-second |

Keep separate admission queues. Share a launch only when its semantics, memory and deadline budget fit both.
Compare shared batches with dedicated replicas under equal total resources. Reward, filtering, loss and the
decision to consume a rollout belong to the learner.

Start with one worker handling both prefill and decode. Use serialized execution without graph capture. Prove
packed expert dispatch, selected-row scoring and the state update path on the target accelerator before committing
to a layout. A model step can complete on device while a row is still ineligible for publication. Track those
decisions separately through cancellation, forks, handoff and policy changes.

## 2. Goals and non-goals

### Goals

- One model definition with a common parameter schema and distinct training and packed serving representations.
- An embedded Rust API with no network server or Python process required.
- An optional production server with streaming OpenAI-compatible APIs and a lower-level binary/Rust protocol.
- Continuous batching, chunked prefill, prefix reuse, preemption, cancellation, and explicit SLO-aware scheduling.
- Efficient paged persistent state with safe fork, commit, rollback, pause, resume, eviction, and transfer.
- Aggregated and prefill/decode-disaggregated execution chosen per request from measured load, uncached prompt
  length and transfer cost, with aggregated execution as the default.
- Tensor, pipeline, expert, context, data, and attention parallelism without hand-written communication in each model.
- Capability-selected portable and platform-specific kernels with correctness references and reproducible autotuning.
- Versioned rollouts with action-level provenance, explicit reproducibility modes and bounded lag at consumption.
- Quantization, structured generation, speculative decoding, LoRA/adapters, multimodality, and hybrid sequence models.
- Production observability, overload behavior, graceful draining, hot model lifecycle, and failure containment.
- Inkling 2 Mini as the first production model, with reduced fixtures for CI and the published mixed-format
  checkpoint, a text prompt and an image-conditioned prompt required for milestone acceptance.

### Non-goals for the first usable release

- Supporting every Hugging Face architecture, accelerator, quantization, and decoding feature.
- Peak 1,048,576-token operation, DSpark and distributed serving in the first engine milestone. The training
  workstream supplies the shared model, importer and scorer from the start.
- Replacing Kubernetes, a cluster scheduler, or an RL training framework.
- Inventing all GPU kernels in Ryft before using proven vendor/community kernels behind stable interfaces.
- Using bounded-dynamic XLA values on the decode hot path where they introduce synchronization or multi-device limits.
- Making Rust or XLA an externally visible requirement of the serving protocol.
- Claiming performance leadership without reproducible SLO-constrained comparisons.

## 3. What the leading systems teach us

Use published results to choose experiments. Models, hardware, request distributions, features and service-level
objectives (SLOs) differ across reports. Use the [registered workload](#18-benchmark-and-acceptance-strategy).

| System | Ideas Ryft should adopt | Boundary or caution |
|---|---|---|
| vLLM | Paged KV allocation; continuous iteration-level scheduling; a unified computed-token/required-token model; chunked prefill; prefix caching; preemption; broad APIs and model coverage. Its V1 rewrite also demonstrates the cost of adding features without a coherent scheduler/cache core. | The original PagedAttention paper's 2–4x result is against 2023 systems. Python is still prominent in the control plane, though async scheduling and graphs hide much of that cost. |
| SGLang | RadixAttention; cache-aware scheduling; frontend/runtime co-design for agentic multi-call workloads; grammar compilation and deterministic-span fast forwarding; speculative decoding; overlap; RL refit support. | Cache locality must be balanced against fairness and deadlines. Its largest gains occur on workloads rich in reusable prefixes or structured generation, not universally. |
| SGLang-JAX | JIT-compiled model execution, Pallas kernels, sharding, and a dynamic serving scheduler demonstrate that compiler-backed serving already exists. | Its documented primary platform is TPU; CUDA validation is limited. Use it as an architectural comparison and a baseline where validated, not as evidence that Ryft's CUDA integration is already solved. |
| TensorRT-LLM | The deepest feature stack on NVIDIA: packed in-flight batching, paged/radix KV reuse, priority eviction, host/disk offload, graph buckets, overlap, P/D transfer, TP/PP/EP/attention-DP, low-bit paths, adapters, and many speculative modes. | NVIDIA-specific, integration-heavy, and constrained by a large feature-combination matrix. It proves that feature composition is as hard as individual features. |
| TokenSpeed | Local-SPMD placement annotations; an explicit typed scheduler FSM; strict KV ownership; a clean kernel registry; a first-class long-context agentic workload; aggressive host/device overlap. Its May 2026 preview reports workload-specific wins against TensorRT-LLM on B200. | It is new and explicitly preview-quality. Its execution layer remains mostly Python, and its performance claims are narrow and self-reported. It is a design peer to learn from, not yet a production baseline to assume. |
| NVIDIA Dynamo | Separate request, control, and state/event planes; Rust distributed runtime; KV-aware routing; topology-aware P/D planning; multi-tier state; transfer abstraction; draining and failure-aware orchestration. | Dynamo orchestrates vLLM/SGLang/TensorRT-LLM rather than replacing their model executors. It also shows that Rust alone is not a unique moat. |
| FlashInfer | A serving-specific kernel library with paged/ragged/mixed attention, multiple implementations per operation, JIT artifacts, sampling, quantized GEMM/MoE, standalone numerics, benchmarking, and automatic backend choice. | Ryft needs a stable kernel problem/trait interface and can initially wrap proven implementations; generic XLA fusion alone will not consistently match specialist kernels. |
| DeepSpeed-FastGen | Token-budget scheduling and Dynamic SplitFuse/chunked prefill as a way to combine long prefills with latency-sensitive decode. | Historical comparisons use older vLLM versions. The durable lesson is token-level resource scheduling. |
| MLC-LLM | Compiler-generated model libraries, JIT/AOT packaging, one portable runtime across server and local platforms, and programmable sub-request orchestration. | Strong portability precedent; less complete as a large distributed serving control plane. |
| TGI | Rust request router, explicit router/model-server split, streaming, batching, metrics, and a clean production API boundary. | The project is now in maintenance mode and recommends engines such as vLLM/SGLang for new deployments. |
| llama.cpp | Dependency-light embedding, simple server APIs, broad local hardware support, GGUF, aggressive weight/KV quantization, prompt caching, grammars, and CPU/GPU hybrid placement. | Optimize Ryft's ergonomics against it, but do not copy a local-first execution architecture for cluster serving. |

### SkySynth and ZML/LLMD: implications for this plan

SkySynth is a synthesis workflow, not a released general-purpose inference runtime. Its reported 2.2x result concerns
Qwen3-4B on one L4 with heavily shared long prefixes. The inspected public example pins two 24,576-token roots with
32 branches each, warms the roots outside timing, and uses random token prompts. Its published evaluator and task
specification do not include the generated engine or sufficient baseline artifacts to reproduce the headline result.
Treat this as motivation for shared-prefix decode experiments, not a Ryft target or evidence of general superiority.

The important mechanism is grouped cascade attention: prefix caching avoids repeated prefill and duplicate storage,
whereas grouping queries can also avoid repeatedly reading shared prefix KV during decode. Hydragen explains this
mechanism; FlashInfer already exposes cascade primitives. Baselines must enable their applicable optimized paths.
SkySynth's reported evaluator failures also motivate correctness tests on the actual long-context optimized path and
independent checks of token accounting and first-token delivery.

ZML/LLMD is a close compiler-backed architectural peer. Its alpha advertises five accelerator targets, Gemma DFlash,
and direct remote model loading. These are useful directions, but neither platform coverage nor its up-to-10x per-user
DFlash claim establishes comparative SLO goodput. The launch tables lack a matched non-speculative comparison and a
complete workload/configuration manifest. Add it as an optional measured peer when a pinned artifact supports our
contract; retain the established baselines. This plan takes parallel-draft capability, bounded model loading,
deployment artifacts, and startup/streaming measurements from it. They do not expand the initial hardware scope.
The pinned ZML source revision contains compiler and loading infrastructure, but no LLMD server or DFlash
implementation; its LLM CLI is not evidence for the server's scheduling or feature-combination correctness.

### DeepInfer: execution mechanisms and release boundary

This plan evaluates DeepInfer at `774ce244b87cc0eb8d4b94ab9f5de2ab22049f01`. The release supports
DeepSeek-V4.1-Flash offline execution on NVIDIA SM100 and Ascend 950; the complete cache service, stage disaggregation,
and replica load balancing are not included. Its published prefill/decode curves use different deployments: four and
64 SM100 GPUs respectively. These are specialized execution measurements, not a matched serving comparison with Ryft.

This plan takes confidence-aware verification budgets, explicit exact-versus-approximate state reconstruction,
time-budgeted scheduling, and topology-aware MoE experiments from it. They fit the async execution, portable provider,
numerical contract, and state-service designs here. DeepInfer's deployment guidance also motivates measuring cache
lookup/fetch costs independently and comparing locality routing with shared storage. Its companion `deepseek-recipe`
illustrates a separate protocol/conversation/token adapter boundary. Use those mechanisms where the measured Mini workload and deployment topology justify them.

### Baseten DeepSeek Ultrafast and the cost of a decode step

Baseten's release specializes Rust and CUDA for DeepSeek-V4.1-Flash on Blackwell. Baseten reports 2,060
output tokens/s on eight B300s at 2.71 ms per speculative verification step and about 5.6 emitted tokens/step. The
decode test used one coding prompt with thinking disabled. A separate eight-GPU prefill processed 1M tokens in
11.7 seconds. The public server runs one generation job per rank group at a time, fixes temperature and top-p at
one, and rejects logprob requests. Use the release to study single-stream latency. Establish Mini throughput under
concurrent arrivals and rollout scoring independently. The source is published under the Elastic License 2.0, which
restricts providing its functionality as a managed service. Plan independent Ryft implementations.
[Benchmark and method](https://github.com/basetenlabs/deepseek-ultrafast/blob/76766a97308bfd1658fb055e835d0f92de737dc3/README.md)
· [Worker loop](https://github.com/basetenlabs/deepseek-ultrafast/blob/76766a97308bfd1658fb055e835d0f92de737dc3/crates/server/src/engine.rs#L205-L213)
· [Server contract](https://github.com/basetenlabs/deepseek-ultrafast/blob/76766a97308bfd1658fb055e835d0f92de737dc3/docs/SERVER.md)
· [License](https://github.com/basetenlabs/deepseek-ultrafast/blob/76766a97308bfd1658fb055e835d0f92de737dc3/LICENSE)

- **Launches.** Baseten's separate optimization report describes fusion, CUDA Programmatic Dependent Launch (PDL),
  and breaking variable-length prefill into capturable segments in SGLang. For each Mini profile, compare ordinary
  compiled execution, full fixed-shape decode replay, and prefill segments split where attention metadata changes.
  Try PDL only inside a provider that controls both kernels and their data dependency. Measure GPU idle time, launches,
  workspace, TTFT, and inter-token stalls. Keep the simplest path that improves end-to-end performance. When adding a
  drafter, report step time and verified tokens emitted per step separately from output rate and streaming burst size.
  [Baseten optimization report](https://www.baseten.co/blog/how-to-make-flash-models-even-faster-optimizing-deepseek-v41-flash-1017-fast/)
- **Resuming a conversation on another replica.** Ultrafast retains compressed DeepSeek state in host memory.
  Redis records ownership with restart epochs, and replicas fetch compatible snapshots over host-to-host RDMA.
  For Mini, measure the actual bytes for full-attention prefixes, local windows and convolution history. At readmission,
  compare owner queue delay, remote lookup and transfer plus device upload, and local replay. Validate prefix identity,
  state format, policy revision and ownership epoch before installing fetched state. Inject stale directory entries,
  partial transfers and departed owners. A cache miss must permit replay from the recorded inputs. Enable transfer
  only on measured wins after accounting for congestion and tail latency.
  [Cache protocol](https://github.com/basetenlabs/deepseek-ultrafast/blob/76766a97308bfd1658fb055e835d0f92de737dc3/docs/SERVER.md)

### A numerical contract for the rollout and learner

Google's Tunix prototype compared the sampled action's logprob at identical weights across incremental
decode, serving prefill and the differentiated trainer forward. Its bitwise result covers Qwen3-8B on 64 v5p TPU
chips, with MoE support under development. The technique fixes accumulation, casts, cross-shard summation and the
scoring tail, then supplies backward rules for the shared forward. Baseten's Serverless Loops separately demonstrates
publishing a trained adapter to both a sampler and a production endpoint, with an end-to-end RL evaluation alongside
numerical tests. These sources motivate two implementation gates.
[Tunix alignment method and evaluation](https://developers.googleblog.com/unlocking-stable-on-policy-rl-on-tpu-with-bitwise-zero-traininference-mismatch/)
· [Serverless Loops](https://www.baseten.co/blog/introducing-serverless-loops/)

1. Replay the exact recorded action and preceding token IDs, image inputs and masks through all three paths at one
   immutable policy revision. Compare raw model and transformed behavior logprobs separately, including across mixed
   batches, prefill chunks and cache hits. Record the first divergent layer, loop visit and expert choice. Offer a
   bitwise mode only for a kernel and topology combination that passes byte comparisons. Report measured logprob error
   and performance for each other supported mode. Measure weight lag separately by replaying the same actions under
   the learner's current revision.
2. Make a trainer update produce a typed snapshot with an immutable base and adapter or full-weight revision. Stage
   and validate it on all participating workers before publishing. Test rollback after a partial install, old sessions
   continuing on their pinned policy, and a new session seeing the updated weights. Measure time from optimizer step
   to consumption of a fixed cohort of rollout groups and useful action tokens per GPU-second under a lag bound.

### Disaggregated serving

- **Reserve at the receiver and lease at the source.** Support both pull and push transports. A heartbeat
  can renew a reservation. Only completion of outstanding accesses permits buffer reuse. Measure the
  cost of retaining both copies while decode waits.
  [vLLM lease design](https://docs.vllm.ai/en/latest/design/nixl_kv_cache_lease/) · [NIXL connector](https://docs.vllm.ai/en/latest/features/nixl_connector_usage/) · [TensorRT-LLM transfer](https://nvidia.github.io/TensorRT-LLM/1.4.0rc1/developer-guide/kv-transfer.html)
- **Route each turn using the uncached work.** Dynamo's conditional disaggregation uses uncached length, load and
  decode capacity. The decode worker may already hold most of a later turn. Compare the cost of local append with
  fetching that state for remote prefill and returning the result. Fit thresholds to the actual fabric and workload.
  [Dynamo](https://docs.nvidia.com/dynamo/latest/advanced-customizations/conditional-disaggregation) · [PPD](https://arxiv.org/abs/2603.13358) · [ConServe](https://arxiv.org/abs/2606.01839) · [vLLM deployment examples](https://vllm.ai/blog/2026-09-29-disaggregated-serving-guide)
- **Distinguish transfer readiness from resumability.** vLLM's Mooncake connector supports layer-wise transfer
  during prefill, with different readiness for full attention and bounded or recurrent state. For Mini, repeated
  visits to one layer produce different histories. Track each logical visit's dependencies. Start with a complete
  bundle and enable overlap only after measuring transfer on the critical path.
  [Mooncake connector](https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/)

### Speculative decoding under load

- **Verification cost decides the outcome under load.** Two studies find that target verification dominates
  and that real speedups fall well below acceptance-rate arithmetic. vLLM's GPU suffix decoding reports 1.04x over
  no speculation at 256 concurrent requests, where its CPU predecessor reached 0.84x, and 1.47x on RL rollouts. It
  pads every draft to a fixed width for graph capture and trims the verified slots with smoothed acceptance counters.
  Its post recommends disabling the shared corpus and adaptive verification when seeded sampling must reproduce.
  [vLLM GPU suffix decoding](https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2) · [Performance or Illusion?](https://arxiv.org/abs/2601.11580) · [When Does Better Acceptance Pay?](https://arxiv.org/abs/2610.24993)
- **Overlap can reduce host stalls.** SGLang's second speculation runtime hides host cleanup and KV allocation
  behind device work and reports 33% more throughput at concurrency 32. Start with chains and qualify trees
  independently.
  [SGLang Spec V2 and DFlash](https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/)
- **Block drafters have different costs.** DFlash proposes a block from target features in one pass. Account
  for a sequential correction head separately when a model requires one. SGLang projects target features into
  draft KV immediately, which avoids a persistent latent feature buffer.
  [DFlash](https://arxiv.org/abs/2602.06036)
- **Match the verifier to the proposal.** Block verification improves expected acceptance under the paper's
  assumptions. A deterministic suffix has a different opportunity for improvement from a stochastic chain.
  Compare end-to-end cost including the additional distributions that must be retained or recomputed.
  [Block verification](https://arxiv.org/html/2403.10444v3)
- **Each verification row needs its own history.** Processors can depend on earlier proposed tokens. Reading
  future tokens, omitting the hypothetical prefix or publishing tentative state can all change the distribution.
  A grammar may admit more than one tokenization of forced text.
  [Processor contracts](https://arxiv.org/html/2611.04042v1#S3) · [Grammar as a drafter](https://arxiv.org/abs/2611.28349)
- **Refits affect acceptance.** Measure how quickly a learned drafter loses accuracy after an update. A suffix
  index over authorized histories provides a baseline without drafter weights.
- **Sampling can be coupled across drafters.** With identical target logits and a stable draw mapping, Gumbel
  coupling can preserve target draws across draft lengths. It cannot compensate for a change in target arithmetic.
  LLM-42 explores fixed-shape verification and rollback for requests that need reproducibility.
  [Drafter-invariant speculation](https://arxiv.org/abs/2408.07978) · [LLM-42](https://arxiv.org/abs/2601.17768)

### Decode kernels, state formats, agent workloads and isolation

- **Megakernels ship for small-batch decode.** Cohere runs a whole decode step of a 30B MoE as one persistent kernel
  on one H100 and reports 1.25x to 1.41x end to end over vLLM. It covers decode only, batches of at most eight and
  one GPU, and it pauses when batch membership changes. The Mirage persistent kernel appeared at OSDI 2026.
  Treat a megakernel as a provider-owned region with declared limits.
  [Cohere megakernels](https://cohere.com/blog/megakernels) · [Mirage at OSDI](https://www.usenix.org/conference/osdi26/presentation/cheng)
- **Low-bit state is ordinary.** vLLM 0.32 to 0.34 shipped NVFP4 and FP8 KV and ties the draft KV dtype to the
  target's. SGLang's HiSparse keeps the full KV of sparse-attention models in host memory with a hot buffer on
  device, and a kernel fetches the top-k misses inside the step. Offload is then part of attention. A cache tier
  alone cannot express it.
  [vLLM releases](https://github.com/vllm-project/vllm/releases) · [SGLang HiSparse](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse)
- **Production agent traces exist.** A study of 13M coding-agent sessions reports about 90% prefix hits within a
  turn and about 55% across turns. Context compaction and model switches cause most of the loss, and idle gaps at
  turn boundaries last minutes. TraceLab released about 4.3k sessions. Continuum pins state across a tool call for
  a time computed from reload cost and queueing delay.
  [Copilot at production scale](https://www.microsoft.com/en-us/research/publication/agentic-coding-in-the-wild-characterizing-github-copilot-at-production-scale/) · [TraceLab](https://arxiv.org/abs/2606.30560) · [Continuum](https://arxiv.org/abs/2511.02230)
- **Routers accept hints that engines mostly ignore.** Dynamo accepts priority, predicted output length and a request
  to warm a prefix before a tool result returns. Only priority reaches an engine today. Pinning and session
  identifiers are listed as future work.
  [Dynamo agent hints](https://docs.dynamo.nvidia.com/dynamo/dev/digest/agentic-inference)
- **A shared prefix cache is a timing oracle.** vLLM mixes a per-request salt into the first block hash and warns
  against non-cryptographic hashes. The issue has a CVE.
  [vLLM prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html) · [CVE-2025-46570](https://osv.dev/vulnerability/GHSA-4qjh-9fv9-r85r)
- **Invariance depends on the actual collective.** vLLM uses fixed reduction ordering and documents a remaining
  limitation for tensor-parallel all-reduces whose sizes are not multiples of 16 bytes. Exercise small reductions
  across the entire family of supported profiles.
  [vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/)

### Durable conclusions

1. **Scheduling allocates resources.** Budget tokens, pages, execution time, collectives, adapters, and delivery
   against the deadlines of admitted work.
2. **State ownership is the heart of the engine.** A request lifecycle and page lifecycle must form one verifiable
   protocol. Cache reuse, preemption, speculative branches, tool pauses, weight changes, and transfer all depend on it.
3. **The hot host path must be small and predictable.** Batch formation, metadata preparation, and completion handling
   cannot repeatedly allocate large structures, run Python, synchronize devices, or rebuild grammars.
4. **Compilation and dynamic admission coexist.** Choose a bounded physical profile at each scheduler tick. Keep
   online admission outside compiled autoregressive loops.
5. **Kernel providers share a contract.** Declare semantic operations, capabilities,
   numerics, benchmarking, artifacts, selection, cache identity, graph-safety metadata, and fallback behavior.
6. **Aggregated and disaggregated serving are per-request choices.** P/D separation can improve SLO goodput, but
   transfer overhead makes it worse for some models, prompts, traffic levels, and fabrics. Later turns of a
   conversation usually belong on the worker that already holds its state.
7. **Agentic and RL workloads deserve first-class semantics.** Pause/resume, forks, long prefixes, tool latency,
   deterministic sampling, logprobs, partial rollouts, rapid weight refits, and version provenance are core operations.
8. **Measure tradeoffs.** Report TTFT, TPOT/ITL, E2E latency, goodput, tokens/GPU, memory, energy, and cost under
   an explicit trace and SLO.
9. **Speculation is scheduled work.** Verification occupies target capacity, so its width is a budget the scheduler
   sets. Fixed-width padded drafts with device-side acceptance keep it compatible with graph replay and overlap.
10. **Cache identity is a security boundary.** Every reuse path carries the sharing domain, including forks, tool
    continuations, transfers and speculation corpora.

## 4. What Ryft can run today

**Phase 0 is open.** The [B200 and MacBook controls](plan-inference-performance-metrics.md) establish comparison
points. The workspace has model implementations and experiments. It still lacks the embedded `ryft-inference` and
network-facing `ryft-serving` crates. No end-to-end I1–I5 acceptance result is recorded here.

Mini has [chunked and incremental decoding](crates/ryft-models/src/inkling/decoder/mod.rs),
[image processing and encoding](crates/ryft-models/src/inkling/vision.rs), a
[drafter](crates/ryft-models/src/inkling/drafter.rs) and [selected-row scoring](crates/ryft-models/src/scoring.rs).
[Gemma](crates/ryft-models/src/gemma/mod.rs) includes the
[31B configuration](crates/ryft-models/src/gemma/configuration.rs) and an incremental cache.
A DGX Spark experiment ran bounded greedy text decoding on the pinned Mini checkpoint with floating
expert projections and contiguous caches. Next, pin the release-precision first-token and scoring fixtures and
exercise changing batches, delayed completion and page ownership on the tiny executor before qualifying full Mini.

| Reusable today | Where it helps | Evidence |
|---|---|---|
| Inkling 2 model package with a full-sequence decoder (logits, diagnostics and loss), release manifest and importer, Hugging Face tokenizer, conversation renderer with image placeholder spans, and block-scaled expert projections | I1 starts from an existing differentiable model. The importer has validated the pinned 19.5 GB release end to end. I2 can build on the fixed-capacity text step. It still needs efficient prefill and serving state. | [Decoder](crates/ryft-models/src/inkling/decoder/mod.rs), [importer](crates/ryft-models/src/inkling/importer.rs), [renderer](crates/ryft-models/src/renderers/inkling_2.rs), [tokenizer](crates/ryft-models/src/tokenizers/hugging_face.rs), [experts](crates/ryft-models/src/experts.rs) |
| Checkpointing, optimizers and a resumable trainer | Save and load sharded parameter trees through XLA leaf handlers. `Inkling2Trainer` steps, saves and loads, which is the producer side of the weight-publication protocol. | [Checkpoints](crates/ryft-checkpoints/src/lib.rs), [optimizers](crates/ryft-optimizers/src/lib.rs), [trainer](crates/ryft-experiments/src/inkling_2.rs) |
| Typed, traversable parameter trees, reverse-mode AD and loss operations | Share weights between training, scoring and decoding. An MLP example trains with gradient descent. A synthetic F32 GPT benchmark passes weights as runtime inputs to a compiled forward pass. | [Parameter trees](crates/ryft-core/src/parameters.rs), [losses](crates/ryft-core/src/operations/softmax.rs), [MLP](crates/ryft/examples/models/mlp.rs), [transformer benchmark](crates/ryft/examples/models/transformer_benchmark.rs) |
| Reference attention, selected cuDNN forward/backward paths and sampling primitives | Build an oracle from dense math. A CPU fixture compiles a fixed decode loop and compares greedy, top-k and custom-call attention paths to a reference. The cuDNN configuration uses dense state, with one segment per row. | [Attention semantics](crates/ryft-core/src/operations/attention.rs), [cuDNN eligibility and ABI](crates/ryft-xla/src/operations/attention.rs), [decode fixture](crates/ryft-xla/src/operations/control_flow/while.rs) |
| Rank-local array I/O, resharding and collectives | Load each process's checkpoint slices into its addressable shards using `Array::from_host_shards`. Await local uploads before publication. Reuse the mesh and ragged all-to-all contracts when qualifying expert parallelism. | [Host shard I/O](crates/ryft-xla/src/arrays/host.rs), [resharding](crates/ryft-xla/src/arrays/transfers.rs), [collectives](crates/ryft-core/src/operations/collectives/mod.rs), [distributed runtime](crates/ryft-xla/src/distributed.rs) |
| Retained compilation, executable persistence, distributed artifact exchange and profile-guided recompilation | Prewarm physical profiles. `CompiledFunction::batch` compiles a wrapper with an explicit static batch extent. `ExecutableFunction::execute_async` returns outputs and a whole-invocation fence. | [Compiled functions](crates/ryft-xla/src/compilation/functions.rs), [persistence](crates/ryft-xla/src/compilation/persistence.rs), [artifact exchange](crates/ryft-core/src/compilation/exchange.rs), [profile-guided replacement](crates/ryft-xla/src/compilation/profiling.rs) |
| Kernel authoring, host verification, explicit derivative rules, AOT artifacts and schedule tuning | Stage a verified kernel with a VJP or portable fallback. Select and qualify a provider for each model shape, precision and mode. Each kernel compiler supports a different set of operations. | [Kernel contracts](crates/ryft-kernels/src/lib.rs), [XLA staging](crates/ryft-xla/src/kernels/staging.rs), [AOT](crates/ryft-xla/src/kernels/compilation.rs), [tuning](crates/ryft-xla/src/kernels/tuning.rs) |
| PJRT buffers, transfers, completion events, custom-call aliases and runtime extensions | Pass native resources through an execution context and retain their owners until completion. Use these contracts to prototype paged attention and a sequence-state pool. | [Buffers](crates/ryft-pjrt/src/buffers.rs), [transfers](crates/ryft-pjrt/src/transfers.rs), [events](crates/ryft-pjrt/src/events.rs), [custom calls](crates/ryft-core/src/operations/custom_call.rs), [runtime extensions](crates/ryft-xla/src/sessions/runtimes.rs) |

### Kernel Readiness for M1

Start the single-worker implementation with ordinary Ryft/XLA programs and explicit [`#[kernel]` alternatives][author].
The existing verifier, interpreter, compiler adapters, selection and submission APIs are sufficient to start.
The performance risks are in the actual Mini workloads and their integration. Qualify the following in
[Phase 0](#phase-0--model-bring-up-and-physical-feasibility-in-parallel) before choosing a fast path.

- **Routed experts.** Prove that the released packed weights stay resident and work follows the selected routes
  across the batch. Preserve the checkpoint's activation rounding, weighting and reduction order.
- **Paged attention and state.** Match the model's head layout, relative scores, sink, local windows and convolution
  histories. Show that writes and copies scale with the touched state. Prove safe publication under cancellation.
- **Scoring and feedback.** Project only the required prediction rows. Keep sampling and next-token feedback on
  device and bound host readback. Count all of this in the step latency.

The [two-row B200 comparison][boundary] is useful for choosing what to measure. On resident `BF16` inputs, replacing
only the score dot slowed the caller by 7–8%. Fusing the full read-only attention call with a bounded cuTile loop
reduced median latency from 68.81 to 50.95 µs. That fixture has 32 query heads, eight KV heads and at most two
16-token pages per row. Mini has 24 query heads and eight KV heads. The fixture starts after append and omits
the model's relative scores, sink and convolution updates. Neither its tolerance nor its speedup qualifies Mini.
The cold search cost 1.555 seconds and required about 87,605 calls to break even against the ordinary path.
Recompute that count for the actual profile lifetime, especially when weights or compiler settings change.

### Blackwell Evidence and Limits

The [short paged attention comparison][blackwell-suite] measured a different boundary. Both candidates executed
the same standalone kernel on resident inputs. With one warp per concurrent split and a fixed cap of three warps,
explicit PTX beat ordinary cuTile by 1.26–3.53× on B200 and 1.31–4.19× on GB10 across `BF16` split counts 1–12.
The checked-in cases cover 1, 2, 3, 5, 6 and 7 splits. A second run covered the remaining counts. Each median
pools ten batches of 100 launches with one synchronization per batch. It excludes assembly, allocation and transfers.

Each split covers up to two 16-token pages with four query heads per KV head and 128 channels. Cases with
multiple splits reuse just five physical pages per KV head. Increasing the split count exercises scheduling
without reproducing the memory traffic of a long context. At three splits, all four combinations of `BF16`
and `F16` for query/key/output and values/rounded probabilities matched the interpreter on both GPUs with
`F32` accumulation. Approximate exponentials can round differently on other inputs.

The `sm_120` attention artifacts passed assembly and restore checks only. The [local matrix kernels][blackwell-matrix]
use `sm_100a` tensor memory on B200. GB10 ran the ordinary matrix control. Dense products, even with a fused
activation or peer reads, do not implement Mini's packed routed experts. Use the
[post-M1 experiments](#post-m1-kernel-optimization) to decide which specializations to carry into serving.

### Constraints on a Serving Executor

- **Model execution.** The [importer](crates/ryft-models/src/inkling/importer.rs) skips the vision tower. It can expand
  expert weights into `F32` masters for training or keep packed weights and scales for inference. The block-scaled
  training projector quantizes both activations and masters. With `--quantized`, `inkling_2_decode` quantizes only
  activations. The [decoder](crates/ryft-models/src/inkling/decoder/layers.rs) passes routes and weights to
  [`ExpertProjector::project_routed`][projector]. The portable packed path selects experts before unpacking and
  traces a pair of contractions per token. Check actual grouped work for batched decode and prefill in the
  [Mini benchmarks][selected-experts].
  The [direct expert kernels](crates/ryft-experiments/src/inkling_2_decode/experts.rs) read resident
  `BF16` weights by ID for one token. Mosaic's [`nvfp4_matmul`](crates/ryft-mosaic/src/kernels/gpu/authoring.rs) stages
  a dense product. Its native path requires compute capability 12.0 or 12.1. The B200 experiment needs a separate
  provider or verified emulation for that arithmetic and must also cover the `MXFP8` visits.
- **Learning.** [`Inkling2Trainer`](crates/ryft-experiments/src/inkling_2.rs) differentiates mean cross-entropy
  and requests parameter donation. Tests must also exercise a learner that consumes behavior scores and publishes
  a consistent snapshot while the next update waits or uses independent storage.
- **Batch construction.** The host must map admitted requests to slots in a precompiled profile. Bounded-dynamic
  arrays can cause host readback or repadding. Retained input-extent bucketing currently requires a single device.
  Use static physical buffers plus device lengths and active masks for the multi-device hot path.
  [Bucketing options](crates/ryft-xla/src/compilation/options.rs) and [execution](crates/ryft-xla/src/execution.rs).
- **State ownership.** An external reference uses read leases and pending mutation generations. Mutations commit
  returned final values. The reference input is never donated and its output alias is a reuse hint. Ordinary array
  donation can also be downgraded when any shard buffer is shared. Static references support sharded multi-process
  meshes, with independent local commits and no cross-rank rollback. Bounded-dynamic reference inputs require
  read-only replicated state on a fully addressable single-process mesh. Prove arena address stability, copy volume
  and safe disjoint-page overlap with the chosen kernel before depending on them.
  [External reference ABI](crates/ryft-xla/src/compilation/functions.rs) and [execution](crates/ryft-xla/src/execution.rs).
- **Asynchronous completion.** [PJRT submission](crates/ryft-pjrt/src/programs.rs) distinguishes rejected
  launches from errors converting accepted outputs. [XLA execution](crates/ryft-xla/src/execution.rs) preserves
  joined completion across reconstruction errors, including on the path without external references. Entry
  points that cannot expose pending errors drain the work first. The engine must still await the returned
  [execution](crates/ryft-core/src/compilation/functions.rs) before retiring leases. Extracting its output
  alone does not establish quiescence.
- **Distributed launches.** The XLA execution wrapper forwards the extension-provided context and retains resources
  on the fence. It currently submits launch ID zero and defaults for device override and incarnations. The serving
  executor needs rank-consistent launches, error propagation and a single publication decision after all ranks are ready.
  [XLA submission](crates/ryft-xla/src/execution.rs) and [PJRT executable API](crates/ryft-pjrt/src/programs.rs).
- **Missing product surfaces.** The engine must integrate the image and draft paths and implement transactional
  weight publication. Ryft still needs full-checkpoint serving measurements at release precision. The dense
  incremental cache and the [paged update fixture][pages-fixture] have distinct layouts. Continuous admission,
  paged execution and allocation in the engine, prefix accounting, request-local sampling and stopping, streaming
  and rollout provenance also require implementation.
  Adaptive replacement of a compiled executable concerns its code, independently of the model weights bound to an
  invocation. [Workspace](Cargo.toml) and [profile-guided compilation](crates/ryft-xla/src/compilation/profiling.rs).

The executor reports submission and completion. The engine commits each eligible sequence through the state
service and delivers only the corresponding accepted outputs.

## 5. Target system architecture

```text
┌────────────────────────────────────┐    ┌────────────────────────────────────┐
│ Deployment                         │    │ RL rollouts                        │
│ Deadlines · streaming · resume     │    │ Groups · actions · learner credits │
└─────────────────┬──────────────────┘    └─────────────────┬──────────────────┘
                  │ session queue                           │ rollout queue
┌─────────────────▼─────────────────────────────────────────▼──────────────────┐
│ Embedded Rust engine                                                         │
│ Admission · scheduling · sequence commits · sampling policy · delivery       ◀────┐
└─────────────────┬─────────────────────────────────────────┬──────────────────┘    │
                  │ logical ranges                          │ profile ID            │
┌─────────────────▼──────────────────┐    ┌─────────────────▼──────────────────┐    │ launch
│ Sequence-state service             │    │ Execution worker                   │    │ results
│ Checkpoints · page leases          │    │ Profile catalog · weight snapshots │    │
│ Immutable bindings                 ├────▶ Validate · submit · track fences   ├────┘
└────────────────────────────────────┘    └─────────────────┬──────────────────┘
                                                            │ compiled calls
┌───────────────────────────────────────────────────────────▼──────────────────┐
│ Shared model on Ryft/XLA                                                     │
│ Packed extension · prediction rows · scoring · verification                  │
│ Ryft operations · specialized providers · collectives · PJRT                 │
└──────────────────────────────────────────────────────────────────────────────┘
```

The embedded API, optional Python binding and network server submit work through the same request interfaces.
Distributed deployments add routing and worker coordination above this engine.

### Planes and ownership

| Plane | Owns | Must not own |
|---|---|---|
| Request plane | Protocol normalization, tokenization, streaming, deadlines, quotas, backpressure | GPU page allocation or model graph details |
| Scheduling plane | Request state machine, token/resource budgets, profile choice, preemption policy | Physical kernel implementation |
| Sequence-state plane | Page lifecycle, prefix identity, state transactions, tiers, transfers | Request routing policy or text APIs |
| Execution plane | Resident weights, executable profiles, metadata upload, async launches, completion | Global service discovery or tenant policy |
| Kernel plane | Operation implementations, capability checks, artifacts, tuning, numerics | Request lifecycle or cache eviction |
| Distributed control plane | Worker membership, health, placement, routing, scaling, draining, failure recovery | Rank-local page allocation or token sampling |

The executor advertises warmed profiles with compatible layouts, numerical guarantees, memory limits and measured
costs. The scheduler chooses one ID from a catalog generation. The state service reserves the requested ranges
and creates an immutable binding. The executor validates both before submission. On a stale choice, release the
unused reservation and replan. A fallback must fit the new reservation and preserve the requested semantics.

## 6. Crate boundaries

[`ryft-models`](crates/ryft-models/src/lib.rs) owns model definitions. The planned `ryft-inference` crate owns
the embedded engine, with the XLA backend behind an `xla` feature. Scheduler, state and
executor are modules of that one crate. Serving providers extend the existing
[kernel crate](crates/ryft-kernels/src/lib.rs) and its [XLA integration](crates/ryft-xla/src/kernels). The optional
network service is a separate `ryft-serving` crate. Version independently distributed provider ABIs and persisted
formats.

### `ryft-models`

- Model configurations and `Parameterized` weight/state schemas.
- Reusable NN layers and architecture implementations.
- Tokenizers, conversation renderers, and the import mapping from released checkpoints, which reads through
  [`ryft-checkpoints`](crates/ryft-checkpoints/src/lib.rs).
- Full-sequence evaluation, packed extension, prediction rows, scoring and embedding expressed with Ryft operations.
- No scheduler, page allocator, HTTP types, or platform-specific kernel target names. The crate depends on no backend.

### One model implementation across execution modes

Keep parameter names, physical layer sharing, visit order, positions, masking, normalization and the prediction
head in one model implementation. A model declares the state groups it reads and advances. Full-sequence training
uses differentiable operations. A serving context binds contiguous, paged or recurrent state and may fuse the same
operations. Only the state service allocates pages. A provider used exclusively for inference needs no backward
kernel when the model has a differentiable implementation of the operation.

For Mini, choose how to [evaluate the selected experts][selected-experts] for each decode and prefill profile. Bind the
provider **above both projections**. The model supplies active rows, compact expert IDs, normalized route weights and
the activation and rounding rules. The provider owns packing, dispatch, both projections and reduction. Pack weights
once on load or publication and reuse them across visits to a physical layer. Keep the dense path for differential tests
and as a fallback. Only routed execution qualifies for M1.

The same extension of a sequence by one or more tokens supports prompt chunks, decode and teacher forcing.
Select the rows requiring predictions before the vocabulary projection. Verify score alignment and state against
the full-sequence reference on reduced shapes, then compare real layers and the full checkpoint.

### `ryft-inference`

One crate holds the whole embedded engine. Its backend-neutral modules compile with no backend present. The `xla`
feature adds a single `xla` module, and every item that names a `ryft_xla` or `ryft_pjrt` type lives there.
[`ryft-checkpoints`](crates/ryft-checkpoints/Cargo.toml) already uses this shape, including platform features that
are forwarded by name.

| Module | Contents | Feature |
|---|---|---|
| `requests` | Request, sequence, output, model-version, adapter and SLO types. The authoritative request state machine. | always |
| `scheduling` | Unified work model, `StepPlan`, admission, the policy trait, the cost model and the decision recorder. | always |
| `states` | State groups and layouts, sequence tables, leases, checkpoints, transactions, the prefix index, and the tier and transfer interfaces. | always |
| `executors` | The executor contract. A profile catalog, plan submission, completion fences, weight snapshots and failure reports. | always |
| `sampling` | Logits-processor order, sampler configuration, RNG stream identities and the host reference sampler. | always |
| `speculation` | Proposer, verifier, checkpoint and controller contracts, plus the proposers that run on the host. | always |
| `grammars` | Automaton cache, mask interface and deterministic-span detection. | always |
| `engines` | The embedded engine joining tokenizer adapters, scheduler, states, an executor and output streams. Sync batch and async streaming APIs. | always |
| `rollouts` | `RolloutEngine`, context events, action provenance, group credits and consumption acknowledgements. | always |
| `conformance` | A deterministic pure-Rust executor and virtual clock. They implement the `executors` contract with controllable costs, completions, failures and state transitions. | `conformance` |
| `xla` | `CompiledModel`, resident weights, sharding plans and executable-profile families. Program construction for prefill, decode, verify, draft, score and embed, with persistent warmup. Async PJRT launches, device-resident metadata, fences and error propagation. Kernel-provider registration and custom-call lowering. State-pool buffers. A tiny XLA conformance model on the production physical ABI. | `xla` |

```toml
[features]
default = []
conformance = []
xla = ["dep:ryft-pjrt", "dep:ryft-xla"]
cuda-13 = ["xla", "ryft-xla/cuda-13"]   # likewise cuda-12, rocm-10, tpu, neuron, metal, mps
```

A feature gives a weaker boundary than a crate, so three rules keep the boundary:

- **Dependency direction.** The `xla` module depends on the neutral modules and never the reverse. Neutral code
  reaches a backend only through the `executors` traits. No public item outside `xla` names `ryft_xla::Array`, a raw
  buffer or an HTTP type.
- **Build matrix.** CI checks and tests the crate with no features, with `conformance` alone, and with `xla`. The
  first two cannot see `ryft-xla`, so a leaked backend type fails to compile. The scheduler, state and rollout tests
  run in the `conformance` build, which keeps them independent of an XLA toolchain and fast to iterate on.
- **Additive features.** Enabling `xla` adds items and changes no neutral type or behavior. The same request,
  state and scheduling code runs under the conformance executor and the XLA executor.

Split a module into its own crate only when a consumer needs a dependency boundary that a feature cannot provide.
Examples are a second production backend that must not compile against the first, or tiered state storage with an
independent release cadence. The [MAX evaluation](#optional-future-extension--max-backend-evaluation) would begin
as a sibling `max` module behind its own feature.

### Serving Providers Using the Existing `ryft-kernels`

Keep semantic requests in the model and serving adapters. Reuse [kernel contracts and catalogs][contracts] for
verified implementations and [XLA region selection][regions] for eligible comparisons. Keep instruction selection,
physical allocation and native launches in the compiler and runtime adapters. Use ordinary Ryft operations, library
calls or explicitly authored kernels according to measured results. The engine owns admission, state publication
and recovery. Its scheduler consumes profile costs and capabilities without depending on a compiler or driver.

Keep the portable `#[kernel]` definition as the reference for an explicit implementation. Use
[`#[pipeline]`][tile-pipelines] for coordinated read-only tile streams, including complete chunks along an axis.
Bound the input and result slots separately when consuming results in order. Verify overlap on the device.

Keep shape, precision, scheduling and epilogue choices in the serving provider. Treat the
[benchmark implementations][blackwell-suite] as examples only. Build a specialization with the
[CUDA primitives][blackwell] and [`PtxKernel::abi`][ptx]. Before calling unsafe `bind` or `bind_peer`,
establish equivalence to the verified program, including bounds, alignment, memory effects and synchronization
on the target. Select PTX explicitly with `Options::with_ptx` and supply the binding again to
`from_manifest_with_ptx` on direct restore. Keep ordinary cuTile as a separately qualified candidate.

### `ryft-serving`

- Optional service dependencies: OpenAI-compatible HTTP, gRPC/binary protocol, auth, quotas, health, metrics,
  readiness, graceful drain, model and adapter administration.
- Distributed router/controller may begin here but should remain separable from the embedded engine.

## 7. Core domain model

### Request state machine

Each request has one authoritative lifecycle. A sequence may have outstanding physical accesses after its
request reaches a terminal state.

| State | Allowed progress |
|---|---|
| Admitted or queued | Reserve work and start prefill, attach a compatible prefix, or resume a saved sequence. |
| Prefilling or decoding | Commit an extension, transition to decode, finish, pause for a tool, transfer or preempt. |
| Paused or preempted | Requeue from a coherent checkpoint, replay the needed suffix or expire. |
| Transferring | Resume only on the confirmed owner after attach or abort. |
| Completed, expired, cancelled or failed | Emit no new actions. Finish delivery or suppress pending output according to the terminal reason. |

Cancellation and failure are possible from every live state. Resolve transfer ownership before resuming or
releasing any state affected by a concurrent terminal transition.

An owned transition updates leases and emits events atomically. Reject invalid transitions. Record request,
tenant, trace and optional session IDs, authorized sharing domain, policy binding, priority, enqueue time,
deadlines, fairness accounting, output limits, placements, sampler state, and outstanding dependencies. Hints
about output length, pauses, retention and prefix warming influence policy within those limits.

### Sequence progress and the next prediction

Use exclusive ends within one sequence generation. The accepted history `[0,A)` contains exact inputs and
committed actions. The coherent model state covers `[0,C)` across every required group, with `C ≤ A`. The suffix
`[C,A)` still needs to be fed to the model. Reservations and provisional writes have separate ranges, parent
dependencies and generation IDs. Each committed output record has a stable stream ID and offset. Track the
last contiguous delivery acknowledgement independently. Inputs, stripped stops and partial text fragments have
different offsets from visible output. Resumable clients acknowledge and deduplicate records. For transports
without acknowledgement, declare the delivery guarantee and fail an ambiguous resume explicitly.

| Situation | Required transition |
|---|---|
| Prompt of length `L` fully computed | At `C = A = L`, use the last normalized hidden row at head precision to predict the next token. Each branch applies its own processors and draw. |
| Complete cache hit without that row | Restore the latest coherent checkpoint at or before `L − 1` and replay through `L`. Define a start token or reject an empty prompt. |
| First token, correction or bonus already emitted | Keep its ID, scores and advanced sampler state. Feed the pending input exactly once on continued generation. Never draw it again. |
| Accepted draft prefix | Commit only its corresponding model state. Restore overwritten histories before advancing with any pending correction or bonus. |
| Fork, context edit or truncation | Create a child generation. Restore only a matching ancestor and replay the changed suffix. Old callbacks cannot advance the child. |

A reusable prefix contains model state and optionally a prediction row. A new request builds its own processor
history. A private continuation also preserves the draw position, accepted actions and output cursor. Historical
prompt scores require matching saved scores or recomputation. A last hidden row cannot supply them.
[vLLM's full-hit rule](https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/core/kv_cache_manager/) illustrates why the
last input may need to run again. Mini may need to replay farther to recover a joint checkpoint.

### Versioned model state

A `WeightVersion` identifies an immutable snapshot within a lineage. Record its monotonic revision, content
digest and source step when exported by a learner. A **serving realization** identifies the base, adapters,
packed bytes, scales and numerical recipe used to execute that snapshot. Two realizations of one learner step
can produce different scores. Pin each request and synchronous rollout group to one realization. Bounded lag
permits an older pinned snapshot.

An explicit switch starts a new generation. Reconstruct from exact token IDs, positions and immutable media.
Re-encode images if the encoder or preprocessing changed. Record the policy spans. Expired inputs produce an
expired continuation. Never continue from state computed under different weights.

1. Fence the learner's export reads before another donating update, or copy into independently owned storage
   before that update. A borrowed decoder and cloned array handles alone do not establish an immutable export.
2. Validate the sharded snapshot and manifest. Stage, convert, pack, transfer and warm it on every participating
   rank while the active snapshot stays pinned. For a drain-and-reload install, stop admission first and keep a
   recoverable copy of the previous snapshot.
3. Publish one realization atomically for new admissions after every rank acknowledges readiness. On failure,
   discard the candidate and retain or restore the previous realization before resuming admission.
4. Drain or retain old requests according to policy. Reclaim only after requests, graphs, exports and outstanding
   accesses release their leases.

Mini's checkpoint is about 19.5 GB on disk. The expert projections alone contain
`24 × 128 × 2304 × (3 × 1152)` parameters. They occupy **91.125 GiB** as FP32 masters, **182.25 GiB** for two
copies, or about **14.59 GiB** per packed copy including block scales before outer scales and layout padding.
See the [dimensions](crates/ryft-models/src/inkling/configuration.rs) and the
[NVFP4](crates/ryft-checkpoints/src/codecs/nvfp4.rs) and [MXFP8](crates/ryft-checkpoints/src/codecs/mxfp8.rs)
codecs. Measure per-rank peaks including the rest of the weights, old and new state, activations, workspaces,
staging and graph bindings. Prefer an atomic swap if it fits. Share immutable bases for adapters and measure
drain, offload and reload when capacity is tight.

Make installation idempotent by lineage, revision and realization digest. Compare against the expected parent
at publication. Exclude any rank with an uncertain outcome until it reconciles the authoritative epoch.

## 8. Paged sequence-state service

### State classes

Modern workloads include MHA/GQA/MLA KV, sliding windows, recurrent state, Mamba/linear attention, multimodal encoder
outputs, speculative branches, and tool-paused sessions. The allocator and prefix index should be generic over a
`StateClass`, while model-specific kernels interpret the bytes/layout. A common resource protocol does not require
every state class to have token-addressed pages or cheap arbitrary rollback.

### State groups and capabilities

A sequence owns a bundle of state groups with explicit semantics:

- append-only history, bounded sliding-window history, overwritten recurrent state, or immutable encoder state;
- retention horizon, valid checkpoint boundaries, and dependencies on other groups, including shared KV producers;
- supported fork/snapshot/restore/replay operations and their memory, transfer, and recomputation costs;
- the token frontier represented by each retained checkpoint and the conditions for safe prefix publication.

Transformer KV can often truncate unpublished append-only writes. A recurrent accumulator instead needs a saved state,
intermediate verification states, or replay from a trusted checkpoint. Accepting three of eight speculative tokens must
produce the state after token three in every group; changing a page-table length alone cannot restore an overwritten
accumulator. Providers advertise which checkpoint strategies they support, and the scheduler budgets their actual cost.

Prefix eligibility is the latest common token boundary reconstructible across all required groups. Sliding-window
retention and recurrent checkpoints must not falsely advertise an arbitrary historical prefix. Test these contracts
early with append-only, sliding-window, and tiny recurrent conformance state; production Qwen kernels can remain later.

### Inkling state layout

Index weights by physical layer and state by the logical visit in the fixed 48-visit schedule. The 40 local visits
retain bounded KV and the eight full visits retain their full prefixes. All 48 visits also require the appropriate
causal convolution tails. Keep loop messages and attention-residual block summaries in token-step or prefill-chunk
workspace with the lifetime required by the graph. They do not grow with the decoded history. Immutable image features
may have their own cache. Include pixel-content identity, preprocessing revision, insertion positions, and encoder
weight version when reusing them or any downstream prefix. Partition prefix reuse by the authorized sharing domain.

For head dimension 128, eight KV heads and BF16 state, each visit stores 4,096 KV bytes per retained token per sequence.
Ideal KV bytes at length L are 4,096 × (8L + 40 min(L, 1,024)). At L = 4,096 this is 288 MiB, and at the published
maximum it is 32 GiB + 160 MiB. Add conv tails, page rounding, provisional writes, tables, allocator reserve and COW.
A context-length claim alone cannot set the admission limit. A publishable prefix or transfer is one coherent
frontier across global pages, each local window and its matching tails. Forks can share immutable pages. Capture or
replay the bounded histories before their next overwrite. [Visit and cache semantics](https://vllm.ai/blog/2026-11-20-inkling2-mini)

### Checkpoint retention

Budget the union of retained windows as well as live state. An illustrative BF16 checkpoint of the last three
inputs to two KV and two hidden convolutions per visit costs `48 × 3 × (2 × 1024 + 2 × 2304) × 2` bytes, or
1.828125 MiB. See the [decoder's causal convolutions](crates/ryft-models/src/inkling/decoder/mod.rs).
For one prefix ending at 4,096, retaining every boundary at intervals up to 1,024 keeps the entire local history
if those boundaries must resume without replay.

| Boundaries retained through 4,096 | Global KV | Unique local KV | Independent tails | Total |
|---|---:|---:|---:|---:|
| Latest only | 128 MiB | 160 MiB | 1.83 MiB | 289.83 MiB |
| Every 1,024 tokens | 128 MiB | 640 MiB | 7.31 MiB | 775.31 MiB |
| Every 256 tokens | 128 MiB | 640 MiB | 29.25 MiB | 797.25 MiB |
| Every 16 tokens | 128 MiB | 640 MiB | 468 MiB | 1,236 MiB |

These payloads assume perfectly shared overlapping KV and exclude page rounding, hidden rows, metadata and
provisional writes. Set index granularity, page size and checkpoint cadence independently. Start with live
windows and save checkpoints at valuable fork and tool boundaries. At equal memory, compare periodic snapshots
by marginal bytes retained, replayed tokens and time to resume at each fanout. Account for shared pages once.

### Reconstruction semantics

A reconstruction strategy declares whether it restores exact model state or changes the computation. Exact suffix
replay requires a valid starting checkpoint and all dependencies; a sliding-window size alone does not bound the
receptive field through multiple layers. DeepInfer's SWA bounded replay truncates attention within the replayed segment
and is explicitly approximate. For Mini, measure the cost of restoring each visit’s full prefix, local window and convolution history.

Keep exact restoration as the default. Any approximate strategy is an opt-in model capability with a named quality
policy, cache/provenance identity, and separate acceptance results. Reconstructed approximate state cannot enter an
exact-state cache or be represented as the unchanged training policy. Test long-context retrieval, repeated reuse,
logits/logprobs, and downstream task quality against full recomputation. Declare incompatible modes such as prompt
logprob scoring explicitly rather than returning partial or approximate scores under an exact contract.
Budget ring-buffer capacity for the window, maximum speculative overwrite/backtracking, and in-flight accesses;
preserve a completed checkpoint before overwrite.
Validate wraparound and partial acceptance at checkpoint boundaries, including delayed copies and cancellation.

### Main types

- `StatePool`: one physical allocation class on one device/memory tier.
- `StatePageId`: stable logical identifier, never a raw pointer in scheduler code.
- `StateLayout`: model/layer group, allocation granularity (including tokens per page where applicable), dtype,
  dimensions, sharding, and memory-space identity. The dtype and any block scales are declared per group, so BF16,
  FP8 and NVFP4 state can coexist and a drafter's state can follow the target's format. Page-size and capacity
  arithmetic reads the layout and never assumes one element width.
- `SequenceTable`: mappings and checkpoint frontiers for the state groups of one sequence; token positions map to pages
  only for state classes that support that representation.
- `PageLease`: shared or exclusive ownership of allocated pages or fixed state slots tied to completion dependencies.
- `SequenceCheckpoint`: a coherent boundary across state groups, with an explicit snapshot/restore/replay strategy and
  cost for speculative decoding and branching agents.
- `PrefixKey` covers the authorized sharing domain, exact model inputs, positions, masks, inserted media and
  spans, preprocessing and renderer revisions, serving realization, layout and producer numerics. Check the
  producing profile against the requested numerical contract. Even at identical weights, a faster prefill can
  change rounding. Reuse across profiles only under a tested equivalence rule. Otherwise replay.
- A domain-scoped digest indexes candidates. Check authorization, domain equality and full identity on every
  attach, including encoder state, forks, tool continuations, handoffs, tier reads and speculation corpora.
  Prevent cross-domain hits and data reuse. Shared queues and eviction pressure still affect timing. Partition
  resources where the deployment requires stronger isolation. [Prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/)
- `StateTransaction`: a resource transition with separate reservation, submission, completion, publication, and
  reclamation states, covering append, fork, truncate, restore, transfer, and eviction.

### Required invariants

- A page becomes reusable only after the last owner releases it and every compute, copy and transfer access ends.
- A shared page is immutable; partial-page continuation requires copy-on-write.
- Publish a prefix only from a committed, coherent boundary after all producing dependencies succeed.
- Aborting before submission releases reservations. Aborting after submission suppresses results and defers resource
  reclamation until all compute and transfer accesses have ceased; it cannot undo an in-flight write.
- Page-table updates become visible atomically at the scheduler/executor boundary.
- Each launch retains an immutable metadata snapshot or a uniquely leased metadata-buffer slot until its consumers
  finish. Host edits and buffer recycling cannot alter metadata observed by an outstanding launch.
- Weight/model/layout mismatches make a prefix ineligible, even when token hashes match.
- An asynchronous failure after possible writes poisons affected state unless it can be reconstructed from a trusted
  checkpoint. Unknown device quiescence requires quarantine or worker recovery, never immediate page reuse.
- Every allocation, reference, transfer, and eviction can be reconstructed from a deterministic event log in tests.

### State handoff

Use one transfer protocol for migration, tier recall and prefill/decode handoff. Exercise it first between two
pools in one process. Each transfer has a sequence generation, unique transfer ID and expected owner epoch.

1. **Freeze a committed boundary.** Stop source publication there. A `StateBundle` carries all groups at `C`,
   the accepted history and pending suffix, and the prediction row or a replay strategy. Include private RNG,
   grammar, parser, stops, scores, transcript, outstanding committed output records, the acknowledged cursor
   and any required draft state. Validate domain, realization, producer compatibility, layouts and format.
   If validation fails, reject the attach and let the confirmed owner replay from trusted inputs.
2. **Reserve and transfer.** The receiver reserves destination slots and the sender leases source state. Protect
   both through all reads, writes and copies. The first provider moves a complete bundle after production.
   A streaming provider may signal readiness per state group and logical visit. Attach requires every dependency
   for the chosen boundary, including local windows and tails.
3. **Commit ownership once.** After validation, atomically change the authoritative owner and epoch from the
   expected source to the receiver. Only that owner may advance or publish. Make attach and acknowledgement
   idempotent. On a lost acknowledgement, query the decision before retry, replay or resumption. Fence a stale
   owner. Resume after the acknowledged cursor and deduplicate by stable stream ID and offset. If ownership
   is unknown, suspend both publishers.
4. **Retire independently.** Cancellation or expiry blocks a new attach under that reservation. It cannot revoke
   a committed transfer or prove that DMA has stopped. Discard stale completions for publication while retaining
   their cleanup obligations. Wait for terminal fences on both sides, quarantine uncertain accesses and recover
   the worker if necessary. Any surviving source cache entry is immutable and independently leased.

### Storage tiers

Start with HBM only. Add pinned host memory after eviction and transfer metrics exist, then remote DRAM/NVMe only for a
validated workload. The interface supports async `store`, `load`, `transfer`, and `cancel`, but policy decides whether
the expected reuse value exceeds the transfer and capacity cost.

A paused sequence needs a retention decision. Published agent traces show pauses of minutes at turn boundaries and
heavy-tailed tool latency. For each paused sequence choose among keeping it on device, demoting it to host, and
dropping it for replay. Compare the expected pause against the reload cost and against the queueing delay that
holding its pages imposes on waiting work. Inputs are the caller's hint, an idle predictor fit to the workload, and
measured reload and replay costs. Record each decision and its outcome so the policy can be scored offline.

Some attention kernels read state that lives off device. A sparse-attention model can keep its full history in host
memory with a hot buffer on device and choose the entries to fetch inside the step. Represent that as a semantic
kernel operation over a state group with declared host residency. A cache tier cannot express it. Define the
interface together with the layout types. No first-milestone model needs the kernel.

Use a radix tree or block-hash tree only as an index. Keep it separate from physical allocation and tier I/O. This makes
the index replaceable and avoids the large coupled cache-manager classes now being split in mature engines.

For remote tiers, measure metadata lookup, storage fetch, host staging, and device swap-in separately. A metadata hit
is not resident state. Compare local-affinity routing with a shared cache accessible to all workers under the same
capacity and bandwidth budget; shared access may reduce routing imbalance but adds network and storage failure modes.
Choose retention by measured reuse distance and avoided recompute cost, including storage write amplification and
weight-version invalidation. Do not adopt multi-day retention or a dedicated storage cluster without that evidence.
Layer-wise prefetch may overlap compute only when readiness fences and leased staging buffers prevent early use/reuse.

## 9. Scheduler design

### Unified work model

Track required work, reserved ranges and their dependencies in addition to the [committed sequence
boundaries](#sequence-progress-and-the-next-prediction). An in-flight range cannot be scheduled twice. A draft
is a candidate until the target accepts it. Deterministic grammar spans consume the same state resources as other
extensions.

A `StepPlan` names the catalog generation and warmed profile ID, worker group, realization, active rows, logical
query ranges, predicted costs and dependencies. Each row specifies a sequence generation, expected parent,
prediction positions and requested sampling, verification or scoring action. The state service reserves capacity
and resolves page tables, slots, checkpoints, masks and lengths into an immutable binding. It can reject the plan
before any device access. The executor validates the binding against the profile and reports what it ran.

### Submission, commit and reclamation

A batch shares a launch lifetime. Each sequence has its own commit order.

| Record | Created when | Retirement or publication rule |
|---|---|---|
| Reservation | The state service grants ranges and metadata slots | Roll back immediately only on definite rejection before any access. |
| Launch receipt | Native submission takes ownership of all leases, before output reconstruction | Hold weights, state, metadata, workspaces and staging through joined compute and copy completion. Quarantine uncertain submission. |
| Sequence commit | A row reserves a transition from its expected parent | Commit in parent order after successful dependencies, device status, acceptance, stops and generation checks. Publish only the contiguous accepted output. |

A completion reactor owns receipts independently of callers. A failed result, dropped future or idle queue cannot
strand leases or release them early. Carry completion through partial submission and failed output conversion.
A cancelled row suppresses its pending commits and descendants. Discard private append ranges when safe. Restore
overwritten state from a trusted checkpoint or poison it. A physical failure affects all possibly touched state
and dependent work. If the provider cannot prove independence, quarantine the entire affected launch.

Use [`KernelPagePool`][pages] for independently replaceable pages. Reserve reads and replacements before dispatch.
Keep shared prefixes immutable and write complete private replacements, preserving the untouched parts of tails.
`submit_group` and `await_group` allow one device invocation with separate publication decisions per lane.
After checking every accepted row, use `KernelPageUpdate::commit_group` for an atomic change within one pool.
The engine still coordinates KV, convolution histories, RNG and the output cursor across the sequence. A page
reservation cannot establish disjoint writes into one native allocation or roll back an in-place write.

Test launches `[A, B]` then `[B, C]` with the second callback arriving first. Cancel A and require B to commit
once per step in parent order. Separately fail the first launch after possible writes. Suppress B's descendant.
C survives only with proof of independence. Fail reconstruction with the native fence held, drop the caller,
submit no more work, then release the fence. Reclaim exactly once. Test stale callbacks after slot reuse.

### Policy layers

1. **Admission.** Reserve page, weight, adapter, workspace, graph, output and transfer capacity. Bound active
   sessions and their continuation budgets. Bound rollout work by group credits and remaining policy lifetime.
2. **Progress.** Protect admitted sessions and required target progress. Within the rollout queue, prefer closing
   eligible groups before their lag limit. Account for age and tenant quotas. Reserve a service share or use
   separate replicas when either class cannot make progress under the offered load.
3. **Packing.** Select compatible work by cost, locality and available slots. Include time already queued on
   device, proposed step time, timing error margin and output delivery in the earliest interactive deadline.
   Bound lookahead in time and reserved bytes. Defer rollout work when slack is exhausted.
4. **Backpressure.** Bound each stream's pending output. Pause or terminate a stalled reader under its declared
   policy. Keep other rows runnable. Under overload reject excess new sessions early and preserve room for
   returning tool calls. Compare with request queuing using a burst and recovery trace.
   [SALT](https://arxiv.org/html/2612.11196v1)

Policies rank immutable candidate snapshots. The engine enforces ownership, progress and admission limits.
Record costs, choices and rejected alternatives for deterministic replay.

Phase placement is a per-request scheduling decision. The work model already distinguishes a full prefill from an
append prefill by its uncached token count, so the scheduler can keep a continuation on the worker that holds its
state and offer only a long uncached prefill to another role. On a single worker the decision is trivially local.
Record the uncached length, the state location and the predicted transfer cost with every decision from the first
milestone on, because conditional placement in section 14 is computed from exactly these values.

Speculative verification is budgeted like any other work. A plan states the verification width it grants each
sequence, and the controller in section 12 proposes that width from measured acceptance and load. Mandatory target
progress is scheduled before any speculative width.

### Measured execution-cost budgets

Refine token/page limits with a calibrated execution-time estimate using query tokens, existing context, state format,
phase, and device topology. In Phase 2, compare fixed chunks with chunks chosen to fit a latency budget; retain hard
memory/token limits, prediction-error margins, and a conservative fallback when estimates drift. Report cost-model
error and retraining overhead, not only average chunk utilization. Deadline and fairness rules remain authoritative.

For synchronized worker groups, budget the slowest participating rank and preserve collective ordering even for empty
local work. Decode routing should consider both active sequence count and estimated attention bytes/work, rather than
assuming equal request counts produce equal work. Test heterogeneous context lengths and skewed arrivals before
replacing the simpler policy. Model- and hardware-specific fits are observations, not universal scheduling constants.

### Policy and numerical configuration

- `Latency`: decode-biased, tight batch wait, SLO slack first.
- `Throughput`: fuller batches and larger chunks for offline generation/RL.
- `Agentic`: high value on prefix/session retention and pause/resume.
- Custom policies may adjust scoring, but not bypass ownership or version rules.

Numerical reproducibility is configured independently of scheduling policy. Replay, batch-invariant execution, and
on-policy provenance are distinct contracts described in section 12; a latency or throughput policy can request any
supported numerical contract. Do not force all on-policy work into a slower deterministic scheduler mode.

## 10. Execution profiles and XLA strategy

### Host-driven steps

The model's incremental operation is `extend`. For each active sequence it consumes a packed range of one or
more tokens, reads the indicated parent state, advances all required groups and exposes selected prediction
rows. A single query is decode. Longer queries can prefill, append new observations, verify a draft or score
recorded actions. An extension may request no predictions, as in an intermediate prompt chunk. A stored
prediction row can go directly to the head without an empty extension.

Compile specialized homogeneous and mixed profiles where useful. A mixed profile may share dense work and split
attention by query pattern. Benchmark it against separate launches. Verification adds tentative state and a
commit decision. Drafting, encoding and embedding may have independent programs. A bounded offline loop repeats
the same transition and must preserve stops, cancellation boundaries, action provenance and publication order.

### Prediction rows and scoring

Select rows **before** the vocabulary projection. For four 4,096-token prompts, all-row FP32 logits over 200,058
usable classes would occupy 12.21 GiB. Four final rows occupy 3.05 MiB. These are logical extents. Measure actual
peak allocation after chunking and fusion. Never include padded classes in sampling or normalization.

Within a segment, the row at `t − 1` predicts action `t`. Carry the previous prediction row across chunk
boundaries or replay it. Exclude positions with no valid predecessor. For scoring, gather the requested targets
and tile the model's softcapped normalization over the usable vocabulary. When applying processors, use the
correct history and normalizer for that action. Return aligned scores, status and requested diagnostics.
Test the first action after a prompt, tool insertion, cache hit and segment boundary against dense teacher forcing.

### Overlapped execution protocol

Begin with serialized submission. Enable bounded lookahead in stages.

1. Reserve ranges and metadata slots using completed state plus explicit dependencies on in-flight work.
2. Enqueue metadata transfer and model execution with device-side dependencies. Keep sampled next-token IDs on device
   and represent unavailable token values as future references when constructing dependent steps.
3. Prepare compatible subsequent work on the host while computation runs. Dependent launches may consume in-flight
   state through explicit device dependencies. Keep all results provisional and storage leased.
4. Deliver token/status readback asynchronously to the completion reactor. Resolve stops before committing
   eligible rows in parent order. Discard descendants beyond a stop or cancellation. Retire receipts independently.

Specify launch ordering, sequence generations, ring-buffer reuse, and backpressure for metadata and output slots.
Stop/grammar/speculation decisions that need host results create explicit dependencies; they must not become hidden
global barriers. Fixed output capacity does not imply that valid output counts or acceptance lengths are host-known.
No implicit shape readback, full-logit materialization, or blocking host wait is allowed on the steady-state enqueue
path. Necessary token/status delivery remains asynchronous and is charged to end-to-end latency.

Measure host scheduling, metadata preparation, transfer, GPU execution, readback and idle gaps separately. Hold
step N's completion open and show whether the host can plan N+1, submit a dependent N+1, or execute independent
kernels concurrently. Report each ability separately. Prove completion-safe reclamation with and without overlap.

Reuse [`KernelInputGroup`][inputs] for fixed-capacity metadata packets, [`KernelPipeline`][pipeline] for bounded
independent requests and [`KernelReadbackBuffers`][readback] for token and status transfers. Give vacant lanes
explicit padding and mask them in the program. Start with one outstanding call. Increase depth only after measuring
latency and throughput through the final drain. Different request keys alone cannot establish independence.
For already placed inputs, use `KernelPipeline::resident` and `try_submit_resident` to avoid host staging.
The pipeline does not resolve parent dependencies or decide which rows to publish.

For example, the [B200 resubmission test][resubmit] on one CPU reduced elapsed time per result from 68.7 to
37.0 µs with four independent bound calls in flight. Median latency per request rose from 61.2 to 146.3 µs.
Use separate depth limits for interactive requests and throughput-oriented rollouts.

### Static physical ABI

Use fixed-capacity buffers and device-resident metadata for each program's inputs.

- Packed input token IDs or device future-token references, positions and per-sequence query offsets and lengths
- Active slots, segment boundaries, prediction-row selections and target IDs
- Page tables, append mappings and state pool buffers with explicit alias requirements for in-place updates
- Resident weight and adapter buffers or stable handles
- RNG counters, grammar masks and state, sampling parameters and optional speculative metadata

Inactive rows cannot mutate state, sample or emit tokens. Fixed-capacity outputs carry device-resident valid
counts, acceptance lengths and status. Dependent work may consume those values on device. The host can read
them asynchronously. Logical output counts can remain unknown at submission.

### Reuse boundaries

| Identity | Includes | Invalidation rule |
|---|---|---|
| Compiled program | Architecture and visit schedule, shape buckets, static formats, layouts, topology, providers, numerical options, compiler and flags | Pass compatible weights as inputs. Recompile for a changed static contract. |
| Resident execution | Devices and incarnation, executable, module, addresses, workspace, graph and communication registrations | Revalidate on rebind. Fence all uses before retiring resources. Recapture when required. |
| Reusable model state | Sharing domain, serving realization, input history, state layout and producer compatibility | A code or layout match alone cannot authorize reuse. Require compatible state or reconstruct. |

Record the actual profile and provider for each run. A compatible refit may reuse a program while invalidating
both a graph binding and all prior prefixes for new requests.

Reuse [`PreparedKernel::bind`][regions] or [`LoadedKernel::bind`][loaded] for repeated calls on the same resident
input snapshot. These bindings retain all inputs without donation. Changing tokens, lengths, page tables or
weights require fresh inputs or another binding. Keep the compiled program reusable across compatible snapshots.

For a trusted standalone cuTile kernel on one GPU, [`CuTileBinding`][cutile-execution] supports immutable inputs, separate
outputs and one outstanding call per binding. It waits on its private stream before publishing fresh PJRT views.
A retained view or alias can require a new allocation. The [single-request B200 measurement][completion] took
about 17.5 µs per result including release, with about 13.3 µs spent waiting and publishing, including device work.
It alternated two prebound snapshots. A serving comparison must include changed inputs, retained outputs and
setup. Always use the whole PJRT completion fence for an enclosing XLA program.

Start with a small geometric profile family. Collect misses and padding waste, then tune bucket boundaries from traces.
Do not compile an unbounded Cartesian product.

Record each optimized profile's validity assumptions and measured performance envelope: model/numerical semantics,
shared-prefix length, group occupancy, suffix lengths, and supported masks/layouts. Group membership, page addresses,
and logical lengths remain runtime metadata within bounded capacities; request identities and prefix contents do not
become compilation keys. Choose among warmed variants and ordinary paged fallback as traffic changes. Charge grouping,
provider planning, scratch space, and metadata upload to the optimization; reject per-prefix or per-token compilation.

### Compiler and Cache Reuse

Share a [cuTile compiler][cutile-compiler] across profiles for one pinned installation. Rebuild it on toolchain
changes. Compile and bind during warmup. On DGX Spark, the compiler changes reduced median binding plus warm
compilation from 126.16 to 60.12 ms across 15 fresh-process pairs for a 128-element `F32` kernel. Both disk
entries were present with write thresholds set to zero. This measures startup. Keep it out of the token loop.

Opt into [persistent reuse][disk-cache] with `Session::builder().disk_cache(cache)`. For managed calls, Ryft
admits the kernel and checks its [artifact][kernel-cache] before looking up the enclosing XLA executable.
Measure the tiers independently. By default XLA writes require at least one second of compilation and the
auxiliary entry limit for kernels is 64 MiB.

On Unix a private key outside the cache authenticates each native entry's purpose, compilation key and contents
with HMAC-SHA-256. Only the live compiler binding supplies the private launcher. Preserve compatibility and ABI
checks on hits. Validate tuning records and qualify serving profiles separately.

### Profile selection for serving and rollouts

Use one rank first. Warm batch-one decode for latency, larger packed profiles for throughput and a teacher-forced
score profile for action replay. Publish their capacities and costs to the [scheduler](#policy-layers). Compare
continuous rollout steps against a bounded device loop. Include wasted work at stop and tool boundaries and the
delay before publication of the next policy. A bulk loop must also fit the interactive deadline budget when
sharing a device.

### Command buffers/graphs

Start uncaptured. XLA can extract command buffers for supported thunks. Ryft
[disables them for the entire invocation][domains] when using a private managed launcher. Charge extra launches,
copies and fences if separating such calls into another program. Ryft's ordinary
[CUDA launcher](crates/ryft-cuda/src/drivers.rs) rejects capturing streams and its
[runtime](crates/ryft-cuda/src/xla/mod.rs) excludes graph retention of cached modules. Separately,
[`CudaKernelGraph`](crates/ryft-cuda/src/graphs.rs) captures a fixed launch sequence with private modules on one
externally owned stream. Update buffer contents in stream order. Recapture after pointer or by-value argument
changes. Drain the old graph before reclaiming its resources.

Qualify each concrete path including custom calls, collectives, cache mutation and sampling. Compare uncaptured
execution, segmented replay around unsupported calls and whole-step replay where supported. Verify emitted commands,
module ownership, workspace stability and teardown. Charge retained graph memory and idle gaps to the profile.

A megakernel is an optional warmed variant. Select it only for the measured phase, batch capacity, precision,
device group and membership rules. Use a compatible ordinary profile when a membership change exceeds those rules.

Pin the precision recipe per module and test reduction order across profile boundaries. For batch invariance,
cover attention splits, expert reduction order and actual collective sizes, including small reductions. An
algorithm name alone cannot establish this property.

Where tensor parallelism is enabled, stress captured collectives under allocator pressure, weight refits, and buffer
retirement/reallocation. Stable virtual addresses alone do not establish that captured communication registrations or
mappings remain valid. Verify the actual backend's lifetime requirements and invalidate/rebuild captures when needed;
do not transplant another runtime's compiler flags without reproducing its failure case.

## 11. Kernel Subsystem

### Semantic API

Kernel calls describe problems rather than implementations:

- paged prefill/append/decode/verify attention;
- MLA, sliding/sparse/hybrid attention;
- state gather/scatter/append/copy-on-write, and export/import of a state bundle for handoff;
- indexed fetch of selected state entries from a host-resident group into a device hot buffer;
- dense and quantized GEMM; normalization/RoPE/residual fusion;
- MoE route, dispatch, grouped GEMM, combine, and load balancing;
- logits processing, grammar masking, top-k/top-p/min-p sampling, and speculative acceptance;
- fused collectives and collective epilogues.

### Provider contract

Each provider declares:

- platform and architecture range;
- dtype/quantization/layout/page-size support;
- head dimensions, GQA ratio, shape/profile ranges, and attention mode;
- deterministic and batch-invariant behavior;
- graph/capture safety and stable workspace needs;
- execution envelope: phases served, batch and sequence caps, device count, and behavior when membership changes;
- required runtime libraries and artifact ABI/version;
- numerical tolerance and reference implementation;
- cost observations or an autotuning key.

Select and bind providers during profile construction. Ryft's [staging path](crates/ryft-xla/src/kernels/staging.rs)
uses one `KernelCompilerBinding` for unselected staged kernels in a compilation. Set it on the session or
override it with `CompilationOptions::with_kernel_compiler_binding`. For locally verified cuTile (CUDA) and
Triton (CUDA or ROCm) calls, prefer the [managed launcher][launchers] with built-in lowering.

The [launcher decision][domains] covers the whole invocation. Custom lowering or any pre-existing custom call,
including a preselected [`KernelCustomCall::bind` call](crates/ryft-xla/src/kernels/mod.rs), precludes the
private launcher. To use Ryft's CUDA or ROCm launcher with such programs or executables supplied as bytes,
install an explicit provider. Explicit providers take precedence. Their unsafe installation requires control over
every submission through the session and its clones. Isolate that trust boundary and reject unsupported mixes.

Test two providers in one model step. Include each provider and version in program identity and support
overrides and exclusions for recovery. Choose execution alternatives before warmup. A pure derivative fallback
supplies differentiation rules independently of that choice.

Separate provider selection from per-batch kernel planning. A selected provider may still need ragged scheduling
metadata, split choices or workspace initialization based on actual lengths. Specify where that work runs, whether
it permits capture and what it costs. Trace any synchronizing `plan` calls. Validate reuse across length distributions
and profile changes with the actual provider.

### Preparing and Selecting Implementations

1. Describe each fixed boundary with [`KernelContract`][contracts]. Include the reference version, types,
   placement, allowed updates, aliases and numerical policy. Obtain the live environment with
   `Session::kernel_environment`. Keep lengths and page IDs in input arrays. Qualify each combination of
   compiler, schedule and runtime on the intended device.
2. For a single device and functional array results, use [`KernelTuner::prepare_contract`][regions] before admission.
   Compare an ordinary `KernelRegion::new` with complete explicit callers, including private intermediates. Use
   `KernelRegion::kernel` for a standalone definition. Include each competing schedule as a separate alternative.
   Record unavailable alternatives with `KernelRegion::unsupported`. Check effective settings, rejected requests
   and required copies of mutable inputs. External mutation and multi-device execution need separate qualification
   through the actual executor.
3. Validate all results, including updated state, on representative and held-out inputs. Reload in a fresh session
   and requalify before serving. Prepare a separate catalog per contract because preparation replaces its entire
   contents. A successful replacement must advance the generation. Keep the previous catalog on failure. Pin the
   matching weight realization and keep its owners alive through the last use.
4. Use `KernelCatalog::select` with a `KernelRequest` for the current generation and occupancy. Resolve unsupported
   cases before submission. Preserve an eligible ordinary implementation independently of the selected variant.
   After a launch may have written state, follow the [receipt protocol](#submission-commit-and-reclamation).

### Shared-prefix decode attention

In Phase 2, evaluate grouped cascade attention using a validated provider before implementing a native kernel. Start
with independent shared-prefix groups and private suffixes; add hierarchical groups only when traces justify them.
Compute attention for disjoint prefix/suffix partitions and merge their outputs using their log-sum-exp normalizers.
This preserves the mathematical softmax result; floating-point agreement still requires explicit tolerance tests.
Never reuse query-dependent attention outputs across requests or average partition outputs without normalization.

The scheduler chooses logical prefix groups. The state service validates compatibility and binds query partitions
and page mappings. Locality remains subordinate to deadlines and bounded starvation. Validate positions, causal
and window masks, GQA, Mini's position-dependent logits and the visible region for each logical visit. Merge
the sink exactly once across all partitions and use global query/key positions when constructing relative bias. Test
against ordinary unpartitioned attention, including the transition out of the local window.
Retain ordinary paged attention for unsupported semantics or unfavorable occupancy/suffix lengths. Include empty and
fully masked partitions in correctness coverage. Measure KV traffic and complete step latency alongside serving
outcomes: fewer prefix reads do not guarantee a win when weight traffic or dense computation dominates.

### Fallback Order

Choose primaries using complete-caller measurements within the registered resource, numerical and latency limits.
Ordinary XLA, a tuned library and an authored kernel can each win. The catalog ranks eligible primaries by median,
then tail latency and publication order. It considers fallbacks only when no primary qualifies. If no warmed path
fits, reject the request clearly before launch. Never retry an uncertain submission.

Every kernel family ships with standalone generated cases, adversarial cases, reference comparison, profiler scopes,
and benchmark replay from captured serving shapes.

## 12. Sampling, grammars, and speculation

### Sampling

The production sampler supports greedy, temperature, top-k, top-p, min-p, typical sampling as needed, repetition and
presence/frequency penalties, bad/stop tokens, logprobs, and deterministic counter-based RNG. Use CPU implementations
and existing Ryft primitives as correctness references. The competitive path samples on device and returns token IDs,
requested statistics, and status asynchronously; it must not read full vocabulary logits back each step. Start with
compiled sampling primitives and add fused kernels where measurement justifies them. Truncated sampling does not
need a full sort. Rejection-based top-k/top-p in one kernel is the published reference to match.

Version the ordered processor pipeline. The baseline applies the model's score transformation and excludes
padding, records raw logprobs, applies penalties, masks illegal tokens, applies temperature and configured
truncation, renormalizes, then draws. Define tie order by global token ID and record precision and cutoffs.
Greedy selection is a separate point mass. For a reached active row, fail explicitly on empty legal support or
invalid normalization without emitting a token or advancing the counter. Ryft's
[categorical primitive](crates/ryft-core/src/operations/random.rs) defaults to low precision and can select the
lowest index on an all-masked row. Test rare tokens, ties, nonfinite inputs and empty masks.

For each accepted action, update grammar, penalties, parser and stopping in order. Log the actual behavior
logprob after all transforms separately from the raw score. Record terminal actions even when a stop string is
stripped from visible text. Buffer a possible partial stop across stream chunks. Any acceleration that changes
the distribution requires a distinct, explicit policy.

### Numerical and provenance contracts

- **Replay reproducibility:** repeat a request with a recorded RNG stream and execution configuration on a declared
  runtime/hardware scope. Specify the RNG counter mapping for sequence branches, token positions, and proposal draws
  so cancellation and rejection do not silently perturb unrelated requests. Partition draws by sampling purpose
  (proposal, acceptance, correction, ordinary sampling), independently of physical batch rows or compaction.
- **Batch invariance:** invariance to batch composition and supported profile choices requires validated kernels and
  reduction strategies. Advertise the supported matrix and performance cost separately from replay reproducibility.
- **Numerical agreement:** define tolerances for layers, logits, and both logprob forms across training, reference,
  contiguous, paged, and quantized paths. Require exact greedy tokens only on suitable declared fixtures; use error
  bounds and distribution tests where floating-point differences can change near-tied or sampled choices.
- **Policy provenance:** identify the immutable policy snapshot and actual behavior distribution that produced each
  accepted token. Synchronous on-policy execution uses version barriers; bounded-staleness asynchronous execution
  declares its lag and the trainer's acceptance/correction policy rather than assuming stale data is on-policy.
  On-policy correctness does not itself require bitwise identity, stable scheduling order, or batch-invariant execution.

Record weight version, RNG stream, sampling transforms, numerical mode, kernel/profile identity, and relevant compiler
identity. Do not promise bitwise equivalence across arbitrary providers, topologies, or compiler revisions. Training
and rollout parity gates validate the declared numerical and probability contract, not unexplained token equality.

Test reproducibility across changes in batch membership, sequence order, profile buckets, and speculative lengths.
Feature composition is explicit: DeepInfer's documented deterministic mode disables variable-length verification.
Ryft must either prove the combined contract with stable RNG draw identities or reject/fall back for that combination;
individual deterministic kernels and a request seed do not establish whole-engine reproducibility.

### Structured output

Compile JSON Schema/regex/EBNF into cached automata. The request carries only automaton state. Token masks should move to
the device once CPU masking becomes visible. Deterministic spans may fast-forward multiple tokens, but the scheduler
accounts for their state/pages exactly like speculative work.

Wrap an existing grammar engine behind the `grammars` interface before considering a native one. The open engines
are tens of thousands of lines and one is a Rust library. A forced span is exact only when the forced tokenization
is the one the masked model would have produced. Several tokenizations can spell the same text, so by default send
forced tokens through target verification like any other draft. Skipping their logits is a separate, named,
distribution-changing policy.

### Speculation

A proposer supplies candidate tokens, their shape and the probability information its verifier needs. Start
with a deterministic suffix chain. Other proposers include n-grams, prompt lookup, user tokens, draft models,
Medusa/EAGLE/MTP heads and parallel block drafters. Bind an exact verifier for the supported proposal law,
a rollback strategy for every state group and a scheduler budget for verification. Trees require a separate
capability and proof.

Speculation is allowed to turn itself off. It often helps low-concurrency latency and can hurt saturated throughput.
Published measurements agree that target verification dominates the cost, so the controller budgets verified slots
and treats proposal quality as an input.

**Baseline shape.** Pad the draft to the profile's fixed width and mask unused slots. Compute acceptance on
device. A qualified overlap path feeds the accepted count and next token to a dependent step without a host
round trip. Capture is optional.

**Start with a proposer that has no weights.** A suffix proposer matches the request's own history and a bounded
corpus of finished responses, then proposes the tokens that followed the match. It needs no drafter training and
survives every weight update, which suits rollouts and agent loops that repeat code and tool output. Scope the
corpus by sharing domain, adapter and policy lineage. A shared corpus can make proposals depend on other traffic.
For seeded replay, use a pinned corpus and proposal algorithm, qualify drafter-independent sampling, or disable
speculation.

**Deterministic suffix.** Draw from the processed target at each hypothetical position. Accept the matching
draft prefix. At the first mismatch emit the target draw, or draw a bonus after a full match, subject to stops
and remaining output capacity. For a fixed draft the probability of matching its first `k` tokens already equals
the target probability of that prefix. No exact verifier can accept that fixed prefix more often.

**Stochastic proposals.** Require the actual conditional proposal probabilities used to draw the candidates.
For an autoregressive chain, the reference accepts a proposed token `x` with probability `min(1, p(x)/q(x))`
and corrects a rejection from normalized `max(p − q, 0)`, where `p` is the transformed target and `q` the
proposal. Qualify block verification only for supported proposal laws. Independent per-position marginals cannot
describe a correlated block. Under exact verification, log the emitted action's marginal transformed target
logprob even for a correction. Proposal, acceptance and conditional residual scores are separate diagnostics.

**Processor history.** For row `i` evaluate penalties, grammar, stops and other processors on a private copy of
the committed history followed by `draft[0..i]`, excluding token `i` and all later tokens. The bonus row sees
the entire draft. Commit only the accepted prefix and any emitted correction or bonus through the first terminal
condition. Discard other tentative processor changes. An illegal draft token can make later grammar states
unreachable. Mask those suffix rows and ignore their provisional sampler errors and counters. Test rejection
before an impossible suffix. Restore each model state group to its computed boundary. Keep an emitted but
unconsumed token as pending input.

**Replay across drafters.** Couple ordinary and verification draws using the same target randomness keyed by
seed, branch, logical action position and global vocabulary index for Gumbel sampling. Version the mapping and
tie rules. Use separate streams for proposal and acceptance. Checkpoint the logical draw position and discard
unused tentative draws. Changing draft width or batch order preserves seeded output only under identical target
arithmetic and a qualified coupling. Test this separately from distributional exactness.

Represent parallel block drafting without forcing it through an autoregressive draft loop. DFlash conditions a separate
drafter on target-model features and proposes a block in one forward pass. Provide optional, explicitly selected target
feature outputs, bounded feature buffers, and draft state in the existing execution/state contracts. Where the
drafter allows it, project target features into the drafter's KV in the same step that produces them. Draft KV is
then an ordinary state group in the paged pools, with a layout that follows the target's format, and no latent
feature buffer persists. Ordinary decoding must not materialize these features. Feature buffers follow the same
commit, rollback and completion-safe reclamation rules as draft state. Pin draft and target checkpoint compatibility.
Invalidate stale features on weight changes. An RL update may require disabling or recalibrating the drafter.

For Mini, use ordinary target decode as the control and qualify its supplied three-layer DSpark drafter after M1.
Capture the running partial block residual immediately before logical visits 5, 23 and 41 (zero-based) and the final
normalized hidden state at boundary 48. Rebuild or invalidate draft feature state on policy changes and fork/rollback.
Use block proposals and target verification with fixed budgets first. Read the released drafter's configuration
before fixing the draft program. DSpark-family drafters are reported to add a sequential correction head after the
block backbone, which becomes a bounded inner loop of the draft step. [Target tap locations](https://github.com/vllm-project/vllm/blob/4c616217b466d94c2dcce8fd2d0c346cc48a2bed/vllm/models/inkling2/nvidia/loop.py#L347-L397) · [Release integration](https://huggingface.co/blog/inkling2mini#speculative-decoding)

Prove the verifier's declared greedy or stochastic distribution contract, including grammar/logits processing; do not
infer stochastic exactness from greedy agreement or from a method's headline claim. Charge feature extraction,
draft weights/state, verification, rejected work, and reduced serving capacity to effective speedup. Adapt block size
and enablement using measured latency, acceptance, concurrency, and memory limits.

A trained drafter drifts when the target's weights change every few minutes. Choose one answer per deployment and
record it with the policy revision. The options are a proposer with no weights, a quantized copy of the current
policy as its own drafter, online distillation of the drafter, and disabling speculation until the drafter is
recalibrated. Measure acceptance against policy lag before relying on a stale drafter.

Enumerate tiny distributions in conformance tests. With raw probabilities `P(A) = 0.6` and `P(B) = 0.4` at
both positions, forbid adjacent repeats and propose `AA`. The only valid outcomes are `AB` with probability
0.6 and `BA` with probability 0.4. Processing both rows against the original history incorrectly emits `AA`
with probability 0.36 under independent draws. Also test rejection, full acceptance, a stop spanning blocks,
grammar transitions, profile changes, and the final output slot. Compare production frequencies with simultaneous
confidence bounds for each supported processor and proposer combination.

Lossy or judge-based verification and cross-node draft/verify execution are outside the planned scope.

### Confidence-aware verification budgets

Extend adaptive speculation to choose per-request verification prefix lengths under a shared token/time budget.
Where the proposer supplies calibrated conditional acceptance estimates, use cumulative prefix survival and a measured
whole-step cost curve, including sampler time and context-dependent timing corrections, to estimate accepted tokens
per unit time. Preserve prefix closure: verifying a later proposal requires its predecessors. Confidence changes
resource allocation, never the target verifier's acceptance rule.
Prove that selection does not bias the target distribution: later draft outcomes/confidences must not improperly
influence whether earlier tokens are verified. Track the provenance and age of feedback used for budget decisions,
including overlapping steps; prefix closure alone is insufficient. Add statistical tests against fixed verification.
Without a suitable confidence signal, retain fixed-length or empirically tuned verification; do not require a new
confidence head in every model or confuse token probability with calibrated acceptance probability.

Use fixed-capacity verification profiles with device-resident logical lengths and mappings. The host may select a
capacity from completed historical statistics while device work finalizes current request lengths from ready signals;
explicit dependencies and sequence generations prevent stale feedback after slot reuse. Charge padding, ranking,
packing, and synchronization to the decision; keep mandatory target progress and fairness for low-confidence requests.
Compare adaptive and fixed verification independently of draft-model choice across low and high concurrency. Revalidate
calibration after weight updates, grammar changes, or workload shifts, and disable adaptation when it loses goodput.

## 13. RL and agentic integration

### Rollout API

Expose `RolloutEngine` as a transport-free adapter over the embedded engine. Support batch and streaming
generation, partial trajectories, continuation handles, tool pauses, forks, replay, abort and resume. Agent
loops and graders run outside the scheduler. A fork shares immutable ancestry and gets a separate branch
identity and random stream. Use the state group's declared copy, snapshot or replay strategy.

**Track groups through consumption.** A submission may carry group, member and attempt IDs, a completion
rule, a policy binding and a lag bound. Treat an independent trajectory as a group of one. Deduplicate retries
by logical member and keep shared action IDs so the learner can choose how to weight common ancestry.

Bound active execution slots independently of unacknowledged result bytes and group credits. Recycle a slot
when execution ends, subject to the usual lease rules. Reserve enough result capacity to complete at least one
admitted group. Reject groups that cannot fit. Test two eight-member groups competing for eight slots with
four siblings from each finishing first. Neither partial group may prevent completion of the other.

The learner consumes a group when it accepts its actions into a specific training batch. Check lag for every
contributing policy span against the learner step that binds the batch. A later policy switch cannot reset the
age of earlier actions. Reject an ineligible synchronous group as a unit. Record a single terminal decision per
group and acknowledge it idempotently. Release credits on consumption, rejection, expiry or abandonment. Cancel
redundant work and retire its physical leases separately.

Seven finished siblings yield zero usable examples if the learner requires eight. Measure selection bias when
slow tools or long outputs correlate with reward. [Microsoft AI's production experience](https://microsoft.ai/news/rl-infrastructure-at-microsoft-ai/)
and [ARC](https://arxiv.org/html/2611.29156v1) motivate the completion and cohort tests.

### Context and action records

Keep an append-only event log from which the learner can reconstruct the exact context of **each action**.
A generation identifies its parent and records retained and inserted token spans, media bytes or immutable
references with digests, preprocessing revision, positions, segment and attention masks, and action offsets.
Record tool observations with zero action weight. Represent truncation, compaction and branches as new views
over those events. Reuse only the exact matching ancestor. The
[Mini renderer](crates/ryft-models/src/renderers/inkling_2.rs) sorts tool arguments, so even a parse and render
round trip can change the prefix.

Return sampled IDs, action masks, raw model and actual behavior logprobs, stop and truncation reasons, and
references to the realization, processor configuration, RNG and actual execution profile. Preserve sampled
stops even if stripped from the stream. Record shared metadata once per span. Keep separate fields for current
learner and optional reference-policy scores. Entropy and additional model outputs are opt-in.

Budget exact replay separately. Ordered support, transforms and per-visit expert routes can be expensive.
At 200,058 four-byte IDs per action, 4,096 actions require 3.05 GiB just for ordered support. Save it when
required, or recompute with a qualified realization and replay contract. Compact scores and digests alone
cannot reconstruct it. Label forced routes and fixed-support diagnostics explicitly.

### Learner acceptance

Start with synchronous groups pinned to one realization. In the learner, run a reduced two-branch fixture
with one tool observation, fixed positive and negative advantages, full support and identical transforms.
For a fixed set of histories, use the following diagnostic objective over action positions.

```text
ratio[t] = exp(log p_current(a[t] | h[t]) − stop_gradient(log q_behavior(a[t] | h[t])))
loss     = −sum_t advantage[t] × ratio[t]
```

Check unit ratios at matching distributions. Compare gradients with a dense oracle, perturb one stored
behavior score and verify the change in its gradient contribution. Observations condition future actions but
carry no direct loss. Update, publish, rescore the same actions and check non-unit ratios. A supervised loss
alone cannot exercise this contract. Rewards, advantages, masking choices and production objectives stay in
the learner. [Example importance-sampling interface](https://tinker-docs.thinkingmachines.ai/tinker/losses/importance-sampling/)

Measure two differences on identical histories and with matched processing.

1. **Execution mismatch.** Compare incremental behavior, batched scoring and the differentiated learner at
   the exported step. Record raw and transformed errors and the first divergent visit, route or operation.
2. **Policy lag.** Compare the learner at the exported step with the current learner. Report step and wall
   time lag, support changes, ratio tails and effective sample size at consumption.

Each policy uses its own support and normalizer. An old action outside current support has current probability
zero. If behavior support excludes actions the learner permits, importance weighting cannot recover them.
Token ratios on fixed histories also leave the distribution of histories unchanged. Qualify any correction
in the learner on Mini before enabling asynchronous updates.
[REINFORCE Zero](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) · [Refresh or Reweight?](https://arxiv.org/html/2612.02058v1)

### Colocated training and inference

Start with versioned snapshots on dedicated workers. For time sharing, coordinate sleep, offload, release
and wake above the engine. Budget optimizer moments, activation checkpoints, export staging, live state and
old weights at simultaneous peaks. The [default CUDA client](crates/ryft-xla/src/sessions/platforms.rs) uses
a process-lifetime BFC allocator. Distinguish bytes reusable by that client from memory returned to another
process. Track [live and pool bytes](crates/ryft-pjrt/src/memories.rs) and free device memory. Repeatedly run
the trainer's peak allocation between sleep and wake, then score a pinned fixture or verify reconstruction.

### Weight churn and session retention

Compare drain, refit with replay and co-resident pinned versions under identical memory and lag budgets. Set a
retention limit and expiry policy for paused sessions. Charge publication, transfer, drain and cold-prefix rebuild
to the time to consume complete groups. Start with one realization per launch. For an explicitly allowed policy
switch, record action spans and reconstruct state under the new realization as specified in
[versioned model state](#versioned-model-state). [vLLM's asynchronous RL interface](https://docs.vllm.ai/en/latest/training/async_rl/)

Investigate mixed-version kernels only when old requests strand capacity and measured memory permits. Measure
changed bytes after repacking and scale updates. [CoRoll](https://arxiv.org/html/2612.16393v1) studies BF16
Qwen3-VL models up to 8B. Validate the economics separately for Mini. Compare with
[SkyRL's Mini runs](https://docs.skyrl.ai/docs/models/inkling2#inkling-2-mini) in compatible BF16, adapter or
MXFP8 configurations. Keep the released mixed-format track separate.

## 14. Distributed architecture

### Worker groups

A worker group is a fault domain executing one SPMD model/profile over a fixed topology. It owns rank-local weights,
state pools, executables, and a local scheduler. PJRT/XLA handles the compiled collective computation inside the group.

The external control plane owns membership, discovery, health, placement, rolling updates, draining and retries.
[Artifact exchange](crates/ryft-core/src/compilation/exchange.rs) coordinates eligible compilations by key and
permits different key orders. Each worker using a private launcher must compile locally or authenticate its
own cache hit. Peer bytes cannot supply the executable for that launcher. Service membership and failure
recovery require their own protocol.

For the first tensor-parallel fallback, prefer one process owning all participants. Programs with native kernel
execution facts undergo [local participant checks](crates/ryft-xla/src/kernels/distributed.rs), and
`DistributedKernel` stages through the host. Qualify multi-process launches, group failure and collective
ordering separately before enabling them for the serving path.

On one host, compare [authored peer kernels][peers] with the [CUDA collective provider][collectives]. Keep the
per-rank input ownership, output order and progress protocol explicit. For example, in a full gather each rank
contributes one immutable shard. In round `d` from 1 through `N − 1`, destination `r` receives from `(r + d) % N`
into a distinct slice. The [launcher][copies] starts local computation first. Each consumer waits for its own
incoming copy. The separate two-rank staged protocol checks readiness once and falls back to immutable sources.
Neither protocol requires the peer grid to make progress while a consumer spins.

The CUDA submission drains every rank, including on cancellation. Its 30-second polling timeout starts after
enqueue and cannot interrupt a blocking library call. An uncertain completion retains the resources and rules
out session reuse. A serving deadline may expire earlier. Suppress publication at that deadline while retaining
ownership until quiescence or worker recovery.

### MoE topology and expert placement

Qualify Mini's routed experts on one worker. Evaluate attention data parallelism with expert parallelism and
phase-specific layouts once observed capacity, expert skew or throughput justifies another rank. Sweep group size within
the actual fabric. Larger groups can improve expert batches while increasing dispatch and synchronization costs and
widening the failure domain. Compare fused dispatch, compute and combine with separate operations under the same
provider contract. Check graph compatibility and measure peak memory when communication and computation overlap.

Measure per-expert demand and slowest-rank/mean step time. Add redundant hot-expert placement and periodic rebalancing
only when skew justifies the extra weight memory and transfer cost. Version placement maps; fence weight moves and
publish a consistent map across ranks before new dispatches can use it. Benchmark routing drift, cold experts, and
rebalancing intervals including their stalls. On rank failure, recover the worker group coherently; changing EP size
requires a newly validated topology/profile and state handoff, not an in-place change to outstanding collectives.

### Routing

Route with a scored combination of:

- model/adapter/weight readiness;
- reusable prefix/state location and the uncached prompt length it implies;
- queue and page pressure;
- predicted TTFT/TPOT slack;
- topology and transfer cost;
- tenant/fairness policy.

Publish block/state events asynchronously. The router's global index is advisory; the selected worker validates leases
and capacity before admission.

### Aggregated and P/D modes

Worker roles are capabilities: aggregated, prefill, decode, draft, score, or hybrid. A role is runtime state of a
worker that holds the weights, so a later planner can change it after a drain without a reload. An offline
simulator/profiler and online planner choose parallelism and pool ratios.

Begin with aggregated single-node and multi-GPU execution. Add disaggregation only after a measured transfer path and a
workload demonstrate better SLO goodput. When it is added, it has the following shape.

- **Every decode-capable worker can prefill.** Disaggregation adds a remote prefill option to an aggregated
  worker. On a failed or late transfer, resolve the owner epoch before local fallback or replay.
- **Placement is per request.** A request stays local when its uncached prompt is short, when it continues a
  conversation whose state the worker already holds, or when the prefill pool is busy. It goes to remote prefill
  when the uncached prompt is long and the decode worker lacks headroom to absorb it without violating decode
  deadlines. Thresholds come from the measured transfer bandwidth and prefill cost of the deployment. Fixed defaults
  from another engine are starting points for a sweep.
- **Choose the decode destination first.** Select it by state location and headroom, then choose a remote
  prefiller if warranted. Reserve destination pages before prefill. The prefiller retains ownership until a
  successful [attach](#state-handoff). The destination then owns the sequence until a later migration or release.
- **Prefer local append after handoff.** Keep the conversation on the decode worker. Measure the cost of
  returning state to a prefiller against appending locally before enabling that optimization.
- **Transfer a resumable sequence.** Include the prediction row or replay strategy before the first draw,
  or the pending sampled input and its score after that draw. Check every state group, layout mapping and
  private continuation field under the [handoff protocol](#state-handoff).
- **Workers publish state events from the start.** The router's estimate of uncached length, state location and
  decode headroom comes from these events. They are advisory. The selected worker validates leases and capacity.

Splits beyond P/D each need their own evidence. Candidates are a separate encoder pool for images, draft and verify
on different workers, attention and expert computation on different workers, and phase-specific hardware. The
handoff contract and role model above are meant to leave them possible. None is planned.

## 15. Production surface and observability

### Service behavior

- OpenAI-compatible chat/completions/responses where practical, plus embeddings and tokenization.
- Streaming with bounded queues and cancellation propagation.
- Admission control, deadlines, priorities, tenant quotas, rate limits, and load shedding.
- Request hints as typed, optional protocol fields: priority class, predicted output length, conversation ID,
  retention request for an expected pause, and prefix warm-up. Each maps to the scheduler input in section 7.
- A sharing domain on every request. It defaults to the authenticated tenant, and a caller may narrow it with a salt.
- Health/liveness/readiness, graceful drain, rolling model/adapter update, and reproducible configuration snapshots.
- Tokenizer/chat-template adapters are CPU components and can scale separately from GPU workers.
- Python bindings wrap the Rust API; they do not become an internal execution plane.

Keep protocol conversion, a canonical conversation representation, model-specific prompt/token encoding, and streamed
output parsing separate from execution. Use the pinned Inkling renderer and image processor for the first model.
Version templates with the tokenizer; test tool/reasoning boundaries, stop sequences split across chunks, token usage,
and round-trip protocol fixtures. User text resembling control tokens must remain text unless explicitly encoded as
trusted structure. Rendering a schema in a prompt does not enforce it: structured decoding remains an engine contract.

### Model loading and deployment artifacts

Use a small model-source interface for local files and later Hugging Face/object-store range reads. Resolve immutable
checkpoint/tokenizer revisions before loading; verify tensor names, shapes, dtypes, and shard completeness before
publication. Bound host staging and concurrent reads, load required shards directly where supported, and make partial
loads cancellable and reclaimable. Remote access still transfers bytes; distinguish avoided intermediate copies from
network, host-to-device, resharding, and conversion costs. Use the weight-publication protocol specified in section 7.

Ship target-specific runtime/provider artifacts with pinned compiler, PJRT, kernel, and driver compatibility metadata.
Document compilation and warmup requirements separately from binary packaging; a self-contained server does not imply
all model profiles are precompiled. Readiness requires loaded weights and validated warmed profiles. Keep the initial
NVIDIA package small and reproducible; expand accelerator support through a model/feature/dtype/topology capability
matrix with numerical, mutation, capture, and completion tests on each claimed platform.

### Metrics and traces

Collect the following measurements per workload class and profile.

| Scope | Measurements |
|---|---|
| User experience | First-token, inter-token, queue and end-to-end latency, delivery backlog, session goodput and missed deadlines |
| Scheduling | Decision reasons, predicted and actual step time, occupancy, padding, profile misses, starvation and overload |
| State | Page use, reusable prefix length, compatibility misses, replay distance, copy-on-write, eviction, preemption and tier transfer |
| Execution | Actual providers, launch duration, compilation and cache activity, outstanding receipts, quarantined bytes and delayed commits |
| Generation | Prompt and output counts, proposed and accepted tokens, discarded work and useful output per GPU-second |
| RL | Group credits, consumption and rejection reasons, useful actions, learner wait, lag at consumption and publication delay |
| Operations | Collective and network time, version drain, ownership reconciliation, cancellations, retries, failures, energy and cost where available |

Use Prometheus-compatible metrics and OpenTelemetry traces. Correlate request, scheduler step, PJRT launch, kernel, and
transfer IDs. Provide a deterministic flight recorder that captures scheduler inputs/decisions without copying model
payloads.

## 16. XLA/PJRT work required

The underlying PJRT layer already implements many useful low-level capabilities. Reuse them, but treat serving arena
ownership, overlapped execution, and failure-safe state publication as new contracts that require physical proof.

### P0 — physical feasibility and first competitive profiles

M1 requires correct tokens, routed execution, bounded memory and safe publication. Verify each optimization
independently on the selected backend. An uncaptured or serialized profile can qualify on its measured results.

- [ ] **Submission.** Establish the [receipt contract](#submission-commit-and-reclamation) before output
      reconstruction. Join [PJRT completion callbacks](crates/ryft-pjrt/src/programs.rs) and
      [asynchronous copies](crates/ryft-pjrt/src/buffers.rs). Test caller drop, partial submission and delayed
      errors. Track rank-consistent launches, participation and recovery before using multiple devices.
- [ ] **Ownership.** Start with a unique owner of each slab and a serialized chain of returned handles. Page
      leases hold logical ranges and dependencies. Extra array clones can disable donation. Inspect
      [alias assignment](crates/ryft-xla/src/lowering/programs.rs), [donation](crates/ryft-xla/src/execution.rs)
      and actual copy volume separately. Swap equal-shaped K and V outputs and retain a cloned shard in negative
      tests. Reject silent pool-sized copies on an in-place path. [XLA aliasing](https://openxla.org/xla/aliasing)
- [ ] **Writes.** Keep dynamic page IDs in arrays. Ryft's [kernel verifier](crates/ryft-kernels/src/initialization.rs)
      requires statically qualified launches and rejects unordered overlapping non-atomic mutable windows.
      Use structurally disjoint windows or a qualified native provider with validated write sets. Test duplicate
      destinations, inactive rows and stale slot generations. Measure serialization on disjoint pages of one
      pool. Allow concurrency only at a granularity the backend proves safe.
- [ ] **Profiles.** Build fixed-capacity profiles with active masks, lengths, slots and prediction rows. Pair
      a CUDA paged attention path with a reference fallback. Qualify packed experts, scoring and provider
      composition on the same execution path. Reuse the existing kernel ABI where possible. Version independently
      distributed artifacts and declare the ROCm capability boundary.
- [ ] **Overlap.** [Assertions and I/O](crates/ryft-xla/src/lowering/programs.rs) can introduce
      [host waits](crates/ryft-xla/src/execution.rs). Where valid, use functional state, explicit device status
      and guarded writes. Preserve required validation and effects. Trace metadata slots, future tokens, status
      readback and dependencies across profiles. Exclude implicit waits and full-logit readback from fast paths.
- [ ] **Capture, if used.** Qualify [replay](#command-buffersgraphs) only on supported paths. Refit, evict and
      tear down while older work drains. Verify workspace lifetime, registrations, retained modules and graph memory.

### P1 — production scale

- [ ] Extend the proven local execution protocol with distributed execution contexts, worker incarnation IDs, and
      rank-consistent recovery; callbacks and completion-safe cancellation are already P0 prerequisites.
- [ ] Complete multi-slice execution configuration and rank-consistent error propagation.
- [ ] Build sharded hot weight replacement and adapter updates without recompiling unchanged executable profiles.
- [ ] Tune Mini's `NVFP4` and `MXFP8` experts by profile, then evaluate quantized KV, fused sampling and collectives.
- [ ] Add a transport provider for whole-bundle state handoff with device-to-device transfer, registered buffers and
      epoch-checked cancellation. Evaluate layerwise streaming with compute/communication overlap afterwards, using
      the per-visit readiness fences and a single ownership decision.
- [ ] Extend or avoid multi-device bounded bucketing based on evidence; fixed physical profiles remain the default.
- [ ] Expose per-operation/profile tracing and scheduler-consumable cost observations.

### P2 — additional platforms and tuning

- [ ] Capability-parity plans for CUDA, ROCm, TPU, CPU, Metal/other PJRT targets.
- [ ] Profile-guided background retuning and compatible executable replacement using real serving traces.
- [ ] Automated kernel/profile regression isolation and safe rollback.
- [ ] Evaluate the existing static compiled-function batching wrapper for homogeneous offline rollout profiles.

## 17. First milestone and execution plan

**M1 is end-to-end Inkling 2 Mini inference on the released checkpoint.** A caller supplies messages (including an
image), receives streamed tokens through the embedded Rust engine and scores the generated continuation. I2
pairs the first full-checkpoint text generation with a reduced learner test. I5 completes image input and
continuous batching on one worker group. Ordinary autoregressive generation uses the published expert
quantization semantics. Full-checkpoint RL qualification, DSpark, HTTP and expert parallelism have later gates.

Use the checkpoint in the [model and training plan](plan-inkling-2-mini.md). Share its import mapping, renderer,
visit schedule, vision encoder semantics, logical parameters and teacher-forced scorer. Reduced fixtures shrink
widths, expert counts and sequence lengths while preserving all three passes, the six-layer attention pattern,
independent histories, four message reads, both expert formats and image insertion for multimodal cases.

Use the pinned Transformers implementation for structure and compatible intermediate tensors and NeMo for BF16
training gradients. For M1 record teacher-forced and incremental target scores from a pinned release-numerics vLLM
or SGLang build, or a reference whose rounding has been validated against it. Their route-weight placement can differ
in floating paths. Freeze container digests, settings and fixtures. [Model reference contracts](plan-inkling-2-mini.md#artifact-import-and-training-numerics)

### Phase 0 — model bring-up and physical feasibility in parallel

#### Remaining Phase 0 Work

At `4acd5c9fe`, budget **about 9.5k production, 3.9k documentation and 20.1k test lines** for the remaining
single-B200 work. The original checklist below defines acceptance. Its nine items remain open because each
requires evidence beyond the existing components. The following steps separate implementation from qualification.

**Already available**

- [Mini import](crates/ryft-models/src/inkling/importer.rs) supports both floating masters and packed weights.
  The [decoder](crates/ryft-models/src/inkling/decoder/mod.rs) has loss and chunked execution tests.
  The [trainer](crates/ryft-experiments/src/inkling_2.rs) has reduced floating and block-scaled step tests.
  Reuse the [renderer](crates/ryft-models/src/renderers/inkling_2.rs) and
  [image processor](crates/ryft-models/src/inkling/vision.rs). These do not establish release first-token parity.
- The [B200 protocol](plan-inference-performance-metrics.md#b200-measurement-protocol) pins the Mini checkpoint,
  competitor versions and Fleet replay. [Section 18](#18-benchmark-and-acceptance-strategy) gives numeric goals.
  Those competitor runs used a different concurrency and context envelope from the first Ryft experiment.
- [Grouped page submission and commit](crates/ryft-kernels/src/pages.rs),
  [completion through reconstruction errors](crates/ryft-xla/src/execution.rs) and
  [persistent compiler caches](#compiler-and-cache-reuse) exist. The engine still has to coordinate row commits,
  join copy completion and prove reuse for its own profiles.
- [Routed projections](crates/ryft-models/src/experts.rs), [tiled scores](crates/ryft-models/src/scoring.rs)
  and [CUDA comparison tests](crates/ryft-experiments/src/inkling_2_decode/benchmark.rs) provide reference paths.
  The [Blackwell tests](#blackwell-evidence-and-limits) cover a different attention layout. They cannot qualify
  Mini's combined state updates or prove packed expert residency.

**Order and estimates**

Start A, B and C independently. C through E establish the executor. Run F and I in parallel once E passes and
the required inputs are ready. G and H can proceed independently of the engine. J joins both tracks. Dependencies
below govern acceptance. Test cases and inputs can be prepared earlier.

| Step | Requires | Production | Docs | Tests | Total |
|---|---|---:|---:|---:|---:|
| A. Release fixtures | — | 410 | 240 | 800 | 1,450 |
| B. Workloads and memory budget | — | 110 | 220 | 1,790 | 2,120 |
| C. Engine contracts | — | 1,813 | 778 | 2,228 | 4,819 |
| D. Virtual clock and faults | C | 1,570 | 470 | 4,000 | 6,040 |
| E. Compiled executor | D | 1,790 | 550 | 2,850 | 5,190 |
| F. Cache reuse | E | 540 | 240 | 750 | 1,530 |
| G. Packed experts | A, B | 1,000 | 420 | 1,930 | 3,350 |
| H. Prediction rows and scores | A, B | 100 | 120 | 920 | 1,140 |
| I. Paged attention | B, E | 1,710 | 515 | 2,860 | 5,085 |
| J. Changing batch | F, G, H, I | 500 | 320 | 2,005 | 2,825 |
| **Remaining** | | 9,543 | 3,873 | 20,133 | 33,549 |

**Completion checks**

- [ ] **A. Freeze the reference inputs.** Run the reduced token-to-loss test with the pinned configuration.
      Record artifact digests, rendered IDs, image spans and both import views. Save independent first-token
      scores and IDs for the released Mini checkpoint and known W13 and W2 tiles for both expert formats.
      Reject stale or mismatched fixtures. A matching generated string alone cannot validate rounding.
- [ ] **B. Freeze the experiment.** Register parity, interactive, saturation and rollout traces with thresholds,
      unsupported combinations and environment metadata. Derive live KV, convolution state, metadata, weights
      and scratch bytes for the four-slot envelope below. Compare with measured available memory before launch.
- [ ] **C. Define the smallest executable contract.** Create the crate and feature boundaries in
      [section 6](#6-crate-boundaries). Define plans, leases, generations, submission receipts, completion
      and per-row commit decisions. Compile without a backend. Test rejection before access versus uncertain
      submission. Defer the public streaming engine to Phase 1.
- [ ] **D. Prove ordering without a GPU.** Drive append-only, sliding-window and recurrent state through the
      same virtual clock. Run [the overlapping A/B and B/C launches](#submission-commit-and-reclamation).
      Inject cancellation, stale callbacks, failed reconstruction, caller drop and late failure. Assert exact
      publication order, quarantine on uncertain writes and exactly-once reclamation after quiescence.
- [ ] **E. Repeat on a tiny XLA program.** Use fixed shapes and serialized uncaptured launches. Track the native
      receipt through computation and copies. Delay token feedback, swap same-shaped K/V outputs and retain a
      cloned shard. Verify alias identity, actual bytes copied, metadata lifetime and safe reuse against D.
- [ ] **F. Measure compilation and reuse.** Bind one live compiler. Run fresh processes with disk caching off,
      empty, kernel-only warm, executable-only warm and both warm. Change the enclosing program and kernel
      independently. Check results and hit counters and separate binding, admission, load, compile and first-run time.
- [ ] **G. Qualify the packed projections.** Use A's references for one real NVFP4 and one MXFP8 layer.
      Exercise one and four decode rows, prefill, inactive rows and skew. Check scales, top-eight IDs, weights
      before W2 quantization and outputs. Inspect actual grouped work, persistent bytes, peak scratch and cold
      compilation. Reject a provider that expands all experts. Record unsupported profiles explicitly.
- [ ] **H. Qualify scoring.** Compare selected and tiled scores with the dense head on identical hidden states.
      Include empty and repeated rows, shifted labels and chunk boundaries. Measure normalization error, time,
      peak temporary logits and whether a chunk with zero predictions skips the vocabulary projection.
- [ ] **I. Qualify Mini's page updates.** Compare a contiguous oracle with private replacement on CUDA.
      Cover 24 query and eight KV heads, local and global visits, relative scores, sink and convolution history.
      Check untouched bytes and generations under ring wrap, shared tails, duplicate destinations and failures.
      Inspect buffer assignment and copy traffic. Require separate evidence before enabling in-place updates.
- [ ] **J. Run the changing batch.** Replace a row while a prior readback is delayed. Vary lengths and page IDs.
      Compare accepted tokens and state with the serialized oracle. Trace packing through release, report peak
      bytes and host stalls, and choose the first optimization. Carry the trace to I5 for full-checkpoint replay.

**Estimate basis**

The [step-by-file CSV](plan-inference-phase-0-estimates.csv) allocates incremental nonblank lines to each step.
The table below sums repeated paths. It covers 12 existing and 18 proposed files. Inline tests and test-only
benchmark modules count as tests. Rustdoc and guides count as documentation. Hardware time, generated data,
training work, optional capture, custom native kernels and full-model I5 integration are outside these counts.

The [original allocation](plan-inference-estimates.csv) reserves 45,000 lines for Phase 0. The revised estimate is
11,451 lines lower. That difference includes reuse, changes in scope and reclassification of test-only code.
It does not measure completed lines or percent completion. Use this estimate in place of the Phase 0 row when
forecasting remaining work. Keep the original row for the [whole-roadmap comparison](#21-implementation-size-estimate).

Assume the existing PJRT, XLA, page pool and readback contracts suffice for serialized execution. Reopen those
paths only if D, E, F or I exposes a missing guarantee. Reuse the competitor recipes and defer a service client
and Gemma-specific work. Keep portable fixture loading outside the cuTile feature. The attention estimate covers
a feasibility probe in the future provider module. Reconcile reuse before estimating its Phase 1 production path.
The largest uncertainties are packed prefill support and page ownership. Re-estimate after E, G and I.

<details>
<summary>Remaining lines by repository path</summary>

| Repository path | Steps | Production | Docs | Tests | Total |
|---|---|---:|---:|---:|---:|
| `Cargo.toml` | C | 3 | 0 | 0 | 3 |
| `crates/ryft-experiments/Cargo.toml` | J | 0 | 0 | 5 | 5 |
| `crates/ryft-experiments/README.md` | A, B, G | 0 | 280 | 0 | 280 |
| `crates/ryft-experiments/src/bin/inkling_2_decode.rs` | A, B, H | 250 | 90 | 380 | 720 |
| `crates/ryft-experiments/src/inkling_2_decode/benchmark.rs` | B, G, H, J | 0 | 260 | 2,010 | 2,270 |
| `crates/ryft-experiments/src/inkling_2_decode/cohorts.rs` | B | 0 | 0 | 450 | 450 |
| `crates/ryft-experiments/src/inkling_2_decode/experts.rs` | G | 800 | 220 | 1,000 | 2,020 |
| `crates/ryft-experiments/src/inkling_2_decode/metrics.rs` | B, J | 0 | 0 | 550 | 550 |
| `crates/ryft-experiments/src/inkling_2_decode/mod.rs` | B | 10 | 10 | 20 | 40 |
| `crates/ryft-experiments/src/inkling_2_decode/traces.rs` | B, J | 0 | 0 | 600 | 600 |
| `crates/ryft-experiments/src/inkling_2_fixtures.rs` | A | 250 | 75 | 450 | 775 |
| `crates/ryft-experiments/src/lib.rs` | A | 10 | 10 | 20 | 40 |
| `crates/ryft-inference/Cargo.toml` | C | 70 | 8 | 18 | 96 |
| `crates/ryft-inference/README.md` | C, F, J | 0 | 340 | 0 | 340 |
| `crates/ryft-inference/src/conformance.rs` | D | 1,250 | 350 | 2,200 | 3,800 |
| `crates/ryft-inference/src/executors.rs` | C, D | 870 | 260 | 1,250 | 2,380 |
| `crates/ryft-inference/src/lib.rs` | C | 90 | 120 | 60 | 270 |
| `crates/ryft-inference/src/scheduling.rs` | C, D | 550 | 190 | 800 | 1,540 |
| `crates/ryft-inference/src/states/mod.rs` | C, D | 550 | 180 | 900 | 1,630 |
| `crates/ryft-inference/src/xla/attention.rs` | I | 1,000 | 290 | 1,500 | 2,790 |
| `crates/ryft-inference/src/xla/conformance.rs` | E, F, I, J | 1,760 | 510 | 2,450 | 4,720 |
| `crates/ryft-inference/src/xla/mod.rs` | E, I | 100 | 55 | 110 | 265 |
| `crates/ryft-inference/src/xla/profiles.rs` | E, F | 680 | 210 | 850 | 1,740 |
| `crates/ryft-inference/src/xla/states.rs` | E, I | 1,000 | 300 | 1,350 | 2,650 |
| `crates/ryft-inference/tests/feedback.rs` | E, J | 0 | 0 | 950 | 950 |
| `crates/ryft-inference/tests/submission.rs` | D, I | 0 | 0 | 1,300 | 1,300 |
| `crates/ryft-models/src/experts.rs` | G | 120 | 40 | 300 | 460 |
| `crates/ryft-models/src/inkling/decoder/layers.rs` | G | 80 | 30 | 200 | 310 |
| `crates/ryft-models/src/inkling/importer.rs` | A | 50 | 25 | 180 | 255 |
| `crates/ryft-models/src/scoring.rs` | H | 50 | 20 | 230 | 300 |
| **Remaining** | | 9,543 | 3,873 | 20,133 | 33,549 |

</details>

#### Phase 0 Acceptance Checklist

- [ ] Use the [T0 import views](plan-inkling-2-mini.md#t0-specify-the-model-at-the-file-boundary) and
      [T4 expert fixtures](plan-inkling-2-mini.md#t4-qualify-release-precision-and-trainable-exports). Run a reduced
      token-to-loss step and obtain a pinned full-checkpoint first-token fixture. Stage the renderer, processor
      and small test inputs with the same artifact manifest.
- [ ] Start on one NVIDIA Blackwell worker in aggregated mode. Proposed first experiment is one B200, at most four
      sequences, 4,096 combined positions per sequence, including image tokens, with generation capped at 128. Budget
      pool capacity from the actual live groups and lengths. Record precise hardware, available memory, topology, and
      software before the first run. Expand beyond this envelope only with measured headroom.
- [ ] Register separate parity, interactive-serving, saturated and rollout traces and section 18's thresholds before
      tuning. Pin the supported vLLM and SGLang Mini recipes. Include unsupported precision/feature combinations in the
      report. A DeepSeek-only implementation supplies mechanism experiments.
- [ ] Exercise the [submission and commit tests](#submission-commit-and-reclamation) with a Rust executor and
      virtual clock. Use append-only, windowed and tiny recurrent models with one scheduler. A tiny compiled
      XLA model checks real aliases, metadata slots, completion and token feedback. Start serialized and
      uncaptured. Qualify additional capabilities under [P0](#p0--physical-feasibility-and-first-competitive-profiles).
- [ ] Warm the first profiles with one live compiler. Check [both cache tiers](#compiler-and-cache-reuse)
      in fresh processes with caching disabled, empty, each tier warm alone and both warm. Verify hits and
      results. Report binding, admission, artifact load, XLA compilation or restore and first execution separately.
      Change the enclosing program and then the kernel to check which work repeats.
- [ ] Run the Mini plan's [selected expert benchmarks][selected-experts] for decode and prefill. Record which provider
      qualifies for each profile, its cold compilation cost and its peak memory use. Verify that packed weights stay
      resident across layer visits. Compare packed tiles, scales, weighted activations and outputs with the T4 fixtures.
      Exclude all-expert dequantization and dense execution from M1 qualification. Reuse the [routed test][routed] for
      ordering, cancellation and generation checks. Its floating projections serve only as a control.
- [ ] Benchmark selected prediction rows and tiled scoring against the dense head. Trace temporary logits, peak
      memory, score alignment, normalization error and elapsed time. Verify that intermediate prefill chunks
      without prediction rows can skip the head.
- [ ] Probe paged CUDA attention with Mini's 24:8 head layout, learned relative scores and sink, local and global
      visits, mixed lengths and convolution updates. Compare contiguous execution, private page replacement and a
      qualified in-place path if available. Check every touched and untouched page, tail and generation. Include
      inactive lanes, ring wrap, shared prefixes, partial writes, cancellation and unknown quiescence. Inspect HLO,
      buffer assignment and traces for hidden copies, whole-pool serialization and metadata-slot lifetime.
- [ ] Exercise a changing batch on the tiny compiled model. Replace one row between launches, change lengths and
      page IDs, and delay a previous readback. Repeat at I5 with the full model. Include packing, upload, routing,
      attention, scoring, sampling, status transfer, acceptance and release. Account for preparation, rebinds,
      device time, host idle time and peak live bytes. Use the complete trace to choose the first optimization.

Start with functional contiguous buffers and serialized completion wherever necessary to obtain correct tokens.
Stabilizing a shared mutable arena requires a proven physical ownership and completion mechanism. Adding overlap,
graph replay or a performance claim requires the corresponding trace and fault evidence. These experiments can
continue while the reference model generates its first tokens.

### Phase 1 — full-checkpoint generation, then continuous serving

| Integration gate | Deliverable | Acceptance |
|---|---|---|
| I1. Full-sequence reference | One model definition, trainable reduced instance, full released weights, renderer and scorer. | Match layer taps, selected experts, loop boundaries and next-token scores against pinned fixtures. Import the tensors by physical layer exactly once. |
| I2. Text and learner integration | Render, prefill contiguous state, decode, stream, stop and score through the embedded API. Run the reduced T1 learner fixture in parallel. | Match incremental and teacher-forced scores across chunks and the local window. Detect a perturbed visit. Pass the [action-gradient test](#learner-acceptance) and publish a real reduced update. |
| I3. Image-conditioned output | Preprocess a real image, encode it, map patch outputs to the rendered positions and run I2 on the combined prompt. | Match visual embeddings, rendered IDs/positions and scores to an independent implementation. Change the pixels with fixed placeholder/token IDs and check the expected change in scores. Stream a complete answer to a held-out prompt. |
| I4. Paged execution | Bind a state bundle to each sequence. Install the same model behind paged append/decode and fixed-capacity profiles. | Match I2/I3 across chunking, partial pages, local eviction, mixed prompt lengths and batches. Include convolution histories in checkpoint/cancellation tests. Suppress rejected or failed writes and reclaim after the last fence. |
| I5. Continuous stream and score | Admit a second request during decode, interleave bounded prefill and decode, stream completed tokens, cancel one request and score the other's exact token history. | Run real text and image fixtures on the full checkpoint. Show bounded memory, stop reasons, independent output-token counts, no per-token compile, and correct reuse of a cancelled slot. Measure TTFT, ITL, HBM, compute, state traffic and idle time. Record performance gaps. |

**I2 learner test.** Use two branches and one tool observation. Export an immutable realization and replay
before and after the update. Delay a shard export and attempt another donating update. Verify that the update
waits or the export uses independent storage. Inject conversion failure. The old worker must still score its pinned
fixture and no reader may observe a partial snapshot.

**I4 state test.** Inject a complete prefix hit at a page and local-window boundary before building the
production index. Fork with two samplers. Test a retained row and replay, a pending token, a rejected draft
and a stop in conformance. Check the next distribution, subsequent state, RNG position, action offsets and
visible stream against cold execution. Exercise private hypothetical histories with the two-token example
in [section 12](#speculation). These tests require neither a production drafter nor a remote transport.
Save separate tuning and held-out traces with per-visit lengths, page mappings, route histograms and prediction
rows. Record the reference state changes, route IDs and selected log probabilities for provider comparisons.

**I5 lifecycle test.** Stream, pause, resume and score one trajectory with another request in flight. Use a
stalled reader, delayed callback and cancellation. Verify bounded queues, no duplicate output after resume,
continued progress for peers and completion-safe slot reuse. Record uncached length, state location, prediction
rows, domain and realization compatibility. Exercise transfer reservations in the simulator.

An instrumented or emulated computation qualifies for numerical validation only when it preserves the selected
activation/weight rounding and all nonlinearities. Record emulation, storage expansion and transfers. Native
mixed-format providers enter when they pass the same fixtures and win on the intended shapes. Capture/replay,
prefix reuse, DSpark, a sharded trainer and production service packaging each have separate acceptance criteria.
A BF16 dequantized pass remains diagnostic until release-format parity passes. M1 requires T4 forward semantics
on routed packed inputs, with verified emulation permitted for arithmetic. T2 full tuning and T4 fast backward
can proceed independently. Start full-checkpoint rollout qualification when I2 and a trainable checkpoint
are available.

### Phase 2 — prefix reuse, mixed scheduling, and retention

- [ ] Compare uncaptured execution with supported segmented and whole-step replay. Try dependent launch for
      eligible linked kernels only. Ablate fusion and graph replay separately on low-latency and saturated workloads.
- [ ] Replay I4 and I5 with a model-sized page pool. Vary distinct pages touched, prefix reuse and placement
      independently of logical length. Include a working set across visits larger than device L2, local-window
      transitions, one to four active rows, changing membership and mixed prefill/decode. Record bytes read and written,
      time per visit, complete step latency and deadline misses. Use these traces to rank the Phase 4 experiments.
- [ ] Add prefix indexing, partial-page COW, eviction and preemption with replay. Compare selective and periodic
      [checkpoint retention](#checkpoint-retention) under the same capacity. Include producer mismatches and
      cross-profile fallback. Distinguish a matching key from a resumable boundary.
- [ ] Evaluate grouped cascade decode attention with reusable runtime group metadata, ordinary paged fallback, and
      deadline/fairness bounds. Start with independent groups; gate hierarchy on measured benefit.
- [ ] Tune chunked prefill and mixed `extend` execution against homogeneous profiles using token and state budgets.
      Add deadlines/slack, fairness/starvation bounds, and deterministic scheduler decision replay. Compare calibrated
      time-budgeted chunks with fixed chunks under mixed context lengths, including prediction error and fallback.
- [ ] Extend pause and resume with session retention, expiry and cost-aware admission for returning tool calls.
      Choose keep, demote or drop per paused sequence from the predicted pause and measured reload cost, and compare
      that policy with a fixed TTL and with LRU on the registered agent traces.
- [ ] Exercise [handoff](#state-handoff) between two local pools before and after the first draw. Stall a reader
      between commit and delivery, drop an acknowledgement, cancel during a copy, expire a lease, retry attach
      and inject partial imports. Prove single ownership, no early reuse, and identical scores and output to an
      unmoved sequence.
- [ ] Test identical inputs and forced index collisions across domains. No state, corpus entry or reusable hit
      may cross domains. Document remaining contention and any dedicated resource partitions.
- [ ] Run steady arrivals, an overload burst and recovery while tools return, readers stall and groups approach
      expiry. Check rejection, starvation, backlog, cache recovery and time to restore baseline goodput.
- [ ] Extend conformance coverage for each feature, including hybrid checkpoint validity and shared-prefix cancellation.
      Validate ring wraparound, speculation headroom, and checkpoint-copy completion; keep approximate replay disabled
      unless a separate model-specific quality contract and cache identity have been accepted.
- [ ] Run controlled ablations for prefix retention, mixed execution, and lookahead, including cold-cache and hostile
      reuse distributions. Separately ablate cascade attention with prefix storage reuse held constant; vary group size,
      prefix/suffix lengths, and independent/nested roots. Charge grouping/planning costs and measure KV traffic.
      Diagnose padding, launch, kernel, and state-memory costs against the registered budgets.

Phase exit: the first full Mini workload/SLO envelope is reproducible against pinned baselines with bounded starvation,
stable memory, and attributable latency and goodput. State and request invariants remain shared across executors.

### Phase 3 — weight updates and rollout qualification

Build on the reduced I2 learner test. Full-checkpoint qualification can proceed independently of Phase 2 tuning.

- [ ] Change image bytes with identical placeholder IDs and repeat a continuation after an encoder refit. Verify
      reconstruction from the pinned media and confirm old image features and prefix pages cannot satisfy the new key.
- [ ] Add snapshot prepare/validate/publish/drain/reclaim, version-aware cache invalidation, and bounded old-version
      retention. Use the Phase 0 memory policy and add tensor parallelism now if required for double buffering.
- [ ] Generate and score a full-checkpoint group, compute a learner loss that uses the recorded behavior scores,
      update parameters or an adapter, and publish through disk or colocated transfer. Repeat without restarting.
      Require the expected score changes, stable pinned sessions and no recompilation of compatible programs.
- [ ] Fail a shard export, conversion and partial install. Test rollback, old-policy replay, bounded retention,
      export fencing and measured overlap with the trainer's peak allocation. Restore or reject expired sessions.
- [ ] Replay actions on both sides of a context edit, branch, tool result and truncation. Include a stripped stop.
      Compare execution mismatch at the exported step separately from lag at consumption. Test changed support.
- [ ] Exercise synchronous barriers first, then bounded lag with retries, incomplete groups, slow high-reward
      branches and reordered acknowledgements. Deduplicate logical members and return credits on every terminal
      outcome. Test both ordinary and budgeted replay metadata.
- [ ] Compare time to consume `K` groups from a fixed cohort and useful actions per GPU-second under churn, tool pauses
      and retention. Include publication, reconstruction, discarded work and learner wait time.

Pass when the learner repeatedly consumes eligible groups within the registered memory, probability and lag
bounds. Explain performance against the integration baseline before expanding decoding and service features.

### Phase 4 — advanced lifecycle, decoding, and scale

Deliverables:

- [ ] Expand tensor-parallel Mini performance/topology coverage; initial support has already shipped if earlier memory
      or SLO gates required it. Complete multi-rank failure handling before accepting each new topology.
- [ ] Compare larger batches on one worker, independent replicas, TP and EP for actual expert occupancy and fabric.
      Add pipeline/context sharding when the memory or latency envelope warrants it.
- [ ] Add production fork/checkpoint/rollback for best-of-N/tree rollouts and richer speculative state strategies.
- [ ] Add sleep/offload/wake, colocated role arbitration, and collective/RDMA weight transfer where measured demand
      justifies them. Complete conformance coverage alongside each feature.
- [ ] Add grammar compilation/masking through a wrapped grammar engine, then deterministic-span fast forwarding with
      forced tokens verified by default.
- [ ] Start speculation with deterministic suffixes, fixed-width profiles and device-side target sampling
      with prefix matching. Pass the enumerated-distribution tests. Qualify stochastic chain or block verification
      only for supported proposals. Measure the cost of retained probabilities and rollback.
- [ ] Compare Mini's supplied DSpark drafter with ordinary decoding and with the suffix proposer at low and high
      concurrency, with explicit verification/rollback for KV, conv state and feature taps. Add adaptive width only
      after a calibrated fixed-width baseline preserves the declared sampling distribution. Measure acceptance
      against policy lag after weight updates.
- [ ] Use the [post-M1 comparison](#post-m1-kernel-optimization) if small-batch profiles show avoidable launches
      or memory traffic. Qualify a winning decode variant in the [service comparison][service-comparison].
- [ ] Expand the adapter registry and evaluate quantized KV independently of the released expert formats. Batch
      requests with different adapters over shared base weights, with the policy revision pinned per rollout window.

- [ ] Bring up Qwen3.6 27B as the second model, including hybrid recurrent/attention state behind the existing
      `SequenceState` and scheduler contracts.
- [ ] Benchmark phase-specific attention-DP/EP layouts, fused expert providers, packing and skew on Mini.
      Gate redundant expert placement/rebalancing on measured benefit and coherent map/weight publication.
- [ ] Reach CUDA/ROCm provider parity for the supported feature slice or publish explicit capability degradation.

Exit gate: multi-rank failures fail coherently; Mini performance scales predictably; Qwen requires no scheduler or
request-lifecycle fork; advanced features improve their target traces without unacceptable default-workload regressions.

#### Post-M1 Kernel Optimization

Use Phase 2 traces and the new Phase 4 workloads to choose experiments. Each is optional. Keep the ordinary
path when the trace shows no material gap. The [kernel comparison protocol](#kernel-comparison-protocol) applies
to every candidate. Require the [service comparison][service-comparison] before claiming an engine improvement.

- **Execution overhead.** If submission or publication dominates short steps, compare fresh inputs, reusable
  metadata slots, resident bindings and supported graph segments. Separate host work from GPU execution inside
  waits. Revisit splitting fixed weights from changing arguments only if rebinds cost enough to matter. Test
  dependent steps separately from independent requests. Include retained outputs, refits and the last drain.
- **Explicit kernels.** Compare the best ordinary and library paths with an authored alternative. Inspect optimized
  HLO and device timelines for materialized intermediates, copies and launch gaps. Change one schedule choice at a
  time, including loop unrolling, scratch reuse, copy depth and persistent workers. The [B200 controls][controls]
  favored ordinary XLA in 175 of 192 matrix and scaled-score searches. Inspect the actual compiled control because
  even identical source can yield different library choices and workspace sizes.
- **Blackwell attention.** If attention limits the step, reproduce the [short comparison][blackwell-suite] and
  vary the working set before changing the schedule. Compare the fixed three-warp cap with alternatives across
  1–12 splits and the actual length distribution. Adapt the provider to Mini's 3:1 grouping, global positions,
  relative scores, local windows and a single sink across splits. Include append and convolution costs in the
  caller. Compare against contiguous and paged references, ordinary cuTile and the fastest eligible library.
  Stress extreme logits, empty splits, uneven tails, masked invalid pages and NaN padding. Check all four
  `BF16`/`F16` pairs with `F32` accumulation against declared tolerances. Require [S4][service-comparison] before
  enabling the specialization for a release profile.
- **Blackwell products.** If projections dominate, test `BF16` and `F16` local products with `F32` accumulation and only
  the epilogues the caller uses. Gate tensor-memory instructions on `sm_100a` support. Compare ordinary cuTile, XLA and
  tuned library paths including any casts and packing. For an expert bottleneck, optimize the Phase 0 packed provider at
  observed route counts and skew. Measure both projections and the weighted reduction together. Revisit cross-device
  gathers only for a measured communication bottleneck.
- **Blackwell hardware coverage.** On an RTX PRO 6000 Blackwell (`sm_120`), assemble, reload and execute the
  typed attention cases in both timing orders. Check results against the interpreter, compare against ordinary
  cuTile and confirm that unsupported matrix instructions stay disabled. Record the actual path for each shape
  on B200, GB10 and RTX PRO 6000. Count fallback runs separately. Repeat service qualification per deployment target.
- **Portable controls.** Extend `#[kernel]` and `ryft-kernels` only if several kernels need the same constraint and
  existing schedules cannot express it. Define verifier checks, host interpretation and what each adapter reports
  when it applies, adjusts or rejects the request. Keep backend-specific instruction scheduling in the adapter.
- **Peer execution.** For a measured tensor-parallel bottleneck, compare the best [overlapping provider][peer-runs]
  with explicit gather and compute schedules. Include the required gathered output, layout conversions, packing,
  numerical order and completion on all ranks. With 4,096 × 4,096 `BF16` shards on two B200s a persistent PTX
  product took 240.96 µs versus 251.87 µs for Ryft's overlapping NCCL/cuBLAS path. That 4.3% margin missed the
  adoption threshold. Rotating copy sources improved the eight-rank PTX and Tile IR controls by 19.1% and 10.5%
  against their previous transfer order. Repeat on the serving shapes and topology.
- **Other devices.** Run the [artifact checks][artifact-checks] on a Hopper GPU with compute capability 9.0
  and on a supported `gfx90a` or `gfx942` AMD GPU with the ROCm 10 plugin. Verify native WGMMA results on Hopper
  and Triton loading, execution and reuse on AMD. Require exact results and unchanged inputs after reloading in
  a fresh session and alternating input pairs. Only the Hopper interpreter and lowering, and the shared Triton
  reload path on B200, have been verified for these fixtures.
- **Physical overlap.** Use the [worker control][worker-runs] if a target exposes simultaneous copy and arithmetic
  activity on the same cycle in the same execution unit. Compare pipelined and serialized copies at fixed work.
  The B200 metrics inspected report separate activity. Neither their totals nor intersecting stream timelines
  establish the number of cycles with both global-to-shared copies and arithmetic active.

#### When to Revisit Outlining

First factor the shared computation into an ordinary function with a choice of implementation. The [attention
comparison][decode] already shares the caller this way. Its winning complete kernel is also used by the
[page fixture][pages-fixture]. Only prototype subgraph replacement if a winning subregion still forces multiple
real callers to duplicate surrounding code.

1. In `ryft-xla`, let the author designate one pure, single-entry region with static array inputs and outputs
   and supply a verified replacement. Rewrite a fresh copy of the final staged program after transformations.
   Preserve the original reference, public signature and unrelated compilations. Avoid matching operation names.
2. Enumerate every incoming value and externally used result, including shared intermediates and repeated operands.
   Preserve order, captures, hidden final reference states, precision, layouts and placement. Reject crossings with
   aliases, effects, nested control flow, unresolved transformations or unsupported sharding before execution.
   Report the reason for each rejection.
3. Reuse normal kernel verification and compiler admission. Compare the original, hand-composed and rewritten
   callers under identical budgets. Include the complete caller, boundary, replacement, compiler configuration
   and workload in cache validation. Test multiple results, transformations, invalid replacements, cancellation,
   invalidation and failed publication. Expose an API only if it removes duplication and retains the hand-composed
   performance.

Consider compiler generation separately for each recurring problem. Require a real workload and evidence that a
smaller authoring or backend change is insufficient. Estimate each proposal only after its scope is known.

| Direction | Evidence Needed |
|---|---|
| Pointwise fusion | Ordinary XLA fusion repeatedly leaves costly launches or materialized intermediates. |
| Matrix and epilogue synthesis | A repeatable gap remains after tuning libraries, XLA and explicit tiled kernels. |
| Reduction synthesis | Existing choices cannot meet a common reduction's numerical or reuse requirements. |
| Multi-operation scheduling | Multiple kernels need the same schedule and the backend repeatedly misses it. |
| Automatic megakernel formation | Multiple workloads win and the compiler can prove ownership and progress. |

### Phase 5 — service hardening

Deliverables:

- [ ] OpenAI-compatible service, lower-level protocol, auth/quota adapters, health/readiness, and graceful drain.
      Add canonical conversation/encoding/stream-parser fixtures and verify structured-output enforcement boundaries.
- [ ] Hot model/adapter load, rolling update, overload/load-shed policy, and operational runbooks.
- [ ] Production trace capture/replay, capacity estimator, and configuration advisor.
- [ ] Replay held-out traces after compiler, provider or driver changes. Requalify warmed variants after reload,
      reject stale generations and exercise failed publication while the previous catalog serves traffic. Restore
      a compatible profile for future submissions and drain earlier work before releasing its owners.
- [ ] Exercise unsigned, damaged, swapped and stale entries at both cache tiers, loss of the private key and
      unavailable storage. Verify misses and local recompilation or continued use of a compatible live profile.
      Reject attempts to reuse the private launcher for raw calls, custom lowering or externally supplied bytes,
      including after a successful managed submission.
- [ ] Security review of model files, grammars, request limits, FFI plugins, and multi-tenant state isolation.
- [ ] Add bounded remote checkpoint loading and target-specific runtime packages using the same weight publication path.
      Measure cold/warm startup, host-memory peaks, cache hits, and failures before expanding storage/platform support.
- [ ] Soak, chaos, restart, fragmentation, and long-context tests.

Exit gate: production SLOs, recovery, observability, and operations are demonstrated under representative failure and
burst tests, not only steady-state benchmarks.

### Phase 6 — distributed and disaggregated serving

Deliverables:

- [ ] Worker discovery/membership, KV-aware routing, replica placement, global state-event index, and autoscaling hooks.
- [ ] Agree on profile generation, per-rank provider and executable identities and collective order before launch.
      Exercise mixed local cache hits and misses. Reject an incompatible peer artifact and delay one worker's
      recompile. Admit the group only when every worker has qualified its own executable and launcher.
- [ ] Consider coordinated distributed tuning only if fixed, qualified profiles leave a measured gap. Require every
      rank to agree on the candidate, generation and launch order before enqueue. Test partial admission, rank loss,
      cancellation and late errors. Drain or quarantine all participants before replacing a profile. Retain the
      single-device tuner for local comparisons.
- [ ] Aggregated-versus-P/D profiler/simulator and online planner. Sweep the placement thresholds for uncached
      length, prefill load and decode headroom on the measured fabric.
- [ ] Choose the decode worker first, pin conversations and append locally on later turns. Resolve transfer
      ownership before replaying failed or late remote prefill.
- [ ] Run the Phase 2 handoff over a measured transport. Inject lost acknowledgements, partial writes, late
      callbacks and worker failure. Compare whole-bundle and per-visit transfer where the provider supports it.
- [ ] Host/remote state tiers only where reuse-value models show benefit. Compare cache-local and shared-storage routing,
      account for lookup/fetch/swap-in stalls and retention economics, and test partial-tier misses and storage failures.
- [ ] Balance decode request counts and attention work separately; size prefill/decode capacity from measured demand.
      Include spare-capacity cost and drain/migration tails in scaling and failure tests.
- [ ] Replay identical resumptions with worker affinity, epoch-checked host-state transfer, and local reconstruction.
      Log directory hit, full and windowed KV bytes, conv tails, network/device-copy latency, owner queue delay and
      retry cost. A destination validates and fences the entire bundle before advertising it.
- [ ] Multi-node rolling upgrade, drain, retry, and partition behavior.

Exit gate: disaggregation beats aggregated serving on a declared workload/SLO/fabric after charging transfer and control
cost; otherwise aggregated mode remains the default. Report first-turn and later-turn results separately, and
include a multi-turn agent trace in which most turns append to resident state.

### Optional future extension — MAX backend evaluation

Keep MAX as a potential backend alongside XLA, not a prerequisite for the phases above. XLA remains the primary
implementation. This assessment is pinned to Modular revision `da0db31d422e19ad5952d8d106b6da1d6899cf0a`, from
the MAX 26.7 source release. Native embedding is plausible through its C API; production integration and a performance
advantage over Ryft/XLA remain unproven. A MAX Serve comparison can begin independently of any backend implementation.

Distinguish three scopes: benchmarking the complete MAX server, executing MAX-compiled model steps under Ryft's
scheduler, and compiling Ryft programs through a general MAX backend. Only the last preserves the shared model through
Ryft's own lowering path. The inspected compiler accepts MAX's MEF/MO/MGP formats, not a documented StableHLO/PJRT
interface. A general backend needs new operation lowering, buffer/runtime integration, and capability tests; shared
MLIR infrastructure does not provide interchangeability. Reuse the existing backend-neutral compilation and inference
contracts rather than introducing a second scheduler or duplicating model architecture code.

Native execution also needs a physical proof. The inspected C header exposes synchronous execution and graph
capture/replay, but not the asynchronous execution entry point mentioned by the API overview. A blocking call on a
worker thread can overlap host work without establishing device-side chaining or completion-fence parity. Device-pointer
borrowing does not by itself prove safe mutation, aliasing, or cross-runtime sharing. Compile/init separation exists,
but Python weight-reload support does not establish an equivalent native refit path.

Evaluate incrementally, without committing to broad backend coverage:

- [ ] Benchmark pinned MAX Serve if a release supports the full Mini workload and section 18's comparison contracts.
      Attribute results to the complete engine; do not infer compiler superiority from server-level throughput.
- [ ] Before adopting a distributable dependency, review the exact component licenses and native API stability.
      Newly released internals use the source-available MAX License; separately licensed Apache components retain
      their terms. Account for modified-source distribution, AI-assisted reimplementation, and applicable hosted-service
      branding requirements. The license explicitly permits analysis and interoperability work.
- [ ] If evidence justifies it, lower one small Ryft-generated model step and execute it through a native bridge.
      Prove persistent KV mutation, buffer lifetimes, error/completion handling, scheduling overlap, and graph replay
      under changing metadata before attempting full model coverage. Keep training/score operation support explicit.
- [ ] Demonstrate weight rebinding without recompilation, safe old-version retirement, artifact compatibility, and
      bounded compile/startup memory. Add sharding/collective proofs for each proposed multi-device deployment.
- [ ] Promote the experiment only after matched end-to-end measurements show a material benefit or required hardware
      coverage that justifies maintaining another lowering/runtime stack. Otherwise retain MAX as a comparison target.

MAX's serving lessons also merit experiments within the XLA implementation:

- Compare immediate mixed admission with bounded prefill coalescing/shared cadence when mixed steps lose graph replay;
  measure TTFT, decode latency, and fairness together. Do not assume MAX's capture limitation also applies to Ryft.
- Ablate graph replay and host/device overlap independently, and charge additional speculative-width captures to
  startup time and graph memory, not only steady-state token throughput.
- Evaluate compilation from weight metadata before full checkpoint transfer, with real-weight validation before
  readiness. Extend hybrid-cache tests so KV blocks and recurrent checkpoints remain coherent across tier eviction.

These experiments refine existing Phases 0–5; a second production backend is a separate future decision and does not
expand their exit gates. No MAX performance result has been reproduced.

## 18. Benchmark and acceptance strategy

### B200 Performance Goals

Start with [the measured Fleet controls](plan-inference-performance-metrics.md#targets-for-ordinary-decoding) on one
B200 per replica. Keep GPU prefix caching enabled and disable speculative decoding and host KV offloading. For 64-token
completions, target 10% more output than the faster engine at each load while matching the better p95 first-token,
inter-token and end-to-end latencies at equivalent quality.

| Model | One request | 16 concurrent requests | Same 16-slot trace repeated |
|---|---|---|---|
| Inkling 2 Mini | 238 output tokens/s | 714 output tokens/s | 2,155 output tokens/s |
| Gemma 4 31B | 89 output tokens/s | 432 output tokens/s | 431 output tokens/s |

For Mini, keep p95 time to first token within 55 ms at concurrency one and 1,117.4 ms at concurrency 16 on fresh
prefixes. Keep p95 visible gaps within 3.9 and 7.0 ms respectively. Repeat the controls to establish variance before
using them as release gates. Test drafting and host KV separately. Assess the
[session and RL goals](#quantitative-targets-and-cost-budgets) on end-to-end workloads.

### MacBook Development Goals

On the 18-core M5 Max with 128 GiB unified memory, start with **512 input tokens and one request**. Aim for
10% more aggregate output tokens/s than the
[matched Metal runs](plan-inference-performance-metrics.md#matched-metal-runs)
at equivalent quality. Round throughput up to two decimals. Match or improve each measured p95 latency in the same
run. These are proposed local targets for a compatible backend. M1 qualification still uses Mini on Blackwell.

| Model and precision | Input | Batch | Min output tokens/s | Max p95 TTFT (ms) | Max p95 ITL (ms) | Max p95 E2E (ms) |
|---|---|---:|---:|---:|---:|---:|
| Inkling 2 Mini mixed | 128 | 1 | 27.08 | 123.1 | 44.1 | 2628.4 |
| Inkling 2 Mini mixed | 512 | 1 | 25.18 | 324.8 | 44.0 | 2811.5 |
| Inkling 2 Mini mixed | Fleet | 1 | 15.83 | 2079.6 | 46.3 | 4682.7 |
| Inkling 2 Mini mixed | 512 | 4 | 72.78 | 930.8 | 52.0 | 3891.1 |
| Inkling 2 Mini mixed | 512 | 8 | 101.97 | 1898.8 | 63.3 | 5538.8 |
| Gemma 4 31B 4-bit | 128 | 1 | 24.81 | 222.8 | 46.4 | 2988.8 |
| Gemma 4 31B 4-bit | 512 | 1 | 20.08 | 952.5 | 47.0 | 3683.2 |
| Gemma 4 31B 4-bit | Fleet | 1 | 11.94 | 3499.8 | 45.4 | 6162.0 |
| Gemma 4 31B 4-bit | 512 | 4 | 43.27 | 3310.8 | 57.2 | 6648.3 |
| Gemma 4 31B 4-bit | 512 | 8 | 55.00 | 6551.5 | 64.3 | 10414.3 |
| Gemma 4 31B BF16 | 128 | 1 | 7.73 | 256.3 | 152.2 | 9158.2 |
| Gemma 4 31B BF16 | 512 | 1 | 7.41 | 746.3 | 150.9 | 9656.7 |
| Gemma 4 31B BF16 | Fleet | 1 | 5.94 | 2964.7 | 157.6 | 12042.1 |

Use the same prompt order, weight formats, batch sizes and 64 greedy steps. Start each batch with empty KV and
disable speculation and offloading. Time through synchronous token ID readback, including setup and tokenization
only in throughput. Compare direct execution separately from streaming HTTP. Use full prompts to check quality
and prefill. Truncated prompts can lose the instruction. Track peak allocator bytes and memory pressure alongside
rates. Repeat on a quiet machine before gating changes because p95 TTFT and E2E are maxima in these small samples.
Both CPU probes failed. Ryft still needs to demonstrate execution on Metal.

### Reproducible Mini baseline

Reproduce the launch team's SGLang test if a B300 is available, with 1,024 input and 1,024 output tokens, concurrency
1, 4, 16 and 64, TP1 and both ordinary and DSpark decoding. Record the exact image, flags, page size, attention and
expert backend. Re-run the same cases for Ryft and a pinned Mini-capable vLLM build on the *same* device. Keep the
B200 M1 measurements in their own hardware row. Then add heterogeneous lengths spanning the local window, image
prefixes, tool waits, routing skew, open-loop arrivals and dynamic policy versions. Compare selected-action scores and
matched output quality. Include encoder and draft time and HBM. Report single-stream latency, SLO goodput and
throughput on identical generated-token accounting. [SGLang launch commands and results](https://huggingface.co/blog/inkling2mini#speculative-decoding)
and [vLLM Mini serving recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini)

Use one client and identical arrival traces. Record the actual attention and expert implementations for prefill
and decode, including fallback counts. Cross-check the [vLLM][vllm-metrics] and [SGLang][sglang-metrics]
reports against client timestamps. Keep mean time per output token separate from gaps between streamed bursts.
Record how many accepted tokens each burst delivered.

### Primary envelope and performance hypotheses

Use two primary workloads. For deployment, serve full-checkpoint Mini coding sessions with long prefixes, tool
pauses, bursty resumptions and concurrent new arrivals on one NVIDIA worker group. Measure fixed-version service
first, then the same sessions under weight churn. For RL, collect complete groups of multi-turn trajectories
under repeated learner updates. Compare synchronous and bounded-lag policies separately. Keep short chat,
low reuse and saturated generation as controls.

Before Phase 0 exits, commit an experiment manifest containing exact hardware/device count/interconnect, checkpoint
and tokenizer revisions, context/output-length distributions, arrival process, concurrency, pause/reuse distributions,
sampling and quality policy, TTFT/ITL/E2E SLOs, fairness bounds and memory limits. For RL, fix the learner,
cohort, group size and completion rule, number of groups `K`, grading and retry policy, maximum lag, update
cadence, retained versions and trainer/transfer topology. Choose absolute bounds before tuning.

### Counting useful work

- **Deployment.** Count sessions that complete within every registered objective per total allocated GPU-second.
  Also report request goodput, admission and failure rates, per-turn tails and time to recover after overload.
  Include rejected, timed-out and unfinished work in the offered cohort. Measure visible delivery at the client.
- **RL.** Start at completion of the optimizer step that produces the source policy, before export. Stop on
  acknowledgement of `K` distinct eligible groups from the registered cohort. Exclude previously queued
  groups. Report an unmet target when the cohort cannot supply `K`. Count distinct action IDs consumed under
  the lag bound per total allocated GPU-second. Exclude observations, duplicate attempts and discarded samples.
  Report reuse separately. For this rate, charge trainer and worker devices through the cohort's final
  cancellation and drain, including transfer, grading waits, idle and wasted work. Report the worker-only
  breakdown too. Measure time to a fixed held-out quality for end-to-end training claims.
- **Shared service.** Compare mixed batches with separate replicas on identical arrivals, total GPU count and
  memory. Plot both outcomes together. Report per-class starvation and learner idle time. Compare consumed
  length, reward and task mix against the fixed cohort, including late or missing siblings.

### Experiments

| Hypothesis | Mechanism and comparison | Success measure |
|---|---|---|
| Routed experts and selected rows reduce step cost. | Compare grouped products and selected-row scoring with bounded dense references. Measure actual traffic, occupancy and temporary storage. | Lower full-step latency and memory at matched arithmetic. Verify routing and scores first. |
| Overlap reduces host-induced GPU idle time. | Toggle device token feedback, lookahead and qualified graph replay independently. | Lower idle gaps and better SLO goodput or ITL within cancellation and wasted-work budgets. |
| State-aware scheduling improves agent serving. | Prefix/session retention and mixed token execution; independently disable retention and mixed execution under the same memory budget. | More sessions meeting all SLOs per allocated GPU-second, bounded starvation and lower end-to-end agent latency. |
| Grouped prefix attention reduces decode state traffic. | Hold prefix storage reuse constant and toggle cascade attention; sweep group occupancy, prefix/suffix lengths, and unrelated traffic. | Lower KV bytes read and better full-step latency/SLO goodput after grouping overhead, with numerical and fairness contracts preserved. |
| Shared model and weight lifecycle improve rollout turnaround. | Compare with a mature rollout integration using the same learner, hardware, cohort and lag limit. | Lower time to consume `K` groups and more useful actions per GPU-second at matched quality. |

### Kernel Comparison Protocol

Use this protocol for [post-M1 candidates](#post-m1-kernel-optimization). Keep small, reproducible probes during
bring-up. The adoption screen guides engineering decisions. It leaves the tuner's ranking rules and the
[service budgets](#quantitative-targets-and-cost-budgets) unchanged.

1. Compare the complete caller against its fastest eligible control. Check every output against an independent
   reference on representative and held-out inputs. Check state bytes and generations exactly. Apply the registered
   numerical policy to other values. Include edge tiles, empty and masked rows, extreme values, changing membership
   and rejected writes. Test cancellation, stale generations and failure to publish after reload.
2. Pin source and compiler revisions, effective schedules, hardware and topology, placement, seeds, resource limits
   and cache state. Start with three fresh process pairs in balanced order, eight warmups and 96 calls per variant.
   Retain all trials, including losses and failures. Repeat noisy comparisons. Collect profiles separately.
3. Separate cold preparation, reload and requalification from warm latency. Include all participants and the final
   drain. Report median, p95, paired uncertainty, artifact size, peak scratch, launches and physical traffic where
   measurable. Compare deployment cost including packing, planning, transfers, copies and result release.
4. As an initial screen require at least a 5% median improvement, a paired interval excluding zero benefit and at
   most a 5% p95 regression. Honor stricter workload limits. Divide additional preparation cost by positive savings
   per call and round up. Require that much reuse before eviction or invalidation. Repeat the full service trace
   with only the implementation changed before enabling it for the measured profile.

### Where to Spend the First Optimization Effort

At one decode row with 4,096 positions, logical payloads per step include about 0.30 GB of live BF16 KV,
0.92 GB of BF16 head weights, 2.58 GB of major BF16 attention projections over 48 visits and 1.84 GB of
selected expert weights with block scales across 44 NVFP4 and four MXFP8 visits. These figures count uses.
Caching, fusion, padding and rereads change actual HBM traffic. Profile the
[projections](crates/ryft-models/src/inkling/decoder/mod.rs), grouped experts, vocabulary head and
[loop controllers](https://vllm.ai/blog/2026-11-20-inkling2-mini)
before prioritizing shared-prefix attention or speculation.

Measure attention's share of the critical path. For example, tripling the speed of a serial component that
takes 10% of a step saves only 6.7% of the step at fixed work. Recheck the complete step under changing load.

For `r` independent uniform top-eight routes, the expected number of distinct experts per visit is
`128 × (1 − (120/128)^r)`, about 52 at eight rows. Measure actual route correlations, distinct experts,
bytes per emitted token and full-step time by draft width, context and fanout. The
[Mini hillclimb](https://huggingface.co/blog/inkling-2-mini-inference-hillclimb) illustrates the tradeoff
on an RTX PRO 6000. Measure it again on B200. Enable optimizations only inside demonstrated envelopes.

### Quantitative targets and cost budgets

Treat the following as engineering targets. Check baseline variance in Phase 0 and register thresholds before
tuning. Require repeated-run uncertainty to support an improvement. Report missed targets and the limiting cost.

- **Competitive deployment.** Reach at least 95% of the best validated baseline's session goodput at matched
  quality, latency limits and total resources.
- **Deployment leadership.** Exceed the best validated baseline's session goodput by at least 20% on the
  registered deployment workload.
- **RL leadership.** Reduce time to consume `K` eligible groups by at least 20% against the best validated
  rollout baseline. Preserve quality and lag bounds and report useful actions per GPU-second and selection bias.
  Score the two leadership claims independently.
- **Regression guardrail.** Limit goodput or p99 latency regressions to 5% on the registered control traces.
  Otherwise restrict the optimization to the workload where it helps and publish the tradeoff.
- **Overlap budget.** Limit host-induced GPU idle gaps to 5% of steady-state execution time.
  Report scheduler, metadata planning/upload, submission, and output handling separately, including their tail costs.
- **Padding budget.** Target at most 10% extra dense token-row computation over useful rows on the primary trace.
  Report attention work separately. Measure sparse concurrency as well as full batches before adding profile buckets.
- **Compilation and copy budget.** Eliminate per-token compilation, implicit shape synchronization, full-logit
  readback and pool-sized copies from competitive steady-state execution. Account separately for intentional COW,
  checkpoint and transfer copies and show that their volume follows touched state.
- **Memory and lifecycle budgets.** The manifest sets byte limits for weights, retained versions, state, activations,
  captured profiles, provider workspaces, and metadata/transfer slots, plus maximum update pause and drain time. Sum
  simultaneous peak use with an explicit reserve and measure it on device. Version retention and lookahead must
  remain within these limits under backpressure and delayed completion.

For each dominant profile, estimate compute work, weight/state bytes moved, and communication volume. Compare measured
time against applicable compute, bandwidth, and interconnect bounds, explaining overlap rather than summing incompatible
lower bounds. Attribute material gaps to kernels, layout, padding, launch/host idle, communication, or state movement.
Kernel microbenchmarks and a complete model-step trace must agree with the end-to-end diagnosis.

### Workload matrix

- pinned full-checkpoint Inkling 2 Mini text generation as the first acceptance surface;
- short interactive chat;
- long prompt/short answer;
- long-context multi-turn coding agent with high prefix reuse;
- tool-paused conversations and bursty resumptions;
- released coding-agent traces such as TraceLab, replayed with their recorded tool latencies and context edits,
  including compaction events that invalidate a prefix;
- structured JSON/tool calls;
- saturated offline generation;
- synchronous and bounded-lag RL with incomplete groups, duplicate attempts and reward-correlated tool waits,
- overload and recovery with slow readers, returning sessions and a concurrent learner,
- joint weight-churn/retention sweeps, including expiry, cold-prefix reconstruction, and old-version drain bursts;
- speculative-friendly and speculation-hostile traces;
- multimodal requests within the first milestone, plus dense and recurrent models for later extensibility checks.

### Metrics

- p50/p90/p99 TTFT, TPOT/ITL, E2E, and queue delay;
- SLO goodput and per-user decode-rate floor;
- prompt/output/total tokens per GPU-second and per dollar;
- HBM usage, page fragmentation, prefix hit, COW, eviction/recall, and transferred bytes;
- host CPU, scheduler time, launch overhead, graph/profile hit rate, and compilation misses;
- speculative acceptance/effective speedup, feature/draft/verify costs, and accepted tokens per target verification;
- streaming burst size and inter-burst stall percentiles in addition to per-token ITL; tokens delivered together must
  not turn near-zero within-burst intervals into a claim of uniformly low user-visible latency;
- artifact pull, checkpoint fetch, deserialization/conversion/resharding, compilation, warmup, and time-to-ready;
  report cold/warm caches, peak host/device memory, temporary storage, and bytes transferred separately;
- weight-update pause, transfer, publication, drain, prefix rebuild and time to consume `K` groups,
- unique consumed actions per GPU-second, discarded GPU time, lag, completion bias and end-to-end agent latency,
- metadata-ring occupancy, GPU idle gaps, lookahead work discarded after stop/cancellation, and per-profile memory;
- numerical mismatch, determinism, and failure/retry rate;
- power/energy where hardware telemetry is reliable.

### Comparison tracks and rules

- **Controlled numerical track:** same checkpoint, numerical mode, tokenizer, sampling, maximum lengths, prompt/output
  distribution, and SLO. Attribute engine/scheduler/kernel effects under equivalent semantics.
- **Quality-constrained production track:** use each engine's best validated quantization, speculation, and kernel
  configuration under a common declared quality and probability-policy constraint, hardware/resource budget, and SLO.
  Publish quality tests, tolerances, output-length differences, and all configuration differences. Do not equate BF16
  parity with leadership over optimized production configurations or accept speedups caused by degraded outputs.
- Reduced-shape and conformance models are correctness/development tools and never support competitive performance
  claims; external-engine comparisons use the complete pinned Inkling 2 Mini checkpoint.
- Warm and cold results are separate; compilation, model load, and prefix-cache warmup are reported.
- Compare optimized supported configurations, not deliberately weak defaults.
- Publish Pareto curves across concurrency/profile choices and all failure/unsupported cases.
- Use open-loop arrivals for overload and recovery. Use closed-loop agent traces for tool dependencies.
  Report both request and session outcomes under the [counting rules](#counting-useful-work).
- Repeat experiments with declared seeds and run durations, report uncertainty, and hold trace splits for final
  validation. Include cold/low-reuse controls and component ablations so benchmark-specific tuning is visible.
- Independently validate output counts; SSE chunks and server-reported usage alone are not token oracles. TTFT starts
  at request submission and ends at delivery of a real accepted output token. Count unfinished and failed work.
- A Qwen3-4B/L4 SkySynth-shaped reproduction is optional diagnostic work, separate from Mini acceptance. Random-token
  shared-prefix bursts complement held-out real agent traces; they cannot replace semantic or realistic workload tests.
- For Mini DSpark, compare no-speculation and optimized baselines across concurrency and block sizes under the same
  total device-memory budget. Measure streaming stalls and SLO goodput, not only acceptance or average tokens/user.
- Separate directly counted accepted-token throughput from capacity estimates derived from step rate and assumed
  acceptance. DeepInfer's pinned sweep/plot path applies a supplied acceptance factor; its benchmark filters expert
  load-statistics flush intervals. Preserve those modes as diagnostics, but include periodic maintenance, rebalancing,
  real acceptance/rejection, queueing, and all serving stages in end-to-end claims. Report the unfiltered time series.
- For phase-separated results, publish prefill and decode GPU counts, fabric, cached/uncached input work, numerical
  formats, and total deployment resources. Do not combine per-stage maxima into a claimed full-service rate.
  Publish transferred bytes, achieved transfer bandwidth and the share of requests placed remotely. Compare against
  an aggregated deployment with the same total devices, and report first and later turns separately.
- For speculation, report verified slots per step, accepted tokens per verified slot and target capacity displaced,
  at each concurrency. Run the stochastic exactness tests on the measured configuration.
- Test exact versus approximate reconstruction separately. Evaluate task quality and long-context dependence alongside
  speed, and never let approximate replay pass the controlled exact-state comparison by matching only short prompts.
- Treat project-reported numbers as hypotheses until reproduced in this harness.

## 19. Risks and explicit mitigations

| Risk | Consequence | Mitigation |
|---|---|---|
| XLA static semantics fight dynamic state | Copies, profile explosion, host sync | Rust-owned preallocated pools; static physical ABIs; aliased custom calls; explicit profile families. |
| Contracts stabilize before physical proof | Expensive executor/state redesign | Phase 0 actual-provider probe; provisional internal interfaces; minimal real-model integration before framework expansion. |
| Donation silently becomes copy protection | Catastrophic KV bandwidth/memory regression | Exclusive serving buffers and hard validation; donation is optimization, never state correctness. |
| Whole-buffer ownership serializes independent pages | GPU bubbles despite async APIs | Probe outstanding disjoint-page launches; explicit access dependencies; measured overlap and ownership granularity. |
| Submission is mistaken for successful publication | Corrupt state or early reuse | Retain launch receipts and commit each sequence in parent order. Fault-inject partial writes and failed reconstruction. |
| Every prompt token hits the cache | No next prediction or duplicate draw | Retain the final prediction row or replay. Carry sampled but unconsumed tokens through handoff. |
| Generation throughput hides learner starvation | Stale or incomplete groups | Bound credits and measure consumption, lag, discarded work and cohort bias. |
| Token-page abstractions omit recurrent semantics | Invalid rollback or prefix reuse in hybrid models | State-group capabilities, retention/checkpoint boundaries and costs; early recurrent conformance. |
| Generic XLA kernels trail specialists | Poor decode/MoE performance | Kernel registry; vendor/community integration; Ryft-native kernels only where strategically valuable. |
| Too many profile combinations | Compile latency and memory blow-up | Geometric buckets, trace-driven profiles, bounded cache, AOT warmup, compatibility matrix. |
| Kernel/plugin ABI drift | Cache corruption or runtime failure | Versioned ABI, capability handshake, artifact identity, subprocess/startup validation, fallback/deny-list. |
| Prefix-locality policy starves requests | Tail-latency/SLO failures | Deadline/slack and aging bounds dominate locality after a configured threshold. |
| Weight update reuses stale state | Invalid on-policy rollouts or serving output | Weight version in every request/cache key; transactional publish; stale reuse unrepresentable by default. |
| Weight churn destroys the expected reuse advantage | Higher latency or memory use despite faster refits | Joint update/retention experiments; bounded versions and lag; charge reconstruction and drain costs. |
| BF16-only comparisons overstate competitiveness | Good reference parity but weak production economics | Controlled numerical and best quality-constrained comparison tracks with registered targets. |
| P/D transfer costs exceed benefit | Worse latency and utilization | Workload/topology simulator; aggregated default; evidence-gated disaggregation; per-request placement with local append prefill. |
| Handoff is retrofitted onto a finished page lifecycle | Undefined reclamation after a failed transfer; a second state protocol | In-flight page states and the bundle contract from M1; loopback handoff in Phase 2 before any network transport. |
| A shared cache or corpus crosses tenants | Unauthorized reuse | Validate domain and content on every hit. Partition shared resources for stronger timing isolation. |
| Speculation uses the wrong history | Incorrect action probabilities | Test private hypothetical prefixes, terminal conditions, rollback and enumerated distributions. |
| A trained drafter lags a changing policy | Acceptance collapses during RL and speculation costs throughput | Weight-free proposer first; acceptance tracked against policy lag; controller disables speculation below break-even. |
| Single crate erodes the backend boundary | XLA types leak into policy code and block a second backend | `xla` module rule; CI builds with no features and with `conformance` only. |
| Broad compatibility delays a useful engine | Never reaches competitive quality | Narrow beachhead and explicit capability matrix; expand only after milestone gates. |
| Conformance model creates unrealistic shortcuts | Mini integration forces a scheduler or state rewrite | Same executor/profile/state contracts, a real-XLA conformance path, prohibited type checks/special cases, and ordered substitution gates. |
| Rust creates false confidence | Safe host code but slow kernels/poor scheduling | Measure GPU, memory, launch, network, and queue behavior independently; compare Pareto frontiers. |
| External ecosystem moves faster | Permanent feature catch-up | Stable semantic provider APIs; reuse external kernels/protocol adapters; focus Ryft differentiation. |

## 20. Feasibility and sequencing

The shortest path runs through one aggregated worker and one model shared with the learner. I2 tests real
checkpoint text and a reduced learner update. I5 establishes the first operating envelope for continuous
multimodal generation. Use the same scheduler for tiny recurrent and Mini state before adding a second
production architecture.

Resolve the largest performance uncertainties with a complete step trace. Check that routed computation,
prediction rows and state updates bound work and memory. Then determine whether overlap, reuse and fusion help
under real arrivals. Evaluate deployment by session goodput and RL by group consumption under policy churn.
A faster kernel earns a place in a warmed profile only when the workload benefits.

## 21. Implementation size estimate

For the current [Phase 0 work remaining](#remaining-phase-0-work), use the step estimates in section 17.
The table here preserves the original scope across phases.

Allow roughly **461,000 nonblank lines** across the roadmap, including **145,000 for M1** (Phases 0 and 1).
The [phase and file estimates](plan-inference-estimates.csv) allocate the phase totals across 180 expected paths
(49 existing and 131 proposed at `4acd5c9fe`). M1 touches 82 of them. Filter by phase or sum by repository path
to combine work across phases. Each row estimates incremental work in that phase. The harness is shared across
phases and counted once outside M1.

Production covers non-test Rust and supporting manifest entries. Tests include test modules, integration tests,
fixtures written by hand and examples. Documentation covers rustdoc, guides and runbooks. The allocation starts
from the single-worker estimates below, assigns each shared slice once and distributes the remaining phase scope
by relative module complexity. Existing model paths allow for integration and qualification. The figures describe
the planned scope, not measured additions or a precise count of lines remaining. Reconcile them at the Phase 0 exit.

| Phase | Scope                                                                        | Production | Test | Docs |
|-------|------------------------------------------------------------------------------|-----------:|-----:|-----:|
| 0     | Conformance, provisional contracts, attention, expert and scoring probes     |        14k |  26k |   5k |
| 1     | Model state, vision, engine, kernels, XLA and reduced learner integration   |        30k |  60k |  10k |
| 2     | Prefix reuse, deadlines and fairness, cascade attention, loopback handoff    |        17k |  27k |   6k |
| 3     | Weight publication, rollouts, provenance                                     |         8k |  12k |   3k |
| 4     | TP/EP, fork and rollback, grammars, speculation, adapters, second model      |        33k |  59k |  11k |
| 5     | `ryft-serving`: API, protocols, quotas, observability, Python bindings       |        28k |  28k |  10k |
| 6     | Membership, router, conditional placement, handoff transport, tiers          |        25k |  31k |   8k |
| —     | Benchmark harness ([section 18](#18-benchmark-and-acceptance-strategy))      |         6k |   2k |   2k |
|       | **Total**                                                                    |       161k | 245k |  55k |

By file ownership, Phase 1 allocates about 3k production lines to models, 10.7k to the neutral engine and 14.1k to
its `xla` module, including providers. The remaining 2.2k spans XLA, kernels and experiments. Across phases, the
handoff contract, speculation runtime and conditional placement together account for about 11k production lines.

### Basis

Test and documentation ratios are measured in this repository. Each is lines per production line.

| Code                                                          | Test per production | Rustdoc per production |
|---------------------------------------------------------------|--------------------:|-----------------------:|
| `ryft-models`, `ryft-checkpoints`, `ryft-optimizers`          |             0.9–1.1 |               0.3–0.45 |
| `ryft-pjrt`                                                   |                0.45 |                    0.2 |
| `ryft-kernels`                                                |                 2.5 |                    0.3 |
| `ryft-xla` compilation, arrays, sessions, kernels, operations |             1.7–3.4 |              0.07–0.45 |

The estimate applies about 1.0 to service code, 1.2 to 1.6 to scheduling and distributed policy, and 1.8 to 2.0 to
state, executor and kernel code. Documentation is rustdoc at about 0.3 per production line plus about 7k lines of
Markdown.

Component sizes were checked against physical line counts of comparable parts of vLLM, SGLang, Dynamo, TokenSpeed,
TGI, mistral.rs, llguidance, xgrammar and Baseten's DeepSeek engine. These are approximate and come from
repository sizes.

| Component                           | External size                                                    |
|-------------------------------------|------------------------------------------------------------------|
| Scheduler and request lifecycle     | 1–3k minimal, 20–60k in production engines                       |
| State manager and prefix cache      | 10–35k                                                           |
| Executor integration                | 22–38k                                                           |
| Sampling                            | 7–14k                                                            |
| Structured output                   | 1.5–3.5k integration, 23k (llguidance) to 45k (xgrammar) engines |
| Speculative decoding                | 12–16k (vLLM, mistral.rs), up to 40k                             |
| OpenAI-compatible server            | 4.5–10k minimal, 70–200k for full Rust frontends                 |
| Router                              | 86–175k                                                          |
| P/D coordination and state transfer | 2.3k minimal, 18k (TokenSpeed), 5–10k per connector              |
| State tiering                       | about 23k                                                        |
| Metrics and tracing                 | 3.4–9k                                                           |
| Whole minimal engine                | 17k Rust plus 15k CUDA (Baseten DeepSeek Ultrafast)              |

### Range and what moves it

Production lands between about 120k and 225k lines. M1 lands between about 32k and 58k.

- **Router scope.** Phase 6 is the least certain. General-purpose routers are three to seven times larger than the
  25k assumed here. The estimate holds only if the router serves Ryft workers and one state-event protocol.
- **Grammar engine.** The plan wraps an existing engine. Writing one adds 20k to 45k production lines.
- **Native kernels.** Kernel lines cover semantic operations, provider integration and wrapping. Hand-written native
  kernels for each platform are outside the estimate.
- **Service surface.** Phase 5 assumes one OpenAI-compatible API and the parsers Mini and Qwen need. Each additional
  protocol or tool-call dialect adds to it.
- **Test ratio in backend code.** The XLA modules in this repository run up to 3.4 test lines per production line.
  If the `xla` module follows them instead of the 2.0 assumed, its tests grow by about 15k lines in Phase 1 alone.

### Not included

- The training workstream and training kernels in the [model and training plan](plan-inkling-2-mini.md).
- Megakernel implementation, optional compiler synthesis and distributed tuner development. Count the decode-profile
  integration and service comparison here. Estimate conditional work separately if a measured gap justifies it.
- Upstream XLA patches, Python benchmark scripts and generated fixtures.
- A MAX backend ([optional extension](#optional-future-extension--max-backend-evaluation)).

Replace the ratios with measured counts at the Phase 0 exit and revise the later phases from them.

### Single-worker service prerequisites

This plan owns the embedded engine, including all future work in `ryft-inference`. Implement it under the
[crate boundaries](#6-crate-boundaries) and [milestones](#17-first-milestone-and-execution-plan) above.
After S1 through S3, run the [service comparison](#service-qualification-for-the-kernel-comparison)
with the engine and measurement harness. A kernel benchmark alone cannot qualify a serving implementation.

- [ ] **S1.** Implement the backend-neutral request lifecycle, virtual-clock executor, admission,
      scheduling, page leases, prefix reuse, transactions, sampling and streaming. Demonstrate cancellation,
      backpressure, generation changes, fairness and failure-safe reclamation in deterministic tests.
- [ ] **S2.** Reuse the existing importer, decoder and tokenizer. Provide efficient prefill, paged execution,
      mixed membership, selected logits, scoring, device feedback, a bounded draft/verify control and the
      image path for the registered workloads. Keep model semantics in `ryft-models`, serving state in the
      engine, and backend types in its `xla` module. Verify the full checkpoint against independent fixtures,
      measure buffer reuse and compare against the serial model before enabling concurrent execution.
- [ ] **S3.** Integrate real updates and the learner with bounded retention, credit accounting, action
      provenance, replay and deduplication. Build a measured client transport, trace driver, grading and
      retry fixtures, external baseline adapters and independent accounting. Require real acknowledgments,
      timeout handling and a held-out cohort before comparing service performance.

These are projected paths and allowances for one measured deployment, including a benchmark client. They
exclude a general public serving API, fleet routing, multi-node fault tolerance, additional models and
platforms, and a replacement for an external engine. Reuse an existing service implementation if it meets
the same contracts. Add only the missing portion of the shared estimate in that case.

#### Execution and acceptance

1. For S1, test a bounded group with a virtual clock. Separate accepted tokens from computed positions.
   Bind the oldest eligible generation and rotate ready requests after successful submission. Block a
   full output stream without blocking its peers. Distinguish a retryable submission failure from a
   terminal execution failure. On cancellation or expiry retain leases through the last use. Check
   all active results before publishing any page. Match only immutable, complete prefix pages in a
   trusted namespace and generation. Recompute the final prediction site on a complete hit.
2. For S2, adapt warmed programs through the executor boundary. Reuse the typed grouped inputs,
   page reservations and bounded readback buffers in `ryft-kernels`. Read back only selected IDs and
   model and behavior scores. Keep RNG streams stable across changes of lane and submission order.
   Check private draft state, correction tokens and rollback against sequential evaluation. Verify
   the text and image paths independently before measuring mixed requests.
3. For S3, pin immutable weight exports through the final dependent operation. Retain replayable
   contexts and sampling provenance, cap groups and bytes, and expire stale work. Exercise a real
   transport with a separate learner. Grade and replay complete trajectories, apply optimizer updates,
   and count distinct receipts independently at both endpoints. Test lost replies, duplicate attempts,
   lag, withdrawal and timeout. Start with reduced weights, then repeat with the registered checkpoint.

#### Service Qualification for the Kernel Comparison

- [ ] **S4.** After S1 through S3, bind the candidate and ordinary fallback to one contract and decode profile.
      Use [direct gate/up with ordinary down][routed] as a reduced control where compiler and precision match.
      For the released checkpoint require the full T4 forward contract. A floating projection fixture cannot
      qualify the packed model. Keep unqualified signatures on a compatible ordinary path. Choose before dispatch.
- [ ] Revalidate both paths after reload. Compare routing, clipped routes, exact outputs, aliases, page
      bytes and generations at every step across contexts, changing batch membership, independent cancellation
      and weight changes. Check two-row BF16 append against serial decoding and independently replay reduced
      F32 predictions. Require exact token IDs and cache bytes and at most `2e-5` absolute log probability
      error. Record operand precision.
- [ ] Replay paired service traces on the pinned checkpoint with only the implementation changed. Hold
      inputs, policy generations, hardware, scheduling, precision and resource limits fixed. Record fallback
      frequency and attribute any changes in latency, throughput and memory to the kernel before comparing
      against other engines.
- [ ] Run the full pinned checkpoint on the same hardware as supported, tuned SGLang and vLLM configurations
      and the strongest eligible rollout baseline. Freeze resources, quality, traces, lag and SLOs in advance.
      Separate controlled numerical and optimized quality tracks. Report unsupported scenarios explicitly.
- [ ] Measure first accepted token at the client, inter-token and inter-burst tails, session goodput,
      cold start and load recovery. Test open-loop overload, closed-loop tool use, prefix changes, fixed
      policies and churn. Count all allocated GPU time, discarded work, memory, network costs and drain.
- [ ] From optimizer completion, measure time to acknowledge K distinct eligible groups at the learner and
      distinct accepted actions per allocated GPU-second. Include policy publication, grading, retries,
      retention, failures and stale work. Check synchronous and bounded-lag modes. No credit for duplicates,
      unacknowledged outputs or groups already queued at the beginning.

**Exit.** Apply the [registered service budgets](#quantitative-targets-and-cost-budgets).
Report competitiveness at 95% of the best validated session goodput. Assess leadership separately at 20%
higher session goodput or 20% less time to consume K groups. Enforce quality, memory, lag and the 5%
control regression guardrail. Report host-induced steady-state gaps against 5% and extra dense rows against
10%. Require no per-token compilation, implicit shape synchronization, full-logit readback or pool-sized
copies in steady state. Keep service qualification open for any unmet required criterion.

#### Scope and estimates

These are overlapping slices of the roadmap estimate above. Do not add them to the whole-plan or M1
totals. The per-file estimates use paths relative to the indicated crate. `Planned` identifies a future
file in the embedded engine. Preserve module ownership and use `mod.rs` for modules with children.
The single-worker estimates allow 55–180% for S1–S3 and 65–155% for the integration work. Reconcile
the estimates with the checkout when work begins. The S3 Python tools and requirements appear here for
service planning only and are excluded from the roadmap CSV. The model rows retain the original allowances
even where a component has landed. Reuse those components and reassess their integration cost at I1.

| Item | Deliverable                        | Files | Production |  Tests |  Docs |   Total |
|------|------------------------------------|------:|-----------:|-------:|------:|--------:|
| S1   | Embedded engine and state          |    16 |     11,383 | 22,213 | 3,501 |  37,097 |
| S2   | Model and single-worker backend    |    32 |     16,140 | 30,435 | 4,495 |  51,070 |
| S3   | Updates, learner and baselines     |    24 |      5,808 | 18,699 | 2,005 |  26,512 |
|      | Shared prerequisites               |    64 |     33,331 | 71,347 | 10,001 | 114,679 |
| S4   | Engine integration for the profile |     8 |        345 |  1,050 |   155 |   1,550 |
|      | Combined, counting each path once  |    65 |     33,676 | 72,397 | 10,156 | 116,229 |

S4 covers the serving side of the [Phase 4 comparison](#post-m1-kernel-optimization). Seven of its eight files
overlap the prerequisites. Reuse the existing kernel benchmarks. The estimate excludes new standalone experiments.

<details>
<summary>crates/ryft-inference · 8 files · 1,550 lines</summary>

| Path                     | Status  | Items | Prod | Tests | Docs | Total |
|--------------------------|---------|-------|-----:|------:|-----:|------:|
| `README.md`              | Planned | S4    |    0 |     0 |   55 |    55 |
| `src/conformance.rs`     | Planned | S4    |    0 |   295 |    0 |   295 |
| `src/rollouts.rs`        | Planned | S4    |   30 |   135 |   10 |   175 |
| `src/scheduling.rs`      | Planned | S4    |   40 |   110 |   10 |   160 |
| `src/xla/execution.rs`   | Planned | S4    |   85 |   170 |   20 |   275 |
| `src/xla/megakernels.rs` | Planned | S4    |  110 |   200 |   35 |   345 |
| `src/xla/mod.rs`         | Planned | S4    |    5 |     0 |    5 |    10 |
| `src/xla/profiles.rs`    | Planned | S4    |   75 |   140 |   20 |   235 |
| Total                    |         |       |  345 | 1,050 |  155 | 1,550 |

</details>

#### Shared service work by file

<details>
<summary>crates/ryft-xla · 5 files · 2,381 lines</summary>

| Path                          | Status   | Items | Prod | Tests | Docs | Total |
|-------------------------------|----------|-------|-----:|------:|-----:|------:|
| `CHANGELOG.md`                | Existing | S2    |    0 |     0 |    6 |     6 |
| `src/arrays/retained.rs`      | Existing | S2    |  140 |   330 |   40 |   510 |
| `src/arrays/transfers.rs`     | Existing | S2    |  175 |   380 |   45 |   600 |
| `src/compilation/analysis.rs` | Existing | S2    |  145 |   310 |   40 |   495 |
| `src/execution.rs`            | Existing | S2    |  225 |   480 |   65 |   770 |
| Total                         |          |       |  685 | 1,500 |  196 | 2,381 |

</details>

<details>
<summary>crates/ryft-pjrt · 2 files · 319 lines</summary>

| Path              | Status   | Items | Prod | Tests | Docs | Total |
|-------------------|----------|-------|-----:|------:|-----:|------:|
| `CHANGELOG.md`    | Existing | S2    |    0 |     0 |    4 |     4 |
| `src/programs.rs` | Existing | S2    |   95 |   195 |   25 |   315 |
| Total             |          |       |   95 |   195 |   29 |   319 |

</details>

<details>
<summary>crates/ryft-experiments · 15 files · 9,502 lines</summary>

| Path                                     | Status   | Items | Prod | Tests | Docs | Total |
|------------------------------------------|----------|-------|-----:|------:|-----:|------:|
| `Cargo.toml`                             | Existing | S3    |   18 |     6 |    0 |    24 |
| `README.md`                              | Existing | S3    |    0 |     0 |  310 |   310 |
| `src/bin/inkling_2_training.rs`          | Existing | S3    |  145 |   235 |   40 |   420 |
| `src/inkling_2.rs`                       | Existing | S3    |  495 |   985 |  120 | 1,600 |
| `src/inkling_2_decode/client.rs`         | New      | S3    |    0 |   840 |    0 |   840 |
| `src/inkling_2_decode/cohorts.rs`        | New      | S3    |    0 | 1,220 |    0 | 1,220 |
| `src/inkling_2_decode/learner.rs`        | New      | S3    |    0 | 1,340 |    0 | 1,340 |
| `src/inkling_2_decode/metrics.rs`        | New      | S3    |    0 |   880 |    0 |   880 |
| `src/inkling_2_decode/mod.rs`            | Existing | S3    |    0 |    20 |    0 |    20 |
| `src/inkling_2_decode/traces.rs`         | New      | S3    |    0 |   845 |    0 |   845 |
| `tools/inkling_2_baselines.py`           | New      | S3    |    0 |   750 |    0 |   750 |
| `tools/inkling_2_baselines_test.py`      | New      | S3    |    0 |   465 |    0 |   465 |
| `tools/inkling_2_requirements.txt`       | New      | S3    |    0 |    18 |    0 |    18 |
| `tools/inkling_2_service_report.py`      | New      | S3    |    0 |   435 |    0 |   435 |
| `tools/inkling_2_service_report_test.py` | New      | S3    |    0 |   335 |    0 |   335 |
| Total                                    |          |       |  658 | 8,374 |  470 | 9,502 |

</details>

<details>
<summary>crates/ryft-inference · 29 files · 90,079 lines</summary>

| Path                         | Status  | Items      |   Prod |  Tests |  Docs |  Total |
|------------------------------|---------|------------|-------:|-------:|------:|-------:|
| `CHANGELOG.md`               | Planned | S1         |      0 |      0 |    18 |     18 |
| `Cargo.toml`                 | Planned | S1         |     70 |     18 |     8 |     96 |
| `README.md`                  | Planned | S1, S2, S3 |      0 |      0 |   480 |    480 |
| `src/conformance.rs`         | Planned | S1, S3     |    975 |  2,745 |   190 |  3,910 |
| `src/engines.rs`             | Planned | S1, S3     |  1,980 |  3,540 |   555 |  6,075 |
| `src/executors.rs`           | Planned | S1         |    930 |  1,670 |   280 |  2,880 |
| `src/lib.rs`                 | Planned | S1         |     90 |     65 |   165 |    320 |
| `src/publication.rs`         | Planned | S3         |  1,230 |  2,340 |   340 |  3,910 |
| `src/requests.rs`            | Planned | S1         |  1,100 |  2,070 |   365 |  3,535 |
| `src/rollouts.rs`            | Planned | S3         |  1,650 |  3,210 |   475 |  5,335 |
| `src/sampling.rs`            | Planned | S1         |    820 |  1,650 |   215 |  2,685 |
| `src/scheduling.rs`          | Planned | S1, S3     |  2,120 |  4,195 |   550 |  6,865 |
| `src/speculation.rs`         | Planned | S2         |    830 |  1,660 |   235 |  2,725 |
| `src/states/mod.rs`          | Planned | S1         |  1,220 |  2,440 |   335 |  3,995 |
| `src/states/pages.rs`        | Planned | S1         |  1,270 |  2,680 |   350 |  4,300 |
| `src/states/prefixes.rs`     | Planned | S1         |    960 |  1,830 |   225 |  3,015 |
| `src/states/transactions.rs` | Planned | S1, S3     |  1,070 |  2,265 |   345 |  3,680 |
| `src/xla/attention.rs`       | Planned | S2         |    980 |  1,870 |   250 |  3,100 |
| `src/xla/decode.rs`          | Planned | S2         |    870 |  1,585 |   265 |  2,720 |
| `src/xla/execution.rs`       | Planned | S2, S3     |  1,695 |  2,880 |   440 |  5,015 |
| `src/xla/experts.rs`         | Planned | S2         |  1,120 |  2,150 |   265 |  3,535 |
| `src/xla/mod.rs`             | Planned | S2         |    380 |    610 |   125 |  1,115 |
| `src/xla/prefill.rs`         | Planned | S2         |    755 |  1,310 |   190 |  2,255 |
| `src/xla/profiles.rs`        | Planned | S2         |    910 |  1,830 |   240 |  2,980 |
| `src/xla/sampling.rs`        | Planned | S2         |    510 |    945 |   115 |  1,570 |
| `src/xla/scoring.rs`         | Planned | S2         |    690 |  1,310 |   175 |  2,175 |
| `src/xla/speculation.rs`     | Planned | S2         |    790 |  1,420 |   190 |  2,400 |
| `src/xla/states.rs`          | Planned | S2         |  1,460 |  2,690 |   380 |  4,530 |
| `src/xla/weights.rs`         | Planned | S2, S3     |  1,630 |  2,830 |   400 |  4,860 |
| Total                        |         |            | 28,105 | 53,808 | 8,166 | 90,079 |

</details>

<details>
<summary>crates/ryft-models · 11 files · 12,375 lines</summary>

| Path                            | Status   | Items |  Prod | Tests |  Docs |  Total |
|---------------------------------|----------|-------|------:|------:|------:|-------:|
| `CHANGELOG.md`                  | Existing | S2    |     0 |     0 |    12 |     12 |
| `README.md`                     | Existing | S2    |     0 |     0 |    95 |     95 |
| `src/experts.rs`                | Existing | S2    |   250 |   525 |    65 |    840 |
| `src/inkling/configuration.rs`  | Existing | S2    |    95 |   185 |    28 |    308 |
| `src/inkling/decoder/mod.rs`    | Existing | S2    |   685 | 1,420 |   215 |  2,320 |
| `src/inkling/drafter.rs`        | Existing | S2    |   810 | 1,390 |   185 |  2,385 |
| `src/inkling/importer.rs`       | Existing | S2    |   285 |   640 |    85 |  1,010 |
| `src/inkling/mod.rs`            | Existing | S2    |    80 |   120 |    45 |    245 |
| `src/scoring.rs`                | Existing | S2    |   440 |   860 |    95 |  1,395 |
| `src/inkling/vision.rs`         | Existing | S2    |   970 | 1,950 |   240 |  3,160 |
| `src/renderers/inkling_2.rs`            | Existing | S2    |   170 |   380 |    55 |    605 |
| Total                           |          |       | 3,785 | 7,470 | 1,120 | 12,375 |

</details>

<details>
<summary>Workspace root · 2 files · 23 lines</summary>

| Path         | Status   | Items | Prod | Tests | Docs | Total |
|--------------|----------|-------|-----:|------:|-----:|------:|
| `Cargo.toml` | Existing | S1    |    3 |     0 |    0 |     3 |
| `README.md`  | Existing | S1    |    0 |     0 |   20 |    20 |
| Total        |          |       |    3 |     0 |   20 |    23 |

</details>

## 22. Decisions to validate early

The embedded crate boundary, model semantics, ownership protocol and units of success are fixed. The following
parameters depend on implementation evidence.

| Choice | Evidence required | Default until qualified |
|---|---|---|
| Worker topology and packing | Measured per-rank peaks during decode, publication and training | One aggregated worker, packed inputs and a single realization per launch |
| Provider and bucket set | Real layer parity, step traces, padding, scratch, cold compile and fallback coverage | Small warmed family with explicit unsupported combinations |
| Pool mutation and lookahead | Alias and copy traces, overlap and fault tests under [P0](#p0--physical-feasibility-and-first-competitive-profiles) | Unique owner, serialized submission and uncaptured execution |
| Pages and checkpoints | Live and retained bytes, replay distance and pause/resume traces | Exact restoration and selective snapshots |
| Scheduler limits | Fixed traces, deadline error, overload recovery, learner lag and fairness | Separate queues, bounded credits and conservative time margins |
| Replay scope and grammar provider | License, mask cost, actual numerical matrix and enumerated distributions | Ordinary decode for replay until coupling is qualified |
| Policy retention and placement | Export safety, peak allocations, useful actions and consumed groups | Synchronous groups and dedicated workers |
| External provider distribution | Artifact identity, ABI, ownership, platform qualification and trust model | Only explicitly qualified artifacts |
| Distributed serving | Ownership recovery and matched-resource improvement on actual traffic | Local append and aggregated execution |

## 23. Primary sources

### First milestone and subsequent models

- [Thinking Machines Lab’s Inkling 2 Mini release](https://thinkingmachines.ai/news/inkling-2-mini/)
- [Pinned model configuration and artifacts](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7)
- [Model inventory, training kernels and acceptance fixtures](plan-inkling-2-mini.md)

- [Qwen3.6 27B model card](https://huggingface.co/Qwen/Qwen3.6-27B)
- [Qwen3.5/3.6 hybrid architecture documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)

### Inference engines and runtimes

- [vLLM PagedAttention paper](https://arxiv.org/abs/2309.06180)
- [vLLM V1 guide](https://docs.vllm.ai/en/v0.10.0/usage/v1_guide.html)
- [vLLM architecture walkthrough](https://vllm-project.github.io/2025/09/05/anatomy-of-vllm.html)
- [vLLM weight transfer](https://docs.vllm.ai/en/stable/training/weight_transfer/)
- [vLLM hybrid state/cache management](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/)
- [vLLM reproducibility and batch invariance](https://docs.vllm.ai/en/latest/usage/reproducibility/)
- [SGLang paper](https://papers.nips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf)
- [SGLang/RadixAttention launch article](https://www.lmsys.org/blog/2024-01-17-sglang/)
- [SGLang overlapped scheduler](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)
- [SGLang-JAX architecture](https://github.com/sgl-project/sglang-jax/blob/main/docs/architecture/01-architecture-overview.md)
- [TensorRT-LLM architecture](https://nvidia.github.io/TensorRT-LLM/developer-guide/overview.html)
- [TensorRT-LLM KV cache system](https://nvidia.github.io/TensorRT-LLM/features/kvcache.html)
- [TensorRT-LLM disaggregated serving](https://nvidia.github.io/TensorRT-LLM/features/disagg-serving.html)
- [TokenSpeed launch and architecture](https://lightseek.org/blog/lightseek-tokenspeed.html)
- [TokenSpeed repository](https://github.com/lightseekorg/tokenspeed)
- [NVIDIA Dynamo architecture](https://docs.nvidia.com/dynamo/dev/knowledge-base/overview)
- [NVIDIA Dynamo disaggregated serving](https://docs.nvidia.com/dynamo/latest/user-guides/disaggregated-serving)
- [FlashInfer paper](https://arxiv.org/abs/2501.01005)
- [FlashInfer attention APIs](https://docs.flashinfer.ai/api/attention.html)
- [DeepSpeed-FastGen paper](https://arxiv.org/abs/2401.08671)
- [MLC-LLM overview](https://llm.mlc.ai/)
- [MLC-LLM compilation flow](https://llm.mlc.ai/docs/compilation/compile_models.html)
- [TGI architecture](https://huggingface.co/docs/text-generation-inference/architecture)

### RL and agentic integration

- [verl engine workers](https://verl.readthedocs.io/en/latest/workers/engine_workers.html)
- [verl agentic RL architecture](https://github.com/verl-project/verl/blob/main/docs/start/agentic_rl.rst)
- [vLLM RLHF integration](https://docs.vllm.ai/en/v0.8.1/training/rlhf.html)
- [SGLang for RL/refit](https://github.com/sgl-project/sglang/blob/main/docs/advanced_features/sglang_for_rl.md)

### XLA and kernel substrate

- [XLA:GPU architecture](https://openxla.org/xla/gpu_architecture)
- [XLA command buffers](https://openxla.org/xla/hlo_to_thunks)
- [XLA FFI custom calls](https://openxla.org/xla/custom_call)
- [PJRT concepts and async execution](https://openxla.org/xla/pjrt/cpp_api_overview)
- [StableHLO dynamism](https://openxla.org/stablehlo/dynamism)
- [JAX Pallas kernel language](https://docs.jax.dev/en/latest/pallas/index.html)

### Targeted SkySynth and ZML/LLMD research

- [SkySynth release and evaluator lessons](https://skydiscover-ai.github.io/blog-skysynth.html)
- [SkySynth pinned inference example](https://github.com/skydiscover-ai/skydiscover/tree/c30ca1907b0084c7ef2d2ed4b6398d181a3fad0c/skydiscover/synthesize/examples/inference-engine)
- [Hydragen: shared-prefix attention decomposition](https://arxiv.org/abs/2402.05099)
- [FlashInfer cascade attention](https://docs.flashinfer.ai/api/cascade.html)
- [ZML/LLMD product and platform overview](https://zml.ai/llmd/)
- [ZML/LLMD alpha announcement and performance tables](https://zml.ai/posts/llmd/)
- [ZML pinned source revision](https://github.com/zml/zml/tree/c6530f08d39d9c502bd2b3c7035d73bbaf7196c9)
- [ZML bounded, shard-aware loading](https://github.com/zml/zml/blob/c6530f08d39d9c502bd2b3c7035d73bbaf7196c9/zml/io.zig)
- [ZML backend compilation policy](https://github.com/zml/zml/blob/c6530f08d39d9c502bd2b3c7035d73bbaf7196c9/zml/Compiler.zig)
- [DFlash paper](https://arxiv.org/abs/2602.06036)
- [DFlash implementation and supported draft checkpoints](https://github.com/z-lab/dflash)

### DeepInfer

- [Pinned release scope](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/README.md)
- [Deployment design and limitations](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/doc/inference_deployment_qa.md)
- [Benchmark accounting](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/examples/benchmark.py)
- [Sweep configuration](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/examples/sweep/run_sweep.sh)
- [Acceptance-based throughput estimates](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/examples/sweep/plot_pareto.py)
- [DeepSeek Recipe protocol/encoding boundary](https://github.com/deepseek-ai/deepseek-recipe)
- [Verification budget and feedback semantics](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/csrc/engine/mtp_varlen.hpp)
- [Device-side verification metadata](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py)
- [Request-local random sampling](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/tilelang_ops/cuda/random_sampling.py)

### Disaggregated serving, speculation and agentic workloads

- [vLLM NIXL lease design](https://docs.vllm.ai/en/latest/design/nixl_kv_cache_lease/)
- [vLLM NIXL connector usage](https://docs.vllm.ai/en/latest/features/nixl_connector_usage/)
- [Dynamo conditional disaggregation](https://docs.nvidia.com/dynamo/latest/advanced-customizations/conditional-disaggregation)
- [vLLM GPU suffix decoding](https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2)
- [SGLang Spec V2 and DFlash](https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/)
- [Block verification](https://arxiv.org/abs/2403.10444)
- [Testing processor contracts in speculative decoding engines](https://arxiv.org/abs/2611.04042)
- [Grammar as a drafter](https://arxiv.org/abs/2611.28349)
- [Drafter-invariant speculative decoding](https://arxiv.org/abs/2408.07978)
- [LLM-42](https://arxiv.org/abs/2601.17768)
- [Cohere megakernels](https://cohere.com/blog/megakernels)
- [Mirage persistent kernel at OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/cheng)
- [SGLang HiSparse](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse)
- [Agentic coding in the wild](https://www.microsoft.com/en-us/research/publication/agentic-coding-in-the-wild-characterizing-github-copilot-at-production-scale/)
- [TraceLab](https://arxiv.org/abs/2606.30560)
- [Continuum](https://arxiv.org/abs/2511.02230)
- [Dynamo agent hints](https://docs.dynamo.nvidia.com/dynamo/dev/digest/agentic-inference)
- [vLLM prefix caching and cache salt](https://docs.vllm.ai/en/latest/design/prefix_caching.html)
- [vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/)

### MAX backend evaluation

- [MAX source release and licensing boundary](https://www.modular.com/blog/max-license)
- [MAX License](https://www.modular.com/legal/max-license)
- [Pinned 26.7 serving and compilation changes](https://github.com/modular/modular/blob/da0db31d422e19ad5952d8d106b6da1d6899cf0a/max/docs/site/releases/v26.7.md)
- [Native model execution API](https://github.com/modular/modular/blob/da0db31d422e19ad5952d8d106b6da1d6899cf0a/max/include/max/c/model.h)
- [Compiler input formats](https://github.com/modular/modular/blob/da0db31d422e19ad5952d8d106b6da1d6899cf0a/GraphCompiler/include/GraphCompiler/Driver/Common/DriverInputFormat.h)
- [Native tensor ownership and borrowing API](https://max.modular.com/api/c/tensor/)

[author]: crates/ryft-macros/src/lib.rs
[tile-pipelines]: crates/ryft-kernels/src/authoring/pipelines.rs
[blackwell]: crates/ryft-cuda/src/kernels/cutile/blackwell.rs
[ptx]: crates/ryft-cuda/src/kernels/cutile/ptx.rs
[cutile-compiler]: crates/ryft-cuda/src/kernels/cutile/compiler.rs
[launchers]: crates/ryft-xla/README.md#native-kernels
[domains]: crates/ryft-xla/src/compilation/domains.rs
[disk-cache]: crates/ryft-xla/README.md#reusing-compilations-across-processes
[kernel-cache]: crates/ryft-xla/src/kernels/caching.rs
[blackwell-suite]: crates/ryft-kernels/tools/benchmarks/USAGE.md#compare-explicit-blackwell-kernels-with-cutile
[blackwell-matrix]: crates/ryft-kernels/tools/benchmarks/blackwell/matrix/mod.rs
[vllm-metrics]: https://docs.vllm.ai/en/stable/benchmarking/cli/
[sglang-metrics]: https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling
[projector]: crates/ryft-models/src/experts.rs
[selected-experts]: plan-inkling-2-mini.md#evaluating-only-the-selected-experts
[contracts]: crates/ryft-kernels/src/contracts.rs
[inputs]: crates/ryft-kernels/src/inputs.rs
[pages]: crates/ryft-kernels/src/pages.rs
[pipeline]: crates/ryft-kernels/src/pipeline.rs
[readback]: crates/ryft-kernels/src/readback.rs
[peers]: crates/ryft-kernels/src/peers.rs
[regions]: crates/ryft-xla/src/kernels/selection.rs
[loaded]: crates/ryft-xla/src/kernels/compilation.rs
[cutile-execution]: crates/ryft-cuda/src/kernels/cutile/execution.rs
[collectives]: crates/ryft-cuda/src/collectives/mod.rs
[copies]: crates/ryft-cuda/src/collectives/peers.rs
[decode]: crates/ryft-kernels/tools/benchmarks/kernels/boundary.rs
[pages-fixture]: crates/ryft-kernels/tools/benchmarks/kernels/cache.rs
[routed]: crates/ryft-kernels/tools/benchmarks/USAGE.md#check-a-routed-kernel-on-the-host
[boundary]: crates/ryft-kernels/tools/benchmarks/USAGE.md#measure-the-paged-attention-boundary
[resubmit]: crates/ryft-kernels/tools/benchmarks/USAGE.md#measure-resident-kernel-resubmission
[completion]: crates/ryft-kernels/tools/benchmarks/USAGE.md#measure-single-request-completion
[controls]: crates/ryft-kernels/tools/benchmarks/USAGE.md#compare-explicit-kernels-with-ordinary-xla
[peer-runs]: crates/ryft-kernels/tools/benchmarks/collective/USAGE.md
[artifact-checks]: crates/ryft-kernels/tools/benchmarks/USAGE.md#check-matrix-artifacts-on-hopper-and-amd
[worker-runs]: crates/ryft-kernels/tools/benchmarks/USAGE.md#worker-control
[service-comparison]: #service-qualification-for-the-kernel-comparison
