# B200 Inference Performance

The first milestone should beat the faster **ordinary, GPU-resident** server on one B200 per replica. Use the
[throughput and latency targets](#targets-for-ordinary-decoding) below for the Fleet control. Require matched output
quality before claiming a win. The [inference plan](plan-inference.md#18-benchmark-and-acceptance-strategy) defines the
separate session and RL acceptance tests.

See [MacBook development baselines](#macbook-development-baselines) for Gemma 4 31B and Inkling 2 Mini.

## Findings

- **Mini has different leaders by load.** At one slot, vLLM produced 216.1 output tokens/s. At 16 slots, SGLang
  led at 648.8 on fresh prompts. On the repeat, vLLM led at 1,959.1. The ordinary vLLM fresh pass averaged only
  52.2% GPU utilization. Investigate the gaps before treating that pass as a hardware limit.
- **Gemma rewards different optimizations at different loads.** With one request, SGLang’s assistant raised
  throughput from 80.9 to 156.7 output tokens/s. With 16 requests it raised throughput from 391.9 to 475.5,
  but p95 visible gaps rose from 16.0 to 251.3 ms. At 16 slots, ordinary decoding had the smoother stream.
- **Host KV is valuable when a prefix survives on the host after GPU eviction.** On Gemma, vLLM restored 91.4 GiB
  and reused 97.1% of prompt tokens in the repeat. SGLang wrote 99.3 GiB in the initial loaded pass but had no
  hits on the repeat. Inspect the [smaller working set](#interpreting-the-counters) before generalizing.
- **Report prefix reuse separately.** Mini on SGLang already served 97.8% of repeated prompt tokens from GPU
  cache. Adding host capacity to this trace offers little room to improve that hit rate.

## Targets for Ordinary Decoding

Use the faster GPU-only replica at each concurrency as the throughput reference. Aim for 10% more output per second
while matching or beating the lower p95 TTFT, p95 ITL and p95 E2E of the two engines. These are proposed engineering
goals. Each row combines the strongest individual measurements and may exceed what either engine achieved together.
Rates round up and latency ceilings round down to one decimal millisecond.

| Model | Slots | Fastest engine | Output/s to beat | Target output/s | Target RPS | TTFT ms | ITL ms | E2E ms |
|---|---|---|---|---|---|---|---|---|
| Mini | 1 | vLLM | 216.1 | 238 | 3.72 | 55.0 | 3.9 | 302.1 |
| Mini | 16 | SGLang | 648.8 | 714 | 11.16 | 1117.4 | 7.0 | 1615.0 |
| Mini | 16R | vLLM | 1959.1 | 2155 | 33.68 | 77.4 | 6.9 | 490.1 |
| Gemma | 1 | SGLang | 80.9 | 89 | 1.40 | 125.5 | 12.6 | 805.5 |
| Gemma | 16 | SGLang | 391.9 | 432 | 6.75 | 1620.6 | 15.9 | 2581.0 |
| Gemma | 16R | SGLang | 391.1 | 431 | 6.74 | 1650.2 | 18.6 | 2582.3 |

Treat each concurrency as a separate test on a single B200. Use the same checkpoint, precision, output budget and prompt
order. The floor for requests per second (RPS) follows from the 64-token budget. Hold GPU memory within the device and
measure host use separately. In the ordinary control, disable both drafting and CPU KV storage. Keep GPU prefix caching
enabled. The 16R control repeats the loaded inputs in order.

Across the 48 reported cells, all 4,704 timed requests completed with 64 generated tokens each. Client totals matched
server counters for all 301,056 generated tokens and for prompt tokens in every pass. Per-request input lengths matched
across engines and modes. Mini ranged from 1,952 to 3,418 tokens (mean 2,867.3) and Gemma from 1,185 to 2,354 (mean
2,038.3). With distinct prefixes both engines reported zero prompt hits.

### Why Warmup Matters

Mini’s first vLLM run compiled kernels during inference. With ordinary decoding, the initial 16-slot pass ran at 429.9
output tokens/s with p95 TTFT of 2,728.4 ms. Mean GPU utilization was 46.9%. Its repeat ran at 1,324.0 tokens/s and also
logged compilation. Treat these as startup diagnostics. The additional Mini vLLM runs use fresh prefixes after a
complete traversal of the three passes to exercise the same shapes before measuring.

### Output Agreement

Each cell counts exact matches out of 98 concatenated text outputs at concurrency 16, including rendered special tokens.
Compare the same B prompts before substituting fresh prefixes for Mini timing. The first results column compares engines
in the same mode. The last two compare each engine with its own ordinary control. Temperature zero does not guarantee
identical output across batching or numerical implementations. These hashes test agreement only. No task grader
evaluated the completions.

| Model | Mode | Across engines | vs. vLLM GPU | vs. SGLang GPU |
|---|---|---|---|---|
| Mini | GPU | 24 | 98 | 98 |
| Mini | Draft | 26 | 49 | 52 |
| Mini | Host | 27 | 63 | 92 |
| Mini | Both | 15 | 48 | 42 |
| Gemma | GPU | 47 | 98 | 98 |
| Gemma | Draft | 44 | 73 | 76 |
| Gemma | Host | 50 | 97 | 72 |
| Gemma | Both | 43 | 76 | 77 |

## Latency and Throughput

GPU means ordinary decoding, Draft adds speculation, Host enables CPU KV offload and Both enables both features. Each
triplet gives p50/p95/p99 in milliseconds. The rate columns count completed requests, input tokens including cached
tokens and generated tokens per second. The 16R pass replays the same 98 requests in the same order.

### Inkling 2 Mini

| Engine | Mode | Slots | TTFT | ITL | Mean TPOT | E2E | RPS | Input/s | Output/s |
|---|---|---|---|---|---|---|---|---|---|
| vLLM | GPU | 1 | 48.9/55.1/67.3 | 3.9/4.0/4.1 | 3.92 | 295.9/302.2/333.9 | 3.38 | 9,682 | 216.1 |
| vLLM | GPU | 16 | 574.6/2282.0/2282.9 | 6.7/8.2/158.1 | 12.97 | 1642.7/2788.1/2789.1 | 8.48 | 24,300 | 542.4 |
| vLLM | GPU | 16R | 66.3/77.4/77.8 | 6.5/7.0/25.4 | 6.48 | 481.8/490.2/498.5 | 30.61 | 87,769 | 1959.1 |
| SGLang | GPU | 1 | 88.9/100.2/101.7 | 4.4/4.4/4.7 | 4.37 | 363.7/377.7/392.6 | 2.75 | 7,890 | 176.1 |
| SGLang | GPU | 16 | 894.2/1117.4/1189.7 | 6.7/7.1/184.9 | 12.50 | 1513.8/1615.1/1617.6 | 10.14 | 29,067 | 648.8 |
| SGLang | GPU | 16R | 87.7/178.3/178.4 | 6.8/7.3/35.6 | 7.02 | 532.2/604.0/604.3 | 26.75 | 76,694 | 1711.9 |
| vLLM | Draft | 1 | 49.4/56.5/69.7 | 5.6/5.8/7.8 | 1.35 | 133.1/167.7/200.7 | 7.45 | 21,349 | 476.5 |
| vLLM | Draft | 16 | 154.6/1101.7/1110.4 | 34.4/88.8/742.4 | 10.59 | 792.5/1689.4/2053.1 | 16.07 | 46,076 | 1028.4 |
| vLLM | Draft | 16R | 79.5/101.8/102.5 | 10.5/34.1/44.6 | 3.54 | 294.5/419.5/457.6 | 51.19 | 146,779 | 3276.2 |
| SGLang | Draft | 1 | 91.0/102.8/115.9 | 7.1/7.3/27.1 | 1.68 | 193.1/252.6/271.6 | 5.08 | 14,577 | 325.4 |
| SGLang | Draft | 16 | 297.3/902.0/1093.7 | 14.3/294.5/561.2 | 16.16 | 1320.4/2071.6/2314.3 | 11.54 | 33,083 | 738.4 |
| SGLang | Draft | 16R | 45.3/111.7/122.7 | 13.8/54.5/63.2 | 4.84 | 350.7/501.6/560.5 | 41.64 | 119,383 | 2664.7 |
| vLLM | Host | 1 | 52.0/58.2/59.6 | 3.9/4.1/4.7 | 3.94 | 300.2/306.4/320.5 | 3.34 | 9,562 | 213.4 |
| vLLM | Host | 16 | 460.9/2193.2/2194.0 | 6.7/9.8/122.9 | 10.21 | 1026.2/2658.3/2660.9 | 12.10 | 34,695 | 774.4 |
| vLLM | Host | 16R | 102.1/110.8/120.8 | 6.5/7.3/11.0 | 6.47 | 509.8/518.8/521.0 | 28.67 | 82,208 | 1834.9 |
| SGLang | Host | 1 | 89.7/101.9/113.7 | 4.6/4.6/5.1 | 4.54 | 375.8/384.2/392.7 | 2.66 | 7,641 | 170.6 |
| SGLang | Host | 16 | 847.1/1188.0/1188.0 | 6.7/12.0/190.6 | 12.77 | 1531.1/1635.7/1636.0 | 10.02 | 28,743 | 641.6 |
| SGLang | Host | 16R | 80.3/120.0/120.6 | 6.8/7.2/36.1 | 7.11 | 535.3/552.0/555.1 | 27.47 | 78,778 | 1758.4 |
| vLLM | Both | 1 | 51.9/58.8/69.0 | 5.7/6.3/7.3 | 1.37 | 135.8/171.4/203.5 | 7.24 | 20,764 | 463.5 |
| vLLM | Both | 16 | 174.9/726.9/751.4 | 37.5/83.7/616.2 | 10.36 | 809.2/1688.2/1783.0 | 17.41 | 49,910 | 1114.0 |
| vLLM | Both | 16R | 96.4/286.1/298.4 | 11.3/40.3/46.2 | 4.70 | 381.3/613.7/728.2 | 38.53 | 110,484 | 2466.1 |
| SGLang | Both | 1 | 89.8/101.2/123.0 | 6.9/7.2/27.1 | 1.64 | 187.5/235.9/270.2 | 5.19 | 14,877 | 332.1 |
| SGLang | Both | 16 | 282.2/898.2/1090.4 | 14.1/283.2/541.7 | 16.19 | 1350.5/2085.0/2287.5 | 11.59 | 33,226 | 741.6 |
| SGLang | Both | 16R | 44.4/106.7/117.2 | 13.8/58.2/64.1 | 4.73 | 349.6/488.5/534.3 | 43.53 | 124,814 | 2785.9 |

### Gemma 4 31B

| Engine | Mode | Slots | TTFT | ITL | Mean TPOT | E2E | RPS | Input/s | Output/s |
|---|---|---|---|---|---|---|---|---|---|
| vLLM | GPU | 1 | 117.0/126.4/138.0 | 13.0/15.0/29.2 | 13.17 | 945.8/959.8/972.4 | 1.06 | 2,160 | 67.8 |
| vLLM | GPU | 16 | 1331.6/1620.6/1719.4 | 14.7/23.2/324.6 | 23.17 | 2578.8/2656.5/2754.8 | 5.91 | 12,049 | 378.3 |
| vLLM | GPU | 16R | 1318.4/1650.3/1721.8 | 14.7/18.6/324.8 | 23.10 | 2576.4/2690.9/2754.0 | 5.92 | 12,066 | 378.9 |
| SGLang | GPU | 1 | 111.3/125.5/181.7 | 10.6/12.6/29.8 | 10.80 | 793.1/805.5/859.1 | 1.26 | 2,576 | 80.9 |
| SGLang | GPU | 16 | 989.0/1703.0/1705.9 | 13.7/16.0/44.3 | 20.28 | 2500.5/2581.0/2584.3 | 6.12 | 12,481 | 391.9 |
| SGLang | GPU | 16R | 942.7/1704.7/1708.0 | 13.7/20.5/45.7 | 20.46 | 2497.9/2582.3/2585.8 | 6.11 | 12,457 | 391.1 |
| vLLM | Draft | 1 | 118.3/124.4/131.9 | 17.1/17.4/38.9 | 7.08 | 553.5/625.4/670.4 | 1.79 | 3,639 | 114.3 |
| vLLM | Draft | 16 | 446.3/1631.6/1632.0 | 20.5/227.4/650.6 | 25.56 | 2223.1/3227.6/3804.5 | 7.11 | 14,502 | 455.4 |
| vLLM | Draft | 16R | 473.4/1642.1/1642.4 | 20.3/231.1/413.8 | 25.51 | 2237.2/3415.5/3588.2 | 7.18 | 14,642 | 459.7 |
| SGLang | Draft | 1 | 119.3/137.8/285.6 | 12.6/14.3/43.3 | 4.57 | 408.3/456.3/540.2 | 2.45 | 4,989 | 156.7 |
| SGLang | Draft | 16 | 518.3/1612.6/1612.7 | 19.5/251.3/557.6 | 23.23 | 2102.3/3144.6/3862.8 | 7.43 | 15,145 | 475.5 |
| SGLang | Draft | 16R | 555.4/1617.9/1617.9 | 19.6/314.2/640.1 | 22.72 | 2087.4/3126.8/3854.7 | 7.44 | 15,172 | 476.4 |
| vLLM | Host | 1 | 119.6/128.4/132.3 | 13.0/15.0/33.7 | 13.18 | 949.6/962.7/970.1 | 1.06 | 2,152 | 67.6 |
| vLLM | Host | 16 | 1324.1/1617.8/1691.5 | 14.7/23.9/325.6 | 23.29 | 2586.7/2659.4/2732.8 | 5.89 | 11,996 | 376.6 |
| vLLM | Host | 16R | 156.2/295.2/362.6 | 14.7/19.9/34.1 | 15.08 | 1115.7/1235.0/1298.7 | 12.73 | 25,956 | 815.0 |
| SGLang | Host | 1 | 113.6/125.8/131.0 | 10.3/11.9/31.5 | 10.51 | 776.1/788.4/795.9 | 1.29 | 2,632 | 82.7 |
| SGLang | Host | 16 | 1011.4/1718.2/1721.6 | 14.0/57.5/81.8 | 22.56 | 2649.8/2765.9/2769.8 | 5.77 | 11,756 | 369.1 |
| SGLang | Host | 16R | 938.9/1712.7/1715.9 | 14.0/60.9/118.5 | 23.48 | 2717.1/2759.2/2762.0 | 5.69 | 11,601 | 364.2 |
| vLLM | Both | 1 | 121.0/130.6/184.5 | 18.2/24.7/37.5 | 7.89 | 614.3/747.5/785.1 | 1.62 | 3,311 | 103.9 |
| vLLM | Both | 16 | 545.4/1645.8/1646.2 | 24.9/230.7/417.6 | 25.97 | 2235.8/3084.4/3641.4 | 6.92 | 14,096 | 442.6 |
| vLLM | Both | 16R | 188.0/322.0/400.2 | 23.8/35.1/45.9 | 10.45 | 852.4/1036.2/1228.8 | 17.23 | 35,112 | 1102.5 |
| SGLang | Both | 1 | 118.5/133.2/151.1 | 12.6/16.1/34.7 | 4.63 | 410.4/466.1/500.2 | 2.44 | 4,972 | 156.1 |
| SGLang | Both | 16 | 540.4/1659.5/1659.5 | 19.9/309.8/622.8 | 25.69 | 2215.5/3425.6/4193.8 | 6.90 | 14,073 | 441.9 |
| SGLang | Both | 16R | 536.1/1642.6/1642.7 | 19.8/312.3/629.5 | 25.05 | 2185.6/3341.5/4080.7 | 7.05 | 14,366 | 451.1 |

## Resource Use at Concurrency 16

The first loaded pass includes prefill. CPU, GPU, memory activity and power are sample means. HBM and host RSS are
sampled peaks in GiB. Divide mean board power by output tokens/s to estimate joules per generated token.

| Model | Engine | Mode | Samples | CPUs | RSS | GPU % | HBM | Memory busy % | Watts | J/token |
|---|---|---|---|---|---|---|---|---|---|---|
| Mini | vLLM | GPU | 19 | 1.10 | 5.9 | 52.2 | 152.4 | 25.3 | 583 | 1.08 |
| Mini | SGLang | GPU | 15 | 1.13 | 8.1 | 98.1 | 159.4 | 38.6 | 812 | 1.25 |
| Mini | vLLM | Draft | 10 | 1.10 | 6.5 | 72.7 | 152.6 | 34.9 | 795 | 0.77 |
| Mini | SGLang | Draft | 14 | 1.21 | 8.9 | 99.7 | 145.8 | 37.2 | 863 | 1.17 |
| Mini | vLLM | Host | 13 | 1.10 | 149.6 | 75.8 | 152.6 | 36.5 | 734 | 0.95 |
| Mini | SGLang | Host | 16 | 1.12 | 142.0 | 99.6 | 161.2 | 39.4 | 817 | 1.27 |
| Mini | vLLM | Both | 9 | 1.12 | 150.1 | 94.6 | 152.9 | 45.4 | 832 | 0.75 |
| Mini | SGLang | Both | 14 | 1.08 | 155.3 | 100.0 | 147.5 | 38.4 | 870 | 1.17 |
| Gemma | vLLM | GPU | 27 | 0.40 | 6.6 | 100.0 | 152.7 | 41.0 | 977 | 2.58 |
| Gemma | SGLang | GPU | 27 | 1.18 | 7.9 | 99.1 | 159.4 | 50.2 | 987 | 2.52 |
| Gemma | vLLM | Draft | 23 | 0.52 | 6.5 | 99.9 | 154.0 | 31.0 | 979 | 2.15 |
| Gemma | SGLang | Draft | 21 | 1.06 | 19.1 | 97.6 | 155.6 | 30.2 | 968 | 2.04 |
| Gemma | vLLM | Host | 26 | 0.38 | 150.7 | 100.0 | 153.0 | 43.2 | 972 | 2.58 |
| Gemma | SGLang | Host | 20 | 1.07 | 141.0 | 99.8 | 161.9 | 41.0 | 966 | 2.62 |
| Gemma | vLLM | Both | 8 | 0.80 | 150.7 | 99.1 | 152.7 | 32.5 | 954 | 2.15 |
| Gemma | SGLang | Both | 18 | 1.72 | 142.1 | 97.6 | 158.6 | 31.3 | 948 | 2.15 |

## Cache and Draft Checks

The first loaded pass and its repeat use the same prompts. Cache percentages use hits divided by prompt tokens. For
SGLang, subtract uncached prompt tokens from the total. For vLLM, add GPU and external hits. Write and read columns give
GiB from engine counter differences. A dash means no applicable counter was used.

| Model | Engine | Mode | Write at 16 | Read at 16R | Hits at 16R | 16R speedup | Chunks at 16 | Draft acceptance |
|---|---|---|---|---|---|---|---|---|
| Mini | vLLM | GPU | – | – | 98.9% | 3.61× | 64.0 | – |
| Mini | SGLang | GPU | – | – | 97.8% | 2.64× | 64.0 | – |
| Mini | vLLM | Draft | – | – | 98.9% | 3.19× | 16.1 | 47.9% |
| Mini | SGLang | Draft | – | – | 97.8% | 3.61× | 15.6 | 47.1% |
| Mini | vLLM | Host | 24.9 | 0.0 | 98.9% | 2.37× | 64.0 | – |
| Mini | SGLang | Host | 27.7 | – | 97.8% | 2.74× | 64.0 | – |
| Mini | vLLM | Both | 26.8 | 0.0 | 98.9% | 2.21× | 16.0 | 48.5% |
| Mini | SGLang | Both | 28.8 | – | 97.8% | 3.76× | 15.8 | 45.6% |
| Gemma | vLLM | GPU | – | – | 0.0% | 1.00× | 64.0 | – |
| Gemma | SGLang | GPU | – | – | 0.0% | 1.00× | 64.0 | – |
| Gemma | vLLM | Draft | – | – | 0.0% | 1.01× | 27.9 | 46.0% |
| Gemma | SGLang | Draft | – | – | 0.0% | 1.00× | 23.2 | 63.1% |
| Gemma | vLLM | Host | 91.4 | 91.4 | 97.1% | 2.16× | 64.0 | – |
| Gemma | SGLang | Host | 99.3 | – | 0.0% | 0.99× | 64.0 | – |
| Gemma | vLLM | Both | 91.4 | 91.4 | 97.1% | 2.49× | 27.8 | 46.1% |
| Gemma | SGLang | Both | 96.9 | – | 0.0% | 1.02× | 23.3 | 64.1% |

### Interpreting the Counters

Chunks are mean non-empty events per request in the first loaded pass. The vLLM acceptance rate divides accepted by
proposed draft tokens during that pass. SGLang exposes a rolling gauge sampled at the end. Compare the rates only as
checks that drafting was active. SGLang’s backup counters show writes. Its prompt hit counts combine tiers and cannot
establish how many bytes came back from the host.

Gemma’s SGLang host pool held 195,328 full-attention tokens and 156,288 sliding-window tokens. The full replay offered
199,755 prompt tokens plus generated continuations and warmups. Replaying in order can evict the next useful page. In an
additional capacity check, the same host-enabled ordinary server ran just the first 60 prompts at concurrency 16 with a
new prefix and no intervening warmup. Elapsed time fell from 10.12 to 4.07 seconds (380 to 943 output tokens/s). The
second pass reused 119,168 of 121,089 prompt tokens. This shows sensitivity to the working set. It does not isolate host
reads from GPU hits.

### Limits on Acceptance

A single pass per cell cannot establish statistical significance. Repeat on a quiet node with randomized server order,
longer streams and multiple prefix reuse distances. Report run-to-run intervals and increase the cohort before gating
p99. Use open-loop arrivals to measure overload and request goodput. A fixed number of slots suppresses offered load
during stalls.

The GPU-resident rows are targets for a short text control. Session leadership still requires matched task quality,
deadlines, tool waits, arrival traces and total GPU-seconds. These measurements do not establish RL throughput,
long-context capacity, image performance, power at the wall or eight-GPU scaling.

## B200 Measurement Protocol

On December 18, 2026 UTC, up to eight independent servers shared one NVLink node with eight NVIDIA B200s (183,359 MiB
each), driver 595.91.07, 192 logical CPUs and 1,996 GiB host RAM. Each server used one GPU, TP1, a disjoint set of 24
NUMA-local logical CPUs, four OpenMP threads, a 32,768-token context and up to 32 running requests. The clients ran on
the same host. These are per-replica rates. Concurrent compilation, host traffic and power limits can affect
comparisons. Multiplying by eight would assume perfect scaling.

| Checkpoint | Revision | vLLM | SGLang | Speculation |
|---|---|---|---|---|
| thinkingmachines/Inkling-2-Mini | `ed40e7da625f594fc9c4990f5f66be24873c22d7` | 0.35.0 | `4bf185b658e2767917478ddd934a29bf824c9da1` | Bundled DSpark |
| google/gemma-4-31B-it | `439edf5652646a0d1bd8b46bfdc1d3645761a445` | 0.34.0 | 1.0.0 | google/gemma-4-31B-it-assistant at `627c5ec1458b9086b841a91e0512fd31fd2fbbf1` |

Gemma used the stock vLLM kernels at Precog’s pinned version. Mini required newer builds to load its fixed-loop
architecture. SGLang for Mini used a source build with optional Rust extensions disabled. Both engines used Gemma BF16
and the published mixed-precision Mini weights, GPU prefix caching and a memory fraction of 0.85. The engines budget
that fraction differently.

### Fleet Replay

Use Precog revision `ab6d02e0711c21b41de062fb7775b3d7e5408973` and the 98 JSON files from 10 conversations under
`tools/performance_benchmark/src/performance_benchmark/fleet/`. Sort by filename and serialize each `input` as compact
Unicode JSON in source key order. For inputs longer than 8,000 characters, join the first and last 4,000 with a newline.
Prepend `Fleet`, one space, a pass letter, the zero-based decimal index and a newline. Append “Summarize the task and
explain the next action in detail.” between newlines. This preserves parts of the task and the latest actions. It
measures text completion on Fleet data and omits tool execution, chat templates and think time.

Send streaming requests to `/v1/completions` over loopback with temperature zero, `ignore_eos=true` and 64 output
tokens. Set `skip_special_tokens=false` because a pilot returned 64 tokens with no visible text. Require final usage of
exactly 64 and at least one visible chunk. Warm each pass with one distinct request per slot. Run all 98 requests in
closed loop at concurrency 1 (A), then 16 (B), then 16 again with identical B inputs. The first two passes use distinct
prefixes to discourage reuse. The repeat tests retention after a full pass.

Measure time to first token (TTFT) from dispatch to first non-empty text. Measure inter-token latency (ITL) as gaps
between non-empty text events, pooled across requests. This captures user-visible stalls. A burst can contain multiple
tokens. Mean time per output token (TPOT) averages each request’s remaining stream time divided by 63. End-to-end
latency (E2E) includes stream completion. Use nearest-rank percentiles. With 98 requests, p99 is the maximum, so treat
it as diagnostic. Divide 98 completions and 6,272 generated tokens by elapsed time including drain.

Sample the assigned logical CPUs, summed server process tree RSS and GPU counters roughly twice per second. CPU use
counts busy logical CPUs across the assigned set, including other activity on those CPUs. RSS can double count shared
pages. GPU utilization measures time with a kernel running. Memory utilization measures time with device memory traffic.
Neither measures achieved bandwidth or arithmetic efficiency. HBM includes reserved cache pools. Peak samples can miss
transient allocations. Energy per output token includes prompt processing and server idle time within the pass and
excludes host energy.

### Engine Options

For vLLM use `--max-model-len 32768 --gpu-memory-utilization 0.85 --max-num-seqs 32 --enable-prefix-caching`. For SGLang
use `--context-length 32768 --mem-fraction-static 0.85 --max-running-requests 32 --enable-metrics`. Use the same model
alias and return final stream usage. Allow initialization, graph capture and autotuning to finish before timing. Keep
the defaults for attention selection. SGLang chose FA4 with 128-token pages on Mini and TRT-LLM MHA with 64-token pages
on Gemma. vLLM logged KV block alignment of 64 tokens on Mini and 128 on Gemma.

- **GPU** uses ordinary decoding and GPU-resident KV. This is the initial milestone control.
- **Draft** adds speculation. For Mini use vLLM method `dspark` with the target checkpoint and seven speculative
  tokens or SGLang `--speculative-algorithm DSPARK` with eight positions including the target. For Gemma use vLLM
  method `mtp` with three speculative tokens or SGLang `NEXTN` with three steps, top one and four draft positions.
  SGLang resolved the Gemma assistant to `FROZEN_KV_MTP`.
- **Host** adds a CPU KV tier with `--kv-offloading-size 144` on vLLM or
  `--enable-hierarchical-cache --hicache-size 144 --hicache-write-policy write_through` on SGLang. Equal size
  arguments can produce different effective capacities because layout, units and page allocation differ.
- **Both** combines the corresponding draft and host options.

### Tokenizer Control

SGLang restored Gemma’s beginning-of-sequence token. The vLLM tokenizer endpoint returned no leading token for `Fleet
A0` even with `add_special_tokens=true`. Explicitly prepending `<bos>` produced token ID 2 followed by the original IDs.
Use that prefix only for Gemma on vLLM. The initial uncorrected loaded runs had one fewer token per input and zero exact
output matches between engines. Exclude them from the comparison. The corrected vLLM host runs reused the warmed servers
with a distinct leading token. The initial hit counters showed no carryover.

### Mini Warm Runs

For vLLM on Mini, run the full protocol once to warm the engine. Then substitute C and D for A and B, including a second
D pass for reuse. Keep the prompt index and contents unchanged. Run the ordinary and draft controls on GPUs 1 and 3 in
this additional round and the host and combined cases on GPUs 0 and 2. The initial configuration used GPUs 0 and 2 for
Mini vLLM, 1 and 3 for Mini SGLang, 4 and 6 for Gemma vLLM and 5 and 7 for Gemma SGLang.

## MacBook Development Baselines

Use the 512-input, 64-output, batch-one Metal test for a quick local regression check on this 18-core Apple M5 Max
with 128 GiB of unified memory. Use the full Fleet inputs to exercise prefill and the larger batches to check aggregate
throughput. The [B200 targets](#targets-for-ordinary-decoding) remain the release criteria for this workload.

At batch one and 512 input tokens, **Mini delivered 22.89 output tokens/s and 4-bit Gemma delivered 18.25**.
Mini returned its first token sooner (321 versus 856 ms median), while median ITL was similar (38.7 versus
41.3 ms). At batch eight, throughput rose to 92.70 and 50.00 tokens/s, respectively, at the cost of median
TTFT of 1.89 and 6.33 seconds. On the first ten full Fleet prompts, Mini generated 640 tokens in 44.46 seconds
and 4-bit Gemma took 58.97 seconds. The same prompts produce different input lengths with each tokenizer.

### Matched Metal Runs

Both decoders used MLX 0.33.0 and the same
[MLX-LM revision](https://github.com/ml-explore/mlx-lm/tree/de9a97b3080b56a8f8de5846c0562c7a84ffba85)
on December 18. Gemma 4 31B used the original BF16 weights or an in-memory affine 4-bit conversion with groups of 64.
Inkling 2 Mini used the fixed-loop
[MLX model](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62).
Its attention, embeddings and output head use affine 4-bit weights in groups of 64. The experts retain NVFP4 in
layers 0–19 and MXFP8 in layers 20–23. These conversions have no measured quality equivalence to the B200 models.

Use prompt set A in order, starting over for each row. The 98 adapted prompts totaled 199,755 Gemma tokens including
BOS and 280,995 Mini tokens. Take the first 128 or 512 tokens for fixed lengths. Fleet uses the complete adapted
prompts, 1,816–2,112 tokens for Gemma and 2,423–3,019 for Mini in the first ten. Start each batch with an empty KV
cache, prefill in chunks of up to 256 and generate exactly 64 greedy tokens per request. All local runs used ordinary
decoding without KV offloading. The Mini conversion omits the DSpark draft. Truncation can remove the task
instruction. For each quantized model, all ten 128-token prompts produced the same output within that model.
Use these short inputs to measure latency only.

Exclude loading and a four-token warmup per shape. Start TTFT after tokenization and cache creation. Read token IDs
synchronously at each step. ITL pools gaps between readbacks. E2E ends at the last readback. Throughput includes
tokenization and setup inside the loop. Batch members advance together, so a batch contributes one latency trace but
all requests and output tokens count toward rates. Batches of four and eight have four and three timed traces.

Latencies are nearest-rank p50/p95 in milliseconds. For TTFT and E2E, p95 is the observed maximum. These samples
cannot support a reliable request p99. CPUs and GPU % are mean process-tree core use and system-wide IOAccelerator
utilization. RSS is peak sampled process-tree resident memory. The MLX column gives peak allocator usage. RSS alone
misses device allocations and adding the columns can double-count unified memory. The model runs were serial on a
working laptop. Mini downloads overlapped the Gemma tests.

| Model | Batch | Input | Requests | TTFT | ITL | E2E | RPS | Output/s | CPUs | RSS GiB | GPU % | MLX GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 4-bit | 1 | 128 | 10 | 211.8/222.8 | 41.3/46.4 | 2819.5/2988.8 | 0.352 | 22.55 | 0.37 | 0.7 | 95 | 16.5 |
| Gemma 4-bit | 1 | 512 | 10 | 855.7/952.5 | 41.3/47.0 | 3468.6/3683.2 | 0.285 | 18.25 | 0.33 | 0.7 | 96 | 17.0 |
| Gemma 4-bit | 1 | Fleet | 10 | 3291.8/3499.8 | 41.4/45.4 | 5938.2/6162.0 | 0.170 | 10.85 | 0.31 | 0.7 | 97 | 17.8 |
| Gemma 4-bit | 4 | 512 | 16 | 3184.1/3310.8 | 51.4/57.2 | 6532.1/6648.3 | 0.614 | 39.33 | 0.27 | 0.7 | 98 | 18.9 |
| Gemma 4-bit | 8 | 512 | 24 | 6329.6/6551.5 | 59.0/64.3 | 10171.7/10414.3 | 0.781 | 50.00 | 0.26 | 0.7 | 98 | 21.5 |
| Gemma BF16 | 1 | 128 | 5 | 248.6/256.3 | 139.3/152.2 | 9111.1/9158.2 | 0.110 | 7.02 | 0.23 | 34.0 | 97 | 57.5 |
| Gemma BF16 | 1 | 512 | 5 | 654.1/746.3 | 138.3/150.9 | 9470.3/9656.7 | 0.105 | 6.73 | 0.24 | 34.0 | 98 | 58.0 |
| Gemma BF16 | 1 | Fleet | 5 | 2813.6/2964.7 | 141.7/157.6 | 11914.6/12042.1 | 0.084 | 5.40 | 0.25 | 34.0 | 98 | 58.7 |
| Mini mixed | 1 | 128 | 10 | 119.6/123.1 | 38.7/44.1 | 2595.3/2628.4 | 0.385 | 24.61 | 1.50 | 16.5 | 45 | 16.6 |
| Mini mixed | 1 | 512 | 10 | 321.4/324.8 | 38.7/44.0 | 2797.3/2811.5 | 0.358 | 22.89 | 1.43 | 16.5 | 49 | 17.1 |
| Mini mixed | 1 | Fleet | 10 | 1981.8/2079.6 | 39.5/46.3 | 4487.3/4682.7 | 0.225 | 14.39 | 1.09 | 16.5 | 65 | 17.3 |
| Mini mixed | 4 | 512 | 16 | 914.7/930.8 | 46.0/52.0 | 3855.5/3891.1 | 1.034 | 66.16 | 1.19 | 16.5 | 79 | 19.2 |
| Mini mixed | 8 | 512 | 24 | 1887.0/1898.8 | 56.6/63.3 | 5511.3/5538.8 | 1.448 | 92.70 | 0.96 | 16.5 | 75 | 21.3 |

### Gemma 4 31B via vLLM Metal

The BF16 server completed all 15 timed requests after the earlier memory admission failures. Use vLLM 0.26.0,
vLLM Metal 0.3.0.dev20260806194236, MLX 0.32.0 and MLX-LM 0.31.3. Disable paged attention and prefix caching.
Set eager mode, one sequence, a 3,072-token context and a 3,072-token batch limit. Override the scheduler block
count to 1,024 with block size 16. MLX manages the actual cache internally.

Send pretokenized requests serially to the loopback completions endpoint. TTFT starts before HTTP submission and ends
at first non-empty text. ITL here measures visible event gaps and E2E ends at last text. Include stream drain in rates.
Server usage confirmed 320 generated tokens at each input length, with 315, 315 and 316 visible events respectively.
The server did not expose an MLX peak. Local vLLM lacked Mini's fixed-loop architecture and SGLang was unavailable.

| Model | Batch | Input | Requests | TTFT | ITL | E2E | RPS | Output/s | CPUs | RSS GiB | GPU % | MLX GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma BF16 | 1 | 128 | 5 | 428.0/646.2 | 142.7/189.0 | 9316.0/10415.1 | 0.104 | 6.66 | 0.23 | 6.1 | 97 | — |
| Gemma BF16 | 1 | 512 | 5 | 1604.0/1683.4 | 158.7/185.1 | 11415.6/11988.9 | 0.087 | 5.57 | 0.14 | 6.1 | 98 | — |
| Gemma BF16 | 1 | Fleet | 5 | 6368.7/23258.3 | 156.1/174.6 | 16091.0/32866.4 | 0.048 | 3.10 | 0.34 | 3.6 | 76 | — |

Fleet TTFT ranged from 4.51 to 23.26 seconds. The slowest start came on a 1,860-token prompt. Direct BF16 MLX
processed the same five inputs at 5.40 output tokens/s versus 3.10 via vLLM. Runtime versions, prefill, system load
and timing boundaries differ, so this comparison cannot isolate HTTP overhead.

### Earlier Gemma 4-Bit Run

The earlier run used MLX 0.32.0 and MLX-LM 0.31.3 with the same direct generation protocol. Its 512-token
single-request throughput was close to the retry (18.51 versus 18.25 tokens/s). At batch eight it delivered 33.95
versus 50.00 tokens/s. Keep the runtime version and batch size fixed when comparing changes.

| Device | Batch | Input | Requests | Output each | TTFT | ITL | E2E | RPS | Output/s | CPUs | RSS GiB | GPU % | MLX GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Metal | 1 | 128 | 10 | 64 | 203.6/220.8 | 39.2/43.1 | 2684.3/2726.9 | 0.372 | 23.79 | 0.3 | 1.1 | 96 | 16.5 |
| Metal | 1 | 512 | 10 | 64 | 832.7/888.8 | 40.8/46.5 | 3412.6/3588.1 | 0.289 | 18.51 | 0.3 | 1.1 | 96 | 17.0 |
| Metal | 1 | Fleet | 10 | 64 | 4575.4/5861.9 | 45.1/71.9 | 7478.8/9553.8 | 0.134 | 8.57 | 0.2 | 1.1 | 97 | 17.7 |
| Metal | 4 | 512 | 16 | 64 | 4124.5/4279.3 | 73.8/83.4 | 8757.0/9142.7 | 0.452 | 28.92 | 0.2 | 1.1 | 98 | 18.9 |
| Metal | 8 | 512 | 24 | 64 | 7481.0/7540.4 | 119.2/126.5 | 15066.6/15067.2 | 0.530 | 33.95 | 0.2 | 1.1 | 99 | 21.5 |

### CPU Diagnostic

MLX 0.33.0 loaded 4-bit Gemma on the CPU but the 300-second process limit expired before the 128-token input
warmup returned its first token. The limit includes model loading. The earlier MLX 0.32.0 CPU attempt also failed
to finish a BOS-only warmup in 158 seconds including loading. Neither trial gives a CPU throughput estimate.

Mini stopped in the first CPU warmup. MLX 0.33.0 requires a GPU for the global scale used by the quantized expert
matrix multiply (`gather_qmm`). The mixed-precision Mini measurements above therefore cover Metal only.
