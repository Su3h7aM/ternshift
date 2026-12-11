# Reference baselines

These are llama.cpp reference measurements from 2026-12-07/08, not ternshift performance results. Host: Ryzen 7 5700X (8C/16T), 31 GiB RAM, RX 580 Polaris 10 with 8192 MiB VRAM. Vulkan desktop idle use was about 997–1056 MiB. Benchmark runs used llama.cpp build 13023 (`78c06833d`), `-p 512 -n 128 -r 3`, CPU `-t 8`, and a 0.2 s VRAM sampler. Values are mean ± run standard deviation.

## Throughput targets

| Model / mode | Prompt processing, tok/s | Generation, tok/s | Peak RSS | Peak VRAM |
|---|---:|---:|---:|---:|
| LFM3 Q4_K_S CPU, `-ngl 0 -t 8` | 305.10 ± 1.24 | 34.73 ± 0.68 | 1142 MiB | 1459 MiB |
| LFM3 Q4_K_S Vulkan, `-ngl 99` | 1046.63 ± 16.73 | 135.47 ± 0.24 | 1135 MiB | 2281 MiB (Δ1284 MiB) |
| LFM3 Polaris-4K CPU | 281.29 ± 20.60 | 34.28 ± 0.92 | 1157 MiB | 1475 MiB |
| LFM3 Polaris-4K Vulkan | 1039.10 ± 10.12 | 135.23 ± 0.11 | 1147 MiB | 2293 MiB (Δ1296 MiB) |
| Qwen4 CPU, `-ngl 0 -t 8` | 141.62 ± 2.50 (pp512) | 9.75 ± 0.05 | 21954 MiB | 1938 MiB |
| Qwen4 hybrid, `-ngl 99 -ncmoe 36` | 169.24 ± 2.79 (pp512); 69.02 ± 1.52 (pp128) | 20.69 ± 0.05 (tg128); 20.49 ± 0.18 (tg32) | 21753 MiB | 5794 MiB (Δ4797 MiB) |

Qwen4 CPU pp128 is substantially slower than pp512: 24.74 ± 0.19 tok/s in the combined run, 55.88 ± 3.52 standalone. Always record prompt size. Qwen4's 31.82 GiB model is mmap-backed and partly disk-fed on this 22 GiB-available host; RSS approached 22 GiB without swap growth. Its max-fit probe at `-ncmoe 33` reached 6836 MiB VRAM and leaves little desktop headroom; `-ncmoe 36` is the measured hybrid target.

TTFT reference for `/completion`, `n_predict=32`, prompt about 500 tokens, `-fa off`: LFM3 Q4_K_S CPU 1782 ms / 34.8 tok/s; Vulkan 517 ms / 111.0 tok/s; Qwen4 CPU 6916 ms / 9.8 tok/s; Qwen4 hybrid 3599 ms / 19.2 tok/s. TTFT and llama-bench generation use different run protocols and should not be compared as one measurement.

## Perplexity targets

| Model / mode | PPL | Wall | Peak RSS |
|---|---:|---:|---:|
| LFM3 Q4_K_S CPU | **8.8788 ± 0.76593** | 7.1 s | 1268 MiB |
| LFM3 Polaris-4K CPU | **8.9271 ± 0.77208** | 7.0 s | 1280 MiB |
| Qwen4 hybrid `-ngl 99 -ncmoe 36` | **3.7869 ± 0.27851** | 31.7 s | 21759 MiB |

Reference corpus: 1728 words / 10,344 bytes; 2195 LFM3 tokens or 2142 Qwen4 tokens. Evaluation used context 512, three chunks, batch and ubatch 512, eight CPU threads, `-fa off`.

## Tokenizer fixtures

Both LFM3 variants use the same 128000-token `gpt2/lfm2` tokenizer and produce identical IDs. Qwen4 uses 248320-token `gpt2/qwen4`; all three observed models disable BOS insertion.

| Prompt | LFM3 Q4_K_S / Polaris-4K | Qwen4 |
|---|---|---|
| p1, Portuguese question | 15 tokens | 13 tokens |
| p2, Python Fibonacci | 24 (last ID 514, `)\n`) | 26 |
| p3, fox and rocket | 13 | 16 |
| p4, leading spaces, tabs and blank lines | 8 | 7 |
| p5, parsed special-token text | 10 | 16 |
| p5 with special parsing disabled | 33 | 36 |

Selected exact IDs: LFM3 p1 `[38513,519,20,12511,9,11448,1304,107100,14915,13086,854,41267,1760,1434,22]`; p2 `[3162,8474,7946,4673,360,1288,316,787,316,927,229,26,3080,8474,7946,21,25,17,1510,8474,7946,21,26,514]`. Qwen4 p1 `[41304,1886,11,27429,0,17467,2295,235635,19820,945,68825,209510,13]`; p2 `[727,15336,1393,1590,198,262,460,307,413,307,361,220,17,745,15336,1393,12,16,8,478,15336,1393,12,17,8,198]`. Full arrays and special-token IDs are retained in `testdata/baselines/tokens.txt`.

Special IDs used by fixtures: LFM3 BOS 124894 `<|startoftext|>`, EOS 124900 `<|im_end|>`, pad 124893 `<|pad|>`, `<|im_start|>` 124899, `<think>` 124901. Qwen4 EOS 248046 `<|im_end|>`, pad 248044 `<|endoftext|>`, `<|im_start|>` 248045, `<think>` 248068; tokenizer has no BOS ID.

## Logits fixtures and verification rules

Saved logits were generated with `llama-debug --save-logits` and `-fa off`. `logits_summary.txt` reports these first-token references:

| Fixture | Prompt tokens | Last prompt ID | Argmax | Top-1 minus top-2 |
|---|---:|---:|---:|---:|
| LFM3 Q4_K_S c1 | 15 | 22 | 480 | 0.0110 (unstable near-tie) |
| LFM3 Q4_K_S c2 | 24 | 17 | 1510 | 3.4177 |
| LFM3 Polaris-4K c1 | 15 | 22 | 124900 (EOS) | 0.7099 |
| LFM3 Polaris-4K c2 | 24 | 17 | 1510 | 2.9514 |
| Qwen4 hybrid c1 | 13 | 13 | 271 | 2.0795 |
| Qwen4 hybrid c2 | 25 | 8 | 271 | 1.3975 |

Apply these three verification rules:

1. **Pin flash attention.** Set `-fa off` or `-fa on` explicitly in every reference command. Tool defaults differ: on Polaris c2, completion with `-fa on` and server with `-fa off` produced different continuations.
2. **Control the final newline.** `llama-completion -f` and `llama-debug -f` strip a trailing newline; server completion and `llama-tokenize` preserve it. The byte changes prompt tokenization and subsequent logits. Canonical c1/c2 files have no trailing newline.
3. **Compare logits, not long greedy strings.** Use the saved `logits/*.bin` files and KL divergence (`llama-perplexity --kl-divergence --kl-divergence-base ...`) for regression checks. Do not use print-only `eval-callback` or unstable 64-token c1 greedy output as the acceptance reference. LFM3 Q4_K_S c1's top two logits differ by only 0.011; c2 has a stable 3.4-logit gap.

Reference artifacts: `testdata/baselines/` (`ppl_corpus.txt`, `tokens.txt`, `logits_summary.txt`, `prompts/`) and `logits/<tag>/*.bin` in the cache directory described below. Perf repeatability was typically ±0.5% for generation; VRAM should be compared as a delta because compositor idle use moves by about 1 GiB.

## Where the fixtures live

Two halves, resolved the same way in every quality test (`src/model/quality_fixtures_test.odin`):

| Half | Location | Regenerated by |
|---|---|---|
| Prompts, corpus, token ids, logits summary | `testdata/baselines/`, committed | `tools/gen_baselines.sh` |
| Saved logits (`logits/<tag>/*.bin`) and the optional Qwen4 CPU mirror | `${TERNSHIFT_BASELINES:-${XDG_CACHE_HOME:-$HOME/.cache}/ternshift/baselines}`, never committed | `tools/gen_baselines.sh` |

A relative `TERNSHIFT_BASELINES` is ignored, like `XDG_CACHE_HOME`. With neither variable set and no `HOME`, the root falls back to `/tmp/ternshift/baselines`.

`tools/gen_baselines.sh [all|lfm3|qwen]` rewrites the cache directory and the derived text fixtures with the exact command lines above (`-fa off`, `-t 8`, `-c 512`, `-n 1` for one saved row, prompts without a trailing newline). The `qwen` half runs the 31.82 GiB model as the measured hybrid (`-ngl 99 -ncmoe 36`), so it needs the GPU and about 22 GiB of RAM and belongs on an idle machine; `lfm3` is CPU-only and takes about a minute. Overrides: `TERNSHIFT_LLAMA_BIN`, `TERNSHIFT_LFM3_MODELS`, `TERNSHIFT_QWEN4_MODEL`, `TERNSHIFT_BASELINE_THREADS`.

Tests that cannot find a fixture print one line, `SKIPPED: <fixture>: fixture missing at <path>; run tools/gen_baselines.sh`, instead of returning silently. Set `TERNSHIFT_REQUIRE_FIXTURES=1` to turn those skips into failures in a gate that must run the quality tests for real. The LFM3 and Qwen4 parity tests keep their own opt-in gates (`TERNSHIFT_TEST_LFM3_VK_FULL=1`, `TERNSHIFT_TEST_QWEN4_FULL=1`) and still need the model files under `$TERNSHIFT_MODEL_DIR`.

## 2026-12-09 stock voltage, Qwen4 new revision

Partial baseline. At 09:56:52 BRT the RX 580 stopped responding during llama.cpp's LFM3 long-context prefill. The kernel logged compute and graphics ring timeouts and repeated `GPU reset end with ret = -19`. Sysfs stopped reporting an active clock state. The run produced zero timed decode windows. The Qwen4 comparative runs had yet to start.

Ternshift `2c2c4943` ran on the RX 580 with `--device vk --profile performance --threads 8`, Odin `-o:speed -microarch:native -no-bounds-check`, and `TERNSHIFT_NO_DISK_CACHE=1`. llama.cpp build 13024 (`808675694`) used a Release Vulkan build (`-O3`, `GGML_NATIVE=ON`), eight threads, mmap, flash attention off, and all LFM3 layers offloaded. The short comparator harness used llama.cpp's library with the same sequential token IDs, one warmup and three timed repetitions, a cleared context before decode, and greedy argmax. Both requested context 640 for LFM3 short and 16384 for long. llama.cpp rounded 640 to 768 internally.

The Qwen4 input was `Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf` (22,655,508,576 bytes, modified December 9 at 08:08 BRT) with shard 2 (11,520,258,240 bytes). LFM3 used `LFM3-1.7B-BR-Q4_K_S.gguf` (1,056,038,144 bytes). The Ryzen 7 5700X desktop had KWin Wayland, Waterfox, Zen, T3 Code, and btop running. The launch snapshots showed 89–98% CPU idle and 0–2% GPU busy, except the Qwen4 exact pp512/tg128 run, which started at 58% CPU idle while Colab and Odin processes were active.

Peak RSS is process high-water RSS. Peak VRAM is system-wide AMDGPU VRAM sampled every 200 ms, with the increase from each run's prelaunch reading in parentheses. Sysfs showed automatic power management and a top core state of 1366 MHz at 1150 mV. The most common active core/memory states were 1366/2000 MHz for Qwen4 throughput and ternshift LFM3 long decode, 1366/1000 MHz for Qwen4 PPL, and 1300/2000 MHz for LFM3 short runs.

| Model and engine | Prompt, tok/s | Decode, tok/s | Peak RSS, MiB | Peak VRAM, MiB | Model cache at launch |
|---|---:|---:|---:|---:|---|
| Qwen4 ternshift exact | pp128 123.72 ± 18.24 | tg64 21.36 ± 1.41 | 7329 | 7253 (+6052) | 0.07% / 0.00% |
| Qwen4 ternshift exact | pp512 236.33 ± 23.83 | tg128 18.35 ± 1.18 | 12821 | 7256 (+6019) | 72.64% / 0.01% |
| Qwen4 ternshift fast | pp128 128.24 ± 11.55 | tg64 21.46 ± 1.72 | 10363 | 7243 (+6016) | 93.38% / 0.00% |
| Qwen4 ternshift fast | pp512 258.94 ± 10.32 | tg128 19.50 ± 2.18 | 14696 | 7289 (+6060) | 95.39% / 0.14% |
| LFM3 ternshift cold | pp512 1096.79 ± 31.43 | tg128 134.81 ± 0.51 | 112 | 2314 (+1132) | 0% |
| LFM3 ternshift warm | pp512 1111.06 ± 5.03 | tg128 136.33 ± 0.27 | 112 | 2328 (+1136) | 100% |
| LFM3 llama.cpp warm | pp512 940.02 ± 13.35 | tg128 124.83 ± 0.53 | 1139 | 2514 (+1322) | 100% |
| LFM3 ternshift long | pp9622 924.37 | tg6378 59.60 | 113 | 2708 (+1505) | 100% |

Short-run rates are means ± sample standard deviations. Qwen4 cache percentages are `fincore` residency by shard. These initial Qwen4 rows have different cache residency and should be rerun from the same starting cache state before comparing accuracy modes or engines.

| Qwen4 engine and mode | PPL | Evaluation time, s | Peak RSS, MiB | Peak VRAM, MiB | Model cache at launch |
|---|---:|---:|---:|---:|---|
| ternshift exact | 3.7565 ± 0.27564 | 22.37 | 15274 | 7265 (+6029) | 77.73% / 0.00% |
| ternshift fast | 3.7880 ± 0.27974 | 20.32 | 15421 | 7278 (+6078) | 79.84% / 0.04% |

PPL used `testdata/baselines/ppl_corpus.txt`, context 512, three chunks, and 765 scored tokens out of 2142 corpus tokens.

LFM3's long run started with an identical 9622-token prompt on both engines, verified by comparing every prompt ID. The planned 6378 measured decode steps bring the context to 16000 tokens. The temporary ternshift timing build continued through EOS without changing argmax and logged each decode window. llama.cpp was configured to do the same. Neither harness applied repetition or presence penalties. The earlier 49.4 versus 81.4 tok/s result was over a longer decode interval and remains unconfirmed by this matched run.

| LFM3 decode steps | ternshift, tok/s | llama.cpp, tok/s |
|---|---:|---:|
| 0–1000 | 68.00 | — |
| 1000–2000 | 64.32 | — |
| 2000–3000 | 61.44 | — |
| 3000–4000 | 58.78 | — |
| 4000–5000 | 56.28 | — |
| 5000–6000 | 53.99 | — |
| 6000–6378 | 52.60 | — |

Raw logs, commands, prompt, timing harness, and kernel reset messages are saved locally under `$XDG_STATE_HOME/ternshift/2026-12-09-stock-voltage/`.

### Integrated battery on `e860000`

The RX 580 battery stopped at the first real-model correctness gate. The prepared candidate and reference (`0ef1237`) builds passed CPU compilation and shader validation with `-o:speed -microarch:native -no-bounds-check`. GPU execution reached only the candidate correctness checks.

| Correctness check | Result |
|---|---|
| Synthetic split prefill, first decode, and QSA, packed F16 KV | 4 tests passed |
| Synthetic split prefill, first decode, and QSA, FP32 KV | 4 tests passed |
| Fused shader and long QSA rank parity | 2 tests passed |
| Real Qwen4 Balanced rollback after accepting the first token | Failed. Maximum absolute logit difference 0.7961955 against a tolerance of 0.00001. Argmax matched for this probe. |
| Real Qwen4 Balanced prose, speculative versus sequential | Failed. 18 of 32 token IDs differed, starting at zero-based step 13 (750 versus 15530). |

The real-model test started with zero resident bytes in both Qwen4 shard files, 97.9% CPU idle, and 0% median GPU busy over the preflight window. KWin, T3 Code, btop and other desktop processes were running. Peak system-wide GPU allocation reached 6694 MiB. The monitor recorded no zero clocks, fence stop, or kernel fault. It terminated the test after the assertions above.

The integrated A/B throughput, PPL, context sweeps, staging-fence profiles, three-engine comparison, and full GPU test and ASan suites remain pending. The Strata HIP executable built for gfx803, and the converted Qwen4 model passed CPU geometry validation. The conversion rounds 302 dense tensors to BF16. Strata rejected LFM3 at its architecture guard. No llama.cpp or Strata long prefill ran.

Evidence is in `$XDG_STATE_HOME/ternshift/2026-12-09-stock-voltage/battery-e860000-final/`, including `summary.md` and `w17p-real-model-prefill-verify.{out,err}`.

### Rerun on `96eddb6`

RX 580 at stock voltage, Performance profile, eight CPU threads and `-o:speed -microarch:native -no-bounds-check` for Ternshift. The short rows use an identical 512-token prompt, context capacity 768, greedy sampling, and one timed run after a warmup. Both Ternshift Qwen4 runs launched with 20.08 GB of the original shards resident. The LFM3 file was fully resident. Strata used the converted Qwen4 pack, FP16 KV, and 128-token prefill chunks. It counted 511 tokens in prefill and 129 in decode because it processes the last prompt token in its decode window. It accepted zero drafts. Strata's working files differ from Ternshift's GGUF mappings, so their OS page-cache residency is not directly comparable.

| Model and engine | Prefill tok/s | Decode tok/s | Peak VRAM MiB | Peak RSS MiB | Mean GPU W | Whole-run J/token |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 Ternshift `0ef1237` | 160.41 | 23.62 | 7344 | 5767 | 115.07 | 1.72 |
| Qwen4 Ternshift `96eddb6` | 218.35 | 23.24 | 7343 | 5759 | 120.91 | 1.65 |
| Qwen4 Strata gfx803 | 124.11 | 24.03 | 8160 | 19444 | 88.45 | 3.11 |
| LFM3 Ternshift `0ef1237` | 1053.66 | 129.60 | 1798 | 124 | 135.29 | 0.38 |
| LFM3 Ternshift `96eddb6` | 1055.03 | 129.45 | 1786 | 124 | 135.28 | 0.38 |

At 32,000 prompt tokens and 104 decode forwards with 1,500 matched expert slabs, Qwen4 prefill improved from 111.35 to 185.70 tok/s and decode improved from 15.28 to 17.70 tok/s. System-wide VRAM peaked at 6815 MiB on `0ef1237` and 6699 MiB on `96eddb6`. The separate profiled runs recorded maximum decode fence waits of 4.73 ms and 4.75 ms. Per-shader rows were empty. The 32K final-prefill row differed in top-1 and had KL divergence of 0.5202 nats on this prompt. The first-decode rows followed independently chosen tokens after that divergence, which makes their KL unsuitable for a matched-input comparison.

| Teacher-forced corpus | `0ef1237` PPL | `96eddb6` PPL | Change | KL nats/token | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| Qwen4 exact | 3.7684 | 3.7784 | +0.27% | 0.010578 | 733/765 |
| Qwen4 fast | 3.8193 | 3.8112 | −0.21% | 0.009315 | 748/765 |
| LFM3 exact | 8.8767 | 8.8767 | 0.00% | 0 | 765/765 |

The real-model speculative verifier matched all 32 top-1 predictions per code/prose fixture in both profiles. PPL changed by −1.69% for code and +2.02% for prose. The 1K and 8K speed matrices completed. The 33-token ChatML smoke test ran at 17.74 tok/s plain and 15.11 tok/s with MTP. T3 Code, KWin, btop and other desktop processes stayed open. The monitor recorded no hardware stop conditions. The shortened run omitted llama.cpp, the remaining profile benchmarks, and the full GPU test and ASan suites.

The run report is saved at `$XDG_STATE_HOME/ternshift/2026-12-09-stock-voltage/battery-96eddb6/summary.md`, alongside the commands, cache residency, clock samples, and per-case logs.

## Ternshift agent-context baseline, 2026-12-10

## Bento LFM3 checkpoint, 2026-12-11

Ternshift `c562df41` on the RX 580 used the archived LFM3-1.7B-BR Q4_K_S agent prompts, a warm model page cache and pipeline cache, Performance, greedy sampling, and `-o:speed -microarch:native -no-bounds-check`. The two uninstrumented repetitions at each length generated 256 IDs and timed 255 decode tokens. Both repetitions matched every generated ID at each length.

| Rendered prompt | Context capacity | Prefill tok/s | Decode tok/s | TTFT | Prefill submit max/p99 | Decode submit max/p99 |
|---|---:|---:|---:|---:|---:|---:|
| 2,124 | 4,096 | 1,090.60 | 128.44 | 1.948 s | 45.68/45.68 ms | 41.76/41.76 ms |
| 32,805 | 41,828 | 607.65 | 98.03 | 53.988 s | 46.35/44.04 ms | 42.81/42.81 ms |

Submission timing comes from separate instrumented runs. The manual GPU profile specified 1,340 MHz at 1,080 mV, 2,000 MHz memory, and a 160 W cap. Sampled mean core clock and power were 1,310 MHz and 138.13 W at 2K, and 1,316 MHz and 142.77 W at 32K.

### Landing comparison

The RX 580 landing run compared `810d4826` with `c562df41` using the same model, archived prompts, build flags, and warmed caches. Performance throughput is the mean of two uninstrumented runs per revision. Balanced throughput comes from one instrumented run per revision.

| LFM3 workload | Prefill tok/s, main → head | Decode tok/s, main → head | TTFT, main → head |
|---|---:|---:|---:|
| Performance 2K | 1,036.23 → 1,109.02 | 112.87 → 128.48 | 2.050 → 1.916 s |
| Performance 32K | 231.49 → 612.73 | 31.39 → 98.07 | 141.715 → 53.542 s |
| Balanced 2K | 636.27 → 432.85 | 107.13 → 117.67 | 3.339 → 4.907 s |

All 256 generated IDs matched across the Performance repeats and revisions at each context. The Balanced streams also matched across revisions. Balanced prefill throughput fell 32.0% as the submission count rose from 204 to 402. The maximum prefill GPU submission fell from 17.31 to 12.83 ms.

| Balanced 2K latency | Main max / p99 | Head max / p99 |
|---|---:|---:|
| Prefill GPU submission | 17.31 / 16.78 ms | 12.83 / 12.83 ms |
| Decode GPU submission | 18.29 / 18.29 ms | 8.52 / 8.52 ms |
| Maximum fence wait | 18.99 ms | 13.13 ms |

Memory held at 2,000 MHz in all landing samples. The mean of the two runs' sampled core clocks and powers was 1,328 → 1,324 MHz and 138.44 → 139.89 W at 2K, and 1,338 → 1,323 MHz and 125.86 → 145.57 W at 32K.

The instrumented head-only Qwen4-35B-A3B GSQ-RCO IQ3_XXS smoke run used Performance with MTP 3. It processed 1,982 prompt tokens at 51.52 tok/s, timed 63 decode tokens at 20.03 tok/s, and reached first token in 38.471 s. It accepted 6 of 10 drafts. Prefill submission max/p99 was 71.73/23.07 ms, and decode was 7.01/2.49 ms. The first shard was partly resident before this run, so these figures describe the smoke test conditions.

### Balanced LFM3 prefill retune

The Balanced retune starts with up to 64 rows, submits three layers at a time, and adapts toward a 15 ms target. The RX 580 comparison used the same model, clocks, build flags, and warm caches as the landing comparison. Throughput is the mean of two uninstrumented runs per arm against `8546354e`. The archived prompts rendered to 2,124 and 8,129 tokens. All runs generated the same 256 token IDs at each prompt length.

| Balanced LFM3 workload | Prefill tok/s, old → retuned | Decode tok/s, old → retuned | TTFT, old → retuned |
|---|---:|---:|---:|
| 2K | 504.38 → 684.74 | 126.75 → 126.79 | 4.212 → 3.102 s |
| 8K | 446.34 → 620.80 | 115.26 → 114.53 | 18.213 → 13.103 s |

| Instrumented submission max/p99 | Old | Retuned |
|---|---:|---:|
| 2K prefill | 12.98/12.98 ms | 14.43/14.43 ms |
| 2K decode | 8.85/8.85 ms | 8.60/8.60 ms |
| 8K prefill | 18.54/15.73 ms | 15.08/15.08 ms |
| 8K decode | 9.44/9.44 ms | 9.27/9.27 ms |

The instrumented 2K retune reached 593.60 prefill tok/s against 432.80 on `8546354e` and 636.27 on `810d4826` in the earlier landing run. The 8K synchronization-validation run peaked at 15.15 ms GPU submission time and 15.55 ms fence wait.

The uninstrumented runs sampled 1,340 MHz core and 2,000 MHz memory throughout. Mean sampled power was 130.71 → 134.55 W at 2K and 129.98 → 138.01 W at 8K. In a separate 8K Wayland presentation check at 75 Hz, p99 frame gaps were 13.344 → 13.345 ms, and maximum gaps were 26.679 → 26.677 ms. About 0.55% of gaps exceeded 1.5 refresh intervals in each run.

### Combined landing, Balanced 8K

The combined `74b0252` landing compared with pre-landing main `810d4826` on the 8,129-token LFM3 prompt. These are means of two uninstrumented runs per revision, with identical 256-token output streams. Core and memory clocks held at 1,340 and 2,000 MHz. Mean sampled power was 137.49 → 139.04 W.

| Balanced 8K LFM3 | Main | Combined head |
|---|---:|---:|
| Prefill tok/s | 687.81 | 631.38 |
| Decode tok/s | 74.51 | 115.17 |
| TTFT | 11.819 s | 12.875 s |

A separate instrumented pair recorded prefill GPU submission max/p99 of 19.06/19.06 → 15.11/15.11 ms and decode of 27.34/27.34 → 9.21/9.21 ms. Prefill throughput in that pair was 607.83 → 441.77 tok/s. The plain comparison establishes the 8.2% prefill slowdown alongside the 54.6% decode gain. The combined head spent 99.61% of prefill wall time on GPU work in the instrumented run.
