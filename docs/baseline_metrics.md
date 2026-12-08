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
