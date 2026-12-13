# Ternshift

**Adaptive inference. Hardware-aware by design.**

Ternshift is a local LLM inference engine written in Odin. It runs GGUF models on native CPU kernels and Vulkan compute, with a software-managed memory hierarchy (VRAM, system RAM, disk) so models larger than VRAM still run on consumer hardware without taking over the machine.

> Run the model. Keep your machine yours.

Status: pre-release. The engine runs two model families, LFM3 and Qwen4 (35B-A3B, mixture of experts). Interfaces, flags and file names can still change.

## What it does

- **Hybrid execution.** Dense layers and resident experts run on the GPU, the rest on the CPU, with expert slabs promoted and evicted by access pattern over an asynchronous transfer ring.
- **Weights run as stored.** The engine never requantizes, downcasts or converts a weight at load or run time. Precision changes are opt-in CLI flags (for example `--accuracy fast` for Q8_0 router tables).
- **Two resource profiles.** `balanced` (default) uses as much of the machine as it can without freezing the desktop: low scheduling and I/O priority, short GPU submissions, memory sized from what is free. `performance` takes the whole machine.
- **Speculative decoding.** Prompt-lookup drafting (`--draft N`) for LFM3 and the model's own multi-token-prediction head (`--mtp N`) for Qwen4; every drafted token is verified by the target model.
- **Observability.** `--metrics`, `--metrics-json` and `--profile-vk` report prefill and decode speed, submission timing, residency and GPU time per shader.

## Requirements

- Linux on x86-64 (the CPU kernels use AVX2/FMA when available).
- A Vulkan 1.2+ compute-capable GPU and driver (RADV, tested on an RX 580 / Polaris; other devices are selected by enabled features and limits, never by name). `ternshift devices` lists what the engine sees.
- [mise](https://mise.jdx.dev), the Odin compiler (nightly) and `clang` for building. Tests and optional shader precompilation use `spirv-val` from SPIRV-Tools. `mise run eval` also needs `jq`, `curl` and Bubblewrap.

## Build

```sh
mise run shaders           # optional precompilation for tests (Vulkan 1.2)
mise run build --release --vulkan-version 1.3  # optional precompilation for 1.2, 1.3 or 1.4
mise run build --release   # single executable with embedded Bento and shaders (-o:speed -microarch:native)
mise run build             # debug binary with bounds checks: build/ternshift-debug
```

## Run

```sh
build/ternshift devices
build/ternshift inspect model.gguf
build/ternshift run model.gguf --prompt "Explain stable sorting." --max-tokens 256
build/ternshift run model.gguf --chat --device vk --profile performance --ctx 4096
build/ternshift bench model.gguf --pp 512 --tg 128
build/ternshift perplexity model.gguf --file testdata/baselines/ppl_corpus.txt
```

Useful `run` options: `--device auto|vk|cpu`, `--profile balanced|performance`, `--ctx N`, `--threads N`, `--temp`, `--top-k`, `--top-p`, `--seed`, `--draft N` (LFM3, 1 to 4), `--mtp N` (Qwen4), `--metrics`. `ternshift --help` lists every command and option.

Qwen4 models ship a trunk GGUF plus a separate ngram table. Pass the first shard of a split model and the sibling shards open with it, or pass the second file explicitly:

```sh
build/ternshift inspect ./trunk-00001-of-00002.gguf --ngram ./tables/ngram.gguf
```

## Models and formats

- **Families:** LFM3 (CPU or whole-model Vulkan executor) and Qwen4-35B-A3B (hybrid CPU + Vulkan MoE executor). Architecture-specific notes: [LFM3](docs/lfm3_spec.md), [Qwen4](docs/qwen4_spec.md), [Qwen4 MTP](docs/qwen4_mtp_spec.md).
- **Matrix weights:** CPU and Vulkan kernels read [31 stored dtypes](src/tensor/dtype.odin), including F32, F16, BF16, F8_E4M3, Q4_0, Q8_0, K-quants, IQ, TQ, MXFP4 and NVFP4. A GGUF can mix formats across matrices. Each model loader still checks tensor shapes and [block alignment](docs/quant_spec.md). Qwen4 auxiliary tensors have their own dtype requirements.
- **Where to get models:** a GGUF matching a supported architecture from Hugging Face, or one you quantized yourself.

## Testing

A synthetic LFM3 fixture mixes all 31 matrix dtypes and passed the logits checks on CPU and Vulkan. The shared Vulkan gather, GEMM and GEMV tests compare each dtype against the CPU.

```sh
mise run check            # strict type check and style gates for every package
mise run test             # fast unit tests; no model files needed
mise run test --asan      # the same under AddressSanitizer (pointer and allocator changes)
mise run test --models    # also the integration tests that load real models on the GPU
mise run eval model.gguf  # fixed task evaluation (see docs/task-evals.md)
```

`mise run test` needs no model file: the integration tests that read a real GGUF print a one-line `SKIPPED:` message and pass. `mise run test --models` runs them, built with `-o:speed -microarch:native` because debug inference is far too slow, and needs `TERNSHIFT_MODEL_DIR`. Layout:

```text
$TERNSHIFT_MODEL_DIR/
  LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Q4_K_S.gguf
  Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
  Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf
```

The optional Q8_0 draft test looks for `Minico-M2-1.7B-Q8_0.gguf` directly under `TERNSHIFT_MODEL_DIR` and skips if absent. The lookup lives in `src/modeldir`.

Quality tests compare against llama.cpp reference fixtures: small ones are committed in `testdata/baselines`, large ones are generated by `scripts/baselines` into `TERNSHIFT_BASELINES` or the XDG cache.

## Environment

| Variable | Use |
|---|---|
| `TERNSHIFT_MODEL_DIR` | root of local GGUF files for integration tests and benchmark drivers |
| `TERNSHIFT_BASELINES` | directory of generated quality fixtures (default `$XDG_CACHE_HOME/ternshift/baselines`) |
| `TERNSHIFT_NO_DISK_CACHE=1` | do not read or write the on-disk caches (SPIR-V, Vulkan pipelines, saved residency profile; default location `$XDG_CACHE_HOME/ternshift`) |
| `ODIN_TEST_THREADS` | test threads; use 1 for deterministic runs |

## Benchmarks and documentation

Benchmark protocol: matched conditions, Performance profile when comparing engines, GPU cooled to a fixed start temperature, decode numbers labeled with the decoding mode (see [AGENTS.md](AGENTS.md)). Metrics collection: [docs/performance-metrics.md](docs/performance-metrics.md); task evaluations: [docs/task-evals.md](docs/task-evals.md); reference fixtures: [docs/baseline_metrics.md](docs/baseline_metrics.md).

Design references: [shaders and kernel layout](docs/shaders.md), [Bento capability matrix](docs/bento/capability-matrix.md), [Vulkan notes](docs/odin_vulkan_notes.md), [decode buffer ownership](docs/qwen4-decode-buffer-audit.md). Contributor rules (Odin style, gates, weights as stored, shared kernels) are in [AGENTS.md](AGENTS.md).

## Architecture in brief

| Tier | Storage | Role |
|---|---|---|
| L1 | GPU VRAM | hot, performance-critical tensors and resident experts |
| L2 | system RAM | CPU-resident weights, GPU staging, evicted expert slabs |
| L3 | SSD / NVMe | disk-backed weights loaded on demand |

A residency manager promotes and demotes data by access frequency, transfer cost and the current memory budget. For mixture-of-experts models only a few experts are active per token, so hot experts stay in VRAM while the CPU executes cold ones, and promotion never changes which experts the router selects. Ternshift compiles each Bento shader to SPIR-V on first use for the active GPU and reuses unchanged shaders across updates. See [shader packaging and runtime requirements](docs/shaders.md).

## License

MIT, see [LICENSE](LICENSE). `third_party/shokado` keeps its upstream MIT license.
