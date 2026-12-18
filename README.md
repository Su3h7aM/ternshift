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

## Serve an OpenAI-compatible API

`ternshift serve` loads one model and answers the OpenAI HTTP API, in the style of llama.cpp's `llama-server`, so a harness or any OpenAI client can use it:

```sh
build/ternshift serve model.gguf --port 8080 --ctx 16384 --alias local
curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi"}],"stream":true}'
```

- Routes: `POST /v1/chat/completions`, `POST /v1/completions` (both with `"stream": true` as Server-Sent Events), `GET /v1/models`, `GET /health`, `GET /props`. With an LFM3-Audio `--mmproj`, `POST /v1/audio/transcriptions`, `POST /v1/audio/speech` and the WebSocket `GET /v1/realtime` (OpenAI Realtime-shaped speech-to-speech session; the router refuses `/v1/realtime` with 501, so connect to the model instance directly).
- The chat template is the model family's own (Qwen4 or LFM3), rendered natively. `testdata/chat` holds golden renderings from the reference Jinja templates. Text from the request never becomes a control token.
- Thinking is returned as `reasoning_content` (`"reasoning_format": "none"` keeps it in `content`). `enable_thinking`, `reasoning_effort` and `preserve_thinking` are accepted at the top level or in `chat_template_kwargs`.
- `tools` work in the OpenAI shape: `<tool_call>` blocks come back as `tool_calls` with `finish_reason: "tool_calls"`, and arguments are typed by the tool's JSON schema.
- Each finished request logs one line to stderr with the prompt tokens (and how many came from the cache) and their speed, and the generated tokens and their speed, like `[model] chatcmpl-... chat: prompt 19 tok (0 cached) in 61 ms = 312.9 tok/s | generated 60 tok in 435 ms = 138.0 tok/s | length`. The same numbers are in every response as `usage` and llama.cpp's `timings` object (`prompt_per_second`, `predicted_per_second`, `cache_n`), which a client can show.
- Requests run one at a time. A prompt that extends the previous one only runs its new tokens. On Qwen4 with Vulkan, a checkpoint at the end of each prompt also lets the next turn of a conversation resume there.
- `--temp`, `--top-k`, `--top-p`, `--repeat-penalty` and `--seed` are defaults that a request can override. `--api-key` (or `TERNSHIFT_API_KEY`) requires `Authorization: Bearer <key>`. The server listens on `127.0.0.1` unless you pass `--host`.

### Several models: router mode

Started without a model file, `ternshift serve` is a router like `llama-server`'s router mode. It starts one `ternshift serve` instance per model, on demand, and forwards each request to the instance named by its `"model"` field, so a client that works with `llama-server` only needs another URL:

```sh
build/ternshift serve --models-dir ~/models --models-preset models.ini --models-max 1 --port 8080
curl -X POST http://127.0.0.1:8080/models/load -d '{"model":"my-model"}'
curl http://127.0.0.1:8080/models
```

- `--models-dir` is searched recursively (hidden directories are skipped). A model is a `.gguf` file named after itself; a split model is its first shard (`name-00001-of-00003.gguf`) named without the shard suffix, and `mmproj*` files are not models. Two files with the same name in different directories get their directory as a prefix (`a/model`). A file with `ngram` in its name is a Qwen4 n-gram table: when it is the only table and the only model of its directory it is passed as `--ngram`, and otherwise (several tables, such as `BF16` and `Q8_0`, or several models) you pick one with `ngram = <path>` in the preset, because the router does not choose between precisions for you. A model can also be a section of the `--models-preset` INI file: keys are `serve` options without the dashes (`c` and `t` are short for `ctx` and `threads`), `[*]` applies to every model, and `model`, `load-on-startup` and `stop-timeout` steer the router. Options on the router's own command line win over the preset and reach every instance.
- `GET /models` (also `/v1/models`) lists each model with its `status` (`unloaded`, `loading` or `loaded`, plus `failed` and `exit_code` after a crash). `POST /models/load` and `POST /models/unload` (`?wait=1` waits for the exit) take `{"model": "<id>"}`. `GET /models/sse` streams status changes. `GET /models?reload=1` picks up new files.
- A chat or completion request without a loaded model starts it and waits (`?autoload=false` or `--no-models-autoload` answers 400 instead). `GET /props?model=<id>` reaches an instance.
- `--models-max` (default 1) bounds the loaded models. A ternshift instance claims the device, so the default is lower than llama.cpp's 4. The least recently used idle model is unloaded to make room. A model that is serving a request is never unloaded.
- Each instance is a separate process on a loopback port, protected by a key only the router knows, so a crash or a GPU failure in one model leaves the router and the other models up. Stopping the router with SIGINT stops them too.
- Not provided: the Hugging Face cache and downloads (`POST /models`, `DELETE /models`), the memory-based unloading of `--models-memory-margin`, and the `llama service` socket.

## Architecture in brief

| Tier | Storage | Role |
|---|---|---|
| L1 | GPU VRAM | hot, performance-critical tensors and resident experts |
| L2 | system RAM | CPU-resident weights, GPU staging, evicted expert slabs |
| L3 | SSD / NVMe | disk-backed weights loaded on demand |

A residency manager promotes and demotes data by access frequency, transfer cost and the current memory budget. For mixture-of-experts models only a few experts are active per token, so hot experts stay in VRAM while the CPU executes cold ones, and promotion never changes which experts the router selects. Ternshift compiles each Bento shader to SPIR-V on first use for the active GPU and reuses unchanged shaders across updates. See [shader packaging and runtime requirements](docs/shaders.md).

## License

MIT, see [LICENSE](LICENSE). `third_party/shokado` keeps its upstream MIT license.
