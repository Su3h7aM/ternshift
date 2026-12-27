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
mise run build --release   # single executable with embedded Bento and shaders (-o:speed -lto:thin -microarch:native)
mise run build --release --microarch x86-64-v3   # a binary to share: any CPU with AVX2 runs it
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

Useful `run` options: `--device auto|vk|cpu`, `--profile balanced|performance`, `--ctx N`, `--threads N`, `--temp`, `--top-k`, `--top-p`, `--seed`, `--lora adapter.gguf`, `--draft N` (LFM3, 1 to 4), `--mtp N` (Qwen4), `--metrics`. `ternshift --help` lists every command and option.

`--lora` accepts one GGUF LoRA adapter (`general.type=adapter`, `adapter.type=lora`, `adapter.lora.alpha`) and keeps it for the process lifetime on the selected backend. CPU LFM3 and Qwen4 add the decoded F32 deltas in the CPU forward paths and accept every adapter operand dtype with an exact dense F32 decoder, including F32, F16, BF16, Q4_K and Q8_0. Qwen4 CPU supports the linear router target `blk.N.ffn_gate_inp.weight` (delta in FP32 to the router logits before softmax and top-k), canonical rank-3 routed-expert targets (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, applying per-expert A/B only to router-selected experts before SwiGLU and the final weighted combine in token, prefill, batch and verify), HC linear targets (`blk.N.hc_attn/ffn_down`, `_inject`, `_down_inject`, `_up`, `output_hc_down/up`), and the MTP draft block's attention, indexer, router, shared-expert gate/up/down, HC and routed-expert projections plus its `nextn.eh_proj`, `nextn.hc_head_down` and `nextn.hc_head_up` head projections. HC deltas are added after the base projection and before the `1/streams` scale and SiLU/sigmoid, split down/inject targets map to their row slices of a fused `hc_*_down_inject` base, and HC norms, recurrent state parameters and convolutions are rejected. Packed rank-2 PEFT/Unsloth routed-expert layouts are rejected because GGUF carries no `lora_B_layout` metadata. Vulkan LFM3 uploads F32, F16, BF16, Q4_K or Q8_0 operands (quantized operand rows contain whole device blocks; Q8_0 34-byte blocks are repacked to the 36-byte GPU layout and Q4_K superblocks are uploaded unchanged) and applies them through the shared delta kernels to `output.weight` and per-layer attention (`attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_output`), dense FFN (`ffn_gate`, `ffn_up`, `ffn_down`) and ShortConv (`shortconv.in_proj`, `shortconv.out_proj`) projections, including the fused single-token gate/up and ShortConv in_proj paths; other operand dtypes fail explicitly. Vulkan Qwen4 uses the same kernels for F32, F16, BF16, Q4_K and Q8_0 operands (Q8_0 34-byte blocks are repacked to the 36-byte GPU layout; Q4_K superblocks are uploaded unchanged) for 23 dense per-block targets (`attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out` on recurrent blocks; `attn_q`, `attn_k`, `attn_v`, `attn_output`, `indexer.q_proj`, `indexer.k_proj` on full-attention blocks; `ple_key`, `ple_value` on blocks with per-layer embeddings; `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`; the linear router `ffn_gate_inp`; and HC `hc_attn_down`, `hc_attn_inject`, `hc_attn_down_inject`, `hc_attn_up`, `hc_ffn_down`, `hc_ffn_inject`, `hc_ffn_down_inject`, `hc_ffn_up`), canonical rank-3 routed-expert targets on trunk blocks (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`), the output head (`output.weight`, `output_hc_down`, `output_hc_up`), and the three MTP head projections (`blk.<mtp>.nextn.eh_proj`, `nextn.hc_head_down`, `nextn.hc_head_up`) when the loaded base declares an MTP draft block. On Vulkan Qwen4 the router delta is added to the F32 logits before softmax/top-k in decode, prefill, batch and verify; an incompatible `--accuracy fast` Q8_0 router (or the BF16 router experiment) is suspended while a router LoRA is active, and routes that stay on the host use the same decoded operands for the exact F32 fallback. Routed-expert targets keep one immutable device buffer per expert and apply only to selected experts on the GPU, with the same decoded operands used for host fallback. Both Vulkan backends require push descriptors. Vulkan Qwen4 adapters also need the GPU dense trunk executor, and shared-expert targets need the GPU shared expert on that block. Vulkan Qwen4 rejects the shared-expert gate projection (`ffn_gate_inp_shexp`), non-canonical or packed rank-2 routed-expert layouts, norms, PLE/recurrent/HC convolutions and state parameters, token embeddings, conflicting split and fused HC targets on one block, and every MTP-block target other than those three nextn head projections with explicit errors. The adapter's architecture, complete A/B pairs, shapes, overflow bounds, supported tensor names, operand types and finite positive `adapter.lora.alpha` are validated against the base GGUF before activation, and unsupported targets or executor modes return a clear error. `--device auto` still picks Vulkan when it is available and the adapter runs there; an unsupported adapter fails instead of silently migrating to the CPU (use `--device cpu` when the adapter targets CPU-only operands or projections). Base weights stay immutable.

Qwen4 models ship a trunk GGUF plus a separate ngram table. Pass the first shard of a split model and the sibling shards open with it, or pass the second file explicitly:

```sh
build/ternshift inspect ./trunk-00001-of-00002.gguf --ngram ./tables/ngram.gguf
```

## Models and formats

- **Families:** LFM3 (CPU or whole-model Vulkan executor) and Qwen4-35B-A3B (hybrid CPU + Vulkan MoE executor).
- **Matrix weights:** CPU and Vulkan kernels read every matrix dtype in [`dtype.odin`](src/tensor/dtype.odin), including F32, F16, BF16, F8_E4M3, Q4_0, Q8_0, K-quants, IQ, TQ, MXFP4 and NVFP4. A GGUF can mix formats across matrices. Each model loader still checks tensor shapes and block alignment. Qwen4 auxiliary tensors have their own dtype requirements.
- **Where to get models:** a GGUF matching a supported architecture from Hugging Face, or one you quantized yourself. The pinned test models show which files are known to work.

## Testing

A synthetic LFM3 fixture mixes the matrix dtypes and passed the logits checks on CPU and Vulkan. The shared Vulkan gather, GEMM and GEMV tests compare each dtype against the CPU.

```sh
mise run check            # strict type check and style gates for every package
mise run test             # every test that needs no model files
mise run test --changed   # only packages changed since main and the packages that import them
mise run test http        # only the named packages (`cli` is src itself)
mise run test model --filter lora   # only tests whose name or file name contains the text
mise run test --asan      # the same under AddressSanitizer (pointer and allocator changes)
mise run test --models    # also the integration tests that load real models on the GPU
mise run eval model.gguf  # fixed task evaluation (`--help` lists the options)
```

`mise run test` needs no model file: a test that reads a real GGUF prints one `SKIPPED:` line and passes. `mise run test --models` runs those too, built with `-o:speed -microarch:native` because debug inference is far too slow.

Every model the tests and benchmarks use is pinned in [`testdata/models.tsv`](testdata/models.tsv) with its Hugging Face repository, revision and SHA-256:

```sh
mise run models                  # what is pinned, its size and whether you have it
mise run models fetch lfm3 d1    # download groups or single models, then verify them
mise run models verify           # check the files you already have
```

Files live in `$TERNSHIFT_MODEL_DIR/<owner>/<repository>/<file>`, by default under `$XDG_DATA_HOME/ternshift/models`. If you already keep models in that layout, point `TERNSHIFT_MODEL_DIR` at them and nothing is downloaded twice. The `lfm3`, `d1` and `audio` groups are about 6 GB together and enough for most changes; `qwen4` and `inkling2` are much larger.

Quality tests compare against llama.cpp reference fixtures: small ones are committed in `testdata/baselines`, large ones are generated by `scripts/baselines` into `TERNSHIFT_BASELINES` or the XDG cache.

## Environment

| Variable | Use |
|---|---|
| `TERNSHIFT_MODEL_DIR` | root of the models for integration tests and benchmarks (default `$XDG_DATA_HOME/ternshift/models`) |
| `TERNSHIFT_BASELINES` | directory of generated quality fixtures (default `$XDG_CACHE_HOME/ternshift/baselines`) |
| `TERNSHIFT_NO_DISK_CACHE=1` | do not read or write the on-disk caches (SPIR-V, Vulkan pipelines, saved residency profile; default location `$XDG_CACHE_HOME/ternshift`) |
| `ODIN_TEST_THREADS` | test threads; use 1 for deterministic runs |

## Benchmarks

`mise run ab` compares two revisions under matched conditions: Performance profile, warm page cache, GPU cooled to a fixed temperature before each run, alternating order, and decode numbers labeled with the decoding mode. For a single run, `--metrics` prints a summary, `--metrics-json FILE` adds every inference step in a form Perfetto opens, and `--profile-vk` adds GPU time per shader. Instrumented runs are slower: take throughput from plain ones.

Baseline of 2026-12-27. RX 580 8 GB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, a prompt of 1515 tokens, 256 generated tokens, greedy, context 8192. Each value is the median of 3 requests over HTTP:

| Engine | Decode mode | Prefill tok/s | Decode tok/s | Full request |
|---|---|---:|---:|---:|
| ternshift 26.12.27 | plain | 402.6 | 35.0 | 11.1 s |
| ternshift 26.12.27 | `--mtp 3` | 396.6 | 45.0 | 9.5 s |
| [strata-gfx803](https://github.com/vramcalculator/strata-gfx803) 0.6.0, performance mode | MTP 3 | 273.9 | 27.3 | 14.8 s |
| llama.cpp fd36a77cf, `--moe-cache-fit` | plain | 266.1 | 26.3 | 15.4 s |
| llama.cpp fd36a77cf, `--moe-cache-fit` | MTP 2 | 234.4 | 25.5 | 16.5 s |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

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
- `tools` work in the OpenAI shape: `<tool_call>` blocks come back as `tool_calls` with `finish_reason: "tool_calls"`, and arguments are typed by the tool's JSON schema. A call cut by the token limit comes back as content with `finish_reason: "length"`, never as a call with partial arguments.
- Each finished request logs one line to stderr with the prompt tokens (and how many came from the cache) and their speed, and the generated tokens and their speed, like `[model] chatcmpl-... chat: prompt 19 tok (0 cached) in 61 ms = 312.9 tok/s | generated 60 tok in 435 ms = 138.0 tok/s | length`. The same numbers are in every response as `usage` and llama.cpp's `timings` object (`prompt_per_second`, `predicted_per_second`, `cache_n`), which a client can show.
- Requests run one at a time. A prompt that extends the previous one only runs its new tokens. On Qwen4 with Vulkan, a checkpoint at the end of each prompt also lets the next turn of a conversation resume there.
- `--temp`, `--top-k`, `--top-p`, `--repeat-penalty` and `--seed` are defaults that a request can override. `--api-key` (or `TERNSHIFT_API_KEY`) requires `Authorization: Bearer <key>`. The server listens on `127.0.0.1` unless you pass `--host`.
- Runtime LoRA control (also `--lora adapter.gguf` to start with one loaded): `GET /lora-adapters` returns `[]` or `[{"id":0,"path":"...","scale":1.0}]`; `POST /lora-adapters` with `{"path":"adapter.gguf","scale":1.0}` loads or replaces the adapter on the session's current CPU or Vulkan backend; `DELETE /lora-adapters` unloads it (empty `path` also unloads). `scale` must be finite and positive. Requests are handled by the generation worker between prompts, so an active request never sees a partial or freed adapter. A successful load, replacement or unload quiesces queued Vulkan work before retiring the old GPU adapter buffers, resets KV/prefix/checkpoint state and drops pre-recorded decode/verify slots. A failed load, replacement or unload keeps the previous adapter, backend and cached state intact; Vulkan swaps never fall back to the CPU. `/v1/lora-adapters`, `/lora` and `/v1/lora` are aliases.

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

A residency manager promotes and demotes data by access frequency, transfer cost and the current memory budget. For mixture-of-experts models only a few experts are active per token, so hot experts stay in VRAM while the CPU executes cold ones, and promotion never changes which experts the router selects. Ternshift compiles each Bento shader to SPIR-V on first use for the active GPU and reuses unchanged shaders across updates.

## Credits and license

Ternshift is released under the [MIT license](LICENSE). It builds on the work of others:

- [Shokado and Bento](https://github.com/shokado/shokado) by Dale Weiler: the shader language and compiler. `src/shokado` is our Odin port and follows the original project ([notice](src/shokado/COPYRIGHT)).
- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp): the GGUF format, the quantization formats and their tables ([notice](src/quant/LICENSE)), and the reference the engine is tested against.
- [odin-http](https://github.com/laytan/odin-http) by Laytan Laats: the origin of `src/http` ([notice](src/http/LICENSE)).

Models are not part of this repository and have their own licenses. Each README under `testdata/` names the source and license of its fixtures.
