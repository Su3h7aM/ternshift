# Collecting performance metrics

Build with `mise run build --release` to record the Git commit, whether the worktree was dirty, and the `-o:speed -microarch:native -no-bounds-check` flags. Select `--device vk` to require the Vulkan backend and `--metrics` for a summary on stderr. This works for both LFM3 and Qwen4. Use `--metrics-json` to capture the same summary plus individual inference steps.

```sh
build/ternshift run "$model" --device vk --profile balanced \
  --ctx 4096 --prompt 'Explain stable sorting.' --max-tokens 1024 \
  --metrics-json run.json --metrics-window 1000

build/ternshift bench "$model" --device vk --profile performance \
  --pp 512 --tg 128 --reps 3 --metrics-json bench.json

jq '.responsiveness, .prefill, .decode, .windows' bench.json
```

## Reading latency and throughput

- `responsiveness` leads with the max and p99 of a single GPU submission and a single compute dispatch. `prefill` and `decode` also report their own distributions. The max uses the longest recorded sample. P99 uses the nearest-rank histogram bucket's upper bound, capped at the actual max. At millisecond scales the bucket width is at most about 6.25% of its lower bound.
- The report flags submissions above 8 ms and warns on stderr as soon as a captured fence wait returns after more than 2 seconds. For ring-timeout investigations, stop the validation run and report if that warning appears or the kernel log shows a ring timeout. `steps[].metrics.vulkan` gives the longest individual submission, dispatch, and fence wait for each inference step.
- GPU durations come from timestamp pairs. A submission span covers execution from its starting timestamp through the final command, including intra-submission stalls. GPU busy time adds the timestamped submission spans. Calibrated device timestamps allow overlapping compute spans to count once. Dispatch timing adds an execution barrier before each sampled dispatch. Timestamp collection can change execution time. Duration fields in an empty latency distribution are `null`. Compare sample counts with recorded submissions and untimed dispatches to check coverage. Semaphore-only queue submissions count toward submit totals and carry no command-buffer timestamp.
- Wall ms/token and window tok/s use the time spent in inference steps, including host recording and fence waits. Each window closes at the first step boundary at or above the target token count, or at phase end. `[ctx_start, ctx_end)` identifies its positions. `bench` and `run` continue from the prompt's context position.
- Qwen4 reports resident hits over residency lookups and separately reports the fraction of routed assignments executed on Vulkan. Promotion bytes count the staged slab bytes committed during the phase. GPU idle for CPU experts estimates how much of the CPU expert phase remained after the corresponding expert submission finished. The JSON includes coverage counts and reports a `null` phase estimate if any required calibrated timestamp is missing.
- Compute queue gaps measure uncovered time between timestamped compute submissions in a phase, including intervals between tokens. `compute_gap_ms_per_token` and `max_compute_gap_ms` require complete compute timing coverage and a shared device timestamp domain. A gap may overlap work on the transfer queue. The CPU expert wait estimate can overlap this interval.
- On Qwen4, `--profile-vk` adds `decode_shaders` to the JSON and prints the same shader breakdown on stderr. Read bytes count unique logical input operands per dispatch, including weights, activations, state, and live KV. The resulting GB/s is effective bandwidth. Cache-line fetches, repeated reads within a dispatch, and writes are outside this estimate. To rank the RX 580's shaders by time above the read-bandwidth roofline, subtract `read_bytes_per_token / 256e6` from `ms_per_token`.

Open the JSON in Perfetto to inspect the host inference timeline. Each complete event covers one model step, which can consume several prompt tokens or represent a chained decode submission. Context position and token count appear in the event arguments. [Perfetto Chrome JSON format](https://perfetto.dev/docs/getting-started/other-formats#chrome-json-format)

## Comparing runs

For comparisons with llama.cpp or another engine, use `--profile performance` on an otherwise idle machine. Match the model and quantization, prompt size, context, generation length, and cache state. The report stores the resident bytes across all GGUF shards from `fincore`, when available, before engine setup and again just before capture. GPU clock snapshots are the active sysfs clock levels when exposed by the matching DRM card.

`bench` uses the first `--pp` tokens of the bundled `testdata/baselines/ppl_corpus.txt` or a corpus supplied with `--file`. If the prompt is longer than the corpus, it repeats the text tokens. The timed `--tg` forwards start after prefill and first-token selection. For a 512-token Strata comparison, take the first 512 IDs printed by `ternshift tokenize "$model" "$(cat testdata/baselines/ppl_corpus.txt)"` and pass them to Strata with `--tokens-file`. Earlier zero-context `bench` decode rates used a different workload.

Use `--slab-limit N` to match Qwen4 Vulkan expert capacity across benchmarks. The profile's VRAM budget can yield fewer than `N` slabs. The benchmark reports actual capacity and the number occupied by saved heat before prefill.

Use `benchmark_repetitions` or the normal `bench` throughput line for comparisons. Both include decode residency hit and GPU assignment rates from the timed runs. `bench` gathers its detailed timings in one additional pass after the throughput repetitions. `--profile-vk` also enables the legacy per-op or stage timing table and uses unchained decode for the diagnostic pass. Keep that flag consistent when comparing detailed captures.

The report uses separate prefill and decode measurements as in llama-bench and latency histograms as in vLLM and SGLang. The Vulkan capture uses query pools and reads completed results in bulk, as in GGML's Vulkan profiler and Tracy. For hardware traces on supported configurations, RADV can capture data for Radeon GPU Profiler. [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) · [vLLM metrics](https://docs.vllm.ai/en/latest/usage/metrics.html) · [SGLang metrics](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py) · [GGML Vulkan](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp) · [Tracy Vulkan](https://github.com/wolfpld/tracy/blob/master/public/tracy/TracyVulkan.hpp) · [RADV capture settings](https://docs.mesa3d.org/envvars.html#radv-driver-environment-variables) · [Radeon GPU Profiler](https://gpuopen.com/rgp/) · [Vulkan timestamp specification](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWriteTimestamp.html)
