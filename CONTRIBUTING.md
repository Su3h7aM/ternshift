# Contributing to Ternshift

Bug reports, model and GPU reports, and pull requests are welcome. For a large change, open an issue first so the design can be agreed before you write it.

## Set up

Install [mise](https://mise.jdx.dev), `clang`, `lld` and SPIRV-Tools, then:

```sh
mise install              # the Odin compiler
mise run build            # debug binary: build/ternshift-debug
mise run check            # lint, type check and style; the same gate CI runs
mise run test cpu quant   # packages that need no GPU
mise run test             # everything that needs no model file
```

The tests of the package `src/X` are in `tests/X`, and the tests of `src` itself are in `tests/cli`. They declare the name of the package that they test, and `scripts/lib/test-overlay.sh` compiles them into it with `odin -overlay`, so they can use its private names. `odin test src/X` alone finds no tests: use `mise run test X`.

GPU tests need a real GPU with Vulkan 1.2: on the lavapipe software driver many of them exceed the submission time limit. `--no-gpu-check` skips the driver preflight for CPU-only packages. No test needs a file from someone else's machine: `mise run models` lists the real models some tests use and downloads the ones you ask for.

## Pull requests

- Run `mise run check` and `mise run test --changed`. If your change needs hardware or a model you do not have, say so in the pull request.
- Add a test that fails without the change.
- If a user can see the change, describe it under `## Unreleased` in [CHANGELOG.md](CHANGELOG.md).
- A performance change states the numbers before and after, the hardware, the model and the command that measured them.
- Code taken from another project needs a compatible license and a comment beside it with the origin, author and license. A whole ported package keeps the upstream license file.
- Use a `type(scope): summary` commit title, as in `git log`.
- [AGENTS.md](AGENTS.md) lists the engine rules that no check can enforce. They apply to people and coding agents alike.

## Traces

```sh
mise run trace -- run MODEL.gguf --prompt "Hello"          # capture, save and summarize
mise run trace --report FILE.tracy summary --by shape      # or --by phase|layer, --top N, --json
mise run trace --window 4096,98304,last,decode -- bench MODEL.gguf --pp 107000 --tg 200   # only these parts
mise run trace --report FILE.tracy summary --by phase --within trace.window.98304
mise run trace --report FILE.tracy zones --name gemv > zones.tsv   # one row for each piece of a zone
mise run trace --report FILE.tracy summary --within bench.decode   # only the timed decode of bench
mise run trace --report FILE.tracy tokens                  # GPU time and plot sums for each token zone
mise run trace --report FILE.tracy plots --name qwen4      # one row for each plot sample
mise run trace --report FILE.tracy experts                 # hit rate, misses and promotions for each token
mise run trace --report FILE.tracy pool                    # pool imbalance, wake delay and join time
mise run trace --report FILE.tracy memory                  # pools, use by purpose, largest allocations, faults
mise run trace --report FILE.tracy transfers               # bytes, rate and time with no compute of each copy
mise run trace --report FILE.tracy spec --within bench.decode      # is speculative decoding a gain, and why
mise run trace --report FILE.tracy requests                # one row for each serve request, with p50 and p95
mise run trace --report FILE.tracy latency                 # where the time of each decode token goes
mise run trace --report BEFORE.tracy diff AFTER.tracy      # totals, kernels, CPU zones, memory and transfers
mise run trace --report FILE.tracy shaders [--top N] [--json]     # GPU time and driver statistics for each pipeline
mise run trace --sample -- bench MODEL.gguf --device cpu --pp 128 --tg 32 --reps 1     # also record CPU samples
mise run trace --report FILE.tracy samples --within bench.decode   # hot threads, functions, source lines and zones
```

The capture uses `build/ternshift-tracy`, needs a C++ compiler and CMake, and needs no window. All times are on one clock.

- `--window LIST` keeps only the CPU and GPU zones of some parts of the run, because a full trace of a long prompt is too large. A number is a prompt position: the first prefill chunk that starts at or after it. `last` is the chunk that ends the prompt, and `decode` the next decode with all its tokens (`--tg`, or `max_tokens` with `serve`). The windows open in the order of the list, each one time, in one trace file. The prefill windows need Qwen4 on Vulkan; `decode` works with `bench` and `serve` and each model.
- Each window has the CPU zone `trace.window.ITEM`: give it to `--within` of each report. The run prints its position, tokens, wall time and tok/s, and the progress of the prefill between windows. `bench` then does one run and no warm-up, thus the first tokens of `decode` include one-time work. A window that never occurs makes the run fail. Plots, messages and memory events are in the trace for the whole run. A release build has no windows.
- The GPU phases of Qwen4 are `ple`, `hc-mix`, `gdn`, `qsa-proj`, `qsa-score`, `qsa-select`, `qsa-attn`, `moe-route`, `moe-combine` and `head`; the expert dispatches keep the phase of their submission.
- `--within NAME` uses only the time inside the CPU zones with that name, and counts a zone once.
- `busy_ms`: one or more dispatches run. `uncovered_ms`: inside a command buffer, but in no timed dispatch. `idle_ms`: between command buffers.
- `attr_ms` divides each moment equally between the dispatches that run at that moment, thus its total is `busy_ms`.
- A GPU duration is not the isolated cost of a shader: it can include the end of earlier work.
- A copy with a name that ends in `upload` is host to GPU, one with `readback` GPU to host. Name new copies with `vk.copy_scope`, and the purpose of new allocations with `vk.mem_use`.
- `--by shape`: `logical_GB/s` is bytes (matrix kernels: the weights; other kernels: the buffers read and written; copies: their size) divided by `time_ms`, the time in which at least one dispatch of the row runs. It is not hardware traffic. `peak%`, `GFLOP/s` (matrix kernels) and `headroom_ms` also use `time_ms`.
- `headroom_ms` is `time_ms` less the longer of bytes at `--peak GB/s` and FLOPs at `--peak-gflops N`; `limit` names which. A peak that is not given is the best rate in the trace (`best seen`).
- `ctx` of one token or one verify round (at most 16 tokens) is rounded up to a step (64 up to 1024, 256 above) and its bytes use that value; prefill chunks are exact. A dispatch with `ctx` records no workgroups. `Lost shapes` counts the dispatches that have no shape because of the limit of source locations.
- An idle gap is `waiting` (work was submitted and did not run), `not-submitted` or `partly`.
- A summary that starts with `INCOMPLETE` does not hold the whole run. `Coverage` counts the buffers, zones, untimed dispatches and missing results.
- `tokens` uses the zone `qwen4.vk_token`. For LFM3, add `--name lfm3.chain`: one zone holds several tokens. The warm-up of `bench` also gives rows.
- `spec` compares the rounds with the plain steps of the same trace. With fewer than 8 of these, give `--plain FILE`, a trace of the same model and prompt with no speculation, made with the same load on the machine.
- With Qwen4, `spec` also shows the depth gate: how often it chose each number of drafts, and the tokens, the time and the gain that it expected of each. The `spec.gate` messages hold the values of each decision. A chain can stop before the chosen number when the confidence is low.
- `summary` shows the run record and the minimum, mean and maximum of each GPU state plot. `spec --plain` warns when the model, prompt hash or device differ between the two traces.
- `tokens --name qwen4.spec_round` (or `lfm3.spec_round`) shows the drafts and the times of each round.
- `latency` gives each moment of a decode step to one part; `--help` gives the priority rule. `diff` takes its `tokens` and `ms_per_token` from the same steps.
- `requests` reads the `serve.request` messages and the media zones inside `serve.run`; the times agree with the response `timings` fields.
- `experts` reads `moe.*` and, when the Qwen4 MTP drafter has a resident expert bank, `drafter.hits` and `drafter.misses` in a separate `drafter` row.
- `Skipped` counts the dispatches of conditional blocks that did not run, found from the predicate. Their time (1 to 8 us each on an RX 580) and the timestamp writes and barriers between them are real GPU time with no zone, and are in `uncovered_ms`. The `file` field of such a zone starts with `gpu skipped`.
- `diff` compares two traces and marks `noise` when the mean time for each call changes by less than 3%, or by less than 3 standard errors.
- `--sample` records the running function of each thread (10 kHz, or `TRACY_SAMPLING_HZ`) and the counters for cycles, instructions, cache and branches. It works with no root when `perf_event_paranoid` is 1. The names of kernel functions, context switches and wait stacks need root, and the trace does not have them. Without `--sample`, the client opens no counter.
- In `samples`, a function is a symbol of the binary with the code inlined in it, and the times are self times. Odin keeps no frame pointers in an optimized build, thus a sample has no callers: the `CPU zones` table gives the inclusive times.
- `ipc`, `cache_miss%` and `branch_miss%` are ratios of sample counts. The client gives the two counters of a pair one fixed period, because the default of Tracy (a fixed rate) makes each ratio near 1. The counters have no thread, thus `--name THREAD` hides them.
- `memory` shows the `expert.cache` message (size, budget and reserve of the expert cache) and the largest `mem.vram_evicted_bytes`. The plots `qwen4.prefill_*` hold the CPU and offload rows and times of each prefill layer.
- `shaders` gives one row for each compute pipeline: GPU time from the GPU zones of the same name, call count, the driver statistics, sorted by GPU time, and a `spill` mark when a spill statistic is not zero. A capture records one `gpu.pipeline` message for each pipeline when the device has `VK_KHR_pipeline_executable_properties`; the keys come from the driver statistic names.
- `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR` must not change the compiled machine code, but the Vulkan specification permits it to disable pipeline caching or change pipeline creation time. RADV adds `keep_statistic_info` to the shader cache key, so a Tracy build does not share pipeline cache entries with a normal build. Only Tracy builds set this flag; a normal build is unchanged.
- A dispatch that hangs has no GPU zone. The `gpu.hang:` lines after a failed wait name it: a Tracy build writes them as messages, and `TERNSHIFT_GPU_TRACE=1` or `TERNSHIFT_TRACE_FILE=FILE` turns them on in a normal build. They need `VK_AMD_buffer_marker`.
- Do not take benchmark numbers from a traced run. On an RX 580, plain decode was 22% slower with Qwen4 and 3% slower with LFM3.

## Finding faults

```sh
mise run debug lldb -- run MODEL.gguf --prompt "Hello"     # LLDB on the debug build, with the Odin formatters
mise run debug lldb --core                                  # the last core dump
mise run debug vulkan --test vk --filter fitq               # Vulkan validation with synchronization checks
mise run debug hang -- run MODEL.gguf --prompt "Hello"      # RADV report after a GPU hang
mise run debug umr rings                                    # AMD GPU state, as root
```

The skill [debug](.agents/skills/debug/SKILL.md) tells you which tool to use for each symptom, and the traps. `vulkan` needs the package `vulkan-validation-layers`. The first use of `umr` builds it in `build/umr`.

## Adding a test model

Add a row to `testdata/models.tsv` and a member to `modeldir.Model`. Prefer the ISTA-DASLab quantization of a model, then the GGUF published by the lab that trained it. Pin a commit, not a branch, so that reference values stay valid.

## Releasing

Only a maintainer makes a release. The version is the date, and a second release on the same day adds a letter.

1. Read `## Unreleased` in `CHANGELOG.md`. It must describe every change that a user can see.
2. Run `git fetch --tags`, then `mise run version --set`. It writes the version and moves the notes to a section for it.
3. Commit as `release: <version>`.
4. Run `mise run test` and `mise run test --models` on a machine with a GPU. CI has none.
5. Run `mise run version --tag`.
6. Push `main`, wait for CI to pass, then run `git push origin v<version>`. GitHub builds the binary and publishes it with the notes.

With Jujutsu, commit with `jj commit`, move `main` with `jj bookmark set main -r @-`, and push it with `jj git push`. The tag still needs `git push`.

By contributing you agree that your work is released under the [MIT license](LICENSE).
