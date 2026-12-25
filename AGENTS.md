# Odin project standards

- Keep Odin code idiomatic, formatted with tabs, and free of unnecessary semicolons.
- Keep package files together by directory; document multi-file packages in `doc.odin`.
- Prefer explicit types, ownership, and error handling. Keep bounds checks enabled outside measured release builds.
- Keep imports and package dependencies small and acyclic.

## Strict gates

Tasks are executable scripts in `scripts/` (mise file tasks); `mise tasks` lists them and `mise run <task> --help` shows their flags.

- Any code change: `mise run check` and `mise run test --changed`, which tests the packages changed since `main` and every package that imports them.
- While iterating, test only the part you are working on: `mise run test http`, `mise run test shokado`, `mise run test model --filter lora`. `--list` shows what a command selects.
- Pointer, allocator, container or foreign-memory code: also `mise run test --changed --asan`.
- Documentation-only changes need no gates.
- Nothing heavier runs per change: see "Validation: focused during the work, full at the end".

Build tasks: `mise run build` (debug), `mise run build --release`, and `mise run shaders` (`build` runs it first).

## Validation: focused during the work, full at the end

The full battery takes a long time and the whole machine. The user cannot work beside it, and their work would distort its numbers. It therefore runs once, as the last step of a thread, and never for a single change.

During the work, for each change:

- Check only what the change touches, with the smallest run that can show it is right. For a kernel, run that kernel's tests: `mise run test vk --filter gemm`.
- When speed is the point of the change, time only that part, before and after: `ternshift quant-bench` for GEMV and GEMM kernels, or one short `ternshift bench` run of the affected model and mode. Keep it to a few minutes. The result is an indication, not the final number.
- Do not run `mise run test --models`, `mise run ab`, `mise run eval` or comparisons with other engines. To chase a bug that only a real model shows, run just its test: `mise run test model --models --filter <test>`.
- Commit once the gates above pass. Say in the commit or report what the focused check covered and what is left for the final battery.

At the end of the thread, once, on all of its changes together:

1. Finish every change first, and tell the user the battery is ready and roughly how long it takes. Start when they say the machine is free.
2. Run `mise run test`, then `mise run test --models` (needs `TERNSHIFT_MODEL_DIR`) if engine, kernel or model code changed, then `mise run ab --quick` against `main` if performance can have changed.
3. The thread closes when the results show no unjustified regression and, for performance work, a measured gain. Report both to the user.
4. If something fails or regresses, find the commit with focused runs, fix it, and repeat only the part of the battery that failed.

A subagent runs only focused checks. The orchestrator runs the battery, or delegates it once for the whole thread.

## Package map

- `src/gguf`: GGUF model file parsing
- `src/quant`: quantized tensor formats and operations
- `src/tokenizer`: text tokenization
- `src/tensor`: tensor storage and operations
- `src/cpu`: CPU execution backends
- `src/vk`: Vulkan integration
- `src/model`: model loading and execution
- `src/modeldir`: model file lookup for integration tests (`TERNSHIFT_MODEL_DIR`)
- `src/http`: HTTP/1.1 server with cross-thread streaming responses (from nabla)
- `src/http/client`: small blocking HTTP/1.1 client for loopback instances, used by the serve router
- `src/sse`: Server-Sent Events framing (from nabla)
- `src/mmproj`: external `mmproj*.gguf` projectors, image decoding/preprocessing and the CPU Qwen3-VL ViT encoder
- `src/chat`: OpenAI request parsing, chat templates and output parsing for `serve`

## Future portability direction

- Review architecture and kernel changes toward one distribution per host OS and architecture, with runtime selection among compatible implemented kernels.
- Determine CPU legality from the CPU and OS-enabled ISA state, and Vulkan legality from enabled features, subgroups, and device limits. Do not select kernels by hardware name or vendor ID.
- Keep legality separate from measured performance: first filter to legal kernels, then choose among them using measurements for the workload and device.
- Preserve useful portable and alternative kernels for future model families and devices. RX 580 and Zen 3 remain present tuning focuses.
- Treat this as future review direction, not a current guarantee or a requirement to implement it in unrelated changes.

## Repository content

- The repository is public. Everything in it, code, tests, scripts and docs, must work and make sense for someone who clones it on another machine.
- Never reference paths or files that exist only on one machine: home directories, `~/.cache`, `/tmp` outputs, local model folders, other local checkouts or agent worktrees and handoff notes. Code finds models and data through CLI options, environment variables or XDG directories, and tests skip with a clear message when a model is not configured.
- If a file is needed to understand or reproduce something, commit it to the repository, but only when it is important to the project. Otherwise put the relevant fact in the text (a number, a commit id, an upstream URL) instead of pointing at the file.

## Pre-release freedom

- The engine has no release and no users yet. Backward compatibility is not a constraint: rewrite or refactor internals, file names, kernel structure, CLI details and APIs whenever it makes the engine faster, more efficient or simpler to maintain. The rules in the other sections still apply.

## Model weights as stored

- Run every model as it is on disk. The GGUF's quantization was chosen per tensor for quality; the engine does not second-guess it.
- Never change a weight's precision or format implicitly: no requantizing, downcasting (F32 to BF16/F16) or converting to another quant type at load, upload or run time unless the user asked for it with a CLI option. Changing the byte layout is allowed only when every value decodes to exactly the same number, as with padding, reordering or interleaving blocks.
- Precision options are opt-in CLI flags that are off by default, documented in `--help` and named after what they change. Examples are a KV cache type, as in llama.cpp `--cache-type-k/-v`, and a tensor override. Environment variables may exist for experiments, but they are not a user-facing precision option.
- Performance work optimizes the engine for the formats the model ships with: kernels, shaders, scheduling and memory movement. A speedup that depends on changing the weights does not count as a performance result.

## Shared kernels

- Keep as few kernels as possible. Build them from generic Bento parts that take the quant format, width and shape as parameters, so that one optimization serves every model family and format that uses that part.
- When LFM3 and Qwen4 (or two formats) compute the same thing in separate shaders, extract the common part into `shaders/lib` and have both use it. Prefer extending a shared kernel over adding a model-specific one.
- `shaders/` holds only Bento sources (`kernels/`, `lib/`). The build, including the variant list per kernel family, lives in `scripts/shaders` and `scripts/lib/shaders/`.
- A model-specific or format-specific variant is allowed only when a measurement shows the shared version cannot reach the same speed. Record that measurement in the commit.
- Every quant format the engine supports stays supported, so a GGUF from Hugging Face or one the user quantized runs even when it is not the fastest path. Consolidation and optimization must not drop a format, and a format with no optimized path falls back to a slower generic one. The current test and benchmark models (LFM3-1.7B-BR Q4_K_S and Qwen4-35B-A3B GSQ-RCO IQ3_XXS) only keep test rounds short; they do not limit support.

## Testing requirements

- Prefer tests that prove a whole feature works, such as parity with a reference, over one test per function. Add a small test only for a regression or an edge case that no broader test reaches. Do not put benchmarks in the test suite.
- Keep tests deterministic and run them with `ODIN_TEST_THREADS=1`.
- Model-loading tests are skipped unless `mise run test --models` is used, so every test still lives in the tree and runs in one of the three modes.

## Resource profiles and benchmarks

- The engine has two runtime profiles: `Balanced` (default) and `Performance` (CLI `--profile balanced|performance`).
- `Balanced` is not a set of hard caps. It uses as much of the hardware as it can, but must never saturate the machine or freeze the desktop; coexistence with other apps is left to the OS (low scheduling and I/O priority, short GPU submissions, VRAM/RAM sized from what is free with a small margin).
- GPU submissions must stay short (hang risk: amdgpu ring timeout); slice by layers (`vk.MAX_LAYERS_PER_SUBMIT` / `vk.cmd_slice_layers`); never record a whole model or encoder in one submit.
- `Performance` takes the whole machine.
- Quality and speed are a trade-off, not exact gates: no bitwise parity is required. Judge quality by PPL, KLD and top-1 agreement against the speed gained.
- Regressions follow the same trade-off. A slowdown in any metric (prefill, decode, MTP, Balanced, VRAM, latency) is acceptable only when it buys a much larger gain elsewhere. The final battery reports before/after for the metrics the thread can affect, measured on matched conditions (same residency, heat, page cache, profile, uninstrumented), and names any regression with its justification.
- Heat skews back-to-back runs: a GPU that warms up throttles, so the last run of a series reads slow. Before each timed run, let the GPU cool to a fixed starting temperature (read its hwmon sensor), record the start and end temperature with the result, and alternate the order of the builds being compared. When a pair differs by more than the expected noise, cool down and rerun it before calling it a regression or a gain.
- Label every decode number with its decoding mode: plain, `--mtp N` or `--draft N`, with the draft acceptance rate when drafting is on. Compare plain with plain and each speculative mode with the same mode.
- Log GPU metrics during every timed run, for example with `radeontop -d <log> -i 1` on AMD (busy %, VRAM, memory and shader clocks). Report mean busy %, the lowest and mean clocks and peak VRAM with the result. A clock drop below the profile's set clock marks throttling only when it persists under sustained high busy or the edge temperature is hot (above the cool target by more than 15 C); a low-load DPM dip alone does not. Rerun a throttled run after cooling.
- Kernel and engine performance work lands with one `mise run ab --quick` report against the current main for the whole thread, pasted in the message of its last commit. Any REGRESSION flag in it needs a fix or an explicit justification under the trade-off rule above. If the matrix does not execute the changed code, say so instead of presenting it as evidence.
- Run every benchmark that compares ternshift with llama.cpp or any other engine in `Performance` mode, on an otherwise idle machine, and record the profile, build flags (`-o:speed -microarch:native`), prompt size and page-cache state with the numbers.

## Shared hardware lock (agents)

CPU-heavy or GPU runs (timed runs, however short, `mise run test --models`, `mise run ab`, `mise run eval`) need the orchestrator's lock. One holder at a time. `mise run test` without `--models`, `mise run check` and builds do not need it.

- Before: ask the orchestrator `LOCK <gpu|cpu|both> <task> ~<min>`, then stop and wait for `GO`. Do not poll, sleep-loop or time out waiting for the machine.
- After: ask `FREE <task>` with the result in one line.
- Keep every message to the orchestrator short, caveman style.
- While iterating, run only the tests of the part you changed (package names or `--filter`). Run the gates once, right before committing; never run two gate runs at the same time.

## Branches and landing (agents)

- Only the orchestrator moves shared bookmarks/branches (`main`, `dev`). Subagents never move, reset or delete them.
- Subagents commit on their own bookmark (`su3h7am/<task>`), rebased onto the current `main`, and report the commit id. The orchestrator lands it by fast-forward.
- `main` only moves forward: the new commit must contain the previous `main` (`git merge-base --is-ancestor <old-main> <new>`).
