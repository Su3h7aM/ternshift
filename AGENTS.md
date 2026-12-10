# Odin project standards

- Keep Odin code idiomatic, formatted with tabs, and free of unnecessary semicolons.
- Keep package files together by directory; document multi-file packages in `doc.odin`.
- Prefer explicit types, ownership, and error handling. Keep bounds checks enabled outside measured release builds.
- Keep imports and package dependencies small and acyclic.

## Strict gates

Run these before submitting Odin changes:

- `mise run check`
- `mise run test`
- `mise run test-asan`

Build and shader tasks are available as `mise run build-debug`, `mise run build-release`, and `mise run shaders`.

## Package map

- `src/gguf`: GGUF model file parsing
- `src/quant`: quantized tensor formats and operations
- `src/tokenizer`: text tokenization
- `src/tensor`: tensor storage and operations
- `src/cpu`: CPU execution backends
- `src/vk`: Vulkan integration
- `src/model`: model loading and execution

## Future portability direction

- Review architecture and kernel changes toward one distribution per host OS and architecture, with runtime selection among compatible implemented kernels.
- Determine CPU legality from the CPU and OS-enabled ISA state, and Vulkan legality from enabled features, subgroups, and device limits. Do not select kernels by hardware name or vendor ID.
- Keep legality separate from measured performance: first filter to legal kernels, then choose among them using measurements for the workload and device.
- Preserve useful portable and alternative kernels for future model families and devices. RX 580 and Zen 3 remain present tuning focuses.
- Treat this as future review direction, not a current guarantee or a requirement to implement it in unrelated changes.

## Testing requirements

- Add focused `@(test)` procedures for observable behavior and regressions.
- Keep tests deterministic and run them with `ODIN_TEST_THREADS=1`.
- Use `mise run test-asan` when changing pointer, allocator, container, or foreign-memory code.

## Resource profiles and benchmarks

- The engine has two runtime profiles: `Balanced` (default) and `Performance` (CLI `--profile balanced|performance`).
- `Balanced` is not a set of hard caps. It uses as much of the hardware as it can, but must never saturate the machine or freeze the desktop; coexistence with other apps is left to the OS (low scheduling and I/O priority, short GPU submissions, VRAM/RAM sized from what is free with a small margin).
- `Performance` takes the whole machine.
- Quality and speed are a trade-off, not exact gates: no bitwise parity is required. Judge quality by PPL, KLD and top-1 agreement against the speed gained.
- Regressions follow the same trade-off. A slowdown in any metric (prefill, decode, MTP, Balanced, VRAM, latency) is acceptable only when it buys a much larger gain elsewhere. Every change reports before/after for the metrics it can affect, measured on matched conditions (same residency, heat, page cache, profile, uninstrumented), and names any regression with its justification.
- Run every benchmark that compares ternshift with llama.cpp or any other engine in `Performance` mode, on an otherwise idle machine, and record the profile, build flags (`-o:speed -microarch:native`), prompt size and page-cache state with the numbers.

## Shared hardware lock (agents)

CPU-heavy or GPU runs (benchmarks, 35B tests, perf measurement, long `-o:speed` test suites) need the orchestrator's lock. One holder at a time. Unit tests, `mise run check` and builds do not need it.

- Before: ask the orchestrator `LOCK <gpu|cpu|both> <task> ~<min>`, then stop and wait for `GO`. Do not poll, sleep-loop or time out waiting for the machine.
- After: ask `FREE <task>` with the result in one line.
- Keep every message to the orchestrator short, caveman style.
- While iterating, run only the focused tests for the code you changed (`-test-name:` filter). Run the full gates once, right before committing; never run two full gate runs at the same time.

## Branches and landing (agents)

- Only the orchestrator moves shared bookmarks/branches (`main`, `dev`). Subagents never move, reset or delete them.
- Subagents commit on their own bookmark (`su3h7am/<task>`), rebased onto the current `main`, and report the commit id. The orchestrator lands it by fast-forward.
- `main` only moves forward: the new commit must contain the previous `main` (`git merge-base --is-ancestor <old-main> <new>`).
