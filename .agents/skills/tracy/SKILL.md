---
name: tracy
description: Answer a performance question about Ternshift with a Tracy trace. Use to find where the time, memory, bandwidth or CPU cycles of a run go, to compare two builds, to sample hot functions and source lines (in place of perf), or to add a zone, plot, message or report.
---

# Tracy: one source for metrics

Tracy is the only source of metrics and profiles. Do not add a debug print, a timer log or an environment variable that prints numbers, and do not use `perf`. If a trace cannot show a number, add it to the trace.

`mise run trace --help` has the syntax and the options. `CONTRIBUTING.md`, "Traces", defines each column. This file tells you which command answers which question.

## Rules

- Record one time, then ask many questions of the same file with `--report`.
- Start with `summary`. If its first line is `INCOMPLETE`, record again before you use a number.
- Give `--within` to each report. Without it, the load and the warm-up are in the totals. `bench.decode` and `bench.prefill` are the timed parts of `bench`.
- A trace explains a speed. `bench` without a trace measures it. Never give tok/s from a traced run.
- Say what you saw (report, row, number) and what you concluded from it.

## Question to command

All commands start with `mise run trace --report FILE.tracy`.

| Question | Report |
| --- | --- |
| Is the GPU busy, or does it wait? | `summary --within bench.decode` |
| Which kernel, phase or layer costs the most? | `summary --by kernel`, `--by phase`, `--by layer` |
| Which kernel is far from the memory or ALU limit? | `summary --by shape --sort headroom` |
| Where does the time of one decode token go? | `latency` |
| Which CPU function or source line is hot? | `samples --within bench.decode` (needs `--sample`) |
| Is CPU code limited by memory or by branches? | `samples`: `ipc`, `cache_miss%`, `branch_miss%` |
| Do the pool threads wait for each other? | `pool` |
| Do the experts miss the VRAM cache? | `experts`, then `transfers` |
| What uses the VRAM, and did the kernel evict some? | `memory` |
| Does speculative decoding help? | `spec --within bench.decode` |
| Why is one server request slow? | `requests` |
| Does a shader spill registers? | `shaders` |
| What changed between two builds? | `diff AFTER.tracy --within bench.decode` |
| None of these | `zones --name TEXT` or `plots --name TEXT`, as TSV |

## Record

```sh
mise run trace -o build/a.tracy -- bench MODEL.gguf --pp 512 --tg 64 --reps 1
mise run trace --sample -o build/s.tracy -- bench MODEL.gguf --device cpu --pp 128 --tg 32 --reps 1
mise run trace --window 98304,last,decode -- bench MODEL.gguf --pp 107000 --tg 200
```

- A long prompt makes a file that is too large. Use `--window`, and give `trace.window.ITEM` to `--within`.
- Read the shape of the run in this order: `summary` for the GPU, `latency` for the wait, `samples` for the CPU.

## Read the CPU samples

- `self%` is the time in the machine code of the function, with the code that was inlined in it. There are no callers: the `CPU zones` table gives the inclusive times.
- The source lines show the inlined code. Use them when one large function has most of the time.
- Samples count CPU time. A thread that sleeps or waits for the GPU has none: use `latency` for these. A thread that spins has many.
- The processor can report the instruction after the slow one. Look at the lines near a hot line, not only at it.
- `ipc` below 1 with a high `cache_miss%`: the function waits for memory. Below 1 with few misses: long dependency chains or divisions. A high `branch_miss%`: make the branch predictable or remove it.
- The counters are for the function in the full selected time, not for each thread. `-` means too few samples for a rate.
- Kernel time is one row, `[kernel]`: the names of kernel functions need root. Use `memory` (page faults) and `transfers` (file reads) to find its cause.

## Traps

- **Overhead.** The zones cost CPU time, and samples cost more. Compare a trace only with a trace that has the same options.
- **Wrong binary.** `--no-build` and `TERNSHIFT_TRACE_BIN` do not rebuild. The `Run:` line of `summary` gives the commit, and `-dirty` when the tree had changes.
- **Cold page cache.** The first run after a boot or after another model reads the file from the disk. Look at `io_read_bytes` in `transfers` and at `major_faults` in `memory`. Do one run and discard it.
- **Noise.** One pair of traces is not a proof. `diff` marks small changes as `noise`. For a decision, use alternate runs without a trace.
- **Other work.** `gpu.clock_mhz` and `gpu.temp_c` in `summary` show a GPU that is slow because of heat or a low clock.
- **GPU times overlap.** Use `attr_ms`, not `sum_ms`, to add the times of dispatches.

## Add a metric

1. Search first: `mise run trace --report FILE.tracy plots | cut -f1 | sort -u`, and `zones` in the same way.
2. Select the kind:
   - Time of a scope: `tracy.zone("area.name")`. The name is constant. A second argument is a layer or a position.
   - A number that changes: `tracy.plot("area.name_unit", value)`. Send the change since the last sample, so that a report can add the values.
   - A record with many fields: `tracy.message("area.kind key=value ...")`. The reports read it with `Field`.
   - GPU work: `vk.cmd_trace_phase`, `vk.cmd_trace_layer`, `vk.copy_scope`. VRAM: `vk.mem_use`.
3. A normal build compiles these calls to nothing. Put work that only makes the value in `when tracy.ENABLED`.
4. No zone in an inner loop: one zone for each layer or job is sufficient. Samples show the inside.
5. If people must read the number more than one time, add it to a report in `scripts/lib/tracy-report/report.cpp`, with text and `--json`, and a case in `tests/tracy/tracy_test.odin`. Extend a report before you add one.
6. Put the metric in the same commit as the code that needs it.

## Sources

- [Tracy manual](https://github.com/wolfpld/tracy/releases/tag/v0.15.1), v0.15.1: "Call stack sampling", "Hardware sampling" and "Privilege elevation".
- The guides that Tracy gives to its assistant, for the delay of samples and inlined code: [skill.callstack.md](https://github.com/wolfpld/tracy/blob/v0.15.1/profiler/src/llm/skill.callstack.md), [skill.optimization.md](https://github.com/wolfpld/tracy/blob/v0.15.1/profiler/src/llm/skill.optimization.md).
- [HTRMC/tracy-mcp](https://github.com/HTRMC/tracy-mcp): another reader of samples without a window. Ternshift uses no code of it.
