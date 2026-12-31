# Ternshift

Odin and Vulkan inference engine. `mise tasks` lists the commands, `--help` explains each, and `src/*/doc.odin` documents each package.

- Before committing code, run `mise run check` and `mise run test --changed`, with `--asan` too for pointer, allocator or foreign-memory changes. While iterating, test one part: `mise run test cpu --filter q5`.
- `mise run ab`, `versus`, `eval`, `speed` and `test --models` take the whole machine. Run them once, at the end of a thread, after the user says the machine is free. Subagents never run them.
- Weights run as stored. Never gain speed or fix a path by changing a weight's value, precision or format unless the user passed a flag for it. Padding and reordering are fine.
- Every quant format keeps working on CPU and Vulkan, if only through the generic path. Extend a shared kernel instead of adding a model-specific or format-specific one, unless a measurement recorded in the commit shows the shared one cannot be as fast.
- Build the engine from shared modules. Put what quantization formats or model families have in common (a calculation, a technique, a layer loop, a scheduler, a memory flow) in one module that all of them use. A new format or model adds only what is different and plugs into the existing path. Do not add a parallel path. If a shared module cannot support it, extend that module, or record in the commit why it cannot. Do not add abstractions for cases that do not exist.
- Simple code is easy to understand and to maintain. It does not have fewer features or less performance: keep it modular, efficient and fast.
- Use the features of Odin when they make the code clearer or faster: for example tagged unions, enumerated arrays, `bit_set`, parametric procedures, `#soa`, `#simd`, `or_return`, `defer`, and the `context` allocators. Do not copy patterns from other languages.
- Never record a whole model in one GPU submission: long submissions hang the ring. Slice with `vk.cmd_slice_layers`. A hang can crash the machine of a user: never remove a test of submission limits, timeouts or device loss without a stronger one.
- Judge quality by PPL, KLD, top-1 and task evals, not bitwise parity. A slowdown is acceptable only when it buys a much larger gain elsewhere. Report before and after with the profile and decode mode (plain, `--mtp N`, `--draft N`).
- Measure with Tracy: `mise run trace`, see `CONTRIBUTING.md`. If the trace can show a metric but does not yet, add the zone, plot or report to the project in the same commit, so that the next optimization can use it. A temporary script in `/tmp` is fine for what a trace cannot show.
- Before you optimize, search `EXPERIMENTS.md` for the kernel or technique. When a measured idea gives no gain, add a short entry there.
- The tests of `src/X` live in `tests/X/*_test.odin`. Test behavior, not procedures. If the test of a feature uses A and B, do not test A and B alone. Use the fewest tests that prove the behavior, make them fast and safe to run in parallel, and keep benchmarks out.
- Write everything in the repository in Simplified Technical English (ASD-STE100).
- The goal is to be faster and leaner than llama.cpp on both CPU and GPU. Compare only with its latest version at its best settings: `mise run versus` does both.
- Test with the ISTA-DASLab quantization of a model, else the GGUF of the lab that trained it, through `testdata/models.tsv`.
- The repository is public. Internals can change freely; say in the commit when a flag, API or file format changes.
- Only the user or the orchestrator moves `main`, and only forward. Subagents commit on `<user>/<task>`.
- Put each change that a user can see under `## Unreleased` in `CHANGELOG.md`, in the same commit. Release only when the user asks, with the steps in `CONTRIBUTING.md`.
