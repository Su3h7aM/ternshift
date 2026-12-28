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
mise run trace --report FILE.tracy summary --by layer      # or --by phase, --top N, --json
mise run trace --report FILE.tracy zones --name gemv > zones.tsv   # one row for each zone
mise run trace --report FILE.tracy summary --within bench.decode   # only the timed decode of bench, without load and warm-up
```

The capture uses `build/ternshift-tracy`, needs a C++ compiler and CMake, and needs no window. All times are on one clock.

- `--within NAME` (`summary` and `zones`) uses only the time inside the CPU zones with that name. It clips a zone that crosses a border, and counts it once.
- `busy_ms` is the time in which one or more dispatches run. `idle_ms` is the rest of `wall_ms`, which includes the time in a submission with no timed dispatch.
- Dispatches can run at the same time, thus `sum_ms` can be larger than `busy_ms`. `attr_ms` divides each moment equally between the dispatches that run at that moment, thus its total is `busy_ms`. It is not the time that a kernel takes alone.
- The idle gap table shows what the submitting thread did during each gap.
- Tracing has a cost: timestamps and events make a run slower. Do not take benchmark numbers from a traced run.
- Work that the engine cannot time (for example dispatches in a conditional block) is not in the kernel table. The summary counts the `untimed:` messages and the zones without times.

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
