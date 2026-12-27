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

GPU tests need a real GPU with Vulkan 1.2: on the lavapipe software driver many of them exceed the submission time limit. `--no-gpu-check` skips the driver preflight for CPU-only packages. No test needs a file from someone else's machine: `mise run models` lists the real models some tests use and downloads the ones you ask for.

## Pull requests

- Run `mise run check` and `mise run test --changed`. If your change needs hardware or a model you do not have, say so in the pull request.
- Add a test that fails without the change.
- A performance change states the numbers before and after, the hardware, the model and the command that measured them.
- Code taken from another project needs a compatible license and a comment beside it with the origin, author and license. A whole ported package keeps the upstream license file.
- Use a `type(scope): summary` commit title, as in `git log`.
- [AGENTS.md](AGENTS.md) lists the engine rules that no check can enforce. They apply to people and coding agents alike.

## Adding a test model

Add a row to `testdata/models.tsv` and a member to `modeldir.Model`. Prefer the ISTA-DASLab quantization of a model, then the GGUF published by the lab that trained it. Pin a commit, not a branch, so that reference values stay valid.

By contributing you agree that your work is released under the [MIT license](LICENSE).
