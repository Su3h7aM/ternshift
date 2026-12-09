# Colab runner findings (W19-C, on main 96eddb6)

`launch.sh` (local) archives HEAD, rents a Colab GPU, uploads `run.sh`, runs it,
streams results, releases the runtime. `run.sh` (remote) caches apt/Odin/models
under `/content/ternshift-cache` for reuse within one runtime; source is freshly
extracted each run. Models are downloaded by Colab from Hugging Face only —
never uploaded from this machine. No source is pushed anywhere public.

## Invocation

```bash
bash scripts/colab/launch.sh all lfm3 --gpu=T4                       # full suite, cheapest GPU
bash scripts/colab/launch.sh src/vk none --gpu=T4                    # one package
bash scripts/colab/launch.sh qwen4_gemv_f32_matches_cpu none --gpu=T4  # one test (ODIN_TEST_NAMES)
bash scripts/colab/launch.sh all qwen4                               # forces L4 (T4: 12 GiB RAM)
bash scripts/colab/launch.sh all lfm3 --keep-session=NAME            # keep runtime for cache reuse
bash scripts/colab/launch.sh all lfm3 --keep-session=NAME --reuse    # attach to kept runtime
```

Selectors: package path, `all`, or a bare test name (passed as
`-define:ODIN_TEST_NAMES=<name>`; `-test-name:` is not an Odin flag).

## Gotchas found while porting (all fixed in launch.sh/run.sh)

- `colab exec` does not stream subprocess stdout and does not propagate
  `sys.exit` codes. The driver tees child output to `/content/result.log`,
  prints it, and encodes the rc as a `RESULT_RC=` line that launch.sh parses.
- Shaders must mirror `mise run shaders` exactly: `--target-env=vulkan1.2`
  plus, for `#ifndef TERNSHIFT_PORTABLE` shaders, `_portable.spv` /
  `_subgroup.spv` variants. The w17c script used vk1.3 without variants;
  `load_shader` then failed on T4 with "shader file not found" (25/70 vk tests).
- NVIDIA ICD: Colab's loader finds no drivers; point `VK_DRIVER_FILES` at an
  ICD manifest for `/usr/lib64-nvidia/libEGL_nvidia.so.0` (unchanged from w17c).
- Test model paths are hardcoded to `/home/su3h7am/Models/...`; run.sh symlinks
  the cached downloads there so model tests run instead of skipping. The
  RX-only Polaris LFM3 variant is not published on HF, so its tests skip.

## T4 results (main 96eddb6, Tesla T4, subgroup 32, driver 580.328.448)

Warm-cache full run (`all lfm3`): **491 tests, all pass** — src 40, cpu 46,
gguf 16, model 272, quant 11, tensor 19, tokenizer 17, vk 70. `odin check`
(strict vet flags) and shader compile+validate also pass. Real failures: none.
RX-only assertions (device name `AMD Radeon RX 580…`, RX bandwidth targets)
are guarded in current main and skip on T4 — no false failures observed.

Timing: cold first run ~10 min (apt + Odin 77 MB + LFM3 1.1 GB downloads);
warm full run 551 s (vk 247 s, model 222 s, rest <10 s each); warm vk-only
346 s total incl. check+shaders.

Qwen4 (34 GB, 2 shards, `unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_S`) was not
downloaded this round: it forces L4. Same invocation with `qwen4` selects it.
