# Shader ISA (gfx803) regression gate

`mise run shader-isa` compiles every shader in `shaders/*.comp` (including
`_portable` / `_subgroup` variants and `qwen4_moe_route_batch`, same set as
`mise run shaders`) and reports per-shader AMD GCN ISA stats for Polaris
(gfx803). It catches bad codegen — e.g. register spills, lost occupancy, or
serial `s_waitcnt vmcnt(0)` stalls from branches in a hot loop (the
qwen4_gemv_m_q8_0 9x-slowdown pattern) — before any GPU benchmark.

## Tool

[Radeon GPU Analyzer](https://github.com/GPUOpen-Tools/radeon_gpu_analyzer)
2.5, offline Vulkan SPIR-V mode (`-s vk-spv-offline -c Ellesmere`; Ellesmere
is gfx803, RX 580). No GPU is used: RGA's offline compiler works from the
`.spv` files alone. Newer RGA (2.9+) dropped gfx8xx ASICs, so 2.5 is pinned.

One-time user-local install (no sudo):

```sh
mkdir -p ~/.local/rga2.5
curl -sL https://github.com/GPUOpen-Tools/radeon_gpu_analyzer/releases/download/2.5/rga-linux-2.5.tgz \
  | tar xz -C ~/.local/rga2.5
ln -sf ~/.local/rga2.5/rga-2.5.0.80/rga ~/.local/bin/rga-gfx803
```

`tools/shader_isa.py` finds RGA via `$RGA`, `rga-gfx803`/`rga` on PATH
(skips ripgrep-all's `rga` — it checks the ASIC list), or
`~/.local/rga*/rga-*/rga`. Note offline (amdllpc) codegen differs in detail
from Mesa ACO on the real driver; treat this as a regression tripwire, not
a perf model.

## Run

```sh
mise run shader-isa                 # compare vs tools/shader_isa_baseline.json
mise run shader-isa --update        # rewrite the baseline (intentional changes only)
mise run shader-isa --shader gemv   # subset (ad-hoc only; not a gate)
python3 tools/shader_isa.py --help  # --no-build, --json PATH
```

Exit code is nonzero on regression. All 125 variants take ~5 s.

## Reading the table

Hot shaders (`qwen4_gemv*`, `gemv_m*`, `qwen4_moe*`, `qwen4_qsa*`,
`qwen4_gdn*`, `lfm3_*`) print first (marked `*`).

| column | meaning |
| --- | --- |
| `vgpr` / `sgpr` | registers used (GCN limits 256 / 104) |
| `lds` | shared-memory bytes, summed from SPIR-V Workgroup variables (RGA reports 0 for Vulkan SPIR-V) |
| `scr` / `spill` | scratch bytes / VGPR+SGPR spills — must stay 0 |
| `waves` | estimated resident waves/SIMD (max 10); see `limiting` in the JSON for which resource caps it |
| `instr` | ISA instruction count |
| `wait0` / `loop0` | `s_waitcnt vmcnt(0)` total / inside a backward-branch loop body (full stalls: no loads in flight) |
| `br` | branch instructions |

`waves` is a lower-bound estimate from register-file/LDS limits; the LDS
term assumes per-wave allocation, so LDS-heavy multi-wave workgroups are
underestimated. It is reliable for spotting *drops*, not as an absolute
occupancy number.

## Regression rules

Flagged when a shader, vs `tools/shader_isa_baseline.json`:

- spills > 0 or scratch > 0;
- waves/SIMD drops;
- VGPR grows by 8 or more;
- `s_waitcnt vmcnt(0)` grows by more than 25% (any growth from 0).

If a change is intentional and reviewed, run
`mise run shader-isa --update` and commit the new baseline with it.
