---
name: kernel-research
description: Research quantization formats, hardware ISAs, model manifests, and existing GPU/CPU kernel implementations before writing or optimizing a kernel in Ternshift. Use to avoid reinventing algorithms or repeating failed experiments.
---

# Kernel Research: Specs, Prior Art, and Hardware

Do not invent algorithms from scratch when a spec, ISA manual, or open-source kernel already solves the problem. Check local project history first, then primary sources.

## Rules

- Always search `EXPERIMENTS.md` before optimizing a kernel (`rg -i -A4 '<kernel_or_tech>' EXPERIMENTS.md`).
- Never download multi-GB model weights just to plan kernel priority. Inspect only the small model manifest JSON to rank formats and tensor shapes by byte volume and tensor count.
- Search the web for each new technique, not only the sources in the table: papers (arXiv), driver and ISA documents, and recent commits of other engines. Read the primary source, not only the search summary.
- Verify every paper or external kernel technique against the target GPU's actual capability flags before implementing it.
- Cite primary sources (spec file, ISA doc, repo path, or commit) for every formula, constant, or hardware throughput claim.

## Research router

| Question | Where to look first | What to extract |
| --- | --- | --- |
| What already failed in Ternshift? | `EXPERIMENTS.md`, `BENCHMARKS.md` | Failed ideas, measured times, `Retry if` conditions |
| How does Ternshift structure kernels? | `src/quant/doc.odin`, `shaders/lib/quant_decode.bento`, `shaders/lib/matvec_core.bento`, `shaders/kernels/gemv.bento`, `src/cpu/hadamard.odin` | Shared libraries, naming, push constants, zero-alloc scratch pattern |
| Which formats/shapes matter most in a model? | Model manifest JSON (e.g. HuggingFace `fitq_manifest.json` or GGUF header) | Tensor count, byte volume per quant code, exact `[N, K]` shapes (especially expert `.down` / `.gate_up`) |
| Exact math & bit layout of a format | Upstream spec and reference codec (e.g. `Morrowmake/fitq` `FORMAT.md`, `spec.py`, `fitq_codec.py`, `a8.py`) | Tile order, bit packing, constants, rounding rule (ties-to-even), floor (`1e-8`), epilogue formula |
| Hardware instruction rates on target GPU | AMD GCN4 / Polaris 10 ISA manual, Mesa RADV/ACO docs | Full-rate vs quarter-rate VALU (`v_mul_lo_u32` vs `v_mad_i32_i24`/`v_fma_f32`), VGPR occupancy thresholds, `dp4a` support |
| Prior Vulkan/RADV kernel techniques | `ggml-org/llama.cpp` Vulkan shaders, `strata-gfx803`, `Cornell-RelaxML/qtip`, `turboderp-org/exllamav3`, `warpgrid`, `dotLLM` | Workgroup tiling, subgroup shuffle loads, algebraic decode simplifications |

## Algebra and hardware filter

Before adopting an optimization from a paper or another engine, check two things:

1. **Hardware match**: Does it require `dp4a`, WMMA, cooperative matrix, or fast `mul24` + small LUTs that the target GPU lacks? If yes, skip it and look for an algebraic or FP32-FMA alternative.
2. **Algebraic simplification**: Check whether a reference formula has a cheaper equivalent on the target ISA.
   Example: in FITQ Q2/Q3 decode, `a - 15 * ((a >> 4) & 0x0F0F0F0F)` equals `(a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)`, removing an integer multiply per step.
