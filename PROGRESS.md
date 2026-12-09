# W18-X Vulkan portability

## Goal

Select Vulkan 1.2 or newer compute pipelines and memory types from device capabilities. Keep RX 580 output bitwise identical and check throughput against `354afd6e`. The acceptance checks include the three repository gates and LFM3 perplexity within 0.02 of RX 580 on both Colab GPUs.

## Done

- Added `ternshift devices`, inference limits and CPU fallback for `--device auto`, property-based memory selection, and native 64-lane, narrower-subgroup, and shared-memory shader variants. `mise run shaders` and `mise run build-release` passed for both the baseline and candidate after rebasing onto `0ef1237`.
- The RX 580 reports a fixed subgroup size of 64, full subgroup support, and no stage support for explicitly requesting a size. It uses the native 64-lane shaders with full subgroups. The WIP also restores the preference for system memory for generic host-visible allocations when both host RAM and host-visible VRAM are available.
- Colab T4 and L4 passed `mise run test`, including 62 Vulkan tests per device, on the pre-rebase snapshot. Both runtimes were released. Caps and full logs are saved locally under `build/w18x/`.
- `cmp` verified bitwise-identical RX 580 logits for LFM3 single-token decode, LFM3 512-token prefill, and Qwen4 single-token decode against `0ef1237`. The 64-token greedy Qwen4 outputs also matched byte-for-byte. See `build/w18x/post-reboot/results/bitwise.log` and `greedy-parity.log`.
- After reboot, `mise run check` and all 477 cases in `mise run test` passed, including 67 in `src/vk`. The fence, clock, and kernel-log monitors reported no stop conditions. The GPU lock was released when the active suite finished. Four focused host-only tests passed with Vulkan drivers disabled. See `build/w18x/post-reboot/results/`.
- LFM3 perplexity with the committed corpus, context 512, and three chunks was 8.8788 on RX 580, 8.8787 on T4, and 8.8803 on L4. All runs scored 765 tokens with the same pinned GGUF, SHA-256 `a5ad16274797220ea1f8a22054a8864e132f0815b61880454aa0fb3c4f0feb2e`. The two differences were 0.0001 and 0.0015. See `build/w18x/rx580/ppl-gate.log`.

| GPU and build | LFM3 pp512, tok/s | LFM3 tg128, tok/s | Qwen4 tg64, tok/s |
|---|---:|---:|---:|
| RX 580 `354afd6e` | 990.89 ± 2.97 | 136.04 ± 0.53 | 18.57 ± 0.57 |
| RX 580 portability | 985.21 ± 5.45 | 136.33 ± 0.43 | 18.37 ± 0.28 |
| Colab T4 | 884.50 ± 1.42 | 105.48 ± 0.68 | |
| Colab L4 | 2070.10 ± 7.66 | 150.59 ± 0.13 | |

The benchmarks used the Performance profile, three repetitions, and `-o:speed -microarch:native -no-bounds-check`. LFM3 weights were read sequentially before timing. RX Qwen4 benchmark logs include per-shard cache residency and used `pp1`. Qwen4's live VRAM budgets and saved expert profiles caused even two baseline runs to differ. The controlled comparison used identical temporary `5800 MiB` overrides and `TERNSHIFT_NO_DISK_CACHE=1` on both builds. The diagnostic source copies and binaries are in `build/w18x/rx580-fixed-plan/`. The override is confined to those copies.

## Next

1. Run the combined GPU battery, including `mise run test-asan`, after integrating the branches on `main`. Per-branch GPU validation ended after the active normal suite finished, as directed by the orchestrator.
2. Colab evidence covers the pre-rebase snapshot on Wave32. Physical Intel Arc and RDNA coverage remains open. Integer-dot, cooperative-matrix, and FP16 arithmetic capabilities are reported. The current acceleration paths use hardware subgroups.

## Incident and artifacts

- On December 9, 2026 the second RX PPL run printed chunk 1, then the external guard reported a fence wait above two seconds. The kernel recorded `ring gfx timeout` at 12:28:21 local time with signaled sequence `3252096` and emitted sequence `3252098`. The orchestrator reported an SMU failure at 12:28:11 and the GPU falling off the bus at 12:28:32. The worker exited 143. The event is recorded in `build/w18x/rx580-final/run.log` and `kernel.log`. The first PPL run completed on the preceding WIP using the same model and native shader selection.
- Caps dumps are `build/w18x/post-reboot/results/caps.log`, `build/w18x/t4-caps.log`, and `build/w18x/l4-caps.log`. The first RX run is under `build/w18x/rx580/`, and the controlled throughput comparison is under `build/w18x/rx580-final/`.
- Guard scripts and the two-second loader shim are under `build/w18x/guard/`. The post-reboot run used `monitor-post-reboot.py` to watch both clock counters and the boot's kernel journal.

## Research

- `/home/su3h7am/Projects/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:5273` covers capability chains and pipeline variants.
- `/home/su3h7am/Projects/TensorFold/engines/vulkan_tf/src/gpu_init.zig:123` and `gpu_pipeline.zig:18` cover Vulkan device and pipeline setup.
- `/home/su3h7am/Projects/Strata/docs/INTEL_INT8_EXPERTS.md:52` covers Intel expert quantization.
- Bookmark `su3h7am/w17c-colab`, commit `bc8a69a`, contains `scripts/colab/FINDINGS.md` and Colab setup scripts.
