# Odin and Vulkan implementation notes

## Memory placement and planning

Use three storage tiers:

1. **VRAM** for active compute and latency-sensitive tensors.
2. **System RAM** for resident weights and staging buffers that do not fit on the GPU.
3. **NVMe** for mmap-backed cold weights and model data that exceed RAM.

The Strata planner should model tensor residency and transfer cost across all three tiers. For MoE, expert residency is adaptive: keep hot or recently selected experts in VRAM, retain other experts in RAM when possible, and page cold weights from NVMe. Budget against usable capacity after desktop and runtime overhead, not nominal device capacity. Track peak RSS, VRAM and transfer activity together when choosing placement.

## Tensor and buffer separation

The zml design distinction is useful: a **Tensor** describes shape, dtype, strides/layout and semantic operations; a **Buffer** owns or references bytes and their memory location. A tensor may be backed by different storage classes over its lifetime. Keep placement, allocation and transfer policy in buffer/storage abstractions instead of embedding device ownership into tensor shape metadata.

## HRX system notes

Treat the HRX system integration as the boundary for device discovery, memory budgets, synchronization and placement policy. Keep backend-specific handles and Vulkan lifetime rules below that boundary; model scheduling should consume capabilities and resource budgets rather than assume one GPU generation.

## RX 580 / Polaris 10 baseline

Observed device: AMD Radeon RX 580, RADV POLARIS10, 8192 MiB VRAM, Vulkan 1.4.363, Mesa 26.3.1. Vulkan reports subgroup size 64. `dot4x8` acceleration is unavailable; there is no fast packed 2×FP16 path. Do not assume subgroup 32 or accelerated integer dot products. Use FP32 accumulation and scalar or Wave64 execution paths, then benchmark device-specific alternatives. The baseline run used around 1.0 GiB VRAM at idle, so reserve headroom for the desktop.

## Odin dev-2026-12 API surface

The target compiler is `odin dev-2026-12-nightly:709b1cf`. Relevant standard/vendor packages:

- `vendor:vulkan` — Vulkan API bindings.
- `core:dynlib` — dynamic library loading.
- `core:simd/x86` — x86 SIMD support.
- `core:mem/virtual` — virtual-memory allocators and reservations.
- `core:sys/posix` — POSIX system calls and types.
- `core:thread` and `core:sync` — threads and synchronization primitives.

Check installed compiler sources and the repository's locked compiler when an API signature or target detail matters; Odin's nightly APIs can change.
