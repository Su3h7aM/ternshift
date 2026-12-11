# Ternshift

**Adaptive inference. Hardware-aware by design.**

Ternshift is a local AI inference engine designed from the ground up in Odin, targeting native CPU execution and Vulkan compute, with adaptive multi-tier memory management at its core.

Built for personal computers, workstations, and consumer hardware, Ternshift aims to deliver high-performance inference without monopolizing system resources.

> Run the model. Keep your machine yours.

## Vision

AI inference should adapt to the hardware, not force the hardware to adapt to the model.

Running increasingly capable AI models locally requires more than optimized compute kernels. It requires intelligent memory management, efficient data movement, heterogeneous execution, and awareness of the environment in which inference takes place.

Ternshift treats storage, system memory, and GPU memory as a unified, software-managed resource hierarchy.

Rather than relying exclusively on static model placement, Ternshift aims to continuously adapt to model access patterns, execution costs, hardware capabilities, and available system resources.

The goal is not simply to achieve the highest possible tokens per second. It is to achieve the best sustainable inference performance within a given resource budget.

### Portability and Runtime Kernel Selection

The architectural goal is one distribution per host OS and architecture, selecting among compatible implemented CPU and Vulkan kernels at runtime. CPU legality should follow the CPU and OS-enabled ISA state; Vulkan legality should follow enabled features, subgroups, and device limits. Keep legality separate from measured performance, and preserve useful portable and alternative paths for future model families and devices. RX 580 and Zen 3 remain active tuning focuses. This is future design direction, not a statement of current guarantees or a requirement to implement it now.

## Core Principles

- **Performance first.** Extract as much performance as possible from modern CPUs and GPUs.
- **Resource awareness.** Respect the resources required by the operating system and other applications.
- **Adaptive execution.** Make runtime decisions based on actual workload behavior.
- **Local-first.** Designed primarily for personal computers, not dedicated inference servers.
- **Hardware portability.** Use native CPU execution and Vulkan compute without vendor-specific compute backends.
- **Minimal dependencies.** Build the inference runtime from scratch in Odin wherever practical.
- **Predictable behavior.** Make memory consumption, execution decisions, and performance observable and configurable.

## Architecture

### Qwen4 Models With a Separate Ngram Table

Pass the trunk GGUF as the model path and the matching ngram GGUF with
`--ngram`. The files can have independent names and live in different directories.

```sh
ternshift inspect ./Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ngram ./tables/Qwen4-35B-A3B-ngram-Q8_0.gguf
```

`inspect` reads the combined tensor inventory without loading inference weights.
For generation and scoring, the inference backend also checks the tensor
formats it supports. The current Qwen4 inference backend requires an IQ4_NL
ngram table. Ordinary numbered split GGUFs still open by passing the model
path alone.

### Three-Tier Memory Architecture

Memory management is a fundamental component of Ternshift, not an optional offloading mechanism added after the fact.

The engine is designed around three distinct memory tiers:

| Tier | Storage | Role |
|---|---|---|
| L1 — Hot | GPU VRAM | Frequently accessed or performance-critical model data |
| L2 — Warm | System RAM | CPU-resident model data and GPU staging |
| L3 — Cold | SSD / NVMe | Disk-backed model data loaded on demand |

Model weights and other eligible data may be dynamically promoted or demoted between these tiers according to their access patterns, execution requirements, and the current resource budget.

The engine aims to avoid unnecessary data transfers, excessive memory allocation, and inefficient static placement.

### Adaptive Residency Management

Ternshift's residency manager is intended to determine where model data should reside at any given moment.

Placement decisions may consider:

- Access frequency and recency.
- Predicted future demand.
- Tensor size and transfer cost.
- CPU and GPU execution performance.
- Available RAM and VRAM.
- Storage bandwidth and latency.
- Current memory pressure.
- User-defined resource limits.

Frequently accessed data may remain in GPU memory, while less frequently accessed data resides in system memory or persistent storage.

Promotion and eviction decisions should account for their actual performance benefit, avoiding unnecessary movement and memory thrashing.

### Mixture-of-Experts Optimization

Mixture-of-Experts (MoE) architectures are a primary design consideration for Ternshift.

Unlike dense models, MoE models activate only a subset of their experts for a given token. This creates opportunities for efficient memory residency and selective computation.

Ternshift aims to leverage these access patterns through:

- Dynamic expert residency across VRAM, RAM, and storage.
- Per-layer and per-expert access tracking.
- Adaptive expert caching.
- Predictive expert prefetching.
- Asynchronous weight transfers.
- Cost-aware expert eviction.
- CPU execution of eligible non-GPU-resident experts.
- Selective GPU acceleration based on execution and transfer costs.

An expert that is frequently activated may remain in VRAM. An occasionally used expert may reside in RAM, while infrequently accessed experts may remain backed by storage.

The runtime should dynamically determine whether transferring an expert to the GPU or executing it directly on the CPU is more efficient.

These optimizations must preserve the model's routing semantics. Memory placement must not change which experts the model selects.

### Heterogeneous Execution

Ternshift is designed around two execution backends.

#### Native CPU

- Native Odin compute kernels.
- Architecture-specific SIMD optimizations.
- Multithreaded tensor operations.
- Cache-aware computation.
- Quantized inference.
- Configurable thread and CPU resource usage.

#### Vulkan Compute

- Cross-vendor GPU acceleration.
- Optimized compute shaders.
- Quantized GPU kernels.
- Explicit memory management.
- Asynchronous execution and data transfers where supported.
- Compute and transfer overlap where supported by the hardware.

Vulkan inference requires Vulkan 1.2 or newer, at least 256 compute invocations per
workgroup and along its X axis, 32 KiB of compute shared memory, and 16 storage
buffer descriptors per compute stage and per descriptor set. The storage buffer
range must cover the largest descriptor range used for the chosen model and
context. `ternshift devices` prints the selected GPU's limits and available shader
features. With `--device auto`, inference can fall back to the CPU when Vulkan
cannot run the model.

Memory selection uses Vulkan memory properties. Device-local allocations stay
on device-local heaps, and readback prefers host-cached coherent memory.
The device report includes the total host-visible device-local heap size, which
shows how much device memory the driver exposes to the host through the BAR or
unified memory.

`mise run shaders` builds native 64-lane kernels, variants that combine narrower
hardware subgroups, and shared-memory variants for devices without the subgroup
operations. The dispatch and tensor layouts are shared across these variants.

Build the Qwen4 Vulkan parity tests with `-define:QWEN4_VK_F32_KV=true` to use
FP32 KV storage and check decode/verify parity without binary16 cache rounding.

CPU and GPU execution should be complementary rather than mutually exclusive.

The runtime scheduler aims to select the most appropriate execution device based on data residency, computational cost, transfer overhead, synchronization requirements, and resource availability.

CUDA, ROCm, Metal, and OpenCL backends are intentionally outside the project's scope.

### Intelligent Runtime Scheduler

The scheduler is responsible for coordinating computation, memory residency, and data movement.

Its responsibilities include:

- Selecting execution devices.
- Scheduling tensor operations.
- Coordinating asynchronous memory transfers.
- Managing model data dependencies.
- Predicting upcoming data requirements.
- Balancing CPU and GPU workloads.
- Responding to changing resource availability.
- Preventing unnecessary memory thrashing.

The scheduling policy should be cost-aware. Moving data to a faster memory tier is only beneficial when the expected execution gains justify the transfer and synchronization overhead.

### Resource-Aware Inference

Ternshift is designed for machines that have responsibilities beyond AI inference.

A user may be running an AI coding agent while simultaneously using an IDE, browser, terminal, containers, and other applications.

The engine should coexist with these workloads rather than compete for every available resource.

Planned capabilities include:

- Configurable RAM and VRAM budgets.
- Reserved system memory.
- Configurable CPU thread limits.
- GPU memory pressure monitoring.
- Adaptive memory reclamation.
- Configurable storage and prefetching budgets.
- Runtime adjustment of memory residency.
- Explicit handling of workloads that exceed available resource budgets.

The engine should be capable of releasing resources when other applications require them and utilizing additional resources when they become available, within user-defined limits.

The objective is sustainable performance, not unrestricted hardware consumption.

## Model Support

The initial focus is on autoregressive transformer-based language models, including dense and Mixture-of-Experts architectures.

Planned capabilities:

- Dense transformer inference.
- Mixture-of-Experts inference.
- GGUF model loading.
- Multiple weight quantization formats.
- Configurable context lengths.
- Efficient KV cache management.
- Disk-backed model weights.
- Streaming token generation.
- Hybrid CPU and GPU inference.

Support for additional architectures and modalities may be introduced as the runtime matures.

The core architecture should remain independent of any specific model family.

For greedy LFM3 Vulkan generation, `ternshift run --draft N` enables prompt
lookup with up to `N` candidate tokens per verification pass. Use 1 through 4
to enable it or 0 for ordinary greedy decoding. The verifier adjusts its draft
length based on recent acceptance and reports accepted and proposed counts.

Qwen4's Vulkan hybrid backend defaults to `--accuracy exact`, which uses F32
router weights. With `--accuracy fast`, it uses Q8_0 router weights for decode,
prefill, and speculative decoding. The Q8_0 tables use about a quarter of the
VRAM of F32 tables, leaving more room for expert slabs. When the router can't fit
in VRAM, `fast` uses Q8_0 on the host. Quantization can change which experts are
selected. Set `TERNSHIFT_QWEN4_GPU_ROUTER=0` to force host routing with either
accuracy setting.

## Intended Use Cases

Ternshift is designed primarily for:

- Local AI coding agents.
- Personal AI assistants.
- Long-running autonomous agents.
- Embedded AI applications.
- Offline AI systems.
- Consumer hardware with limited VRAM.
- Workstations running multiple concurrent workloads.
- Running models whose weights exceed available RAM or VRAM, where practical.

Ternshift prioritizes interactive inference, resource efficiency, responsiveness, and sustainable performance over datacenter-oriented throughput.

## Technology

| Component | Technology |
|---|---|
| Core runtime | Odin |
| CPU backend | Native Odin / SIMD |
| GPU backend | Vulkan Compute |
| GPU kernels | SPIR-V |
| Memory management | Adaptive three-tier residency |
| Model format | GGUF — planned |
| Primary environment | Personal computers and workstations |

The runtime is intended to be implemented in Odin without relying on an existing inference engine or external tensor execution framework.

Platform APIs, Vulkan drivers, and shader tooling remain necessary components of the underlying ecosystem.

## Observability

`run` and `bench` report inference timings, Vulkan submission and dispatch latency, and Qwen4 expert placement with `--metrics`. Use `--metrics-json <path>` to save a per-step report and Perfetto timeline. See [Collecting performance metrics](docs/performance-metrics.md) for commands and field definitions.

Balanced stress runs can also report compositor presentation gaps. See [Measuring desktop responsiveness](docs/desktop-responsiveness.md).

Ternshift aims to expose metrics such as:

- Prompt processing throughput.
- Token generation throughput.
- Time to first token.
- RAM and VRAM consumption.
- CPU and GPU utilization.
- Storage read throughput.
- Expert activation frequency.
- Memory residency distribution.
- Cache hit and miss rates.
- Promotion and eviction events.
- Data transfer latency.
- Per-device execution time.

These metrics should support both runtime optimization and user-facing diagnostics.

## Design Philosophy

**Memory is a hierarchy, not a boundary.**

A model should not be considered inherently unusable simply because its weights exceed GPU memory.

**Data movement is part of computation.**

Transferring a tensor can be more expensive than computing with it in its current location. Execution decisions must account for both.

**Available memory is not necessarily expendable memory.**

The engine should respect the system's broader resource requirements.

**Adaptation is a first-class capability.**

Static configuration is useful, but real workloads, access patterns, and resource availability change over time.

**Efficiency matters as much as speed.**

Inference should be evaluated not only by tokens per second, but also by latency, memory consumption, transfer overhead, energy efficiency, and system responsiveness.

## Non-Goals

- Training or fine-tuning models.
- Becoming a general-purpose machine learning framework.
- Supporting every available GPU compute API.
- Prioritizing distributed datacenter inference.
- Maximizing benchmark results at the expense of system responsiveness.
- Silently modifying model behavior to reduce resource usage.

## Roadmap

### Phase 1 — Runtime Foundation

- Tensor representation and memory allocation.
- Three-tier memory architecture and residency interfaces.
- Hardware capability detection.
- Explicit resource budgets.
- Disk-backed weight loading.
- Basic CPU compute kernels.
- Vulkan compute initialization.
- Model loading and validation.

### Phase 2 — Functional Inference

- Dense transformer execution.
- Tokenization and sampling.
- Quantized CPU kernels.
- Vulkan tensor operations.
- KV cache management.
- Hybrid CPU and GPU execution.
- Basic memory promotion and eviction.
- Streaming text generation.

### Phase 3 — Adaptive Execution

- Runtime access-pattern tracking.
- Dynamic memory residency policies.
- Asynchronous data transfers.
- Prefetching and eviction strategies.
- Resource pressure monitoring.
- Cost-aware execution scheduling.

### Phase 4 — Mixture-of-Experts

- MoE model execution.
- Expert activation profiling.
- Dynamic expert placement.
- Predictive expert prefetching.
- Expert-level CPU and GPU scheduling.
- Adaptive expert cache optimization.

### Phase 5 — Performance and Ecosystem

- Architecture-specific kernel optimization.
- Advanced quantization support.
- Memory bandwidth optimization.
- Long-context inference.
- Runtime diagnostics and profiling.
- Embeddable inference library.
- Command-line interface.
- OpenAI-compatible API server.
- Integration with local AI agents.

## Testing With Real Models

`mise run test` runs without any model files. Tests that read a real GGUF find it
under the directory in `TERNSHIFT_MODEL_DIR` and print a one-line `SKIPPED:`
message when the variable is unset or the file is missing. The expected layout:

```text
$TERNSHIFT_MODEL_DIR/
  LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Q4_K_S.gguf
  LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Polaris-4K.gguf      (RX 580 tests only)
  Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
  Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf
```

Run them with `TERNSHIFT_MODEL_DIR=/path/to/models mise run test`. The lookup lives
in `src/modeldir`.

## Project Status

Ternshift is currently in the design and early development stage.

This document describes the project's intended architecture, design principles, and development direction. Features listed here should not be considered implemented or production-ready unless explicitly stated otherwise.

## License

To be determined.

---

**Ternshift — Adaptive inference for the hardware you already own.**

