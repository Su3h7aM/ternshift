// Package vk is a headless Vulkan compute runtime: it loads the Vulkan loader at
// run time, picks a GPU, and exposes buffers, compute pipelines, command
// recording and GPU timestamps without any window or surface.
//
// Contexts are created with vk_init and torn down with vk_destroy. Everything a
// context creates (buffers, pipelines, queries) belongs to the thread that
// created it; the runtime makes no thread-safety promises.
//
// Pipelines share one VkPipelineCache, seeded from and written back to the user's
// cache directory per GPU and driver (see pipeline_cache.odin).
// shader_cache.odin links Bento modules on first use and caches SPIR-V by
// target and a digest of the compiler, module bytes and link options.
//
// submission_log.odin times every submission and keeps the longest, in every build
// with TERNSHIFT_GPU_SUBMISSION_TIMES=1.
// gpu_trace.odin has the hooks for a GPU profiler and gpu_zone for raw transfer
// commands. gpu_trace_tracy.odin gives the zones to Tracy in a build with it.
// work_budget.odin defines profile deadlines and adapts prefill batch sizes
// from completed submissions. A failed wait with work possibly still pending
// stops further submissions and leaves those Vulkan objects for process exit.
// transfer_ring.odin stages slab uploads in reusable coherent GTT slots.
// The compute queue acquires only values the host has observed as complete.
// Each context supports one active upload ring.
//
// Device capabilities come from Vulkan properties, features, queue families and
// memory types. Model executors validate their minimum limits before allocating
// buffers. Shader variants preserve the dispatch geometry selected by the caller.
package vk
