// Package tensor holds the host-side model shared by the loader, the quantizers
// and the Vulkan backend: element types with their block layouts (dtype.odin),
// shapes, strides and tensor descriptors (shape.odin), Linux memory telemetry
// and a resource budget (memory.odin), and a persistent worker pool for
// host-side kernels (thread_pool.odin).
//
// Nothing here talks to the GPU; src/vk owns device memory and dispatch.
package tensor
