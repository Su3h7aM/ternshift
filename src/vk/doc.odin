// Package vk is a headless Vulkan compute runtime: it loads the Vulkan loader at
// run time, picks a GPU, and exposes buffers, compute pipelines, command
// recording and GPU timestamps without any window or surface.
//
// Contexts are created with vk_init and torn down with vk_destroy. Everything a
// context creates (buffers, pipelines, queries) belongs to the thread that
// created it; the runtime makes no thread-safety promises.
package vk
