// Package cpu is the pure-Odin host inference backend: quantized matrix-vector
// and matrix-matrix products (matmul.odin, quant_dot.odin), RMSNorm and
// activation kernels (vec.odin), NEOX RoPE, the LFM3 short convolution
// (shortconv.odin), grouped-query attention with an optional sliding window and
// a configurable F32/F16 KV cache (attention.odin), and a reusable zero-alloc
// per-token workspace (scratch.odin).
//
// Kernels borrow every buffer they read or write; none allocates on the hot
// path, so a forward pass only allocates when the caller builds its Scratch and
// KV caches. Weights are raw little-endian GGML blocks tagged with a
// tensor.DType, which keeps the mmap'd GGUF payload zero-copy.
//
// Dispatch goes through tensor.Thread_Pool: passes parallelize over output
// rows/tiles (matmul) and over heads (attention), and every worker writes a
// disjoint region.
package cpu
