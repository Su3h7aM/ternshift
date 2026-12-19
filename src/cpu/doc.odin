// Package cpu is the pure-Odin host inference backend: quantized matrix-vector
// and matrix-matrix products (matmul.odin, quant_dot.odin), RMSNorm and
// activation kernels (vec.odin), NEOX RoPE, the LFM3 short convolution
// (shortconv.odin), grouped-query attention with an optional sliding window and
// independently configurable key and value formats (attention.odin), and a reusable zero-alloc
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
//
// On AVX2, packed_k_amd64.odin interleaves eight Q4_K, Q5_K or Q6_K rows in
// worker-local storage for at least 16 tokens, whole eight-row tiles and
// up to 8192 columns. Short or ragged jobs retain the original reduction. The
// integer codes, scales and minima retain their stored values. The same tile
// interleaves eight Q8_0 rows against four Q8_0 activations without changing
// any stored weight value. Four Q8_K activations share each load. Each signed 16-bit partial sum
// covers at most 16 Q4_K, 8 Q5_K or 4 Q6_K products before widening, so
// even the largest codes times -128 fit. Products and minimum corrections
// accumulate separately. Changing the reduction order can affect rounding.
// Causal attention pairs early and late queries within each KV head to
// spread long histories over the workers.
//
// Qwen4's `qwen4_gdn_recurrent_batch` takes packed token-major Q, K, V, decay
// and beta buffers and writes packed token-major outputs. The recurrent
// matrix is value-head-major and persists across batches. Output and state
// must be disjoint from each other and from the inputs. Each worker processes
// its value heads in token order, including when using the interleaved layout.
package cpu
