// Package model holds the host-side LFM3 model: the sampler that turns logits
// into tokens, the strict GGUF weight loader, and the pre-allocated inference
// state a decode step runs on.
//
// Files
//   - `sampler.odin`: `Sampler_Params`, a splitmix64 `Sampler` with greedy,
//     top-k and nucleus sampling, `cross_entropy_loss` and `Perplexity_Acc`.
//   - `lfm3_weights.odin`: `LFM3_Config` parsed from GGUF metadata,
//     `LFM3_Layer_Kind`, zero-copy `Tensor_View`, and `LFM3_Weights`, which
//     validates every one of the 287 LFM3 tensors before returning.
//   - `lfm3_state.odin`: `LFM3_State`, the KV caches, ShortConv histories and
//     activation scratch sized once for a maximum sequence length, plus the
//     cache and history helpers a forward pass uses.
//
// Ownership
// `lfm3_weights_load` borrows an open `gguf.File` and every `Tensor_View` keeps
// pointing into its mappings, so the file must outlive the weights and must be
// opened with `.Mmap` or `.Auto`. `LFM3_Weights` owns its layer table and its
// config slices; `LFM3_State` borrows the config (and copies it), and owns every
// cache and scratch buffer it allocates. Both have a `destroy` that releases
// exactly what they own and a zero value that destroys cleanly.
//
// Allocation budget
// Loading and state construction allocate once. `sample`, the loss helpers and
// the state cache helpers allocate nothing, so a decode step can run with an
// allocator that refuses to allocate at all.
//
// Dependencies
// The package imports only `src/gguf` and `src/tensor`. Kernels, tokenization and
// device work stay in their own packages, so this one can grow without coupling
// the loader to an execution backend.
package model
