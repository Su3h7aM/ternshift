// Package model holds the host-side LFM3 model: the sampler that turns logits
// into tokens, the strict GGUF weight loader, and the pre-allocated inference
// state a decode step runs on.
//
// Matrix weights
// LFM3 and Qwen4 select CPU and Vulkan kernels per matrix using its stored
// GGUF dtype. The 31 matrix dtypes share the block layouts in `tensor`.
// Each row must contain whole blocks. Qwen4 auxiliary tensors retain their
// own dtype requirements.
//
// Files
//   - `multimodal.odin` builds Qwen4 image coordinates and injects borrowed
//     embedding rows. A sliced input owns only its `embed_spans` array.
//     Forward calls append at `state.pos` and borrow the input for the call.
//     The first row after the Vulkan index projection holds the first pool's
//     coordinates, followed by one coordinate row per physical token.
//   - `sampler.odin`: `Sampler_Params`, a splitmix64 `Sampler` with greedy,
//     top-k and nucleus sampling, `cross_entropy_loss` and `Perplexity_Acc`.
//   - `lora.odin`: GGUF LoRA adapter loading, validation and CPU delta
//     application. The adapter owns its mapping and decoded F32 operands; the
//     base weights stay immutable and borrow the active adapter through a
//     session-owned pointer. CPU Qwen4 also adapts the linear router
//     (`ffn_gate_inp.weight`) in FP32 before softmax/top-k. The Qwen4 Vulkan
//     executor applies the same router delta on the GPU before route dispatch
//     in decode, prefill, batch and verify, keeps a host operand mirror for the
//     exact F32 route fallback, and suspends incompatible fast Q8_0/BF16 router
//     modes while a router target is active. `lora_vk.odin`, the LFM3 Vulkan
//     executor and the Qwen4 Vulkan hybrid executor carry the GPU runtimes for the same
//     validated adapter. Their shared Vulkan operand helpers support
//     F32/F16/BF16/Q4_K/Q8_0, uploading Q4_K superblocks unchanged and
//     repacking Q8_0 blocks to the 36-byte GPU layout; the LFM3 specialized
//     and fused LoRA kernels compile the same five operand formats. Routed
//     Qwen4 expert pairs (`ffn_gate/up/down_exps.weight`)
//     are validated and indexed as rank-3 per-expert slices in `expert_pairs`;
//     CPU and Vulkan Qwen4 apply a selected expert's A/B to gate/up before
//     SwiGLU and to down before the router-weighted combine in token, prefill,
//     batch and verify, keeping a host mirror for exact fallback routes. Qwen4
//     HC linear targets (down, inject, up, down_inject and output HC down/up)
//     map onto pre-activation projections in token, prefill, batch and verify;
//     split down/inject targets use the row slices of a fused down_inject
//     base, while HC norms, state parameters and convolutions are rejected.
//     Vulkan Qwen4 also applies the three MTP head projections
//     (`blk.<mtp>.nextn.eh_proj`, `nextn.hc_head_down/up`) when the base
//     declares an MTP draft block, while CPU MTP additionally applies the
//     block's dense, router, shared/routed-expert and HC projections. Packed
//     rank-2 PEFT/Unsloth layouts are rejected because GGUF carries no
//     `lora_B_layout` metadata.
//   - `lora_mtp.odin`: validates canonical Qwen4 MTP/draft-block LoRA targets
//     against `block_count - nextn_predict_layers`. CPU MTP applies the linear
//     fusion (`nextn.eh_proj`), HC mixers and head (`nextn.hc_head_down/up`),
//     attention, QSA indexer, router, shared and routed experts, and the
//     shared output head; norms, recurrent state, convolutions, embeddings
//     and separate MTP output heads are rejected. The MTP cache records the
//     active adapter and scale so a non-empty KV/QSA cache is never reused
//     across an incompatible adapter.
//   - `lora_hc.odin`: Qwen4 HC LoRA target validation, fused/split slicing and
//     the CPU pre-activation delta callbacks shared by decode, prefill and the
//     output HC head.
//   - `dflash2_cpu.odin` projects target taps into the draft KV cache and
//     builds proposals with the shared DFlash2 lattice and tree routines.
//     `lfm3_cpu_dflash2.odin` verifies branches against the CPU target and
//     commits the accepted path's KV rows, ShortConv history and taps.
//   - `lfm3_weights.odin`: `LFM3_Config` parsed from GGUF metadata,
//     `LFM3_Layer_Kind`, zero-copy `Tensor_View`, and `LFM3_Weights`, which
//     validates every one of the 287 LFM3 tensors before returning.
//   - `lfm3a_vk.odin`: LFM3-Audio input encoder attached to the LFM3 Vulkan
//     executor: shared conv2d/F32 GEMM downsampler, the 17-layer LFM stack
//     through the existing LFM3 shaders, and a projector whose 2048-wide rows
//     stay in VRAM for the multimodal embedding overlay.
//   - `lfm3a_gen.odin`: LFM3-Audio text/audio generation state machine, the CPU
//     driver, and the codec sink that feeds codes to the LiquidCodec decoder.
//   - `lfm3a_vk.odin`: the LFM3-Audio speech-output Vulkan engine, running the
//     depthformer code head and LiquidCodec decoder on device through the
//     shared LFM3 matmul, norm, attention, ShortConv and activation kernels.
//     Depthformer passes keep the 12 codebook logits rows on device; the codec
//     streams chunks with persistent ShortConv history and F32 attention K/V.
//   - `lfm3_decision.odin` runs a stateless set and returns caller-owned
//     logits in readout order, with one vocabulary row per position.
//   - `lfm3_vl_vk.odin`: the `lfm3vl` vision encoder on Vulkan. It shares the
//     LFM3 executor's device context, uploads projector weights in their stored
//     format and records the encoder with the shared gemm, norm, attention,
//     conv2d, 2D RoPE, elementwise and spatial-merge kernels. Its projected
//     rows stay in a device-local buffer that feeds the multimodal overlay as
//     a device span without a host readback.
//   - `lfm3_state.odin`: `LFM3_State`, the KV caches, ShortConv histories and
//     activation scratch sized once for a maximum sequence length, plus the
//     cache and history helpers a forward pass uses.
//   - `backend_select.odin`: the backend choice. It checks the stored weights
//     against the Vulkan and CPU kernels before any GPU memory is committed, so a
//     quantization without a Vulkan kernel runs on the CPU unchanged and
//     the diagnostic names the tensor and dtype.
//   - `os_profile_linux.odin`: `Execution_Profile`, a Linux host snapshot and
//     the resource policy below.
//   - `qwen4_vk_verify_graph.odin`: batched Qwen4 verify scheduling, with GPU
//     resident-expert planning and timeline readback for CPU misses.
//   - `qwen4_slab.odin` groups mixed expert layouts by aligned gate, up and
//     down sizes. Each class gets one slot per layer per budget round and
//     owns whole buffer chunks. Host slab indices are contiguous. The device
//     table adds a class bias to skip unused indices in partial chunks.
//     Uniform layouts share one pool and copy the host table directly.
//   - `qwen4_router_prefetch.odin` uses a CPU Q8 copy of the next gate to
//     stage at most one expert per token during decode. Start at a different
//     layer each token. Try up to three layers with CPU work to cover the
//     transfer. Count each missing top-k choice as a proposal. Admit the
//     first choice that the CPU has used and only if the ring is empty.
//     The exact next router can use the spare slab once the upload retires.
//     After the graph finishes, a ready hit that passes decode admission
//     keeps its physical slab. The free or evicted slot becomes the spare.
//     Mixed layouts restrict prefetch to the largest pool by slot count.
//     Late hits use the CPU. Wrong guesses never change residency.
//   - `qwen4_vk_decode_graph.odin`: Qwen4 single-token scheduling with
//     residency shared with the verify graph. The unpredicated schedule streams
//     missing routed experts to the GPU; with promotions enabled the transfer
//     fills a victim L1 slab, and frozen residency uses transient scratch
//     slabs. The predicated schedule keeps its host CPU-miss path.
//
// Qwen4 CPU state
// `qwen4_forward_tokens` runs up to 512 prompt rows at a time in layer order.
// Dense projections consume token-major batches and routed experts consume
// per-expert buckets. GDN, QSA and PLE update their histories in position
// order inside each layer. Only the final token needs the output head.
// Prefill allocates a workspace for one chunk and releases it before returning.
// It uses token forwards for single tokens, residency tracking, multiple PLE
// layers, or if the batch workspace cannot be allocated.
//
// If a forward pass returns `ok = false`, call `qwen4_state_reset` before reuse.
// If an MTP step returns `valid = false`, call `qwen4_mtp_state_reset` before reuse.
// In both cases, discard the result and start again at position zero.
//
// Execution profiles
// `Balanced` (the default) and `Performance` both use every physical CPU core.
// They differ only in how the run cooperates with the rest of the machine.
// Balanced asks the kernel for SCHED_BATCH at nice +5 and best-effort I/O at the
// lowest level, requests a low Vulkan queue priority when the driver supports
// it, and splits some dense prefill work across multiple submissions.
// Performance leaves CPU and I/O priority at the default. Both profiles size
// prefill chunks from completed submission times and stop submitting GPU work
// after a one-second wait times out.
// VRAM is sized from the free VRAM sysfs reports minus a profile margin, and
// total VRAM use never crosses the profile's ceiling for the card: Balanced
// keeps its margin plus slack free below the card's full size and Performance
// plans up to the whole card. RAM is sized from `MemAvailable` minus a profile
// margin. Neither profile reserves a fixed fraction of the machine, so an idle
// host runs at full speed in both.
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
