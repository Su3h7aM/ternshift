package model

// LFM3 Vulkan compute executor.
//
// This file is the device counterpart of the host loader in `lfm3_weights.odin`:
// `lfm3_vk_init` takes already-loaded weights, uploads all 287 LFM3 tensors into
// one device-local weight arena, and pre-allocates every activation, KV cache,
// ShortConv history and descriptor set a forward pass touches. It hands each
// mapped GGUF page back to the kernel as it goes (`MADV_DONTNEED`), so Peak RSS
// stays at the staging footprint instead of the whole 1 GiB file, and the caller
// is free to close the model as soon as init returns. A forward pass then records
// one command buffer and allocates nothing on the host or the device.
//
// Execution shape
//   - Decode (`T == 1`) runs the Wave64 quantized GEMV kernels, one dispatch per
//     weight matrix, with independent matrices issued back to back between two
//     barriers (`q`/`k`/`v`/gate). A decode token streams about 1 GiB of weights
//     and does almost no arithmetic per byte, so this path is a bandwidth test:
//     what matters is how many waves each dispatch keeps in flight and how many
//     dependent dispatches the layer graph forces, because a compute barrier
//     between two dispatches drains the machine and costs about ten microseconds
//     on Polaris10 - a quarter of the token. It therefore fuses the FFN gate/up
//     pair with SwiGLU into one kernel, fuses each ShortConv layer's in_proj
//     GEMV with its per-channel conv (one lane group owns rows c, d + c and
//     2d + c of a channel), fuses each layer's post-norm / residual /
//     next-norm trio into one kernel, splits the tall `down` projection across
//     four waves of the reduction dimension so it fills the device, and reduces
//     the logits on the device so a greedy step downloads a kilobyte instead of
//     half a megabyte.
//   - Prefill (`T > 1`) runs the tiled `gemm_q{4,5,6}_k` kernels instead, which
//     dequantize a weight block once per 128x64 output tile instead of once per
//     token and keep the multiply in an 8x4 register tile. Attention swaps the
//     decode kernel for `attn_gqa_prefill` when its selected variant fits the
//     device's shared-memory limit. That kernel tiles the queries (32 rows per
//     workgroup) and streams the keys through shared memory with an online
//     softmax, which is about 1.7x faster at T = 512. Smaller devices use the
//     batch-aware decode kernel for the same rows.
//   - Everything else (embedding, RMSNorm, RoPE, attention, ShortConv, SwiGLU)
//     uses the `lfm3_*` kernels, which are all batch-aware. The two norm kernels
//     reduce with `subgroupAdd` and spread one row over four waves, and attention
//     splits the visible key range across the waves of its workgroup and merges
//     the online-softmax state once, because a decode step gives the norm one
//     workgroup and attention sixteen.
//
// Two command buffer / fence pairs are created at init and reused for every
// forward, so a token allocates no Vulkan object. A decode loop hands position p
// right after p - 1, so while a step runs the host records the next one into the
// other pair; recording is 0.13 ms of a token and it used to sit between the fence
// wait and the submit.
//
// Tensors live in three arenas (`weights`, `acts`, `state`) and every descriptor
// binds an explicit byte offset, which keeps the graph free of per-token
// descriptor writes: the only dynamic binding, the final norm's row offset,
// changes with the batch size, not per token.
//
// Layer graph, matching `llama_model_lfm3::graph` in llama.cpp (the reference
// these logits are verified against). The post norms act on the mixer output
// **before** the residual add, not on the residual stream:
//
//	h   = rms_norm(x, attn_norm)
//	m   = mixer(h)                      # ShortConv or gated GQA attention
//	m   = rms_norm(m, attn_post_norm)   # when the file has post norms
//	s   = m + x                         # attention residual
//	h2  = rms_norm(s, ffn_norm)
//	y   = down(silu(gate(h2)) * up(h2))
//	y   = rms_norm(y, ffn_post_norm)    # when the file has post norms
//	x   = y + s                         # FFN residual
//
// Because the residual add writes back over the layer input, every layer uses
// the same two hidden buffers: `x_a` in and out, `x_b` for the running sum.
//
// Dependencies: `../vk` for the device objects and `../tensor` for the dtype set.
// This is the only file in the package that talks to Vulkan.

import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"
import "core:sys/linux"
import "core:time"
import "vendor:vulkan"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

// LFM3_VK_GEMM_TILE is the number of tokens one GEMM workgroup covers. It must
// match TILE_TOKENS in shaders/gemm_q{4,5,6}_k.comp.
LFM3_VK_GEMM_TILE :: 64

// LFM3_VK_GEMM_ROWS is the number of weight rows one GEMM workgroup covers. It
// must match TILE_ROWS in shaders/gemm_q{4,5,6}_k.comp.
LFM3_VK_GEMM_ROWS :: 128

// LFM3_VK_GEMM_SMALL_ROWS is the row tile of the dense GEMM half-height variant
// used when the 128-row tile leaves the device under-filled on short batches.
LFM3_VK_GEMM_SMALL_ROWS :: 64

// LFM3_VK_GEMM_SMALL_MAX_GROUPS is the dense workgroup count below which a
// short-batch GEMM takes the 64-row tile, doubling the workgroup count.
LFM3_VK_GEMM_SMALL_MAX_GROUPS :: 64

// LFM3_VK_GEMV_ROWS_PER_LANE matches ROWS_PER_LANE in shaders/gemv_q{4,5,6}_k.comp.
LFM3_VK_GEMV_ROWS_PER_LANE :: 4

// LFM3_VK_GEMV_FUSED_ROWS_PER_LANE matches ROWS_PER_LANE in
// shaders/lfm3_fused_gate_up_swiglu_q4_k.comp, which streams two matrices per
// row walk and holds up better with two rows per lane.
LFM3_VK_GEMV_FUSED_ROWS_PER_LANE :: 2

// LFM3_VK_GEMV_SPLIT_ROWS_PER_LANE matches ROWS_PER_LANE in
// shaders/lfm3_gemv_split_q{4,5,6}_k.comp: the four-wave K-split variants always
// run one row block of this many rows per workgroup, with all 64 lanes of a wave
// on the same rows. Six is the widest block that still fits the register file of
// the split kernel; eight spills and loses 6%.
LFM3_VK_GEMV_SPLIT_ROWS_PER_LANE :: 6

// LFM3_VK_GEMV_SPLIT_MIN_K is the narrowest reduction dimension that still fills
// a wave of the K-split kernel: each of its four waves owns k / (4 * 32) units of
// 32 elements, and one wave is 64 lanes.
LFM3_VK_GEMV_SPLIT_MIN_K :: 4096

// LFM3_VK_GEMV_SPLIT_MAX_ROWS is the widest matrix the K-split kernel takes: at
// six rows per workgroup, 4096 rows already fill 683 workgroups, which is about
// nineteen waves per CU on a 36 CU part and needs no splitting.
LFM3_VK_GEMV_SPLIT_MAX_ROWS :: 4096

// LFM3_VK_GEMV_SPLIT_UNDERFILLED_GROUPS is the workgroup count below which the
// plain plan is considered under-filled: 512 workgroups is about fourteen waves
// per CU on a 36 CU part, which is where the decode GEMVs lose bandwidth.
LFM3_VK_GEMV_SPLIT_UNDERFILLED_GROUPS :: 1024

// LFM3_VK_GEMV_UNIT is the number of elements one GEMV lane covers per pass.
LFM3_VK_GEMV_UNIT :: 32

// LFM3_VK_WEIGHT_TAIL_BYTES is the slack after every weight tensor. The Q6_K
// kernels fold an odd-width block header into a 32-bit word and read up to one
// word past the last block.
LFM3_VK_WEIGHT_TAIL_BYTES :: 16

// LFM3_VK_WEIGHT_ALIGN keeps every weight tensor start aligned to a cache line
// and to the device's storage-buffer offset alignment.
LFM3_VK_WEIGHT_ALIGN :: 256

// LFM3_VK_DESCRIPTOR_SETS and LFM3_VK_DESCRIPTOR_STORAGE bound the executor's
// private descriptor pool: each weight matrix needs a GEMV set and a GEMM set
// because the two pipelines own different descriptor set layouts.
LFM3_VK_DESCRIPTOR_SETS :: 2048
LFM3_VK_DESCRIPTOR_STORAGE :: 8192

// LFM3_VK_MAX_BATCH is the prefill depth the activation arena is sized for when
// the caller does not ask for one.
LFM3_VK_MAX_BATCH :: 512

// LFM3_VK_MAX_SEQ caps the default KV cache length: the observed files declare a
// 262144-token context, and an F32 cache for every attention layer at that size
// would not fit in VRAM.
LFM3_VK_MAX_SEQ :: 4096

// LFM3_VK_KV_INITIAL_ROWS is the default first KV cache capacity. The cache
// grows on demand up to `max_seq`, so a 256K-token `--ctx` does not reserve
// gigabytes of VRAM for a session that only ever uses a few thousand tokens.
LFM3_VK_KV_INITIAL_ROWS :: 4096

// LFM3_VK_KV_GROW_ALIGN_ROWS rounds a budget-limited growth step, so a cache
// that cannot double still grows in whole steps instead of one row at a time.
LFM3_VK_KV_GROW_ALIGN_ROWS :: 1024

// LFM3_VK_PROFILE_MAX_OPS bounds the per-forward timestamp count: one op per
// layer stage (four norms, five projections, mixer, SwiGLU).
LFM3_VK_PROFILE_MAX_OPS :: 512

// LFM3_VK_STAGING_BYTES is the bounce buffer used for uploads and the device-side
// zero fill. Keeping it small bounds Peak RSS during load.
LFM3_VK_STAGING_BYTES :: 16 << 20

// LFM3_VK_ARGMAX_LANES and LFM3_VK_ARGMAX_PER_THREAD mirror LANES and
// PER_THREAD in `argmax.bento`: one argmax workgroup covers
// LANES * PER_THREAD logits and reports one candidate.
LFM3_VK_ARGMAX_LANES :: 256
LFM3_VK_ARGMAX_PER_THREAD :: 4

// LFM3_VK_ATTN_PREFILL_TILE mirrors BQ in attn_gqa.bento.
LFM3_VK_ATTN_PREFILL_TILE :: 32

@(private)
LFM3_VK_PERFORMANCE_PREFILL_TOKENS :: LFM3_VK_MAX_BATCH
LFM3_VK_BALANCED_PREFILL_TOKENS :: 64
LFM3_VK_BALANCED_PREFILL_LAYERS :: 4
LFM3_VK_BALANCED_GENERATION_LAYERS :: 3
LFM3_VK_BALANCED_GENERATION_TARGET_NS :: 15_000_000
LFM3_VK_WIDE_PREFILL_LAYERS :: 2
LFM3_VK_PERFORMANCE_PREFILL_LAYERS :: 8
LFM3_VK_PASS_SLICE_MAX :: 16
LFM3_VK_PERFORMANCE_PASS_LAYERS :: 4
LFM3_VK_GENERATION_PREFILL_SEED_CONTEXT :: 2048
LFM3_VK_PREFILL_DISPATCH_WORK :: u64(1) << 31

// LFM3_VK_ATTN_PREFILL_MAX_HEAD_DIM is the widest head the tiled prefill kernel
// handles: its Q tile is staged as head_dim / 4 vec4s per row against
// MAX_DIM_VEC 32, and its V row is 64 vec2 slots.
LFM3_VK_ATTN_PREFILL_MAX_HEAD_DIM :: 128

// LFM3_Vk_Error is the closed set of executor failures. `None` means success.
LFM3_Vk_Error :: enum {
	None,
	Device_Unavailable,
	Unsupported_Device,
	Weights_Load,
	Shader_Missing,
	Pipeline_Failed,
	Descriptor_Failed,
	Out_Of_Memory,
	Buffer_Failed,
	Invalid_Argument,
	Batch_Too_Large,
	Sequence_Too_Long,
	Submit_Failed,
	Transfer_Failed,
	Unsupported_Quant,
}

// lfm3_vk_error_string names a failure for diagnostics and test output.
lfm3_vk_error_string :: proc(err: LFM3_Vk_Error) -> string {
	switch err {
	case .None:
		return "no error"
	case .Device_Unavailable:
		return "no usable Vulkan compute device"
	case .Unsupported_Device:
		return "device does not meet the Vulkan inference limits"
	case .Weights_Load:
		return "could not load LFM3 weights"
	case .Shader_Missing:
		return "could not load the required Vulkan shader"
	case .Pipeline_Failed:
		return "compute pipeline creation failed"
	case .Descriptor_Failed:
		return "descriptor allocation failed"
	case .Out_Of_Memory:
		return "host allocation failed"
	case .Buffer_Failed:
		return "device buffer creation failed"
	case .Invalid_Argument:
		return "invalid argument"
	case .Batch_Too_Large:
		return "batch larger than the pre-allocated maximum"
	case .Sequence_Too_Long:
		return "sequence position beyond the KV cache"
	case .Submit_Failed:
		return "command submission failed"
	case .Transfer_Failed:
		return "device transfer failed"
	case .Unsupported_Quant:
		return "unsupported weight quantization format"
	}
	return "unknown error"
}

// LFM3_Vk_Op is one profiled stage. The timestamp profiler accumulates GPU
// nanoseconds per member across a forward pass.
LFM3_Vk_Op :: enum u8 {
	Embed,
	Norm,
	Qkv,
	Qk_Norm_Rope,
	Attn,
	Shortconv,
	Ffn_Gate_Up,
	Ffn_Down,
	Lm_Head,
	Argmax,
}

// LFM3_VK_OP_COUNT is the number of profiled stages.
LFM3_VK_OP_COUNT :: 10

// lfm3_vk_op_name is the label the benchmark prints for each stage.
lfm3_vk_op_name :: proc(op: LFM3_Vk_Op) -> string {
	switch op {
	case .Embed:
		return "embed"
	case .Norm:
		return "rms_norm"
	case .Qkv:
		return "qkv_gemv"
	case .Qk_Norm_Rope:
		return "qk_norm_rope"
	case .Attn:
		return "attn"
	case .Shortconv:
		return "shortconv"
	case .Ffn_Gate_Up:
		return "ffn_gate_up"
	case .Ffn_Down:
		return "ffn_down"
	case .Lm_Head:
		return "lm_head"
	case .Argmax:
		return "argmax"
	}
	return "unknown"
}

// LFM3_Vk_Options configures a device executor.
//
// `max_seq` is the longest sequence the executor accepts (0 selects
// min(context_length, 4096)), `max_batch` the deepest prefill (0 selects 512), and
// `profile` enables the GPU timestamp pass. Larger values cost VRAM, never
// correctness.
//
// The KV cache does not reserve `max_seq` rows up front: it starts at
// `kv_initial_rows` (0 selects min(max_seq, max(4096, 2 * max_batch))) and grows
// on demand, keeping its cached prefix, until it reaches `max_seq`.
//
// `low_priority` asks the driver for a low global queue priority, the Balanced
// policy on a machine that also runs a compositor. It is ignored when the driver
// has no global-priority extension.
//
// `score_batch` enables the all-rows logits scorer and is the deepest batch one
// `lfm3_vk_forward_batch_logits` call accepts. It costs `score_batch * vocab_size`
// floats of VRAM and the same again of mapped host memory, which is why a
// perplexity run asks for it explicitly and every other caller leaves it at zero.
//
// `cache_type_k` and `cache_type_v` choose the KV cache formats (`.Auto` is F16).
// F16 for both keeps the binary16 kernels and the fused decode; any other pair
// runs the typed attention variants. Block formats need a head size that is a
// multiple of 32.
LFM3_Vk_Options :: struct {
	max_seq:      int,
	max_batch:    int,
	profile:      bool,
	low_priority: bool,
	score_batch:  int,
	kv_initial_rows: int,
	cache_type_k:    quant.KV_Cache_Type,
	cache_type_v:    quant.KV_Cache_Type,
	on_submit_timeout: proc(timeout_ns: u64) -> !,
}

// Arena_Space names the device buffer a tensor lives in.
@(private)
//
// `State` is the growable KV cache arena; `Conv` holds the fixed-size ShortConv
// histories, kept apart so growing the KV cache never moves them.
Arena_Space :: enum u8 {
	Weights,
	Acts,
	State,
	Conv,
}

// Gpu_Tensor is one tensor's slice of an arena: a byte range plus the geometry
// the dispatch planner needs.
@(private)
Gpu_Tensor :: struct {
	offset: u64,
	bytes:  u64,
	rows:   int,
	cols:   int,
	dtype:  tensor.DType,
	space:  Arena_Space,
}

// Gpu_Slice is an explicit (buffer, offset, range) view used to build descriptors
// without ever binding a whole arena.
@(private)
Gpu_Slice :: vk.Buffer_Range

// LFM3_Vk_Activations is the activation arena layout. Rows are
// `max_batch + LFM3_VK_GEMM_TILE` so a GEMM tail tile always has valid memory to
// read and write.
@(private)
LFM3_Vk_Activations :: struct {
	x_a:       Gpu_Tensor,
	x_b:       Gpu_Tensor,
	h:         Gpu_Tensor,
	h2:        Gpu_Tensor,
	m:         Gpu_Tensor,
	m2:        Gpu_Tensor,
	q:         Gpu_Tensor,
	k:         Gpu_Tensor,
	v:         Gpu_Tensor,
	attn_out:  Gpu_Tensor,
	attn_gate: Gpu_Tensor,
	attn_partials: Gpu_Tensor,
	bcx:       Gpu_Tensor,
	gate:      Gpu_Tensor,
	up:        Gpu_Tensor,
	buf:       Gpu_Tensor,
	lm_in:     Gpu_Tensor,
}

// LFM3_Vk_Layer is one layer's device weights, cache state and the pre-allocated
// descriptor sets of every dispatch it issues.
@(private)
LFM3_Vk_Layer :: struct {
	kind: LFM3_Layer_Kind,

	attn_norm:           Gpu_Tensor,
	post_attention_norm: Gpu_Tensor,
	ffn_norm:            Gpu_Tensor,
	post_ffw_norm:       Gpu_Tensor,
	ffn_gate:            Gpu_Tensor,
	ffn_up:              Gpu_Tensor,
	ffn_down:            Gpu_Tensor,
	shortconv_conv:      Gpu_Tensor,
	shortconv_in_proj:   Gpu_Tensor,
	shortconv_out_proj:  Gpu_Tensor,
	attn_q:              Gpu_Tensor,
	attn_k:              Gpu_Tensor,
	attn_v:              Gpu_Tensor,
	attn_q_norm:         Gpu_Tensor,
	attn_k_norm:         Gpu_Tensor,
	attn_gate:           Gpu_Tensor,
	attn_output:         Gpu_Tensor,

	has_post_attention_norm: bool,
	has_post_ffw_norm:       bool,
	// has_fused_gate_up is true when both FFN projections are Q4_K, which lets
	// one Wave64 kernel compute silu(gate . x) * (up . x) in a single dispatch.
	has_fused_gate_up:      bool,
	// has_fused_in_proj_conv is true on a ShortConv layer whose in_proj is Q4_K,
	// which lets the decode path run in_proj and the conv as one dispatch.
	has_fused_in_proj_conv: bool,

	n_head_kv:    int,
	k_cache:      Gpu_Tensor,
	v_cache:      Gpu_Tensor,
	conv_state:   Gpu_Tensor,
	kv_ring_mask: u32,

	// Decode and prefill descriptor sets use the `_g` and `_m` suffixes.
	// ds_norm is only built for layer 0: every later layer takes its attention
	// norm input from the previous layer's fused tail stage.
	ds_norm:       vulkan.DescriptorSet,
	ds_res_mid:    vulkan.DescriptorSet,
	ds_res_tail:   vulkan.DescriptorSet,
	ds_in_proj_g:  vulkan.DescriptorSet,
	ds_in_proj_m:  vulkan.DescriptorSet,
	ds_conv:       vulkan.DescriptorSet,
	ds_in_proj_c:  vulkan.DescriptorSet,
	ds_out_proj_g: vulkan.DescriptorSet,
	ds_out_proj_m: vulkan.DescriptorSet,
	ds_q_g:        vulkan.DescriptorSet,
	ds_q_m:        vulkan.DescriptorSet,
	ds_k_g:        vulkan.DescriptorSet,
	ds_k_m:        vulkan.DescriptorSet,
	ds_v_g:        vulkan.DescriptorSet,
	ds_v_m:        vulkan.DescriptorSet,
	ds_gate_g:     vulkan.DescriptorSet,
	ds_gate_m:     vulkan.DescriptorSet,
	ds_qk_norm:    vulkan.DescriptorSet,
	ds_attn:       vulkan.DescriptorSet,
	ds_attn_split: vulkan.DescriptorSet,
	ds_attn_merge: vulkan.DescriptorSet,
	// ds_attn_prefill is the five-binding set of the Flash-Attention prefill
	// kernel; ds_attn also carries the raw K/V rows, norms and RoPE factors the
	// fused decode kernel consumes.
	ds_attn_prefill: vulkan.DescriptorSet,
	// ds_attn_scope is the eight-binding set of the scope-masked prefill of a
	// full-attention layer of a decision model (`attn_prefill_scope`).
	ds_attn_scope: vulkan.DescriptorSet,
	ds_attn_out_g: vulkan.DescriptorSet,
	ds_attn_out_m: vulkan.DescriptorSet,
	ds_ffn_gate_g: vulkan.DescriptorSet,
	ds_ffn_gate_m: vulkan.DescriptorSet,
	ds_ffn_up_g:   vulkan.DescriptorSet,
	ds_ffn_up_m:   vulkan.DescriptorSet,
	ds_swiglu:       vulkan.DescriptorSet,
	ds_gate_up:      vulkan.DescriptorSet,
	ds_gemm_gate_up: vulkan.DescriptorSet,
	ds_ffn_down_g:   vulkan.DescriptorSet,
	ds_ffn_down_m: vulkan.DescriptorSet,
	ds_ffn_down_s: vulkan.DescriptorSet,
}

// LFM3_Vk_Pipelines holds every compute pipeline the executor dispatches.
@(private)
LFM3_Vk_Pipelines :: struct {
	embed_name:   [64]u8,
	gemv_names:   [tensor.DType][64]u8,
	gemm_names:           [tensor.DType][64]u8,
	gemm64_names:         [tensor.DType][64]u8,
	gemm8_names:          [tensor.DType][64]u8,
	gemm16_names:         [tensor.DType][64]u8,
	gemm8_gate_up_names:  [tensor.DType][64]u8,
	gemm16_gate_up_names: [tensor.DType][64]u8,
	gemm_gate_up_names:   [tensor.DType][64]u8,
	rms_norm:     vk.Compute_Pipeline,
	swiglu:       vk.Compute_Pipeline,
	res_norm:     vk.Compute_Pipeline,
	qk_norm_rope: vk.Compute_Pipeline,
	attn:         vk.Compute_Pipeline,
	attn_split:   vk.Compute_Pipeline,
	attn_merge:   vk.Compute_Pipeline,
	// attn_prefill is the tiled Flash-Attention prefill kernel. It shares the
	// attention kernel's descriptor set and push-constant ABI byte for byte, so
	// one set serves both pipelines and a prefill only swaps the pipeline.
	attn_prefill:        vk.Compute_Pipeline,
	attn_prefill_dim128: bool,
	// attn_prefill_scope is the scope-masked bidirectional prefill of the
	// full-attention layers of a decision model; loaded only for those.
	attn_prefill_scope:        vk.Compute_Pipeline,
	attn_prefill_scope_dim128: bool,
	shortconv:    vk.Compute_Pipeline,
	gate_up:      vk.Compute_Pipeline,
	// in_proj_conv is the fused Q4_K ShortConv in_proj GEMV + conv of the
	// single-token decode path.
	in_proj_conv: vk.Compute_Pipeline,
	argmax:       vk.Compute_Pipeline,
	embed:        [tensor.DType]vk.Compute_Pipeline,
	gemv:         [tensor.DType]vk.Compute_Pipeline,
	gemv_split_q4: vk.Compute_Pipeline,
	gemv_split_q5: vk.Compute_Pipeline,
	gemv_split_q6: vk.Compute_Pipeline,
	gemm:           [tensor.DType]vk.Compute_Pipeline,
	gemm64:         [tensor.DType]vk.Compute_Pipeline,
	gemm8:          [tensor.DType]vk.Compute_Pipeline,
	gemm16:         [tensor.DType]vk.Compute_Pipeline,
	gemm8_gate_up:  [tensor.DType]vk.Compute_Pipeline,
	gemm16_gate_up: [tensor.DType]vk.Compute_Pipeline,
	gemm_merge:     vk.Compute_Pipeline,
	gemm_gate_up:   [tensor.DType]vk.Compute_Pipeline,
	lora_a:         [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	lora_b:       [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	lora_a_multi: [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	lora_b_multi: [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	gate_up_lora: [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	in_proj_conv_lora:  [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
}

// LFM3_Vk_LoRA_Pair is one uploaded adapter operand pair in the device storage
// buffer. All offsets and row strides are bytes, matching LoRA_Delta_Params.
@(private)
LFM3_Vk_LoRA_Pair :: struct {
	rank:      int,
	rows:      int,
	cols:      int,
	scale:     f32,
	a_format:  vk.LoRA_Delta_Format,
	b_format:  vk.LoRA_Delta_Format,
	a_offset:  u32,
	b_offset:  u32,
	a_stride:  u32,
	b_stride:  u32,
}

// LFM3_Vk_LoRA_Runtime owns the active adapter's device buffers and pair
// metadata. The scratch buffer is sized once per adapter rank for every token
// the executor can run in one forward, including GEMM tail rows, and holds
// `LFM3_VK_LORA_TMP_SLOTS` independent slots so one submission can run the A
// or B stage of a target group without a barrier between targets.
LFM3_VK_LORA_TMP_SLOTS :: 4

LFM3_VK_LORA_MULTI_MAX :: 4

@(private)
LFM3_Vk_LoRA_Params :: struct #packed {
	tokens:     u32,
	rows:       u32,
	cols:       u32,
	rank:       u32,
	a_offset:   u32,
	b_offset:   u32,
	src_offset: u32,
	dst_offset: u32,
	tmp_offset: u32,
	a_stride:   u32,
	b_stride:   u32,
	src_stride: u32,
	dst_stride: u32,
	tmp_stride: u32,
	scale:      f32,
	overwrite:  u32,
}

#assert(size_of(LFM3_Vk_LoRA_Params) == 64)

@(private)
LFM3_Vk_LoRA_Multi_A_Params :: struct #packed {
	tokens:     u32,
	cols:       u32,
	rank:       u32,
	src_offset: u32,
	src_stride: u32,
	tmp_stride: u32,
	count:      u32,
	a_off0:     u32,
	a_off1:     u32,
	a_off2:     u32,
	a_off3:     u32,
	tmp_off0:   u32,
	tmp_off1:   u32,
	tmp_off2:   u32,
	tmp_off3:   u32,
}

#assert(size_of(LFM3_Vk_LoRA_Multi_A_Params) == 60)

@(private)
LFM3_Vk_LoRA_Multi_B_Params :: struct #packed {
	tokens:     u32,
	rank:       u32,
	tmp_stride: u32,
	count:      u32,
	overwrite:  u32,
	rows0:      u32,
	b_off0:     u32,
	dst_off0:   u32,
	dst_str0:   u32,
	tmp_off0:   u32,
	scale0:     f32,
	rows1:      u32,
	b_off1:     u32,
	dst_off1:   u32,
	dst_str1:   u32,
	tmp_off1:   u32,
	scale1:     f32,
	rows2:      u32,
	b_off2:     u32,
	dst_off2:   u32,
	dst_str2:   u32,
	tmp_off2:   u32,
	scale2:     f32,
	rows3:      u32,
	b_off3:     u32,
	dst_off3:   u32,
	dst_str3:   u32,
	tmp_off3:   u32,
	scale3:     f32,
}

#assert(size_of(LFM3_Vk_LoRA_Multi_B_Params) == 116)

@(private)
LFM3_Vk_Gate_Up_LoRA_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	gate_delta_offset:  u32,
	up_delta_offset:    u32,
	gate_active:        u32,
	up_active:          u32,
	gate_b_offset:      u32,
	up_b_offset:        u32,
	b_stride:           u32,
	rank:               u32,
	gate_tmp_offset:    u32,
	up_tmp_offset:      u32,
	gate_scale:         f32,
	up_scale:           f32,
	use_b_delta:        u32,
}

#assert(size_of(LFM3_Vk_Gate_Up_LoRA_Params) == 68)

@(private)
LFM3_Vk_In_Proj_Conv_LoRA_Params :: struct #packed {
	d_inner:            u32,
	k:                  u32,
	lanes_per_row_log2: u32,
	l_cache:            u32,
	b_offset:           u32,
	b_stride:           u32,
	rank:               u32,
	tmp_offset:         u32,
	scale:              f32,
}

#assert(size_of(LFM3_Vk_In_Proj_Conv_LoRA_Params) == 36)

@(private)
LFM3_Vk_LoRA_Runtime :: struct {
	storage:    vk.Buffer,
	tmp:        vk.Buffer,
	tmp_tokens: int,
	tmp_rank:   int,
	tmp_slots:  int,
	user_scale: f32,
	pairs:      map[string]LFM3_Vk_LoRA_Pair,
}

// LFM3_Vk_Profile is the optional GPU timestamp pass. `ns` holds the accumulated
// nanoseconds per stage over every forward recorded since the last reset.
LFM3_Vk_Profile :: struct {
	enabled:    bool,
	queries:    vk.Timestamp_Queries,
	ns:         [LFM3_VK_OP_COUNT]u64,
	calls:      [LFM3_VK_OP_COUNT]u64,
	forwards:   u64,
	slots_used: u32,
	open_index: u32,
	open:       bool,
	op_slots:   [LFM3_VK_PROFILE_MAX_OPS]LFM3_Vk_Op,
	scratch:    [LFM3_VK_PROFILE_MAX_OPS * 2]u64,
	// Host-side split of a forward, in nanoseconds: recording the command buffer
	// and the submit-and-wait round trip. Useful because a decode token is
	// mostly GPU-bound and the two host phases are what is left over.
	record_ns:  u64,
	submit_ns:  u64,
	queue_ns:   u64,
}

// LFM3_Vk_Executor is the device-resident LFM3 model plus every buffer a forward
// pass needs.
//
// The struct owns its arenas, host-visible mirrors and descriptor pool;
// `lfm3_vk_destroy` releases exactly those and a zero value destroys cleanly.
// It borrows the caller's `LFM3_Weights` during `lfm3_vk_init` only: every tensor
// payload is copied into VRAM and every per-layer fact is copied into `layers`,
// so the GGUF mapping can be closed as soon as init returns.
LFM3_Vk_Executor :: struct {
	allocator:         mem.Allocator,
	ctx:               vk.Compute_Context,
	cfg:               LFM3_Config,
	max_seq:           int,
	max_batch:         int,
	binding_alignment: u64,

	weight_buffer:  vk.Buffer,
	weight_bytes:   u64,
	act_buffer:     vk.Buffer,
	act_bytes:      u64,
	// state_buffer is the KV cache arena. Full-attention layers hold
	// `kv_capacity` rows and grow on demand (`lfm3_vk_ensure_kv_capacity`);
	// SWA layers use a fixed power-of-two ring when smaller than `max_seq`.
	state_buffer:   vk.Buffer,
	state_bytes:    u64,
	kv_capacity:    int,
	// kv_generation counts replacements of state_buffer. Descriptor owners
	// compare it instead of the buffer handle: the driver may give a new buffer
	// the handle of one freed two growths ago.
	kv_generation:  u64,
	// cache_type_k and cache_type_v are the KV cache formats, never `.Auto`.
	cache_type_k:   quant.KV_Cache_Type,
	cache_type_v:   quant.KV_Cache_Type,
	conv_buffer:    vk.Buffer,
	conv_bytes:     u64,
	logits_buffer:  vk.Buffer,
	logits_staging: vk.Buffer,

	// All-rows scorer: `score_batch` logit rows, their final-norm staging, and the
	// two descriptor sets. Present only when `options.score_batch > 0`.
	score_batch:  int,
	score_rows:   Gpu_Tensor,
	score_logits: vk.Buffer,
	score_staging: vk.Buffer,
	ds_score_norm: vulkan.DescriptorSet,
	ds_score_head: vulkan.DescriptorSet,
	argmax_partials: vk.Buffer,
	token_buffer:   vk.Buffer,
	// scope_buffer holds the attention scope of every position of a decision
	// set (`lfm3_vk_decision_forward`); ds_decision_norm normalizes the gathered
	// readout rows into the scorer's rows. Both exist only for decision models.
	scope_buffer:     vk.Buffer,
	ds_decision_norm: vulkan.DescriptorSet,
	// decision_pass routes full-attention prefill through the scope mask.
	decision_pass:    bool,

	// Embedding-span overlay (multimodal prefill): host-visible f32 rows copied
	// over `x_a` after the token-embedding gather of the step recorded for
	// exactly (`overlay_tokens`, `overlay_pos`). `hidden_buffer` receives the
	// post-`output_norm` last row when `copy_hidden` is set. Both buffers are
	// created on first use; see lfm3_vk_multimodal.odin.
	overlay_buffer:  vk.Buffer,
	overlay_regions: [dynamic]vulkan.BufferCopy,
	overlay_sources: [dynamic]vulkan.Buffer,
	overlay_tokens:  int,
	overlay_pos:     int,
	hidden_buffer:   vk.Buffer,
	copy_hidden:     bool,

	argmax_groups: int,

	host_logits: []f32,

	descriptors: vk.Descriptor_Arena,

	// Two persistent command buffer/fence pairs. A decode step re-records a slot
	// instead of building fresh Vulkan objects per token, and while token N runs on
	// the GPU the host records token N + 1 into the other slot, so recording leaves
	// the critical path entirely. `recorded_slot` names the slot that already holds
	// the commands for `recorded_pos`, or -1 when nothing is pre-recorded.
	//
	// `recording_slot` names the slot whose command buffer is still open, or -1.
	// A prediction that the caller never uses leaves its slot recording, and
	// `vkBeginCommandBuffer` may not be called on a buffer that is still recording:
	// the abandoned recording has to be closed first, which is what
	// `lfm3_vk_cmd_begin` does before it starts a new one.
	command_buffers: [2]vulkan.CommandBuffer,
	fences:          [2]vulkan.Fence,
	// Decision passes record several layer slices into their own persistent
	// buffer chain and submit them together behind `pass_fence`.
	pass_buffers:    [LFM3_VK_PASS_SLICE_MAX]vulkan.CommandBuffer,
	pass_fence:      vulkan.Fence,
	active_slot:     int,
	recorded_slot:   int,
	// unfused_qk_attn forces the separate qk_norm_rope dispatch on single-token
	// decode (parity tests; reset recorded_slot after flipping it).
	unfused_qk_attn: bool,
	recorded_pos:    int,
	recorded_logits: bool,
	recorded_argmax: bool,
	recorded_hidden: bool,
	// recorded_verify_width is 0 for a predicted single-token decode step and
	// the window width M for a predicted speculative verify pass, so neither
	// path ever submits the other's recording. recorded_spec_owner binds a
	// verify recording to the spec state whose descriptors and pipelines it
	// references.
	recorded_verify_width: int,
	recorded_spec_owner:   ^LFM3_Vk_Spec_State,
	// K-split matmuls recorded since the last lfm3_vk_matmul_barrier.
	gemm_merges:           [8]Lfm3_Vk_Gemm_Merge,
	gemm_merge_count:      int,
	recording_slot:  int,
	submission_failed: bool,
	prefill_budgets: [2]vk.Submit_Budget,
	prefill_timing:  [2]vk.Submission_Sample,

	token_embd:  Gpu_Tensor,
	output:      Gpu_Tensor,
	output_norm: Gpu_Tensor,
	rope_freqs:  Gpu_Tensor,
	layers:      []LFM3_Vk_Layer,
	acts:        LFM3_Vk_Activations,
	final_x:     Gpu_Tensor,

	pipes: LFM3_Vk_Pipelines,

	ds_embed:      vulkan.DescriptorSet,
	ds_final_norm: vulkan.DescriptorSet,
	ds_lm_head:    vulkan.DescriptorSet,
	ds_argmax:     vulkan.DescriptorSet,
	lm_row_offset: u64,

	// Optional target hidden-state tap capture (e.g. DFlash2 drafting).
	// `tap_layers` is a borrowed slice of 0-based layer indices; `tap_buffer`
	// is caller-owned with layout [tap_max_tokens][len(tap_layers) * emb] f32.
	// Empty `tap_layers` disables capture with zero overhead.
	tap_layers:       []i32,
	tap_buffer:       vk.Buffer,
	tap_token_offset: int,
	tap_max_tokens:   int,

	kernels_ready: bool,
	profile:       LFM3_Vk_Profile,
	// Optional LFM3-Audio encoder attached by `lfm3a_vk_init_audio`.
	audio: LFM3A_Vk_State,
	lora:  LFM3_Vk_LoRA_Runtime,
}

// ---------------------------------------------------------------------------
// Push-constant mirrors
// ---------------------------------------------------------------------------

@(private)
Lfm3_Vk_Rms_Params :: struct #packed {
	n:              u32,
	has_residual:   u32,
	write_residual: u32,
	eps:            f32,
}

@(private)
Lfm3_Vk_Gemv_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	reserved:           [2]u32,
}

@(private)
Lfm3_Vk_Qk_Params :: struct #packed {
	n_tokens:     u32,
	n_head:       u32,
	n_head_kv:    u32,
	head_dim:     u32,
	n_rot:        u32,
	pos_base:     u32,
	has_factors:  u32,
	kv_type_k:    u32,
	kv_type_v:    u32,
	kv_ring_mask: u32,
	freq_base:    f32,
	eps:          f32,
}

@(private)
Lfm3_Vk_Attn_Params :: struct #packed {
	n_tokens:     u32,
	n_head:       u32,
	n_head_kv:    u32,
	head_dim:     u32,
	start_pos:    u32,
	swa_window:   u32,
	has_gate:     u32,
	kv_type_k:    u32,
	kv_type_v:    u32,
	kv_ring_mask: u32,
	scale:        f32,
	n_rot:        u32,
	fused:        u32,
	has_factors:  u32,
	freq_base:    f32,
	eps:          f32,
	splits:       u32,
	// attn_gqa AttnExt Bias Table row length; 0 for LFM3.
	rel_rows:     u32,
}

@(private)
LFM3_VK_ATTN_SPLIT_MIN_KEYS :: 512
@(private)
LFM3_VK_ATTN_SPLIT_TARGET_KEYS :: 64
@(private)
LFM3_VK_ATTN_SWA_MIN_KEYS :: 128
@(private)
LFM3_VK_ATTN_SWA_TARGET_KEYS :: 16
@(private)
LFM3_VK_ATTN_SPLIT_MAX :: 256
// LFM3_VK_ATTN_SPLIT_GROUPS caps the partition workgroups of one split
// attention dispatch across its KV heads. Past it, longer splits keep every
// partition resident at once on a 36-CU GCN GPU at 4 waves per SIMD and cut
// the partials the merge reads, instead of queueing a second partial wave.
@(private)
LFM3_VK_ATTN_SPLIT_GROUPS :: 512
// The split partition binds query, output, K/V caches, gate, partials, then
// the raw K/V rows, Q/K norms and RoPE factors; the merge binds the first six.
@(private)
LFM3_VK_ATTN_SPLIT_BINDINGS :: 11
@(private)
LFM3_VK_ATTN_MERGE_BINDINGS :: 6
// The scope-masked prefill binds the five prefill buffers, the unused sink and
// bias-table slots and the per-position scopes.
@(private)
LFM3_VK_ATTN_SCOPE_BINDINGS :: 8
// LFM3_VK_ATTN_MERGE_GROUPS is the merge's workgroups per head: 64 value
// pairs at 8 columns per workgroup (attn_gqa MERGE_COLUMNS).
@(private)
LFM3_VK_ATTN_MERGE_GROUPS :: 8

// Lfm3_Vk_In_Proj_Conv_Params is the push-constant block of
// shaders/lfm3_fused_in_proj_conv_q4_k.comp.
@(private)
Lfm3_Vk_In_Proj_Conv_Params :: struct #packed {
	d_inner:            u32,
	k:                  u32,
	lanes_per_row_log2: u32,
	l_cache:            u32,
	reserved:           [2]u32,
}

@(private)
Lfm3_Vk_Conv_Params :: struct #packed {
	n_tokens: u32,
	d_inner:  u32,
	l_cache:  u32,
}

@(private)
Lfm3_Vk_Count_Params :: struct #packed {
	count: u32,
}

@(private)
Lfm3_Vk_Embed_Params :: struct #packed {
	n_tokens: u32,
	n_embd:   u32,
}

@(private)
Lfm3_Vk_Res_Params :: struct #packed {
	n:        u32,
	has_post: u32,
	has_next: u32,
	eps:      f32,
}

@(private)
Lfm3_Vk_Argmax_Params :: struct #packed {
	count:    u32,
	groups:   u32,
	stride:   u32,
	reserved: u32,
}

#assert(size_of(Lfm3_Vk_Rms_Params) == 16)
#assert(size_of(Lfm3_Vk_Gemv_Params) == 24)
#assert(size_of(Lfm3_Vk_Qk_Params) == 48)
#assert(size_of(Lfm3_Vk_Attn_Params) == 72)
#assert(size_of(Lfm3_Vk_Conv_Params) == 12)
#assert(size_of(Lfm3_Vk_In_Proj_Conv_Params) == 24)
#assert(size_of(Lfm3_Vk_Count_Params) == 4)
#assert(size_of(Lfm3_Vk_Embed_Params) == 8)
#assert(size_of(Lfm3_Vk_Res_Params) == 16)
#assert(size_of(Lfm3_Vk_Argmax_Params) == 16)

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

@(private)
lfm3_vk_align_up :: proc(value, alignment: u64) -> u64 {
	if alignment == 0 {
		return value
	}
	return (value + alignment - 1) / alignment * alignment
}

// lfm3_vk_gemv_lanes_log2 picks how many lanes of a 64-lane workgroup share one
// row: the most lanes inside one subgroup that keep the idle-lane fraction at
// or below one eighth. It depends on the reduction dimension and subgroup size.
@(private)
lfm3_vk_gemv_lanes_log2 :: proc(k: int, subgroup_size: u32 = 64) -> uint {
	units_per_row := k / LFM3_VK_GEMV_UNIT
	ensure(units_per_row > 0, "GEMV unit must divide k")
	log2_lanes := vk.gemv_max_lanes_log2(subgroup_size)
	for ; log2_lanes >= 0; log2_lanes -= 1 {
		lanes_per_row := 1 << uint(log2_lanes)
		units_per_lane := (units_per_row + lanes_per_row - 1) / lanes_per_row
		used := units_per_lane * lanes_per_row
		if (used - units_per_row) * 8 <= used {
			break
		}
	}
	return uint(log2_lanes)
}

// lfm3_vk_gemv_plan mirrors the GEMV dispatch planner in src/vk: one 64-lane
// workgroup covers `rows_per_group` rows, and lanes share a row as evenly as
// possible within one subgroup while keeping idle lanes at or below one eighth.
// `rows_per_lane` must equal ROWS_PER_LANE of the kernel the plan is built for.
@(private)
lfm3_vk_gemv_plan :: proc(n, k, rows_per_lane: int, subgroup_size: u32 = 64) -> (params: Lfm3_Vk_Gemv_Params, groups: u32) {
	log2_lanes := lfm3_vk_gemv_lanes_log2(k, subgroup_size)
	lanes_per_row := 1 << log2_lanes
	rows_per_group := 64 / lanes_per_row * rows_per_lane
	params = Lfm3_Vk_Gemv_Params {
		n                  = u32(n),
		k                  = u32(k),
		output_offset      = 0,
		lanes_per_row_log2 = u32(log2_lanes),
	}
	return params, u32((n + rows_per_group - 1) / rows_per_group)
}

@(private)
lfm3_vk_dense_plan :: proc(weight: Gpu_Tensor, subgroup_size: u32 = 64) -> (params: Lfm3_Vk_Gemv_Params, groups: u32) {
	if weight.dtype == .F32 {
		rows := vk.gemv_f32_rows_per_workgroup(weight.rows, weight.cols)
		params = {n = u32(weight.rows), k = u32(weight.cols), reserved = {u32(rows == 1), 0}}
		return params, u32((weight.rows + rows - 1) / rows)
	}
	return lfm3_vk_gemv_plan(weight.rows, weight.cols, LFM3_VK_GEMV_ROWS_PER_LANE, subgroup_size)
}

// lfm3_vk_gemv_split_plan is the dispatch plan of a K-split GEMV: one workgroup
// per ROWS_PER_LANE rows, with `lanes_per_row_log2` fixed to a whole wave.
@(private)
lfm3_vk_gemv_split_plan :: proc(n, k: int) -> (params: Lfm3_Vk_Gemv_Params, groups: u32) {
	params = Lfm3_Vk_Gemv_Params {
		n                  = u32(n),
		k                  = u32(k),
		output_offset      = 0,
		lanes_per_row_log2 = 6,
	}
	return params, u32((n + LFM3_VK_GEMV_SPLIT_ROWS_PER_LANE - 1) / LFM3_VK_GEMV_SPLIT_ROWS_PER_LANE)
}

// lfm3_vk_gemv_wants_split reports whether a decode GEMV should take the K-split
// kernel: the reduction dimension must be long enough for a quarter of it to fill
// a wave, and the plain plan must leave the device under-filled.
@(private)
lfm3_vk_gemv_wants_split :: proc(n, k: int) -> bool {
	if k < LFM3_VK_GEMV_SPLIT_MIN_K || n > LFM3_VK_GEMV_SPLIT_MAX_ROWS {
		return false
	}
	plain_groups := (n + LFM3_VK_GEMV_ROWS_PER_LANE - 1) / LFM3_VK_GEMV_ROWS_PER_LANE
	return plain_groups < LFM3_VK_GEMV_SPLIT_UNDERFILLED_GROUPS
}

// lfm3_vk_gemm_groups returns the workgroup counts of one GEMM dispatch: one
// workgroup per LFM3_VK_GEMM_ROWS weight rows and per LFM3_VK_GEMM_TILE tokens.
@(private)
lfm3_vk_gemm_groups :: proc(n, tokens: int) -> (x, y: u32) {
	return u32((n + LFM3_VK_GEMM_ROWS - 1) / LFM3_VK_GEMM_ROWS), u32((tokens + LFM3_VK_GEMM_TILE - 1) / LFM3_VK_GEMM_TILE)
}

// Lfm3_Vk_Kernel names the quantized kernel family that consumes a weight dtype.
@(private)
Lfm3_Vk_Kernel :: tensor.DType

@(private)
lfm3_vk_kernel :: proc(dtype: tensor.DType) -> (Lfm3_Vk_Kernel, bool) {
	return dtype, dtype != .I32 && dtype != .U32
}

@(private)
lfm3_vk_gemv_pipeline :: proc(ex: ^LFM3_Vk_Executor, kernel: Lfm3_Vk_Kernel) -> ^vk.Compute_Pipeline {
	return &ex.pipes.gemv[kernel]
}

// lfm3_vk_gemv_split_pipeline returns the four-wave K-split variant of a kernel
// family, used when one matrix is too short to fill the device with plain row
// blocks.
@(private)
lfm3_vk_gemv_split_pipeline :: proc(ex: ^LFM3_Vk_Executor, kernel: Lfm3_Vk_Kernel) -> ^vk.Compute_Pipeline {
	#partial switch kernel {
	case .Q4_K:
		return &ex.pipes.gemv_split_q4
	case .Q5_K:
		return &ex.pipes.gemv_split_q5
	case .Q6_K:
		return &ex.pipes.gemv_split_q6
	}
	return nil
}

@(private)
lfm3_vk_kernel_has_split :: proc(kernel: Lfm3_Vk_Kernel) -> bool {
	return kernel == .Q4_K || kernel == .Q5_K || kernel == .Q6_K
}

@(private)
lfm3_vk_embed_values_per_block :: proc(kernel: Lfm3_Vk_Kernel) -> int {
	return max(32, tensor.dtype_block_elements(kernel))
}

@(private)
lfm3_vk_gemm_pipeline :: proc(ex: ^LFM3_Vk_Executor, kernel: Lfm3_Vk_Kernel) -> ^vk.Compute_Pipeline {
	return &ex.pipes.gemm[kernel]
}

// ---------------------------------------------------------------------------
// Descriptors
// ---------------------------------------------------------------------------

@(private)
lfm3_vk_gpu_slice :: proc(ex: ^LFM3_Vk_Executor, gpu: Gpu_Tensor) -> Gpu_Slice {
	buffer: ^vk.Buffer
	switch gpu.space {
	case .Weights:
		buffer = &ex.weight_buffer
	case .Acts:
		buffer = &ex.act_buffer
	case .State:
		buffer = &ex.state_buffer
	case .Conv:
		buffer = &ex.conv_buffer
	}
	return Gpu_Slice{buffer = buffer, offset = gpu.offset, size = gpu.bytes}
}

@(private)
lfm3_vk_write_set :: proc(ex: ^LFM3_Vk_Executor, set: vulkan.DescriptorSet, parts: []Gpu_Slice) {
	err := vk.update_descriptor_ranges(&ex.ctx, set, parts)
	ensure(err == .None, "descriptor update failed")
}

// lfm3_vk_make_set allocates one descriptor set from the executor arena and points
// binding `i` at `parts[i]` with an explicit offset and range.
@(private)
lfm3_vk_make_set :: proc(
	ex: ^LFM3_Vk_Executor,
	pipeline: ^vk.Compute_Pipeline,
	parts: []Gpu_Slice,
) -> (
	set: vulkan.DescriptorSet,
	err: LFM3_Vk_Error,
) {
	ensure(len(parts) <= pipeline.bindings, "descriptor set has more parts than bindings")
	vk_err: vk.Vk_Error
	set, vk_err = vk.descriptor_arena_allocate(&ex.ctx, &ex.descriptors, pipeline)
	if vk_err != .None {
		return {}, .Descriptor_Failed
	}
	if vk_err = vk.update_descriptor_ranges(&ex.ctx, set, parts); vk_err != .None {
		return {}, .Descriptor_Failed
	}
	return set, .None
}

// lfm3_vk_dispatch_gemv launches a one-vector GEMV grid of `groups` workgroups,
// checked against the device limit cached in the vk caps.
@(private)
lfm3_vk_dispatch_gemv :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command, groups: u32, read_bytes: u64 = 0) {
	ensure(groups <= ex.ctx.caps.max_compute_workgroup_count[0], "GEMV grid exceeds device limit")
	vk.cmd_dispatch_gemv(command, vk.Gemv_Dispatch_Plan{batch = 1, groups = {groups, 1, 1}}, read_bytes)
}

@(private)
lfm3_vk_bind_set :: proc(command: ^vk.Command, set: vulkan.DescriptorSet) {
	handle := set
	vulkan.CmdBindDescriptorSets(command.buffer, .COMPUTE, command.layout, 0, 1, &handle, 0, nil)
}

// ---------------------------------------------------------------------------
// Lifetime
// ---------------------------------------------------------------------------

@(private)
Tensor_Slot :: struct {
	offset: u64,
	bytes:  u64,
	data:   []u8,
	// mapped is true when `data` points into the read-only GGUF mapping, which is
	// the only memory the upload may hand back to the kernel. Host-side scratch
	// (the transposed ShortConv kernels) must never be released.
	mapped: bool,
	// dtype selects the upload transform: Q8_0 slots are repacked into the
	// 36-byte GPU block layout on their way through staging.
	dtype:  tensor.DType,
}

// lfm3_vk_init builds a device-resident copy of the LFM3 model at `path`.
//
// Loading is strict: a missing shader, an unsupported weight dtype, or a failed
// upload fails the whole init and releases everything already acquired, leaving a
// zeroed executor that `lfm3_vk_destroy` accepts.
lfm3_vk_init :: proc(
	ex: ^LFM3_Vk_Executor,
	weights: ^LFM3_Weights,
	options: LFM3_Vk_Options = {},
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	err: LFM3_Vk_Error,
) {
	ensure(ex != nil, "executor must not be nil")
	ensure(weights != nil, "weights must not be nil")
	ex.allocator = allocator

	if vk_err := vk.vk_init_with_options(&ex.ctx, {
		low_priority = options.low_priority,
		on_submit_timeout = options.on_submit_timeout,
	}); vk_err != .None {
		return .Device_Unavailable
	}
	if issue := vk.inference_device_issue(&ex.ctx.caps); issue != "" {
		fmt.eprintfln("ternshift: %s: %s", vk.device_name(&ex.ctx), issue)
		vk.vk_destroy(&ex.ctx)
		ex.ctx = {}
		return .Unsupported_Device
	}

	ex.binding_alignment = max(ex.ctx.caps.min_storage_buffer_offset_alignment, 16)

	ex.max_batch = options.max_batch > 0 ? options.max_batch : LFM3_VK_MAX_BATCH
	ex.max_batch = max(ex.max_batch, LFM3_VK_GEMM_TILE)
	ex.score_batch = min(max(options.score_batch, 0), ex.max_batch)

	defer if err != .None {
		lfm3_vk_destroy(ex)
	}

	ex.cache_type_k = options.cache_type_k == .Auto ? .F16 : options.cache_type_k
	ex.cache_type_v = options.cache_type_v == .Auto ? .F16 : options.cache_type_v
	if !lfm3_vk_kv_types_ok(&weights.cfg, ex.cache_type_k, ex.cache_type_v) {
		return .Invalid_Argument
	}

	if pool_err := lfm3_vk_create_pool(ex); pool_err != .None {
		return pool_err
	}
	if pipe_err := lfm3_vk_create_pipelines(ex, weights); pipe_err != .None {
		return pipe_err
	}
	ex.kernels_ready = true

	if load_err := lfm3_vk_upload_weights(ex, weights, options, loc); load_err != .None {
		return load_err
	}
	if build_err := lfm3_vk_build_graph(ex); build_err != .None {
		return build_err
	}
	if options.profile {
		if prof_err := lfm3_vk_profile_init(ex); prof_err != .None {
			return prof_err
		}
	}
	last_result := ex.ctx.last_result
	ex.prefill_timing[0].queries, _ = vk.create_timestamp_queries(&ex.ctx, 2)
	ex.prefill_timing[1].queries, _ = vk.create_timestamp_queries(&ex.ctx, 2)
	ex.ctx.last_result = last_result
	return .None
}

// lfm3_vk_destroy releases every object the executor owns. A zeroed executor and
// a second call are no-ops.
lfm3_vk_destroy :: proc(ex: ^LFM3_Vk_Executor) {
	if ex == nil {
		return
	}
	if ex.ctx.device != nil {
		if ex.ctx.wait_error != .None {
			return
		}
		if ex.submission_failed {
			if err := vk.wait_queued_work(&ex.ctx, "LFM3 drain"); err != .None && err != .Device_Lost {
				return
			}
		}
		for &buffer in ex.command_buffers {
			if buffer != nil {
				vk.metrics_cmd_discard(&ex.ctx, buffer)
				vulkan.FreeCommandBuffers(ex.ctx.device, ex.ctx.command_pool, 1, &buffer)
			}
		}
		for &buffer in ex.pass_buffers {
			if buffer != nil {
				vk.metrics_cmd_discard(&ex.ctx, buffer)
				vulkan.FreeCommandBuffers(ex.ctx.device, ex.ctx.command_pool, 1, &buffer)
			}
		}
		if ex.pass_fence != 0 {
			vulkan.DestroyFence(ex.ctx.device, ex.pass_fence, nil)
		}
		vk.destroy_timestamp_queries(&ex.ctx, &ex.prefill_timing[0].queries)
		vk.destroy_timestamp_queries(&ex.ctx, &ex.prefill_timing[1].queries)
		if ex.profile.queries.pool != 0 {
			vk.destroy_timestamp_queries(&ex.ctx, &ex.profile.queries)
		}
		pipes := &ex.pipes
		for &pipeline in pipes.embed {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.rms_norm)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.swiglu)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.res_norm)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.qk_norm_rope)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.attn)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.attn_split)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.attn_merge)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.attn_prefill)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.shortconv)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.gate_up)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.in_proj_conv)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.argmax)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.gemv_split_q4)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.gemv_split_q5)
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.gemv_split_q6)
		for &pipeline in pipes.lora_a {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.lora_b {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.lora_a_multi {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.lora_b_multi {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.gate_up_lora {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.in_proj_conv_lora {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.gemv {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.gemm {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.gemm64 {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		vk.destroy_compute_pipeline(&ex.ctx, &pipes.gemm_merge)
		for &pipeline in pipes.gemm8 {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.gemm16 {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.gemm8_gate_up {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.gemm16_gate_up {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}
		for &pipeline in pipes.gemm_gate_up {
			vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		}

		lfm3a_enc_vk_destroy(ex)
		lfm3_vk_lora_destroy(ex)
		vk.descriptor_arena_destroy(&ex.ctx, &ex.descriptors)
		vk.destroy_buffer(&ex.ctx, &ex.weight_buffer)
		vk.destroy_buffer(&ex.ctx, &ex.act_buffer)
		vk.destroy_buffer(&ex.ctx, &ex.state_buffer)
		vk.destroy_buffer(&ex.ctx, &ex.conv_buffer)
		vk.destroy_buffer(&ex.ctx, &ex.logits_buffer)
		vk.destroy_buffer(&ex.ctx, &ex.logits_staging)
		vk.destroy_buffer(&ex.ctx, &ex.score_staging)
		vk.destroy_buffer(&ex.ctx, &ex.score_logits)
		vk.destroy_buffer(&ex.ctx, &ex.argmax_partials)
		vk.destroy_buffer(&ex.ctx, &ex.token_buffer)
		vk.destroy_buffer(&ex.ctx, &ex.overlay_buffer)
		vk.destroy_buffer(&ex.ctx, &ex.hidden_buffer)
		delete(ex.overlay_regions)
		delete(ex.overlay_sources)
		vk.destroy_buffer(&ex.ctx, &ex.scope_buffer)
		for fence in ex.fences {
			if fence != 0 {
				vulkan.DestroyFence(ex.ctx.device, fence, nil)
			}
		}
		vk.vk_destroy(&ex.ctx)
	}

	allocator := ex.allocator
	delete(ex.host_logits, allocator)
	delete(ex.layers, allocator)
	// `ex.cfg` holds borrowed slices that the caller's weights own, so it is
	// dropped without a config destroy.
	ex^ = {}
}

@(private)
lfm3_vk_create_pool :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	arena, err := vk.descriptor_arena_create(&ex.ctx, LFM3_VK_DESCRIPTOR_SETS, LFM3_VK_DESCRIPTOR_STORAGE)
	if err != .None {
		return .Descriptor_Failed
	}
	ex.descriptors = arena
	return .None
}

@(private)
lfm3_vk_kv_feature_name :: proc(dtype: quant.KV_Cache_Type) -> string {
	switch dtype {
	case .Auto, .F16: return "F16"
	case .F32:        return "F32"
	case .BF16:       return "BF16"
	case .Q8_0:       return "Q8_0"
	case .Q4_0:       return "Q4_0"
	case .Q4_1:       return "Q4_1"
	case .Q5_0:       return "Q5_0"
	case .Q5_1:       return "Q5_1"
	case .IQ4_NL:     return "IQ4_NL"
	}
	return "Runtime"
}

@(private)
lfm3_vk_load_pipeline :: proc(
	ex: ^LFM3_Vk_Executor,
	name: string,
	bindings: int,
	push_size: u32,
	out: ^vk.Compute_Pipeline,
	allow_device_fallback := false,
	extra_features: []vk.Bento_Feature = nil,
) -> LFM3_Vk_Error {
	shader, shader_err := vk.load_shader(name, ex.allocator, &ex.ctx, extra_features)
	if shader_err != .None {
		if shader_err == .Device_Unsupported {
			return allow_device_fallback ? .None : .Unsupported_Device
		}
		return .Shader_Missing
	}
	defer vk.destroy_shader(&shader, ex.allocator)
	pipeline, pipeline_err := vk.create_compute_pipeline(&ex.ctx, shader, bindings, push_size)
	if pipeline_err != .None {
		if pipeline_err == .Device_Unsupported {
			return allow_device_fallback ? .None : .Unsupported_Device
		}
		return .Pipeline_Failed
	}
	pipeline.profile_name = vk.intern_name(name)
	out^ = pipeline
	return .None
}

// lfm3_vk_load_kv_pipeline specializes a modular KV shader at runtime for the
// executor's `(cache_type_k, cache_type_v)` pair via Shokado feature overrides,
// falling back to the precompiled `fallback_name` when running against a static
// `TERNSHIFT_SHADER_DIR`.
@(private)
lfm3_vk_load_kv_pipeline :: proc(
	ex: ^LFM3_Vk_Executor,
	name: string,
	fallback_name: string,
	bindings: int,
	push_size: u32,
	out: ^vk.Compute_Pipeline,
	allow_device_fallback := false,
) -> LFM3_Vk_Error {
	if !lfm3_vk_kv_typed(ex) {
		return lfm3_vk_load_pipeline(ex, name, bindings, push_size, out, allow_device_fallback)
	}
	overrides := [2]vk.Bento_Feature{
		{feature = "attn_core::KvSpec", field = "Key", value = lfm3_vk_kv_feature_name(ex.cache_type_k)},
		{feature = "attn_core::KvSpec", field = "Value", value = lfm3_vk_kv_feature_name(ex.cache_type_v)},
	}
	shader, shader_err := vk.load_shader(name, ex.allocator, &ex.ctx, overrides[:])
	if shader_err == .Shader_Features_Unsupported {
		return lfm3_vk_load_pipeline(ex, fallback_name, bindings, push_size, out, allow_device_fallback)
	}
	if shader_err != .None {
		if shader_err == .Device_Unsupported {
			if allow_device_fallback && fallback_name != name {
				return lfm3_vk_load_pipeline(ex, fallback_name, bindings, push_size, out, allow_device_fallback)
			}
			return allow_device_fallback ? .None : .Unsupported_Device
		}
		return .Shader_Missing
	}
	defer vk.destroy_shader(&shader, ex.allocator)
	pipeline, pipeline_err := vk.create_compute_pipeline(&ex.ctx, shader, bindings, push_size)
	if pipeline_err != .None {
		if pipeline_err == .Device_Unsupported {
			if allow_device_fallback && fallback_name != name {
				return lfm3_vk_load_pipeline(ex, fallback_name, bindings, push_size, out, allow_device_fallback)
			}
			return allow_device_fallback ? .None : .Unsupported_Device
		}
		return .Pipeline_Failed
	}
	pipeline.profile_name = vk.intern_name(name)
	out^ = pipeline
	return .None
}

@(private)
Lfm3_Vk_Formats :: struct {
	matmul: [tensor.DType]bool,
	split:  [tensor.DType]bool,
}

@(private)
lfm3_vk_formats :: proc(weights: ^LFM3_Weights) -> (formats: Lfm3_Vk_Formats) {
	lfm3_visit_matrices(weights, &formats, proc(user: rawptr, layer: int, name: string, view: Tensor_View) {
		if (view.info == nil && len(view.data) == 0) || name == "token_embd" {
			return
		}
		used := (^Lfm3_Vk_Formats)(user)
		used.matmul[view.dtype] = true
		if name == "ffn_down" && lfm3_vk_kernel_has_split(view.dtype) {
			used.split[view.dtype] = true
		}
	})
	if weights.output_tied {
		formats.matmul[weights.token_embd.dtype] = true
	}
	return
}

@(private)
lfm3_vk_shader_name :: proc(storage: []u8, op: string, dtype: tensor.DType, suffix := "") -> string {
	format := strings.to_lower(tensor.dtype_name(dtype), context.temp_allocator)
	return fmt.bprintf(storage, "%s_%s%s.spv", op, format, suffix)
}

@(private)
lfm3_vk_create_pipelines :: proc(ex: ^LFM3_Vk_Executor, weights: ^LFM3_Weights) -> LFM3_Vk_Error {
	pipes := &ex.pipes
	if lfm3_vk_weights_check(weights).count != 0 {
		return .Weights_Load
	}
	embed := weights.token_embd.dtype
	gather := lfm3_vk_shader_name(pipes.embed_name[:], "gather", embed)
	lfm3_vk_load_pipeline(ex, gather, 3, size_of(Lfm3_Vk_Embed_Params), &pipes.embed[embed]) or_return
	formats := lfm3_vk_formats(weights)
	for used, dtype in formats.matmul {
		if !used {
			continue
		}
		gemv := lfm3_vk_shader_name(pipes.gemv_names[dtype][:], "gemv", dtype)
		suffix := dtype == .Q4_K || dtype == .Q5_K ? "_reuse_header" : ""
		gemm := lfm3_vk_shader_name(pipes.gemm_names[dtype][:], "gemm", dtype, suffix)
		gemm64 := lfm3_vk_shader_name(pipes.gemm64_names[dtype][:], "gemm64", dtype, suffix)
		lfm3_vk_load_pipeline(ex, gemv, 3, size_of(Lfm3_Vk_Gemv_Params), &pipes.gemv[dtype]) or_return
		lfm3_vk_load_pipeline(ex, gemm, 3, size_of(vk.Gemm_Params), &pipes.gemm[dtype]) or_return
		lfm3_vk_load_pipeline(ex, gemm64, 3, size_of(vk.Gemm_Params), &pipes.gemm64[dtype]) or_return
		gemm8 := lfm3_vk_shader_name(pipes.gemm8_names[dtype][:], "gemm8", dtype)
		gemm16 := lfm3_vk_shader_name(pipes.gemm16_names[dtype][:], "gemm16", dtype)
		lfm3_vk_load_pipeline(ex, gemm8, 3, size_of(vk.Gemm_Params), &pipes.gemm8[dtype], allow_device_fallback = true) or_return
		lfm3_vk_load_pipeline(ex, gemm16, 3, size_of(vk.Gemm_Params), &pipes.gemm16[dtype], allow_device_fallback = true) or_return
		gemm8_gu := lfm3_vk_shader_name(pipes.gemm8_gate_up_names[dtype][:], "gemm8_gate_up", dtype)
		gemm16_gu := lfm3_vk_shader_name(pipes.gemm16_gate_up_names[dtype][:], "gemm16_gate_up", dtype)
		gemm_gu := lfm3_vk_shader_name(pipes.gemm_gate_up_names[dtype][:], "gemm_gate_up", dtype)
		lfm3_vk_load_pipeline(ex, gemm8_gu, 4, size_of(vk.Gemm_Params), &pipes.gemm8_gate_up[dtype], allow_device_fallback = true) or_return
		lfm3_vk_load_pipeline(ex, gemm16_gu, 4, size_of(vk.Gemm_Params), &pipes.gemm16_gate_up[dtype], allow_device_fallback = true) or_return
		lfm3_vk_load_pipeline(ex, gemm_gu, 4, size_of(vk.Gemm_Params), &pipes.gemm_gate_up[dtype], allow_device_fallback = true) or_return
	}
	lfm3_vk_load_pipeline(ex, "gemm_merge.spv", 3, size_of(vk.Gemm_Params), &pipes.gemm_merge) or_return
	lfm3_vk_load_pipeline(ex, "norm_rms.spv", 4, size_of(Lfm3_Vk_Rms_Params), &pipes.rms_norm) or_return
	lfm3_vk_load_pipeline(ex, "swiglu.spv", 3, size_of(Lfm3_Vk_Count_Params), &pipes.swiglu) or_return
	lfm3_vk_load_pipeline(ex, "norm_residual.spv", 6, size_of(Lfm3_Vk_Res_Params), &pipes.res_norm) or_return
	prefill_base := "attn_gqa_prefill_dim128.spv" if (weights.cfg.key_length == 128 && ex.cache_type_k != .F32 && ex.cache_type_v != .F32) else (
		"attn_gqa_prefill.spv" if (ex.cache_type_k == .F32 || ex.cache_type_v == .F32) else "attn_gqa_prefill_values.spv"
	)
	lfm3_vk_load_kv_pipeline(ex, "qk_norm_rope.spv", "qk_norm_rope_typed.spv", 8, size_of(Lfm3_Vk_Qk_Params), &pipes.qk_norm_rope) or_return
	lfm3_vk_load_kv_pipeline(ex, "attn_gqa_decode.spv", "attn_gqa_decode_typed.spv", 10, size_of(Lfm3_Vk_Attn_Params), &pipes.attn) or_return
	lfm3_vk_load_kv_pipeline(ex, prefill_base, "attn_gqa_prefill_typed.spv", 5, size_of(Lfm3_Vk_Attn_Params), &pipes.attn_prefill, true) or_return
	pipes.attn_prefill_dim128 = pipes.attn_prefill.pipeline != 0 && pipes.attn_prefill.profile_name == "attn_gqa_prefill_dim128.spv"
	if !weights.cfg.causal {
		scope_base := "attn_gqa_prefill_scope_dim128.spv" if (weights.cfg.key_length == 128 && ex.cache_type_k != .F32 && ex.cache_type_v != .F32) else "attn_gqa_prefill_scope.spv"
		lfm3_vk_load_kv_pipeline(ex, scope_base, "attn_gqa_prefill_scope_typed.spv", LFM3_VK_ATTN_SCOPE_BINDINGS, size_of(Lfm3_Vk_Attn_Params), &pipes.attn_prefill_scope, true) or_return
		pipes.attn_prefill_scope_dim128 = pipes.attn_prefill_scope.pipeline != 0 && pipes.attn_prefill_scope.profile_name == "attn_gqa_prefill_scope_dim128.spv"
	}
	lfm3_vk_load_pipeline(ex, "shortconv.spv", 4, size_of(Lfm3_Vk_Conv_Params), &pipes.shortconv) or_return
	lfm3_vk_load_pipeline(ex, "argmax_partial.spv", 2, size_of(Lfm3_Vk_Argmax_Params), &pipes.argmax) or_return
	for &layer in weights.layers {
		if pipes.gate_up.pipeline == 0 && layer.ffn_gate.dtype == .Q4_K && layer.ffn_up.dtype == .Q4_K {
			lfm3_vk_load_pipeline(ex, "gemv_gate_up_q4_k.spv", 4, size_of(Lfm3_Vk_Gemv_Params), &pipes.gate_up) or_return
		}
		if pipes.in_proj_conv.pipeline == 0 && layer.kind == .ShortConv && layer.shortconv_in_proj.dtype == .Q4_K && lfm3_vk_in_proj_conv_ok(&weights.cfg) {
			lfm3_vk_load_pipeline(ex, "gemv_conv_q4_k.spv", 5, size_of(Lfm3_Vk_In_Proj_Conv_Params), &pipes.in_proj_conv) or_return
		}
	}
	if formats.split[.Q4_K] {
		lfm3_vk_load_pipeline(ex, "gemv_split_q4_k.spv", 3, size_of(Lfm3_Vk_Gemv_Params), &pipes.gemv_split_q4) or_return
	}
	if formats.split[.Q5_K] {
		lfm3_vk_load_pipeline(ex, "gemv_split_q5_k.spv", 3, size_of(Lfm3_Vk_Gemv_Params), &pipes.gemv_split_q5) or_return
	}
	if formats.split[.Q6_K] {
		lfm3_vk_load_pipeline(ex, "gemv_split_q6_k.spv", 3, size_of(Lfm3_Vk_Gemv_Params), &pipes.gemv_split_q6) or_return
	}
	return .None
}

// lfm3_vk_release_pages hands the mapped GGUF pages just consumed back to the
// kernel so the file mapping never accumulates in RSS. `data` must be a slice of
// the read-only mapping: MADV_DONTNEED on anonymous memory would zero live heap
// pages instead.
@(private)
lfm3_vk_release_pages :: proc(data: []u8) {
	// MADV_DONTNEED: the pages are clean file-backed page cache, so dropping them
	// from the mapping costs no I/O and keeps Peak RSS at the staging size instead
	// of the whole model. glibc's posix_madvise() is only advisory here and the
	// kernel ignores it, so the syscall goes out directly.
	when ODIN_OS == .Linux {
		PAGE :: 4096
		MADV_DONTNEED :: 4
		if len(data) == 0 {
			return
		}
		base := uintptr(raw_data(data))
		start := base & ~uintptr(PAGE - 1)
		end := (base + uintptr(len(data)) + uintptr(PAGE) - 1) & ~uintptr(PAGE - 1)
		linux.syscall(linux.SYS_madvise, start, end - start, MADV_DONTNEED)
	} else {
		_ = data
	}
}

// lfm3_vk_create_cached_buffer allocates a host-visible mirror. `cached` prefers a
// CPU-cached memory type; every current caller leaves it uncached
// (`HOST_VISIBLE | HOST_COHERENT`), which is right for buffers the host writes and
// the device reads (`token_buffer`). Buffers the host only reads back use
// `vk.create_buffer` with `.Readback` instead.
@(private)
lfm3_vk_create_cached_buffer :: proc(
	ex: ^LFM3_Vk_Executor,
	size: u64,
	cached := false,
) -> (
	buffer: vk.Buffer,
	err: LFM3_Vk_Error,
) {
	buffer_info := vulkan.BufferCreateInfo {
		sType = .BUFFER_CREATE_INFO,
		size  = vulkan.DeviceSize(size),
		usage = {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST},
	}
	result := vulkan.CreateBuffer(ex.ctx.device, &buffer_info, nil, &buffer.handle)
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Buffer_Failed
	}

	requirements: vulkan.MemoryRequirements
	vulkan.GetBufferMemoryRequirements(ex.ctx.device, buffer.handle, &requirements)

	wanted := [2]vulkan.MemoryPropertyFlags {
		cached ? {.HOST_VISIBLE, .HOST_COHERENT, .HOST_CACHED} : {.HOST_VISIBLE, .HOST_COHERENT},
		cached ? {.HOST_VISIBLE, .HOST_COHERENT} : {.HOST_VISIBLE, .HOST_COHERENT},
	}
	memory_type := ~u32(0)
	for flags in wanted {
		for index in 0 ..< u32(ex.ctx.memory_properties.memoryTypeCount) {
			if requirements.memoryTypeBits & (1 << index) == 0 {
				continue
			}
			if flags <= ex.ctx.memory_properties.memoryTypes[index].propertyFlags {
				memory_type = index
				break
			}
		}
		if memory_type != ~u32(0) {
			break
		}
	}
	if memory_type == ~u32(0) {
		vulkan.DestroyBuffer(ex.ctx.device, buffer.handle, nil)
		return {}, .Device_Unavailable
	}

	allocate_info := vulkan.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		allocationSize  = requirements.size,
		memoryTypeIndex = memory_type,
	}
	result = vk.allocate_buffer_memory(&ex.ctx, &buffer, &allocate_info)
	ex.ctx.last_result = result
	if result != .SUCCESS {
		vulkan.DestroyBuffer(ex.ctx.device, buffer.handle, nil)
		return {}, .Buffer_Failed
	}
	if vulkan.BindBufferMemory(ex.ctx.device, buffer.handle, buffer.memory, 0) != .SUCCESS {
		vk.free_buffer_memory(&ex.ctx, &buffer)
		vulkan.DestroyBuffer(ex.ctx.device, buffer.handle, nil)
		return {}, .Buffer_Failed
	}
	if vulkan.MapMemory(
		ex.ctx.device,
		buffer.memory,
		0,
		vulkan.DeviceSize(vulkan.WHOLE_SIZE),
		{},
		&buffer.mapped,
	) != .SUCCESS {
		vk.free_buffer_memory(&ex.ctx, &buffer)
		vulkan.DestroyBuffer(ex.ctx.device, buffer.handle, nil)
		return {}, .Buffer_Failed
	}
	buffer.size = size
	buffer.kind = .Host_Visible
	return buffer, .None
}

// lfm3_vk_upload_slot_to streams one tensor slot into `target` through
// `staging`, repacking Q8_0 blocks into the 36-byte GPU layout (value-exact).
// When `release_mapped` is true and the slot points at a file mapping, raw
// pages are handed back as they are consumed.
@(private)
lfm3_vk_upload_slot_to :: proc(
	ctx: ^vk.Compute_Context,
	target: ^vk.Buffer,
	staging: ^vk.Buffer,
	slot: Tensor_Slot,
	release_mapped := false,
) -> LFM3_Vk_Error {
	if len(slot.data) == 0 {
		return .None
	}
	if staging.mapped == nil {
		return .Transfer_Failed
	}
	if slot.dtype == .Q8_0 {
		_, ok := quant.q8_0_gpu_byte_size(len(slot.data))
		if !ok {
			return .Transfer_Failed
		}
		per_chunk := int(staging.size) / quant.Q8_0_GPU_BLOCK_BYTES
		if per_chunk <= 0 {
			return .Transfer_Failed
		}
		blocks := len(slot.data) / size_of(quant.Block_Q8_0)
		raw_stride := size_of(quant.Block_Q8_0)
		for first := 0; first < blocks; first += per_chunk {
			count := min(per_chunk, blocks - first)
			src := slot.data[first * raw_stride:(first + count) * raw_stride]
			dst := slice.from_ptr((^u8)(staging.mapped), count * quant.Q8_0_GPU_BLOCK_BYTES)
			if !quant.repack_q8_0_for_gpu_into(dst, src) {
				return .Transfer_Failed
			}
			if vk.copy_buffer(ctx, target, staging, u64(count * quant.Q8_0_GPU_BLOCK_BYTES), slot.offset + u64(first * quant.Q8_0_GPU_BLOCK_BYTES), 0) != .None {
				return .Transfer_Failed
			}
			if release_mapped && slot.mapped {
				lfm3_vk_release_pages(src)
			}
		}
		return .None
	}
	src := slot.data
	written := u64(0)
	for len(src) > 0 {
		size := min(len(src), int(staging.size))
		mem.copy(staging.mapped, raw_data(src), size)
		if vk.copy_buffer(ctx, target, staging, u64(size), slot.offset + written, 0) != .None {
			return .Transfer_Failed
		}
		if release_mapped && slot.mapped {
			lfm3_vk_release_pages(src[:size])
		}
		src = src[size:]
		written += u64(size)
	}
	return .None
}

@(private)
lfm3_vk_upload_slot :: proc(
	ex: ^LFM3_Vk_Executor,
	staging: ^vk.Buffer,
	slot: Tensor_Slot,
) -> LFM3_Vk_Error {
	return lfm3_vk_upload_slot_to(&ex.ctx, &ex.weight_buffer, staging, slot, release_mapped = true)
}

// lfm3_vk_assign_slot gives one tensor a 256-byte aligned range of the weight
// arena, reserving the Q6_K tail slack, and records it for the upload pass.
@(private)
lfm3_vk_assign_slot :: proc(
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
	data: []u8,
	rows, cols: int,
	dtype: tensor.DType,
	out: ^Gpu_Tensor,
	mapped := true,
) {
	cursor^ = lfm3_vk_align_up(cursor^, LFM3_VK_WEIGHT_ALIGN)
	offset := cursor^
	padded := lfm3_vk_align_up(u64(len(data)) + LFM3_VK_WEIGHT_TAIL_BYTES, 16)
	if dtype == .Q8_0 {
		if gpu, gpu_ok := quant.q8_0_gpu_byte_size(len(data)); gpu_ok {
			padded = lfm3_vk_align_up(u64(gpu) + LFM3_VK_WEIGHT_TAIL_BYTES, 16)
		}
	}
	cursor^ += padded
	append(slots, Tensor_Slot{offset = offset, bytes = padded, data = data, mapped = mapped, dtype = dtype})
	if out != nil {
		out^ = Gpu_Tensor {
			offset = offset,
			bytes  = padded,
			rows   = rows,
			cols   = cols,
			dtype  = dtype,
			space  = .Weights,
		}
	}
}

// lfm3_vk_assign_view assigns one optional tensor view, ignoring absent tensors
// (the post norms are the only optional LFM3 weights).
@(private)
lfm3_vk_assign_view :: proc(
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
	view: Tensor_View,
	out: ^Gpu_Tensor,
) {
	// Generated models (tests) carry data without GGUF tensor info.
	if view.info == nil && len(view.data) == 0 {
		return
	}
	// Only GGUF tensors (with info) live in the file mapping.
	lfm3_vk_assign_slot(slots, cursor, view.data, view.rows, view.cols, view.dtype, out, view.info != nil)
}

// lfm3_vk_load_weights opens the GGUF, assigns every tensor a slice of the weight
// arena, uploads it and closes the file. The ShortConv kernels are uploaded in
// the tap-major layout the device kernel wants.
@(private)
lfm3_vk_upload_weights :: proc(
	ex: ^LFM3_Vk_Executor,
	weights: ^LFM3_Weights,
	options: LFM3_Vk_Options,
	loc := #caller_location,
) -> LFM3_Vk_Error {
	// Only the scalar geometry is copied: the per-layer slices stay owned by the
	// caller's `LFM3_Weights`, and every per-layer fact the executor needs (kind
	// and KV head count) is copied into `ex.layers` below.
	ex.cfg = weights.cfg
	ex.cfg.head_count_kv = nil
	ex.cfg.sliding_window_pattern = nil

	cfg := &ex.cfg
	ex.max_seq = options.max_seq
	if ex.max_seq <= 0 {
		ex.max_seq = min(cfg.context_length, LFM3_VK_MAX_SEQ)
	}
	if ex.max_seq <= 0 {
		return .Invalid_Argument
	}
	ex.kv_capacity = lfm3_vk_kv_initial_rows(ex.max_seq, ex.max_batch, options.kv_initial_rows)

	slots := make([dynamic]Tensor_Slot, 0, 320, ex.allocator, loc)
	defer delete(slots)

	// One host buffer holds every transposed ShortConv kernel; it only has to
	// live until the upload below.
	conv_floats := 0
	for layer in 0 ..< cfg.block_count {
		if weights.layers[layer].kind == .ShortConv {
			conv_floats += cfg.embedding_length * cfg.shortconv_l_cache
		}
	}
	conv_host := make([]f32, conv_floats, ex.allocator, loc)
	if conv_floats > 0 && conv_host == nil {
		return .Out_Of_Memory
	}
	defer delete(conv_host, ex.allocator)
	conv_cursor := 0

	cursor := u64(0)
	lfm3_vk_assign_slot(
		&slots,
		&cursor,
		weights.token_embd.data,
		weights.token_embd.rows,
		weights.token_embd.cols,
		weights.token_embd.dtype,
		&ex.token_embd,
		weights.token_embd.info != nil,
	)
	if weights.output_tied {
		ex.output = ex.token_embd
	} else {
		lfm3_vk_assign_view(&slots, &cursor, weights.output, &ex.output)
	}
	lfm3_vk_assign_slot(
		&slots,
		&cursor,
		weights.output_norm.data,
		weights.output_norm.rows,
		weights.output_norm.cols,
		weights.output_norm.dtype,
		&ex.output_norm,
		weights.output_norm.info != nil,
	)
	if weights.rope_freqs.info != nil {
		lfm3_vk_assign_slot(
			&slots,
			&cursor,
			weights.rope_freqs.data,
			weights.rope_freqs.rows,
			weights.rope_freqs.cols,
			weights.rope_freqs.dtype,
			&ex.rope_freqs,
		)
	}

	layers := make([]LFM3_Vk_Layer, cfg.block_count, ex.allocator, loc)
	if layers == nil {
		return .Out_Of_Memory
	}
	ex.layers = layers

	for layer_index in 0 ..< cfg.block_count {
		source := &weights.layers[layer_index]
		layer := &ex.layers[layer_index]
		layer.kind = source.kind
		layer.n_head_kv = int(weights.cfg.head_count_kv[layer_index])
		layer.has_post_attention_norm = source.has_post_attention_norm
		layer.has_post_ffw_norm = source.has_post_ffw_norm
		layer.has_fused_gate_up = source.ffn_gate.dtype == .Q4_K && source.ffn_up.dtype == .Q4_K
		layer.has_fused_in_proj_conv =
			source.kind == .ShortConv && source.shortconv_in_proj.dtype == .Q4_K && lfm3_vk_in_proj_conv_ok(&weights.cfg)

		lfm3_vk_assign_view(&slots, &cursor, source.attn_norm, &layer.attn_norm)
		lfm3_vk_assign_view(&slots, &cursor, source.post_attention_norm, &layer.post_attention_norm)
		lfm3_vk_assign_view(&slots, &cursor, source.ffn_norm, &layer.ffn_norm)
		lfm3_vk_assign_view(&slots, &cursor, source.post_ffw_norm, &layer.post_ffw_norm)
		lfm3_vk_assign_view(&slots, &cursor, source.ffn_gate, &layer.ffn_gate)
		lfm3_vk_assign_view(&slots, &cursor, source.ffn_up, &layer.ffn_up)
		lfm3_vk_assign_view(&slots, &cursor, source.ffn_down, &layer.ffn_down)

		switch source.kind {
		case .ShortConv:
			lfm3_vk_assign_view(&slots, &cursor, source.shortconv_in_proj, &layer.shortconv_in_proj)
			lfm3_vk_assign_view(&slots, &cursor, source.shortconv_out_proj, &layer.shortconv_out_proj)

			// The GGUF kernel is channel-major `[d_inner][l_cache]`; the device
			// kernel wants tap-major `[l_cache][d_inner]`.
			kernel_floats := cfg.embedding_length * cfg.shortconv_l_cache
			destination := conv_host[conv_cursor:conv_cursor + kernel_floats]
			conv_cursor += kernel_floats
			source_floats, floats_ok := tensor_view_f32(source.shortconv_conv)
			if !floats_ok || len(source_floats) != kernel_floats {
				return .Weights_Load
			}
			if ex.ctx.device == nil {
				return .Weights_Load
			}
			for channel in 0 ..< cfg.embedding_length {
				for tap in 0 ..< cfg.shortconv_l_cache {
					destination[tap * cfg.embedding_length + channel] =
						source_floats[channel * cfg.shortconv_l_cache + tap]
				}
			}
			lfm3_vk_assign_slot(
				&slots,
				&cursor,
				slice.to_bytes(destination),
				cfg.shortconv_l_cache,
				cfg.embedding_length,
				.F32,
				&layer.shortconv_conv,
			)
			// The kernel comes from `conv_host`, not from the mapping.
			slots[len(slots) - 1].mapped = false
		case .Full_Attn, .SWA_Attn:
			lfm3_vk_assign_view(&slots, &cursor, source.attn_q, &layer.attn_q)
			lfm3_vk_assign_view(&slots, &cursor, source.attn_k, &layer.attn_k)
			lfm3_vk_assign_view(&slots, &cursor, source.attn_v, &layer.attn_v)
			lfm3_vk_assign_view(&slots, &cursor, source.attn_q_norm, &layer.attn_q_norm)
			lfm3_vk_assign_view(&slots, &cursor, source.attn_k_norm, &layer.attn_k_norm)
			lfm3_vk_assign_view(&slots, &cursor, source.attn_gate, &layer.attn_gate)
			lfm3_vk_assign_view(&slots, &cursor, source.attn_output, &layer.attn_output)
		}
	}
	ex.weight_bytes = cursor
	max_tensor_bytes: u64
	for slot in slots {
		max_tensor_bytes = max(max_tensor_bytes, u64(len(slot.data)))
	}
	if issue := vk.inference_device_issue(&ex.ctx.caps, max_tensor_bytes); issue != "" {
		fmt.eprintfln("ternshift: %s: %s", vk.device_name(&ex.ctx), issue)
		return .Unsupported_Device
	}

	weight_buffer, buffer_err := vk.create_buffer(&ex.ctx, ex.weight_bytes, .Device_Local)
	if buffer_err != .None {
		return .Buffer_Failed
	}
	ex.weight_buffer = weight_buffer

	staging, staging_err := vk.create_buffer(&ex.ctx, u64(LFM3_VK_STAGING_BYTES), .Staging)
	if staging_err != .None {
		return .Buffer_Failed
	}
	defer vk.destroy_buffer(&ex.ctx, &staging)

	for slot in slots {
		if upload_err := lfm3_vk_upload_slot(ex, &staging, slot); upload_err != .None {
			return upload_err
		}
	}
	return .None
}

// lfm3_vk_alloc_act carves one activation out of the arena cursor.
@(private)
lfm3_vk_alloc_act :: proc(
	ex: ^LFM3_Vk_Executor,
	cursor: ^u64,
	rows, cols: int,
) -> Gpu_Tensor {
	element_bytes := u64(size_of(f32))
	bytes := u64(rows) * u64(cols) * element_bytes
	cursor^ = lfm3_vk_align_up(cursor^, ex.binding_alignment)
	offset := cursor^
	cursor^ += lfm3_vk_align_up(bytes, 16)
	return Gpu_Tensor {
		offset = offset,
		bytes  = bytes,
		rows   = rows,
		cols   = cols,
		dtype  = .F32,
		space  = .Acts,
	}
}

@(private)
lfm3_vk_layout_state :: proc(ex: ^LFM3_Vk_Executor) {
	cfg := &ex.cfg
	kv_cursor := u64(0)
	conv_cursor := u64(0)
	for &layer in ex.layers {
		switch layer.kind {
		case .Full_Attn, .SWA_Attn:
			layer.k_cache, layer.v_cache = lfm3_vk_kv_tensors(ex, &layer, &kv_cursor, ex.kv_capacity)
		case .ShortConv:
			taps := max(cfg.shortconv_l_cache - 1, 0)
			conv_bytes := u64(taps) * u64(cfg.embedding_length) * u64(size_of(f32))
			conv_cursor = lfm3_vk_align_up(conv_cursor, 256)
			layer.conv_state = Gpu_Tensor {
				offset = conv_cursor,
				bytes  = max(conv_bytes, 4),
				rows   = taps,
				cols   = cfg.embedding_length,
				dtype  = .F32,
				space  = .Conv,
			}
			conv_cursor += max(conv_bytes, u64(16))
		}
	}
	ex.state_bytes = lfm3_vk_align_up(kv_cursor, 16)
	ex.conv_bytes = lfm3_vk_align_up(conv_cursor, 16)
}

// lfm3_vk_build_graph lays out the activation and state arenas, creates their
// buffers and allocates every descriptor set of the graph.
@(private)
lfm3_vk_build_graph :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	cfg := &ex.cfg
	emb := cfg.embedding_length
	ff := cfg.feed_forward_length
	rows := ex.max_batch + LFM3_VK_GEMM_TILE

	kv_dim_max := 0
	for layer in &ex.layers {
		kv_dim_max = max(kv_dim_max, layer.n_head_kv * cfg.value_length)
	}
	q_dim := cfg.head_count * cfg.key_length
	out_dim := cfg.head_count * cfg.value_length

	acts := &ex.acts
	cursor := u64(0)
	acts.x_a = lfm3_vk_alloc_act(ex, &cursor, rows, emb)
	acts.x_b = lfm3_vk_alloc_act(ex, &cursor, rows, emb)
	acts.h = lfm3_vk_alloc_act(ex, &cursor, rows, emb)
	acts.h2 = lfm3_vk_alloc_act(ex, &cursor, rows, emb)
	acts.m = lfm3_vk_alloc_act(ex, &cursor, rows, emb)
	acts.m2 = lfm3_vk_alloc_act(ex, &cursor, rows, emb)
	acts.q = lfm3_vk_alloc_act(ex, &cursor, rows, max(q_dim, emb))
	acts.k = lfm3_vk_alloc_act(ex, &cursor, rows, kv_dim_max)
	acts.v = lfm3_vk_alloc_act(ex, &cursor, rows, kv_dim_max)
	acts.attn_out = lfm3_vk_alloc_act(ex, &cursor, rows, out_dim)
	acts.attn_gate = lfm3_vk_alloc_act(ex, &cursor, rows, cfg.head_count)
	if cfg.key_length == 128 && cfg.value_length == 128 &&
	   ex.ctx.caps.subgroup_size == 64 && ex.max_seq >= LFM3_VK_ATTN_SWA_MIN_KEYS {
		lfm3_vk_load_kv_pipeline(
			ex,
			"attn_gqa_split.spv",
			lfm3_vk_attn_split_shader(ex.cache_type_k, ex.cache_type_v),
			LFM3_VK_ATTN_SPLIT_BINDINGS,
			size_of(Lfm3_Vk_Attn_Params),
			&ex.pipes.attn_split,
		) or_return
		lfm3_vk_load_pipeline(ex, "attn_gqa_merge.spv", LFM3_VK_ATTN_MERGE_BINDINGS, size_of(Lfm3_Vk_Attn_Params), &ex.pipes.attn_merge) or_return
		splits := lfm3_vk_attn_split_count(ex, ex.max_seq)
		acts.attn_partials = lfm3_vk_alloc_act(ex, &cursor, splits * cfg.head_count, cfg.key_length + 2)
	}
	acts.bcx = lfm3_vk_alloc_act(ex, &cursor, rows, 3 * emb)
	acts.gate = lfm3_vk_alloc_act(ex, &cursor, rows, ff)
	acts.up = lfm3_vk_alloc_act(ex, &cursor, rows, ff)
	acts.buf = lfm3_vk_alloc_act(ex, &cursor, rows, ff)
	acts.lm_in = lfm3_vk_alloc_act(ex, &cursor, 1, emb)
	if ex.score_batch > 0 {
		ex.score_rows = lfm3_vk_alloc_act(ex, &cursor, ex.score_batch, emb)
	}
	ex.act_bytes = lfm3_vk_align_up(cursor, 16)

	act_buffer, act_err := vk.create_buffer(&ex.ctx, ex.act_bytes, .Device_Local)
	if act_err != .None {
		return .Buffer_Failed
	}
	ex.act_buffer = act_buffer

	// KV arena at the initial capacity; ShortConv histories in their own buffer.
	lfm3_vk_layout_state(ex)
	if ex.state_bytes > 0 {
		lfm3_vk_kv_budget_warn(ex, ex.state_bytes, ex.kv_capacity)
		state_buffer, state_err := vk.create_buffer(&ex.ctx, ex.state_bytes, .Device_Local)
		if state_err != .None {
			return .Buffer_Failed
		}
		ex.state_buffer = state_buffer
	}
	if ex.conv_bytes > 0 {
		conv_buffer, conv_err := vk.create_buffer(&ex.ctx, ex.conv_bytes, .Device_Local)
		if conv_err != .None {
			return .Buffer_Failed
		}
		ex.conv_buffer = conv_buffer
	}

	logits_buffer, logits_err := vk.create_buffer(
		&ex.ctx,
		u64(cfg.vocab_size) * u64(size_of(f32)),
		.Device_Local,
	)
	if logits_err != .None {
		return .Buffer_Failed
	}
	ex.logits_buffer = logits_buffer

	// Device-local logits keep the LM head's 500 KiB of shader writes off the PCIe
	// path and let the argmax kernel read them at VRAM speed; the staging mirror
	// only receives a copy when the caller asks for the full vector.
	logits_staging, mirror_err := vk.create_buffer(
		&ex.ctx,
		u64(cfg.vocab_size) * u64(size_of(f32)),
		.Readback,
	)
	if mirror_err != .None {
		return .Buffer_Failed
	}
	ex.logits_staging = logits_staging

	// One argmax candidate per workgroup of LANES * PER_THREAD logits.
	ex.argmax_groups = (cfg.vocab_size + LFM3_VK_ARGMAX_LANES*LFM3_VK_ARGMAX_PER_THREAD - 1) /
		(LFM3_VK_ARGMAX_LANES * LFM3_VK_ARGMAX_PER_THREAD)
	argmax_partials, argmax_err := vk.create_buffer(
		&ex.ctx,
		u64(ex.argmax_groups) * 2 * u64(size_of(u32)),
		.Readback,
		{.STORAGE_BUFFER},
	)
	if argmax_err != .None {
		return .Buffer_Failed
	}
	ex.argmax_partials = argmax_partials

	token_buffer, token_err := lfm3_vk_create_cached_buffer(
		ex,
		u64(ex.max_batch) * u64(size_of(u32)),
	)
	if token_err != .None {
		return token_err
	}
	ex.token_buffer = token_buffer
	if !cfg.causal {
		scope_buffer, scope_err := lfm3_vk_create_cached_buffer(ex, u64(ex.max_batch) * u64(size_of(u32)))
		if scope_err != .None {
			return scope_err
		}
		ex.scope_buffer = scope_buffer
	}

	host_logits := make([]f32, cfg.vocab_size, ex.allocator)
	if host_logits == nil {
		return .Out_Of_Memory
	}
	ex.host_logits = host_logits

	// Clear the arenas: a GEMM tail tile reads past the live rows, and a zero
	// baseline keeps those reads deterministic.
	if zero_err := vk.zero_buffer(&ex.ctx, &ex.act_buffer); zero_err != .None {
		return .Transfer_Failed
	}
	if ex.state_bytes > 0 {
		if zero_err := vk.zero_buffer(&ex.ctx, &ex.state_buffer); zero_err != .None {
			return .Transfer_Failed
		}
	}
	if ex.conv_bytes > 0 {
		if zero_err := vk.zero_buffer(&ex.ctx, &ex.conv_buffer); zero_err != .None {
			return .Transfer_Failed
		}
	}

	if command_err := lfm3_vk_create_command(ex); command_err != .None {
		return command_err
	}

	return lfm3_vk_build_descriptors(ex)
}

// lfm3_vk_make_set_into allocates a set and stores it in `out`.
@(private)
lfm3_vk_make_set_into :: proc(
	ex: ^LFM3_Vk_Executor,
	pipeline: ^vk.Compute_Pipeline,
	out: ^vulkan.DescriptorSet,
	parts: ..Gpu_Slice,
) -> LFM3_Vk_Error {
	set, set_err := lfm3_vk_make_set(ex, pipeline, parts)
	if set_err != .None {
		return set_err
	}
	out^ = set
	return .None
}

// lfm3_vk_alloc_set allocates one descriptor set without writing it.
@(private)
lfm3_vk_alloc_set :: proc(
	ex: ^LFM3_Vk_Executor,
	pipeline: ^vk.Compute_Pipeline,
	out: ^vulkan.DescriptorSet,
) -> LFM3_Vk_Error {
	set, err := vk.descriptor_arena_allocate(&ex.ctx, &ex.descriptors, pipeline)
	if err != .None {
		return .Descriptor_Failed
	}
	out^ = set
	return .None
}

// lfm3_vk_write_kv_sets points every descriptor set of an attention layer that
// binds its K/V cache at the current cache tensors. It writes the sets in place,
// so a KV cache growth rewrites them without taking new sets from the pool.
@(private)
lfm3_vk_write_kv_sets :: proc(ex: ^LFM3_Vk_Executor, layer: ^LFM3_Vk_Layer) -> LFM3_Vk_Error {
	acts := &ex.acts
	s := lfm3_vk_gpu_slice
	write :: proc(ex: ^LFM3_Vk_Executor, set: vulkan.DescriptorSet, parts: []Gpu_Slice) -> LFM3_Vk_Error {
		if vk.update_descriptor_ranges(&ex.ctx, set, parts) != .None {
			return .Descriptor_Failed
		}
		return .None
	}
	qk_norm := [?]Gpu_Slice{
		s(ex, acts.q), s(ex, acts.k), s(ex, acts.v), s(ex, layer.attn_q_norm), s(ex, layer.attn_k_norm),
		s(ex, ex.rope_freqs), s(ex, layer.k_cache), s(ex, layer.v_cache),
	}
	write(ex, layer.ds_qk_norm, qk_norm[:]) or_return
	attn := [?]Gpu_Slice{
		s(ex, acts.q), s(ex, acts.attn_out), s(ex, layer.k_cache), s(ex, layer.v_cache), s(ex, acts.attn_gate),
		s(ex, acts.k), s(ex, acts.v), s(ex, layer.attn_q_norm), s(ex, layer.attn_k_norm), s(ex, ex.rope_freqs),
	}
	write(ex, layer.ds_attn, attn[:]) or_return
	if layer.ds_attn_split != 0 {
		// The partition binds the raw K/V rows, norms and RoPE factors after the
		// merge's six buffers for the fused QK norm, RoPE and KV store.
		split := [LFM3_VK_ATTN_SPLIT_BINDINGS]Gpu_Slice{
			s(ex, acts.q), s(ex, acts.attn_out), s(ex, layer.k_cache),
			s(ex, layer.v_cache), s(ex, acts.attn_gate), s(ex, acts.attn_partials),
			s(ex, acts.k), s(ex, acts.v), s(ex, layer.attn_q_norm), s(ex, layer.attn_k_norm), s(ex, ex.rope_freqs),
		}
		write(ex, layer.ds_attn_split, split[:]) or_return
		write(ex, layer.ds_attn_merge, split[:LFM3_VK_ATTN_MERGE_BINDINGS]) or_return
	}
	if layer.ds_attn_prefill != 0 {
		prefill := [?]Gpu_Slice{
			s(ex, acts.q), s(ex, acts.attn_out), s(ex, layer.k_cache), s(ex, layer.v_cache), s(ex, acts.attn_gate),
		}
		write(ex, layer.ds_attn_prefill, prefill[:]) or_return
	}
	if layer.ds_attn_scope != 0 {
		// Bindings 5 and 6 (sinks, relative-bias table) are never read by the
		// ext_none variants; they alias the query rows.
		scope := [LFM3_VK_ATTN_SCOPE_BINDINGS]Gpu_Slice{
			s(ex, acts.q), s(ex, acts.attn_out), s(ex, layer.k_cache), s(ex, layer.v_cache), s(ex, acts.attn_gate),
			s(ex, acts.q), s(ex, acts.q), lfm3_vk_host_slice(&ex.scope_buffer),
		}
		write(ex, layer.ds_attn_scope, scope[:]) or_return
	}
	return .None
}

// lfm3_vk_host_slice exposes a whole host-visible buffer as a descriptor range.
@(private)
lfm3_vk_host_slice :: proc(buffer: ^vk.Buffer) -> Gpu_Slice {
	return Gpu_Slice{buffer = buffer, offset = 0, size = buffer.size}
}

// lfm3_vk_build_descriptors allocates every descriptor set the graph uses, once,
// so a forward pass only issues binds.
@(private)
lfm3_vk_build_descriptors :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	cfg := &ex.cfg
	acts := &ex.acts
	pipes := &ex.pipes
	emb := cfg.embedding_length
	s := lfm3_vk_gpu_slice

	embed_kernel, embed_ok := lfm3_vk_kernel(ex.token_embd.dtype)
	if !embed_ok {
		return .Weights_Load
	}

	// Embedding lookup: the table stays in its native GGUF format.
	if err := lfm3_vk_make_set_into(
		ex,
		&pipes.embed[embed_kernel],
		&ex.ds_embed,
		s(ex, ex.token_embd),
		lfm3_vk_host_slice(&ex.token_buffer),
		s(ex, acts.x_a),
	); err != .None {
		return err
	}

	// Hidden-state ping-pong. The post norms act on the mixer output alone (see
	// the graph comment at the top of this file), so each layer closes with two
	// fused stages: `mid` turns the mixer output into the residual sum plus the
	// FFN norm input, `tail` turns the down projection into the next residual sum
	// plus the next layer's attention norm input. Two dispatches replace the
	// post-norm, add and next-norm trio, and layer 0 keeps one plain norm for the
	// embedding output.
	x_in := acts.x_a
	x_sum := acts.x_b

	for layer_index in 0 ..< cfg.block_count {
		layer := &ex.layers[layer_index]
		// h = rms_norm(x, attn_norm) for the first layer only; every later layer
		// gets its `h` from the previous layer's fused tail.
		if layer_index == 0 {
			if err := lfm3_vk_make_set_into(
				ex,
				&pipes.rms_norm,
				&layer.ds_norm,
				s(ex, x_in),
				s(ex, x_sum),
				s(ex, layer.attn_norm),
				s(ex, acts.h),
			); err != .None {
				return err
			}
		}

		// mid: m = rms_norm(m, post_attn) when present; x_sum = m + x;
		//      h2 = rms_norm(x_sum, ffn_norm).
		mid_post := layer.has_post_attention_norm ? layer.post_attention_norm : layer.ffn_norm
		if err := lfm3_vk_make_set_into(
			ex,
			&pipes.res_norm,
			&layer.ds_res_mid,
			s(ex, acts.m),
			s(ex, x_in),
			s(ex, mid_post),
			s(ex, layer.ffn_norm),
			s(ex, x_sum),
			s(ex, acts.h2),
		); err != .None {
			return err
		}

		switch layer.kind {
		case .ShortConv:
			// in_proj -> bcx, conv -> q (the attention-only buffer), out_proj -> m.
			in_kernel, in_ok := lfm3_vk_kernel(layer.shortconv_in_proj.dtype)
			out_kernel, out_ok := lfm3_vk_kernel(layer.shortconv_out_proj.dtype)
			if !in_ok || !out_ok {
				return .Weights_Load
			}
			if err := lfm3_vk_make_set_into(
				ex,
				lfm3_vk_gemv_pipeline(ex, in_kernel),
				&layer.ds_in_proj_g,
				s(ex, layer.shortconv_in_proj),
				s(ex, acts.h),
				s(ex, acts.bcx),
			); err != .None {
				return err
			}
			if err := lfm3_vk_make_set_into(
				ex,
				lfm3_vk_gemm_pipeline(ex, in_kernel),
				&layer.ds_in_proj_m,
				s(ex, layer.shortconv_in_proj),
				s(ex, acts.h),
				s(ex, acts.bcx),
			); err != .None {
				return err
			}
			if err := lfm3_vk_make_set_into(
				ex,
				&pipes.shortconv,
				&layer.ds_conv,
				s(ex, acts.bcx),
				s(ex, layer.conv_state),
				s(ex, layer.shortconv_conv),
				s(ex, acts.q),
			); err != .None {
				return err
			}
			// Decode: in_proj and conv as one dispatch, h -> q, no bcx round trip.
			if layer.has_fused_in_proj_conv {
				if err := lfm3_vk_make_set_into(
					ex,
					&pipes.in_proj_conv,
					&layer.ds_in_proj_c,
					s(ex, layer.shortconv_in_proj),
					s(ex, acts.h),
					s(ex, acts.q),
					s(ex, layer.conv_state),
					s(ex, layer.shortconv_conv),
				); err != .None {
					return err
				}
			}
			if err := lfm3_vk_make_set_into(
				ex,
				lfm3_vk_gemv_pipeline(ex, out_kernel),
				&layer.ds_out_proj_g,
				s(ex, layer.shortconv_out_proj),
				s(ex, acts.q),
				s(ex, acts.m),
			); err != .None {
				return err
			}
			if err := lfm3_vk_make_set_into(
				ex,
				lfm3_vk_gemm_pipeline(ex, out_kernel),
				&layer.ds_out_proj_m,
				s(ex, layer.shortconv_out_proj),
				s(ex, acts.q),
				s(ex, acts.m),
			); err != .None {
				return err
			}
		case .Full_Attn, .SWA_Attn:
			q_kernel, q_ok := lfm3_vk_kernel(layer.attn_q.dtype)
			k_kernel, k_ok := lfm3_vk_kernel(layer.attn_k.dtype)
			v_kernel, v_ok := lfm3_vk_kernel(layer.attn_v.dtype)
			g_kernel, g_ok := lfm3_vk_kernel(layer.attn_gate.dtype)
			o_kernel, o_ok := lfm3_vk_kernel(layer.attn_output.dtype)
			if !q_ok || !k_ok || !v_ok || !g_ok || !o_ok {
				return .Weights_Load
			}

			// q / k / v / gate
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemv_pipeline(ex, q_kernel), &layer.ds_q_g,
				s(ex, layer.attn_q), s(ex, acts.h), s(ex, acts.q)); err != .None { return err }
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemm_pipeline(ex, q_kernel), &layer.ds_q_m,
				s(ex, layer.attn_q), s(ex, acts.h), s(ex, acts.q)); err != .None { return err }
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemv_pipeline(ex, k_kernel), &layer.ds_k_g,
				s(ex, layer.attn_k), s(ex, acts.h), s(ex, acts.k)); err != .None { return err }
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemm_pipeline(ex, k_kernel), &layer.ds_k_m,
				s(ex, layer.attn_k), s(ex, acts.h), s(ex, acts.k)); err != .None { return err }
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemv_pipeline(ex, v_kernel), &layer.ds_v_g,
				s(ex, layer.attn_v), s(ex, acts.h), s(ex, acts.v)); err != .None { return err }
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemm_pipeline(ex, v_kernel), &layer.ds_v_m,
				s(ex, layer.attn_v), s(ex, acts.h), s(ex, acts.v)); err != .None { return err }
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemv_pipeline(ex, g_kernel), &layer.ds_gate_g,
				s(ex, layer.attn_gate), s(ex, acts.h), s(ex, acts.attn_gate)); err != .None { return err }
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemm_pipeline(ex, g_kernel), &layer.ds_gate_m,
				s(ex, layer.attn_gate), s(ex, acts.h), s(ex, acts.attn_gate)); err != .None { return err }

			// The KV sets are allocated here and written by the same procedure that
			// rewrites them when the KV cache grows.
			lfm3_vk_alloc_set(ex, &pipes.qk_norm_rope, &layer.ds_qk_norm) or_return
			lfm3_vk_alloc_set(ex, &pipes.attn, &layer.ds_attn) or_return
			if lfm3_vk_attn_split_layer(ex, layer) {
				lfm3_vk_alloc_set(ex, &pipes.attn_split, &layer.ds_attn_split) or_return
				lfm3_vk_alloc_set(ex, &pipes.attn_merge, &layer.ds_attn_merge) or_return
			}
			if pipes.attn_prefill.pipeline != 0 {
				lfm3_vk_alloc_set(ex, &pipes.attn_prefill, &layer.ds_attn_prefill) or_return
			}
			if pipes.attn_prefill_scope.pipeline != 0 && layer.kind == .Full_Attn {
				lfm3_vk_alloc_set(ex, &pipes.attn_prefill_scope, &layer.ds_attn_scope) or_return
			}
			lfm3_vk_write_kv_sets(ex, layer) or_return
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemv_pipeline(ex, o_kernel), &layer.ds_attn_out_g,
				s(ex, layer.attn_output), s(ex, acts.attn_out), s(ex, acts.m)); err != .None { return err }
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemm_pipeline(ex, o_kernel), &layer.ds_attn_out_m,
				s(ex, layer.attn_output), s(ex, acts.attn_out), s(ex, acts.m)); err != .None { return err }
		}

		// FFN: gate and up are independent, SwiGLU then folds them, down closes.
		gate_kernel, gate_ok := lfm3_vk_kernel(layer.ffn_gate.dtype)
		up_kernel, up_ok := lfm3_vk_kernel(layer.ffn_up.dtype)
		down_kernel, down_ok := lfm3_vk_kernel(layer.ffn_down.dtype)
		if !gate_ok || !up_ok || !down_ok {
			return .Weights_Load
		}
		if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemv_pipeline(ex, gate_kernel), &layer.ds_ffn_gate_g,
			s(ex, layer.ffn_gate), s(ex, acts.h2), s(ex, acts.gate)); err != .None { return err }
		if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemm_pipeline(ex, gate_kernel), &layer.ds_ffn_gate_m,
			s(ex, layer.ffn_gate), s(ex, acts.h2), s(ex, acts.gate)); err != .None { return err }
		if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemv_pipeline(ex, up_kernel), &layer.ds_ffn_up_g,
			s(ex, layer.ffn_up), s(ex, acts.h2), s(ex, acts.up)); err != .None { return err }
		if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemm_pipeline(ex, up_kernel), &layer.ds_ffn_up_m,
			s(ex, layer.ffn_up), s(ex, acts.h2), s(ex, acts.up)); err != .None { return err }
		if err := lfm3_vk_make_set_into(
			ex,
			&pipes.swiglu,
			&layer.ds_swiglu,
			s(ex, acts.gate),
			s(ex, acts.up),
			s(ex, acts.buf),
		); err != .None {
			return err
		}
		if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemv_pipeline(ex, down_kernel), &layer.ds_ffn_down_g,
			s(ex, layer.ffn_down), s(ex, acts.buf), s(ex, acts.m2)); err != .None { return err }
		if lfm3_vk_kernel_has_split(down_kernel) {
			if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemv_split_pipeline(ex, down_kernel), &layer.ds_ffn_down_s,
				s(ex, layer.ffn_down), s(ex, acts.buf), s(ex, acts.m2)); err != .None { return err }
		}
		if err := lfm3_vk_make_set_into(ex, lfm3_vk_gemm_pipeline(ex, down_kernel), &layer.ds_ffn_down_m,
			s(ex, layer.ffn_down), s(ex, acts.buf), s(ex, acts.m2)); err != .None { return err }

		// One dispatch replaces gate and up GEMVs plus SwiGLU when both
		// projections are Q4_K; the decode path takes it and needs no `gate`/`up`
		// scratch buffers.
		if layer.has_fused_gate_up {
			if err := lfm3_vk_make_set_into(
				ex,
				&pipes.gate_up,
				&layer.ds_gate_up,
				s(ex, layer.ffn_gate),
				s(ex, acts.h2),
				s(ex, acts.buf),
				s(ex, layer.ffn_up),
			); err != .None {
				return err
			}
		}
		if layer.ffn_gate.dtype == layer.ffn_up.dtype &&
		   layer.ffn_gate.rows == layer.ffn_up.rows &&
		   layer.ffn_gate.cols == layer.ffn_up.cols &&
		   layer.ffn_gate.cols % 256 == 0 {
			gate_up_pipe := pipes.gemm_gate_up[gate_kernel].pipeline != 0 ? &pipes.gemm_gate_up[gate_kernel] : (
				pipes.gemm16_gate_up[gate_kernel].pipeline != 0 ? &pipes.gemm16_gate_up[gate_kernel] : &pipes.gemm8_gate_up[gate_kernel]
			)
			if gate_up_pipe.pipeline != 0 {
				if err := lfm3_vk_make_set_into(
					ex,
					gate_up_pipe,
					&layer.ds_gemm_gate_up,
					s(ex, layer.ffn_gate),
					s(ex, layer.ffn_up),
					s(ex, acts.h2),
					s(ex, acts.buf),
				); err != .None {
					return err
				}
			}
		}

		// tail: m2 = rms_norm(m2, post_ffw) when present; x = m2 + x_sum;
		//       h = rms_norm(x, next layer's attn_norm) when a next layer exists.
		tail_post := layer.has_post_ffw_norm ? layer.post_ffw_norm : layer.ffn_norm
		has_next := layer_index + 1 < cfg.block_count
		next_norm := has_next ? ex.layers[layer_index + 1].attn_norm : layer.attn_norm
		if err := lfm3_vk_make_set_into(
			ex,
			&pipes.res_norm,
			&layer.ds_res_tail,
			s(ex, acts.m2),
			s(ex, x_sum),
			s(ex, tail_post),
			s(ex, next_norm),
			s(ex, x_in),
			s(ex, acts.h),
		); err != .None {
			return err
		}
	}
	// The last layer leaves the hidden state in `x_a` with no post-FFN add
	// ordering surprises.
	ex.final_x = x_in

	// Final norm reads only the last token row: the descriptor offset is rebuilt
	// whenever the batch size changes.
	final_parts := []Gpu_Slice {
		{buffer = &ex.act_buffer, offset = ex.final_x.offset, size = u64(emb) * 4},
		{buffer = &ex.act_buffer, offset = ex.final_x.offset, size = u64(emb) * 4},
		s(ex, ex.output_norm),
		s(ex, acts.lm_in),
	}
	if err := lfm3_vk_make_set_into(ex, &pipes.rms_norm, &ex.ds_final_norm, ..final_parts); err != .None {
		return err
	}
	ex.lm_row_offset = 0

	lm_kernel, lm_ok := lfm3_vk_kernel(ex.output.dtype)
	if !lm_ok {
		return .Weights_Load
	}
	if err := lfm3_vk_make_set_into(
		ex,
		lfm3_vk_gemv_pipeline(ex, lm_kernel),
		&ex.ds_lm_head,
		s(ex, ex.output),
		s(ex, acts.lm_in),
		lfm3_vk_host_slice(&ex.logits_buffer),
	); err != .None {
		return err
	}

	// Argmax over the logits the LM head just wrote.
	if err := lfm3_vk_make_set_into(
		ex,
		&pipes.argmax,
		&ex.ds_argmax,
		lfm3_vk_host_slice(&ex.logits_buffer),
		lfm3_vk_host_slice(&ex.argmax_partials),
	); err != .None {
		return err
	}
	return lfm3_vk_build_score(ex)
}

// lfm3_vk_build_score creates the all-rows scorer's buffers and its two
// descriptor sets: one row-strided final norm over the batch, then the tiled GEMM
// through the LM head, then one staging copy. It is what a perplexity loop
// needs and the single-row `ds_final_norm` path deliberately skips, so it is only
// built when `options.score_batch` asked for it.
@(private)
lfm3_vk_build_score :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	if ex.score_batch <= 0 {
		return .None
	}
	cfg := &ex.cfg
	emb := cfg.embedding_length
	logits_bytes := u64(ex.score_batch) * u64(cfg.vocab_size) * u64(size_of(f32))
	logits, logits_err := vk.create_buffer(&ex.ctx, logits_bytes, .Device_Local)
	if logits_err != .None {
		return .Buffer_Failed
	}
	ex.score_logits = logits
	staging, staging_err := vk.create_buffer(&ex.ctx, logits_bytes, .Readback)
	if staging_err != .None {
		return .Buffer_Failed
	}
	ex.score_staging = staging

	rows_bytes := u64(ex.score_batch) * u64(emb) * u64(size_of(f32))
	norm_parts := []Gpu_Slice {
		{buffer = &ex.act_buffer, offset = ex.final_x.offset, size = rows_bytes},
		{buffer = &ex.act_buffer, offset = ex.final_x.offset, size = rows_bytes},
		lfm3_vk_gpu_slice(ex, ex.output_norm),
		{buffer = &ex.act_buffer, offset = ex.score_rows.offset, size = rows_bytes},
	}
	if err := lfm3_vk_make_set_into(
		ex,
		&ex.pipes.rms_norm,
		&ex.ds_score_norm,
		..norm_parts,
	); err != .None {
		return err
	}
	if !cfg.causal {
		// Decision readouts are gathered into `h` before the final norm.
		gathered := []Gpu_Slice {
			{buffer = &ex.act_buffer, offset = ex.acts.h.offset, size = rows_bytes},
			{buffer = &ex.act_buffer, offset = ex.acts.h.offset, size = rows_bytes},
			lfm3_vk_gpu_slice(ex, ex.output_norm),
			{buffer = &ex.act_buffer, offset = ex.score_rows.offset, size = rows_bytes},
		}
		lfm3_vk_make_set_into(ex, &ex.pipes.rms_norm, &ex.ds_decision_norm, ..gathered) or_return
	}
	kernel, supported := lfm3_vk_kernel(ex.output.dtype)
	if !supported {
		return .Weights_Load
	}
	return lfm3_vk_make_set_into(
		ex,
		lfm3_vk_gemm_pipeline(ex, kernel),
		&ex.ds_score_head,
		lfm3_vk_gpu_slice(ex, ex.output),
		lfm3_vk_gpu_slice(ex, ex.score_rows),
		lfm3_vk_host_slice(&ex.score_logits),
	)
}

// lfm3_vk_bind_final_row points the final norm at the last token row of the
// current batch. It only touches a descriptor when the row changes, so decode
// never updates a descriptor.
@(private)
lfm3_vk_bind_final_row :: proc(ex: ^LFM3_Vk_Executor, row: int) {
	offset := u64(row) * u64(ex.cfg.embedding_length) * u64(size_of(f32))
	if offset == ex.lm_row_offset {
		return
	}
	ex.lm_row_offset = offset
	// A descriptor update invalidates any recorded command buffer that binds the
	// set, so drop the pre-recorded step; it is re-recorded inline.
	ex.recorded_slot = -1
	parts := []Gpu_Slice {
		{buffer = &ex.act_buffer, offset = ex.final_x.offset + offset, size = u64(ex.cfg.embedding_length) * 4},
		{buffer = &ex.act_buffer, offset = ex.final_x.offset + offset, size = u64(ex.cfg.embedding_length) * 4},
		lfm3_vk_gpu_slice(ex, ex.output_norm),
		lfm3_vk_gpu_slice(ex, ex.acts.lm_in),
	}
	lfm3_vk_write_set(ex, ex.ds_final_norm, parts)
}

// ---------------------------------------------------------------------------
// Profiling
// ---------------------------------------------------------------------------

@(private)
lfm3_vk_profile_init :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	if !ex.ctx.caps.timestamp_supported {
		ex.profile.enabled = false
		return .None
	}
	queries, query_err := vk.create_timestamp_queries(&ex.ctx, LFM3_VK_PROFILE_MAX_OPS * 2)
	if query_err != .None {
		// Timing is a diagnostic, never a correctness requirement.
		ex.profile.enabled = false
		return .None
	}
	ex.profile.queries = queries
	ex.profile.enabled = true
	return .None
}

@(private)
lfm3_vk_profile_begin :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command, op: LFM3_Vk_Op) {
	profile := &ex.profile
	if !profile.enabled || profile.open || profile.slots_used >= LFM3_VK_PROFILE_MAX_OPS {
		return
	}
	profile.op_slots[profile.slots_used] = op
	profile.open_index = profile.slots_used * 2
	profile.slots_used += 1
	profile.open = true
	vk.cmd_write_timestamp(command, &profile.queries, profile.open_index)
}

@(private)
lfm3_vk_profile_end :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command) {
	profile := &ex.profile
	if !profile.enabled || !profile.open {
		return
	}
	vk.cmd_write_timestamp(command, &profile.queries, profile.open_index + 1)
	profile.open = false
}

@(private)
lfm3_vk_profile_collect :: proc(ex: ^LFM3_Vk_Executor) {
	profile := &ex.profile
	if !profile.enabled || profile.slots_used == 0 {
		return
	}
	count := profile.slots_used * 2
	result := vulkan.GetQueryPoolResults(
		ex.ctx.device,
		profile.queries.pool,
		0,
		count,
		int(count) * size_of(u64),
		&profile.scratch[0],
		vulkan.DeviceSize(size_of(u64)),
		{._64},
	)
	if result != .SUCCESS {
		profile.slots_used = 0
		profile.open = false
		return
	}
	period := f64(ex.ctx.timestamp_period_ns)
	for index in 0 ..< profile.slots_used {
		begin_ticks := profile.scratch[index * 2]
		end_ticks := profile.scratch[index * 2 + 1]
		op := profile.op_slots[index]
		profile.calls[op] += 1
		if end_ticks > begin_ticks {
			profile.ns[op] += u64(f64(end_ticks - begin_ticks) * period)
		}
	}
	profile.forwards += 1
	profile.slots_used = 0
	profile.open = false
}

// lfm3_vk_profile_enable turns the timestamp pass on or off. Timing must be off
// while throughput is measured: each timestamp drains the pipeline.
lfm3_vk_profile_enable :: proc(ex: ^LFM3_Vk_Executor, enabled: bool) {
	if ex == nil || ex.profile.queries.pool == 0 {
		return
	}
	ex.profile.enabled = enabled
	ex.profile.open = false
	ex.profile.slots_used = 0
}

// lfm3_vk_profile_reset clears the accumulated timings.
lfm3_vk_profile_reset :: proc(ex: ^LFM3_Vk_Executor) {
	if ex == nil {
		return
	}
	profile := &ex.profile
	profile.ns = {}
	profile.calls = {}
	profile.forwards = 0
	profile.slots_used = 0
	profile.open = false
}

// ---------------------------------------------------------------------------
// Submission
// ---------------------------------------------------------------------------

// lfm3_vk_create_command allocates the executor's single reusable command buffer
// and the fence that guards it. Both live for the whole executor lifetime, so a
// token submission never allocates or destroys a Vulkan object.
@(private)
lfm3_vk_create_command :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	allocate_info := vulkan.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = ex.ctx.command_pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	ex.recorded_slot = -1
	ex.recorded_pos = 0
	ex.recording_slot = -1
	for slot in 0 ..< 2 {
		result := vulkan.AllocateCommandBuffers(
			ex.ctx.device,
			&allocate_info,
			&ex.command_buffers[slot],
		)
		ex.ctx.last_result = result
		if result != .SUCCESS {
			return .Submit_Failed
		}
		fence_info := vulkan.FenceCreateInfo {
			sType = .FENCE_CREATE_INFO,
		}
		result = vulkan.CreateFence(ex.ctx.device, &fence_info, nil, &ex.fences[slot])
		ex.ctx.last_result = result
		if result != .SUCCESS {
			return .Submit_Failed
		}
	}
	for &buffer in ex.pass_buffers {
		result := vulkan.AllocateCommandBuffers(ex.ctx.device, &allocate_info, &buffer)
		ex.ctx.last_result = result
		if result != .SUCCESS {
			return .Submit_Failed
		}
	}
	fence_info := vulkan.FenceCreateInfo {
		sType = .FENCE_CREATE_INFO,
	}
	result := vulkan.CreateFence(ex.ctx.device, &fence_info, nil, &ex.pass_fence)
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	return .None
}

// lfm3_vk_cmd_begin starts recording one submission slot.
//
// A fresh recording discards any unused predicted step, regardless of which
// slot the caller is about to use.
@(private)
lfm3_vk_cmd_begin :: proc(
	ex: ^LFM3_Vk_Executor,
	slot := -1,
	phase: vk.Submission_Phase = .Dense,
	layer: Maybe(int) = nil,
) -> (command: vk.Command, err: LFM3_Vk_Error) {
	if ex.submission_failed {
		return {}, .Submit_Failed
	}
	use_slot := slot >= 0 ? slot : ex.active_slot
	lfm3_vk_discard_recording(ex) or_return
	// No ONE_TIME_SUBMIT: the buffer is re-recorded for every token, so telling
	// the driver it is a one-shot makes it drop the state it could have reused.
	begin_info := vulkan.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
	}
	result := vulkan.BeginCommandBuffer(ex.command_buffers[use_slot], &begin_info)
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Submit_Failed
	}
	ex.recording_slot = use_slot
	vk.submission_sample_begin(&ex.ctx, ex.command_buffers[use_slot], phase, layer)
	vk.metrics_cmd_begin(&ex.ctx, ex.command_buffers[use_slot], phase = phase)
	return vk.Command{ctx = &ex.ctx, buffer = ex.command_buffers[use_slot], active = true}, .None
}

// lfm3_vk_pass_cmd_begin starts recording slice `index` of a decision pass
// into its persistent command buffer.
@(private)
lfm3_vk_pass_cmd_begin :: proc(ex: ^LFM3_Vk_Executor, index: int, layer: Maybe(int) = nil) -> (command: vk.Command, err: LFM3_Vk_Error) {
	if ex.submission_failed || index < 0 || index >= len(ex.pass_buffers) {
		return {}, .Submit_Failed
	}
	buffer := ex.pass_buffers[index]
	result := vulkan.ResetCommandBuffer(buffer, {})
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Submit_Failed
	}
	begin_info := vulkan.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
	}
	result = vulkan.BeginCommandBuffer(buffer, &begin_info)
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Submit_Failed
	}
	vk.submission_sample_begin(&ex.ctx, buffer, .Split, layer)
	vk.metrics_cmd_begin(&ex.ctx, buffer, phase = .Split)
	return vk.Command{ctx = &ex.ctx, buffer = buffer, active = true}, .None
}

// lfm3_vk_pass_cmd_end ends one recorded decision-pass slice.
@(private)
lfm3_vk_pass_cmd_end :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command) -> LFM3_Vk_Error {
	vk.submission_sample_end(&ex.ctx, command.buffer)
	vk.metrics_cmd_end(&ex.ctx, command.buffer)
	result := vulkan.EndCommandBuffer(command.buffer)
	command.active = false
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	return .None
}

// lfm3_vk_discard_recording resets a command buffer that was left recording, a
// prediction the caller never used, and drops the prediction.
@(private)
lfm3_vk_discard_recording :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	ex.recorded_slot = -1
	if ex.recording_slot < 0 {
		return .None
	}
	abandoned := ex.command_buffers[ex.recording_slot]
	result := vulkan.ResetCommandBuffer(abandoned, {})
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	vk.metrics_cmd_discard(&ex.ctx, abandoned)
	ex.recording_slot = -1
	return .None
}

// lfm3_vk_submit_async ends one submission slot and queues it behind its fence.
@(private)
lfm3_vk_submit_async :: proc(ex: ^LFM3_Vk_Executor, slot: int) -> LFM3_Vk_Error {
	vk.submission_sample_end(&ex.ctx, ex.command_buffers[slot])
	vk.metrics_cmd_end(&ex.ctx, ex.command_buffers[slot])
	result := vulkan.EndCommandBuffer(ex.command_buffers[slot])
	if ex.recording_slot == slot {
		ex.recording_slot = -1
	}
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	submitted := ex.command_buffers[slot]
	submit_info := vulkan.SubmitInfo {
		sType              = .SUBMIT_INFO,
		commandBufferCount = 1,
		pCommandBuffers    = &submitted,
	}
	submit_start := time.tick_now()
	result = vk.queue_submit(&ex.ctx, ex.ctx.queue, &submit_info, ex.fences[slot])
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	ex.profile.queue_ns = u64(time.duration_nanoseconds(time.tick_since(submit_start)))
	return .None
}

// lfm3_vk_wait blocks until a submission slot's fence signals.
@(private)
lfm3_vk_wait :: proc(
	ex: ^LFM3_Vk_Executor,
	slot: int,
	layer: Maybe(int) = nil,
	sample: ^vk.Submission_Sample = nil,
	label: string = "",
) -> LFM3_Vk_Error {
	submission_label := label != "" ? label : (sample != nil ? "LFM3 prefill" : "LFM3 decode")
	if err := vk.wait_for_submission(&ex.ctx, &ex.fences[slot], submission_label, layer, sample); err != .None {
		ex.submission_failed = true
		return .Submit_Failed
	}
	vk.metrics_cmd_retire(&ex.ctx, ex.command_buffers[slot])
	result := vulkan.ResetFences(ex.ctx.device, 1, &ex.fences[slot])
	ex.ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	return .None
}

// lfm3_vk_submit ends the active slot, submits it and waits on its fence.
@(private)
lfm3_vk_submit :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	lfm3_vk_submit_async(ex, ex.active_slot) or_return
	return lfm3_vk_wait(ex, ex.active_slot)
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

// lfm3_vk_dispatch_norm issues the plain RMSNorm, which only the graph's entry
// (the embedding output) and its exit (the last token row) still need; every
// layer boundary runs the fused residual/norm stage instead.
@(private)
lfm3_vk_dispatch_norm :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	rows: int,
) {
	// The norm kernels read a row as 16-byte vectors.
	ensure(ex.cfg.embedding_length % 4 == 0, "norm row width must be a multiple of four")
	params := Lfm3_Vk_Rms_Params {
		n   = u32(ex.cfg.embedding_length),
		eps = ex.cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.rms_norm)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, &ex.pipes.rms_norm, &params, size_of(params))
	vk.cmd_dispatch(command, u32(rows))
}

@(private)
lfm3_vk_dispatch_swiglu :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	count: int,
) {
	params := Lfm3_Vk_Count_Params{count = u32(count)}
	vk.cmd_bind_pipeline(command, &ex.pipes.swiglu)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, &ex.pipes.swiglu, &params, size_of(params))
	vk.cmd_dispatch(command, u32((count + 63) / 64))
}

@(private)
lfm3_vk_dispatch_conv :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	tokens: int,
) {
	params := Lfm3_Vk_Conv_Params {
		n_tokens = u32(tokens),
		d_inner  = u32(ex.cfg.embedding_length),
		l_cache  = u32(ex.cfg.shortconv_l_cache),
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.shortconv)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, &ex.pipes.shortconv, &params, size_of(params))
	vk.cmd_dispatch(command, u32((ex.cfg.embedding_length + 63) / 64))
}

// lfm3_vk_dispatch_matmul issues one weight-matrix multiply: the GEMV kernel for
// a single token, the tiled GEMM kernel for a batch.
//
// `gemv_split_set` is the optional K-split descriptor set of the same matrix; when
// it is present and the shape is short enough to leave the device under-filled,
// the decode path takes the four-wave K-split kernel instead.
//
// `split_room` above 1 lets a small batch split its columns over that many copies
// of the output (see `vk.gemm_small_plan`). The caller must then end the group
// with `lfm3_vk_matmul_barrier` in place of a plain barrier.
@(private)
lfm3_vk_dispatch_matmul :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	gemv_set, gemm_set: vulkan.DescriptorSet,
	weight: Gpu_Tensor,
	tokens: int,
	gemv_split_set: vulkan.DescriptorSet = 0,
	split_room := 1,
) {
	kernel, supported := lfm3_vk_kernel(weight.dtype)
	ensure(supported, "weight dtype has no LFM3 kernel")
	if tokens == 1 {
		if gemv_split_set != 0 && lfm3_vk_gemv_wants_split(weight.rows, weight.cols) {
			pipeline := lfm3_vk_gemv_split_pipeline(ex, kernel)
			params, groups := lfm3_vk_gemv_split_plan(weight.rows, weight.cols)
			vk.cmd_bind_pipeline(command, pipeline)
			lfm3_vk_bind_set(command, gemv_split_set)
			vk.cmd_push_constants(command, pipeline, &params, size_of(params))
			lfm3_vk_dispatch_gemv(ex, command, groups, weight.bytes)
			return
		}
		pipeline := lfm3_vk_gemv_pipeline(ex, kernel)
		params, groups := lfm3_vk_dense_plan(weight, ex.ctx.caps.subgroup_size)
		vk.cmd_bind_pipeline(command, pipeline)
		lfm3_vk_bind_set(command, gemv_set)
		vk.cmd_push_constants(command, pipeline, &params, size_of(params))
		lfm3_vk_dispatch_gemv(ex, command, groups, weight.bytes)
		return
	}
	pipeline := lfm3_vk_gemm_pipeline(ex, kernel)
	params := vk.Gemm_Params {
		rows = u32(weight.rows),
		cols = u32(weight.cols),
		tokens = u32(tokens),
	}
	groups_x, groups_y := lfm3_vk_gemm_groups(weight.rows, tokens)
	splits := u32(1)
	small := tokens <= 8 ? &ex.pipes.gemm8[kernel] : &ex.pipes.gemm16[kernel]
	if weight.cols % 256 == 0 && tokens <= vk.GEMM_SMALL_MAX_TOKENS && small.pipeline != 0 {
		pipeline = small
		groups_x, groups_y, splits = vk.gemm_small_plan(weight.rows, weight.cols, tokens, false, split_room)
	} else if ex.decision_pass && ex.pipes.gemm64[kernel].pipeline != 0 &&
	          u64(groups_x) * u64(groups_y) < LFM3_VK_GEMM_SMALL_MAX_GROUPS {
		pipeline = &ex.pipes.gemm64[kernel]
		groups_x = u32((weight.rows + LFM3_VK_GEMM_SMALL_ROWS - 1) / LFM3_VK_GEMM_SMALL_ROWS)
	}
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, gemm_set)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, groups_x, groups_y, splits, read_bytes = u64(groups_y) * weight.bytes)
	if splits > 1 {
		ensure(ex.gemm_merge_count < len(ex.gemm_merges), "too many K-split matmuls before a barrier")
		params.row_id_base = splits
		ex.gemm_merges[ex.gemm_merge_count] = {gemm_set, params}
		ex.gemm_merge_count += 1
	}
}

// Lfm3_Vk_Gemm_Merge is a K-split GEMM whose partial outputs still need adding.
Lfm3_Vk_Gemm_Merge :: struct {
	set:    vulkan.DescriptorSet,
	params: vk.Gemm_Params,
}

// lfm3_vk_matmul_barrier ends a group of matmuls: a compute barrier, plus the
// merges of the K-split ones and a second barrier when there are any.
@(private)
lfm3_vk_matmul_barrier :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command) {
	vk.cmd_barrier_compute(command)
	if ex.gemm_merge_count == 0 {
		return
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.gemm_merge)
	for &merge in ex.gemm_merges[:ex.gemm_merge_count] {
		lfm3_vk_bind_set(command, merge.set)
		vk.cmd_push_constants(command, &ex.pipes.gemm_merge, &merge.params, size_of(merge.params))
		count := merge.params.rows * merge.params.tokens
		vk.cmd_dispatch(command, (count + vk.GEMM_MERGE_VALUES - 1) / vk.GEMM_MERGE_VALUES)
	}
	ex.gemm_merge_count = 0
	vk.cmd_barrier_compute(command)
}

// lfm3_vk_small_m_prefers_gemm reports whether 2..8 rows of `weight` run on the
// small-M GEMM instead of the fixed-width GEMV: true for formats without an
// LDS-staged GEMV-M, whose fixed-width kernel decodes the weights once per row.
// Q4_0 at M=5 on an RX 580: 50 ms per LFM3 verify with GEMV-M, 15 ms with GEMM.
@(private)
lfm3_vk_small_m_prefers_gemm :: proc(ex: ^LFM3_Vk_Executor, weight: Gpu_Tensor) -> bool {
	return weight.cols % 256 == 0 && ex.pipes.gemm8[weight.dtype].pipeline != 0 && VK_GEMV_M_LDS[weight.dtype][0] == ""
}

// lfm3_vk_dispatch_gemm_gate_up issues the fused gate/up + SwiGLU GEMM
// directly into `acts.buf` for batches of 2 or more tokens when compatible.
@(private)
lfm3_vk_dispatch_gemm_gate_up :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer: ^LFM3_Vk_Layer,
	tokens: int,
) -> bool {
	if tokens < 2 || layer.ds_gemm_gate_up == 0 ||
	   layer.ffn_gate.dtype != layer.ffn_up.dtype ||
	   layer.ffn_gate.rows != layer.ffn_up.rows ||
	   layer.ffn_gate.cols != layer.ffn_up.cols ||
	   layer.ffn_gate.cols % 256 != 0 {
		return false
	}
	kernel, supported := lfm3_vk_kernel(layer.ffn_gate.dtype)
	if !supported {
		return false
	}
	pipeline: ^vk.Compute_Pipeline
	groups_x: u32
	groups_y: u32
	if tokens <= vk.GEMM_SMALL_MAX_TOKENS {
		pipeline = tokens <= 8 ? &ex.pipes.gemm8_gate_up[kernel] : &ex.pipes.gemm16_gate_up[kernel]
		groups_x, groups_y, _ = vk.gemm_small_plan(layer.ffn_gate.rows, layer.ffn_gate.cols, tokens, true)
	} else {
		pipeline = &ex.pipes.gemm_gate_up[kernel]
		groups_x = u32((layer.ffn_gate.rows + LFM3_VK_GEMM_SMALL_ROWS - 1) / LFM3_VK_GEMM_SMALL_ROWS)
		groups_y = u32((tokens + LFM3_VK_GEMM_TILE - 1) / LFM3_VK_GEMM_TILE)
	}
	if pipeline.pipeline == 0 {
		return false
	}
	params := vk.Gemm_Params {
		rows   = u32(layer.ffn_gate.rows),
		cols   = u32(layer.ffn_gate.cols),
		tokens = u32(tokens),
	}
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, layer.ds_gemm_gate_up)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, groups_x, groups_y, read_bytes = u64(groups_y) * (layer.ffn_gate.bytes + layer.ffn_up.bytes))
	return true
}

// lfm3_vk_kv_typed reports whether the KV cache needs the typed attention
// variants: any format other than binary16 for K or V.
@(private)
lfm3_vk_kv_typed :: proc(ex: ^LFM3_Vk_Executor) -> bool {
	return ex.cache_type_k != .F16 || ex.cache_type_v != .F16
}

// lfm3_vk_kv_types_ok reports whether a K cache of `key_type` and a V cache of
// `value_type` can hold the model's heads: block formats need a head size that
// is a multiple of 32.
lfm3_vk_kv_types_ok :: proc(cfg: ^LFM3_Config, key_type, value_type: quant.KV_Cache_Type) -> bool {
	return(
		quant.kv_device_row_bytes(key_type, cfg.key_length) > 0 &&
		quant.kv_device_row_bytes(value_type, cfg.value_length) > 0 \
	)
}

// lfm3_vk_kv_cache_bytes is the size of `rows` rows of `dim` values of a K or V
// cache in `dtype`, in the word-aligned device layout (quant.kv_device_row_bytes).
@(private)
lfm3_vk_kv_cache_bytes :: proc(rows, dim: int, dtype: quant.KV_Cache_Type) -> u64 {
	return u64(rows) * u64(quant.kv_device_row_bytes(dtype, dim))
}

// lfm3_vk_kv_tensor_dtype names a KV cache format as a tensor dtype.
@(private)
lfm3_vk_kv_tensor_dtype :: proc(dtype: quant.KV_Cache_Type) -> tensor.DType {
	switch dtype {
	case .Auto, .F16: return .F16
	case .F32:        return .F32
	case .BF16:       return .BF16
	case .Q8_0:       return .Q8_0
	case .Q4_0:       return .Q4_0
	case .Q4_1:       return .Q4_1
	case .Q5_0:       return .Q5_0
	case .Q5_1:       return .Q5_1
	case .IQ4_NL:     return .IQ4_NL
	}
	unreachable()
}

// lfm3_vk_kv_initial_rows is the KV capacity allocated at init: `requested` when
// positive, otherwise LFM3_VK_KV_INITIAL_ROWS or two full prefill batches,
// whichever is larger, never more than `max_seq`. A `max_seq` at or below the
// default allocates exactly `max_seq` rows and never grows.
@(private)
lfm3_vk_kv_initial_rows :: proc(max_seq, max_batch, requested: int) -> int {
	rows := requested > 0 ? requested : max(LFM3_VK_KV_INITIAL_ROWS, 2 * max_batch)
	return clamp(rows, 1, max(max_seq, 1))
}

// lfm3_vk_kv_grow_rows picks the KV capacity that holds `needed` rows. It
// doubles the capacity, so a long generation reallocates O(log n) times, unless
// the doubled cache does not fit in `free_bytes` of VRAM budget; then it takes
// only the rows needed, rounded up to LFM3_VK_KV_GROW_ALIGN_ROWS. The result
// never exceeds `max_seq`.
@(private)
lfm3_vk_kv_grow_rows :: proc(capacity, needed, max_seq: int, row_bytes, free_bytes: u64, budget_known: bool) -> int {
	if needed <= capacity {
		return capacity
	}
	doubled := min(max_seq, max(needed, capacity * 2))
	if budget_known && u64(doubled) * row_bytes > free_bytes {
		align := LFM3_VK_KV_GROW_ALIGN_ROWS
		return min(doubled, (needed + align - 1) / align * align)
	}
	return doubled
}

// lfm3_vk_layer_kv_rows returns the allocated KV row count and ring mask for
// `layer` at full-attention capacity `capacity`. SWA layers use a fixed
// power-of-two ring of at least `sliding_window + max_batch` rows whenever
// that is smaller than `max_seq`, keeping prefill/verify safe from overwrite.
@(private)
lfm3_vk_layer_kv_rows :: proc(ex: ^LFM3_Vk_Executor, layer: ^LFM3_Vk_Layer, capacity: int) -> (rows: int, ring_mask: u32) {
	cfg := &ex.cfg
	if layer.kind == .SWA_Attn && cfg.sliding_window > 0 && cfg.sliding_window < ex.max_seq - ex.max_batch {
		ring := min(ex.max_seq, math.next_power_of_two(cfg.sliding_window + ex.max_batch))
		if ring < ex.max_seq {
			return ring, u32(ring - 1)
		}
	}
	return capacity, 0
}

// lfm3_vk_kv_tensors lays out one attention layer's K and V caches for
// `capacity` rows at `cursor` in the KV arena and advances the cursor.
@(private)
lfm3_vk_kv_tensors :: proc(ex: ^LFM3_Vk_Executor, layer: ^LFM3_Vk_Layer, cursor: ^u64, capacity: int) -> (k, v: Gpu_Tensor) {
	rows, ring_mask := lfm3_vk_layer_kv_rows(ex, layer, capacity)
	layer.kv_ring_mask = ring_mask
	k_dim := layer.n_head_kv * ex.cfg.key_length
	v_dim := layer.n_head_kv * ex.cfg.value_length
	k_bytes := lfm3_vk_kv_cache_bytes(rows, k_dim, ex.cache_type_k)
	v_bytes := lfm3_vk_kv_cache_bytes(rows, v_dim, ex.cache_type_v)
	cursor^ = lfm3_vk_align_up(cursor^, 256)
	k = Gpu_Tensor{offset = cursor^, bytes = k_bytes, rows = rows, cols = k_dim, dtype = lfm3_vk_kv_tensor_dtype(ex.cache_type_k), space = .State}
	cursor^ += k_bytes
	cursor^ = lfm3_vk_align_up(cursor^, 256)
	v = Gpu_Tensor{offset = cursor^, bytes = v_bytes, rows = rows, cols = v_dim, dtype = lfm3_vk_kv_tensor_dtype(ex.cache_type_v), space = .State}
	cursor^ += v_bytes
	return
}

// lfm3_vk_kv_row_bytes is the per-row KV cache footprint across growing layers.
@(private)
lfm3_vk_kv_row_bytes :: proc(ex: ^LFM3_Vk_Executor) -> u64 {
	total := u64(0)
	for &layer in ex.layers {
		if layer.kind != .Full_Attn && layer.kind != .SWA_Attn {
			continue
		}
		_, ring_mask := lfm3_vk_layer_kv_rows(ex, &layer, ex.kv_capacity)
		if ring_mask != 0 {
			continue
		}
		total += lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * ex.cfg.key_length, ex.cache_type_k)
		total += lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * ex.cfg.value_length, ex.cache_type_v)
	}
	return total
}

// lfm3_vk_kv_arena_bytes is the KV arena size for `capacity` rows per layer.
@(private)
lfm3_vk_kv_arena_bytes :: proc(ex: ^LFM3_Vk_Executor, capacity: int) -> u64 {
	cursor := u64(0)
	for &layer in ex.layers {
		if layer.kind == .Full_Attn || layer.kind == .SWA_Attn {
			_, _ = lfm3_vk_kv_tensors(ex, &layer, &cursor, capacity)
		}
	}
	return lfm3_vk_align_up(cursor, 16)
}

// lfm3_vk_vram_free reports the device-local VRAM budget still free, when the
// driver reports it through VK_EXT_memory_budget.
@(private)
lfm3_vk_vram_free :: proc(ex: ^LFM3_Vk_Executor) -> (free: u64, known: bool) {
	if !ex.ctx.caps.memory_budget_supported {
		return 0, false
	}
	budget := vk.query_memory_budget(&ex.ctx)
	if budget.device_local_budget_bytes == 0 {
		return 0, false
	}
	if budget.device_local_budget_bytes > budget.device_local_usage_bytes {
		free = budget.device_local_budget_bytes - budget.device_local_usage_bytes
	}
	return free, true
}

// lfm3_vk_kv_budget_warn tells the user when a KV cache allocation of `bytes`
// does not fit in the free VRAM budget. The driver then places it, or evicts
// other memory, in system memory (GTT) behind PCIe, and decode slows by several
// times without any error; the warning keeps that from being silent.
@(private)
lfm3_vk_kv_budget_warn :: proc(ex: ^LFM3_Vk_Executor, bytes: u64, rows: int) {
	free, known := lfm3_vk_vram_free(ex)
	if !known || bytes <= free {
		return
	}
	mib :: 1024.0 * 1024.0
	fmt.eprintfln(
		"ternshift: warning: the KV cache for %d tokens needs %.0f MiB but only %.0f MiB of VRAM budget is free; " +
		"it may spill to system memory and slow decode. Use a smaller --ctx (now %d) or free VRAM.",
		rows,
		f64(bytes) / mib,
		f64(free) / mib,
		ex.max_seq,
	)
}

// lfm3_vk_ensure_kv_capacity grows the KV cache so it holds `needed` rows.
//
// The new arena is allocated and cleared first, every layer's cached rows are
// copied into it on the GPU, and only then is the old arena released, so a
// failed growth leaves the executor and its cached prefix untouched. The
// attention descriptor sets are rewritten in place and any pre-recorded step,
// which binds the old buffer, is dropped. No GPU work is in flight between
// forwards, so the old buffer is idle when it is copied and destroyed.
@(private)
lfm3_vk_ensure_kv_capacity :: proc(ex: ^LFM3_Vk_Executor, needed: int) -> LFM3_Vk_Error {
	if needed <= ex.kv_capacity || ex.state_bytes == 0 {
		return .None
	}
	if needed > ex.max_seq {
		return .Sequence_Too_Long
	}
	// Bytes per row across growing attention layers, for the budget heuristic.
	row_bytes := lfm3_vk_kv_row_bytes(ex)
	free, known := lfm3_vk_vram_free(ex)
	capacity := lfm3_vk_kv_grow_rows(ex.kv_capacity, needed, ex.max_seq, row_bytes, free, known)
	bytes := lfm3_vk_kv_arena_bytes(ex, capacity)
	if remaining := vk.vram_remaining(vk.vram_usage()); bytes > remaining {
		capacity = needed
		bytes = lfm3_vk_kv_arena_bytes(ex, capacity)
		if bytes > remaining {
			return .Buffer_Failed
		}
	}
	lfm3_vk_kv_budget_warn(ex, bytes, capacity)

	lfm3_vk_discard_recording(ex) or_return
	grown, create_err := vk.create_buffer(&ex.ctx, bytes, .Device_Local)
	if create_err != .None {
		return .Buffer_Failed
	}
	if vk.zero_buffer(&ex.ctx, &grown) != .None {
		vk.destroy_buffer(&ex.ctx, &grown)
		return .Transfer_Failed
	}
	cursor := u64(0)
	for &layer in ex.layers {
		if layer.kind != .Full_Attn && layer.kind != .SWA_Attn {
			continue
		}
		k, v := lfm3_vk_kv_tensors(ex, &layer, &cursor, capacity)
		k_err := vk.copy_buffer(&ex.ctx, &grown, &ex.state_buffer, min(layer.k_cache.bytes, k.bytes), k.offset, layer.k_cache.offset)
		v_err := vk.copy_buffer(&ex.ctx, &grown, &ex.state_buffer, min(layer.v_cache.bytes, v.bytes), v.offset, layer.v_cache.offset)
		if k_err != .None || v_err != .None {
			vk.destroy_buffer(&ex.ctx, &grown)
			return .Transfer_Failed
		}
	}

	vk.destroy_buffer(&ex.ctx, &ex.state_buffer)
	ex.state_buffer = grown
	ex.kv_generation += 1
	ex.state_bytes = bytes
	ex.kv_capacity = capacity
	cursor = 0
	for &layer in ex.layers {
		if layer.kind != .Full_Attn && layer.kind != .SWA_Attn {
			continue
		}
		layer.k_cache, layer.v_cache = lfm3_vk_kv_tensors(ex, &layer, &cursor, capacity)
		lfm3_vk_write_kv_sets(ex, &layer) or_return
	}
	return .None
}

@(private)
lfm3_vk_dispatch_qk_norm :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command, layer: ^LFM3_Vk_Layer, tokens, pos: int) {
	cfg := &ex.cfg
	params := Lfm3_Vk_Qk_Params {
		n_tokens     = u32(tokens),
		n_head       = u32(cfg.head_count),
		n_head_kv    = u32(layer.n_head_kv),
		head_dim     = u32(cfg.key_length),
		n_rot        = u32(cfg.rope_dim),
		pos_base     = u32(pos),
		has_factors  = layer.kind == .Full_Attn && ex.rope_freqs.rows > 0 ? 1 : 0,
		kv_type_k    = u32(ex.cache_type_k),
		kv_type_v    = u32(ex.cache_type_v),
		kv_ring_mask = layer.kv_ring_mask,
		freq_base    = layer.kind == .SWA_Attn ? cfg.rope_freq_base_swa : cfg.rope_freq_base,
		eps          = cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.qk_norm_rope)
	lfm3_vk_bind_set(command, layer.ds_qk_norm)
	vk.cmd_push_constants(command, &ex.pipes.qk_norm_rope, &params, size_of(params))
	vk.cmd_dispatch(command, u32(tokens * (cfg.head_count + layer.n_head_kv)))
}

@(private)
lfm3_vk_dispatch_attn :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer: ^LFM3_Vk_Layer,
	tokens, pos: int,
	fused := false,
) {
	cfg := &ex.cfg
	params := Lfm3_Vk_Attn_Params {
		n_tokens     = u32(tokens),
		n_head       = u32(cfg.head_count),
		n_head_kv    = u32(layer.n_head_kv),
		head_dim     = u32(cfg.key_length),
		start_pos    = u32(pos),
		swa_window   = layer.kind == .SWA_Attn ? u32(cfg.sliding_window) : 0,
		has_gate     = layer.attn_gate.rows > 0 ? 1 : 0,
		kv_type_k    = u32(ex.cache_type_k),
		kv_type_v    = u32(ex.cache_type_v),
		kv_ring_mask = layer.kv_ring_mask,
		scale        = 1.0 / math.sqrt_f32(f32(cfg.key_length)),
		n_rot        = u32(cfg.rope_dim),
		fused        = fused ? 1 : 0,
		has_factors  = layer.kind == .Full_Attn && ex.rope_freqs.rows > 0 ? 1 : 0,
		freq_base    = layer.kind == .SWA_Attn ? cfg.rope_freq_base_swa : cfg.rope_freq_base,
		eps          = cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.attn)
	lfm3_vk_bind_set(command, layer.ds_attn)
	vk.cmd_push_constants(command, &ex.pipes.attn, &params, size_of(params))
	visible := pos + 1
	if params.swa_window > 0 {
		visible = min(visible, int(params.swa_window))
		command.profile_name = "attn_gqa_decode.spv (SWA)"
	}
	kv_bytes := u64(visible) * (layer.k_cache.bytes + layer.v_cache.bytes) / u64(max(layer.k_cache.rows, 1))
	vk.cmd_dispatch(command, u32(tokens * cfg.head_count), read_bytes = kv_bytes)
}

@(private)
lfm3_vk_attn_split_layer :: proc(ex: ^LFM3_Vk_Executor, layer: ^LFM3_Vk_Layer) -> bool {
	return ex.acts.attn_partials.bytes > 0 &&
	       ex.cfg.head_count == 4 * layer.n_head_kv
}

// lfm3_vk_attn_split_shader is the split decode variant for a K cache of
// `key_type` and a V cache of `value_type`: binary16, Q8_0 with no format
// dispatch, or the typed variant for every other pair.
@(private)
lfm3_vk_attn_split_shader :: proc(key_type, value_type: quant.KV_Cache_Type) -> string {
	if key_type == .F16 && value_type == .F16 {
		return "attn_gqa_split.spv"
	}
	if key_type == .Q8_0 && value_type == .Q8_0 {
		return "attn_gqa_split_q8_0.spv"
	}
	return "attn_gqa_split_typed.spv"
}

// lfm3_vk_attn_split_count is the split count of a full-attention layer with
// `n_head_kv` KV heads over `visible` keys. The default of one KV head gives
// the most splits any layer takes, which sizes the partials scratch.
@(private)
lfm3_vk_attn_split_count :: proc(ex: ^LFM3_Vk_Executor, visible: int, n_head_kv := 1) -> int {
	return vk_attn_split_count(&ex.ctx.caps, visible, n_head_kv)
}

@(private)
vk_attn_split_count :: proc(caps: ^vk.Device_Caps, visible, n_head_kv: int) -> int {
	requested := (visible + LFM3_VK_ATTN_SPLIT_TARGET_KEYS - 1) / LFM3_VK_ATTN_SPLIT_TARGET_KEYS
	resident := max(LFM3_VK_ATTN_SPLIT_GROUPS / max(n_head_kv, 1), 1)
	return min(requested, resident, LFM3_VK_ATTN_SPLIT_MAX, int(caps.max_compute_workgroup_count[1]))
}

@(private)
lfm3_vk_dispatch_attn_split :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer: ^LFM3_Vk_Layer,
	pos: int,
	tokens := 1,
	fused := false,
) {
	assert(!fused || tokens == 1, "the fused split partition stores one token's K and V")
	cfg := &ex.cfg
	scratch_splits := ex.acts.attn_partials.rows / (ex.cfg.head_count * tokens)
	visible := pos + tokens
	window := 0
	requested := lfm3_vk_attn_split_count(ex, visible, layer.n_head_kv)
	if layer.kind == .SWA_Attn {
		window = ex.cfg.sliding_window
		if window > 0 {
			visible = min(visible, window)
		}
		requested = min(
			(visible + LFM3_VK_ATTN_SWA_TARGET_KEYS - 1) / LFM3_VK_ATTN_SWA_TARGET_KEYS,
			int(ex.ctx.caps.max_compute_workgroup_count[1]),
		)
	}
	splits := u32(min(scratch_splits, requested))
	params := Lfm3_Vk_Attn_Params {
		n_head_kv    = u32(layer.n_head_kv),
		start_pos    = u32(pos),
		swa_window   = u32(window),
		kv_ring_mask = layer.kv_ring_mask,
		has_gate     = layer.attn_gate.rows > 0 ? 1 : 0,
		kv_type_k    = u32(ex.cache_type_k),
		kv_type_v    = u32(ex.cache_type_v),
		scale        = 1.0 / math.sqrt_f32(f32(cfg.key_length)),
		n_rot        = u32(cfg.rope_dim),
		fused        = fused ? 1 : 0,
		has_factors  = layer.kind == .Full_Attn && ex.rope_freqs.rows > 0 ? 1 : 0,
		freq_base    = layer.kind == .SWA_Attn ? cfg.rope_freq_base_swa : cfg.rope_freq_base,
		eps          = cfg.rms_epsilon,
		splits       = splits,
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.attn_split)
	lfm3_vk_bind_set(command, layer.ds_attn_split)
	vk.cmd_push_constants(command, &ex.pipes.attn_split, &params, size_of(params))
	visible_sum: u64
	for row in 1 ..= tokens {
		keys := pos + row
		if window > 0 {
			keys = min(keys, window)
		}
		visible_sum += u64(keys)
	}
	kv_bytes := visible_sum * (layer.k_cache.bytes + layer.v_cache.bytes) / u64(max(layer.k_cache.rows, 1))
	vk.cmd_dispatch(command, params.n_head_kv, splits, u32(tokens), read_bytes = kv_bytes)
	vk.cmd_barrier_compute(command)
	vk.cmd_bind_pipeline(command, &ex.pipes.attn_merge)
	lfm3_vk_bind_set(command, layer.ds_attn_merge)
	vk.cmd_push_constants(command, &ex.pipes.attn_merge, &params, size_of(params))
	partial_bytes := u64(splits) * u64(tokens * ex.cfg.head_count) * (128 + 2) * size_of(f32)
	vk.cmd_dispatch(command, u32(ex.cfg.head_count), LFM3_VK_ATTN_MERGE_GROUPS, u32(tokens), read_bytes = partial_bytes)
}

// lfm3_vk_attn_fused_ok reports whether a forward of `tokens` rows can run QK
// norm, RoPE, the KV store and attention in the single decode dispatch: one
// token, a head that fits the kernel's two-dims-per-lane layout (and its
// shared rows) in whole vec4 chunks, and an even RoPE width within the head.
@(private)
lfm3_vk_attn_fused_ok :: proc(cfg: ^LFM3_Config, tokens: int) -> bool {
	return(
		tokens == 1 &&
		cfg.key_length % 4 == 0 &&
		cfg.key_length <= LFM3_VK_ATTN_PREFILL_MAX_HEAD_DIM &&
		cfg.rope_dim % 2 == 0 &&
		cfg.rope_dim <= cfg.key_length \
	)
}

// lfm3_vk_attn_prefill_ok reports whether the optional tiled Flash-Attention
// prefill kernel is loaded and the model's head geometry fits it. Devices whose
// selected shader variant exceeds their shared-memory limit use the batch-aware
// decode kernel below, which reads the same post-normalized KV cache.
@(private)
lfm3_vk_attn_prefill_ok :: proc(ex: ^LFM3_Vk_Executor, cfg: ^LFM3_Config) -> bool {
	return(
		ex.pipes.attn_prefill.pipeline != 0 &&
		cfg.key_length % 4 == 0 &&
		cfg.key_length <= LFM3_VK_ATTN_PREFILL_MAX_HEAD_DIM
	)
}

// lfm3_vk_attn_prefill_groups counts the workgroups of a batched attention
// dispatch; see vk.attn_dim128_tile for the 128-wide kernels.
@(private)
lfm3_vk_attn_prefill_groups :: proc(params: Lfm3_Vk_Attn_Params, dim128 := false) -> u32 {
	heads := params.n_head
	rows := u32(LFM3_VK_ATTN_PREFILL_TILE)
	use_dim128 := dim128 || (
		params.head_dim == 128 &&
		params.kv_type_k == u32(quant.KV_Cache_Type.F16) &&
		params.kv_type_v == u32(quant.KV_Cache_Type.F16)
	)
	if use_dim128 {
		ganged: u32
		ganged, rows = vk.attn_dim128_tile(params.n_head, params.n_head_kv, params.n_tokens)
		heads /= ganged
	}
	return heads * ((params.n_tokens + rows - 1) / rows)
}

@(private)
lfm3_vk_dispatch_attn_prefill :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command, layer: ^LFM3_Vk_Layer, tokens, pos: int) {
	// A decision set's full-attention layers see the whole set through the
	// scope mask; SWA layers stay causal.
	scoped := ex.decision_pass && layer.ds_attn_scope != 0
	pipeline := scoped ? &ex.pipes.attn_prefill_scope : &ex.pipes.attn_prefill
	set := scoped ? layer.ds_attn_scope : layer.ds_attn_prefill
	dim128 := scoped ? ex.pipes.attn_prefill_scope_dim128 : ex.pipes.attn_prefill_dim128
	cfg := &ex.cfg
	params := Lfm3_Vk_Attn_Params {
		n_tokens     = u32(tokens),
		n_head       = u32(cfg.head_count),
		n_head_kv    = u32(layer.n_head_kv),
		head_dim     = u32(cfg.key_length),
		start_pos    = u32(pos),
		swa_window   = layer.kind == .SWA_Attn ? u32(cfg.sliding_window) : 0,
		has_gate     = layer.attn_gate.rows > 0 ? 1 : 0,
		kv_type_k    = u32(ex.cache_type_k),
		kv_type_v    = u32(ex.cache_type_v),
		kv_ring_mask = layer.kv_ring_mask,
		scale        = 1.0 / math.sqrt_f32(f32(cfg.key_length)),
	}
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, lfm3_vk_attn_prefill_groups(params, dim128))
}

@(private)
lfm3_vk_dispatch_embed :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command, tokens: int) {
	params := Lfm3_Vk_Embed_Params {
		n_tokens = u32(tokens),
		n_embd   = u32(ex.cfg.embedding_length),
	}
	kernel, supported := lfm3_vk_kernel(ex.token_embd.dtype)
	ensure(supported, "embedding dtype has no LFM3 kernel")
	pipeline := &ex.pipes.embed[kernel]
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, ex.ds_embed)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	values_per_block := lfm3_vk_embed_values_per_block(kernel)
	// One workgroup per token and embedding block.
	vk.cmd_dispatch(command, u32(tokens * ((ex.cfg.embedding_length + values_per_block - 1) / values_per_block)))
}

// lfm3_vk_dispatch_res_norm issues one fused post-norm / residual / norm stage.
@(private)
lfm3_vk_dispatch_res_norm :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	rows: int,
	has_post: bool,
	has_next: bool,
) {
	// The norm kernels read a row as 16-byte vectors.
	ensure(ex.cfg.embedding_length % 4 == 0, "norm row width must be a multiple of four")
	params := Lfm3_Vk_Res_Params {
		n        = u32(ex.cfg.embedding_length),
		has_post = has_post ? 1 : 0,
		has_next = has_next ? 1 : 0,
		eps      = ex.cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.res_norm)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, &ex.pipes.res_norm, &params, size_of(params))
	vk.cmd_dispatch(command, u32(rows))
}

// lfm3_vk_dispatch_gate_up issues the fused gate/up projection plus SwiGLU, which
// only the single-token decode path can use.
@(private)
lfm3_vk_dispatch_gate_up :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer: ^LFM3_Vk_Layer,
) {
	params, groups := lfm3_vk_gemv_plan(
		layer.ffn_gate.rows,
		layer.ffn_gate.cols,
		LFM3_VK_GEMV_FUSED_ROWS_PER_LANE,
		ex.ctx.caps.subgroup_size,
	)
	vk.cmd_bind_pipeline(command, &ex.pipes.gate_up)
	lfm3_vk_bind_set(command, layer.ds_gate_up)
	vk.cmd_push_constants(command, &ex.pipes.gate_up, &params, size_of(params))
	lfm3_vk_dispatch_gemv(ex, command, groups, layer.ffn_gate.bytes + layer.ffn_up.bytes)
}

// lfm3_vk_dispatch_gate_up_lora runs the fused Q4_K gate/up + SwiGLU decode
// kernel. With `use_b_delta` the adapter B operands are applied in the same
// dispatch; otherwise the deltas were already written to the `gate`/`up`
// scratch rows by the B stage.
@(private)
lfm3_vk_dispatch_gate_up_lora :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer: ^LFM3_Vk_Layer,
	params: LFM3_Vk_Gate_Up_LoRA_Params,
	b_format: vk.LoRA_Delta_Format,
) -> LFM3_Vk_Error {
	pipeline := &ex.pipes.gate_up_lora[int(b_format)]
	if pipeline.pipeline == 0 {
		return .Unsupported_Device
	}
	cols := layer.ffn_gate.cols
	n := layer.ffn_gate.rows
	lanes_log2 := lfm3_vk_gemv_lanes_log2(cols, ex.ctx.caps.subgroup_size)
	rows_per_group := (64 >> lanes_log2) * LFM3_VK_GEMV_FUSED_ROWS_PER_LANE
	groups := u32((n + rows_per_group - 1) / rows_per_group)
	bindings := [7]vk.Buffer_Range{
		lfm3_vk_gpu_slice(ex, layer.ffn_gate),
		lfm3_vk_gpu_slice(ex, ex.acts.h2),
		lfm3_vk_gpu_slice(ex, ex.acts.buf),
		lfm3_vk_gpu_slice(ex, layer.ffn_up),
		{buffer = &ex.act_buffer, offset = 0, size = ex.act_buffer.size},
		{buffer = &ex.lora.storage, offset = 0, size = ex.lora.storage.size},
		{buffer = &ex.lora.tmp, offset = 0, size = ex.lora.tmp.size},
	}
	if err := vk.cmd_push_descriptor_ranges(command, pipeline, bindings[:]); err != .None {
		return lfm3_vk_lora_vk_error(err)
	}
	vk.cmd_bind_pipeline(command, pipeline)
	local_params := params
	vk.cmd_push_constants(command, pipeline, &local_params, size_of(local_params))
	read_bytes := layer.ffn_gate.bytes + layer.ffn_up.bytes
	if params.use_b_delta != 0 {
		if params.gate_active != 0 {
			read_bytes += u64(params.n) * u64(params.b_stride)
		}
		if params.up_active != 0 {
			read_bytes += u64(params.n) * u64(params.b_stride)
		}
	}
	lfm3_vk_dispatch_gemv(ex, command, groups, read_bytes)
	return .None
}

// lfm3_vk_in_proj_conv_plan is the dispatch plan of the fused in_proj + conv
// kernel: the plain GEMV lane plan over k, with one lane group per channel, so a
// workgroup covers 64 / lanes_per_row channels.
@(private)
lfm3_vk_in_proj_conv_plan :: proc(d_inner, k, l_cache: int, subgroup_size: u32 = 64) -> (params: Lfm3_Vk_In_Proj_Conv_Params, groups: u32) {
	log2_lanes := lfm3_vk_gemv_lanes_log2(k, subgroup_size)
	channels_per_group := 64 >> log2_lanes
	params = Lfm3_Vk_In_Proj_Conv_Params {
		d_inner            = u32(d_inner),
		k                  = u32(k),
		lanes_per_row_log2 = u32(log2_lanes),
		l_cache            = u32(l_cache),
	}
	return params, u32((d_inner + channels_per_group - 1) / channels_per_group)
}

// lfm3_vk_in_proj_conv_ok reports whether the fused in_proj + conv kernel fits a
// config: it holds at most eight conv taps in registers, like
// `shortconv`, and walks whole Q4_K superblocks of the hidden row.
@(private)
lfm3_vk_in_proj_conv_ok :: proc(cfg: ^LFM3_Config) -> bool {
	return cfg.shortconv_l_cache >= 1 && cfg.shortconv_l_cache <= 9 && cfg.embedding_length % 256 == 0
}

// lfm3_vk_dispatch_in_proj_conv issues the fused ShortConv in_proj GEMV + conv of
// the single-token decode path: h -> q, updating the layer's conv state.
@(private)
lfm3_vk_dispatch_in_proj_conv :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command, layer: ^LFM3_Vk_Layer) {
	params, groups := lfm3_vk_in_proj_conv_plan(
		ex.cfg.embedding_length,
		layer.shortconv_in_proj.cols,
		ex.cfg.shortconv_l_cache,
		ex.ctx.caps.subgroup_size,
	)
	vk.cmd_bind_pipeline(command, &ex.pipes.in_proj_conv)
	lfm3_vk_bind_set(command, layer.ds_in_proj_c)
	vk.cmd_push_constants(command, &ex.pipes.in_proj_conv, &params, size_of(params))
	lfm3_vk_dispatch_gemv(ex, command, groups, layer.shortconv_in_proj.bytes + layer.shortconv_conv.bytes)
}

// lfm3_vk_dispatch_argmax reduces the logits vector to one candidate per
// workgroup, leaving a 1 KiB partial buffer for the caller to finish.
@(private)
lfm3_vk_dispatch_argmax :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command) {
	params := Lfm3_Vk_Argmax_Params {
		count  = u32(ex.cfg.vocab_size),
		groups = u32(ex.argmax_groups),
		stride = u32(LFM3_VK_ARGMAX_LANES * LFM3_VK_ARGMAX_PER_THREAD),
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.argmax)
	lfm3_vk_bind_set(command, ex.ds_argmax)
	vk.cmd_push_constants(command, &ex.pipes.argmax, &params, size_of(params))
	vk.cmd_dispatch(command, u32(ex.argmax_groups), read_bytes = u64(ex.cfg.vocab_size) * size_of(f32))
}

// lfm3_vk_lora_format maps an adapter operand dtype to the LFM3 LoRA shader
// format. The specialized LFM3 LoRA kernels implement exactly these five
// operand formats; every other GGUF dtype stays CPU-only and fails explicitly
// before any device buffer or active adapter is replaced.
@(private)
lfm3_vk_lora_format :: proc(dtype: tensor.DType) -> (format: vk.LoRA_Delta_Format, ok: bool) {
	#partial switch dtype {
	case .F32:
		return .F32, true
	case .F16:
		return .F16, true
	case .BF16:
		return .BF16, true
	case .Q4_K:
		return .Q4_K, true
	case .Q8_0:
		return .Q8_0, true
	}
	return .F32, false
}

@(private)
lfm3_vk_lora_format_name :: proc(format: vk.LoRA_Delta_Format) -> string {
	return vk.lora_delta_format_name(format)
}

@(private)
lfm3_vk_lora_bytes :: proc(format: vk.LoRA_Delta_Format, elements: int) -> int {
	bytes, ok := vk.lora_delta_operand_device_bytes(format, elements)
	if !ok {
		return 0
	}
	return bytes
}

@(private)
lfm3_vk_lora_active :: proc(ex: ^LFM3_Vk_Executor) -> bool {
	return ex != nil && len(ex.lora.pairs) > 0
}

@(private)
lfm3_vk_lora_free_pairs :: proc(ex: ^LFM3_Vk_Executor) {
	if ex == nil || ex.lora.pairs == nil {
		return
	}
	for key in ex.lora.pairs {
		delete(key, ex.allocator)
	}
	delete(ex.lora.pairs)
	ex.lora.pairs = nil
}

@(private)
lfm3_vk_lora_destroy :: proc(ex: ^LFM3_Vk_Executor) {
	if ex == nil {
		return
	}
	if ex.ctx.device != nil {
		vk.destroy_buffer(&ex.ctx, &ex.lora.storage)
		vk.destroy_buffer(&ex.ctx, &ex.lora.tmp)
	}
	lfm3_vk_lora_free_pairs(ex)
	ex.lora = {}
}

@(private)
lfm3_vk_load_lora_pipeline :: proc(
	ex: ^LFM3_Vk_Executor,
	name: string,
	bindings: int,
	push_size: u32,
	out: ^vk.Compute_Pipeline,
	allocator: mem.Allocator,
) -> (failure: string) {
	shader, shader_err := vk.load_shader(name, ex.allocator, &ex.ctx)
	if shader_err != .None {
		return fmt.aprintf(
			"cannot load Vulkan LoRA shader %s: %s",
			name, vk.vk_error_string(shader_err), allocator = allocator,
		)
	}
	defer vk.destroy_shader(&shader, ex.allocator)
	pipeline, pipeline_err := vk.create_compute_pipeline(
		&ex.ctx, shader, bindings, push_size, true,
	)
	if pipeline_err != .None {
		return fmt.aprintf("cannot create %s pipeline: %s", name, vk.vk_error_string(pipeline_err), allocator = allocator)
	}
	if !pipeline.push_descriptors {
		vk.destroy_compute_pipeline(&ex.ctx, &pipeline)
		return strings.clone("Vulkan device lacks push descriptors required for LoRA adapters", allocator)
	}
	pipeline.profile_name = vk.intern_name(name)
	out^ = pipeline
	return ""
}

@(private)
lfm3_vk_lora_ensure_pipelines :: proc(
	ex: ^LFM3_Vk_Executor,
	need_a, need_b: []bool,
	allocator: mem.Allocator,
) -> (failure: string) {
	next_a := ex.pipes.lora_a
	next_b := ex.pipes.lora_b
	next_a_multi := ex.pipes.lora_a_multi
	next_b_multi := ex.pipes.lora_b_multi
	next_gate_up := ex.pipes.gate_up_lora
	next_in_proj := ex.pipes.in_proj_conv_lora
	created_a, created_b: [vk.LORA_DELTA_FORMAT_COUNT]bool
	created_a_multi, created_b_multi: [vk.LORA_DELTA_FORMAT_COUNT]bool
	created_gate_up, created_in_proj: [vk.LORA_DELTA_FORMAT_COUNT]bool
	defer if failure != "" {
		for index in 0 ..< vk.LORA_DELTA_FORMAT_COUNT {
			if created_a[index] {
				vk.destroy_compute_pipeline(&ex.ctx, &next_a[index])
			}
			if created_b[index] {
				vk.destroy_compute_pipeline(&ex.ctx, &next_b[index])
			}
			if created_a_multi[index] {
				vk.destroy_compute_pipeline(&ex.ctx, &next_a_multi[index])
			}
			if created_b_multi[index] {
				vk.destroy_compute_pipeline(&ex.ctx, &next_b_multi[index])
			}
			if created_gate_up[index] {
				vk.destroy_compute_pipeline(&ex.ctx, &next_gate_up[index])
			}
			if created_in_proj[index] {
				vk.destroy_compute_pipeline(&ex.ctx, &next_in_proj[index])
			}
		}
	}
	for format_index in 0 ..< vk.LORA_DELTA_FORMAT_COUNT {
		format := vk.LoRA_Delta_Format(format_index)
		lower := lfm3_vk_lora_format_name(format)
		if need_a[format_index] && next_a[format_index].pipeline == 0 {
			name_buf, multi_buf: [64]u8
			name := fmt.bprintf(name_buf[:], "lfm3_lora_a_%s.spv", lower)
			multi_name := fmt.bprintf(multi_buf[:], "lfm3_lora_a_multi_%s.spv", lower)
			failure = lfm3_vk_load_lora_pipeline(
				ex, name, 5, u32(size_of(LFM3_Vk_LoRA_Params)),
				&next_a[format_index], allocator,
			)
			if failure != "" {
				return failure
			}
			created_a[format_index] = true
			if next_a_multi[format_index].pipeline == 0 {
				failure = lfm3_vk_load_lora_pipeline(
					ex, multi_name, 5, u32(size_of(LFM3_Vk_LoRA_Multi_A_Params)),
					&next_a_multi[format_index], allocator,
				)
				if failure != "" {
					return failure
				}
				if next_a_multi[format_index].pipeline != 0 {
					created_a_multi[format_index] = true
				}
			}
		}
		if need_b[format_index] && next_b[format_index].pipeline == 0 {
			name_buf, multi_buf: [64]u8
			name := fmt.bprintf(name_buf[:], "lfm3_lora_b_%s.spv", lower)
			multi_name := fmt.bprintf(multi_buf[:], "lfm3_lora_b_multi_%s.spv", lower)
			failure = lfm3_vk_load_lora_pipeline(
				ex, name, 5, u32(size_of(LFM3_Vk_LoRA_Params)),
				&next_b[format_index], allocator,
			)
			if failure != "" {
				return failure
			}
			created_b[format_index] = true
			if next_b_multi[format_index].pipeline == 0 {
				failure = lfm3_vk_load_lora_pipeline(
					ex, multi_name, 5, u32(size_of(LFM3_Vk_LoRA_Multi_B_Params)),
					&next_b_multi[format_index], allocator,
				)
				if failure != "" {
					return failure
				}
				if next_b_multi[format_index].pipeline != 0 {
					created_b_multi[format_index] = true
				}
			}
		}
		if need_b[format_index] && next_gate_up[format_index].pipeline == 0 {
			name_buf: [64]u8
			name := fmt.bprintf(name_buf[:], "lfm3_gate_up_lora_%s.spv", lower)
			failure = lfm3_vk_load_lora_pipeline(
				ex, name, 7, u32(size_of(LFM3_Vk_Gate_Up_LoRA_Params)),
				&next_gate_up[format_index], allocator,
			)
			if failure != "" {
				return failure
			}
			if next_gate_up[format_index].pipeline != 0 {
				created_gate_up[format_index] = true
			}
		}
		if need_b[format_index] && next_in_proj[format_index].pipeline == 0 {
			name_buf: [64]u8
			name := fmt.bprintf(name_buf[:], "lfm3_in_proj_conv_lora_%s.spv", lower)
			failure = lfm3_vk_load_lora_pipeline(
				ex, name, 7, u32(size_of(LFM3_Vk_In_Proj_Conv_LoRA_Params)),
				&next_in_proj[format_index], allocator,
			)
			if failure != "" {
				return failure
			}
			if next_in_proj[format_index].pipeline != 0 {
				created_in_proj[format_index] = true
			}
		}
	}
	ex.pipes.lora_a = next_a
	ex.pipes.lora_b = next_b
	ex.pipes.lora_a_multi = next_a_multi
	ex.pipes.lora_b_multi = next_b_multi
	ex.pipes.gate_up_lora = next_gate_up
	ex.pipes.in_proj_conv_lora = next_in_proj
	return ""
}

@(private)
lfm3_vk_lora_validate_pair :: proc(
	ex: ^LFM3_Vk_Executor,
	name: string,
	pair: LoRA_Pair,
	allocator: mem.Allocator,
) -> (failure: string) {
	if pair.rank <= 0 || pair.rows <= 0 || pair.cols <= 0 ||
	   pair.rank > int(max(u32)) || pair.rows > int(max(u32)) || pair.cols > int(max(u32)) {
		return fmt.aprintf("LoRA tensor %q has invalid dimensions", name, allocator = allocator)
	}
	if pair.rank > max(int)/pair.cols || pair.rows > max(int)/pair.rank {
		return fmt.aprintf("LoRA tensor %q dimensions overflow", name, allocator = allocator)
	}
	a_count := pair.rank * pair.cols
	b_count := pair.rows * pair.rank
	if len(pair.a) < a_count || len(pair.b) < b_count {
		return fmt.aprintf("LoRA tensor %q operands are too short", name, allocator = allocator)
	}
	a_format, a_ok := lfm3_vk_lora_format(pair.a_dtype)
	if !a_ok {
		return fmt.aprintf(
			"LoRA tensor %q has unsupported Vulkan dtype %v (use F32, F16, BF16, Q4_K or Q8_0)",
			name, pair.a_dtype, allocator = allocator,
		)
	}
	b_format, b_ok := lfm3_vk_lora_format(pair.b_dtype)
	if !b_ok {
		return fmt.aprintf(
			"LoRA tensor %q has unsupported Vulkan dtype %v (use F32, F16, BF16, Q4_K or Q8_0)",
			name, pair.b_dtype, allocator = allocator,
		)
	}
	if a_count <= 0 || b_count <= 0 {
		return fmt.aprintf("LoRA tensor %q has invalid operand geometry", name, allocator = allocator)
	}
	if lfm3_vk_lora_bytes(a_format, pair.cols) <= 0 {
		return fmt.aprintf(
			"LoRA tensor %q A operand rows must be whole %v blocks",
			name, pair.a_dtype, allocator = allocator,
		)
	}
	if lfm3_vk_lora_bytes(b_format, pair.rank) <= 0 {
		return fmt.aprintf(
			"LoRA tensor %q B operand rows must be whole %v blocks",
			name, pair.b_dtype, allocator = allocator,
		)
	}
	if !vk.lora_delta_operand_valid(a_format, a_count, len(pair.a_raw), len(pair.a)) {
		return fmt.aprintf(
			"LoRA tensor %q has malformed or undersized Vulkan A operands", name, allocator = allocator,
		)
	}
	if !vk.lora_delta_operand_valid(b_format, b_count, len(pair.b_raw), len(pair.b)) {
		return fmt.aprintf(
			"LoRA tensor %q has malformed or undersized Vulkan B operands", name, allocator = allocator,
		)
	}
	expected: Gpu_Tensor
	if name == "output.weight" {
		expected = ex.output
	} else {
		layer_index, suffix_at, has_layer := lora_layer_parts(name)
		if !has_layer {
			return fmt.aprintf("LoRA target %q is not a supported LFM3 Vulkan mapping", name, allocator = allocator)
		}
		if layer_index < 0 || layer_index >= len(ex.layers) {
			return fmt.aprintf("LoRA target %q names layer %d outside the model", name, layer_index, allocator = allocator)
		}
		layer := &ex.layers[layer_index]
		suffix := name[suffix_at:]
		is_attn := layer.kind == .Full_Attn || layer.kind == .SWA_Attn
		switch suffix {
		case "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight":
			if !is_attn {
				return fmt.aprintf("LoRA target %q does not match an attention layer", name, allocator = allocator)
			}
			switch suffix {
			case "attn_q.weight":     expected = layer.attn_q
			case "attn_k.weight":     expected = layer.attn_k
			case "attn_v.weight":     expected = layer.attn_v
			case "attn_gate.weight":  expected = layer.attn_gate
			case "attn_output.weight": expected = layer.attn_output
			}
		case "ffn_gate.weight":
			expected = layer.ffn_gate
		case "ffn_up.weight":
			expected = layer.ffn_up
		case "ffn_down.weight":
			expected = layer.ffn_down
		case "shortconv.in_proj.weight", "shortconv.out_proj.weight":
			if layer.kind != .ShortConv {
				return fmt.aprintf("LoRA target %q does not match a ShortConv layer", name, allocator = allocator)
			}
			expected = suffix == "shortconv.in_proj.weight" ? layer.shortconv_in_proj : layer.shortconv_out_proj
		case:
			return fmt.aprintf("LoRA target %q has an unsupported LFM3 projection mapping", name, allocator = allocator)
		}
	}
	if expected.rows != pair.rows || expected.cols != pair.cols {
		return fmt.aprintf(
			"LoRA target %q has %dx%d shape, expected base %dx%d",
			name, pair.rows, pair.cols, expected.rows, expected.cols, allocator = allocator,
		)
	}
	return ""
}

@(private)
lfm3_vk_lora_upload_operand :: proc(
	ex: ^LFM3_Vk_Executor,
	storage, staging: ^vk.Buffer,
	dst_offset: u64,
	raw: []u8,
	values: []f32,
	count: int,
	format: vk.LoRA_Delta_Format,
) -> vk.Vk_Error {
	return vk.lora_delta_upload_operand(
		&ex.ctx, storage, staging, dst_offset, format, raw, values, count,
	)
}

// lfm3_vk_set_lora installs (or clears, with nil) the active LoRA adapter on
// the device. It drains queued work and drops a prerecorded step first. The
// replacement uploads stored F32/F16/BF16/Q4_K/Q8_0 operands in their original dtype and
// swaps in only after every pipeline, buffer and byte is ready, so a failure
// leaves the previous adapter untouched. The scratch buffer is reused across
// swaps when it already covers the executor's max batch and the new rank.
lfm3_vk_set_lora :: proc(
	ex: ^LFM3_Vk_Executor,
	adapter: ^LoRA_Adapter,
	allocator := context.allocator,
) -> (failure: string) {
	if ex == nil || ex.ctx.device == nil {
		return fmt.aprintf("LFM3 Vulkan executor is not initialized", allocator = allocator)
	}
	if adapter != nil && len(adapter.pairs) > 0 && !lora_scale_is_valid(adapter.user_scale) {
		return strings.clone("LFM3 LoRA user scale must be finite and positive", allocator)
	}
	if adapter == nil || len(adapter.pairs) == 0 {
		if err := vk.wait_queued_work(&ex.ctx, "LoRA swap", true); err != .None {
			return fmt.aprintf("cannot drain Vulkan work for the LoRA swap: %s", vk.vk_error_string(err), allocator = allocator)
		}
		if err := lfm3_vk_discard_recording(ex); err != .None {
			return fmt.aprintf("cannot discard the recorded LoRA step: %s", lfm3_vk_error_string(err), allocator = allocator)
		}
		ex.recorded_slot = -1
		ex.recorded_pos = 0
		ex.recorded_verify_width = 0
		ex.recorded_spec_owner = nil
		vk.destroy_buffer(&ex.ctx, &ex.lora.storage)
		vk.destroy_buffer(&ex.ctx, &ex.lora.tmp)
		lfm3_vk_lora_free_pairs(ex)
		ex.lora = {}
		return ""
	}
	if !ex.ctx.caps.push_descriptor {
		return strings.clone("Vulkan device lacks push descriptors required for LoRA adapters", allocator)
	}

	total_bytes := u64(0)
	max_rank := 0
	need_a: [vk.LORA_DELTA_FORMAT_COUNT]bool
	need_b: [vk.LORA_DELTA_FORMAT_COUNT]bool
	pairs := make(map[string]LFM3_Vk_LoRA_Pair, allocator = ex.allocator)
	committed := false
	new_storage: vk.Buffer
	new_tmp: vk.Buffer
	defer if !committed {
		if new_storage.handle != 0 {
			vk.destroy_buffer(&ex.ctx, &new_storage)
		}
		if new_tmp.handle != 0 {
			vk.destroy_buffer(&ex.ctx, &new_tmp)
		}
		if pairs != nil {
			for key in pairs {
				delete(key, ex.allocator)
			}
			delete(pairs)
		}
	}

	for key, pair in adapter.pairs {
		if validate_failure := lfm3_vk_lora_validate_pair(ex, key, pair, allocator); validate_failure != "" {
			return validate_failure
		}
		a_format, _ := lfm3_vk_lora_format(pair.a_dtype)
		b_format, _ := lfm3_vk_lora_format(pair.b_dtype)
		if !lora_scale_is_valid(pair.scale * adapter.user_scale) {
			return fmt.aprintf("LoRA tensor %q has a non-finite scale", key, allocator = allocator)
		}
		a_count := pair.rank * pair.cols
		b_count := pair.rows * pair.rank
		a_stride_int := lfm3_vk_lora_bytes(a_format, pair.cols)
		b_stride_int := lfm3_vk_lora_bytes(b_format, pair.rank)
		a_bytes_int := lfm3_vk_lora_bytes(a_format, a_count)
		b_bytes_int := lfm3_vk_lora_bytes(b_format, b_count)
		if a_stride_int <= 0 || b_stride_int <= 0 || a_bytes_int <= 0 || b_bytes_int <= 0 {
			return fmt.aprintf(
				"LoRA pair %q has invalid operand geometry",
				key, allocator = allocator,
			)
		}
		a_stride := u64(a_stride_int)
		b_stride := u64(b_stride_int)
		a_bytes := u64(a_bytes_int)
		b_bytes := u64(b_bytes_int)
		if a_stride > u64(max(u32)) || b_stride > u64(max(u32)) ||
		   a_bytes > u64(max(u32)) || b_bytes > u64(max(u32)) {
			return fmt.aprintf("LoRA pair %q exceeds the GPU byte offset range", key, allocator = allocator)
		}
		total_bytes = lfm3_vk_align_up(total_bytes, 16)
		if total_bytes + a_bytes > u64(max(u32)) {
			return fmt.aprintf("LoRA pair %q exceeds the GPU byte offset range", key, allocator = allocator)
		}
		a_offset := total_bytes
		total_bytes += a_bytes
		total_bytes = lfm3_vk_align_up(total_bytes, 16)
		if total_bytes + b_bytes > u64(max(u32)) {
			return fmt.aprintf("LoRA pair %q exceeds the GPU byte offset range", key, allocator = allocator)
		}
		b_offset := total_bytes
		total_bytes += b_bytes
		cloned_key, _ := strings.clone(key, ex.allocator)
		pairs[cloned_key] = LFM3_Vk_LoRA_Pair{
			rank     = pair.rank,
			rows     = pair.rows,
			cols     = pair.cols,
			scale    = pair.scale,
			a_format = a_format,
			b_format = b_format,
			a_offset = u32(a_offset),
			b_offset = u32(b_offset),
			a_stride = u32(a_stride),
			b_stride = u32(b_stride),
		}
		need_a[int(a_format)] = true
		need_b[int(b_format)] = true
		max_rank = max(max_rank, pair.rank)
	}
	if total_bytes <= 0 || max_rank <= 0 {
		return strings.clone("LoRA adapter has no usable tensor pairs", allocator)
	}
	if ensure_failure := lfm3_vk_lora_ensure_pipelines(ex, need_a[:], need_b[:], allocator); ensure_failure != "" {
		return ensure_failure
	}
	max_tokens := ex.max_batch + LFM3_VK_GEMM_TILE
	if ex.max_batch <= 0 || max_tokens <= 0 || max_tokens > int(max(u32)) ||
	   max_rank > int(max(u32) / (size_of(f32) * LFM3_VK_LORA_TMP_SLOTS)) {
		return strings.clone("LoRA temporary capacity overflows", allocator)
	}
	if u64(max_tokens) > u64(max(u32)) / (u64(max_rank) * u64(size_of(f32)) * u64(LFM3_VK_LORA_TMP_SLOTS)) {
		return strings.clone("LoRA temporary capacity overflows", allocator)
	}
	if err := vk.wait_queued_work(&ex.ctx, "LoRA swap", true); err != .None {
		return fmt.aprintf("cannot drain Vulkan work for the LoRA swap: %s", vk.vk_error_string(err), allocator = allocator)
	}
	reuse_tmp := ex.lora.tmp.handle != 0 &&
		ex.lora.tmp_tokens >= max_tokens && ex.lora.tmp_rank >= max_rank &&
		ex.lora.tmp_slots >= LFM3_VK_LORA_TMP_SLOTS
	new_tmp_tokens := ex.lora.tmp_tokens
	new_tmp_rank := ex.lora.tmp_rank
	storage, storage_err := vk.create_buffer(
		&ex.ctx, total_bytes, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST},
	)
	if storage_err != .None {
		return fmt.aprintf("cannot allocate LoRA GPU weights: %s", vk.vk_error_string(storage_err), allocator = allocator)
	}
	new_storage = storage
	if !reuse_tmp {
		tmp_bytes := u64(max_tokens) * u64(max_rank) * u64(size_of(f32)) * u64(LFM3_VK_LORA_TMP_SLOTS)
		tmp, tmp_err := vk.create_buffer(
			&ex.ctx, tmp_bytes, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST},
		)
		if tmp_err != .None {
			return fmt.aprintf("cannot allocate LoRA GPU scratch: %s", vk.vk_error_string(tmp_err), allocator = allocator)
		}
		new_tmp = tmp
		new_tmp_tokens = max_tokens
		new_tmp_rank = max_rank
	}
	staging_bytes := min(total_bytes, u64(LFM3_VK_STAGING_BYTES))
	staging, staging_err := vk.create_buffer(&ex.ctx, staging_bytes, .Staging, {.TRANSFER_SRC})
	if staging_err != .None {
		return fmt.aprintf("cannot allocate LoRA upload staging: %s", vk.vk_error_string(staging_err), allocator = allocator)
	}
	defer vk.destroy_buffer(&ex.ctx, &staging)

	for key, pair in adapter.pairs {
		meta := pairs[key]
		a_format, _ := lfm3_vk_lora_format(pair.a_dtype)
		b_format, _ := lfm3_vk_lora_format(pair.b_dtype)
		if err := lfm3_vk_lora_upload_operand(
			ex, &new_storage, &staging, u64(meta.a_offset), pair.a_raw, pair.a,
			pair.rank * pair.cols, a_format,
		); err != .None {
			return fmt.aprintf("cannot upload LoRA tensor %q: %s", key, vk.vk_error_string(err), allocator = allocator)
		}
		if err := lfm3_vk_lora_upload_operand(
			ex, &new_storage, &staging, u64(meta.b_offset), pair.b_raw, pair.b,
			pair.rows * pair.rank, b_format,
		); err != .None {
			return fmt.aprintf("cannot upload LoRA tensor %q: %s", key, vk.vk_error_string(err), allocator = allocator)
		}
	}
	if err := lfm3_vk_discard_recording(ex); err != .None {
		return fmt.aprintf("cannot discard the recorded LoRA step: %s", lfm3_vk_error_string(err), allocator = allocator)
	}
	ex.recorded_slot = -1
	ex.recorded_pos = 0
	ex.recorded_verify_width = 0
	ex.recorded_spec_owner = nil

	old_storage := ex.lora.storage
	old_tmp := ex.lora.tmp
	old_pairs := ex.lora.pairs
	ex.lora.storage = new_storage
	if !reuse_tmp {
		ex.lora.tmp = new_tmp
		ex.lora.tmp_tokens = new_tmp_tokens
		ex.lora.tmp_rank = new_tmp_rank
		ex.lora.tmp_slots = LFM3_VK_LORA_TMP_SLOTS
	}
	ex.lora.pairs = pairs
	ex.lora.user_scale = adapter.user_scale
	committed = true
	new_storage = {}
	new_tmp = {}
	pairs = nil
	vk.destroy_buffer(&ex.ctx, &old_storage)
	if !reuse_tmp {
		vk.destroy_buffer(&ex.ctx, &old_tmp)
	}
	if old_pairs != nil {
		for key in old_pairs {
			delete(key, ex.allocator)
		}
		delete(old_pairs)
	}
	return ""
}

@(private)
lfm3_vk_lora_name :: proc(buf: []u8, layer_index: int, suffix: string) -> string {
	return fmt.bprintf(buf, "blk.%d.%s", layer_index, suffix)
}

@(private)
lfm3_vk_lora_targets :: proc(ex: ^LFM3_Vk_Executor, layer_index: int, suffix: string) -> bool {
	if !lfm3_vk_lora_active(ex) {
		return false
	}
	name_buf: [64]u8
	_, found := ex.lora.pairs[lfm3_vk_lora_name(name_buf[:], layer_index, suffix)]
	return found
}

@(private)
lfm3_vk_lora_range_fits :: proc(offset: u64, stride: u64, count: int, row_bytes: u64, limit: u64) -> bool {
	if count <= 0 || row_bytes <= 0 || offset > limit || row_bytes > limit - offset {
		return false
	}
	if count == 1 {
		return true
	}
	if stride == 0 {
		return false
	}
	span := limit - offset - row_bytes
	return u64(count - 1) <= span / stride
}

@(private)
LFM3_Vk_LoRA_Item :: struct {
	name:        string,
	src_buf:     ^vk.Buffer,
	src_offset:  u64,
	src_stride:  int,
	dst_buf:     ^vk.Buffer,
	dst_offset:  u64,
	dst_stride:  int,
	tokens:      int,
	overwrite:   bool,
}

@(private)
LFM3_Vk_LoRA_Apply :: struct {
	params:   LFM3_Vk_LoRA_Params,
	a_format: vk.LoRA_Delta_Format,
	b_format: vk.LoRA_Delta_Format,
	bindings: [5]vk.Buffer_Range,
	a_groups: u32,
	b_x:      u32,
	b_y:      u32,
}

@(private)
lfm3_vk_lora_prepare :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	item: LFM3_Vk_LoRA_Item,
	tmp_slot: int,
) -> (
	apply: LFM3_Vk_LoRA_Apply,
	found: bool,
	err: LFM3_Vk_Error,
) {
	if !lfm3_vk_lora_active(ex) {
		return {}, false, .None
	}
	pair, ok := ex.lora.pairs[item.name]
	if !ok {
		return {}, false, .None
	}
	found = true
	if command == nil || item.tokens <= 0 || item.tokens > int(max(u32)) ||
	   item.src_buf == nil || item.dst_buf == nil ||
	   item.src_buf.handle == 0 || item.dst_buf.handle == 0 ||
	   ex.lora.storage.handle == 0 || ex.lora.tmp.handle == 0 ||
	   pair.rank <= 0 || pair.rows <= 0 || pair.cols <= 0 ||
	   item.tokens > ex.lora.tmp_tokens || pair.rank > ex.lora.tmp_rank ||
	   tmp_slot < 0 || tmp_slot >= ex.lora.tmp_slots ||
	   pair.rank > int(max(u32)) || pair.rows > int(max(u32)) || pair.cols > int(max(u32)) ||
	   item.src_stride < pair.cols || item.dst_stride < pair.rows ||
	   item.src_stride <= 0 || item.dst_stride <= 0 ||
	   u64(item.src_stride) > u64(max(u32)) / size_of(f32) ||
	   u64(item.dst_stride) > u64(max(u32)) / size_of(f32) ||
	   item.src_offset % size_of(f32) != 0 || item.dst_offset % size_of(f32) != 0 ||
	   item.src_offset > u64(max(u32)) || item.dst_offset > u64(max(u32)) {
		return {}, true, .Invalid_Argument
	}
	a_row_bytes_int := lfm3_vk_lora_bytes(pair.a_format, pair.cols)
	b_row_bytes_int := lfm3_vk_lora_bytes(pair.b_format, pair.rank)
	if a_row_bytes_int <= 0 || b_row_bytes_int <= 0 {
		return {}, true, .Invalid_Argument
	}
	src_stride_bytes := u64(item.src_stride) * size_of(f32)
	dst_stride_bytes := u64(item.dst_stride) * size_of(f32)
	tmp_stride_bytes := u64(pair.rank) * size_of(f32)
	a_row_bytes := u64(a_row_bytes_int)
	b_row_bytes := u64(b_row_bytes_int)
	if a_row_bytes > u64(max(u32)) || b_row_bytes > u64(max(u32)) ||
	   tmp_stride_bytes > u64(max(u32)) {
		return {}, true, .Invalid_Argument
	}
	if u64(pair.a_stride) < a_row_bytes || u64(pair.b_stride) < b_row_bytes {
		return {}, true, .Invalid_Argument
	}
	tmp_slot_bytes := u64(ex.lora.tmp_tokens) * u64(ex.lora.tmp_rank) * u64(size_of(f32))
	tmp_offset := u64(tmp_slot) * tmp_slot_bytes
	if tmp_offset > u64(max(u32)) {
		return {}, true, .Invalid_Argument
	}
	limit := u64(max(u32))
	if !lfm3_vk_lora_range_fits(
		item.src_offset, src_stride_bytes, item.tokens, u64(pair.cols) * size_of(f32),
		min(limit, item.src_buf.size),
	) || !lfm3_vk_lora_range_fits(
		item.dst_offset, dst_stride_bytes, item.tokens, u64(pair.rows) * size_of(f32),
		min(limit, item.dst_buf.size),
	) || !lfm3_vk_lora_range_fits(
		tmp_offset, tmp_stride_bytes, item.tokens, tmp_stride_bytes,
		min(limit, ex.lora.tmp.size),
	) || !lfm3_vk_lora_range_fits(
		u64(pair.a_offset), u64(pair.a_stride), pair.rank, a_row_bytes,
		min(limit, ex.lora.storage.size),
	) || !lfm3_vk_lora_range_fits(
		u64(pair.b_offset), u64(pair.b_stride), pair.rows, b_row_bytes,
		min(limit, ex.lora.storage.size),
	) {
		return {}, true, .Invalid_Argument
	}
	a_items := u64(item.tokens) * u64(pair.rank)
	if a_items > u64(max(u32)) || u64(pair.rows) > u64(max(u32)) {
		return {}, true, .Invalid_Argument
	}
	b_x := (u32(pair.rows) + 7) / 8
	b_y := (u32(item.tokens) + 7) / 8
	if b_x == 0 || b_y == 0 || b_y > ex.ctx.caps.max_compute_workgroup_count[1] {
		return {}, true, .Invalid_Argument
	}
	params := LFM3_Vk_LoRA_Params{
		tokens     = u32(item.tokens),
		rows       = u32(pair.rows),
		cols       = u32(pair.cols),
		rank       = u32(pair.rank),
		a_offset   = pair.a_offset,
		b_offset   = pair.b_offset,
		src_offset = u32(item.src_offset),
		dst_offset = u32(item.dst_offset),
		tmp_offset = u32(tmp_offset),
		a_stride   = pair.a_stride,
		b_stride   = pair.b_stride,
		src_stride = u32(src_stride_bytes),
		dst_stride = u32(dst_stride_bytes),
		tmp_stride = u32(tmp_stride_bytes),
		scale      = pair.scale * ex.lora.user_scale,
		overwrite  = item.overwrite ? 1 : 0,
	}
	apply = LFM3_Vk_LoRA_Apply{
		params   = params,
		a_format = pair.a_format,
		b_format = pair.b_format,
		bindings = {
			{buffer = &ex.lora.storage},
			{buffer = &ex.lora.storage},
			{buffer = item.src_buf},
			{buffer = item.dst_buf},
			{buffer = &ex.lora.tmp},
		},
		a_groups = u32(a_items),
		b_x      = b_x,
		b_y      = b_y,
	}
	return apply, true, .None
}

@(private)
lfm3_vk_lora_vk_error :: proc(err: vk.Vk_Error) -> LFM3_Vk_Error {
	#partial switch err {
	case .Invalid_Buffer_Size, .Invalid_Binding_Count:
		return .Invalid_Argument
	case .Device_Unsupported:
		return .Unsupported_Device
	case:
		return .Submit_Failed
	}
}

// lfm3_vk_apply_lora_batch validates every item in `items` before recording
// any command. The A stages only read already-published inputs and write their
// private scratch slots, so they overlap the caller's base projections; one
// scoped barrier orders A and the base outputs before the B stages, and a
// second publishes the destinations. Each item uses its own scratch slot.
// `applied` reports whether at least one item matched the active adapter.
@(private)
lfm3_vk_apply_lora_batch :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	items: []LFM3_Vk_LoRA_Item,
	applied: ^bool = nil,
) -> LFM3_Vk_Error {
	if applied != nil {
		applied^ = false
	}
	if len(items) == 0 {
		return .None
	}
	if len(items) > LFM3_VK_LORA_TMP_SLOTS {
		return .Invalid_Argument
	}
	if !lfm3_vk_lora_active(ex) {
		return .None
	}
	prepared: [LFM3_VK_LORA_TMP_SLOTS]LFM3_Vk_LoRA_Apply
	count := 0
	for item, index in items {
		apply, found, err := lfm3_vk_lora_prepare(ex, command, item, index)
		if err != .None {
			return err
		}
		if found {
			prepared[count] = apply
			count += 1
		}
	}
	if count == 0 {
		return .None
	}
	if applied != nil {
		applied^ = true
	}
	// The A stage only reads `src`, which every caller publishes before its
	// base projection, and writes its private scratch slot. It can therefore
	// overlap the base projection; the barrier after A orders both the base
	// destination write and the A scratch write before B.
	multi_a := count > 1 &&
		u64(prepared[0].params.a_stride) ==
			u64(lfm3_vk_lora_bytes(prepared[0].a_format, int(prepared[0].params.cols)))
	if multi_a {
		first := &prepared[0]
		for index in 1 ..< count {
			other := &prepared[index]
			if other.a_format != first.a_format ||
			   other.params.tokens != first.params.tokens ||
			   other.params.cols != first.params.cols ||
			   other.params.rank != first.params.rank ||
			   other.params.src_offset != first.params.src_offset ||
			   other.params.src_stride != first.params.src_stride ||
			   other.params.tmp_stride != first.params.tmp_stride ||
			   u64(other.params.a_stride) !=
				u64(lfm3_vk_lora_bytes(other.a_format, int(other.params.cols))) ||
			   other.bindings[2].buffer != first.bindings[2].buffer {
				multi_a = false
				break
			}
		}
		if ex.pipes.lora_a_multi[int(prepared[0].a_format)].pipeline == 0 {
			multi_a = false
		}
	}
	multi_b := count > 1 &&
		u64(prepared[0].params.b_stride) ==
			u64(lfm3_vk_lora_bytes(prepared[0].b_format, int(prepared[0].params.rank)))
	if multi_b {
		first := &prepared[0]
		for index in 1 ..< count {
			other := &prepared[index]
			if other.b_format != first.b_format ||
			   other.params.tokens != first.params.tokens ||
			   other.params.rank != first.params.rank ||
			   other.params.tmp_stride != first.params.tmp_stride ||
			   other.params.overwrite != first.params.overwrite ||
			   u64(other.params.b_stride) !=
				u64(lfm3_vk_lora_bytes(other.b_format, int(other.params.rank))) ||
			   other.bindings[3].buffer != first.bindings[3].buffer {
				multi_b = false
				break
			}
		}
		if ex.pipes.lora_b_multi[int(prepared[0].b_format)].pipeline == 0 ||
		   u32(count) > ex.ctx.caps.max_compute_workgroup_count[2] {
			multi_b = false
		}
	}
	if multi_a {
		first := prepared[0].params
		params := LFM3_Vk_LoRA_Multi_A_Params{
			tokens     = first.tokens,
			cols       = first.cols,
			rank       = first.rank,
			src_offset = first.src_offset,
			src_stride = first.src_stride,
			tmp_stride = first.tmp_stride,
			count      = u32(count),
		}
		total_read := u64(0)
		for index in 0 ..< count {
			item := prepared[index]
			switch index {
			case 0:
				params.a_off0 = item.params.a_offset
				params.tmp_off0 = item.params.tmp_offset
			case 1:
				params.a_off1 = item.params.a_offset
				params.tmp_off1 = item.params.tmp_offset
			case 2:
				params.a_off2 = item.params.a_offset
				params.tmp_off2 = item.params.tmp_offset
			case 3:
				params.a_off3 = item.params.a_offset
				params.tmp_off3 = item.params.tmp_offset
			}
			total_read += u64(item.params.cols) * u64(size_of(f32)) +
				u64(item.params.rank) *
					u64(lfm3_vk_lora_bytes(item.a_format, int(item.params.cols)))
		}
		pipeline := &ex.pipes.lora_a_multi[int(prepared[0].a_format)]
		if err := vk.cmd_push_descriptor_ranges(command, pipeline, prepared[0].bindings[:]); err != .None {
			return lfm3_vk_lora_vk_error(err)
		}
		vk.cmd_bind_pipeline(command, pipeline)
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		vk.cmd_dispatch(command, prepared[0].a_groups, u32(count), read_bytes = total_read)
	} else {
		for index in 0 ..< count {
			apply := &prepared[index]
			pipeline := &ex.pipes.lora_a[int(apply.a_format)]
			if err := vk.cmd_push_descriptor_ranges(command, pipeline, apply.bindings[:]); err != .None {
				return lfm3_vk_lora_vk_error(err)
			}
			vk.cmd_bind_pipeline(command, pipeline)
			params := apply.params
			vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
			read_bytes := u64(params.tokens) * u64(params.cols) * u64(size_of(f32)) +
				u64(params.rank) *
					u64(lfm3_vk_lora_bytes(apply.a_format, int(params.cols)))
			vk.cmd_dispatch(command, apply.a_groups, read_bytes = read_bytes)
		}
	}
	dst_buffers := [5]^vk.Buffer{}
	dst_buffers[0] = &ex.lora.tmp
	dst_count := 1
	for index in 0 ..< count {
		buffer := prepared[index].bindings[3].buffer
		seen := false
		for prev in 0 ..< dst_count {
			if dst_buffers[prev] == buffer {
				seen = true
				break
			}
		}
		if !seen {
			dst_buffers[dst_count] = buffer
			dst_count += 1
		}
	}
	vk.cmd_barrier_compute_buffers(command, dst_buffers[:dst_count])
	if multi_b {
		first := prepared[0].params
		params := LFM3_Vk_LoRA_Multi_B_Params{
			tokens     = first.tokens,
			rank       = first.rank,
			tmp_stride = first.tmp_stride,
			count      = u32(count),
			overwrite  = first.overwrite,
		}
		total_read := u64(0)
		group_x := u32(0)
		for index in 0 ..< count {
			item := prepared[index]
			group_x = max(group_x, item.b_x)
			switch index {
			case 0:
				params.rows0 = item.params.rows
				params.b_off0 = item.params.b_offset
				params.dst_off0 = item.params.dst_offset
				params.dst_str0 = item.params.dst_stride
				params.tmp_off0 = item.params.tmp_offset
				params.scale0 = item.params.scale
			case 1:
				params.rows1 = item.params.rows
				params.b_off1 = item.params.b_offset
				params.dst_off1 = item.params.dst_offset
				params.dst_str1 = item.params.dst_stride
				params.tmp_off1 = item.params.tmp_offset
				params.scale1 = item.params.scale
			case 2:
				params.rows2 = item.params.rows
				params.b_off2 = item.params.b_offset
				params.dst_off2 = item.params.dst_offset
				params.dst_str2 = item.params.dst_stride
				params.tmp_off2 = item.params.tmp_offset
				params.scale2 = item.params.scale
			case 3:
				params.rows3 = item.params.rows
				params.b_off3 = item.params.b_offset
				params.dst_off3 = item.params.dst_offset
				params.dst_str3 = item.params.dst_stride
				params.tmp_off3 = item.params.tmp_offset
				params.scale3 = item.params.scale
			}
			total_read += u64(item.params.tokens) * u64(item.params.rank) * u64(size_of(f32)) +
				u64(item.params.rows) *
					u64(lfm3_vk_lora_bytes(item.b_format, int(item.params.rank))) +
				u64(item.params.tokens) * u64(item.params.rows) * u64(size_of(f32))
		}
		pipeline := &ex.pipes.lora_b_multi[int(prepared[0].b_format)]
		if err := vk.cmd_push_descriptor_ranges(command, pipeline, prepared[0].bindings[:]); err != .None {
			return lfm3_vk_lora_vk_error(err)
		}
		vk.cmd_bind_pipeline(command, pipeline)
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		vk.cmd_dispatch(command, group_x, prepared[0].b_y, u32(count), read_bytes = total_read)
	} else {
		for index in 0 ..< count {
			apply := &prepared[index]
			pipeline := &ex.pipes.lora_b[int(apply.b_format)]
			if err := vk.cmd_push_descriptor_ranges(command, pipeline, apply.bindings[:]); err != .None {
				return lfm3_vk_lora_vk_error(err)
			}
			vk.cmd_bind_pipeline(command, pipeline)
			params := apply.params
			vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
			read_bytes := u64(params.tokens) * u64(params.rank) * u64(size_of(f32)) +
				u64(params.rows) *
					u64(lfm3_vk_lora_bytes(apply.b_format, int(params.rank))) +
				u64(params.tokens) * u64(params.rows) * u64(size_of(f32))
			vk.cmd_dispatch(command, apply.b_x, apply.b_y, read_bytes = read_bytes)
		}
	}
	vk.cmd_barrier_compute_buffers(command, dst_buffers[1:dst_count])
	return .None
}

@(private)
lfm3_vk_lora_record_a :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	apply: ^LFM3_Vk_LoRA_Apply,
) -> LFM3_Vk_Error {
	pipeline := &ex.pipes.lora_a[int(apply.a_format)]
	if pipeline.pipeline == 0 {
		return .Unsupported_Device
	}
	if err := vk.cmd_push_descriptor_ranges(command, pipeline, apply.bindings[:]); err != .None {
		return lfm3_vk_lora_vk_error(err)
	}
	vk.cmd_bind_pipeline(command, pipeline)
	params := apply.params
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	read_bytes := u64(params.tokens) * u64(params.cols) * u64(size_of(f32)) +
		u64(params.rank) * u64(lfm3_vk_lora_bytes(apply.a_format, int(params.cols)))
	vk.cmd_dispatch(command, apply.a_groups, read_bytes = read_bytes)
	return .None
}

// lfm3_vk_lora_prepare_fused_b prepares a single-token LoRA target whose B
// delta will be consumed by a fused downstream kernel instead of a separate B
// dispatch. It returns fused=false for missing adapters and unsupported
// geometries so callers keep the general A/B path.
@(private)
lfm3_vk_lora_prepare_fused_b :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	item: LFM3_Vk_LoRA_Item,
	pipelines: ^[vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	max_rank: int,
) -> (apply: LFM3_Vk_LoRA_Apply, fused: bool, err: LFM3_Vk_Error) {
	if !lfm3_vk_lora_active(ex) || item.tokens != 1 {
		return {}, false, .None
	}
	pair, found := ex.lora.pairs[item.name]
	if !found || pair.rank <= 0 || pair.rank > max_rank ||
	   pipelines[int(pair.b_format)].pipeline == 0 ||
	   (pair.b_offset & 3) != 0 || (pair.b_stride & 3) != 0 {
		return {}, false, .None
	}
	prepared, ok, prepare_err := lfm3_vk_lora_prepare(ex, command, item, 0)
	if prepare_err != .None {
		return {}, false, prepare_err
	}
	if !ok {
		return {}, false, .None
	}
	return prepared, true, .None
}

// lfm3_vk_dispatch_in_proj_conv_lora runs the fused Q4_K ShortConv in_proj and
// conv decode kernel with the adapter B delta folded before the conv.
@(private)
lfm3_vk_dispatch_in_proj_conv_lora :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer: ^LFM3_Vk_Layer,
	apply: ^LFM3_Vk_LoRA_Apply,
) -> LFM3_Vk_Error {
	pipeline := &ex.pipes.in_proj_conv_lora[int(apply.b_format)]
	if pipeline.pipeline == 0 {
		return .Unsupported_Device
	}
	plan, groups := lfm3_vk_in_proj_conv_plan(
		ex.cfg.embedding_length,
		layer.shortconv_in_proj.cols,
		ex.cfg.shortconv_l_cache,
		ex.ctx.caps.subgroup_size,
	)
	params := LFM3_Vk_In_Proj_Conv_LoRA_Params{
		d_inner            = plan.d_inner,
		k                  = plan.k,
		lanes_per_row_log2 = plan.lanes_per_row_log2,
		l_cache            = plan.l_cache,
		b_offset           = apply.params.b_offset,
		b_stride           = apply.params.b_stride,
		rank               = apply.params.rank,
		tmp_offset         = apply.params.tmp_offset,
		scale              = apply.params.scale,
	}
	bindings := [7]vk.Buffer_Range{
		lfm3_vk_gpu_slice(ex, layer.shortconv_in_proj),
		lfm3_vk_gpu_slice(ex, ex.acts.h),
		lfm3_vk_gpu_slice(ex, ex.acts.q),
		lfm3_vk_gpu_slice(ex, layer.conv_state),
		lfm3_vk_gpu_slice(ex, layer.shortconv_conv),
		{buffer = &ex.lora.storage, offset = 0, size = ex.lora.storage.size},
		{buffer = &ex.lora.tmp, offset = 0, size = ex.lora.tmp.size},
	}
	if err := vk.cmd_push_descriptor_ranges(command, pipeline, bindings[:]); err != .None {
		return lfm3_vk_lora_vk_error(err)
	}
	vk.cmd_bind_pipeline(command, pipeline)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	read_bytes := layer.shortconv_in_proj.bytes + layer.shortconv_conv.bytes +
		u64(3) * u64(params.d_inner) * u64(params.b_stride)
	lfm3_vk_dispatch_gemv(ex, command, groups, read_bytes)
	return .None
}

// lfm3_vk_lora_gate_up_fused applies the gate/up LoRA A stage and folds the B
// deltas into the fused Q4_K gate/up + SwiGLU decode dispatch. It returns false
// when the adapter pair geometry cannot share that kernel, leaving the caller
// to use the general A/B path.
@(private)
lfm3_vk_lora_gate_up_fused :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer: ^LFM3_Vk_Layer,
	layer_index: int,
	gate_lora, up_lora: bool,
) -> (applied: bool, err: LFM3_Vk_Error) {
	if !lfm3_vk_lora_active(ex) || (!gate_lora && !up_lora) {
		return false, .None
	}
	names: [2][64]u8
	gate_item := LFM3_Vk_LoRA_Item{
		name       = lfm3_vk_lora_name(names[0][:], layer_index, "ffn_gate.weight"),
		src_buf    = &ex.act_buffer,
		src_offset = ex.acts.h2.offset,
		src_stride = ex.acts.h2.cols,
		dst_buf    = &ex.act_buffer,
		dst_offset = ex.acts.gate.offset,
		dst_stride = ex.acts.gate.cols,
		tokens     = 1,
		overwrite  = true,
	}
	up_item := LFM3_Vk_LoRA_Item{
		name       = lfm3_vk_lora_name(names[1][:], layer_index, "ffn_up.weight"),
		src_buf    = &ex.act_buffer,
		src_offset = ex.acts.h2.offset,
		src_stride = ex.acts.h2.cols,
		dst_buf    = &ex.act_buffer,
		dst_offset = ex.acts.up.offset,
		dst_stride = ex.acts.up.cols,
		tokens     = 1,
		overwrite  = true,
	}
	gate_apply, gate_found, gate_err := lfm3_vk_lora_prepare(ex, command, gate_item, 0)
	if gate_err != .None {
		return false, gate_err
	}
	up_apply, up_found, up_err := lfm3_vk_lora_prepare(ex, command, up_item, 1)
	if up_err != .None {
		return false, up_err
	}
	if !gate_found && !up_found {
		return false, .None
	}
	b_format := gate_found ? gate_apply.b_format : up_apply.b_format
	rank := gate_found ? gate_apply.params.rank : up_apply.params.rank
	if ex.pipes.gate_up_lora[int(b_format)].pipeline == 0 {
		return false, .None
	}
	if gate_found {
		p := gate_apply.params
		if p.tokens != 1 || p.rows != u32(layer.ffn_gate.rows) || p.rank != rank ||
		   gate_apply.b_format != b_format || (p.b_offset & 3) != 0 || (p.b_stride & 3) != 0 {
			return false, .None
		}
	}
	if up_found {
		p := up_apply.params
		if p.tokens != 1 || p.rows != u32(layer.ffn_up.rows) || p.rank != rank ||
		   up_apply.b_format != b_format || (p.b_offset & 3) != 0 || (p.b_stride & 3) != 0 {
			return false, .None
		}
	}
	if gate_found && up_found && gate_apply.params.rows != up_apply.params.rows {
		return false, .None
	}
	multi_a := false
	if gate_found && up_found && gate_apply.a_format == up_apply.a_format &&
	   ex.pipes.lora_a_multi[int(gate_apply.a_format)].pipeline != 0 {
		a := gate_apply.params
		b := up_apply.params
		a_row_bytes := u64(lfm3_vk_lora_bytes(gate_apply.a_format, int(a.cols)))
		multi_a = a_row_bytes > 0 && a.tokens == b.tokens && a.cols == b.cols && a.rank == b.rank &&
			a.src_offset == b.src_offset && a.src_stride == b.src_stride &&
			a.tmp_stride == b.tmp_stride &&
			u64(a.a_stride) == a_row_bytes &&
			u64(b.a_stride) == a_row_bytes &&
			gate_apply.bindings[2].buffer == up_apply.bindings[2].buffer
	}
	if multi_a {
		a := gate_apply.params
		b := up_apply.params
		params := LFM3_Vk_LoRA_Multi_A_Params{
			tokens     = a.tokens,
			cols       = a.cols,
			rank       = a.rank,
			src_offset = a.src_offset,
			src_stride = a.src_stride,
			tmp_stride = a.tmp_stride,
			count      = 2,
			a_off0     = a.a_offset,
			a_off1     = b.a_offset,
			tmp_off0   = a.tmp_offset,
			tmp_off1   = b.tmp_offset,
		}
		pipeline := &ex.pipes.lora_a_multi[int(gate_apply.a_format)]
		if push_err := vk.cmd_push_descriptor_ranges(command, pipeline, gate_apply.bindings[:]); push_err != .None {
			return false, lfm3_vk_lora_vk_error(push_err)
		}
		vk.cmd_bind_pipeline(command, pipeline)
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		a_row_bytes := u64(lfm3_vk_lora_bytes(gate_apply.a_format, int(a.cols)))
		read_bytes := u64(a.tokens) * u64(a.cols) * u64(size_of(f32)) +
			u64(a.rank) * a_row_bytes +
			u64(b.tokens) * u64(b.cols) * u64(size_of(f32)) +
			u64(b.rank) * a_row_bytes
		vk.cmd_dispatch(command, gate_apply.a_groups, 2, read_bytes = read_bytes)
	} else {
		if gate_found {
			if record_err := lfm3_vk_lora_record_a(ex, command, &gate_apply); record_err != .None {
				return false, record_err
			}
		}
		if up_found {
			if record_err := lfm3_vk_lora_record_a(ex, command, &up_apply); record_err != .None {
				return false, record_err
			}
		}
	}
	tmp_buffers := [1]^vk.Buffer{&ex.lora.tmp}
	vk.cmd_barrier_compute_buffers(command, tmp_buffers[:])
	params := LFM3_Vk_Gate_Up_LoRA_Params{
		n                  = u32(layer.ffn_gate.rows),
		k                  = u32(layer.ffn_gate.cols),
		output_offset      = 0,
		lanes_per_row_log2 = u32(lfm3_vk_gemv_lanes_log2(layer.ffn_gate.cols, ex.ctx.caps.subgroup_size)),
		gate_active        = gate_found ? 1 : 0,
		up_active          = up_found ? 1 : 0,
		gate_b_offset      = gate_apply.params.b_offset,
		up_b_offset        = up_apply.params.b_offset,
		b_stride           = gate_found ? gate_apply.params.b_stride : up_apply.params.b_stride,
		rank               = rank,
		gate_tmp_offset    = gate_apply.params.tmp_offset,
		up_tmp_offset      = up_apply.params.tmp_offset,
		gate_scale         = gate_apply.params.scale,
		up_scale           = up_apply.params.scale,
		use_b_delta        = 1,
	}
	if dispatch_err := lfm3_vk_dispatch_gate_up_lora(ex, command, layer, params, b_format); dispatch_err != .None {
		return false, dispatch_err
	}
	return true, .None
}

@(private)
lfm3_vk_dispatch_gate_up_lora_fallback :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer: ^LFM3_Vk_Layer,
	layer_index: int,
	gate_lora, up_lora: bool,
) -> LFM3_Vk_Error {
	b_format := vk.LoRA_Delta_Format.F16
	name_buf: [64]u8
	if pair, found := ex.lora.pairs[lfm3_vk_lora_name(name_buf[:], layer_index, "ffn_gate.weight")]; found {
		b_format = pair.b_format
	} else if up_pair, up_found := ex.lora.pairs[lfm3_vk_lora_name(name_buf[:], layer_index, "ffn_up.weight")]; up_found {
		b_format = up_pair.b_format
	}
	params := LFM3_Vk_Gate_Up_LoRA_Params{
		n                  = u32(layer.ffn_gate.rows),
		k                  = u32(layer.ffn_gate.cols),
		output_offset      = 0,
		lanes_per_row_log2 = u32(lfm3_vk_gemv_lanes_log2(layer.ffn_gate.cols, ex.ctx.caps.subgroup_size)),
		gate_delta_offset  = u32(ex.acts.gate.offset),
		up_delta_offset    = u32(ex.acts.up.offset),
		gate_active        = gate_lora ? 1 : 0,
		up_active          = up_lora ? 1 : 0,
		use_b_delta        = 0,
	}
	return lfm3_vk_dispatch_gate_up_lora(ex, command, layer, params, b_format)
}

@(private)
lfm3_vk_apply_lora_buffers :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	name: string,
	src_buf: ^vk.Buffer,
	src_offset_bytes: u64,
	src_stride: int,
	dst_buf: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_stride: int,
	tokens: int,
) -> LFM3_Vk_Error {
	items := [1]LFM3_Vk_LoRA_Item{
		{
			name        = name,
			src_buf     = src_buf,
			src_offset  = src_offset_bytes,
			src_stride  = src_stride,
			dst_buf     = dst_buf,
			dst_offset  = dst_offset_bytes,
			dst_stride  = dst_stride,
			tokens      = tokens,
		},
	}
	return lfm3_vk_apply_lora_batch(ex, command, items[:])
}

@(private)
lfm3_vk_lora_item :: proc(
	ex: ^LFM3_Vk_Executor,
	name: string,
	src, dst: Gpu_Tensor,
	tokens: int,
) -> LFM3_Vk_LoRA_Item {
	return {
		name       = name,
		src_buf    = &ex.act_buffer,
		src_offset = src.offset,
		src_stride = src.cols,
		dst_buf    = &ex.act_buffer,
		dst_offset = dst.offset,
		dst_stride = dst.cols,
		tokens     = tokens,
	}
}

@(private)
lfm3_vk_apply_lora :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	name: string,
	src, dst, weight: Gpu_Tensor,
	tokens: int,
) -> LFM3_Vk_Error {
	_ = weight
	return lfm3_vk_apply_lora_buffers(
		ex, command, name,
		&ex.act_buffer, src.offset, src.cols,
		&ex.act_buffer, dst.offset, dst.cols,
		tokens,
	)
}

@(private)
lfm3_vk_apply_lora_item :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	item: LFM3_Vk_LoRA_Item,
	applied: ^bool = nil,
) -> LFM3_Vk_Error {
	items := [1]LFM3_Vk_LoRA_Item{item}
	return lfm3_vk_apply_lora_batch(ex, command, items[:], applied)
}

// lfm3_vk_record_trunk records every layer of one batch, from the first
// layer's attention norm to the last layer's fused residual tail, with the
// barrier that publishes the tail's writes. The embedding output must already
// be published.
//
// Each barrier orders a true read-after-write: the decode trunk is one strict
// chain (h -> mixer -> m -> mid norm -> h2 -> FFN -> m2 -> tail norm -> h), and
// the independent dispatches (q / k / v / gate, and gate / up on the batched
// path) already share a single barrier. `lfm3_vk_record` and the greedy chain
// both record through here, so their dispatch streams cannot drift apart.
// lfm3_vk_capture_prefill_taps configures optional target hidden-state tap
// capture for subsequent `lfm3_vk_forward_batch` calls. Pass an empty
// `tap_layers` slice or zero `tap_buffer` to disable capture. `tap_buffer` is
// caller-owned and must hold `[max_tokens][len(tap_layers) * emb]` f32 values.
lfm3_vk_capture_prefill_taps :: proc(
	ex: ^LFM3_Vk_Executor,
	tap_layers: []i32,
	tap_buffer: vk.Buffer,
	token_offset: int,
	max_tokens: int,
) {
	if ex == nil {
		return
	}
	ex.tap_layers = tap_layers
	ex.tap_buffer = tap_buffer
	ex.tap_token_offset = token_offset
	ex.tap_max_tokens = max_tokens
	ex.recorded_slot = -1
}

// lfm3_vk_record_layer_taps copies `ex.acts.x_a` rows into `tap_buffer` at
// layout `[token][tap_idx][emb]` for every entry in `tap_layers` matching
// `layer_index`.
@(private)
lfm3_vk_record_layer_taps :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer_index: int,
	tokens: int,
	tap_layers: []i32,
	tap_buffer: vulkan.Buffer,
	token_offset: int,
	max_tokens: int,
) {
	if len(tap_layers) == 0 || tap_buffer == 0 || tokens <= 0 {
		return
	}
	copy_tokens := min(tokens, max_tokens - token_offset)
	if copy_tokens <= 0 {
		return
	}
	matched := false
	for tap_layer in tap_layers {
		if int(tap_layer) == layer_index {
			matched = true
			break
		}
	}
	if !matched {
		return
	}
	num_taps := len(tap_layers)
	row_bytes := u64(ex.cfg.embedding_length) * u64(size_of(f32))
	to_transfer := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &to_transfer, 0, nil, 0, nil)
	regions: [64]vulkan.BufferCopy
	region_count := 0
	for tap_layer, tap_idx in tap_layers {
		if int(tap_layer) != layer_index {
			continue
		}
		for t in 0 ..< copy_tokens {
			regions[region_count] = vulkan.BufferCopy {
				srcOffset = vulkan.DeviceSize(ex.acts.x_a.offset + u64(t) * row_bytes),
				dstOffset = vulkan.DeviceSize(u64((token_offset + t) * num_taps + tap_idx) * row_bytes),
				size      = vulkan.DeviceSize(row_bytes),
			}
			region_count += 1
			if region_count == len(regions) {
				vulkan.CmdCopyBuffer(command.buffer, ex.act_buffer.handle, tap_buffer, u32(region_count), &regions[0])
				region_count = 0
			}
		}
	}
	if region_count > 0 {
		vulkan.CmdCopyBuffer(command.buffer, ex.act_buffer.handle, tap_buffer, u32(region_count), &regions[0])
	}
	from_transfer := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &from_transfer, 0, nil, 0, nil)
}

@(private)
lfm3_vk_record_trunk :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command, tokens, pos: int, first_layer := 0, end_layer := -1) -> LFM3_Vk_Error {
	cfg := &ex.cfg
	ff := cfg.feed_forward_length

	last_layer := end_layer < 0 ? cfg.block_count : end_layer
	// Decode records whole tokens. The chain budget bounds how many by measured time.
	layer_cap := tokens > 1 ? vk.MAX_LAYERS_PER_SUBMIT : 0
	for layer_index in first_layer ..< last_layer {
		vk.cmd_record_layer(command, cap = layer_cap, label = "lfm3")
		layer := &ex.layers[layer_index]
		in_proj_lora := lfm3_vk_lora_targets(ex, layer_index, "shortconv.in_proj.weight")
		gate_lora := lfm3_vk_lora_targets(ex, layer_index, "ffn_gate.weight")
		up_lora := lfm3_vk_lora_targets(ex, layer_index, "ffn_up.weight")
		name_buf: [64]u8

		// h = rms_norm(x, attn_norm) of the first layer; the fused tail of every
		// layer already produced the following layer's `h`.
		if layer_index == 0 {
			lfm3_vk_profile_begin(ex, command, .Norm)
			lfm3_vk_dispatch_norm(ex, command, layer.ds_norm, tokens)
			lfm3_vk_profile_end(ex, command)
			vk.cmd_barrier_compute(command)
		}

		switch layer.kind {
		case .ShortConv:
			in_proj_handled := false
			if tokens == 1 && layer.has_fused_in_proj_conv && in_proj_lora {
				in_item := lfm3_vk_lora_item(
					ex,
					lfm3_vk_lora_name(name_buf[:], layer_index, "shortconv.in_proj.weight"),
					ex.acts.h, ex.acts.bcx, tokens,
				)
				apply, fused, err := lfm3_vk_lora_prepare_fused_b(
					ex, command, in_item, &ex.pipes.in_proj_conv_lora, int(max(u32)),
				)
				err or_return
				if fused &&
				   int(apply.params.rows) == layer.shortconv_in_proj.rows &&
				   int(apply.params.cols) == layer.shortconv_in_proj.cols {
					lfm3_vk_profile_begin(ex, command, .Qkv)
					lfm3_vk_lora_record_a(ex, command, &apply) or_return
					lfm3_vk_profile_end(ex, command)
					tmp_buffers := [1]^vk.Buffer{&ex.lora.tmp}
					vk.cmd_barrier_compute_buffers(command, tmp_buffers[:])
					lfm3_vk_profile_begin(ex, command, .Shortconv)
					lfm3_vk_dispatch_in_proj_conv_lora(ex, command, layer, &apply) or_return
					lfm3_vk_profile_end(ex, command)
					vk.cmd_barrier_compute(command)
					in_proj_handled = true
				}
			}
			if !in_proj_handled && tokens == 1 && layer.has_fused_in_proj_conv && !in_proj_lora {
				// in_proj and the per-channel conv in one dispatch.
				lfm3_vk_profile_begin(ex, command, .Qkv)
				lfm3_vk_dispatch_in_proj_conv(ex, command, layer)
				lfm3_vk_profile_end(ex, command)
				vk.cmd_barrier_compute(command)
			} else if !in_proj_handled {
				lfm3_vk_profile_begin(ex, command, .Qkv)
				lfm3_vk_dispatch_matmul(ex, command, layer.ds_in_proj_g, layer.ds_in_proj_m, layer.shortconv_in_proj, tokens)
				in_proj_lora_applied: bool
				lfm3_vk_apply_lora_item(
					ex, command,
					lfm3_vk_lora_item(
						ex,
						lfm3_vk_lora_name(name_buf[:], layer_index, "shortconv.in_proj.weight"),
						ex.acts.h, ex.acts.bcx, tokens,
					),
					&in_proj_lora_applied,
				) or_return
				lfm3_vk_profile_end(ex, command)
				if !in_proj_lora_applied {
					vk.cmd_barrier_compute(command)
				}

				lfm3_vk_profile_begin(ex, command, .Shortconv)
				lfm3_vk_dispatch_conv(ex, command, layer.ds_conv, tokens)
				lfm3_vk_profile_end(ex, command)
				vk.cmd_barrier_compute(command)
			}

			lfm3_vk_profile_begin(ex, command, .Qkv)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_out_proj_g, layer.ds_out_proj_m, layer.shortconv_out_proj, tokens)
			out_proj_lora_applied: bool
			lfm3_vk_apply_lora_item(
				ex,
				command,
				lfm3_vk_lora_item(
					ex,
					lfm3_vk_lora_name(name_buf[:], layer_index, "shortconv.out_proj.weight"),
					ex.acts.q, ex.acts.m, tokens,
				),
				&out_proj_lora_applied,
			) or_return
			lfm3_vk_profile_end(ex, command)
			if !out_proj_lora_applied {
				vk.cmd_barrier_compute(command)
			}
		case .Full_Attn, .SWA_Attn:
			// q, k, v and the gate are independent: one barrier covers all four.
			lfm3_vk_profile_begin(ex, command, .Qkv)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_q_g, layer.ds_q_m, layer.attn_q, tokens)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_k_g, layer.ds_k_m, layer.attn_k, tokens)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_v_g, layer.ds_v_m, layer.attn_v, tokens)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_gate_g, layer.ds_gate_m, layer.attn_gate, tokens)
			attn_names: [4][64]u8
			attn_lora := [4]LFM3_Vk_LoRA_Item{
				lfm3_vk_lora_item(
					ex, lfm3_vk_lora_name(attn_names[0][:], layer_index, "attn_q.weight"),
					ex.acts.h, ex.acts.q, tokens,
				),
				lfm3_vk_lora_item(
					ex, lfm3_vk_lora_name(attn_names[1][:], layer_index, "attn_k.weight"),
					ex.acts.h, ex.acts.k, tokens,
				),
				lfm3_vk_lora_item(
					ex, lfm3_vk_lora_name(attn_names[2][:], layer_index, "attn_v.weight"),
					ex.acts.h, ex.acts.v, tokens,
				),
				lfm3_vk_lora_item(
					ex, lfm3_vk_lora_name(attn_names[3][:], layer_index, "attn_gate.weight"),
					ex.acts.h, ex.acts.attn_gate, tokens,
				),
			}
			attn_lora_applied: bool
			lfm3_vk_apply_lora_batch(ex, command, attn_lora[:], &attn_lora_applied) or_return
			lfm3_vk_profile_end(ex, command)
			if !attn_lora_applied {
				vk.cmd_barrier_compute(command)
			}

			// Single-token decode folds QK norm, RoPE and the KV store into the
			// attention dispatch, split or not and in every KV cache format: one
			// dispatch and one barrier fewer per layer.
			split_min := LFM3_VK_ATTN_SWA_MIN_KEYS if layer.kind == .SWA_Attn else LFM3_VK_ATTN_SPLIT_MIN_KEYS
			split_attn := tokens == 1 && pos + 1 >= split_min && lfm3_vk_attn_split_layer(ex, layer)
			fused_attn := !ex.unfused_qk_attn && lfm3_vk_attn_fused_ok(cfg, tokens)
			if !fused_attn {
				lfm3_vk_profile_begin(ex, command, .Qk_Norm_Rope)
				lfm3_vk_dispatch_qk_norm(ex, command, layer, tokens, pos)
				lfm3_vk_profile_end(ex, command)
				vk.cmd_barrier_compute(command)
			}

			lfm3_vk_profile_begin(ex, command, .Attn)
			// Use tiled Flash-Attention when its selected variant is legal. The
			// batch-aware decode kernel remains the constrained-device fallback.
			if tokens > 1 && lfm3_vk_attn_prefill_ok(ex, cfg) {
				lfm3_vk_dispatch_attn_prefill(ex, command, layer, tokens, pos)
			} else if split_attn {
				lfm3_vk_dispatch_attn_split(ex, command, layer, pos, fused = fused_attn)
			} else {
				lfm3_vk_dispatch_attn(ex, command, layer, tokens, pos, fused_attn)
			}
			lfm3_vk_profile_end(ex, command)
			vk.cmd_barrier_compute(command)

			lfm3_vk_profile_begin(ex, command, .Qkv)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_attn_out_g, layer.ds_attn_out_m, layer.attn_output, tokens)
			attn_out_lora_applied: bool
			lfm3_vk_apply_lora_item(
				ex,
				command,
				lfm3_vk_lora_item(
					ex,
					lfm3_vk_lora_name(name_buf[:], layer_index, "attn_output.weight"),
					ex.acts.attn_out, ex.acts.m, tokens,
				),
				&attn_out_lora_applied,
			) or_return
			lfm3_vk_profile_end(ex, command)
			if !attn_out_lora_applied {
				vk.cmd_barrier_compute(command)
			}
		}

		// Post attention norm, attention residual and FFN norm in one dispatch.
		lfm3_vk_profile_begin(ex, command, .Norm)
		lfm3_vk_dispatch_res_norm(
			ex,
			command,
			layer.ds_res_mid,
			tokens,
			layer.has_post_attention_norm,
			true,
		)
		lfm3_vk_profile_end(ex, command)
		vk.cmd_barrier_compute(command)

		// One dispatch for gate, up and SwiGLU on the single-token path; the
		// tiled GEMMs and the separate SwiGLU kernel otherwise.
		lfm3_vk_profile_begin(ex, command, .Ffn_Gate_Up)
		if tokens == 1 && layer.has_fused_gate_up && !gate_lora && !up_lora {
			lfm3_vk_dispatch_gate_up(ex, command, layer)
		} else if tokens == 1 && layer.has_fused_gate_up && (gate_lora || up_lora) {
			fused, fused_err := lfm3_vk_lora_gate_up_fused(
				ex, command, layer, layer_index, gate_lora, up_lora,
			)
			fused_err or_return
			if !fused {
				ffn_names: [2][64]u8
				ffn_lora := [2]LFM3_Vk_LoRA_Item{
					lfm3_vk_lora_item(
						ex, lfm3_vk_lora_name(ffn_names[0][:], layer_index, "ffn_gate.weight"),
						ex.acts.h2, ex.acts.gate, tokens,
					),
					lfm3_vk_lora_item(
						ex, lfm3_vk_lora_name(ffn_names[1][:], layer_index, "ffn_up.weight"),
						ex.acts.h2, ex.acts.up, tokens,
					),
				}
				ffn_lora[0].overwrite = true
				ffn_lora[1].overwrite = true
				ffn_lora_applied: bool
				lfm3_vk_apply_lora_batch(ex, command, ffn_lora[:], &ffn_lora_applied) or_return
				if ffn_lora_applied {
					lfm3_vk_dispatch_gate_up_lora_fallback(
						ex, command, layer, layer_index, gate_lora, up_lora,
					) or_return
				} else {
					lfm3_vk_dispatch_matmul(ex, command, layer.ds_ffn_gate_g, layer.ds_ffn_gate_m, layer.ffn_gate, tokens)
					lfm3_vk_dispatch_matmul(ex, command, layer.ds_ffn_up_g, layer.ds_ffn_up_m, layer.ffn_up, tokens)
					vk.cmd_barrier_compute(command)
					lfm3_vk_dispatch_swiglu(ex, command, layer.ds_swiglu, tokens * ff)
				}
			}
		} else if !gate_lora && !up_lora && lfm3_vk_dispatch_gemm_gate_up(ex, command, layer, tokens) {
			// Fused small-M gate + up + SwiGLU directly into acts.buf.
		} else {
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_ffn_gate_g, layer.ds_ffn_gate_m, layer.ffn_gate, tokens)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_ffn_up_g, layer.ds_ffn_up_m, layer.ffn_up, tokens)
			ffn_names: [2][64]u8
			ffn_lora := [2]LFM3_Vk_LoRA_Item{
				lfm3_vk_lora_item(
					ex, lfm3_vk_lora_name(ffn_names[0][:], layer_index, "ffn_gate.weight"),
					ex.acts.h2, ex.acts.gate, tokens,
				),
				lfm3_vk_lora_item(
					ex, lfm3_vk_lora_name(ffn_names[1][:], layer_index, "ffn_up.weight"),
					ex.acts.h2, ex.acts.up, tokens,
				),
			}
			ffn_lora_applied: bool
			lfm3_vk_apply_lora_batch(ex, command, ffn_lora[:], &ffn_lora_applied) or_return
			if !ffn_lora_applied {
				vk.cmd_barrier_compute(command)
			}
			lfm3_vk_dispatch_swiglu(ex, command, layer.ds_swiglu, tokens * ff)
		}
		lfm3_vk_profile_end(ex, command)
		vk.cmd_barrier_compute(command)

		lfm3_vk_profile_begin(ex, command, .Ffn_Down)
		lfm3_vk_dispatch_matmul(
			ex,
			command,
			layer.ds_ffn_down_g,
			layer.ds_ffn_down_m,
			layer.ffn_down,
			tokens,
			layer.ds_ffn_down_s,
		)
		ffn_down_lora_applied: bool
		lfm3_vk_apply_lora_item(
			ex,
			command,
			lfm3_vk_lora_item(
				ex,
				lfm3_vk_lora_name(name_buf[:], layer_index, "ffn_down.weight"),
				ex.acts.buf, ex.acts.m2, tokens,
			),
			&ffn_down_lora_applied,
		) or_return
		lfm3_vk_profile_end(ex, command)
		if !ffn_down_lora_applied {
			vk.cmd_barrier_compute(command)
		}

		// Post FFN norm, FFN residual and the next layer's attention norm.
		lfm3_vk_profile_begin(ex, command, .Norm)
		lfm3_vk_dispatch_res_norm(
			ex,
			command,
			layer.ds_res_tail,
			tokens,
			layer.has_post_ffw_norm,
			layer_index + 1 < cfg.block_count,
		)
		lfm3_vk_profile_end(ex, command)
		vk.cmd_barrier_compute(command)
		if len(ex.tap_layers) > 0 && ex.tap_buffer.handle != 0 {
			lfm3_vk_record_layer_taps(
				ex, command, layer_index, tokens,
				ex.tap_layers, ex.tap_buffer.handle, ex.tap_token_offset, ex.tap_max_tokens,
			)
		}
	}
	return .None
}

// lfm3_vk_record_head records the final RMSNorm of the bound hidden row and
// the LM head into the device logits.
@(private)
lfm3_vk_record_head :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command) -> LFM3_Vk_Error {
	lfm3_vk_profile_begin(ex, command, .Norm)
	lfm3_vk_dispatch_norm(ex, command, ex.ds_final_norm, 1)
	lfm3_vk_profile_end(ex, command)
	vk.cmd_barrier_compute(command)

	lfm3_vk_profile_begin(ex, command, .Lm_Head)
	kernel, supported := lfm3_vk_kernel(ex.output.dtype)
	ensure(supported, "LM head dtype has no LFM3 kernel")
	pipeline := lfm3_vk_gemv_pipeline(ex, kernel)
	params, groups := lfm3_vk_dense_plan(ex.output, ex.ctx.caps.subgroup_size)
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, ex.ds_lm_head)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	lfm3_vk_dispatch_gemv(ex, command, groups, ex.output.bytes)
	lfm3_vk_apply_lora_buffers(
		ex, command, "output.weight",
		&ex.act_buffer, ex.acts.lm_in.offset, ex.cfg.embedding_length,
		&ex.logits_buffer, 0, ex.cfg.vocab_size,
		1,
	) or_return
	lfm3_vk_profile_end(ex, command)
	return .None
}

// lfm3_vk_record_score norms `rows` hidden rows through `norm_set` into the
// scorer's rows, projects them through the LM head and copies the logits to the
// host-visible staging buffer.
@(private)
lfm3_vk_record_score :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command, norm_set: vulkan.DescriptorSet, rows: int) -> LFM3_Vk_Error {
	lfm3_vk_profile_begin(ex, command, .Norm)
	lfm3_vk_dispatch_norm(ex, command, norm_set, rows)
	lfm3_vk_profile_end(ex, command)
	vk.cmd_barrier_compute(command)

	lfm3_vk_profile_begin(ex, command, .Lm_Head)
	lfm3_vk_dispatch_matmul(ex, command, ex.ds_score_head, ex.ds_score_head, ex.output, rows)
	lfm3_vk_apply_lora_buffers(
		ex, command, "output.weight",
		&ex.act_buffer, ex.score_rows.offset, ex.cfg.embedding_length,
		&ex.score_logits, 0, ex.cfg.vocab_size,
		rows,
	) or_return
	lfm3_vk_profile_end(ex, command)

	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &barrier, 0, nil, 0, nil)
	copy := vulkan.BufferCopy {
		size = vulkan.DeviceSize(rows) * vulkan.DeviceSize(ex.cfg.vocab_size) * vulkan.DeviceSize(size_of(f32)),
	}
	vulkan.CmdCopyBuffer(command.buffer, ex.score_logits.handle, ex.score_staging.handle, 1, &copy)
	vk.cmd_barrier_host_read(command)
	return .None
}

// lfm3_vk_record records the whole forward pass of one batch into `command`.
//
// `compute_last_logits` runs the final norm and the LM head for the last
// token row; `run_argmax` additionally reduces those logits on the device so the
// caller only downloads the argmax candidates.
@(private)
lfm3_vk_record :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	tokens: int,
	pos: int,
	compute_last_logits: bool,
	run_argmax: bool = false,
	score_rows: int = 0,
	first_layer: int = 0,
	end_layer: int = -1,
	compute_last_hidden: bool = false,
) -> LFM3_Vk_Error {
	cfg := &ex.cfg
	last_layer := end_layer < 0 ? cfg.block_count : end_layer

	if ex.profile.enabled && first_layer == 0 {
		ex.profile.slots_used = 0
		ex.profile.open = false
		vk.cmd_reset_timestamps(command, &ex.profile.queries)
	}

	if first_layer == 0 {
		lfm3_vk_profile_begin(ex, command, .Embed)
		lfm3_vk_dispatch_embed(ex, command, tokens)
		lfm3_vk_profile_end(ex, command)
		if len(ex.overlay_regions) > 0 && ex.overlay_tokens == tokens && ex.overlay_pos == pos {
			lfm3_vk_record_overlay(ex, command)
		}
		vk.cmd_barrier_compute(command)
	} else {
		// Order this prefill slice after the previous slice's compute writes
		// when slices are double-buffered on the same queue.
		vk.cmd_barrier_compute(command)
	}

	lfm3_vk_record_trunk(ex, command, tokens, pos, first_layer, last_layer) or_return
	if last_layer < cfg.block_count {
		return .None
	}

	if score_rows > 0 {
		// All-rows scoring: norm the whole batch, then project every row.
		return lfm3_vk_record_score(ex, command, ex.ds_score_norm, score_rows)
	}

	if !compute_last_logits {
		// Audio slots need only the post-norm hidden row; skip the 128k-token
		// LM head GEMV and its readback.
		if compute_last_hidden && ex.copy_hidden && ex.hidden_buffer.handle != 0 {
			lfm3_vk_profile_begin(ex, command, .Norm)
			lfm3_vk_dispatch_norm(ex, command, ex.ds_final_norm, 1)
			lfm3_vk_profile_end(ex, command)
			vk.cmd_barrier_compute(command)
			barrier := vulkan.MemoryBarrier {
				sType         = .MEMORY_BARRIER,
				srcAccessMask = {.SHADER_WRITE},
				dstAccessMask = {.TRANSFER_READ},
			}
			vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &barrier, 0, nil, 0, nil)
			hidden := vulkan.BufferCopy {
				srcOffset = vulkan.DeviceSize(ex.acts.lm_in.offset),
				size      = vulkan.DeviceSize(ex.cfg.embedding_length) * vulkan.DeviceSize(size_of(f32)),
			}
			vulkan.CmdCopyBuffer(command.buffer, ex.act_buffer.handle, ex.hidden_buffer.handle, 1, &hidden)
			vk.cmd_barrier_host_read(command)
		}
		return .None
	}

	lfm3_vk_record_head(ex, command) or_return

	if run_argmax {
		vk.cmd_barrier_compute(command)
		lfm3_vk_profile_begin(ex, command, .Argmax)
		lfm3_vk_dispatch_argmax(ex, command)
		lfm3_vk_profile_end(ex, command)
		vk.cmd_barrier_host_read(command)
		return .None
	}

	// Publish the logits for the host: one transfer inside the same submission,
	// ordered after the LM head's shader writes.
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.COMPUTE_SHADER},
		{.TRANSFER},
		{},
		1,
		&barrier,
		0,
		nil,
		0,
		nil,
	)
	copy := vulkan.BufferCopy {
		srcOffset = 0,
		dstOffset = 0,
		size      = vulkan.DeviceSize(ex.cfg.vocab_size) * vulkan.DeviceSize(size_of(f32)),
	}
	vulkan.CmdCopyBuffer(command.buffer, ex.logits_buffer.handle, ex.logits_staging.handle, 1, &copy)
	if ex.copy_hidden && ex.hidden_buffer.handle != 0 {
		hidden := vulkan.BufferCopy {
			srcOffset = vulkan.DeviceSize(ex.acts.lm_in.offset),
			size      = vulkan.DeviceSize(ex.cfg.embedding_length) * vulkan.DeviceSize(size_of(f32)),
		}
		vulkan.CmdCopyBuffer(command.buffer, ex.act_buffer.handle, ex.hidden_buffer.handle, 1, &hidden)
	}
	vk.cmd_barrier_host_read(command)
	return .None
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

// lfm3_vk_reset clears ShortConv history. A fresh sequence writes every
// visible KV row before reading it.
//
// A pre-recorded step belongs to the old sequence's positions, so the prediction
// is dropped here; `lfm3_vk_cmd_begin` discards the abandoned recording
// before starting the next one.
lfm3_vk_reset :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	lfm3_vk_reset_sequence(ex) or_return
	// Only ShortConv histories need zeroing; every visible KV row of a new
	// sequence is written before attention reads it, and the KV cache keeps its
	// grown capacity.
	if ex.conv_bytes > 0 && vk.zero_buffer(&ex.ctx, &ex.conv_buffer) != .None {
		return .Transfer_Failed
	}
	return .None
}

// lfm3_vk_reset_sequence clears host-side sequence state without submitting the
// device-side conv zero fill, for callers that record the fill in a pass chain.
lfm3_vk_reset_sequence :: proc(ex: ^LFM3_Vk_Executor) -> LFM3_Vk_Error {
	if ex == nil || !ex.kernels_ready {
		return .Invalid_Argument
	}
	if ex.submission_failed {
		return .Submit_Failed
	}
	ex.recorded_slot = -1
	ex.recorded_pos = 0
	ex.prefill_budgets = {}
	return .None
}

@(private)
lfm3_vk_validate_forward :: proc(ex: ^LFM3_Vk_Executor, token_count, pos: int) -> LFM3_Vk_Error {
	if ex == nil || !ex.kernels_ready || token_count <= 0 {
		return .Invalid_Argument
	}
	if ex.submission_failed {
		return .Submit_Failed
	}
	if token_count > ex.max_batch {
		return .Batch_Too_Large
	}
	if pos < 0 || pos > ex.max_seq - token_count {
		return .Sequence_Too_Long
	}
	return lfm3_vk_ensure_kv_capacity(ex, pos + token_count)
}

@(private)
lfm3_vk_prefill_work :: proc(cfg: ^LFM3_Config, visible: int, score_rows: bool) -> u64 {
	width := u64(cfg.embedding_length)
	projection := width * max(u64(cfg.feed_forward_length), 3 * width)
	// Only attention layers scale with context length (e.g. 6/24 on LFM3-1.7B).
	// Weight attention by the actual fraction of attention layers so 8K+
	// prompts do not over-estimate per-token cost and halve the chunk size.
	attn_layers := 0
	for kv in cfg.head_count_kv {
		if kv > 0 {
			attn_layers += 1
		}
	}
	block_count := max(cfg.block_count, 1)
	attention := u64(cfg.head_count) * u64(cfg.key_length + cfg.value_length) * u64(visible)
	work := projection + (attention * u64(attn_layers)) / u64(block_count)
	if score_rows {
		work = max(work, width * u64(cfg.vocab_size))
	}
	return work
}

@(private)
lfm3_vk_prefill_rows :: proc(ex: ^LFM3_Vk_Executor, requested, pos: int, score_rows: bool) -> int {
	balanced := ex.ctx.low_priority
	cap_rows := balanced ? LFM3_VK_BALANCED_PREFILL_TOKENS : LFM3_VK_PERFORMANCE_PREFILL_TOKENS
	if ex.max_batch > 0 {
		cap_rows = min(cap_rows, ex.max_batch)
	}
	values := lfm3_vk_embed_values_per_block(ex.token_embd.dtype)
	blocks := (ex.cfg.embedding_length + values - 1) / values
	if limit := int(ex.ctx.caps.max_compute_workgroup_count[0]); limit > 0 && blocks > 0 {
		cap_rows = min(cap_rows, max(1, limit / blocks))
	}
	request := min(requested, cap_rows)
	policy := vk.submit_policy(balanced)
	if ex.prefill_budgets[1].policy != policy {
		seed := balanced ? vk.BALANCED_PREFILL_WORK : vk.PERFORMANCE_PREFILL_WORK
		class_max := balanced ? LFM3_VK_PREFILL_DISPATCH_WORK : vk.PERFORMANCE_PREFILL_WORK * 8
		ex.prefill_budgets = {vk.submit_budget_init(policy, seed, class_max), vk.submit_budget_init(policy, seed, class_max)}
		generation_policy := policy
		generation_policy.target_ns = balanced ? LFM3_VK_BALANCED_GENERATION_TARGET_NS : 45_000_000
		generation_seed := u64(cap_rows) * lfm3_vk_prefill_work(&ex.cfg, LFM3_VK_GENERATION_PREFILL_SEED_CONTEXT, false)
		ex.prefill_budgets[0] = vk.submit_budget_init(generation_policy, generation_seed, class_max)
	}
	work := lfm3_vk_prefill_work(&ex.cfg, pos + request, score_rows)
	return vk.submit_budget_rows(ex.prefill_budgets[int(score_rows)], request, int(ex.ctx.caps.max_compute_workgroup_count[1]), work)
}

@(private)
lfm3_vk_prepare :: proc(ex: ^LFM3_Vk_Executor, tokens: []u32, pos: int) -> LFM3_Vk_Error {
	lfm3_vk_validate_forward(ex, len(tokens), pos) or_return
	// The token id buffer is host visible and permanently mapped, so a decode
	// step only memcpys the ids: no transfer, no descriptor write.
	if ex.token_buffer.mapped == nil {
		return .Transfer_Failed
	}
	ids := (cast([^]u32)ex.token_buffer.mapped)[:len(tokens)]
	copy(ids, tokens)
	return .None
}

// lfm3_vk_recorded_matches reports whether the pre-recorded step was recorded
// for exactly this (position, forward mode); a different mode must re-record.
@(private)
lfm3_vk_recorded_matches :: proc(
	ex: ^LFM3_Vk_Executor,
	tokens, pos: int,
	compute_last_logits, run_argmax: bool,
	score_rows: int,
	compute_last_hidden := false,
) -> bool {
	return(
		tokens == 1 &&
		score_rows == 0 &&
		ex.recorded_slot >= 0 &&
		ex.recorded_verify_width == 0 &&
		ex.recorded_pos == pos &&
		ex.recorded_logits == compute_last_logits &&
		ex.recorded_argmax == run_argmax &&
		ex.recorded_hidden == compute_last_hidden &&
		(len(ex.tap_layers) == 0 || ex.tap_buffer.handle == 0)
	)
}

@(private)
lfm3_vk_prefill_slice_end :: proc(first_layer, block_count: int, layers := LFM3_VK_BALANCED_PREFILL_LAYERS) -> int {
	return min(first_layer + layers, block_count)
}

// lfm3_vk_run_step submits one step and, while it runs on the GPU, records the
// next single-token step into the other submission slot.
//
// A decode loop calls position `pos` right after `pos - 1`, so the previous call
// already recorded this step's commands: recording is about 0.13 ms of the 7.2 ms
// a token takes and it used to sit between the fence wait and the submit. A step
// that does not fit the prediction (a prefill, or a jump in position) simply
// records inline.
@(private)
lfm3_vk_run_step :: proc(
	ex: ^LFM3_Vk_Executor,
	tokens, pos: int,
	compute_last_logits, run_argmax: bool,
	score_rows: int = 0,
	prefill: bool = false,
	compute_last_hidden: bool = false,
	prerecord: bool = true,
) -> LFM3_Vk_Error {
	record_start := time.tick_now()
	slot := ex.active_slot
	if prefill {
		ex.prefill_timing[0].duration = {}
		ex.prefill_timing[1].duration = {}
		ex.recorded_slot = -1
		// Ping-pong layer slices across the two command
		// slots so the next slice is recorded and queued while the previous
		// slice is still executing on the GPU (zero GPU-idle gaps).
		overlap := !ex.profile.enabled
		prev_slot := -1
		prev_first_layer := 0
		slice_layers := LFM3_VK_BALANCED_PREFILL_LAYERS
		if score_rows == 0 {
			slice_layers = ex.ctx.low_priority ? LFM3_VK_BALANCED_GENERATION_LAYERS : LFM3_VK_WIDE_PREFILL_LAYERS
		}
		slice_layers = vk.cmd_slice_layers(ex.cfg.block_count, slice_layers, ex.cfg.block_count)
		for first_layer := 0; first_layer < ex.cfg.block_count; first_layer += slice_layers {
			end_layer := lfm3_vk_prefill_slice_end(first_layer, ex.cfg.block_count, slice_layers)
			cur_sample := &ex.prefill_timing[slot]
			command, command_err := lfm3_vk_cmd_begin(ex, slot, .Split, first_layer)
			if command_err != .None {
				if prev_slot >= 0 {
					_ = lfm3_vk_wait(ex, prev_slot, prev_first_layer)
				}
				return command_err
			}
			vk.cmd_begin_submission_sample(&command, cur_sample)
			if record_err := lfm3_vk_record(
				ex, &command, tokens, pos, compute_last_logits, run_argmax,
				score_rows, first_layer, end_layer, compute_last_hidden,
			); record_err != .None {
				_ = lfm3_vk_discard_recording(ex)
				if prev_slot >= 0 {
					_ = lfm3_vk_wait(ex, prev_slot, prev_first_layer)
				}
				return record_err
			}
			vk.cmd_end_submission_sample(&command, cur_sample)
			if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
				if prev_slot >= 0 {
					_ = lfm3_vk_wait(ex, prev_slot, prev_first_layer)
				}
				return submit_err
			}
			if overlap {
				if prev_slot >= 0 {
					lfm3_vk_wait(ex, prev_slot, prev_first_layer, &ex.prefill_timing[prev_slot]) or_return
				}
				prev_slot = slot
				prev_first_layer = first_layer
				slot ~= 1
			} else {
				lfm3_vk_wait(ex, slot, first_layer, cur_sample) or_return
			}
		}
		if prev_slot >= 0 {
			lfm3_vk_wait(ex, prev_slot, prev_first_layer, &ex.prefill_timing[prev_slot]) or_return
		}
		ex.active_slot = slot
		ex.prefill_timing[0].duration.gpu_ns += ex.prefill_timing[1].duration.gpu_ns
		ex.prefill_timing[0].duration.submissions += ex.prefill_timing[1].duration.submissions
		ex.prefill_timing[0].duration.max_gpu_ns = max(ex.prefill_timing[0].duration.max_gpu_ns, ex.prefill_timing[1].duration.max_gpu_ns)
		ex.profile.submit_ns = u64(time.duration_nanoseconds(time.tick_since(record_start)))
		if ex.profile.enabled {
			lfm3_vk_profile_collect(ex)
		}
		return .None
	}
	sample: ^vk.Submission_Sample = nil
	if !prefill && lfm3_vk_recorded_matches(ex, tokens, pos, compute_last_logits, run_argmax, score_rows, compute_last_hidden) {
		slot = ex.recorded_slot
		ex.recorded_slot = -1
	} else {
		ex.recorded_slot = -1
		command, command_err := lfm3_vk_cmd_begin(ex, slot)
		if command_err != .None {
			return command_err
		}
		if sample != nil {
			vk.cmd_begin_submission_sample(&command, sample)
		}
		if record_err := lfm3_vk_record(
			ex, &command, tokens, pos, compute_last_logits, run_argmax,
			score_rows, 0, -1, compute_last_hidden,
		); record_err != .None {
			_ = lfm3_vk_discard_recording(ex)
			return record_err
		}
		if sample != nil {
			vk.cmd_end_submission_sample(&command, sample)
		}
	}
	ex.active_slot = slot
	record_end := time.tick_now()
	ex.profile.record_ns = u64(time.duration_nanoseconds(time.tick_diff(record_start, record_end)))
	if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
		return submit_err
	}
	// Timestamps live in one query pool, so the profiled path records inline. A
	// scoring step carries a batch-shaped tail, so only a plain decode step is
	// worth predicting.
	if prerecord && !prefill && !ex.profile.enabled && score_rows == 0 && tokens == 1 && pos + 1 < ex.kv_capacity &&
	   (len(ex.tap_layers) == 0 || ex.tap_buffer.handle == 0) {
		next_slot := slot ~ 1
		if command, command_err := lfm3_vk_cmd_begin(ex, next_slot); command_err == .None {
			if record_err := lfm3_vk_record(
				ex, &command, 1, pos + 1, compute_last_logits, run_argmax,
				0, 0, -1, compute_last_hidden,
			); record_err == .None {
				ex.recorded_slot = next_slot
				ex.recorded_pos = pos + 1
				ex.recorded_verify_width = 0
				ex.recorded_spec_owner = nil
				ex.recorded_logits = compute_last_logits
				ex.recorded_argmax = run_argmax
				ex.recorded_hidden = compute_last_hidden
			} else {
				_ = lfm3_vk_discard_recording(ex)
			}
		}
	}
	if wait_err := lfm3_vk_wait(ex, slot, sample = sample); wait_err != .None {
		return wait_err
	}
	ex.profile.submit_ns = u64(time.duration_nanoseconds(time.tick_since(record_end)))
	if ex.profile.enabled {
		lfm3_vk_profile_collect(ex)
	}
	return .None
}

// lfm3_vk_forward_batch runs `tokens` through the model starting at absolute
// position `pos` and returns the last token's logits when asked for.
//
// The result borrows the executor's host logits buffer and stays valid until the
// next forward call. The pass allocates nothing: every buffer, descriptor set and
// the command buffer itself were created by `lfm3_vk_init`.
lfm3_vk_forward_batch :: proc(
	ex: ^LFM3_Vk_Executor,
	tokens: []u32,
	pos: int,
	compute_last_logits: bool,
) -> (
	logits: []f32,
	err: LFM3_Vk_Error,
) {
	if err = lfm3_vk_validate_forward(ex, len(tokens), pos); err != .None {
		return nil, err
	}
	prefill := len(tokens) > 1
	for offset := 0; offset < len(tokens); {
		count := prefill ? lfm3_vk_prefill_rows(ex, len(tokens) - offset, pos + offset, false) : 1
		chunk_submits := vk.metrics_prefill_chunk_start(&ex.ctx)
		if err = lfm3_vk_prepare(ex, tokens[offset:offset + count], pos + offset); err != .None {
			return nil, err
		}
		offset += count
		last_logits := compute_last_logits && offset == len(tokens)
		if last_logits {
			lfm3_vk_bind_final_row(ex, count - 1)
		}
		if err = lfm3_vk_run_step(ex, count, pos + offset - count, last_logits, false, prefill = prefill); err != .None {
			return nil, err
		}
		if len(ex.tap_layers) > 0 && ex.tap_buffer.handle != 0 {
			ex.tap_token_offset += count
		}
		if prefill {
			vk.metrics_prefill_chunk_end(&ex.ctx, chunk_submits, count)
			work := lfm3_vk_prefill_work(&ex.cfg, pos + offset, false)
			vk.submit_budget_observe(&ex.prefill_budgets[0], work, count, ex.prefill_timing[0].duration)
		}
	}
	if !compute_last_logits {
		return nil, .None
	}
	// The command buffer copied the device-local logits into the host-visible
	// mirror, and the fence above published that copy.
	bytes := ex.cfg.vocab_size * size_of(f32)
	if ex.logits_staging.mapped != nil {
		mem.copy(raw_data(ex.host_logits), ex.logits_staging.mapped, bytes)
	}
	return ex.host_logits[:ex.cfg.vocab_size], .None
}

// lfm3_vk_forward_batch_logits runs `tokens` as one prefill batch starting at
// `pos` and writes the logits of *every* token in the batch into `out`, which must
// hold `len(tokens) * vocab_size` floats in token-major order.
//
// This is the perplexity entry point, mirroring `lfm3_forward_batch_logits` on the
// CPU: scoring needs the prediction that precedes each target token, so the whole
// vocabulary projection has to be materialized. It needs the executor to have been
// created with `options.score_batch >= len(tokens)`.
//
// The copy lands in the mapped staging mirror inside the same submission, and the
// fence in `lfm3_vk_run_step` publishes it before this returns, so `out` is a
// plain host copy. The call allocates nothing.
lfm3_vk_forward_batch_logits :: proc(
	ex: ^LFM3_Vk_Executor,
	tokens: []u32,
	pos: int,
	out: []f32,
) -> LFM3_Vk_Error {
	if ex == nil || len(tokens) == 0 {
		return .Invalid_Argument
	}
	if len(tokens) > ex.score_batch {
		return .Batch_Too_Large
	}
	rows := len(tokens) * ex.cfg.vocab_size
	if len(out) < rows || ex.score_staging.mapped == nil {
		return .Invalid_Argument
	}
	lfm3_vk_validate_forward(ex, len(tokens), pos) or_return
	vocab := ex.cfg.vocab_size
	for offset := 0; offset < len(tokens); {
		count := lfm3_vk_prefill_rows(ex, len(tokens) - offset, pos + offset, true)
		chunk_submits := vk.metrics_prefill_chunk_start(&ex.ctx)
		lfm3_vk_prepare(ex, tokens[offset:offset + count], pos + offset) or_return
		lfm3_vk_run_step(ex, count, pos + offset, false, false, count, prefill = true) or_return
		vk.metrics_prefill_chunk_end(&ex.ctx, chunk_submits, count)
		work := lfm3_vk_prefill_work(&ex.cfg, pos + offset + count, true)
		vk.submit_budget_observe(&ex.prefill_budgets[1], work, count, ex.prefill_timing[0].duration)
		mem.copy(raw_data(out[offset*vocab:]), ex.score_staging.mapped, count * vocab * size_of(f32))
		offset += count
	}
	return .None
}

// lfm3_vk_forward_token_argmax runs a single token and returns the greedy
// argmax index without downloading the logits vector.
//
// This is the decode fast path: the LM head still writes all logits on the
// device, but the argmax kernel reduces them to one candidate per workgroup and
// the host finishes over that 1 KiB buffer instead of copying 512 KiB per token
// across PCIe. The executor keeps the full-logits path in
// `lfm3_vk_forward_batch` for sampling, logit dumps and perplexity.
lfm3_vk_forward_token_argmax :: proc(
	ex: ^LFM3_Vk_Executor,
	token: u32,
	pos: int,
) -> (
	index: u32,
	err: LFM3_Vk_Error,
) {
	if prepare_err := lfm3_vk_prepare(ex, []u32{token}, pos); prepare_err != .None {
		return 0, prepare_err
	}
	lfm3_vk_bind_final_row(ex, 0)
	if run_err := lfm3_vk_run_step(ex, 1, pos, true, true); run_err != .None {
		return 0, run_err
	}
	if ex.argmax_partials.mapped == nil {
		return 0, .Transfer_Failed
	}
	// Ordered-bit keys compare as unsigned integers, so the host finish is a
	// plain max over one candidate per workgroup.
	partials := (cast([^]u32)ex.argmax_partials.mapped)[:ex.argmax_groups * 2]
	best_key := u32(0)
	best_index := u32(0)
	for group in 0 ..< ex.argmax_groups {
		key := partials[group * 2 + 0]
		if key > best_key {
			best_key = key
			best_index = partials[group * 2 + 1]
		}
	}
	return best_index, .None
}

// lfm3_vk_weights_bytes is the exact size of the device weight arena, in bytes.
lfm3_vk_weights_bytes :: proc(ex: ^LFM3_Vk_Executor) -> u64 {
	return ex == nil ? 0 : ex.weight_bytes
}

// lfm3_vk_arena_bytes reports the live activation and state arena sizes, which
// the benchmark uses to account for VRAM. `state` is the KV cache at its current
// capacity plus the ShortConv histories, so it grows with the KV cache.
lfm3_vk_arena_bytes :: proc(ex: ^LFM3_Vk_Executor) -> (acts, state: u64) {
	if ex == nil {
		return 0, 0
	}
	return ex.act_bytes, ex.state_bytes + ex.conv_bytes
}
