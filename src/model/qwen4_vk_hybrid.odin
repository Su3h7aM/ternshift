package model

import "../tracy"
import "core:c"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:reflect"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"
import "core:sys/linux"
import "core:sys/posix"
import "vendor:vulkan"
import cpu "../cpu"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

// Qwen4 adaptive Hybrid CPU+Vulkan MoE executor.
//
// One Qwen4 trunk block routes 256 experts and applies the top eight. Those
// expert matrices are 1.8 MiB of quantized weights each, so the full 40-block
// set is 18 GiB and cannot be resident. This executor splits every routed
// selection between three tiers:
//
//   - L1 VRAM: the block's always-resident MoE weights (the shared expert
//     and its sigmoid gate) plus a global dynamic expert slab
//     pool sized by `Residency_Manager`. A slab holds one expert's gate, up and
//     down matrices back to back, and the pool holds them for every trunk block,
//     so a hot expert survives across layers and tokens.
//   - L2 RAM: an expert that is not resident stays in the read-only shard
//     mapping. The CPU backend reads it in place, so a miss costs no copy, no
//     allocation and no page cache churn beyond the pages it touches.
//   - L3 disk: not used by this executor. The 18 GiB per-layer embedding table
//     is the model's only disk tier and it is read through `PLE_Cold_Cache` by
//     the PLE stage; no routed expert is ever written to disk.
//
// Execution shape of one MoE block
//   - Decode routes on the GPU when the dense trunk and router fit in VRAM.
//     The host fallback computes the same top-k and renormalization.
//   - Residency is planned from the complete route set: every selection is
//     recorded first, and only experts that are still the occupant of a live
//     slab afterwards are dispatched to Vulkan. A selection whose slab was
//     reused by a later promotion in the same route set runs on the CPU, so no
//     dispatch can ever read a slab another promotion already overwrote.
//   - Submission 1 records the shared expert and the resident routed experts,
//     submits without waiting, and the CPU streams the missed experts on the
//     `Thread_Pool` with `qwen4_moe_cpu_run_decode` while the GPU runs. The two
//     sides share no buffer except the small mapped partial and weight rows the
//     combine reads.
//   - Submission 2 (or the tail of submission 1 when no expert missed) folds the
//     routed outputs, the sigmoid-gated shared expert and the CPU partial
//     together with `moe_combine`.
//
// The executor allocates every device buffer, descriptor set and host scratch
// buffer during init, including the fast CPU MoE workspace. A forward pass
// performs no Odin heap allocation, and the only blocking waits are the expert
// fence and the combine.
//
// Decode promotions upload one expert into a reserved slab. The CPU serves
// that expert until the transfer timeline reaches the upload's value.
//
// Both tiers are fed the block's f32 activation row. The CPU kernels quantize it
// internally, while a Vulkan GEMV multiplies dequantized weights by the f32
// values; the GPU is the more accurate of the two, so a mixed run lands between
// the CPU backend and a full-precision reference instead of staying bit-identical
// to the CPU path.
//
// L2 misses are served from the shard mapping with `MADV_RANDOM` readahead, so the
// executor issues a `POSIX_MADV_WILLNEED` over each expert matrix it is about to
// scan. The mapping itself is unchanged and nothing is copied.
//
// Device caveat: this machine's RX 580 runs RADV without
// `VK_EXT_memory_budget` usage reporting (the extension reports 0 MiB), so the
// budget is derived from the device-local heap minus the VRAM other clients hold
// (measured through `/sys/class/drm`), and every byte this executor allocates is
// accumulated in `vram_accounted_bytes` instead of trusting driver telemetry.
//
// GPU dense trunk (QW4-I2B): when `qwen4_vk_hybrid_trunk_supported` holds for
// the observed geometry, the whole `M=1` dense trunk also runs on the device
// in `DEVICE_LOCAL` memory: every block's HC/GDN/QSA/PLE tensors, the shared
// experts, `output.weight` and the output HC mixer are uploaded once at init
// through the staging buffer (never read back over PCIe from the host mapping)
// and the recurrent/KV/PLE histories live in device buffers sized by the bound
// `Qwen4_State`. Right after a tensor is uploaded, its host pages in the
// owning shard's `mmap` are handed back with `MADV_DONTNEED` (page-aligned,
// file-backed pages
// re-fault from disk if a later CPU-tier expert ever needs them again), which
// reclaims several GiB of duplicate host residency and keeps the remaining
// ~18 GiB of routed experts from thrashing the NVMe. A token then records each
// layer's dense block in one submission, reads back the 8 KiB FFN input and
// any GPU route, submits the VRAM-hit experts without waiting, runs the
// CPU misses beside them, and folds combine + HC post-inject + the next
// layer's dense block into the following single submission (after the last
// layer: the head mixer, the `output.weight` GEMV and the logits readback).
// Models whose geometry or dtypes the fused shaders cannot consume keep the
// CPU trunk; the MoE tier above is shared by both paths.

// QWEN4_VK_HYBRID_GEMV_COUNT is the number of quantized weight formats the
// executor dispatches.
QWEN4_VK_HYBRID_GEMV_COUNT :: len(tensor.DType)

// QWEN4_VK_HYBRID_DENSE_COUNT is the number of always-resident MoE tensors per
// block: shared gate, shared up, shared down and the shared gate dot, plus the
// optional device-local router table.
QWEN4_VK_HYBRID_DENSE_COUNT :: 5

// QWEN4_VK_HYBRID_BATCH_SLOTS is the most routed experts that run as one group:
// each keeps its own gate, up and SwiGLU scratch, so the group runs gate+up,
// then SwiGLU, then down as three barrier-separated phases.
QWEN4_VK_HYBRID_BATCH_SLOTS :: 8

// QWEN4_VK_HYBRID_SLOT_ALIGN_FLOATS keeps each slot's activation scratch 256-byte
// aligned, the widest storage-buffer offset alignment Vulkan permits.
QWEN4_VK_HYBRID_SLOT_ALIGN_FLOATS :: 64

// QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES is the slack every device weight range keeps
// after its last byte. The Q6_K and Q5_K kernels assemble an odd-width block
// header from 32-bit words and may read up to one word past the final block.
QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES :: 16

// QWEN4_VK_HYBRID_ALIGNMENT_FLOOR is the storage-buffer offset alignment used
// when the device reports none. Every weight region starts on a multiple of it.
QWEN4_VK_HYBRID_ALIGNMENT_FLOOR :: 256

// QWEN4_VK_HYBRID_SLAB_CHUNK_BYTES bounds one device allocation of the slab
// pool. A single 4 GiB+ storage buffer is both needlessly fragy and, on Polaris,
// close to `maxMemoryAllocationSize`; chunking keeps every allocation small.
QWEN4_VK_HYBRID_SLAB_CHUNK_BYTES :: u64(1 << 30)

// QWEN4_VK_HYBRID_VRAM_RESERVE_DIVISOR is the fraction of the free device heap
// held back when the budget is auto-detected: 1/16 up to 64 MiB, for allocator fragmentation
// and compositor growth between init and the end of the run.
QWEN4_VK_HYBRID_VRAM_RESERVE_DIVISOR :: u64(16)

// QWEN4_VK_HYBRID_DRM_ROOT is the sysfs root of the DRM class.
QWEN4_VK_HYBRID_DRM_ROOT :: "/sys/class/drm"

// QWEN4_VK_HYBRID_DRM_CARDS bounds the card probes. The development machine has
// exactly one card, but scanning a fixed small range keeps this allocation-free.
QWEN4_VK_HYBRID_DRM_CARDS :: 8

// QWEN4_VK_HYBRID_DEFAULT_WARMUP_ITERATIONS ramps the RX 580 DPM state before a
// timed run: a cold Polaris sits at its idle clock for tens of milliseconds of
// first work, which would otherwise be charged to the first measured token.
QWEN4_VK_HYBRID_DEFAULT_WARMUP_ITERATIONS :: 64

// QWEN4_VK_HYBRID_DEFAULT_CPU_THREADS is the number of private CPU MoE worker
// streams allocated with the executor. It is the thread count of the pool the
// full-model driver runs with; a forward given a smaller pool still computes
// every row, it just hands each worker more than one stream.
QWEN4_VK_HYBRID_DEFAULT_CPU_THREADS :: 8

// QWEN4_VK_HYBRID_PREFILL_CPU_PERMILLE_SEED is the fixed default share of
// offload-tier prefill rows sent to the CPU, keeping prefill bitwise
// reproducible. `TERNSHIFT_QWEN4_PREFILL_CPU_PERMILLE` overrides the share;
// `TERNSHIFT_QWEN4_PREFILL_CPU_ADAPT=1` opts into the timing feedback controller
// that moves the share toward the GPU expert window.
QWEN4_VK_HYBRID_PREFILL_CPU_PERMILLE_SEED :: 100

// QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES caps the auto-detected device
// budget ONLY when the caller supplies no explicit `Options.vram_total_bytes`
// (zero): ~1.92 GiB of dense trunk weights, ~0.42 GiB of LM head, ~0.25 GiB of
// recurrent/KV/PLE state and ~2.0 GiB of hot L1 slabs fit under 4,700 MiB with
// headroom to spare for the skipped MTP block. The cap sits at 4,600 MiB so
// the driver-visible delta (per-buffer granularity over the accounted bytes)
// stays comfortably under the 4,800 MiB envelope the parity run asserts.
// Callers that supply `Options.vram_total_bytes` (including `cli_session` via
// `os_resource_compute_budget`) bypass this cap completely, so 8, 16, and 32+ GiB
// GPUs scale cleanly to their OS-profile ceiling.
QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES :: u64(4600) << 20

QWEN4_VK_HYBRID_DEFAULT_MAX_SEQ :: 4096

// QWEN4_VK_HYBRID_KV_INITIAL_ROWS is the KV/indexer capacity allocated at the
// first trunk bind. The requested context is a ceiling (it bounds positions),
// never an upfront allocation: the physical caches start here and grow
// geometrically (`qwen4_vk_hybrid_kv_grow_rows`) as the sequence actually
// advances, freeing expert slabs for the space. A 256k agent session therefore
// opens on the GPU with room for hot experts and pays for KV only as it fills.
QWEN4_VK_HYBRID_KV_INITIAL_ROWS :: 4096

// QWEN4_VK_HYBRID_KV_GROW_ALIGN_ROWS rounds a budget-clamped growth up to this
// many rows, so a long generation does not reallocate on every token when the
// doubled cache does not fit beside the resident experts.
QWEN4_VK_HYBRID_KV_GROW_ALIGN_ROWS :: 4096

// QWEN4_VK_HYBRID_DECODE_SLOTS is the number of reusable submission slots an
// M=1 decode keeps: the GPU-trunk dense lead submission and the overlapping
// experts / combine submissions every MoE block uses under either trunk.
//
// The experts slot carries the deferred promotion copies plus the
// slab-resident and shared experts; the combine slot carries the routed/shared
// combine and whatever the trunk appends behind it (FFN post-inject, the next
// dense block, the head). The CPU tier runs on the host between the two
// submissions. Queue order plus the combine's leading full barrier make the
// combine read the experts' outputs, and the host waits on both fences before
// it reads a result or records either slot again.
QWEN4_VK_HYBRID_DECODE_SLOTS :: 3
QWEN4_VK_HYBRID_DENSE_SLOT :: 0
QWEN4_VK_HYBRID_EXPERTS_SLOT :: 1
QWEN4_VK_HYBRID_COMBINE_SLOT :: 2

// Prefill promotions can share the experts submission's staging buffer.
QWEN4_VK_HYBRID_UPLOAD_RING_SLOTS :: 8
QWEN4_VK_HYBRID_MAX_ASYNC_PROMOTIONS_PER_TOKEN :: vk.TRANSFER_RING_MAX_SLOTS

// QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN is the minimum decaying-LFU
// hit advantage a non-resident expert must hold over the lowest-scoring resident
// victim before it may evict that slab. Zero disables victim-score hysteresis.
QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN :: u32(3)

@(private)
Qwen4_Residency_Phase :: enum u8 {
	Decode,
	Prefill,
	Verify,
}

// QWEN4_VK_HYBRID_KV_BYTES_PER_ELEMENT is the device KV cache element width:
// packed binary16 (`packHalf2x16`/`unpackHalf2x16` in `uint` storage buffers).
QWEN4_VK_F32_KV :: #config(QWEN4_VK_F32_KV, false)
QWEN4_VK_HYBRID_KV_BYTES_PER_ELEMENT :: size_of(u32) when QWEN4_VK_F32_KV else size_of(u16)

// QWEN4_VK_HYBRID_QSA_KV_F16_FLAG selects packed binary16 KV storage inside
// `shaders/qwen4_qsa_batch.comp` via the high bit of `params.operation`,
// keeping the 68-byte push-constant ABI backward-compatible with F32 callers.
QWEN4_VK_HYBRID_QSA_KV_F16_FLAG :: u32(1) << 31

// QWEN4_VK_HYBRID_QSA_INTERLEAVED_FLAG (bit 30 of `params.operation`) makes
// `shaders/qwen4_qsa_batch.comp` read Q and the attention gate straight from
// the interleaved `q_packed` projection ([head][q | gate]), so the decode
// path records no per-head de-interleave copies.
QWEN4_VK_HYBRID_QSA_INTERLEAVED_FLAG :: u32(1) << 30
QWEN4_VK_HYBRID_QSA_INDEX_F16_FLAG :: u32(1) << 29
QWEN4_VK_HYBRID_QSA_SPLIT_SIZE :: 64
// The operation number of attn_qsa_split.bento, which has a pipeline of its own.
QWEN4_VK_HYBRID_QSA_SPLIT_OP :: u32(13)
QWEN4_VK_HYBRID_QSA_FLAGS :: QWEN4_VK_HYBRID_QSA_INTERLEAVED_FLAG |
	(u32(0) when QWEN4_VK_F32_KV else QWEN4_VK_HYBRID_QSA_KV_F16_FLAG)

// QWEN4_VK_HYBRID_GDN_DECODE_COLS_PER_WG and COL_TILES mirror the column
// tiling of `gdn.bento` (HEAD_DIM = 128 -> 4 tiles of 32
// columns per value head, 128 WGs for 32 value heads).
QWEN4_VK_HYBRID_GDN_DECODE_COLS_PER_WG :: 32
QWEN4_VK_HYBRID_GDN_DECODE_COL_TILES   :: 128 / QWEN4_VK_HYBRID_GDN_DECODE_COLS_PER_WG

// Qwen4_Vk_Hybrid_Error is the closed set of executor failures. `None` means
// success.
Qwen4_Vk_Hybrid_Error :: enum {
	None,
	Invalid_Argument,
	Unsupported_Device,
	Unsupported_Weights,
	Out_Of_Memory,
	Residency_Init_Failed,
	Vulkan,
	Non_Finite_Logits,
	Context_Exceeds_VRAM,
	Mtp_Prefill,
}

// Qwen4_Vk_Hybrid_Options configures an executor.
//
// `vram_total_bytes` is the whole device-local budget to plan against; an
// explicit value is used as given, while zero auto-detects the heap and subtracts
// the VRAM other clients currently hold. `reserved_vram_bytes` is L1 space the
// caller already occupies (the rest of the dense trunk, KV and GDN caches), so a
// full hybrid run can keep the whole plan inside one budget. `slab_limit` caps
// the pool at a fixed slot count instead of deriving it from the budget, which
// is what the placement tests use to pin all-VRAM, mixed and all-RAM splits.
// `max_seq` is the logical ceiling: the largest position a bound state may
// address (zero selects `QWEN4_VK_HYBRID_DEFAULT_MAX_SEQ`, limited by the model
// context). The physical KV capacity starts at `QWEN4_VK_HYBRID_KV_INITIAL_ROWS`
// and grows on demand up to this ceiling, evicting expert slabs for the space;
// a large context therefore never forces the early sequence onto the CPU.
// `kv_initial_rows` overrides that first capacity (zero = the default,
// clamped to `max_seq`).
// `cpu_threads` sizes the fast CPU expert workspace and defaults to
// `QWEN4_VK_HYBRID_DEFAULT_CPU_THREADS`.
// `freeze_promotions` starts with the promotion policy off, which is what a
// caller that warmed the slabs before decoding wants. `quantized_router` stores
// Q8_0 gate tables in VRAM when they fit and on the host otherwise. Quantization
// can change the selected experts. `residency_profile`
// and `profile_path` (both optional) warm-start the slabs: when the profile
// is non-nil its persisted heat is seeded into the manager and experts are
// placed by estimated miss savings, with a per-layer floor, before token 1.
// On clean close the executor records its token count and saves the profile
// profile is saved through the atomic writer only when it is dirty and disk
// cache is not disabled (`TERNSHIFT_NO_DISK_CACHE=1`). The executor borrows
// the profile; the caller destroys it.
Qwen4_Vk_Hybrid_Options :: struct {
	vram_total_bytes:    u64,
	reserved_vram_bytes: u64,
	// reserved_index_raw_bytes is the part of `reserved_vram_bytes` for the raw
	// indexer keys of the drafter, which are in system memory if the device can.
	reserved_index_raw_bytes: u64,
	max_seq:             int,
	kv_initial_rows:     int,
	slab_limit:          int,
	cpu_threads:         int,
	low_priority:        bool,
	on_submit_timeout:   proc(timeout_ns: u64) -> !,
	freeze_promotions:   bool,
	// Experimental: stream missing routed experts to the GPU in decode instead
	// of computing them on the CPU tier. Off by default; CPU misses overlap
	// with GPU experts in the common low-miss-rate regime.
	stream_decode_misses: bool,
	quantized_router:    bool,
	// Stores the F32 GPU router as BF16 (see `router_bf16` on the executor).
	router_bf16:         bool,
	residency_profile:   ^Residency_Profile,
	profile_path:        string,
	// Follow the card's free VRAM while running: expert slabs fill what is
	// free and leave when another program needs it. `vram_total_bytes` is then
	// only the starting plan. Ignored without sparse buffers or with an
	// explicit `slab_limit`.
	dynamic_vram:        bool,
	vram_reserve:        Vram_Reserve,
	// Zero takes vk.SPARSE_BLOCK_BYTES.
	vram_block_bytes:    u64,
	// kv_ram keeps the K and V caches in system memory if the device can use it.
	kv_ram:              bool,
	// Formats of the trunk's K and V caches; `.Auto` is F16.
	cache_type_k:        quant.KV_Cache_Type,
	cache_type_v:        quant.KV_Cache_Type,
}

@(private)
Qwen4_Router_Mode :: enum {
	F32_Host,
	F32_GPU,
	Q8_0_Host,
	Q8_0_GPU,
}

@(private)
qwen4_router_on_gpu :: proc(mode: Qwen4_Router_Mode) -> bool {
	return mode == .F32_GPU || mode == .Q8_0_GPU
}

// Qwen4_Vk_Hybrid_Gemv names the GEMV kernel family that consumes one weight
// dtype.
Qwen4_Vk_Hybrid_Gemv :: tensor.DType

// Qwen4_Vk_Hybrid_Dense names the always-resident tensors of a block in the
// order their descriptor sets are created.
@(private)
Qwen4_Vk_Hybrid_Dense :: enum u8 {
	Router,
	Shared_Gate,
	Shared_Up,
	Shared_Down,
	Shared_Bias,
}

@(private)
Qwen4_Vk_Hybrid_Pipelines :: struct {
	gemv:      [QWEN4_VK_HYBRID_GEMV_COUNT]vk.Compute_Pipeline,
	// K-split dense GEMV variants by rows per workgroup (1, 2, 6). They
	// declare the same three storage bindings as `gemv`, so a plain GEMV
	// descriptor set binds to them unchanged.
	gemv_split: [QWEN4_VK_HYBRID_GEMV_COUNT][3]vk.Compute_Pipeline,
	route:     vk.Compute_Pipeline,
	combine:   vk.Compute_Pipeline,
	swiglu:    vk.Compute_Pipeline,
	// Fused shared gate+up+SwiGLU for Q8_0 shared experts (two-matrix GEMV).
	shared_gate_up_q8: vk.Compute_Pipeline,
	// The batched routed-expert pair: one dispatch per slab chunk each.
	moe_gate_up: vk.Compute_Pipeline,
	moe_gate_up_q4: vk.Compute_Pipeline,
	moe_down:    vk.Compute_Pipeline,
	moe_iq_gate_up: [Qwen4_Vk_Hybrid_Gemv]vk.Compute_Pipeline,
	moe_iq_down:    [Qwen4_Vk_Hybrid_Gemv]vk.Compute_Pipeline,
	gdn:         vk.Compute_Pipeline,
	gdn_decode:  vk.Compute_Pipeline,
	qsa:                vk.Compute_Pipeline,
	qsa_prefill:        vk.Compute_Pipeline,
	qsa_split:          vk.Compute_Pipeline,
	qsa_score:          vk.Compute_Pipeline,
	qsa_score_prefill:  vk.Compute_Pipeline,
	qsa_select: vk.Compute_Pipeline,
	ple:       vk.Compute_Pipeline,
	hc:        vk.Compute_Pipeline,
	// hc_norm runs the per-stream RMSNorm ops of `hc` with 256 threads per
	// row; it binds the same descriptor sets.
	hc_norm:   vk.Compute_Pipeline,
	hc_fused:  vk.Compute_Pipeline,
	// Fused HC pre-mix passes: normalized down projection, then up projection
	// plus stream mix, instantiated per stored weight format.
	hc_premix_down:   [Qwen4_Vk_Hybrid_Gemv]vk.Compute_Pipeline,
	hc_premix_up:     [Qwen4_Vk_Hybrid_Gemv]vk.Compute_Pipeline,
	hc_premix_down_m: [3][Qwen4_Vk_Hybrid_Gemv]vk.Compute_Pipeline,
	hc_premix_up_m:   [3][Qwen4_Vk_Hybrid_Gemv]vk.Compute_Pipeline,
	// argmax is shared with the batch verifier and produces one
	// candidate per 1024 logits for the greedy decode fast path.
	argmax:    vk.Compute_Pipeline,
	// hadamard is loaded only when `cfg.hadamard.enabled` is true.
	hadamard:  vk.Compute_Pipeline,
}

@(private)
Qwen4_Vk_Hadamard_Sign_Buf :: struct {
	width:  int,
	buffer: vk.Buffer,
}

// Qwen4_Vk_Hybrid_Trunk_Weight indexes one always-resident dense trunk tensor
// of a block: the HC norm/down/up of both mixers (each norm additionally in a
// `1/streams`-scaled copy, see the HC pre-mix), the GDN projections and gates,
// the QSA projections and norms, and the PLE projections of the PLE layer.
// Routed expert tensors are deliberately absent: they stay in the slab pool
// (L1) and the shard mapping (L2).
@(private)
Qwen4_Vk_Hybrid_Trunk_Weight :: enum u8 {
	Hc_Attn_Norm,
	Hc_Attn_Norm_Scaled,
	Hc_Attn_Down,
	Hc_Attn_Up,
	Hc_Ffn_Norm,
	Hc_Ffn_Norm_Scaled,
	Hc_Ffn_Down,
	Hc_Ffn_Up,
	Gdn_Qkv_Gate,
	Gdn_Beta_Alpha,
	Gdn_Ssm_Out,
	Gdn_Conv_Weight,
	Gdn_Ssm_A,
	Gdn_Dt_Bias,
	Gdn_Ssm_Norm,
	Qsa_Q,
	Qsa_K,
	Qsa_V,
	Qsa_Output,
	Qsa_Idx_Q,
	Qsa_Idx_K,
	Qsa_Q_Norm,
	Qsa_K_Norm,
	Qsa_Iq_Norm,
	Qsa_Ik_Norm,
	Ple_Key,
	Ple_Value,
	Ple_Norm_Key,
	Ple_Norm_Query,
	Ple_Norm_Conv,
}

@(private)
QWEN4_VK_HYBRID_TRUNK_WEIGHT_COUNT :: 30

// Qwen4_Vk_Hybrid_Hc_Sets binds dual RMSNorm with optional injection, the
// sigmoid-gate stream mix and standalone post-injection at block boundaries.
@(private)
Qwen4_Vk_Hybrid_Hc_Sets :: struct {
	norm:     vulkan.DescriptorSet,
	mix:      vulkan.DescriptorSet,
	post:     vulkan.DescriptorSet,
	// Fused pre-mix sets; zero when the mixer keeps the separate kernels.
	fused_down: vulkan.DescriptorSet,
	fused_up:   vulkan.DescriptorSet,
}

@(private)
Qwen4_Vk_Hybrid_Gemv_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	single_row:         u32,
	reserved:           u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Gemv_Params) == 24)

// Push constants of the K-split GEMV kernels (`gemv_split.bento`).
@(private)
Qwen4_Vk_Hybrid_Gemv_Split_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	rows:               u32,
	reserved:           u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Gemv_Split_Params) == 24)

@(private)
Qwen4_Vk_Hybrid_Route_Params :: struct #packed {
	experts:      u32,
	top_k:        u32,
	renorm_floor: f32,
}

@(private)
Qwen4_Vk_Hybrid_Combine_Params :: struct #packed {
	width:           u32,
	gpu_experts:     u32,
	has_cpu_partial: u32,
}

@(private)
Qwen4_Vk_Hybrid_SwiGLU_Params :: struct #packed {
	count: u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_SwiGLU_Params) == 4)

// Qwen4_Vk_Hybrid_Batched_Format is the routed gate/up block layout the batched
// expert shaders decode (`format` in
// `shaders/qwen4_moe_batched_gate_up_swiglu.comp`). `None` keeps a layer on the
// per-expert GEMV path. IQ selects separate gate/up and down pipelines by dtype.
Qwen4_Vk_Hybrid_Batched_Format :: enum u8 {
	None,
	IQ4_XS,
	Q4_K,
	IQ,
}

// Qwen4_Vk_Hybrid_Batched_Entry is one row of the expert table both batched
// shaders read through `gl_WorkGroupID.y`: the expert's gate, up and down
// matrix offsets inside its slab chunk in 16-byte units, and the slot that
// selects its SwiGLU scratch row and its `expert_outputs` row.
Qwen4_Vk_Hybrid_Batched_Entry :: struct #packed {
	gate:      u32,
	up:        u32,
	down:      u32,
	slot:      u32,
	input_row: u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Batched_Entry) == 20)

// Qwen4_Vk_Hybrid_Batched_Group is one batched dispatch: the table entries
// `first ..< first+count`, all living in slab chunk `chunk`.
Qwen4_Vk_Hybrid_Batched_Group :: struct {
	chunk: int,
	first: int,
	count: int,
}

@(private)
Qwen4_Vk_Hybrid_Batched_Gate_Up_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	table_base:         u32,
	out_stride:         u32,
	lanes_per_row_log2: u32,
	format:             u32,
}

@(private)
Qwen4_Vk_Hybrid_Batched_Down_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	table_base:         u32,
	act_stride:         u32,
	lanes_per_row_log2: u32,
	out_stride:         u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Batched_Gate_Up_Params) == 24)
#assert(size_of(Qwen4_Vk_Hybrid_Batched_Down_Params) == 24)

// Qwen4_Vk_Hybrid_Batched_Sets binds one slab chunk to the two batched expert
// phases. Their kernels share the same four storage bindings.
@(private)
Qwen4_Vk_Hybrid_Batched_Sets :: struct {
	gate_up: vulkan.DescriptorSet,
	down:    vulkan.DescriptorSet,
}

// The prefix shared by the GDN decode, prefill and verify push constants.
@(private)
Qwen4_Vk_Hybrid_Gdn_Params :: struct #packed {
	n_qk_heads:       u32,
	n_v_heads:        u32,
	head_dim:         u32,
	kernel_size:      u32,
	n_tokens:         u32,
	snapshot_enabled: u32,
	state_offset:     u32,
	eps:              f32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Gdn_Params) == 32)

@(private)
Qwen4_Vk_Hybrid_Gdn_Trunk_Params :: struct #packed {
	base:         Qwen4_Vk_Hybrid_Gdn_Params,
	window_start: u32,
	state_only:   u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Gdn_Trunk_Params) == 40)

// Qwen4_Vk_Hybrid_Gdn_Decode_Grid holds the dispatch dimensions for the three
// passes of `gdn_decode`.
@(private)
Qwen4_Vk_Hybrid_Gdn_Decode_Grid :: struct {
	conv_groups: u32,
	state_x:     u32,
	state_y:     u32,
	norm_groups: u32,
}

@(private)
Qwen4_Vk_Hybrid_Qsa_Params :: struct #packed {
	operation:   u32,
	seq_len:     u32,
	pos_offset:  u32,
	token_count: u32,
	max_seq:     u32,
	n_head:      u32,
	n_head_kv:   u32,
	head_dim:    u32,
	idx_heads:   u32,
	idx_dim:     u32,
	kpool:       u32,
	top_k:       u32,
	pool_top_k:  u32,
	n_rot:       u32,
	freq_base:   f32,
	eps:         f32,
	scale:       f32,
	// Token slice; zero means the whole batch (see attn_qsa.bento).
	token_base:  u32,
	slice_rows:  u32,
	rope_delta:  u32,
	rope_base:   u32,
	rope_h:      u32,
	rope_w:      u32,
	// IMROPE time limit (3 * sections[0]) and the section total.
	rope_t:      u32,
	rope_sections: u32,
	// The scores hold rows from `score_row` on.
	score_row:   u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Qsa_Params) == 104)

@(private)
Qwen4_Vk_Hybrid_Ple_Params :: struct #packed {
	operation:        u32,
	streams:          u32,
	width:            u32,
	kernel_size:      u32,
	dilation:         u32,
	tokens:           u32,
	snapshot_enabled: u32,
	eps:              f32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Ple_Params) == 32)

@(private)
Qwen4_Vk_Hybrid_Hc_Params :: struct #packed {
	operation: u32,
	streams:   u32,
	width:     u32,
	low_rank:  u32,
	eps:       f32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Hc_Params) == 20)

@(private)
Qwen4_Vk_Hybrid_Hc_Fused_Params :: struct #packed {
	mode:     u32,
	streams:  u32,
	width:    u32,
	low_rank: u32,
	eps:      f32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Hc_Fused_Params) == 20)

@(private)
Qwen4_Vk_Hybrid_Hc_Premix_Down_Params :: struct #packed {
	inject:     u32,
	width:      u32,
	low_rank:   u32,
	rows:       u32,
	lanes_log2: u32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Hc_Premix_Down_Params) == 20)

@(private)
Qwen4_Vk_Hybrid_Hc_Premix_Up_Params :: struct #packed {
	inject:     u32,
	width:      u32,
	low_rank:   u32,
	lanes_log2: u32,
	logits:     u32,
	eps:        f32,
}

#assert(size_of(Qwen4_Vk_Hybrid_Hc_Premix_Up_Params) == 24)

// Qwen4_Vk_Hybrid_Buffers is the MoE scratch graph. `input` is the
// block's mixed activation, the expert buffers are the routed and shared SwiGLU
// workspace, and `cpu_partial` holds the weighted contribution of every expert
// that ran on the CPU.
@(private)
Qwen4_Vk_Hybrid_Buffers :: struct {
	input:            vk.Buffer,
	router_logits:    vk.Buffer,
	selected_ids:     vk.Buffer,
	selected_weights: vk.Buffer,
	expert_gate:      vk.Buffer,
	expert_up:        vk.Buffer,
	expert_swiglu:    vk.Buffer,
	expert_outputs:   vk.Buffer,
	gpu_weights:      vk.Buffer,
	shared_out:       vk.Buffer,
	shared_gate:      vk.Buffer,
	cpu_partial:      vk.Buffer,
	output:           vk.Buffer,
	// The batched routed path's SwiGLU rows (one `slot_stride` row per GPU
	// expert) and its expert table. Separate from `expert_swiglu` so the shared
	// expert's SwiGLU can run beside the batched down projection.
	batched_swiglu:   vk.Buffer,
	batched_table:    vk.Buffer,
	// Routed-only Hadamard input scratch (unallocated when Hadamard is off).
	moe_input:            vk.Buffer,
	hadamard_dummy_signs: vk.Buffer,
}

// Qwen4_Vk_Hybrid_Layer is one block's device-resident MoE weights and the
// descriptor sets that bind them to their GEMV pipelines, plus (when the GPU
// trunk is enabled) its dense trunk weights, their GEMV sets, the HC mixer
// sets and the bind-time GDN/QSA/PLE sets. Entries a block kind does not use
// stay zero, which `vk.destroy_buffer` and the descriptor arena both tolerate.
@(private)
Qwen4_Vk_Hybrid_Layer :: struct {
	weights:          [QWEN4_VK_HYBRID_DENSE_COUNT]vk.Buffer,
	sets:             [QWEN4_VK_HYBRID_DENSE_COUNT]vulkan.DescriptorSet,
	trunk_weights:    [QWEN4_VK_HYBRID_TRUNK_WEIGHT_COUNT]vk.Buffer,
	trunk_sets:       [QWEN4_VK_HYBRID_TRUNK_WEIGHT_COUNT]vulkan.DescriptorSet,
	hc_attn:          Qwen4_Vk_Hybrid_Hc_Sets,
	hc_ffn:           Qwen4_Vk_Hybrid_Hc_Sets,
	gdn_set:          vulkan.DescriptorSet,
	qsa_set:          vulkan.DescriptorSet,
	ple_set:          vulkan.DescriptorSet,
	shared_gpu:       bool,
	// shared_fused_q8: gate and up are both Q8_0, so one two-matrix GEMV+
	// SwiGLU dispatch replaces the separate gate/up GEMVs and the SwiGLU.
	shared_fused_q8:  bool,
	shared_gate_up_set: vulkan.DescriptorSet,
	shared_ff_len:    int,
	gate_kernel:      Qwen4_Vk_Hybrid_Gemv,
	up_kernel:        Qwen4_Vk_Hybrid_Gemv,
	down_kernel:      Qwen4_Vk_Hybrid_Gemv,
	hc_attn_down_kernel: Qwen4_Vk_Hybrid_Gemv,
	hc_attn_up_kernel:   Qwen4_Vk_Hybrid_Gemv,
	hc_ffn_down_kernel:  Qwen4_Vk_Hybrid_Gemv,
	hc_ffn_up_kernel:    Qwen4_Vk_Hybrid_Gemv,
	gdn_qkv_kernel:   Qwen4_Vk_Hybrid_Gemv,
	gdn_beta_kernel:  Qwen4_Vk_Hybrid_Gemv,
	gdn_out_kernel:   Qwen4_Vk_Hybrid_Gemv,
	qsa_q_kernel:     Qwen4_Vk_Hybrid_Gemv,
	qsa_k_kernel:     Qwen4_Vk_Hybrid_Gemv,
	qsa_v_kernel:     Qwen4_Vk_Hybrid_Gemv,
	qsa_out_kernel:   Qwen4_Vk_Hybrid_Gemv,
	qsa_idx_q_kernel: Qwen4_Vk_Hybrid_Gemv,
	qsa_idx_k_kernel: Qwen4_Vk_Hybrid_Gemv,
	ple_key_kernel:   Qwen4_Vk_Hybrid_Gemv,
	ple_val_kernel:   Qwen4_Vk_Hybrid_Gemv,
	// routed_batch is the routed experts' batched gate/up format, `.None` when
	// the block's dtypes keep it on the per-expert GEMV path.
	routed_batch:     Qwen4_Vk_Hybrid_Batched_Format,
	rec_slot:         int,
	attn_slot:        int,
}

// Qwen4_Vk_Hybrid_Trunk_Buffers is the device graph of the GPU dense trunk:
// the four-stream residual and HC mix scratch, the per-mixer activation
// rows, and the small host-visible slots a token crosses the PCIe boundary
// through (`embd_buf` in, `ffn_readback`/`res_readback`/`logits_buf` out).
// Everything except the readback slots is `DEVICE_LOCAL`.
@(private)
Qwen4_Vk_Hybrid_Trunk_Buffers :: struct {
	res_hc:         vk.Buffer,
	normed_down:    vk.Buffer,
	normed_mix:     vk.Buffer,
	proj:           vk.Buffer,
	gate:           vk.Buffer,
	attn_mixed:     vk.Buffer,
	ffn_mixed:      vk.Buffer,
	layer_out:      vk.Buffer,
	gdn_conv_input: vk.Buffer,
	gdn_beta_alpha: vk.Buffer,
	gdn_out:        vk.Buffer,
	q_packed:       vk.Buffer,
	k_buf:          vk.Buffer,
	v_buf:          vk.Buffer,
	attn_out_buf:   vk.Buffer,
	idx_q_buf:      vk.Buffer,
	idx_k_buf:      vk.Buffer,
	ple_key_buf:    vk.Buffer,
	ple_val_buf:    vk.Buffer,
	ple_gated:      vk.Buffer,
	ple_gates:      vk.Buffer,
	ple_normalized: vk.Buffer,
	head_buf:       vk.Buffer,
	ones:           vk.Buffer,
	embd_buf:       vk.Buffer,
	ple_emb_buf:    vk.Buffer,
	ffn_readback:   vk.Buffer,
	res_readback:   vk.Buffer,
	logits_buf:     vk.Buffer,
}

// Qwen4_Vk_Hybrid_Bind_State is the device mirror of one bound `Qwen4_State`:
// the GDN recurrent matrices and convolution histories, the packed f16 KV and
// f32 indexer caches of the full-attention layers, and the PLE convolution
// history/weight. Layer slices inside the packed buffers are addressed with
// alignment-padded strides (`*_stride` fields), and `state`/`max_seq` record
// which host state the contents were synced from.
@(private)
Qwen4_Vk_Hybrid_Bind_State :: struct {
	state:            ^Qwen4_State,
	max_seq:          int,
	bound:            bool,
	poisoned:         bool,
	recurrent:        vk.Buffer,
	conv:             vk.Buffer,
	k_cache:          vk.Buffer,
	v_cache:          vk.Buffer,
	idx_raw:          vk.Buffer,
	idx_pool:         vk.Buffer,
	qsa_scratch:      vk.Buffer,
	token_list:       vk.Buffer,
	ple_conv:         vk.Buffer,
	ple_conv_weight:  vk.Buffer,
	conv_stride:      u64,
	k_stride:         u64,
	v_stride:         u64,
	idx_raw_stride:   u64,
	idx_pool_stride:  u64,
	list_stride:      u64,
	// With `paged`, the KV and indexer buffers have the address range of the
	// whole context and `pages` holds the memory, one block for each growth.
	paged:            bool,
	pages:            [dynamic]Qwen4_Kv_Page,
}

// Qwen4_Vk_Hybrid_Slab is one L1 expert slot: the chunk that owns it, the byte
// offset of its gate matrix inside that chunk, and the three descriptor sets its
// matrices are bound through.
@(private)
Qwen4_Vk_Hybrid_Slab :: struct {
	chunk:  int,
	offset: u64,
	gate:   vulkan.DescriptorSet,
	up:     vulkan.DescriptorSet,
	down:   vulkan.DescriptorSet,
	// down_slots[j] reads its SwiGLU activation from batch slot j of the scratch
	// buffer. Slot zero is `down`; the entries are unset when batching is off.
	down_slots: [QWEN4_VK_HYBRID_BATCH_SLOTS]vulkan.DescriptorSet,
}

// Qwen4_Vk_Hybrid_Counters is the cumulative placement accounting of the
// executor. `last_gpu_experts` and `last_cpu_experts` describe the most recent
// forward, which is what the split tests assert on.
Qwen4_Vk_Hybrid_Counters :: struct {
	tokens:            u64,
	forwards:          u64,
	gpu_experts:       u64,
	cpu_experts:       u64,
	uploads:           u64,
	upload_bytes:      u64,
	evicted_slots:     u64,
	route_checks:      u64,
	route_mismatches:  u64,
	last_gpu_experts:  int,
	last_cpu_experts:  int,
	// expert_dispatches counts every compute dispatch recorded for the routed
	// and shared experts; batched_blocks counts the MoE blocks whose routed
	// experts ran through the batched shaders.
	expert_dispatches: u64,
	batched_blocks:    u64,
	prefill_grouped_rows: u64,
	prefill_slab_iq_gemm_rows: u64,
	// Expert rows that ran through grouped GEMM waves.
	prefill_grouped_gemm_rows: u64,
	// resident_slabs is the occupied slab count when the snapshot was taken
	// (filled by `qwen4_vk_hybrid_counters`).
	resident_slabs:    int,
}

// Qwen4_Vk_Hybrid_Executor owns the Vulkan resources and preallocated host
// scratch of the hybrid MoE path. It borrows `weights`, which must outlive it,
// and keeps the routed expert payloads in that same mapping: L2 misses are read
// in place, never copied.
Qwen4_Vk_Hybrid_Executor :: struct {
	allocator:         mem.Allocator,
	route_trace:       ^Qwen4_Route_Trace,
	verify_epoch:      u64,
	ctx:               vk.Compute_Context,
	weights:           ^Qwen4_Weights,
	residency:         Residency_Manager,
	layout:            Residency_Layout,
	records:           []Qwen4_Expert_Record,
	pipelines:         Qwen4_Vk_Hybrid_Pipelines,
	descriptors:       vk.Descriptor_Arena,
	layers:            []Qwen4_Vk_Hybrid_Layer,
	slabs:             []Qwen4_Vk_Hybrid_Slab,
	slab_pool:         []vk.Buffer,
	// sparse_slabs back `slab_pool` one to one when the pool follows free VRAM.
	sparse_slabs:      []vk.Sparse_Buffer,
	vram_follow:       Qwen4_Vram_Follow,
	resident_tokens:   int,
	// batch_tokens is the present size of the batch workspace. Decode keeps a
	// small one, so the experts get the rest.
	batch_tokens:      int,
	// Trunk KV cache formats, never `.Auto`.
	cache_type_k:      quant.KV_Cache_Type,
	cache_type_v:      quant.KV_Cache_Type,
	borrow_active:     bool,
	borrow_saved_slabs: int,
	borrow_head_slabs: int,
	borrow_windows:    Qwen4_Borrow_Windows,
	using scratch_layout: Qwen4_Slab_Layout,
	transfer_staging:  vk.Buffer,
	transfer_capacity: int,
	promotion_ring: vk.Transfer_Ring,
	lookahead: Qwen4_Lookahead,
	pending_upload_slabs: [QWEN4_VK_HYBRID_UPLOAD_RING_SLOTS]int,
	pending_upload_count: int,
	ff_capacity:       int,
	// batch_slots is how many routed experts share the gate/up/SwiGLU scratch
	// (at most QWEN4_VK_HYBRID_BATCH_SLOTS per group); slot_stride is the f32 distance
	// between two slots.
	batch_slots:       int,
	slot_stride:       int,
	buffers:           Qwen4_Vk_Hybrid_Buffers,
	route_set:         vulkan.DescriptorSet,
	combine_set:       vulkan.DescriptorSet,
	swiglu_set:        vulkan.DescriptorSet,
	// batched_experts routes the slab-resident experts of every block whose
	// `routed_batch` is set through the two batched shaders (one dispatch per
	// slab chunk and phase) instead of one GEMV per expert and matrix. It is
	// decided at init and may be cleared by parity tests.
	batched_experts:   bool,
	batched_sets:      []Qwen4_Vk_Hybrid_Batched_Sets,
	batched_entries:   []Qwen4_Vk_Hybrid_Batched_Entry,
	batched_groups:    []Qwen4_Vk_Hybrid_Batched_Group,
	selected_ids_host: []u32,
	selected_weights_host: []f32,
	// The host router writes i32 ids and reuses its logits for probabilities.
	router_ids_host:   []i32,
	router_logits_host: []f32,
	// The host router or the optional predictor owns these CPU tables.
	// router_scratch is its activation workspace, owned here so a route call
	// never borrows the caller's MoE scratch.
	router_quantized:  []Qwen4_Router_Cpu_Quantized,
	router_scratch:    cpu.Scratch,
	gpu_weights_host:  []f32,
	gpu_slots_host:    []int,
	// Host scratch for `verify_route`, kept separate from the compacted GPU
	// arrays so a parity check can never disturb an in-flight placement.
	route_check_ids:     []int,
	route_check_weights: []f32,
	cpu_partial_host:  []f32,
	accesses:          []Residency_Access,
	slab_indices:      []int,
	cpu_gate:          []f32,
	cpu_up:            []f32,
	cpu_swiglu:        []f32,
	cpu_down:          []f32,
	// The fast CPU MoE tier: one pre-allocated workspace whose workers stream
	// the missed experts in a single dispatch, and the per-slot refs it consumes.
	mtp_prefill:       ^Qwen4_Mtp_Vk_State,
	// prefill_progress.report gets the position after each prefill chunk.
	prefill_progress:  struct {
		report: proc(data: rawptr, position: int),
		data:   rawptr,
	},
	moe_cpu:           Qwen4_Moe_Cpu_Scratch,
	cpu_refs:          []Qwen4_Moe_Cpu_Expert_Ref,
	shared_gate_host:  [1]f32,
	// GPU dense trunk state. `trunk_enabled` is decided once at init from the
	// weights and the device alignment. The recurrent/KV state is allocated
	// lazily up to the planned context length.
	alignment:         u64,
	trunk_enabled:     bool,
	router_mode:       Qwen4_Router_Mode,
	router_vram_bytes: u64,
	trunk_dense_bytes: u64,
	// max_seq is the logical ceiling: the largest position any bound state may
	// address. The physical KV capacity is `trunk_bind.max_seq`, which starts
	// at `kv_initial_rows` and doubles as the sequence grows.
	max_seq:           int,
	kv_initial_rows:   int,
	// kv_paged asks for KV caches that grow in place.
	kv_paged:          bool,
	// kv_kinds is the memory of each state buffer. Only KV and indexer caches
	// can be out of VRAM.
	kv_kinds:          [Qwen4_Vk_State_Buffer]vk.Buffer_Kind,
	// plan_budget_bytes is the VRAM budget the layout was planned against; KV
	// growth shrinks the slab pool to this budget minus the new cache size.
	plan_budget_bytes: u64,
	// mtp_kv_growth_bytes tracks KV/indexer growth added by an attached MTP
	// drafter beyond its initial reservation, so trunk and MTP cache growth
	// never overwrite each other's residency accounting.
	mtp_kv_growth_bytes: u64,
	// slab_limit_pinned records an explicit `--slab-limit`: KV growth may not
	// shrink a pool the caller sized on purpose (placement tests, benches).
	slab_limit_pinned: bool,
	trunk_buffers:     Qwen4_Vk_Hybrid_Trunk_Buffers,
	trunk_bind:        Qwen4_Vk_Hybrid_Bind_State,
	// batch is the lazily built token-parallel workspace (QW4-I3); nil until
	// the first batched forward on a trunk-enabled executor.
	batch:             ^Qwen4_Vk_Hybrid_Batch,
	output_weight:     vk.Buffer,
	output_set:        vulkan.DescriptorSet,
	// argmax_partials is the host-cached readback of the greedy argmax (one
	// (key, index) pair per `argmax_groups` workgroup of 1024 logits).
	argmax_partials:   vk.Buffer,
	argmax_set:        vulkan.DescriptorSet,
	argmax_groups:     int,
	head_norm:         vk.Buffer,
	head_norm_scaled:  vk.Buffer,
	head_down:         vk.Buffer,
	head_up:           vk.Buffer,
	head_down_set:     vulkan.DescriptorSet,
	head_up_set:       vulkan.DescriptorSet,
	head_hc:           Qwen4_Vk_Hybrid_Hc_Sets,
	head_down_kernel:  Qwen4_Vk_Hybrid_Gemv,
	head_up_kernel:    Qwen4_Vk_Hybrid_Gemv,
	output_kernel:     Qwen4_Vk_Hybrid_Gemv,
	expand_set:        vulkan.DescriptorSet,
	hc_silu_set:       vulkan.DescriptorSet,
	// decode_submits are the reusable command-buffer/fence slots the pipelined
	// M=1 decode records into. Three slots cover the dense lead submission and
	// the overlapping experts and next-layer submissions, and every token reuses
	// them, so a decode step allocates no Vulkan submission objects.
	decode_submits:    [QWEN4_VK_HYBRID_DECODE_SLOTS]vk.Command_Resources,
	decode_graph:      Qwen4_Vk_Decode_Graph,
	// host_reclaimed_bytes accumulates the page-aligned host ranges handed
	// back with MADV_DONTNEED after their tensors reached DEVICE_LOCAL.
	host_reclaimed_bytes: u64,
	vram_accounted_bytes: u64,
	counters:          Qwen4_Vk_Hybrid_Counters,
	expert_trace:      Expert_Trace,
	// verify_route re-runs the router on the CPU for every MoE block and counts
	// top-k disagreements. It is off by default and exists so a parity run can
	// prove the device routing agrees with the CPU before it reports
	// `route_mismatches` in the benchmark summary.
	verify_route:      bool,
	// freeze_promotions keeps the residency policy from promoting an expert, so
	// a token never blocks on a 1.8 MiB upload once the slabs are warm. Every
	// non-resident expert then runs on the CPU tier.
	freeze_promotions:               bool,
	// Lane-count overrides for the dense and the batched-expert GEMVs, stored
	// as log2+1 so the zero value means automatic; parsed from
	// `TERNSHIFT_QWEN4_GEMV_LANES`.
	gemv_lanes_dense:                [Qwen4_Vk_Hybrid_Gemv]int,
	gemv_lanes_moe:                  [Qwen4_Vk_Hybrid_Gemv]int,
	// Disables the K-split dense GEMV dispatch (`TERNSHIFT_QWEN4_GEMV_SPLIT=0`)
	// so every GEMV takes the plain row-block kernel, for A/B measurement.
	gemv_split_disabled:            bool,
	// Blocks on per-layer decode route waits without polling first
	// (`TERNSHIFT_QWEN4_DECODE_SPIN=0`, for A/B).
	decode_spin_disabled:            bool,
	// Stores the F32 GPU router as BF16 (`TERNSHIFT_QWEN4_ROUTER_BF16=1`):
	// half the bytes, and batched routing on the GPU for any chunk size.
	router_bf16:                     bool,
	decode_max_promotions_per_token: int,
	stream_decode_misses:            bool,
	promote_hysteresis_margin:       u32,
	residency_phase:                 Qwen4_Residency_Phase,
	decode_tokens:                   u64,
	// Prefill routed-expert CPU fraction (permille of non-resident rows that
	// would otherwise stream to the GPU offload tier). `prefill_cpu_fixed`
	// keeps the share fixed for reproducible prefill; the adaptive controller
	// is opt-in via `TERNSHIFT_QWEN4_PREFILL_CPU_ADAPT=1`.
	prefill_cpu_permille:            int,
	prefill_cpu_fixed:               bool,
	prefill_debug:                   bool,
	last_vk_error:     vk.Vk_Error,
	// residency_profile/profile_path borrow the caller's heat profile (see
	// Qwen4_Vk_Hybrid_Options); saved on clean destroy when tokens were
	// recorded. Nil profile = off.
	residency_profile: ^Residency_Profile,
	profile_path:      string,
	// lora is the active adapter's GPU runtime. Base GGUF weights stay immutable.
	lora:              Qwen4_Vk_LoRA_Runtime,
	// Optional `prism.hadamard.*` runtime state (zero/unallocated when disabled).
	hadamard_enabled:             bool,
	hadamard_signs:               []Qwen4_Vk_Hadamard_Sign_Buf,
	hadamard_input_set:           vulkan.DescriptorSet,
	hadamard_batched_swiglu_set:  vulkan.DescriptorSet,
	hadamard_expert_swiglu_set:   vulkan.DescriptorSet,
	// router_fast_suspended records a fast Q8_0/BF16 router mode disabled for
	// an active router LoRA adapter; it is restored when the router target
	// leaves the adapter.
	router_fast_suspended: bool,
	saved_router_mode:     Qwen4_Router_Mode,
	saved_router_bf16:     bool,
	// fitq_vk holds the FITQ 2.0 dense GPU executor when weights.is_fitq is true.
	fitq_vk:               ^Qwen4_Vk_Fitq,
}

// qwen4_vk_hybrid_error_string names an initialization or forward failure.
qwen4_vk_hybrid_error_string :: proc(err: Qwen4_Vk_Hybrid_Error) -> string {
	switch err {
	case .None:
		return "no error"
	case .Invalid_Argument:
		return "invalid hybrid MoE argument"
	case .Unsupported_Device:
		return "Vulkan device lacks required subgroup, workgroup, or storage buffer limits"
	case .Unsupported_Weights:
		return "Qwen4 weights are not supported by the hybrid MoE path"
	case .Out_Of_Memory:
		return "host allocation failed"
	case .Residency_Init_Failed:
		return "expert residency manager initialization failed"
	case .Vulkan:
		return "Vulkan operation failed"
	case .Non_Finite_Logits:
		return "no finite logits"
	case .Context_Exceeds_VRAM:
		return "Qwen4 context and fixed Vulkan allocations exceed the VRAM budget"
	case .Mtp_Prefill:
		return "failed to populate Qwen4 MTP KV during trunk prefill"
	}
	return "unknown error"
}

// qwen4_vk_hybrid_init loads each block's shared expert into
// device-local buffers, sizes the global expert slab pool from the supplied
// resource budget, and allocates every forward scratch buffer up front.
//
// A zero `vram_total_bytes` queries the device and subtracts the VRAM other
// clients hold. `weights` stays borrowed for CPU fallback and promotion uploads;
// the routed expert tensors stay in their shard mapping. On failure the executor
// is left zeroed and everything already acquired is released.
qwen4_vk_hybrid_init :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	weights: ^Qwen4_Weights,
	options := Qwen4_Vk_Hybrid_Options{},
	allocator := context.allocator,
	loc := #caller_location,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	if executor == nil || weights == nil || len(weights.blocks) != weights.cfg.trunk_block_count ||
		weights.cfg.trunk_block_count <= 0 || weights.cfg.expert_count <= 0 ||
		weights.cfg.expert_used_count <= 0 || weights.cfg.expert_used_count > weights.cfg.expert_count ||
		weights.cfg.embedding_length <= 0 || weights.cfg.expert_ff_len <= 0 ||
		weights.cfg.shared_ff_len <= 0 || options.max_seq < 0 ||
		(weights.cfg.context_length > 0 && options.max_seq > weights.cfg.context_length) {
		return .Invalid_Argument
	}

	// Build in place: the FITQ runtimes and the promotion thread keep the address
	// of the context, so the executor must not move.
	executor^ = {}
	built := executor
	built.allocator = allocator
	built.weights = weights
	built.freeze_promotions = options.freeze_promotions
	qwen4_vk_hybrid_parse_gemv_lanes(built, os.get_env("TERNSHIFT_QWEN4_GEMV_LANES", context.temp_allocator))
	built.decode_spin_disabled = os.get_env("TERNSHIFT_QWEN4_DECODE_SPIN", context.temp_allocator) == "0"
	built.gemv_split_disabled = os.get_env("TERNSHIFT_QWEN4_GEMV_SPLIT", context.temp_allocator) == "0"
	built.router_bf16 = options.router_bf16 || os.get_env("TERNSHIFT_QWEN4_ROUTER_BF16", context.temp_allocator) == "1"
	built.verify_route = os.get_env("TERNSHIFT_QWEN4_VERIFY_ROUTE", context.temp_allocator) == "1"
	built.prefill_cpu_permille = QWEN4_VK_HYBRID_PREFILL_CPU_PERMILLE_SEED
	built.prefill_cpu_fixed = os.get_env("TERNSHIFT_QWEN4_PREFILL_CPU_ADAPT", context.temp_allocator) != "1"
	if value, found := os.lookup_env("TERNSHIFT_QWEN4_PREFILL_CPU_PERMILLE", context.temp_allocator); found {
		if parsed, ok := strconv.parse_int(value); ok {
			built.prefill_cpu_permille = clamp(parsed, 0, 1000)
			built.prefill_cpu_fixed = true
		}
	}
	built.prefill_debug = os.get_env("TERNSHIFT_QWEN4_PREFILL_DEBUG", context.temp_allocator) == "1"
	built.decode_max_promotions_per_token = 1
	built.stream_decode_misses = options.stream_decode_misses ||
		os.get_env("TERNSHIFT_QWEN4_STREAM_EXPERTS", context.temp_allocator) == "1"
	built.promote_hysteresis_margin = QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN
	built.residency_profile = options.residency_profile
	built.profile_path = options.profile_path
	built.hadamard_enabled = weights.cfg.hadamard.enabled
	defer if err != .None {
		last_vk_error := executor.last_vk_error
		qwen4_vk_hybrid_destroy(executor, loc)
		executor^ = {}
		executor.last_vk_error = last_vk_error
	}

	if vk_err := vk.vk_init_with_options(&built.ctx, {
		low_priority = options.low_priority,
		on_submit_timeout = options.on_submit_timeout,
	}); vk_err != .None {
		built.last_vk_error = vk_err
		return .Vulkan
	}
	if issue := vk.inference_device_issue(&built.ctx.caps); issue != "" {
		fmt.eprintfln("ternshift: %s: %s", vk.device_name(&built.ctx), issue)
		return .Unsupported_Device
	}
	if built.weights.is_fitq {
		if fitq_err := qwen4_vk_fitq_init(built, weights, options, allocator, loc, init_pool = false); fitq_err != .None {
			return fitq_err
		}
	}
	if !qwen4_vk_hybrid_weights_supported(built) {
		return .Unsupported_Weights
	}

	if layout_err := qwen4_vk_hybrid_prepare_layout(built, options, loc); layout_err != .None {
		return layout_err
	}
	if built.router_mode == .Q8_0_Host {
		if quantized_err := qwen4_vk_hybrid_init_quantized_router(built, loc); quantized_err != .None {
			return quantized_err
		}
	}
	if pipeline_err := qwen4_vk_hybrid_load_pipelines(built); pipeline_err != .None {
		return pipeline_err
	}
	if built.trunk_enabled {
		qwen4_vk_hybrid_batch_warm_pipelines(built)
	}
	if buffer_err := qwen4_vk_hybrid_allocate_buffers(built, loc); buffer_err != .None {
		return buffer_err
	}
	if upload_err := qwen4_vk_hybrid_upload_dense_weights(built); upload_err != .None {
		return upload_err
	}
	if built.trunk_enabled {
		if trunk_err := qwen4_vk_hybrid_upload_trunk_weights(built); trunk_err != .None {
			return trunk_err
		}
	}
	if descriptor_err := qwen4_vk_hybrid_create_descriptor_pool(built); descriptor_err != .None {
		return descriptor_err
	}
	if descriptor_err := qwen4_vk_hybrid_create_descriptors(built); descriptor_err != .None {
		return descriptor_err
	}
	if built.weights.is_fitq && built.fitq_vk != nil {
		if pool_err := qwen4_vk_fitq_pool_init_standalone(built, weights, options, allocator, loc); pool_err != .None {
			return pool_err
		}
	}
	if built.residency.total_slabs > 0 {
		limit := 1
		if built.ctx.has_dedicated_transfer && !built.stream_decode_misses &&
		   built.residency.total_slabs >= len(built.layers)*weights.cfg.expert_used_count {
			limit = QWEN4_VK_HYBRID_MAX_ASYNC_PROMOTIONS_PER_TOKEN
		}
		if ring_err := vk.transfer_ring_init(&built.ctx, &built.promotion_ring, built.slab_stride, max(vk.TRANSFER_RING_SLOTS, limit)); ring_err == .Device_Lost {
			return qwen4_vk_hybrid_vk_failure(built, ring_err)
		} else if ring_err == .None {
			built.decode_max_promotions_per_token = limit
		}
	}
	if built.residency_profile != nil &&
	   residency_profile_seed_table(&built.residency, built.residency_profile.scores, RESIDENCY_PROFILE_PRIOR_WEIGHT) == .None {
		qwen4_vk_hybrid_preload_from_profile(built)
	}

	// The CPU MoE workspace sizes the per-expert SwiGLU arena by the absolute
	// expert id the tiled path indexes, not by the miss count.
	threads := options.cpu_threads
	if threads <= 0 {
		threads = QWEN4_VK_HYBRID_DEFAULT_CPU_THREADS
	}
	if !qwen4_moe_cpu_scratch_init(
		&built.moe_cpu,
		weights.cfg.embedding_length,
		weights.cfg.expert_ff_len,
		weights.cfg.expert_count,
		1,
		threads,
		weights.cfg.expert_count,
		weights.cfg.trunk_block_count,
		allocator,
		loc,
		enable_hadamard = built.hadamard_enabled,
	) {
		return .Out_Of_Memory
	}

	// Every MoE block (and the GPU-trunk dense lead) reuses these for every
	// layer and every token, so they are allocated here instead of once per
	// submission.
	for &slot in built.decode_submits {
		if slot_err := vk.create_command_resources(&built.ctx, &slot); slot_err != .None {
			built.last_vk_error = slot_err
			return .Vulkan
		}
	}

	return .None
}

// qwen4_vk_hybrid_init_quantized_router copies every block's F32 gate table
// into a Q8_0 table and sizes the workspace the host router needs. A gate table
// whose row width is not a whole Q8_0 block cannot be quantized, which makes the
// requested fast mode unsupported for those weights.
@(private)
qwen4_vk_hybrid_init_quantized_router :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	loc := #caller_location,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	tables, tables_err := make([]Qwen4_Router_Cpu_Quantized, cfg.trunk_block_count, executor.allocator, loc)
	if tables_err != nil {
		return .Out_Of_Memory
	}
	executor.router_quantized = tables
	if scratch_err := cpu.scratch_init(
		&executor.router_scratch,
		cfg.embedding_length,
		1,
		executor.allocator,
		loc,
	); scratch_err != nil {
		return .Out_Of_Memory
	}
	for layer in 0 ..< cfg.trunk_block_count {
		block := &executor.weights.blocks[layer]
		gate_w, ok := tensor_view_f32(block.ffn_gate_inp)
		if !ok {
			return .Unsupported_Weights
		}
		router, router_err := qwen4_router_cpu_quantized_init(
			gate_w,
			cfg.embedding_length,
			cfg.expert_count,
			executor.allocator,
		)
		if router_err == .Invalid_Argument {
			return .Unsupported_Weights
		}
		if router_err != nil {
			return .Out_Of_Memory
		}
		executor.router_quantized[layer] = router
	}
	return .None
}

// qwen4_vk_hybrid_preload_from_profile places the profile's top experts in
// free slabs by estimated miss savings and uploads each placed expert, so
// token 1 already routes hot experts on the GPU. Placement only: routing
// and arithmetic are unchanged, so outputs match the cold-start run up to
// the existing CPU-vs-GPU tier rounding.
@(private)
qwen4_vk_hybrid_preload_from_profile :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	profile := executor.residency_profile
	if profile == nil || len(executor.slabs) == 0 {
		return
	}
	manager := &executor.residency
	for {
		best := residency_preload_candidate(manager, profile.scores)
		if best < 0 {
			break
		}
		layer := best/manager.expert_count
		expert := best%manager.expert_count
		slab := residency_next_slab(manager, layer, expert)
		if slab < 0 {
			break
		}
		if qwen4_vk_hybrid_upload_expert(executor, layer, expert, slab) != .None {
			break
		}
		residency_place_expert(manager, slab, layer, expert)
		qwen4_vk_hybrid_finish_upload(executor, slab, true)
		manager.warm_start = true
	}
}

// qwen4_vk_hybrid_save_residency_profile persists the live hit table on
// clean close through the atomic writer. It writes only when tokens were
// recorded for this run, promotions are not frozen, and again respects
// TERNSHIFT_NO_DISK_CACHE=1.
@(private)
qwen4_vk_hybrid_save_residency_profile :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	profile := executor.residency_profile
	if profile == nil || executor.profile_path == "" || executor.freeze_promotions || residency_profile_disk_cache_disabled() {
		return
	}
	mgr := &executor.fitq_vk.pool.residency if executor.fitq_vk != nil else &executor.residency
	residency_profile_record_tokens(profile, executor.decode_tokens)
	_, _ = residency_profile_flush(executor.profile_path, profile, mgr)
}

// qwen4_vk_hybrid_last_vk_error reports the Vulkan failure behind the last
// `.Vulkan` result, including one from a failed init.
qwen4_vk_hybrid_last_vk_error :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> vk.Vk_Error {
	if executor == nil {
		return .None
	}
	return executor.last_vk_error
}

// qwen4_vk_hybrid_destroy releases every Vulkan object and host allocation. It
// is safe on a zero executor and after a partial initialization failure.
qwen4_vk_hybrid_destroy :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location) -> Qwen4_Vk_Hybrid_Error {
	if executor == nil {
		return .None
	}
	if executor.ctx.device != nil {
		if vk.submission_wait_failed(&executor.ctx) {
			return qwen4_vk_hybrid_vk_failure(executor, vk.submission_status(&executor.ctx))
		}
		if err := qwen4_vk_hybrid_wait_pending(executor); err != .None && executor.last_vk_error != .Device_Lost {
			return err
		}
		if executor.fitq_vk != nil {
			qwen4_vk_hybrid_save_residency_profile(executor)
			qwen4_vk_fitq_destroy(executor, loc)
		} else {
			qwen4_vram_log_fdinfo("vk", always = true)
		}
		qwen4_lookahead_destroy(executor)
		if err := vk.transfer_ring_destroy(&executor.ctx, &executor.promotion_ring); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		if executor.batch != nil {
			executor.batch.submit.in_flight = false
			for &slot in executor.batch.split_submits {
				slot.in_flight = false
			}
			executor.batch.verify_experts.in_flight = false
		}
		for &slot in executor.decode_submits {
			slot.in_flight = false
		}
		vk.descriptor_arena_destroy(&executor.ctx, &executor.descriptors)
		for &layer in executor.layers {
			for &buffer in layer.weights {
				vk.destroy_buffer(&executor.ctx, &buffer)
			}
			for &buffer in layer.trunk_weights {
				vk.destroy_buffer(&executor.ctx, &buffer)
			}
		}
		for &sparse in executor.sparse_slabs {
			vk.destroy_sparse_buffer(&executor.ctx, &sparse, executor.allocator)
		}
		if len(executor.sparse_slabs) == 0 {
			for &buffer in executor.slab_pool {
				vk.destroy_buffer(&executor.ctx, &buffer)
			}
		}
		qwen4_vk_hybrid_destroy_buffers(executor)
		qwen4_vk_hybrid_destroy_trunk_buffers(executor)
		qwen4_vk_hybrid_batch_destroy(executor)
		qwen4_vk_hybrid_destroy_bind_buffers(executor)
		vk.destroy_buffer(&executor.ctx, &executor.output_weight)
		vk.destroy_buffer(&executor.ctx, &executor.argmax_partials)
		vk.destroy_buffer(&executor.ctx, &executor.head_norm)
		vk.destroy_buffer(&executor.ctx, &executor.head_norm_scaled)
		vk.destroy_buffer(&executor.ctx, &executor.head_down)
		vk.destroy_buffer(&executor.ctx, &executor.head_up)
		for &slot in executor.decode_submits {
			vk.destroy_command_resources(&executor.ctx, &slot)
		}
		qwen4_vk_decode_graph_destroy(executor, loc)
		qwen4_vk_lora_runtime_destroy(&executor.lora)
		vk.destroy_buffer(&executor.ctx, &executor.transfer_staging)
		for &pipeline in executor.pipelines.gemv {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &row in executor.pipelines.gemv_split {
			for &pipeline in row {
				vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
			}
		}
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.route)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.combine)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.swiglu)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.shared_gate_up_q8)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.moe_gate_up)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.moe_gate_up_q4)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.moe_down)
		for &pipeline in executor.pipelines.moe_iq_gate_up {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in executor.pipelines.moe_iq_down {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.gdn)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.gdn_decode)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.qsa)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.qsa_prefill)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.qsa_split)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.qsa_score)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.qsa_score_prefill)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.qsa_select)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.ple)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.hc)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.hc_norm)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.hc_fused)
		for &pipeline in executor.pipelines.hc_premix_down {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &pipeline in executor.pipelines.hc_premix_up {
			vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
		}
		for &row in executor.pipelines.hc_premix_down_m {
			for &pipeline in row {
				vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
			}
		}
		for &row in executor.pipelines.hc_premix_up_m {
			for &pipeline in row {
				vk.destroy_compute_pipeline(&executor.ctx, &pipeline)
			}
		}
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.argmax)
		vk.destroy_compute_pipeline(&executor.ctx, &executor.pipelines.hadamard)
		for &entry in executor.hadamard_signs {
			vk.destroy_buffer(&executor.ctx, &entry.buffer)
		}
	}
	delete(executor.hadamard_signs, executor.allocator, loc)
	executor.hadamard_signs = nil
	if !executor.freeze_promotions && (executor.weights == nil || !executor.weights.is_fitq) {
		qwen4_vk_hybrid_save_residency_profile(executor)
	}
	residency_manager_destroy(&executor.residency, loc)
	qwen4_moe_cpu_scratch_destroy(&executor.moe_cpu, loc)
	for &router in executor.router_quantized {
		qwen4_router_cpu_quantized_destroy(&router)
	}
	cpu.scratch_destroy(&executor.router_scratch)
	delete(executor.router_quantized, executor.allocator, loc)
	delete(executor.layers, executor.allocator, loc)
	delete(executor.slabs, executor.allocator, loc)
	delete(executor.slab_pool, executor.allocator, loc)
	delete(executor.records, executor.allocator, loc)
	delete(executor.sparse_slabs, executor.allocator, loc)
	delete(executor.batched_sets, executor.allocator, loc)
	delete(executor.batched_entries, executor.allocator, loc)
	delete(executor.batched_groups, executor.allocator, loc)
	delete(executor.selected_ids_host, executor.allocator, loc)
	delete(executor.selected_weights_host, executor.allocator, loc)
	delete(executor.gpu_weights_host, executor.allocator, loc)
	delete(executor.gpu_slots_host, executor.allocator, loc)
	delete(executor.route_check_ids, executor.allocator, loc)
	delete(executor.route_check_weights, executor.allocator, loc)
	delete(executor.cpu_partial_host, executor.allocator, loc)
	delete(executor.accesses, executor.allocator, loc)
	delete(executor.slab_indices, executor.allocator, loc)
	delete(executor.cpu_gate, executor.allocator, loc)
	delete(executor.cpu_up, executor.allocator, loc)
	delete(executor.cpu_swiglu, executor.allocator, loc)
	delete(executor.cpu_down, executor.allocator, loc)
	delete(executor.cpu_refs, executor.allocator, loc)
	delete(executor.router_ids_host, executor.allocator, loc)
	delete(executor.router_logits_host, executor.allocator, loc)
	vk.vk_destroy(&executor.ctx)
	executor^ = {}
	return .None
}

// qwen4_vk_hybrid_set_lora installs (or clears, with nil) the active adapter's
// GPU runtime. Unsupported targets, executor modes and pipeline resources are
// validated before queued work is drained; a failed upload leaves the previous
// runtime intact. A router LoRA suspension of an incompatible fast router mode
// is recorded only after the replacement runtime commits, and is restored when
// the adapter stops targeting the router.
qwen4_vk_hybrid_set_lora :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	adapter: ^LoRA_Adapter,
	allocator := context.allocator,
) -> (failure: string) {
	if executor == nil || executor.ctx.device == nil {
		return fmt.aprintf("Qwen4 Vulkan executor is not initialized", allocator = allocator)
	}
	if adapter != nil && (len(adapter.pairs) > 0 || len(adapter.expert_pairs) > 0) {
		if executor.weights == nil || !executor.trunk_enabled ||
		   len(executor.layers) != executor.weights.cfg.trunk_block_count {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA requires the GPU dense trunk executor mode",
				allocator = allocator,
			)
		}
		max_buffer_bytes := u64(executor.ctx.caps.max_storage_buffer_range)
		if validation := qwen4_vk_lora_validate_adapter(
			executor.weights, adapter, QWEN4_VK_HYBRID_BATCH_MAX_TOKENS, allocator,
			max_buffer_bytes,
		); validation != "" {
			return validation
		}
		if !executor.ctx.caps.push_descriptor {
			return fmt.aprintf(
				"Vulkan device lacks push descriptors required for Qwen4 LoRA",
				allocator = allocator,
			)
		}
		for key, _ in adapter.pairs {
			if key == "output.weight" || key == "output_hc_down.weight" || key == "output_hc_up.weight" {
				continue
			}
			layer, target, parsed := qwen4_lora_parse_target_name(key)
			if !parsed {
				continue
			}
			switch target {
			case .Ffn_Gate_Shexp, .Ffn_Up_Shexp, .Ffn_Down_Shexp:
				if !executor.layers[layer].shared_gpu || executor.weights.is_fitq {
					return fmt.aprintf(
						"Qwen4 Vulkan LoRA target %q requires the GPU shared expert on block %d",
						key, layer, allocator = allocator,
					)
			}
			case .Attn_Qkv_Gate, .Ssm_Beta_Alpha, .Ssm_Out, .Attn_Q, .Attn_K, .Attn_V, .Attn_Output,
			     .Hc_Attn_Down, .Hc_Attn_Inject, .Hc_Attn_Down_Inject, .Hc_Attn_Up,
			     .Hc_Ffn_Down, .Hc_Ffn_Inject, .Hc_Ffn_Down_Inject, .Hc_Ffn_Up:
			case .Indexer_Q, .Indexer_K, .Ple_Key, .Ple_Value, .Ffn_Gate_Inp:
			}
		}
		if pipeline_failure := qwen4_vk_lora_runtime_prepare(&executor.ctx, &executor.lora, allocator); pipeline_failure != "" {
			return pipeline_failure
		}
	}
	has_router := adapter != nil && len(adapter.pairs) > 0 &&
		qwen4_vk_lora_adapter_has_router_target(adapter)
	fast_router_incompatible := has_router &&
		(executor.router_mode == .Q8_0_GPU || executor.router_mode == .Q8_0_Host || executor.router_bf16)
	if err := qwen4_vk_hybrid_wait_pending(executor); err != .None {
		return fmt.aprintf("cannot drain Qwen4 work for the LoRA swap: %s", qwen4_vk_hybrid_error_string(err), allocator = allocator)
	}
	if err := vk.wait_queued_work(&executor.ctx, "LoRA swap", true); err != .None {
		return fmt.aprintf("cannot drain Vulkan work for the LoRA swap: %s", vk.vk_error_string(err), allocator = allocator)
	}
	failure = qwen4_vk_lora_runtime_set(
		&executor.ctx, &executor.lora, executor.weights, adapter,
		QWEN4_VK_HYBRID_BATCH_MAX_TOKENS, allocator,
	)
	if failure == "" {
		if executor.router_fast_suspended {
			if !has_router {
				executor.router_mode = executor.saved_router_mode
				executor.router_bf16 = executor.saved_router_bf16
				executor.router_fast_suspended = false
				executor.saved_router_mode = .F32_Host
				executor.saved_router_bf16 = false
			}
		} else if fast_router_incompatible {
			executor.saved_router_mode = executor.router_mode
			executor.saved_router_bf16 = executor.router_bf16
			executor.router_mode = .F32_Host
			executor.router_bf16 = false
			executor.router_fast_suspended = true
		}
		qwen4_vk_hybrid_invalidate_recorded_slots(executor)
	}
	return failure
}

// qwen4_vk_hybrid_invalidate_recorded_slots drops every pre-recorded decode
// and verify command slot, so a command cached under one adapter generation is
// never submitted under another. Called after a successful adapter swap.
@(private)
qwen4_vk_hybrid_invalidate_recorded_slots :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	if executor == nil {
		return
	}
	for &layer in executor.decode_graph.layers {
		layer.route_cached = false
		layer.experts_cached = false
		layer.stream_cached = false
	}
	executor.decode_graph.tail_cached = false
	if executor.batch != nil {
		for &slots in executor.batch.verify_graph.layers {
			slots.route_cached = false
			slots.experts_cached = false
		}
		executor.batch.verify_graph.tokens = 0
		executor.batch.verify_graph.snap_rec = {}
		executor.batch.verify_graph.snap_conv = {}
	}
}

@(private)
qwen4_vk_hybrid_lora_active :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	return executor != nil && qwen4_vk_lora_active(&executor.lora)
}

@(private)
qwen4_vk_hybrid_lora_targets :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	target: Qwen4_LoRA_Target,
) -> bool {
	return executor != nil && qwen4_vk_lora_target_active(&executor.lora, layer, target)
}

@(private)
qwen4_vk_hybrid_apply_lora :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
	target: Qwen4_LoRA_Target,
	src_buf: ^vk.Buffer,
	src_offset_bytes: u64,
	src_stride: int,
	dst_buf: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_stride: int,
	tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	if !qwen4_vk_hybrid_lora_active(executor) {
		return .None
	}
	if err := qwen4_vk_lora_apply(
		&executor.lora, command, layer, target,
		src_buf, src_offset_bytes, src_stride,
		dst_buf, dst_offset_bytes, dst_stride, tokens,
	); err != .None {
		return .Invalid_Argument
	}
	return .None
}

@(private)
qwen4_vk_hybrid_apply_expert_lora :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
	target: Qwen4_LoRA_Expert_Target,
	expert: int,
	src_buf: ^vk.Buffer,
	src_offset_bytes: u64,
	src_stride: int,
	dst_buf: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_stride: int,
	tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	if !qwen4_vk_hybrid_lora_active(executor) {
		return .None
	}
	if err := qwen4_vk_lora_apply_expert(
		&executor.lora, command, layer, target, expert,
		src_buf, src_offset_bytes, src_stride,
		dst_buf, dst_offset_bytes, dst_stride, tokens,
	); err != .None {
		return .Invalid_Argument
	}
	return .None
}

@(private)
qwen4_vk_hybrid_apply_output_lora :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	src_buf: ^vk.Buffer,
	src_offset_bytes: u64,
	src_stride: int,
	dst_buf: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_stride: int,
	tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	if !qwen4_vk_hybrid_lora_active(executor) {
		return .None
	}
	if err := qwen4_vk_lora_apply_output(
		&executor.lora, command,
		src_buf, src_offset_bytes, src_stride,
		dst_buf, dst_offset_bytes, dst_stride, tokens,
	); err != .None {
		return .Invalid_Argument
	}
	return .None
}

@(private)
qwen4_vk_hybrid_apply_cpu_lora :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst, src: []f32,
	view: Tensor_View,
	tokens: int,
) {
	if executor == nil || executor.weights == nil || executor.weights.lora == nil {
		return
	}
	lora_apply_view(executor.weights.lora, dst, src, view, tokens)
}

@(private)
qwen4_vk_hybrid_route_host :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	mixed: []f32,
	tokens: int,
	ids: []i32,
	weights, logits: []f32,
	router_scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	gate := executor.weights.blocks[layer].ffn_gate_inp
	top := cfg.expert_used_count
	if tokens < 0 || gate.cols <= 0 || gate.rows <= 0 ||
	   !qwen4_router_cpu_valid_batch(tokens, gate.cols, gate.rows, top, len(mixed), len(ids), len(weights), len(logits)) {
		return .Unsupported_Weights
	}
	if qwen4_vk_lora_router_active(&executor.lora, layer) &&
	   (executor.router_mode == .Q8_0_Host || executor.router_mode == .Q8_0_GPU || executor.router_bf16) {
		return .Unsupported_Weights
	}
	logits_slice := logits[:tokens*gate.rows]
	non_finite := false
	if tokens > 0 {
		if executor.router_mode == .Q8_0_Host {
			router := &executor.router_quantized[layer]
			if router == nil || router.dim != gate.cols || router.n_experts != gate.rows ||
			   !qwen4_router_finite(mixed[:tokens*gate.cols], &non_finite) ||
			   !qwen4_router_cpu_quantized_project(router, mixed, tokens, logits_slice, router_scratch, pool) {
				if non_finite {
					qwen4_host_route_failure(executor, layer, tokens, mixed[:tokens*gate.cols], "q8_0_host_input")
				}
				return .Non_Finite_Logits if non_finite else .Unsupported_Weights
			}
		} else {
			if !qwen4_matrix_dtype(gate.dtype) || gate.cols%tensor.dtype_block_elements(gate.dtype) != 0 ||
			   len(gate.data) != gate.rows*tensor_view_row_bytes(gate) {
				return .Unsupported_Weights
			}
			if gate.dtype == .F32 && !qwen4_vk_lora_router_active(&executor.lora, layer) {
				gate_w, ok := tensor_view_f32(gate)
				if !ok || !qwen4_router_cpu_route_batch(gate_w, mixed, tokens, gate.cols, gate.rows, top, ids, weights, logits_slice, pool, &non_finite) {
					if non_finite {
						qwen4_host_route_failure(executor, layer, tokens, mixed[:tokens*gate.cols], "f32_host_route")
					}
					return .Non_Finite_Logits if non_finite else .Unsupported_Weights
				}
				return .None
			}
			qwen4_router_project_stored(logits_slice, gate, mixed, tokens, pool)
		}
		if !qwen4_vk_lora_apply_host_router(
			&executor.lora, layer, logits_slice, mixed[:tokens*gate.cols], tokens,
		) {
			return .Unsupported_Weights
		}
	}
	if !qwen4_router_cpu_select_batch(logits_slice, ids, weights, tokens, gate.rows, top, pool, &non_finite) {
		if non_finite {
			qwen4_host_route_failure(executor, layer, tokens, mixed[:tokens*gate.cols], "host_select")
		}
		return .Non_Finite_Logits if non_finite else .Unsupported_Weights
	}
	return .None
}

@(private)
qwen4_gpu_route_check :: proc(ids: []u32, experts: int) -> Qwen4_Vk_Hybrid_Error {
	for expert in ids {
		if expert == max(u32) {
			return .Non_Finite_Logits
		}
		if expert >= u32(experts) {
			return .Unsupported_Weights
		}
	}
	return .None
}

// qwen4_vk_hybrid_route_plan consumes one block's route and resolves the
// L1/L2 split: the selected experts, the compacted GPU weights, the CPU miss
// refs and any promotions (uploads included) are all settled here, so the GPU
// experts can be recorded immediately afterwards. It is the shared first half
// of `qwen4_vk_hybrid_moe_forward` and of the pipelined GPU-trunk loop; the
// caller owns the `mixed` activation's validity. `scratch`/`pool` feed the
// optional route verification only.
@(private)
qwen4_vk_hybrid_route_plan :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	step: u64,
	mixed: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	precomputed_route := false,
) -> (gpu_count: int, cpu_count: int, err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.route_plan", u64(layer))
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	top_k := cfg.expert_used_count

	if precomputed_route {
		qwen4_gpu_route_check(executor.selected_ids_host[:top_k], cfg.expert_count) or_return
	} else {
		qwen4_vk_hybrid_route_host(
			executor, layer, mixed[:width], 1, executor.router_ids_host,
			executor.selected_weights_host, executor.router_logits_host, &executor.router_scratch, pool,
		) or_return
		for slot in 0 ..< top_k {
			expert := executor.router_ids_host[slot]
			if expert < 0 || int(expert) >= cfg.expert_count {
				return 0, 0, .Unsupported_Weights
			}
			executor.selected_ids_host[slot] = u32(expert)
		}
	}
	qwen4_route_trace(executor.route_trace, layer, 1, executor.selected_ids_host[:top_k])
	if executor.verify_route {
		qwen4_vk_hybrid_verify_route(executor, layer, mixed[:width], scratch, pool)
	}
	for &value in executor.cpu_partial_host {
		value = 0
	}
	executor.counters.forwards += 1

	qwen4_vk_hybrid_poll_promotions(executor) or_return
	decode_cap := executor.decode_max_promotions_per_token
	decode_fill_cap := -1
	async_promotions := executor.residency_phase == .Decode && executor.promotion_ring.timeline != 0
	if async_promotions {
		decode_cap = qwen4_vk_hybrid_async_promotion_cap(executor, step)
		decode_fill_cap = qwen4_vk_hybrid_async_fill_cap(executor, step)
	} else if executor.freeze_promotions {
		decode_cap = 0
	}
	_, plan_ok := qwen4_vk_hybrid_plan_routes(
		&executor.residency,
		layer,
		executor.selected_ids_host[:top_k],
		step,
		executor.accesses[:top_k],
		executor.slab_indices[:top_k],
		decode_cap,
		executor.promote_hysteresis_margin,
		executor.residency_phase,
		decode_fill_cap,
	)
	if !plan_ok {
		return 0, 0, .Unsupported_Weights
	}
	cpu_refs := executor.cpu_refs[:top_k]
	promotion_err: Qwen4_Vk_Hybrid_Error
	for slot in 0 ..< top_k {
		expert := int(executor.selected_ids_host[slot])
		slab := executor.slab_indices[slot]
		queued := async_promotions && slab >= 0 && executor.accesses[slot] == .Promoted
		if slab >= 0 && executor.accesses[slot] == .Promoted {
			if queued {
				if promotion_err == .None {
					residency_reserve_upload(&executor.residency, slab)
					promotion_err = qwen4_vk_hybrid_queue_promotion(executor, slab)
				} else {
					qwen4_vk_hybrid_finish_upload(executor, slab, false)
				}
			}
			if queued || !qwen4_vk_hybrid_upload_promotion(executor, slab) {
				slab = -1
				executor.slab_indices[slot] = -1
			}
		}
		if slab < 0 {
			executor.gpu_slots_host[slot] = -1
			cpu_refs[cpu_count] = Qwen4_Moe_Cpu_Expert_Ref {
				expert_id = expert,
				weight    = executor.selected_weights_host[slot],
			}
			cpu_count += 1
			if executor.accesses[slot] != .Miss && !queued {
				executor.counters.evicted_slots += 1
			}
			continue
		}
		executor.gpu_slots_host[slot] = gpu_count
		executor.gpu_weights_host[gpu_count] = executor.selected_weights_host[slot]
		gpu_count += 1
	}
	if promotion_err != .None {
		return 0, 0, promotion_err
	}
	executor.counters.last_gpu_experts = gpu_count
	executor.counters.last_cpu_experts = cpu_count
	executor.counters.gpu_experts += u64(gpu_count)
	executor.counters.cpu_experts += u64(cpu_count)
	// The compacted routed weights and the CPU partial are read by the combine,
	// so they are published before the expert submission records its barriers.
	mem.copy(executor.buffers.gpu_weights.mapped, raw_data(executor.gpu_weights_host[:gpu_count]), gpu_count*size_of(f32))
	return gpu_count, cpu_count, .None
}

// qwen4_vk_hybrid_batched_format reports which batched gate/up layout a
// block's routed experts can use. Each projection uses whole 256-element
// superblocks. Unimplemented combinations stay on the per-expert GEMV path.
qwen4_vk_hybrid_batched_format :: proc(
	gate, up, down: tensor.DType,
	width, ff: int,
) -> Qwen4_Vk_Hybrid_Batched_Format {
	if gate != up || width <= 0 || ff <= 0 || width%256 != 0 || ff%256 != 0 {
		return .None
	}
	if gate == .Q8_0 && down == .Q8_0 {
		return .None
	}
	if gate == .F32 || down == .F32 || !qwen4_matrix_dtype(gate) || !qwen4_matrix_dtype(down) {
		return .None
	}
	if down == .Q5_K {
		#partial switch gate {
		case .IQ4_XS:
			return .IQ4_XS
		case .Q4_K:
			return .Q4_K
		}
	}
	return .IQ
}

@(private)
qwen4_vk_hybrid_iq_batch_supported :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	cfg := &executor.weights.cfg
	if executor.residency.total_slabs <= 0 {
		return false
	}
	for &block in executor.weights.blocks[:cfg.trunk_block_count] {
		if qwen4_vk_hybrid_batched_format(
			block.ffn_gate_exps.dtype, block.ffn_up_exps.dtype, block.ffn_down_exps.dtype,
			cfg.embedding_length, cfg.expert_ff_len,
		) == .IQ {
			return true
		}
	}
	return false
}

// qwen4_vk_hybrid_batched_plan builds the expert table of one MoE block.
// `slab_indices[i]` is the slab of routed selection `i` (negative for a CPU
// miss) and `gpu_slots[i]` its compacted GPU slot. Entries are grouped by slab
// chunk in ascending chunk order, keeping selection order inside a chunk, and
// each group becomes one batched dispatch per phase. Offsets are in 16-byte
// units inside the chunk. `ok` is false when an offset is not 16-byte aligned,
// does not fit 32 bits, or the outputs are too small.
qwen4_vk_hybrid_batched_plan :: proc(
	slab_indices, gpu_slots: []int,
	slabs_per_chunk: int,
	slab_stride, up_offset, down_offset: u64,
	entries: []Qwen4_Vk_Hybrid_Batched_Entry,
	groups: []Qwen4_Vk_Hybrid_Batched_Group,
	selections_per_row: int,
	bias := 0,
) -> (entry_count: int, group_count: int, ok: bool) {
	if slabs_per_chunk <= 0 || selections_per_row <= 0 || len(gpu_slots) < len(slab_indices) ||
	   slab_stride%16 != 0 || up_offset%16 != 0 || down_offset%16 != 0 {
		return 0, 0, false
	}
	hits := 0
	for slab in slab_indices {
		if slab >= 0 {
			hits += 1
		}
	}
	if hits > len(entries) || hits > len(groups) {
		return 0, 0, false
	}
	last_chunk := -1
	for entry_count < hits {
		// The next chunk is the smallest one above the last emitted.
		chunk := -1
		for slab in slab_indices {
			if slab < 0 {
				continue
			}
			candidate := (slab+bias)/slabs_per_chunk
			if candidate > last_chunk && (chunk < 0 || candidate < chunk) {
				chunk = candidate
			}
		}
		if chunk < 0 {
			return 0, 0, false
		}
		first := entry_count
		for slab, selection in slab_indices {
			if slab < 0 || (slab+bias)/slabs_per_chunk != chunk {
				continue
			}
			base := u64((slab+bias)%slabs_per_chunk)*slab_stride
			down_end := base+down_offset
			if gpu_slots[selection] < 0 || u64(gpu_slots[selection]) > u64(max(u32)) || down_end/16 > u64(max(u32)) {
				return 0, 0, false
			}
			entries[entry_count] = Qwen4_Vk_Hybrid_Batched_Entry {
				gate      = u32(base/16),
				up        = u32((base+up_offset)/16),
				down      = u32(down_end/16),
				slot      = u32(gpu_slots[selection]),
				input_row = u32(selection/selections_per_row),
			}
			entry_count += 1
		}
		groups[group_count] = Qwen4_Vk_Hybrid_Batched_Group {
			chunk = chunk,
			first = first,
			count = entry_count-first,
		}
		group_count += 1
		last_chunk = chunk
	}
	return entry_count, group_count, true
}

// qwen4_vk_hybrid_dispatch_batched records one batched expert dispatch over
// `count` table entries. `kernel` is the per-expert GEMV whose lane split the
// batched shader reuses, so both paths fold every row identically; `params`
// carries the remaining push constants and receives the lane split in place.
@(private)
qwen4_vk_hybrid_dispatch_batched :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	pipeline: ^vk.Compute_Pipeline,
	set: vulkan.DescriptorSet,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	n, k, count: int,
	matrices, inputs: int,
	params: rawptr,
	params_size: u32,
	lanes_per_row_log2: ^u32,
	indirect: ^vk.Buffer = nil,
	indirect_offset: u64 = 0,
) -> Qwen4_Vk_Hybrid_Error {
	if set == 0 || count <= 0 {
		return .Invalid_Argument
	}
	max_groups := executor.ctx.caps.max_compute_workgroup_count
	gemv_params, gemv_plan, plan_ok := qwen4_vk_hybrid_gemv_plan(kernel, n, k, 0, max_groups, executor.gemv_lanes_moe[kernel]-1, executor.ctx.caps.subgroup_size)
	if !plan_ok {
		return .Unsupported_Weights
	}
	plan, plan_err := vk.gemv_plan_make(u32(n), gemv_plan.rows_per_workgroup, u32(count), max_groups)
	if plan_err != .None {
		return .Unsupported_Weights
	}
	lanes_per_row_log2^ = gemv_params.lanes_per_row_log2
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, params, params_size)
	if indirect != nil {
		vk.cmd_describe_dispatch(command, u32(n), u32(k))
		vk.cmd_dispatch_indirect(command, indirect, indirect_offset)
		return .None
	}
	qwen4_trace_matrix(command, kernel, n, k, count, matrices*count)
	vk.cmd_dispatch_gemv(command, plan)
	return .None
}

@(private)
qwen4_vk_hybrid_prepare_batched_experts :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	slab_indices, gpu_slots: []int,
	selections_per_row: int,
) -> ([]Qwen4_Vk_Hybrid_Batched_Group, Qwen4_Vk_Hybrid_Error) {
	layout := qwen4_layer_slab(executor, layer)
	entry_count, group_count, plan_ok := qwen4_vk_hybrid_batched_plan(
		slab_indices,
		gpu_slots,
		qwen4_vk_hybrid_slabs_per_chunk(executor),
		layout.slab_stride,
		layout.up_offset,
		layout.down_offset,
		executor.batched_entries,
		executor.batched_groups,
		selections_per_row,
		qwen4_slab_bias(&executor.residency, layer),
	)
	if !plan_ok {
		return nil, .Invalid_Argument
	}
	groups := executor.batched_groups[:group_count]
	for group in groups {
		if group.chunk >= len(executor.batched_sets) {
			return nil, .Invalid_Argument
		}
	}
	if entry_count > 0 {
		mem.copy(
			executor.buffers.batched_table.mapped,
			raw_data(executor.batched_entries[:entry_count]),
			entry_count*size_of(Qwen4_Vk_Hybrid_Batched_Entry),
		)
		executor.counters.batched_blocks += 1
	}
	return groups, .None
}

@(private)
qwen4_vk_hybrid_record_batched_gate_up :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer, input_rows: int,
	sets: []Qwen4_Vk_Hybrid_Batched_Sets,
	groups: []Qwen4_Vk_Hybrid_Batched_Group,
	indirect: ^vk.Buffer = nil,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(executor.weights.blocks[layer].ffn_gate_exps.dtype)
	if !gate_ok {
		return .Unsupported_Weights
	}
	format := executor.layers[layer].routed_batch
	pipeline := &executor.pipelines.moe_gate_up
	switch format {
	case .IQ: pipeline = &executor.pipelines.moe_iq_gate_up[gate_kernel]
	case .Q4_K: pipeline = &executor.pipelines.moe_gate_up_q4
	case .IQ4_XS, .None:
	}
	for group in groups {
		params := Qwen4_Vk_Hybrid_Batched_Gate_Up_Params {
			n          = u32(cfg.expert_ff_len),
			k          = u32(cfg.embedding_length),
			table_base = u32(group.first),
			out_stride = u32(executor.slot_stride),
			format     = format == .Q4_K ? 1 : 0,
		}
		qwen4_vk_hybrid_dispatch_batched(
			executor, command, pipeline, sets[group.chunk].gate_up,
			gate_kernel, cfg.expert_ff_len, cfg.embedding_length, group.count, 2, min(input_rows, group.count),
			&params, u32(size_of(params)), &params.lanes_per_row_log2,
			indirect, u64(group.chunk)*QWEN4_VK_DECODE_INDIRECT_STRIDE,
		) or_return
		if indirect == nil {
			executor.counters.expert_dispatches += 1
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_record_batched_down :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
	sets: []Qwen4_Vk_Hybrid_Batched_Sets,
	groups: []Qwen4_Vk_Hybrid_Batched_Group,
	indirect: ^vk.Buffer = nil,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	kernel, supported := qwen4_vk_hybrid_dtype_kernel(executor.weights.blocks[layer].ffn_down_exps.dtype)
	if !supported {
		return .Unsupported_Weights
	}
	pipeline := &executor.pipelines.moe_iq_down[kernel] if executor.layers[layer].routed_batch == .IQ else &executor.pipelines.moe_down
	for group in groups {
		params := Qwen4_Vk_Hybrid_Batched_Down_Params {
			n          = u32(cfg.embedding_length),
			k          = u32(cfg.expert_ff_len),
			table_base = u32(group.first),
			act_stride = u32(executor.slot_stride),
			out_stride = u32(cfg.embedding_length),
		}
		qwen4_vk_hybrid_dispatch_batched(
			executor, command, pipeline, sets[group.chunk].down,
			kernel, cfg.embedding_length, cfg.expert_ff_len, group.count, 1, group.count,
			&params, u32(size_of(params)), &params.lanes_per_row_log2,
			indirect, u64(group.chunk)*QWEN4_VK_DECODE_INDIRECT_STRIDE + size_of(vulkan.DispatchIndirectCommand),
		) or_return
		if indirect == nil {
			executor.counters.expert_dispatches += 1
		}
	}
	return .None
}

// qwen4_vk_hybrid_record_gpu_experts_batched records a block whose routed
// experts use the batched shaders. Three phases, two barriers:
//
//   1. per slab chunk: fused gate + up + SwiGLU for every resident expert;
//      shared gate, shared up and the shared gate dot beside them
//   2. per slab chunk: the down projection of every resident expert into its
//      `expert_outputs` row; the shared SwiGLU beside it
//   3. the shared down projection
//
// The routed and shared experts use disjoint scratch (`batched_swiglu` vs
// `expert_gate`/`expert_up`/`expert_swiglu`), so they share each phase. The
// combine reads `expert_outputs` exactly as for the per-expert path.
@(private)
qwen4_vk_hybrid_record_gpu_experts_batched :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
	indirect := false,
) -> Qwen4_Vk_Hybrid_Error {
	vk.cmd_trace_layer(command, layer)
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	top_k := cfg.expert_used_count
	layer_data := &executor.layers[layer]
	args: ^vk.Buffer
	groups: []Qwen4_Vk_Hybrid_Batched_Group
	if indirect {
		args = &executor.decode_graph.indirect
		first_chunk, chunk_count := qwen4_slab_layer_chunks(executor, layer)
		end_chunk := min(first_chunk+chunk_count, executor.decode_graph.resident_groups)
		first_chunk = min(first_chunk, end_chunk)
		groups = executor.decode_graph.groups[first_chunk:end_chunk]
	} else {
		groups = qwen4_vk_hybrid_prepare_batched_experts(
			executor, layer, executor.slab_indices[:top_k], executor.gpu_slots_host[:top_k], top_k,
		) or_return
	}
	dispatches := 0
	defer if !indirect {
		executor.counters.expert_dispatches += u64(dispatches)
	}
	shared_gate_lora := qwen4_vk_hybrid_lora_targets(executor, layer, .Ffn_Gate_Shexp)
	shared_up_lora := qwen4_vk_hybrid_lora_targets(executor, layer, .Ffn_Up_Shexp)
	shared_fused := layer_data.shared_fused_q8 && !shared_gate_lora && !shared_up_lora

	// Phase 1.
	direct_ffn := indirect && executor.decode_graph.direct_ffn_mixed
	routed_sets := executor.batched_sets
	if direct_ffn {
		routed_sets = executor.decode_graph.batched_sets
	}
	if executor.hadamard_enabled {
		if qwen4_hadamard_layer_gate_up(&cfg.hadamard, layer) {
			qwen4_vk_hybrid_dispatch_hadamard(
				executor, command, &executor.buffers.input, &executor.buffers.moe_input,
				0, 0, 1, width, executor.hadamard_input_set,
			) or_return
		} else {
			qwen4_vk_hybrid_cmd_copy_begin(command)
			vk.copy_scope("copy.moe_input")
			qwen4_vk_hybrid_cmd_copy_raw(command, &executor.buffers.input, 0, &executor.buffers.moe_input, 0, u64(width)*size_of(f32))
			qwen4_vk_hybrid_cmd_copy_end(command, false)
		}
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&executor.buffers.moe_input})
	}
	qwen4_vk_hybrid_record_batched_gate_up(executor, command, layer, 1, routed_sets, groups, args) or_return
	if layer_data.shared_gpu {
		shared_ff := layer_data.shared_ff_len
		bias_set := layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Bias)]
		gate_set := layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)]
		up_set := layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)]
		shared_fused_set := layer_data.shared_gate_up_set
		shared_in := &executor.buffers.input
		if direct_ffn {
			shared := &executor.decode_graph.shared_sets[layer]
			bias_set = shared.bias
			gate_set = shared.gate
			up_set = shared.up
			shared_fused_set = shared.gate_up_q8
			shared_in = &executor.trunk_buffers.ffn_mixed
		}
		qwen4_vk_hybrid_dispatch_gemv(
			executor, command, Qwen4_Vk_Hybrid_Gemv.F32,
			bias_set, 1, width, 0,
		) or_return
		if shared_fused {
			qwen4_vk_hybrid_dispatch_shared_gate_up(executor, command, layer, shared_fused_set) or_return
			dispatches += 2 // shared bias + fused gate/up/SwiGLU
		} else {
			qwen4_vk_hybrid_dispatch_gemv(
				executor, command, layer_data.gate_kernel,
				gate_set, shared_ff, width, 0,
			) or_return
			qwen4_vk_hybrid_apply_lora(
				executor, command, layer, .Ffn_Gate_Shexp,
				shared_in, 0, width, &executor.buffers.expert_gate, 0, shared_ff, 1,
			) or_return
			qwen4_vk_hybrid_dispatch_gemv(
				executor, command, layer_data.up_kernel,
				up_set, shared_ff, width, 0,
			) or_return
			qwen4_vk_hybrid_apply_lora(
				executor, command, layer, .Ffn_Up_Shexp,
				shared_in, 0, width, &executor.buffers.expert_up, 0, shared_ff, 1,
			) or_return
			dispatches += 3
		}
	}
	if dispatches == 0 && len(groups) == 0 {
		return .None
	}
	// Phase 2 reads phase 1's batched rows and the shared gate/up rows.
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&executor.buffers.batched_swiglu, &executor.buffers.expert_gate, &executor.buffers.expert_up, &executor.buffers.shared_gate})

	if qwen4_hadamard_layer_down(&cfg.hadamard, layer) {
		qwen4_vk_hybrid_dispatch_hadamard(
			executor, command, &executor.buffers.batched_swiglu, &executor.buffers.batched_swiglu,
			0, 0, top_k, cfg.expert_ff_len, executor.hadamard_batched_swiglu_set,
		) or_return
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&executor.buffers.batched_swiglu})
	}

	// Phase 2.
	qwen4_vk_hybrid_record_batched_down(executor, command, layer, routed_sets, groups, args) or_return
	if !layer_data.shared_gpu {
		return .None
	}
	if !shared_fused {
		qwen4_vk_hybrid_dispatch_swiglu(executor, command, layer_data.shared_ff_len)
		dispatches += 1
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&executor.buffers.expert_swiglu})

	// Phase 3.
	qwen4_vk_hybrid_dispatch_gemv(
		executor, command, layer_data.down_kernel,
		layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Down)], width, layer_data.shared_ff_len, 0,
	) or_return
	qwen4_vk_hybrid_apply_lora(
		executor, command, layer, .Ffn_Down_Shexp,
		&executor.buffers.expert_swiglu, 0, layer_data.shared_ff_len,
		&executor.buffers.shared_out, 0, width, 1,
	) or_return
	dispatches += 1
	return .None
}

// qwen4_vk_hybrid_record_gpu_experts records the slab-resident routed experts
// and (when supported) the shared expert into an already-begun command
// buffer. The caller owns the host-to-compute barrier that publishes
// `buffers.input` and `buffers.gpu_weights` first. Blocks the batched shaders
// can consume take `qwen4_vk_hybrid_record_gpu_experts_batched`; the rest run
// one GEMV per expert and matrix below.
@(private)
qwen4_vk_hybrid_record_gpu_experts :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_experts", u64(layer))
	if executor.batched_experts && executor.layers[layer].routed_batch != .None &&
	   !qwen4_vk_lora_layer_expert_active(&executor.lora, layer) {
		return qwen4_vk_hybrid_record_gpu_experts_batched(executor, command, layer)
	}
	vk.cmd_trace_layer(command, layer)
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	top_k := cfg.expert_used_count
	ff := cfg.expert_ff_len
	block := &executor.weights.blocks[layer]
	layer_data := &executor.layers[layer]
	gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	up_kernel, up_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_up_exps.dtype)
	down_kernel, down_ok := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	// Resident experts run in groups of up to `batch_slots`. Inside a group each
	// expert owns one scratch slot, so no dispatch overwrites another's output
	// and one barrier separates each phase. A top_k wider than the slot table
	// simply takes more than one group.
	if executor.hadamard_enabled {
		if qwen4_hadamard_layer_gate_up(&cfg.hadamard, layer) {
			qwen4_vk_hybrid_dispatch_hadamard(
				executor, command, &executor.buffers.input, &executor.buffers.moe_input,
				0, 0, 1, width, executor.hadamard_input_set,
			) or_return
		} else {
			qwen4_vk_hybrid_cmd_copy_begin(command)
			vk.copy_scope("copy.moe_input")
			qwen4_vk_hybrid_cmd_copy_raw(command, &executor.buffers.input, 0, &executor.buffers.moe_input, 0, u64(width)*size_of(f32))
			qwen4_vk_hybrid_cmd_copy_end(command, false)
		}
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&executor.buffers.moe_input})
	}
	routed_swiglu_live := false
	stride := executor.slot_stride
	for first := 0; first < top_k; {
		members: [QWEN4_VK_HYBRID_BATCH_SLOTS]int
		count := 0
		next := first
		for ; next < top_k && count < executor.batch_slots; next += 1 {
			if executor.slab_indices[next] >= 0 {
				members[count] = next
				count += 1
			}
		}
		first = next
		if count == 0 {
			continue
		}
		if !gate_ok || !up_ok || !down_ok {
			return .Unsupported_Weights
		}
		// Gate + up per member, one SwiGLU, then down per member.
		executor.counters.expert_dispatches += u64(3*count+1)
		// Phase 1: every member's gate and up.
		expert_in := &executor.buffers.moe_input if executor.hadamard_enabled else &executor.buffers.input
		for slot, batch_slot in members[:count] {
			slab := executor.slab_indices[slot]
			expert := int(executor.selected_ids_host[slot])
			if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
				executor, command, gate_kernel, executor.slabs[slab].gate, ff, width, batch_slot*stride,
			); dispatch_err != .None {
				return dispatch_err
			}
			if lora_err := qwen4_vk_hybrid_apply_expert_lora(
				executor, command, layer, .Gate, expert,
				expert_in, 0, width,
				&executor.buffers.expert_gate, u64(batch_slot*stride)*size_of(f32), ff, 1,
			); lora_err != .None {
				return lora_err
			}
			if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
				executor, command, up_kernel, executor.slabs[slab].up, ff, width, batch_slot*stride,
			); dispatch_err != .None {
				return dispatch_err
			}
			if lora_err := qwen4_vk_hybrid_apply_expert_lora(
				executor, command, layer, .Up, expert,
				expert_in, 0, width,
				&executor.buffers.expert_up, u64(batch_slot*stride)*size_of(f32), ff, 1,
			); lora_err != .None {
				return lora_err
			}
		}
		vk.cmd_barrier_compute(command)
		// Phase 2: one SwiGLU over the slots (padding between them is dead data).
		qwen4_vk_hybrid_dispatch_swiglu(executor, command, (count-1)*stride + ff)
		vk.cmd_barrier_compute(command)
		if qwen4_hadamard_layer_down(&cfg.hadamard, layer) {
			qwen4_vk_hybrid_dispatch_hadamard(
				executor, command, &executor.buffers.expert_swiglu, &executor.buffers.expert_swiglu,
				0, 0, count, ff, executor.hadamard_expert_swiglu_set,
			) or_return
			vk.cmd_barrier_compute(command)
		}
		// Phase 3: every down projection reads its slot and writes its own row.
		for slot, batch_slot in members[:count] {
			slab := executor.slab_indices[slot]
			expert := int(executor.selected_ids_host[slot])
			if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
				executor,
				command,
				down_kernel,
				executor.slabs[slab].down_slots[batch_slot],
				width,
				ff,
				executor.gpu_slots_host[slot]*width,
			); dispatch_err != .None {
				return dispatch_err
			}
			if lora_err := qwen4_vk_hybrid_apply_expert_lora(
				executor, command, layer, .Down, expert,
				&executor.buffers.expert_swiglu, u64(batch_slot*stride)*size_of(f32), ff,
				&executor.buffers.expert_outputs, u64(executor.gpu_slots_host[slot]*width)*size_of(f32), width, 1,
			); lora_err != .None {
				return lora_err
			}
		}
		if first < top_k {
			vk.cmd_barrier_compute(command)
			routed_swiglu_live = false
		} else {
			routed_swiglu_live = true
		}
	}

	if layer_data.shared_gpu {
		shared_ff := layer_data.shared_ff_len
		shared_gate_lora := qwen4_vk_hybrid_lora_targets(executor, layer, .Ffn_Gate_Shexp)
		shared_up_lora := qwen4_vk_hybrid_lora_targets(executor, layer, .Ffn_Up_Shexp)
		shared_fused := layer_data.shared_fused_q8 && !shared_gate_lora && !shared_up_lora
		executor.counters.expert_dispatches += 4 if shared_fused else 5
		if shared_fused {
			if routed_swiglu_live {
				// Routed down projections read expert_swiglu; finish them before
				// the fused shared gate+up overwrites it at offset 0.
				vk.cmd_barrier_compute(command)
			}
			if fused_err := qwen4_vk_hybrid_dispatch_shared_gate_up(executor, command, layer); fused_err != .None {
				return fused_err
			}
		} else if gate_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			command,
			layer_data.gate_kernel,
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)],
			shared_ff,
			width,
			0,
		); gate_err != .None {
			return gate_err
		} else if gate_lora_err := qwen4_vk_hybrid_apply_lora(
			executor, command, layer, .Ffn_Gate_Shexp,
			&executor.buffers.input, 0, width, &executor.buffers.expert_gate, 0, shared_ff, 1,
		); gate_lora_err != .None {
			return gate_lora_err
		} else if up_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			command,
			layer_data.up_kernel,
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)],
			shared_ff,
			width,
			0,
		); up_err != .None {
			return up_err
		} else if up_lora_err := qwen4_vk_hybrid_apply_lora(
			executor, command, layer, .Ffn_Up_Shexp,
			&executor.buffers.input, 0, width, &executor.buffers.expert_up, 0, shared_ff, 1,
		); up_lora_err != .None {
			return up_lora_err
		}
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			command,
			Qwen4_Vk_Hybrid_Gemv.F32,
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Bias)],
			1,
			width,
			0,
		); dispatch_err != .None {
			return dispatch_err
		}
		vk.cmd_barrier_compute(command)
		if !shared_fused {
			qwen4_vk_hybrid_dispatch_swiglu(executor, command, shared_ff)
			vk.cmd_barrier_compute(command)
		}
		if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
			executor,
			command,
			layer_data.down_kernel,
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Down)],
			width,
			shared_ff,
			0,
		); dispatch_err != .None {
			return dispatch_err
		}
		if apply_err := qwen4_vk_hybrid_apply_lora(
			executor, command, layer, .Ffn_Down_Shexp,
			&executor.buffers.expert_swiglu, 0, shared_ff,
			&executor.buffers.shared_out, 0, width, 1,
		); apply_err != .None {
			return apply_err
		}
	}
	return .None
}

// qwen4_vk_hybrid_run_cpu_phase runs the L2-missed routed experts on the host
// (plus the shared expert when the GPU cannot consume it) into
// `cpu_partial_host` and the shared scratch buffers the combine reads.
@(private)
qwen4_vk_hybrid_run_cpu_phase :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	mixed: []f32,
	cpu_count: int,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	share_down_encoding := false,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.cpu_experts", u64(layer))
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	block := &executor.weights.blocks[layer]
	layer_data := &executor.layers[layer]
	if cpu_count > 0 {
		if qwen4_vk_lora_layer_expert_active(&executor.lora, layer) {
			if !qwen4_vk_lora_host_experts_decode(
				&executor.lora,
				block,
				mixed[:width],
				executor.cpu_refs[:cpu_count],
				executor.cpu_partial_host,
				scratch,
				pool,
			) {
				return .Unsupported_Weights
			}
		} else {
			if !qwen4_moe_cpu_decode(
				&executor.moe_cpu,
				block,
				layer,
				mixed[:width],
				executor.cpu_refs[:cpu_count],
				executor.cpu_partial_host,
				pool,
				share_down_encoding,
				hadamard = &executor.weights.cfg.hadamard,
			) {
				return .Unsupported_Weights
			}
		}
	}
	if !layer_data.shared_gpu {
		if cpu_err := qwen4_vk_hybrid_run_cpu_shared(executor, block, mixed[:width], scratch, pool); cpu_err != .None {
			return cpu_err
		}
	}
	return .None
}

// qwen4_vk_hybrid_moe_forward runs one MoE block: routing, the shared and routed
// experts across CPU and GPU, and the routed/shared combination written to `out`.
//
// `step` is the residency clock, normally the token position. The operation
// allocates nothing and leaves `out` valid until the next call on the same
// executor.
qwen4_vk_hybrid_moe_forward :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	step: u64,
	mixed, out: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool = nil,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	if executor == nil || executor.weights == nil || scratch == nil || layer < 0 ||
		layer >= len(executor.layers) {
		return .Invalid_Argument
	}
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	top_k := cfg.expert_used_count
	ff := cfg.expert_ff_len
	if len(mixed) < width || len(out) < width || scratch.max_cols < max(width, ff) ||
		scratch.max_rows < 1 || top_k > len(executor.accesses) || top_k > len(executor.cpu_refs) {
		return .Invalid_Argument
	}

	qwen4_vk_hybrid_wait_pending(executor) or_return
	defer qwen4_vk_hybrid_moe_drain(executor)
	moe := qwen4_vk_hybrid_moe_begin(executor, layer, step, mixed, scratch, pool) or_return
	command := qwen4_vk_hybrid_moe_combine_begin(executor, moe) or_return
	qwen4_vk_hybrid_moe_combine_end(executor, &command, moe) or_return
	mem.copy(raw_data(out), executor.buffers.output.mapped, width*size_of(f32))
	return .None
}

// Qwen4_Vk_Hybrid_Moe_Step is the placement of one MoE block between
// `qwen4_vk_hybrid_moe_begin` and `qwen4_vk_hybrid_moe_combine_end`.
@(private)
Qwen4_Vk_Hybrid_Moe_Step :: struct {
	gpu_count: int,
	cpu_count: int,
}

// qwen4_vk_hybrid_moe_begin routes `mixed`, submits the GPU experts on the
// experts slot, runs the CPU misses beside them and publishes the CPU partial
// the combine reads. Prefill records promotion copies in the experts
// submission. Decode queues its promotions on the transfer ring.
// The experts slot may still be in flight on return, also on error: the
// caller defers `qwen4_vk_hybrid_moe_drain` for the block.
@(private)
qwen4_vk_hybrid_moe_begin :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	step: u64,
	mixed: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	precomputed_route := false,
) -> (moe: Qwen4_Vk_Hybrid_Moe_Step, err: Qwen4_Vk_Hybrid_Error) {
	width := executor.weights.cfg.embedding_length
	mem.copy(executor.buffers.input.mapped, raw_data(mixed[:width]), width*size_of(f32))
	moe.gpu_count, moe.cpu_count = qwen4_vk_hybrid_route_plan(
		executor, layer, step, mixed, scratch, pool, precomputed_route,
	) or_return

	slot := &executor.decode_submits[QWEN4_VK_HYBRID_EXPERTS_SLOT]
	slot.phase = .Experts
	command, command_err := vk.cmd_begin_reuse(&executor.ctx, slot)
	if command_err != .None {
		return moe, qwen4_vk_hybrid_vk_failure(executor, command_err)
	}
	slot.layer = layer
	if executor.pending_upload_count > 0 {
		qwen4_vk_hybrid_host_to_transfer(&command)
		if upload_err := qwen4_vk_hybrid_record_pending_uploads(executor, &command); upload_err != .None {
			vk.cmd_abandon_reuse(&command)
			return moe, upload_err
		}
	}
	qwen4_vk_hybrid_host_to_compute(&command)
	if record_err := qwen4_vk_hybrid_record_gpu_experts(executor, &command, layer); record_err != .None {
		vk.cmd_abandon_reuse(&command)
		return moe, record_err
	}
	if submit_err := qwen4_vk_hybrid_submit_no_fence(executor, &command, slot); submit_err != .None {
		return moe, qwen4_vk_hybrid_vk_failure(executor, submit_err)
	}

	measure_cost := executor.residency_phase == .Decode && moe.cpu_count > 0 && executor.residency.total_slabs > 0
	cpu_start: time.Tick
	if measure_cost {
		cpu_start = time.tick_now()
	}
	qwen4_vk_hybrid_run_cpu_phase(executor, layer, mixed, moe.cpu_count, scratch, pool) or_return
	if measure_cost {
		elapsed := max(time.duration_nanoseconds(time.tick_since(cpu_start)), 0)
		estimate := &executor.residency.decode_layers[layer].cpu_ns_per_miss
		sample := f64(elapsed)/f64(moe.cpu_count)
		estimate^ = estimate^ > 0 ? estimate^+(sample-estimate^)/8 : sample
	}
	mem.copy(executor.buffers.cpu_partial.mapped, raw_data(executor.cpu_partial_host), width*size_of(f32))
	return moe, .None
}

// qwen4_vk_hybrid_moe_combine_begin begins the combine slot and records the
// routed/shared combine into `buffers.output`. The caller may append more
// work before `qwen4_vk_hybrid_moe_combine_end` submits it.
@(private)
qwen4_vk_hybrid_moe_combine_begin :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	moe: Qwen4_Vk_Hybrid_Moe_Step,
) -> (command: vk.Command, err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.combine")
	command_err: vk.Vk_Error
	command, command_err = vk.cmd_begin_reuse(&executor.ctx, &executor.decode_submits[QWEN4_VK_HYBRID_COMBINE_SLOT])
	if command_err != .None {
		return {}, qwen4_vk_hybrid_vk_failure(executor, command_err)
	}
	executor.decode_submits[QWEN4_VK_HYBRID_COMBINE_SLOT].layer = executor.decode_submits[QWEN4_VK_HYBRID_EXPERTS_SLOT].layer
	vk.cmd_trace_layer(&command, executor.decode_submits[QWEN4_VK_HYBRID_EXPERTS_SLOT].layer)
	qwen4_vk_hybrid_host_to_compute(&command)
	qwen4_vk_hybrid_barrier_all(&command)
	width := executor.weights.cfg.embedding_length
	if dispatch_err := qwen4_vk_hybrid_dispatch_combine(executor, &command, width, moe.gpu_count, moe.cpu_count > 0); dispatch_err != .None {
		vk.cmd_abandon_reuse(&command)
		return {}, dispatch_err
	}
	return command, .None
}

// qwen4_vk_hybrid_moe_combine_end submits the combine slot, waits for it and
// for the experts slot, and marks the block's deferred promotions resident.
// Every mapped readback is valid once it returns `.None`.
@(private)
qwen4_vk_hybrid_moe_combine_end :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	moe: Qwen4_Vk_Hybrid_Moe_Step,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.combine")
	combine_slot := &executor.decode_submits[QWEN4_VK_HYBRID_COMBINE_SLOT]
	experts_slot := &executor.decode_submits[QWEN4_VK_HYBRID_EXPERTS_SLOT]
	vk.cmd_barrier_host_read(command)
	if submit_err := vk.cmd_end_and_submit_reuse(&executor.ctx, command, combine_slot); submit_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, submit_err)
	}
	if wait_err := vk.cmd_wait_reuse(&executor.ctx, combine_slot); wait_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, wait_err)
	}
	// `combine_slot` runs on the same queue after `experts_slot` with a full
	// transfer+compute barrier, so its fence completion retires both slots.
	experts_slot.in_flight = false
	vk.gpu_trace_retire(&executor.ctx, experts_slot.buffer)
	qwen4_vk_hybrid_finish_pending_uploads(executor, true)
	return .None
}

// qwen4_vk_hybrid_moe_drain settles a block that stopped early: it waits for
// an experts submission still in flight and drops deferred promotions that
// never reached their slab. After `combine_end` it is a no-op.
@(private)
qwen4_vk_hybrid_moe_drain :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	experts_slot := &executor.decode_submits[QWEN4_VK_HYBRID_EXPERTS_SLOT]
	if experts_slot.in_flight {
		if executor.decode_submits[QWEN4_VK_HYBRID_COMBINE_SLOT].in_flight {
			return
		}
		if err := vk.wait_queued_work(&executor.ctx, "Qwen4 experts drain", false, experts_slot.layer); err != .None && err != .Device_Lost {
			return
		}
		experts_slot.in_flight = false
	}
	qwen4_vk_hybrid_finish_pending_uploads(executor, false)
}

qwen4_vk_hybrid_wait_pending :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	qwen4_vk_decode_graph_wait(executor) or_return
	ctx := &executor.ctx
	combine := &executor.decode_submits[QWEN4_VK_HYBRID_COMBINE_SLOT]
	experts := &executor.decode_submits[QWEN4_VK_HYBRID_EXPERTS_SLOT]
	if combine.in_flight {
		if err := vk.cmd_wait_reuse(ctx, combine); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		experts.in_flight = false
		vk.gpu_trace_retire(ctx, experts.buffer)
	}
	if experts.in_flight {
		if err := vk.wait_queued_work(ctx, "Qwen4 experts drain", false, experts.layer); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		experts.in_flight = false
		vk.gpu_trace_retire(ctx, experts.buffer)
	}
	if err := vk.cmd_wait_reuse(ctx, &executor.decode_submits[QWEN4_VK_HYBRID_DENSE_SLOT]); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	stream := &executor.decode_graph.stream
	if stream.transfer_timeline != 0 {
		if err := vk.transfer_stream_wait_all(ctx, stream); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		if stream.compute_timeline != 0 && stream.compute_submitted > 0 {
			if err := vk.wait_timeline_semaphore(ctx, stream.compute_timeline, stream.compute_submitted, "SDMA consumer drain"); err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, err)
			}
		}
	}
	if executor.batch != nil {
		qwen4_vk_hybrid_batch_wait_pending(executor) or_return
	}
	qwen4_vk_hybrid_finish_pending_uploads(executor, false)
	return .None
}

// qwen4_vk_hybrid_plan_routes applies the residency policy to a preselected route
// set and resolves the final placement.
//
// A slab is only accepted when it still holds that exact expert after admission.
// `max_promotions` (when non-negative) tightens the per-step promotion budget
// for this call, and `hysteresis_margin` (when positive) blocks evictions unless
// the candidate's estimated savings beat the victim's by the required margin.
// `slab_indices[i]` is -1 for a CPU route and the live slab index for a
// GPU route. `ok` is false only for a nil manager or a short buffer.
qwen4_vk_hybrid_plan_routes :: proc(
	manager: ^Residency_Manager,
	layer: int,
	experts: []u32,
	step: u64,
	accesses: []Residency_Access,
	slab_indices: []int,
	max_promotions := -1,
	hysteresis_margin: u32 = 0,
	phase: Qwen4_Residency_Phase = .Decode,
	max_fills := -1,
	moves: ^Qwen4_Moves = nil,
) -> (gpu_count: int, ok: bool) {
	if manager == nil || len(accesses) < len(experts) || len(slab_indices) < len(experts) {
		return 0, false
	}
	effective_cap := manager.max_promotions_per_step
	if max_promotions >= 0 {
		effective_cap = min(effective_cap, max_promotions)
	}
	if phase == .Decode {
		for expert, index in experts {
			if moves != nil && moves.budget != nil && int(expert) < manager.expert_count &&
			   residency_slab_for(manager, layer, int(expert)) < 0 {
				residency_touch_decode(manager, layer, int(expert), step)
				manager.expert_misses += 1
				accesses[index] = .Miss
				qwen4_move_offer(moves, manager, layer, int(expert), experts, step)
				continue
			}
			accesses[index] = residency_record_decode(
				manager, layer, int(expert), step, effective_cap, hysteresis_margin, experts, max_fills,
			)
		}
	} else {
		for expert, index in experts {
			accesses[index] = residency_prefill_lookup(manager, layer, int(expert), 1)
		}
		if phase == .Prefill && layer >= 0 && layer < manager.layer_count {
			for expert, index in experts {
				if effective_cap > 0 && int(expert) < manager.expert_count && accesses[index] == .Miss &&
				   residency_prefill_admit(manager, layer, int(expert), 1, hysteresis_margin) {
					accesses[index] = .Promoted
					effective_cap -= 1
				}
			}
		}
	}
	for expert, index in experts {
		slab := residency_slab_for(manager, layer, int(expert))
		if slab < 0 || slab >= len(manager.slabs) {
			slab_indices[index] = -1
			continue
		}
		occupant := &manager.slabs[slab]
		if !occupant.occupant || int(occupant.layer) != layer || int(occupant.expert) != int(expert) {
			slab_indices[index] = -1
			continue
		}
		slab_indices[index] = slab
		gpu_count += 1
	}
	return gpu_count, true
}

// qwen4_vk_hybrid_stats returns the current L1/L2/L3 placement and hit counts.
qwen4_vk_hybrid_stats :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Residency_Stats {
	if executor == nil {
		return {}
	}
	return residency_stats(&executor.residency)
}

// qwen4_vk_hybrid_counters snapshots the placement accounting.
qwen4_vk_hybrid_counters :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Counters {
	if executor == nil {
		return {}
	}
	counters := executor.counters
	counters.resident_slabs = residency_stats(&executor.residency).used_slabs
	return counters
}

// qwen4_vk_hybrid_set_freeze_promotions turns the promotion policy off or back
// on. A frozen executor never copies an expert into a slab, so a decode step
// cannot block on a 1.8 MiB upload; the experts that would have been promoted
// run on the CPU tier instead. The slabs filled before the freeze stay resident
// and keep serving their experts.
//
// Freezing also reclaims the host pages of every slab-resident expert (the
// placement is stable from here on, so the duplicate host copies are dead
// weight) and forgets the CPU tier's warm set, so an expert the cache evicted
// during warmup is re-prefetched sequentially on its first frozen touch
// instead of faulting randomly page by page.
qwen4_vk_hybrid_set_freeze_promotions :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, freeze: bool) {
	if executor == nil {
		return
	}
	executor.freeze_promotions = freeze
	if !freeze {
		return
	}
	if qwen4_vk_hybrid_drain_promotions(executor) != .None {
		return
	}
	qwen4_moe_cpu_clear_warm(&executor.moe_cpu)
	for &slab in executor.residency.slabs {
		if !slab.occupant {
			continue
		}
		layer := int(slab.layer)
		expert := int(slab.expert)
		if layer < 0 || layer >= len(executor.weights.blocks) {
			continue
		}
		block := &executor.weights.blocks[layer]
		qwen4_vk_hybrid_dontneed(executor, expert_slice(block.ffn_gate_exps, expert))
		qwen4_vk_hybrid_dontneed(executor, expert_slice(block.ffn_up_exps, expert))
		qwen4_vk_hybrid_dontneed(executor, expert_slice(block.ffn_down_exps, expert))
	}
}

// qwen4_vk_hybrid_vram_accounted_bytes is every byte this executor asked the
// driver for: dense MoE weights, the slab pool and the scratch graph.
qwen4_vk_hybrid_vram_accounted_bytes :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> u64 {
	if executor == nil {
		return 0
	}
	return executor.vram_accounted_bytes
}

// qwen4_vk_hybrid_vram_used_bytes sums `mem_info_vram_used` over the DRM cards
// that match `ctx`'s physical device, so a caller can measure the VRAM delta of
// a run on a driver whose `VK_EXT_memory_budget` reporting is dead. A nil context
// sums every card.
//
// This deliberately differs from `os_resource_vram_query`, which reports only the
// card with the largest VRAM total: the executor must charge the card that backs
// `ctx` (matched by PCI vendor/device id), and with no match the sum over every
// card is the conservative reading for a budget.
qwen4_vk_hybrid_vram_used_bytes :: proc(ctx: ^vk.Compute_Context = nil) -> u64 {
	total: u64
	matched: u64
	for index in 0 ..< QWEN4_VK_HYBRID_DRM_CARDS {
		used, match, found := qwen4_vk_hybrid_drm_card(index, ctx)
		if !found {
			continue
		}
		total = saturating_add(total, used)
		if match {
			matched = saturating_add(matched, used)
		}
	}
	if matched > 0 {
		return matched
	}
	return total
}

// qwen4_vk_hybrid_warmup runs the shared expert of block zero a few
// times so the RX 580 reaches its boost DPM state before timing starts. It writes
// only forward scratch buffers, so a warmup before a run changes no result.
qwen4_vk_hybrid_warmup :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	iterations := QWEN4_VK_HYBRID_DEFAULT_WARMUP_ITERATIONS,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	if executor == nil || executor.weights == nil || len(executor.layers) == 0 {
		return .Invalid_Argument
	}
	if iterations <= 0 {
		return .None
	}
	cfg := &executor.weights.cfg
	layer_data := &executor.layers[0]
	for _ in 0 ..< iterations {
		command, command_err := vk.cmd_begin(&executor.ctx)
		if command_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, command_err)
		}
		vk.cmd_trace_layer(&command, 0)
		qwen4_vk_hybrid_host_to_compute(&command)
		if layer_data.shared_gpu {
			if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
				executor,
				&command,
				layer_data.gate_kernel,
				layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)],
				layer_data.shared_ff_len,
				cfg.embedding_length,
				0,
			); dispatch_err != .None {
				vk.cmd_cancel(&command)
				return dispatch_err
			}
			if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
				executor,
				&command,
				layer_data.up_kernel,
				layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)],
				layer_data.shared_ff_len,
				cfg.embedding_length,
				0,
			); dispatch_err != .None {
				vk.cmd_cancel(&command)
				return dispatch_err
			}
			vk.cmd_barrier_compute(&command)
			qwen4_vk_hybrid_dispatch_swiglu(executor, &command, layer_data.shared_ff_len)
			vk.cmd_barrier_compute(&command)
			if dispatch_err := qwen4_vk_hybrid_dispatch_gemv(
				executor,
				&command,
				layer_data.down_kernel,
				layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Shared_Down)],
				cfg.embedding_length,
				layer_data.shared_ff_len,
				0,
			); dispatch_err != .None {
				vk.cmd_cancel(&command)
				return dispatch_err
			}
		}
		if command_err = vk.cmd_end_and_submit(&command); command_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, command_err)
		}
	}
	return .None
}

// qwen4_vk_hybrid_forward_token_gpu runs one `M=1` trunk token with the dense
// path on the GPU (see the file header): each layer's dense block is one
// submission ending in the 8 KiB FFN-input readback, routing runs on the host
// beside it, the VRAM-hit experts are submitted without waiting while the CPU
// streams the misses, and combine + FFN post-inject + the next layer's dense
// block ride the following single submission. After the last layer that
// submission also carries the head mixer and the `output.weight` GEMV.
// The device caches become authoritative for the bound state; the host
// residual and logits are synced back per token so CPU-side readers keep
// working, and a position-zero restart re-syncs the caches from the host.
@(private)
qwen4_vk_hybrid_forward_token_gpu :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	token_id: i32,
	pos: int,
	compute_logits: bool,
	argmax_out: ^i32 = nil,
) -> (logits: []f32, err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.vk_token", u64(pos))
	defer if executor != nil {
		qwen4_trace_experts(executor, 1, executor.residency_phase != .Decode)
	}
	if weights == nil || state == nil || scratch == nil || executor == nil ||
		executor.weights != weights {
		return nil, .Invalid_Argument
	}
	defer vk.mem_sample(&executor.ctx)
	cfg := &weights.cfg
	if pos < 0 || pos >= state.max_seq || int(token_id) < 0 || int(token_id) >= cfg.vocab_size ||
		scratch.max_cols < state.hidden {
		return nil, .Invalid_Argument
	}
	if len(weights.blocks) != cfg.trunk_block_count {
		return nil, .Unsupported_Weights
	}
	width := cfg.embedding_length
	hidden := state.hidden
	tb := &executor.trunk_buffers
	if pos == 0 {
		state.ple.history = {-1, -1}
	}
	if bind_err := qwen4_vk_hybrid_bind_trunk(executor, state, pos == 0); bind_err != .None {
		return nil, bind_err
	}
	if grow_err := qwen4_vk_hybrid_ensure_capacity(executor, pos+1, pos); grow_err != .None {
		return nil, grow_err
	}
	qwen4_vk_hybrid_batch_resize(executor, 1) or_return
	trunk_submitted := false
	defer if err != .None && trunk_submitted {
		executor.trunk_bind.poisoned = true
	}
	qwen4_embed_token(weights, state, token_id, pos, state.scratch.embd)
	mem.copy(tb.embd_buf.mapped, raw_data(state.scratch.embd[:width]), width*size_of(f32))
	if qwen4_vk_decode_graph_supported(executor) && executor.fitq_vk == nil {
		for &block in weights.blocks {
			if block.has_ple {
				if ple_err := qwen4_vk_hybrid_compute_ple_emb(executor, state, token_id); ple_err != .None {
					return nil, ple_err
				}
				break
			}
		}
		if graph_err := qwen4_vk_decode_graph_run(executor, state, scratch, pool, pos, compute_logits, argmax_out != nil); graph_err != .None {
			return nil, graph_err
		}
		trunk_submitted = true
	} else {
		if forward_err := qwen4_vk_hybrid_decode_legacy(
			executor, state, scratch, pool, token_id, pos, compute_logits, argmax_out != nil, &trunk_submitted,
		); forward_err != .None {
			return nil, forward_err
		}
	}

	{
	tracy.zone("qwen4.logits_readback")
	if compute_logits && argmax_out != nil {
		argmax_out^ = qwen4_vk_hybrid_argmax_finish(executor)
		if argmax_out^ < 0 {
			qwen4_vk_decode_failure(executor, pos, nil, true)
			return nil, .Non_Finite_Logits
		}
	} else if compute_logits {
		mem.copy(raw_data(state.scratch.logits), tb.logits_buf.mapped, cfg.vocab_size*size_of(f32))
	}
	mem.copy(raw_data(state.res_hc), tb.res_readback.mapped, hidden*size_of(f32))
	}
	if state.ple.has_table {
		state.ple.history[0] = state.ple.history[1]
		state.ple.history[1] = token_id
	}
	state.pos = pos+1
	executor.counters.tokens += 1
	if executor.residency_phase == .Decode {
		executor.decode_tokens += 1
	}
	if !compute_logits || argmax_out != nil {
		return nil, .None
	}
	return state.scratch.logits, .None
}

@(private)
qwen4_vk_hybrid_decode_legacy :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool,
	token_id: i32, pos: int, compute_logits, argmax: bool, trunk_submitted: ^bool,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	weights := executor.weights
	cfg := &weights.cfg
	if executor.fitq_vk != nil && len(executor.fitq_vk.dense_cmds) == cfg.trunk_block_count &&
	   executor.fitq_vk.pool.stream_dev.handle != 0 {
		return qwen4_vk_fitq_graph_decode_persistent(executor, state, pool, token_id, pos, compute_logits, argmax, trunk_submitted)
	}
	width := cfg.embedding_length
	tb := &executor.trunk_buffers
	if weights.blocks[0].has_ple {
		qwen4_vk_hybrid_compute_ple_emb(executor, state, token_id) or_return
	}

	// ---- layer 0 dense block (expand + dense) -----------------------------
	dense_slot := &executor.decode_submits[QWEN4_VK_HYBRID_DENSE_SLOT]
	dense_slot.layer = 0
	command, command_err := vk.cmd_begin_reuse(&executor.ctx, dense_slot)
	if command_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, command_err)
	}
	qwen4_vk_hybrid_host_to_compute(&command)
	vk.cmd_trace_layer(&command, nil)
	qwen4_vk_hybrid_dispatch_hc_fused(executor, &command, executor.expand_set, 2)
	vk.cmd_barrier_compute(&command)
	if dense_err := qwen4_vk_hybrid_record_dense_block(executor, &command, 0, pos, false); dense_err != .None {
		vk.cmd_abandon_reuse(&command)
		return dense_err
	}
	vk.cmd_barrier_host_read(&command)
	if command_err = vk.cmd_end_and_submit_reuse(&executor.ctx, &command, &executor.decode_submits[QWEN4_VK_HYBRID_DENSE_SLOT]); command_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, command_err)
	}
	trunk_submitted^ = true
	if wait_err := vk.cmd_wait_reuse(&executor.ctx, &executor.decode_submits[QWEN4_VK_HYBRID_DENSE_SLOT]); wait_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, wait_err)
	}
	mem.copy(raw_data(state.scratch.mixed[:width]), tb.ffn_readback.mapped, width*size_of(f32))
	if qwen4_router_on_gpu(executor.router_mode) {
		qwen4_vk_hybrid_read_gpu_route(executor)
	}

	// ---- per-layer MoE, pipelined into the next dense block ---------------
	for layer in 0 ..< cfg.trunk_block_count {
		layer_data := &executor.layers[layer]
		last := layer+1 == cfg.trunk_block_count
		next_has_ple := !last && weights.blocks[layer+1].has_ple

		if executor.fitq_vk != nil {
			if executor.fitq_vk.pool.stream_dev.handle != 0 {
				if next_has_ple {
					if ple_err := qwen4_vk_hybrid_compute_ple_emb(executor, state, token_id); ple_err != .None {
						return ple_err
					}
				}
				next_slot := &executor.decode_submits[QWEN4_VK_HYBRID_DENSE_SLOT]
				next_slot.layer = last ? layer : layer + 1
				next_cmd, next_err := vk.cmd_begin_reuse(&executor.ctx, next_slot)
				if next_err != .None {
					return qwen4_vk_hybrid_vk_failure(executor, next_err)
				}
				qwen4_vk_hybrid_host_to_compute(&next_cmd)
				n_miss, rec_err := qwen4_vk_fitq_graph_moe_record(executor, &next_cmd, state, layer, pos)
				if rec_err != .None {
					vk.cmd_abandon_reuse(&next_cmd)
					return rec_err
				}
				_ = n_miss
				qwen4_vk_hybrid_barrier_compute_buffers(&next_cmd, {&executor.buffers.output, &tb.res_hc, &tb.proj})
				if last || next_has_ple {
					qwen4_vk_hybrid_dispatch_hc_fused(executor, &next_cmd, layer_data.hc_ffn.post, 1)
					vk.cmd_barrier_compute(&next_cmd)
				}
				if !last {
					if dense_err := qwen4_vk_hybrid_record_dense_block(executor, &next_cmd, layer+1, pos, !next_has_ple); dense_err != .None {
						vk.cmd_abandon_reuse(&next_cmd)
						return dense_err
					}
				} else if tail_err := qwen4_vk_hybrid_record_decode_tail(executor, &next_cmd, state.hidden, compute_logits, argmax); tail_err != .None {
					vk.cmd_abandon_reuse(&next_cmd)
					return tail_err
				}
				vk.cmd_barrier_host_read(&next_cmd)
				if sub_err := vk.cmd_end_and_submit_reuse(&executor.ctx, &next_cmd, next_slot); sub_err != .None {
					return qwen4_vk_hybrid_vk_failure(executor, sub_err)
				}
				if wait_err := vk.cmd_wait_reuse(&executor.ctx, next_slot); wait_err != .None {
					return qwen4_vk_hybrid_vk_failure(executor, wait_err)
				}
				if !last {
					mem.copy(raw_data(state.scratch.mixed[:width]), tb.ffn_readback.mapped, width*size_of(f32))
					if qwen4_router_on_gpu(executor.router_mode) {
						qwen4_vk_hybrid_read_gpu_route(executor)
					}
				}
				continue
			}
			if moe_err := qwen4_vk_fitq_graph_moe_step(executor, state, pool, layer, pos); moe_err != .None {
				return moe_err
			}
			if next_has_ple {
				if ple_err := qwen4_vk_hybrid_compute_ple_emb(executor, state, token_id); ple_err != .None {
					return ple_err
				}
			}
			next_slot := &executor.decode_submits[QWEN4_VK_HYBRID_DENSE_SLOT]
			next_slot.layer = last ? layer : layer + 1
			next_cmd, next_err := vk.cmd_begin_reuse(&executor.ctx, next_slot)
			if next_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, next_err)
			}
			qwen4_vk_hybrid_host_to_compute(&next_cmd)
			if last || next_has_ple {
				qwen4_vk_hybrid_dispatch_hc_fused(executor, &next_cmd, layer_data.hc_ffn.post, 1)
				vk.cmd_barrier_compute(&next_cmd)
			}
			if !last {
				if dense_err := qwen4_vk_hybrid_record_dense_block(executor, &next_cmd, layer+1, pos, !next_has_ple); dense_err != .None {
					vk.cmd_abandon_reuse(&next_cmd)
					return dense_err
				}
			} else if tail_err := qwen4_vk_hybrid_record_decode_tail(executor, &next_cmd, state.hidden, compute_logits, argmax); tail_err != .None {
				vk.cmd_abandon_reuse(&next_cmd)
				return tail_err
			}
			vk.cmd_barrier_host_read(&next_cmd)
			if sub_err := vk.cmd_end_and_submit_reuse(&executor.ctx, &next_cmd, next_slot); sub_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, sub_err)
			}
			if wait_err := vk.cmd_wait_reuse(&executor.ctx, next_slot); wait_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, wait_err)
			}
			if !last {
				mem.copy(raw_data(state.scratch.mixed[:width]), tb.ffn_readback.mapped, width*size_of(f32))
				if qwen4_router_on_gpu(executor.router_mode) {
					qwen4_vk_hybrid_read_gpu_route(executor)
				}
			}
			continue
		}

		defer qwen4_vk_hybrid_moe_drain(executor)
		moe, moe_err := qwen4_vk_hybrid_moe_begin(
			executor, layer, executor.decode_tokens, state.scratch.mixed, scratch, pool, qwen4_router_on_gpu(executor.router_mode),
		)
		if moe_err != .None {
			return moe_err
		}

		if next_has_ple {
			if ple_err := qwen4_vk_hybrid_compute_ple_emb(executor, state, token_id); ple_err != .None {
				return ple_err
			}
		}

		// Combine + FFN post-inject + next dense block (or head + LM head),
		// recorded while the GPU experts may still be running.
		next_cmd, next_err := qwen4_vk_hybrid_moe_combine_begin(executor, moe)
		if next_err != .None {
			return next_err
		}
		vk.cmd_barrier_compute(&next_cmd)
		if last || next_has_ple {
			qwen4_vk_hybrid_dispatch_hc_fused(executor, &next_cmd, layer_data.hc_ffn.post, 1)
			vk.cmd_barrier_compute(&next_cmd)
		}
		if !last {
			if dense_err := qwen4_vk_hybrid_record_dense_block(executor, &next_cmd, layer+1, pos, !next_has_ple); dense_err != .None {
				vk.cmd_abandon_reuse(&next_cmd)
				return dense_err
			}
		} else if tail_err := qwen4_vk_hybrid_record_decode_tail(executor, &next_cmd, state.hidden, compute_logits, argmax); tail_err != .None {
			vk.cmd_abandon_reuse(&next_cmd)
			return tail_err
		}
		if end_err := qwen4_vk_hybrid_moe_combine_end(executor, &next_cmd, moe); end_err != .None {
			return end_err
		}
		if !last {
			mem.copy(raw_data(state.scratch.mixed[:width]), tb.ffn_readback.mapped, width*size_of(f32))
			if qwen4_router_on_gpu(executor.router_mode) {
				qwen4_vk_hybrid_read_gpu_route(executor)
			}
		}
	}

	return .None
}

@(private)
qwen4_vk_hybrid_record_decode_tail :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, hidden: int,
	compute_logits, argmax: bool,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.record_tail")
	vk.cmd_trace_layer(command, nil)
	cfg := &executor.weights.cfg
	tb := &executor.trunk_buffers
	qwen4_vk_hybrid_cmd_copy_begin(command)
	vk.copy_scope("copy.residual_readback")
	qwen4_vk_hybrid_cmd_copy_raw(command, &tb.res_hc, 0, &tb.res_readback, 0, u64(hidden)*size_of(f32))
	qwen4_vk_hybrid_cmd_copy_end(command, true)
	// The mixer writes the residual that the copy reads.
	qwen4_vk_hybrid_barrier_all(command)
	if !compute_logits {
		return .None
	}
	qwen4_vk_hybrid_record_hc_premix(
		executor, command, executor.head_hc, executor.head_down_set, executor.head_up_set,
		executor.head_down_kernel, executor.head_up_kernel, cfg.hc_low_rank,
		kind = .Head,
	) or_return
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.head_buf})
	if executor.fitq_vk != nil {
		qwen4_vk_fitq_record_lm_head(executor, command) or_return
	} else {
		qwen4_vk_hybrid_dispatch_gemv(executor, command, executor.output_kernel, executor.output_set, cfg.vocab_size, cfg.embedding_length, 0) or_return
		qwen4_vk_hybrid_apply_output_lora(
			executor, command,
			&tb.head_buf, 0, cfg.embedding_length,
			&tb.logits_buf, 0, cfg.vocab_size, 1,
		) or_return
	}
	if argmax {
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.logits_buf})
		qwen4_vk_hybrid_dispatch_argmax(executor, command)
	}
	return .None
}

// QWEN4_VK_HYBRID_ARGMAX_STRIDE mirrors LANES * PER_THREAD in
// `argmax.bento`: logits covered by one argmax workgroup.
QWEN4_VK_HYBRID_ARGMAX_STRIDE :: 1024

// qwen4_vk_hybrid_dispatch_argmax reduces the logits buffer to one (key, index)
// candidate per workgroup. The caller publishes the output GEMV's writes first
// and the combine submission's host-read barrier covers the partials.
@(private)
qwen4_vk_hybrid_dispatch_argmax :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command) {
	params := Qwen4_Vk_Hybrid_Batch_Argmax_Params{
		count  = u32(executor.weights.cfg.vocab_size),
		groups = u32(executor.argmax_groups),
		stride = QWEN4_VK_HYBRID_ARGMAX_STRIDE,
	}
	vk.cmd_bind_pipeline(command, &executor.pipelines.argmax)
	qwen4_vk_hybrid_bind_set(command, &executor.pipelines.argmax, executor.argmax_set)
	vk.cmd_push_constants(command, &executor.pipelines.argmax, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32(executor.argmax_groups))
}

// qwen4_vk_hybrid_argmax_finish folds the per-workgroup candidates on the host.
qwen4_vk_hybrid_argmax_finish :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> i32 {
	partials := (cast([^]u32)executor.argmax_partials.mapped)[:executor.argmax_groups*2]
	return qwen4_vk_hybrid_argmax_reduce(partials)
}

// qwen4_vk_hybrid_argmax_reduce picks the winning index from (ordered key,
// index) pairs. Ties keep the lowest workgroup. A zero key marks a group
// without a finite logit. Returns -1 when no group has a candidate.
qwen4_vk_hybrid_argmax_reduce :: proc(partials: []u32) -> i32 {
	index, _ := qwen4_argmax_partials(partials)
	return index
}

@(private)
qwen4_argmax_partials :: proc(partials: []u32) -> (index: i32, value: f32) {
	best_key := u32(0)
	best_index := i32(-1)
	for group in 0 ..< len(partials)/2 {
		key := partials[group*2]
		if key > best_key {
			best_key = key
			best_index = i32(partials[group*2+1])
		}
	}
	if best_key == 0 {
		return -1, 0
	}
	return best_index, qwen4_mtp_vk_ordered_key_to_f32(best_key)
}

// qwen4_vk_hybrid_forward_token_argmax runs one token and returns the greedy
// next token. On the GPU trunk the logits stay in VRAM and only the argmax
// candidates (~1 KiB) cross PCIe; otherwise it scans the host logits.
qwen4_vk_hybrid_forward_token_argmax :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	token_id: i32,
	pos: int,
) -> (token: i32, err: Qwen4_Vk_Hybrid_Error) {
	if executor != nil && executor.trunk_enabled && executor.argmax_partials.mapped != nil {
		_, err = qwen4_vk_hybrid_forward_token_gpu(weights, state, scratch, pool, executor, token_id, pos, true, &token)
		return
	}
	logits: []f32
	logits, err = qwen4_vk_hybrid_forward_token(weights, state, scratch, pool, executor, token_id, pos, true)
	if err != .None {
		return 0, err
	}
	token = argmax(logits)
	if token < 0 {
		if executor != nil {
			qwen4_vk_decode_failure(executor, pos, logits, false)
		}
		return token, .Non_Finite_Logits
	}
	return token, .None
}

// qwen4_vk_hybrid_forward_token runs one trunk token exactly like
// `qwen4_forward_token`, except every MoE block goes through the hybrid
// executor. When the GPU trunk is enabled the dense path runs on the device
// (`qwen4_vk_hybrid_forward_token_gpu`); otherwise the attention, GDN, PLE
// and hyper-connection stages stay on the CPU backend
// (`qwen4_vk_hybrid_forward_token_cpu`).
qwen4_vk_hybrid_forward_token :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	token_id: i32,
	pos: int,
	compute_logits := true,
) -> (logits: []f32, err: Qwen4_Vk_Hybrid_Error) {
	qwen4_vk_hybrid_slab_borrow_release(executor) or_return
	if executor != nil && executor.trunk_enabled {
		return qwen4_vk_hybrid_forward_token_gpu(weights, state, scratch, pool, executor, token_id, pos, compute_logits)
	}
	if executor != nil && executor.fitq_vk != nil {
		return qwen4_vk_fitq_forward_token(weights, state, scratch, pool, executor, token_id, pos, compute_logits)
	}
	return qwen4_vk_hybrid_forward_token_cpu(weights, state, scratch, pool, executor, token_id, pos, compute_logits)
}

@(private)
qwen4_vk_hybrid_forward_token_cpu :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	token_id: i32,
	pos: int,
	compute_logits := true,
) -> (logits: []f32, err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.vk_token", u64(pos))
	defer if executor != nil {
		qwen4_trace_experts(executor, 1, executor.residency_phase != .Decode)
	}
	if weights == nil || state == nil || scratch == nil || executor == nil ||
		executor.weights != weights {
		return nil, .Invalid_Argument
	}
	defer vk.mem_sample(&executor.ctx)
	if pos < 0 || pos >= state.max_seq || int(token_id) < 0 || int(token_id) >= weights.cfg.vocab_size ||
		scratch.max_cols < state.hidden {
		return nil, .Invalid_Argument
	}
	cfg := &weights.cfg
	if len(weights.blocks) != cfg.trunk_block_count {
		return nil, .Unsupported_Weights
	}
	if pos == 0 {
		qwen4_vk_hybrid_drain_promotions(executor) or_return
		state.ple.history = {-1, -1}
	}
	qwen4_embed_token(weights, state, token_id, pos, state.scratch.embd)
	for stream in 0 ..< state.streams {
		copy(state.res_hc[stream*state.width:(stream+1)*state.width], state.scratch.embd)
	}

	for layer in 0 ..< cfg.trunk_block_count {
		block := &weights.blocks[layer]
		qwen4_vk_hybrid_prefetch_block(block)
		if block.has_ple {
			qwen4_ple_apply(weights, state, scratch, pool, token_id, layer, pos)
		}
		qwen4_hc_mix_layer(state, scratch, block, attn = true, lora = weights.lora, layer = layer)
		switch block.kind {
		case .Recurrent:
			qwen4_gdn_layer(weights, state, scratch, pool, block, layer)
		case .Full_Attention, .Mtp:
			qwen4_attention_layer(weights, state, scratch, pool, block, layer, pos)
		}
		cpu.qwen4_hc_inject(state.res_hc, state.scratch.layer_out, state.scratch.inject, state.streams, state.width)
		qwen4_hc_mix_layer(state, scratch, block, attn = false, lora = weights.lora, layer = layer)

		if moe_err := qwen4_vk_hybrid_moe_forward(
			executor,
			layer,
			executor.decode_tokens,
			state.scratch.mixed,
			state.scratch.layer_out,
			scratch,
			pool,
		); moe_err != .None {
			return nil, moe_err
		}
		cpu.qwen4_hc_inject(state.res_hc, state.scratch.layer_out, state.scratch.inject, state.streams, state.width)
	}

	qwen4_hc_head(weights, state, scratch, lora = weights.lora)
	if state.ple.has_table {
		state.ple.history[0] = state.ple.history[1]
		state.ple.history[1] = token_id
	}
	state.pos = pos+1
	executor.counters.tokens += 1
	if executor.residency_phase == .Decode {
		executor.decode_tokens += 1
	}
	if !compute_logits {
		return nil, .None
	}
	cpu.mat_vec(state.scratch.logits, qwen4_mat_weight(weights.output), state.scratch.head, scratch, pool)
	lora_apply_view(weights.lora, state.scratch.logits, state.scratch.head, weights.output, 1)
	return state.scratch.logits, .None
}

// qwen4_vk_hybrid_forward_tokens feeds `tokens` through the hybrid driver and
// returns the logits of the last token. Earlier tokens skip the output
// projection.
qwen4_vk_hybrid_forward_tokens :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	tokens: []i32,
	start_pos: int,
	compute_logits := true,
) -> (logits: []f32, err: Qwen4_Vk_Hybrid_Error) {
	if len(tokens) == 0 {
		return nil, .None
	}
	if executor == nil {
		return nil, .Invalid_Argument
	}
	previous_phase := executor.residency_phase
	executor.residency_phase = .Prefill
	defer executor.residency_phase = previous_phase
	for token, index in tokens {
		last := index+1 == len(tokens)
		result, step_err := qwen4_vk_hybrid_forward_token(
			weights,
			state,
			scratch,
			pool,
			executor,
			token,
			start_pos+index,
			compute_logits && last,
		)
		if step_err != .None {
			return nil, step_err
		}
		logits = result
	}
	return logits, .None
}

// qwen4_vk_hybrid_weights_supported validates that every MoE matrix can be
// dispatched by a Wave64 GEMV kernel at this model's geometry.
@(private)
qwen4_vk_hybrid_weights_supported :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	// `qwen4_moe_route.comp` keeps the expert probabilities in a 256-entry
	// workgroup table, so the router cannot serve a wider expert set.
	if cfg.expert_count > 256 || width%4 != 0 {
		return false
	}
	if cfg.hadamard.enabled {
		if cfg.hadamard.block_size <= 0 || cfg.hadamard.block_size > 512 {
			return false
		}
		if qwen4_hadamard_any_down(&cfg.hadamard) &&
		   int(qwen4_vk_hybrid_align_up(u64(ff), QWEN4_VK_HYBRID_SLOT_ALIGN_FLOATS)) != ff {
			return false
		}
	}
	if _, _, ok := qwen4_vk_hybrid_gemv_plan(Qwen4_Vk_Hybrid_Gemv.F32, cfg.expert_count, width, 0); !ok {
		return false
	}
	for &block in executor.weights.blocks {
		if !qwen4_vk_hybrid_gemv_view_ok(block.ffn_gate_inp, cfg.expert_count, width) || block.ffn_gate_inp_shexp.dtype != .F32 {
			return false
		}
		if executor.weights.is_fitq {
			continue
		}
		dtypes := [3]struct {
			dtype: tensor.DType,
			rows:  int,
			cols:  int,
		}{
			{block.ffn_gate_exps.dtype, ff, width},
			{block.ffn_up_exps.dtype, ff, width},
			{block.ffn_down_exps.dtype, width, ff},
		}
		for entry in dtypes {
			kernel, supported := qwen4_vk_hybrid_dtype_kernel(entry.dtype)
			if !supported {
				return false
			}
			if _, _, ok := qwen4_vk_hybrid_gemv_plan(kernel, entry.rows, entry.cols, 0); !ok {
				return false
			}
		}
	}
	return true
}

// qwen4_vk_hybrid_shared_supported reports whether the shared expert can run on
// the GPU: all three matrices need a kernel that accepts their dtype, shape and
// activation width.
@(private)
qwen4_vk_hybrid_shared_supported :: proc(
	gate, up, down: Tensor_View,
	width, shared_ff: int,
) -> bool {
	gate_kernel, gate_ok := qwen4_vk_hybrid_dtype_kernel(gate.dtype)
	up_kernel, up_ok := qwen4_vk_hybrid_dtype_kernel(up.dtype)
	down_kernel, down_ok := qwen4_vk_hybrid_dtype_kernel(down.dtype)
	if !gate_ok || !up_ok || !down_ok {
		return false
	}
	if _, _, ok := qwen4_vk_hybrid_gemv_plan(gate_kernel, shared_ff, width, 0); !ok {
		return false
	}
	if _, _, ok := qwen4_vk_hybrid_gemv_plan(up_kernel, shared_ff, width, 0); !ok {
		return false
	}
	if _, _, ok := qwen4_vk_hybrid_gemv_plan(down_kernel, width, shared_ff, 0); !ok {
		return false
	}
	return true
}

// qwen4_vk_hybrid_gemv_view_ok reports whether one tensor can be dispatched
// by a multi-CU GEMV kernel at exactly `rows x cols`.
@(private)
qwen4_vk_hybrid_gemv_view_ok :: proc(view: Tensor_View, rows, cols: int) -> bool {
	if len(view.data) == 0 || view.rows != rows || view.cols != cols {
		return false
	}
	kernel, supported := qwen4_vk_hybrid_dtype_kernel(view.dtype)
	if !supported {
		return false
	}
	_, _, plan_ok := qwen4_vk_hybrid_gemv_plan(kernel, rows, cols, 0)
	return plan_ok
}

// qwen4_vk_hybrid_f32_view_ok reports whether one tensor is the expected F32
// row (norms, gates and convolution weights the fused shaders read directly).
@(private)
qwen4_vk_hybrid_f32_view_ok :: proc(view: Tensor_View, rows, cols: int) -> bool {
	return view.dtype == .F32 && len(view.data) == rows*cols*size_of(f32) &&
		view.rows == rows && view.cols == cols
}

// qwen4_vk_hybrid_trunk_supported reports whether the fused GPU trunk can run
// this model's dense path exactly: the GDN trunk shader is specialised to a
// 128-wide state with kernel 4, the QSA batch shader to a 256-wide head, the
// HC fused post-mix to at most four streams, and every projection needs a
// GEMV kernel. Anything else keeps the CPU trunk (the MoE tier still runs).
@(private)
qwen4_vk_hybrid_trunk_supported :: proc(weights: ^Qwen4_Weights, alignment: u64) -> bool {
	if weights == nil {
		return false
	}
	cfg := &weights.cfg
	if len(weights.blocks) != cfg.trunk_block_count || cfg.trunk_block_count <= 0 ||
		cfg.vocab_size <= 0 || cfg.embedding_length <= 0 {
		return false
	}
	width := cfg.embedding_length
	streams := cfg.hc_count
	low_rank := cfg.hc_low_rank
	hidden := streams*width
	if streams < 2 || streams > 4 || low_rank <= 0 || width <= 0 {
		return false
	}
	if alignment == 0 || (u64(low_rank)*size_of(f32))%alignment != 0 {
		// The HC injection logits are read through a descriptor offset into
		// the projection buffer; it must satisfy the device alignment.
		return false
	}
	qk_heads := cfg.head_count
	v_heads := cfg.ssm_time_step_rank
	if cfg.ssm_state_size != 128 || cfg.ssm_conv_kernel != 4 || qk_heads <= 0 || v_heads <= 0 ||
		v_heads%qk_heads != 0 || cfg.ssm_inner_size != v_heads*cfg.ssm_state_size {
		return false
	}
	if cfg.key_length != 256 || cfg.head_count_kv <= 0 || cfg.head_count_kv > cfg.head_count ||
		cfg.head_count%cfg.head_count_kv != 0 {
		return false
	}
	if cfg.indexer_head_count <= 0 || cfg.indexer_key_length <= 0 || cfg.indexer_key_length > 256 {
		return false
	}
	if cfg.rope_dim <= 0 || cfg.rope_dim > cfg.key_length || cfg.rope_dim%2 != 0 {
		return false
	}
	kv_dim := cfg.head_count_kv*cfg.key_length
	q_dim := cfg.head_count*cfg.key_length
	qk_dim := qk_heads*cfg.ssm_state_size
	v_dim := v_heads*cfg.ssm_state_size
	idx_dim := cfg.indexer_head_count*cfg.indexer_key_length
	ple_in := 2*cfg.ple.heads_per_ngram*cfg.ple.embedding_length
	if len(cfg.ple.layers) > 0 && (cfg.ple.embedding_length <= 0 || cfg.ple.heads_per_ngram <= 0 ||
		cfg.ple.conv_kernel <= 1 || cfg.ple.ngram_size <= 0) {
		return false
	}
	if !qwen4_vk_hybrid_f32_view_ok(weights.output_hc_norm, 1, hidden) ||
		!qwen4_vk_hybrid_gemv_view_ok(weights.output_hc_down, low_rank, hidden) ||
		!qwen4_vk_hybrid_gemv_view_ok(weights.output_hc_up, hidden, low_rank) {
		return false
	}
	if weights.is_fitq {
		return weights.fitq_output != nil
	}
	if !qwen4_vk_hybrid_gemv_view_ok(weights.output, cfg.vocab_size, width) {
		return false
	}
	for &block in weights.blocks {
		if !qwen4_vk_hybrid_f32_view_ok(block.hc_attn_norm, 1, hidden) ||
			!qwen4_vk_hybrid_gemv_view_ok(block.hc_attn_down_inject, low_rank+streams, hidden) ||
			!qwen4_vk_hybrid_gemv_view_ok(block.hc_attn_up, hidden, low_rank) ||
			!qwen4_vk_hybrid_f32_view_ok(block.hc_ffn_norm, 1, hidden) ||
			!qwen4_vk_hybrid_gemv_view_ok(block.hc_ffn_down_inject, low_rank+streams, hidden) ||
			!qwen4_vk_hybrid_gemv_view_ok(block.hc_ffn_up, hidden, low_rank) {
			return false
		}
		switch block.kind {
		case .Recurrent:
			if !qwen4_vk_hybrid_gemv_view_ok(block.attn_qkv_gate, 2*qk_dim+2*v_dim, width) ||
				!qwen4_vk_hybrid_gemv_view_ok(block.ssm_beta_alpha, 2*v_heads, width) ||
				!qwen4_vk_hybrid_gemv_view_ok(block.ssm_out, width, v_dim) ||
				!qwen4_vk_hybrid_f32_view_ok(block.ssm_conv1d, 2*cfg.ssm_inner_size, cfg.ssm_conv_kernel) ||
				!qwen4_vk_hybrid_f32_view_ok(block.ssm_a, 1, v_heads) ||
				!qwen4_vk_hybrid_f32_view_ok(block.ssm_dt_bias, 1, v_heads) ||
				!qwen4_vk_hybrid_f32_view_ok(block.ssm_norm, 1, cfg.ssm_state_size) {
				return false
			}
		case .Full_Attention, .Mtp:
			if !qwen4_vk_hybrid_gemv_view_ok(block.attn_q, 2*q_dim, width) ||
				!qwen4_vk_hybrid_gemv_view_ok(block.attn_k, kv_dim, width) ||
				!qwen4_vk_hybrid_gemv_view_ok(block.attn_v, kv_dim, width) ||
				!qwen4_vk_hybrid_gemv_view_ok(block.attn_output, width, q_dim) ||
				!qwen4_vk_hybrid_f32_view_ok(block.attn_q_norm, 1, cfg.key_length) ||
				!qwen4_vk_hybrid_f32_view_ok(block.attn_k_norm, 1, cfg.key_length) ||
				!qwen4_vk_hybrid_gemv_view_ok(block.indexer_q_proj, idx_dim, width) ||
				!qwen4_vk_hybrid_gemv_view_ok(block.indexer_k_proj, cfg.indexer_key_length, width) ||
				!qwen4_vk_hybrid_f32_view_ok(block.indexer_q_norm, 1, cfg.indexer_key_length) ||
				!qwen4_vk_hybrid_f32_view_ok(block.indexer_k_norm, 1, cfg.indexer_key_length) {
				return false
			}
		}
		if block.has_ple {
			if !qwen4_vk_hybrid_gemv_view_ok(block.ple_key, hidden, ple_in) ||
				!qwen4_vk_hybrid_gemv_view_ok(block.ple_value, width, ple_in) ||
				!qwen4_vk_hybrid_f32_view_ok(block.ple_norm_key, 1, hidden) ||
				!qwen4_vk_hybrid_f32_view_ok(block.ple_norm_query, 1, hidden) ||
				!qwen4_vk_hybrid_f32_view_ok(block.ple_norm_conv, 1, hidden) ||
				len(block.ple_conv1d.data) == 0 || block.ple_conv1d.rows != hidden ||
				block.ple_conv1d.cols != cfg.ple.conv_kernel {
				return false
			}
		}
	}
	return true
}

// qwen4_vk_hybrid_trunk_dense_bytes is the padded device size of every trunk
// tensor the GPU path uploads: per-block HC/GDN/QSA/PLE weights (HC norms
// counted twice, plain and `1/streams`-scaled), the output HC mixer and
// `output.weight`.
@(private)
qwen4_vk_hybrid_trunk_dense_bytes :: proc(weights: ^Qwen4_Weights) -> u64 {
	total := qwen4_vk_hybrid_padded_weight_bytes(weights.output) +
		qwen4_vk_hybrid_padded_weight_bytes(weights.output_hc_norm)*2 +
		qwen4_vk_hybrid_padded_weight_bytes(weights.output_hc_down) +
		qwen4_vk_hybrid_padded_weight_bytes(weights.output_hc_up)
	for &block in weights.blocks {
		views := [5]Tensor_View{
			block.hc_attn_norm, block.hc_attn_down_inject, block.hc_attn_up,
			block.hc_ffn_norm, block.hc_ffn_down_inject,
		}
		for view in views {
			total = saturating_add(total, qwen4_vk_hybrid_padded_weight_bytes(view))
		}
		total = saturating_add(total, qwen4_vk_hybrid_padded_weight_bytes(block.hc_ffn_up))
		total = saturating_add(total, qwen4_vk_hybrid_padded_weight_bytes(block.hc_attn_norm))
		total = saturating_add(total, qwen4_vk_hybrid_padded_weight_bytes(block.hc_ffn_norm))
		switch block.kind {
		case .Recurrent:
			gdn_views := [7]Tensor_View{
				block.attn_qkv_gate, block.ssm_beta_alpha, block.ssm_out,
				block.ssm_conv1d, block.ssm_a, block.ssm_dt_bias, block.ssm_norm,
			}
			for view in gdn_views {
				total = saturating_add(total, qwen4_vk_hybrid_padded_weight_bytes(view))
			}
		case .Full_Attention, .Mtp:
			qsa_views := [10]Tensor_View{
				block.attn_q, block.attn_k, block.attn_v, block.attn_output,
				block.attn_q_norm, block.attn_k_norm, block.indexer_q_proj,
				block.indexer_k_norm, block.indexer_q_norm, block.indexer_k_proj,
			}
			for view in qsa_views {
				total = saturating_add(total, qwen4_vk_hybrid_padded_weight_bytes(view))
			}
		}
		if block.has_ple {
			ple_views := [5]Tensor_View{
				block.ple_key, block.ple_value, block.ple_norm_key,
				block.ple_norm_query, block.ple_norm_conv,
			}
			for view in ple_views {
				total = saturating_add(total, qwen4_vk_hybrid_padded_weight_bytes(view))
			}
		}
	}
	return total
}

@(private)
Qwen4_Vk_State_Buffer :: enum {
	Recurrent, Conv, K, V, Index_Raw, Index_Pool, Qsa_Scratch, Token_List, Ple_Conv, Ple_Weight,
}

@(private)
Qwen4_Vk_State_Size :: struct {
	layer_bytes: u64,
	stride:      u64,
	bytes:       u64,
}

// qwen4_vk_hybrid_state_sizes gives the size of each state buffer. `total` counts
// those that `kinds` puts in VRAM, which is all of them by default.
@(private)
qwen4_vk_hybrid_state_sizes :: proc(
	weights: ^Qwen4_Weights,
	max_seq: int,
	alignment: u64,
	cache_type_k: quant.KV_Cache_Type = .F16,
	cache_type_v: quant.KV_Cache_Type = .F16,
	kinds: [Qwen4_Vk_State_Buffer]vk.Buffer_Kind = {},
) -> (sizes: [Qwen4_Vk_State_Buffer]Qwen4_Vk_State_Size, total: u64) {
	cfg := &weights.cfg
	buffer_alignment := max(alignment, QWEN4_VK_HYBRID_ALIGNMENT_FLOOR)
	rec_count, attn_count: u64
	has_ple := false
	for &block in weights.blocks {
		if block.kind == .Recurrent {
			rec_count += 1
		} else {
			attn_count += 1
		}
		has_ple = has_ple || block.has_ple
	}
	rec_bytes := u64(cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size)*size_of(f32)
	conv_bytes := u64((cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size)*size_of(f32)
	idx_bytes := u64(cfg.indexer_key_length)*qwen4_vk_hybrid_qsa_index_bytes(cfg.indexer_key_length)
	score_words, list_words := qwen4_vk_qsa_scratch_words(cfg, max_seq, 1)
	max_attention_count := min(max_seq, cpu.QWEN4_QSA_TOP_K+qwen4_state_compress_ratio(cfg)-1)
	qsa_splits := qwen4_vk_hybrid_qsa_decode_splits(max_attention_count)
	qsa_scratch_words := score_words
	if qsa_splits > 1 {
		qsa_scratch_words = max(qsa_scratch_words, qsa_splits*cfg.head_count*(cfg.key_length+2))
	}
	layer_sizes := [Qwen4_Vk_State_Buffer]u64{
		.Recurrent   = rec_bytes,
		.Conv        = conv_bytes,
		.K           = u64(max_seq)*qwen4_vk_hybrid_kv_row_size(cfg, cache_type_k),
		.V           = u64(max_seq)*qwen4_vk_hybrid_kv_row_size(cfg, cache_type_v),
		.Index_Raw   = u64(max_seq)*idx_bytes,
		.Index_Pool  = u64(score_words)*idx_bytes,
		.Qsa_Scratch = u64(qsa_scratch_words)*size_of(f32),
		.Token_List  = u64(list_words)*size_of(u32),
		.Ple_Conv    = 0,
		.Ple_Weight  = 0,
	}
	for layer_bytes, kind in layer_sizes {
		if kind == .Recurrent || kind == .Ple_Conv || kind == .Ple_Weight {
			continue
		}
		count := rec_count if kind == .Conv else attn_count
		if kind == .Qsa_Scratch {
			count = min(attn_count, 1)
		}
		stride := qwen4_vk_hybrid_align_up(layer_bytes, buffer_alignment)
		sizes[kind] = {layer_bytes, stride, max(count*stride, 1)}
	}
	sizes[.Recurrent] = {rec_bytes, rec_bytes, max(rec_count*rec_bytes, size_of(f32))}
	hidden := u64(cfg.hc_count*cfg.embedding_length)
	if has_ple {
		sizes[.Ple_Conv].bytes = hidden*u64((cfg.ple.conv_kernel-1)*cfg.ple.ngram_size)*size_of(f32)
		sizes[.Ple_Weight].bytes = hidden*u64(cfg.ple.conv_kernel)*size_of(f32)
	}
	for size, kind in sizes {
		if kinds[kind] == .Device_Local {
			total = saturating_add(total, size.bytes)
		}
	}
	return
}

// qwen4_vk_hybrid_kv_initial_rows is the first physical KV capacity for a
// logical ceiling of `max_seq` and an explicit request of `requested` rows
// (zero selects the default), clamped into `1 .. max_seq`.
@(private)
qwen4_vk_hybrid_kv_initial_rows :: proc(max_seq, requested: int, budget: u64 = 0) -> int {
	rows := requested > 0 ? requested : QWEN4_VK_HYBRID_KV_INITIAL_ROWS
	if qwen4_vk_hybrid_tight_vram(budget) {
		rows = min(rows, 1024)
	}
	return clamp(rows, 1, max(max_seq, 1))
}

// qwen4_vk_hybrid_kv_grow_rows picks the physical capacity that holds
// `needed` rows: double the current capacity (so growth reallocates O(log n)
// times over a long generation), unless the doubled cache does not fit in
// `free_bytes` of VRAM beside the resident experts, in which case only the
// needed rows rounded up to the alignment. Never above `max_seq`, and never
// below `needed` (an unbudgeted caller may overshoot the plan; the driver
// then spills or fails the allocation, which the caller surfaces).
@(private)
qwen4_vk_hybrid_kv_grow_rows :: proc(capacity, needed, max_seq: int, row_bytes, free_bytes: u64, budget_known: bool) -> int {
	if needed <= capacity {
		return capacity
	}
	doubled := min(max_seq, max(needed, capacity*2))
	if budget_known && row_bytes > 0 && u64(doubled)*row_bytes > free_bytes {
		align := QWEN4_VK_HYBRID_KV_GROW_ALIGN_ROWS
		return min(doubled, max(needed, (needed+align-1)/align*align))
	}
	return doubled
}

// qwen4_vk_hybrid_kv_grow_free_bytes returns the VRAM headroom available for
// the newly allocated KV caches inside `plan_budget_bytes`, accounting for
// dense weights, any prior MTP cache growth, the old state staying alive
// during the prefix copy, and residency headroom.
@(private)
qwen4_vk_hybrid_kv_grow_free_bytes :: proc(
	plan_budget_bytes, dense_bytes, old_state_bytes, mtp_kv_growth_bytes: u64,
) -> u64 {
	occupied := saturating_add(dense_bytes, old_state_bytes)
	occupied = saturating_add(occupied, mtp_kv_growth_bytes)
	occupied = saturating_add(occupied, RESIDENCY_HEADROOM_BYTES)
	if plan_budget_bytes <= occupied {
		return 0
	}
	return plan_budget_bytes - occupied
}

// qwen4_vk_hybrid_kv_row_size is the device size of one position of one layer's K
// or V cache in format `dtype`.
@(private)
qwen4_vk_hybrid_kv_row_size :: proc(cfg: ^Qwen4_Config, dtype: quant.KV_Cache_Type) -> u64 {
	dim := cfg.head_count_kv*cfg.key_length
	if dtype == .Auto || dtype == .F16 {
		return u64(dim)*QWEN4_VK_HYBRID_KV_BYTES_PER_ELEMENT
	}
	return u64(quant.kv_device_row_bytes(dtype, dim))
}

// qwen4_vk_kv_types_ok reports whether the trunk caches can hold the model's
// heads in these formats: block formats need a head size that is a multiple of 32.
qwen4_vk_kv_types_ok :: proc(cfg: ^Qwen4_Config, key_type, value_type: quant.KV_Cache_Type) -> bool {
	for dtype in ([2]quant.KV_Cache_Type{key_type, value_type}) {
		if dtype != .Auto && (QWEN4_VK_F32_KV || quant.kv_device_row_bytes(dtype, cfg.key_length) == 0) {
			return false
		}
	}
	return true
}

// qwen4_vk_hybrid_kv_row_bytes is the per-position VRAM footprint of the growing
// caches (K + V + indexer raw + indexer pool) across every full-attention layer.
@(private)
qwen4_vk_hybrid_kv_row_bytes :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> u64 {
	cfg := &executor.weights.cfg
	idx_bytes := u64(cfg.indexer_key_length)*qwen4_vk_hybrid_qsa_index_bytes(cfg.indexer_key_length)
	kpool := u64(max(qwen4_state_compress_ratio(cfg), 1))
	rows := #partial [Qwen4_Vk_State_Buffer]u64{
		.K          = qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_k),
		.V          = qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_v),
		.Index_Raw  = idx_bytes,
		.Index_Pool = (idx_bytes + kpool - 1)/kpool,
	}
	per_layer: u64
	for kind in QWEN4_KV_PAGED {
		if executor.kv_kinds[kind] == .Device_Local {
			per_layer += rows[kind]
		}
	}
	attn_layers: u64
	for &block in executor.weights.blocks {
		if block.kind != .Recurrent {
			attn_layers += 1
		}
	}
	return saturating_add(per_layer*attn_layers, 1)
}

// qwen4_vk_hybrid_shrink_slab_pool physically releases whole slab chunks from
// the tail of the pool until the chunks left fit `budget` (the plan budget
// minus the new KV state). The caller follows it with
// `qwen4_vk_hybrid_regrow_slab_pool`. Evicted experts run on the CPU tier;
// the residency tables keep describing the surviving prefix, so every
// descriptor set, batched set and pre-recorded command that referenced a
// released chunk must be dropped by the caller. The GPU must be idle.
@(private)
qwen4_vk_hybrid_shrink_slab_pool :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, budget: u64) -> (freed_chunks: int, err: Qwen4_Vk_Hybrid_Error) {
	qwen4_vk_hybrid_slab_borrow_release(executor) or_return
	if executor.promotion_ring.timeline != 0 {
		qwen4_vk_hybrid_drain_promotions(executor) or_return
	}
	manager := &executor.residency
	if len(executor.sparse_slabs) > 0 {
		return 0, qwen4_vram_fit(executor)
	}
	residency_refill_keep_pending(manager)
	manager.record_shrink = true
	defer manager.record_shrink = false
	// The manager also records the smaller budget so later promotions never
	// re-grow past it; it evicts occupants above the new bound.
	residency_shrink_to_budget(manager, budget)
	keep_slabs := manager.total_slabs
	// Whole chunks only: a chunk is released when its last slab is above the
	// bound, so surviving slabs keep their chunk and offset untouched. Slabs
	// are laid out in chunk order, so the surviving chunks are those holding
	// a slab index below `keep_slabs`.
	keep_chunks := 0
	surviving_slabs := 0
	if len(manager.pools) > 1 {
		for slab, index in executor.slabs {
			if residency_slab_active(manager, index) && slab.chunk+1 > keep_chunks {
				keep_chunks = slab.chunk+1
			}
		}
		for keep_chunks > 0 {
			last := keep_chunks-1
			partial := false
			for slab, index in executor.slabs {
				if slab.chunk == last && !residency_slab_active(manager, index) {
					partial = true
					break
				}
			}
			if !partial {
				break
			}
			targets := make([]int, len(manager.pools), context.temp_allocator)
			for &pool, class in manager.pools {
				count := 0
				for local in 0 ..< pool.count {
					index := pool.first+local
					if index < len(executor.slabs) && executor.slabs[index].chunk < last {
						count += 1
					}
				}
				targets[class] = count
			}
			residency_apply_counts(manager, targets, for_borrow = true)
			keep_chunks -= 1
		}
		for slab, index in executor.slabs {
			if slab.chunk < keep_chunks {
				surviving_slabs = index+1
			}
		}
	} else {
		for slab, index in executor.slabs {
			if index < keep_slabs && slab.chunk+1 > keep_chunks {
				keep_chunks = slab.chunk+1
			}
		}
		for slab, index in executor.slabs {
			if slab.chunk < keep_chunks {
				surviving_slabs = index+1
			}
		}
		// A chunk can hold the whole pool, so keeping one that is only partly
		// inside the budget would leave the KV growth unpaid. Release it too;
		// `qwen4_vk_hybrid_regrow_slab_pool` recreates it at the size that fits.
		if keep_chunks > 0 && surviving_slabs > keep_slabs {
			first := surviving_slabs
			for first > 0 && executor.slabs[first-1].chunk == keep_chunks-1 {
				first -= 1
			}
			residency_set_slab_limit(manager, first, for_borrow = true)
			if manager.total_slabs == first {
				keep_chunks -= 1
				surviving_slabs = first
				keep_slabs = first
			}
		}
	}
	// The slab metadata and physical chunks were sized once. Lowering the cap
	// to the slabs backed by surviving chunks keeps a later budget increase
	// from promoting into slabs whose chunks are already gone, while letting
	// transient peak shrinks reuse the surviving tail of the last chunk once
	// temporary buffers (such as old KV caches during growth) are freed.
	if manager.slab_cap <= 0 || surviving_slabs < manager.slab_cap {
		manager.slab_cap = surviving_slabs
	}
	freed_chunks = len(executor.slab_pool) - keep_chunks
	if freed_chunks > 0 {
		// Drop cached command buffers, descriptor sets and transfer streams over
		// the tail chunks BEFORE destroying the VkBuffers.
		qwen4_vk_decode_graph_destroy(executor)
		if executor.batch != nil {
			qwen4_vk_hybrid_batch_destroy(executor)
		}
		for chunk in keep_chunks ..< len(executor.slab_pool) {
			released := executor.slab_pool[chunk].size
			vk.destroy_buffer(&executor.ctx, &executor.slab_pool[chunk])
			executor.vram_accounted_bytes -= min(executor.vram_accounted_bytes, released)
		}
		executor.slab_pool = executor.slab_pool[:keep_chunks]
		executor.batched_sets = executor.batched_sets[:keep_chunks]
	}
	if surviving_slabs < len(executor.slabs) {
		executor.slabs = executor.slabs[:surviving_slabs]
	}
	return freed_chunks, .None
}

// qwen4_vk_hybrid_regrow_slab_pool fills the plan budget with expert slabs
// again after `qwen4_vk_hybrid_shrink_slab_pool` and the allocation it made
// room for. Released chunks come back in order, the last one cut to the slabs
// that fit, so slab indices, offsets and `slabs_per_chunk` stay valid. Evicted
// experts are queued for refill. A failed allocation only leaves a smaller
// pool: the experts run on the CPU. The GPU must be idle.
@(private)
qwen4_vk_hybrid_regrow_slab_pool :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	vk.mem_use(.Expert_Slabs)
	manager := &executor.residency
	if len(executor.sparse_slabs) > 0 {
		vk_error := executor.last_vk_error
		_ = qwen4_vram_fit(executor)
		executor.last_vk_error = vk_error
		return
	}
	// Losing slabs is not the failure the caller may be reporting.
	vk_error := executor.last_vk_error
	defer {
		executor.last_vk_error = vk_error
		residency_set_slab_limit(manager, residency_total_for_budget(manager, executor.plan_budget_bytes))
		residency_borrow_refill_prepare(manager)
	}
	if raw_data(executor.slabs) == nil || raw_data(executor.slab_pool) == nil || raw_data(executor.batched_sets) == nil {
		return
	}
	// Shrinking only shortens these slices; the arrays keep their first size.
	slabs := raw_data(executor.slabs)[:len(manager.slabs)]
	manager.slab_cap = len(slabs)
	defer manager.slab_cap = len(executor.slabs)
	if len(manager.pools) > 1 {
		reserved := saturating_add(manager.dense_bytes, manager.kv_ssm_bytes)
		reserved = saturating_add(reserved, RESIDENCY_HEADROOM_BYTES)
		available := u64(0)
		if executor.plan_budget_bytes > reserved {
			available = executor.plan_budget_bytes-reserved
		}
		targets := make([]int, len(manager.pools), context.temp_allocator)
		residency_target_counts(manager, available, len(slabs), targets)
		needed_chunks := len(executor.slab_pool)
		for &pool, class in manager.pools {
			count := targets[class]
			if count <= 0 {
				continue
			}
			last := pool.first+count-1
			if last < len(slabs) {
				needed_chunks = max(needed_chunks, slabs[last].chunk+1)
			}
		}
		slabs_end := len(executor.slabs)
		for chunk in len(executor.slab_pool) ..< needed_chunks {
			first_index, end_index := -1, 0
			size := u64(0)
			for slab, index in slabs {
				if slab.chunk != chunk {
					continue
				}
				if first_index < 0 {
					first_index = index
				}
				end_index = index+1
				size = max(size, slab.offset+qwen4_slab_stride(executor, index))
			}
			if first_index < 0 || size == 0 {
				break
			}
			qwen4_vk_decode_graph_destroy(executor)
			qwen4_vk_hybrid_batch_destroy(executor)
			buffer: vk.Buffer
			if err := qwen4_vk_hybrid_create_buffer(executor, &buffer, size, .Device_Local); err != .None {
				break
			}
			executor.slab_pool = raw_data(executor.slab_pool)[:chunk+1]
			executor.batched_sets = raw_data(executor.batched_sets)[:chunk+1]
			executor.slab_pool[chunk] = buffer
			if err := qwen4_vk_hybrid_rebind_slab_chunk(executor, chunk, first_index, slabs[first_index:end_index]); err != .None {
				vk.destroy_buffer(&executor.ctx, &executor.slab_pool[chunk])
				executor.vram_accounted_bytes -= min(executor.vram_accounted_bytes, buffer.size)
				executor.slab_pool = executor.slab_pool[:chunk]
				executor.batched_sets = executor.batched_sets[:chunk]
				break
			}
			slabs_end = max(slabs_end, end_index)
		}
		if slabs_end > len(executor.slabs) {
			executor.slabs = slabs[:slabs_end]
		}
		return
	}
	target := residency_total_for_budget(manager, executor.plan_budget_bytes)
	for len(executor.slabs) < target {
		first := len(executor.slabs)
		chunk := slabs[first].chunk
		if chunk != len(executor.slab_pool) {
			return
		}
		end := first
		for end < target && slabs[end].chunk == chunk {
			end += 1
		}
		qwen4_vk_decode_graph_destroy(executor)
		qwen4_vk_hybrid_batch_destroy(executor)
		buffer: vk.Buffer
		if err := qwen4_vk_hybrid_create_buffer(
			executor, &buffer, slabs[end-1].offset+qwen4_slab_stride(executor, end-1), .Device_Local,
		); err != .None {
			return
		}
		executor.slab_pool = raw_data(executor.slab_pool)[:chunk+1]
		executor.batched_sets = raw_data(executor.batched_sets)[:chunk+1]
		executor.slab_pool[chunk] = buffer
		if err := qwen4_vk_hybrid_rebind_slab_chunk(executor, chunk, first, slabs[first:end]); err != .None {
			vk.destroy_buffer(&executor.ctx, &executor.slab_pool[chunk])
			executor.vram_accounted_bytes -= min(executor.vram_accounted_bytes, buffer.size)
			executor.slab_pool = executor.slab_pool[:chunk]
			executor.batched_sets = executor.batched_sets[:chunk]
			return
		}
		executor.slabs = slabs[:end]
	}
}

// qwen4_vk_hybrid_rebind_slab_chunk points the existing descriptor sets of one
// chunk at its new buffer. Binding 0 is the weights in every one of them.
@(private)
qwen4_vk_hybrid_rebind_slab_chunk :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, chunk: int, first_slab: int, slabs: []Qwen4_Vk_Hybrid_Slab,
) -> Qwen4_Vk_Hybrid_Error {
	rebind :: proc(
		executor: ^Qwen4_Vk_Hybrid_Executor, set: vulkan.DescriptorSet, buffer: ^vk.Buffer, offset: u64 = 0, size: u64 = 0,
	) -> Qwen4_Vk_Hybrid_Error {
		if set == 0 {
			return .None
		}
		range := [1]vk.Buffer_Range{{buffer = buffer, offset = offset, size = size}}
		if err := vk.update_descriptor_ranges(&executor.ctx, set, range[:]); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		return .None
	}
	buffer := &executor.slab_pool[chunk]
	for &slab, local in slabs {
		layout := qwen4_slab_layout_for(&executor.residency, first_slab+local)
		rebind(executor, slab.gate, buffer, slab.offset, layout.gate_capacity) or_return
		rebind(executor, slab.up, buffer, slab.offset+layout.up_offset, layout.up_capacity) or_return
		// `down_slots[0]` is `down`.
		rebind(executor, slab.down, buffer, slab.offset+layout.down_offset, layout.down_capacity) or_return
		for set in slab.down_slots[1:] {
			rebind(executor, set, buffer, slab.offset+layout.down_offset, layout.down_capacity) or_return
		}
	}
	rebind(executor, executor.batched_sets[chunk].gate_up, buffer) or_return
	return rebind(executor, executor.batched_sets[chunk].down, buffer)
}

@(private)
qwen4_vk_hybrid_slot_stride :: proc(cfg: ^Qwen4_Config) -> int {
	if cfg.expert_used_count <= 1 {
		return max(cfg.expert_ff_len, cfg.shared_ff_len)
	}
	return int(qwen4_vk_hybrid_align_up(u64(cfg.expert_ff_len), QWEN4_VK_HYBRID_SLOT_ALIGN_FLOATS))
}

// qwen4_vk_hybrid_prepare_layout sizes one expert slab, computes the bytes the
// always-resident MoE weights occupy, and plans the global pool.
@(private)
qwen4_vk_hybrid_prepare_layout :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	options: Qwen4_Vk_Hybrid_Options,
	loc := #caller_location,
) -> Qwen4_Vk_Hybrid_Error {
	weights := executor.weights
	properties: vulkan.PhysicalDeviceProperties
	vulkan.GetPhysicalDeviceProperties(executor.ctx.physical_device, &properties)
	alignment := u64(properties.limits.minStorageBufferOffsetAlignment)
	if alignment < QWEN4_VK_HYBRID_ALIGNMENT_FLOOR {
		alignment = QWEN4_VK_HYBRID_ALIGNMENT_FLOOR
	}
	executor.alignment = alignment
	if !qwen4_vk_kv_types_ok(&weights.cfg, options.cache_type_k, options.cache_type_v) {
		return .Invalid_Argument
	}
	executor.cache_type_k = options.cache_type_k == .Auto ? .F16 : options.cache_type_k
	executor.cache_type_v = options.cache_type_v == .Auto ? .F16 : options.cache_type_v
	executor.trunk_enabled = qwen4_vk_hybrid_trunk_supported(weights, alignment)
	if !qwen4_vk_hybrid_device_limits_supported(properties.limits, executor.trunk_enabled) {
		return .Unsupported_Device
	}
	if executor.trunk_enabled {
		executor.trunk_dense_bytes = qwen4_vk_hybrid_trunk_dense_bytes(weights)
		executor.max_seq = options.max_seq
		if executor.max_seq == 0 {
			executor.max_seq = QWEN4_VK_HYBRID_DEFAULT_MAX_SEQ
			if weights.cfg.context_length > 0 {
				executor.max_seq = min(executor.max_seq, weights.cfg.context_length)
			}
		}
	}

	max_gate: u64
	max_up: u64
	max_down: u64
	max_dense: u64
	dense_bytes: u64
	router_total_bytes: u64
	for &block in weights.blocks {
		if weights.is_fitq {
			router_bytes := qwen4_vk_hybrid_padded_weight_bytes(block.ffn_gate_inp)
			if options.quantized_router {
				router_bytes = qwen4_vk_hybrid_q8_router_bytes(block.ffn_gate_inp.rows, block.ffn_gate_inp.cols)
			}
			if router_bytes == 0 {
				return .Unsupported_Weights
			}
			router_total_bytes = saturating_add(router_total_bytes, router_bytes)
			max_dense = max(max_dense, router_bytes)
			shexp_gate_bytes := qwen4_vk_hybrid_padded_weight_bytes(block.ffn_gate_inp_shexp)
			dense_bytes = saturating_add(dense_bytes, shexp_gate_bytes)
			max_dense = max(max_dense, shexp_gate_bytes)
			continue
		}
		gate_bytes := u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_gate_exps))
		up_bytes := u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_up_exps))
		down_bytes := u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_down_exps))
		if gate_bytes == 0 || up_bytes == 0 || down_bytes == 0 {
			return .Unsupported_Weights
		}
		max_gate = max(max_gate, gate_bytes)
		max_up = max(max_up, up_bytes)
		max_down = max(max_down, down_bytes)
		shared_gpu := qwen4_vk_hybrid_shared_supported(
			block.ffn_gate_shexp,
			block.ffn_up_shexp,
			block.ffn_down_shexp,
			weights.cfg.embedding_length,
			weights.cfg.shared_ff_len,
		)
		router_bytes := qwen4_vk_hybrid_padded_weight_bytes(block.ffn_gate_inp)
		if block.ffn_gate_inp.dtype != .F32 && (options.quantized_router || executor.router_bf16) {
			return .Unsupported_Weights
		}
		if options.quantized_router {
			router_bytes = qwen4_vk_hybrid_q8_router_bytes(block.ffn_gate_inp.rows, block.ffn_gate_inp.cols)
		}
		if router_bytes == 0 {
			return .Unsupported_Weights
		}
		router_total_bytes = saturating_add(router_total_bytes, router_bytes)
		max_dense = max(max_dense, router_bytes)
		if !shared_gpu {
			continue
		}
		shared_views := [4]Tensor_View{
			block.ffn_gate_shexp,
			block.ffn_up_shexp,
			block.ffn_down_shexp,
			block.ffn_gate_inp_shexp,
		}
		for view in shared_views {
			bytes := qwen4_vk_hybrid_padded_weight_bytes(view)
			if bytes == 0 {
				return .Unsupported_Weights
			}
			dense_bytes = saturating_add(dense_bytes, bytes)
			max_dense = max(max_dense, bytes)
		}
	}
	records: []Qwen4_Expert_Record
	mixed_layer := false
	if weights.is_fitq {
		executor.transfer_capacity = int(max(max_dense, u64(16*1024*1024)))
	} else {
		if max_gate == 0 || max_up == 0 || max_down == 0 || max_dense == 0 {
			return .Unsupported_Weights
		}
		executor.scratch_layout = qwen4_slab_layout(max_gate, max_up, max_down, alignment)
		if executor.gate_capacity == 0 || executor.slab_stride <= executor.down_offset ||
			executor.slab_stride > u64(max(int)) {
			return .Invalid_Argument
		}
		rec, records_err := qwen4_expert_records_from_weights(weights, alignment, executor.allocator, loc)
		if records_err != .None {
			return .Unsupported_Weights
		}
		records = rec
		executor.records = records
		for layer in 0 ..< weights.cfg.trunk_block_count {
			first := records[layer*weights.cfg.expert_count]
			for expert in 1 ..< weights.cfg.expert_count {
				if !qwen4_record_equal(first, records[layer*weights.cfg.expert_count+expert]) {
					mixed_layer = true
					break
				}
			}
			if mixed_layer {
				break
			}
		}
		if mixed_layer {
			max_stride: u64
			for record in records {
				max_stride = max(max_stride, qwen4_slab_round(record.total))
			}
			executor.scratch_layout.slab_stride = max(executor.scratch_layout.slab_stride, max_stride)
		}
		executor.transfer_capacity = int(max(max_dense, executor.slab_stride))
	}

	plan_budget := qwen4_vk_hybrid_vram_budget(executor, options)
	if plan_budget == 0 {
		return .Unsupported_Device
	}
	executor.plan_budget_bytes = plan_budget
	executor.resident_tokens = qwen4_vk_hybrid_resident_chunk(executor)
	executor.batch_tokens = executor.resident_tokens
	executor.slab_limit_pinned = options.slab_limit > 0
	executor.kv_paged = options.dynamic_vram && executor.ctx.caps.sparse_buffers
	executor.kv_kinds = qwen4_kv_cache_kinds(&executor.ctx, options.kv_ram)
	// The layout reserves the MoE dense weights, the whole GPU trunk (when
	// enabled) and the caller's own reservation as dense VRAM, and the
	// recurrent/KV state at its initial physical capacity as KV/SSM space;
	// whatever budget remains becomes hot L1 slabs. KV growth later shrinks
	// the slab pool back into this same budget.
	reserved := saturating_add(saturating_add(dense_bytes, executor.trunk_dense_bytes), options.reserved_vram_bytes)
	if executor.kv_kinds[.Index_Raw] != .Device_Local {
		reserved -= min(reserved, options.reserved_index_raw_bytes)
	}
	// Keep room for the decode graph's transient slab buffer when streaming is
	// possible. Its staging ring lives in GTT, so only the device-local scratch
	// slabs come out of VRAM. Predicated-only schedules do not allocate it.
	predicated_env := os.get_env(QWEN4_DECODE_PREDICATED_ENV, context.temp_allocator)
	stream_requested := options.stream_decode_misses ||
		os.get_env("TERNSHIFT_QWEN4_STREAM_EXPERTS", context.temp_allocator) == "1"
	if stream_requested && executor.ctx.caps.timeline_semaphore && weights.cfg.expert_used_count > 0 &&
	   weights.cfg.expert_used_count <= vk.TRANSFER_STREAM_MAX_SLOTS && predicated_env == "" {
		stream_slots := weights.cfg.expert_used_count
		reserved = saturating_add(reserved, u64(stream_slots)*executor.slab_stride)
	}
	state_bytes: u64
	if executor.trunk_enabled {
		executor.kv_initial_rows = qwen4_vk_hybrid_kv_initial_rows(executor.max_seq, options.kv_initial_rows, plan_budget)
		sizes, initial_bytes := qwen4_vk_hybrid_state_sizes(weights, executor.kv_initial_rows, alignment, options.cache_type_k, options.cache_type_v, executor.kv_kinds)
		_, stage_bytes := qwen4_kv_stage_layout(executor, executor.kv_initial_rows)
		state_bytes = saturating_add(initial_bytes, stage_bytes)
		reserved = saturating_add(reserved, qwen4_vk_hybrid_batch_device_bytes_at(executor, qwen4_vk_hybrid_resident_chunk(executor)))
		snapshot := sizes[.Recurrent].bytes + 2*sizes[.Conv].bytes + sizes[.Ple_Conv].bytes
		reserved = saturating_add(reserved, snapshot)
		slots := u64(weights.cfg.expert_used_count*qwen4_vk_hybrid_resident_chunk(executor))
		reserved = saturating_add(reserved, slots*u64(qwen4_vk_hybrid_slot_stride(&weights.cfg))*size_of(f32))
	}
	router_env, router_env_found := os.lookup_env("TERNSHIFT_QWEN4_GPU_ROUTER", context.temp_allocator)
	router_disabled := router_env_found && router_env == "0"
	router_fits := qwen4_vk_hybrid_gpu_router_fits(
		executor.trunk_enabled,
		weights.cfg.expert_count,
		weights.cfg.embedding_length,
		router_total_bytes,
		reserved,
		state_bytes,
		plan_budget,
		router_disabled,
	)
	executor.router_mode = qwen4_vk_hybrid_router_mode(options.quantized_router, router_fits)
	if qwen4_router_on_gpu(executor.router_mode) {
		executor.router_vram_bytes = router_total_bytes
		reserved = saturating_add(reserved, router_total_bytes)
	}
	layout := residency_layout_for({
		dense_vram_bytes  = reserved,
		kv_ssm_vram_bytes = state_bytes,
		expert_slab_bytes = executor.slab_stride,
		total_experts     = qwen4_total_experts(weights),
		vram_budget_bytes = plan_budget,
	})
	if executor.trunk_enabled && layout.reserved_bytes > plan_budget {
		// The dense trunk plus the initial KV capacity alone exceed the
		// budget: no slab plan can run this model on this device.
		return .Context_Exceeds_VRAM
	}
	follow_vram := qwen4_vram_follow_init(executor, options)
	if follow_vram {
		// Give every slab the card could ever hold an address; memory follows.
		layout = residency_layout_for({
			dense_vram_bytes  = reserved,
			kv_ssm_vram_bytes = state_bytes,
			expert_slab_bytes = executor.slab_stride,
			total_experts     = qwen4_total_experts(weights),
			vram_budget_bytes = max(plan_budget, executor.vram_follow.total_bytes),
		})
	}
	packing := Qwen4_Slab_Packing {
		records    = records,
		alignment  = alignment,
		limit      = options.slab_limit,
		per_chunk  = qwen4_vk_hybrid_slabs_per_chunk(executor),
		expandable = follow_vram && mixed_layer,
	}
	executor.layout = layout
	if err := residency_manager_init(
		&executor.residency,
		layout,
		weights.cfg.trunk_block_count,
		weights.cfg.expert_count,
		executor.allocator,
		loc,
		packing,
		profile = executor.residency_profile,
	); err != .None {
		return .Residency_Init_Failed
	}
	executor.layout.total_slabs = executor.residency.total_slabs
	if follow_vram {
		manager := &executor.residency
		offline, offline_err := make([]bool, len(manager.slabs), executor.allocator, loc)
		if offline_err != nil {
			return .Out_Of_Memory
		}
		slice.fill(offline, true)
		manager.offline = offline
		manager.offline_slabs = manager.total_slabs
	}
	return .None
}

@(private)
qwen4_vk_hybrid_router_mode :: proc(quantized, fits: bool) -> Qwen4_Router_Mode {
	if quantized {
		return .Q8_0_GPU if fits else .Q8_0_Host
	}
	return .F32_GPU if fits else .F32_Host
}

// Checks the route shader geometry and the room left for the selected format.
@(private)
qwen4_vk_hybrid_gpu_router_fits :: proc(
	trunk_enabled: bool,
	expert_count: int,
	embedding_length: int,
	router_total_bytes: u64,
	reserved_bytes: u64,
	state_estimate_bytes: u64,
	plan_budget: u64,
	disabled_by_env := false,
) -> bool {
	if !trunk_enabled || disabled_by_env || router_total_bytes == 0 ||
		expert_count <= 0 || expert_count > 256 ||
		embedding_length <= 0 || embedding_length%4 != 0 {
		return false
	}
	needed := saturating_add(reserved_bytes, router_total_bytes)
	needed = saturating_add(needed, state_estimate_bytes)
	needed = saturating_add(needed, RESIDENCY_HEADROOM_BYTES)
	return needed <= plan_budget
}

// qwen4_vk_hybrid_gdn_decode_grid computes the workgroup dispatch counts for
// the three passes of `gdn_decode`:
//   - op 0 (conv+norm): `n_qk_heads + n_v_heads` WGs
//   - op 1 (state update): `(4 col_tiles, n_v_heads)` WGs
//   - op 2 (RMSNorm+Z-gate): `n_v_heads` WGs
@(private)
qwen4_vk_hybrid_gdn_decode_grid :: proc(
	n_qk_heads, n_v_heads, head_dim: int,
) -> (grid: Qwen4_Vk_Hybrid_Gdn_Decode_Grid, ok: bool) {
	if n_qk_heads <= 0 || n_v_heads <= 0 || head_dim != 128 || n_v_heads%n_qk_heads != 0 {
		return {}, false
	}
	return Qwen4_Vk_Hybrid_Gdn_Decode_Grid{
		conv_groups = u32(n_qk_heads+n_v_heads),
		state_x     = u32(QWEN4_VK_HYBRID_GDN_DECODE_COL_TILES),
		state_y     = u32(n_v_heads),
		norm_groups = u32(n_v_heads),
	}, true
}

@(private)
qwen4_vk_hybrid_device_limits_supported :: proc(limits: vulkan.PhysicalDeviceLimits, trunk: bool) -> bool {
	workgroup: u32 = 64
	bindings: u32 = 6
	if trunk {
		workgroup = 1024
		bindings = 16
	}
	return limits.maxComputeWorkGroupInvocations >= workgroup &&
	       limits.maxComputeWorkGroupSize[0] >= workgroup &&
	       limits.maxPerStageDescriptorStorageBuffers >= bindings &&
	       limits.maxDescriptorSetStorageBuffers >= bindings &&
	       limits.maxPerStageResources >= bindings
}

// qwen4_vk_hybrid_vram_budget turns the option and device telemetry into one
// byte budget. An explicit total is used as given so tests stay deterministic;
// auto-detection subtracts the VRAM other clients hold, then holds back
// QWEN4_VK_HYBRID_VRAM_RESERVE_DIVISOR of the remainder.
@(private)
qwen4_vk_hybrid_vram_budget :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	options: Qwen4_Vk_Hybrid_Options,
) -> u64 {
	if options.vram_total_bytes != 0 {
		return options.vram_total_bytes
	}
	memory := vk.query_memory_budget(&executor.ctx)
	total := memory.device_local_budget_bytes
	if total == 0 {
		total = memory.device_local_size_bytes
	}
	if total == 0 {
		return 0
	}
	base := total
	if memory.device_local_usage_bytes > 0 {
		// In VK_EXT_memory_budget, heapBudget is the process limit and
		// heapUsage is current usage; available headroom is budget - usage.
		if memory.device_local_budget_bytes > memory.device_local_usage_bytes {
			base = memory.device_local_budget_bytes - memory.device_local_usage_bytes
		} else {
			base = 0
		}
	} else {
		external := qwen4_vk_hybrid_vram_used_bytes(&executor.ctx)
		if external > 0 {
			base = total - external if external < total else 0
		}
	}
	if base == 0 {
		return 0
	}
	budget := base-min(base/QWEN4_VK_HYBRID_VRAM_RESERVE_DIVISOR, 64 << 20)
	// With the GPU trunk resident the default plan stays under the 4,700 MiB
	// envelope (dense + LM head + state + ~2 GiB of slabs); a caller that
	// wants more passes an explicit total, which is honoured above.
	if executor.trunk_enabled && budget > QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES {
		budget = QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES
	}
	return budget
}

// qwen4_vk_hybrid_padded_weight_bytes is the device size of one dense MoE
// tensor: its payload plus the kernel tail slack, rounded to a whole word.
// Q8_0 payloads are repacked into the 36-byte GPU block layout on upload
// (see quant.gpu_layout), so their device size is the repacked size.
@(private)
qwen4_vk_hybrid_padded_weight_bytes :: proc(view: Tensor_View) -> u64 {
	if len(view.data) == 0 {
		return 0
	}
	if view.dtype == .Q8_0 {
		gpu, ok := quant.q8_0_gpu_byte_size(len(view.data))
		if !ok {
			return 0
		}
		return qwen4_vk_hybrid_align_up(u64(gpu)+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, 4)
	}
	return qwen4_vk_hybrid_align_up(u64(len(view.data))+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, 4)
}

@(private)
qwen4_vk_hybrid_q8_router_bytes :: proc(rows, cols: int) -> u64 {
	if cols <= 0 || cols % quant.QK8_0 != 0 || rows <= 0 {
		return 0
	}
	bytes := u64(rows) * u64(cols / quant.QK8_0) * quant.Q8_0_GPU_BLOCK_BYTES
	return qwen4_vk_hybrid_align_up(bytes+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, 4)
}

// qwen4_vk_hybrid_weight_row_bytes is the device row size of one weight
// matrix: the GGUF row size for every dtype except Q8_0, whose device
// rows hold 36-byte blocks instead of 34-byte ones.
@(private)
qwen4_vk_hybrid_weight_row_bytes :: proc(dtype: tensor.DType, cols: int) -> u64 {
	if dtype == .Q8_0 {
		return u64(cols / quant.QK8_0) * quant.Q8_0_GPU_BLOCK_BYTES
	}
	return u64(tensor.dtype_byte_size(dtype, cols))
}

// qwen4_vk_hybrid_gpu_expert_slice_bytes is the device size of one expert
// slice: the encoded size, or its 36-byte-block repack for Q8_0 experts.
@(private)
qwen4_vk_hybrid_gpu_expert_slice_bytes :: proc(exps: Tensor_View) -> int {
	raw := expert_slice_bytes(exps)
	if exps.dtype == .Q8_0 {
		gpu, ok := quant.q8_0_gpu_byte_size(raw)
		if ok {
			return gpu
		}
	}
	return raw
}

@(private)
qwen4_vk_hybrid_router_kernel :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> Qwen4_Vk_Hybrid_Gemv {
	switch {
	case executor.router_mode == .Q8_0_GPU:
		return .Q8_0
	case executor.router_bf16 && executor.router_mode == .F32_GPU:
		return .BF16
	}
	return executor.weights.blocks[layer].ffn_gate_inp.dtype
}

// qwen4_vk_hybrid_bf16_bits rounds an f32 to bfloat16, nearest even; NaN
// stays a quiet NaN.
@(private)
qwen4_vk_hybrid_bf16_bits :: proc(value: f32) -> u16 {
	bits := transmute(u32)value
	if bits&0x7fffffff > 0x7f800000 {
		return u16(bits>>16) | 0x40
	}
	return u16((bits + 0x7fff + ((bits>>16)&1)) >> 16)
}

@(private)
qwen4_vk_hybrid_model_uses_kernel :: proc(weights: ^Qwen4_Weights, kernel: Qwen4_Vk_Hybrid_Gemv) -> bool {
	if weights == nil {
		return false
	}
	check_view :: proc(view: Tensor_View, want: Qwen4_Vk_Hybrid_Gemv) -> bool {
		if view.info == nil {
			return false
		}
		k, ok := qwen4_vk_hybrid_dtype_kernel(view.dtype)
		return ok && k == want
	}
	if check_view(weights.output, kernel) || check_view(weights.output_hc_down, kernel) || check_view(weights.output_hc_up, kernel) {
		return true
	}
	for &block in weights.blocks {
		if kernel != .F32 && check_view(block.ffn_gate_inp, kernel) {
			return true
		}
		views := [?]Tensor_View{
			block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps,
			block.ffn_gate_shexp, block.ffn_up_shexp, block.ffn_down_shexp,
			block.hc_attn_down_inject, block.hc_attn_up, block.hc_ffn_down_inject, block.hc_ffn_up,
			block.attn_qkv_gate, block.ssm_beta_alpha, block.ssm_out,
			block.attn_q, block.attn_k, block.attn_v, block.attn_output,
			block.indexer_q_proj, block.indexer_k_proj, block.ple_key, block.ple_value,
		}
		for view in views {
			if check_view(view, kernel) {
				return true
			}
		}
	}
	return false
}

@(private)
qwen4_vk_hybrid_load_pipelines :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
) -> Qwen4_Vk_Hybrid_Error {
	COMMON :: bit_set[tensor.DType]{.F32, .BF16, .Q8_0, .Q4_K, .Q5_K, .Q6_K, .IQ4_XS}
	for kernel in QWEN4_PROJECTION_DTYPES {
		if kernel not_in COMMON &&
		   !qwen4_vk_hybrid_model_uses_kernel(executor.weights, kernel) {
			continue
		}
		name := qwen4_matrix_shader("gemv", kernel)
		if kernel == .F32 {
			name = "gemv_f32.spv"
		}
		if err := qwen4_vk_hybrid_create_pipeline(
			executor,
			&executor.pipelines.gemv[int(kernel)],
			name,
			3,
			u32(size_of(Qwen4_Vk_Hybrid_Gemv_Params)),
		); err != .None {
			return err
		}
	}
	// K-split variants for the one format the dense dispatch splits (see
	// `qwen4_vk_hybrid_gemv_split_rows`): BF16 at two and six rows per
	// workgroup, loaded when the model uses BF16 or the BF16 router mode
	// can dispatch it. The r1 pipelines stay unloaded (measured slower).
	if qwen4_vk_hybrid_model_uses_kernel(executor.weights, .BF16) || executor.router_bf16 {
		for suffix, rows_index in ([3]string{"_r1", "_r2", ""}) {
			if rows_index == 0 {
				continue
			}
			name := qwen4_matrix_shader("gemv_split", .BF16, suffix)
			if err := qwen4_vk_hybrid_create_pipeline(
				executor,
				&executor.pipelines.gemv_split[int(Qwen4_Vk_Hybrid_Gemv.BF16)][rows_index],
				name,
				3,
				u32(size_of(Qwen4_Vk_Hybrid_Gemv_Split_Params)),
			); err != .None {
				return err
			}
		}
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.route,
		"moe_route_batch.spv" if qwen4_router_on_gpu(executor.router_mode) else "moe_route_single.spv",
		3,
		u32(size_of(Qwen4_Vk_Hybrid_Route_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.combine,
		"moe_combine.spv",
		6,
		u32(size_of(Qwen4_Vk_Hybrid_Combine_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.shared_gate_up_q8,
		"gemv_shared_gate_up_q8_0.spv",
		4,
		u32(size_of(Qwen4_Vk_Hybrid_Gemv_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.swiglu,
		"swiglu.spv",
		3,
		u32(size_of(Qwen4_Vk_Hybrid_SwiGLU_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.moe_gate_up,
		"gemv_expert_iq4_xs_gate_up.spv",
		4,
		u32(size_of(Qwen4_Vk_Hybrid_Batched_Gate_Up_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.moe_gate_up_q4,
		"gemv_expert_q4_k_gate_up.spv",
		4,
		u32(size_of(Qwen4_Vk_Hybrid_Batched_Gate_Up_Params)),
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_pipeline(
		executor,
		&executor.pipelines.moe_down,
		"gemv_expert_q5_k_down.spv",
		4,
		u32(size_of(Qwen4_Vk_Hybrid_Batched_Down_Params)),
	); err != .None {
		return err
	}
	qwen4_vk_hybrid_load_batched_iq_pipelines(executor) or_return
	if executor.hadamard_enabled {
		if err := qwen4_vk_hybrid_create_pipeline(
			executor,
			&executor.pipelines.hadamard,
			vk.HADAMARD_BLOCK_SHADER,
			vk.HADAMARD_BLOCK_BINDINGS,
			u32(size_of(vk.Hadamard_Params)),
			push_descriptors = true,
		); err != .None {
			return err
		}
	}
	if !executor.trunk_enabled {
		return .None
	}
	// The fused trunk shaders (replacing the old per-operation kernels):
	// GDN trunk, batched QSA, batched PLE, HC norm/mix and HC fused
	// post-mix/expand. The decode HC pre-mix adds the fused prep/down/upmix
	// passes per stored weight format; unsupported formats keep the GEMV path.
	trunk_pipelines := []struct {
		pipeline: ^vk.Compute_Pipeline,
		name:     string,
		bindings: int,
		push:     u32,
	}{
		{&executor.pipelines.gdn, "gdn_verify.spv", 10, u32(size_of(Qwen4_Vk_Hybrid_Gdn_Trunk_Params))},
		{&executor.pipelines.gdn_decode, "gdn_decode.spv", 10, u32(size_of(Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params))},
		{&executor.pipelines.qsa, "attn_qsa.spv", 16, u32(size_of(Qwen4_Vk_Hybrid_Qsa_Params))},
		{&executor.pipelines.qsa_prefill, "attn_qsa_prefill.spv", 16, u32(size_of(Qwen4_Vk_Hybrid_Qsa_Params))},
		{&executor.pipelines.qsa_split, "attn_qsa_split.spv", 16, u32(size_of(Qwen4_Vk_Hybrid_Qsa_Params))},
		{&executor.pipelines.qsa_score, "qsa_score.spv", 16, u32(size_of(Qwen4_Vk_Hybrid_Qsa_Params))},
		{&executor.pipelines.qsa_score_prefill, "qsa_score_prefill.spv", 16, u32(size_of(Qwen4_Vk_Hybrid_Qsa_Params))},
		{&executor.pipelines.qsa_select, "qsa_select.spv", 16, u32(size_of(Qwen4_Vk_Hybrid_Qsa_Params))},
		{&executor.pipelines.ple, "ple.spv", 13, u32(size_of(Qwen4_Vk_Hybrid_Ple_Params))},
		{&executor.pipelines.hc, "hc.spv", 9, u32(size_of(Qwen4_Vk_Hybrid_Hc_Params))},
		{&executor.pipelines.hc_norm, "hc_rows.spv", 9, u32(size_of(Qwen4_Vk_Hybrid_Hc_Params))},
		{&executor.pipelines.hc_fused, "hc_fused.spv", 9, u32(size_of(Qwen4_Vk_Hybrid_Hc_Fused_Params))},
		{&executor.pipelines.argmax, "argmax_partial.spv", 2, u32(size_of(Qwen4_Vk_Hybrid_Batch_Argmax_Params))},
	}
	for entry in trunk_pipelines {
		features: []vk.Bento_Feature
		if (entry.pipeline == &executor.pipelines.qsa || entry.pipeline == &executor.pipelines.qsa_prefill || entry.pipeline == &executor.pipelines.qsa_split) && (executor.cache_type_k != .F16 || executor.cache_type_v != .F16) {
			features = {
				{feature = "attn_core::KvSpec", field = "Key", value = lfm3_vk_kv_feature_name(executor.cache_type_k)},
				{feature = "attn_core::KvSpec", field = "Value", value = lfm3_vk_kv_feature_name(executor.cache_type_v)},
			}
		}
		if err := qwen4_vk_hybrid_create_pipeline(executor, entry.pipeline, entry.name, entry.bindings, entry.push, features = features); err != .None {
			return err
		}
	}
	premix := [3]struct {
		kernel: Qwen4_Vk_Hybrid_Gemv,
		down:   string,
		up:     string,
	}{
		{.F32, "hc_premix_down_f32", "hc_premix_up_f32"},
		{.BF16, "hc_premix_down_bf16", "hc_premix_up_bf16"},
		{.Q8_0, "hc_premix_down_q8_0", "hc_premix_up_q8_0"},
	}
	for entry in premix {
		if err := qwen4_vk_hybrid_create_pipeline(
			executor, &executor.pipelines.hc_premix_down[entry.kernel],
			fmt.tprintf("%s.spv", entry.down),
			6, u32(size_of(Qwen4_Vk_Hybrid_Hc_Premix_Down_Params)),
		); err != .None {
			return err
		}
		if err := qwen4_vk_hybrid_create_pipeline(
			executor, &executor.pipelines.hc_premix_up[entry.kernel],
			fmt.tprintf("%s.spv", entry.up),
			7, u32(size_of(Qwen4_Vk_Hybrid_Hc_Premix_Up_Params)),
		); err != .None {
			return err
		}
		for m in 2 ..= 4 {
			if err := qwen4_vk_hybrid_create_pipeline(
				executor, &executor.pipelines.hc_premix_down_m[m-2][entry.kernel],
				fmt.tprintf("%s_m%d.spv", entry.down, m),
				6, u32(size_of(Qwen4_Vk_Hybrid_Hc_Premix_Down_Params)),
			); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_create_pipeline(
				executor, &executor.pipelines.hc_premix_up_m[m-2][entry.kernel],
				fmt.tprintf("%s_m%d.spv", entry.up, m),
				7, u32(size_of(Qwen4_Vk_Hybrid_Hc_Premix_Up_Params)),
			); err != .None {
				return err
			}
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_load_batched_iq_pipelines :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	if executor.residency.total_slabs <= 0 {
		return .None
	}
	cfg := &executor.weights.cfg
	for &block in executor.weights.blocks[:cfg.trunk_block_count] {
		gate_dtype, up_dtype, down_dtype := block.ffn_gate_exps.dtype, block.ffn_up_exps.dtype, block.ffn_down_exps.dtype
		if qwen4_vk_hybrid_batched_format(gate_dtype, up_dtype, down_dtype, cfg.embedding_length, cfg.expert_ff_len) != .IQ {
			continue
		}
		gate_kernel, _ := qwen4_vk_hybrid_dtype_kernel(gate_dtype)
		down_kernel, _ := qwen4_vk_hybrid_dtype_kernel(down_dtype)
		gate := &executor.pipelines.moe_iq_gate_up[gate_kernel]
		down := &executor.pipelines.moe_iq_down[down_kernel]
		last_result := executor.ctx.last_result
		last_vk_error := executor.last_vk_error
		if gate.pipeline == 0 {
			gate_shader := qwen4_matrix_shader("gemv_expert", gate_dtype, "_gate_up")
			_ = qwen4_vk_hybrid_create_pipeline(executor, gate, gate_shader, 4, u32(size_of(Qwen4_Vk_Hybrid_Batched_Gate_Up_Params)))
		}
		if down.pipeline == 0 {
			down_shader := qwen4_matrix_shader("gemv_expert", down_dtype, "_down")
			_ = qwen4_vk_hybrid_create_pipeline(executor, down, down_shader, 4, u32(size_of(Qwen4_Vk_Hybrid_Batched_Down_Params)))
		}
		executor.ctx.last_result = last_result
		executor.last_vk_error = last_vk_error
	}
	return .None
}

@(private)
qwen4_vk_hybrid_create_pipeline :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Compute_Pipeline,
	shader_name: string,
	bindings: int,
	push_size: u32,
	push_descriptors: bool = false,
	features: []vk.Bento_Feature = nil,
) -> Qwen4_Vk_Hybrid_Error {
	return qwen4_vk_hybrid_create_pipeline_spec_m(executor, dst, shader_name, bindings, push_size, 0, push_descriptors, features)
}

@(private)
qwen4_vk_hybrid_create_pipeline_spec_m :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Compute_Pipeline,
	shader_name: string,
	bindings: int,
	push_size: u32,
	specialized_m: u32,
	push_descriptors: bool = false,
	features: []vk.Bento_Feature = nil,
) -> Qwen4_Vk_Hybrid_Error {
	shader, shader_err := vk.load_shader(shader_name, executor.allocator, &executor.ctx, features)
	if shader_err != .None {
		executor.last_vk_error = shader_err
		return .Vulkan
	}
	defer vk.destroy_shader(&shader, executor.allocator)
	shader.specialized_m = specialized_m
	pipeline, pipeline_err := vk.create_compute_pipeline(&executor.ctx, shader, bindings, push_size, push_descriptors)
	if pipeline_err != .None {
		executor.last_vk_error = pipeline_err
		return .Vulkan
	}
	dst^ = pipeline
	return .None
}

@(private)
qwen4_vk_hybrid_allocate_buffers :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	loc := #caller_location,
) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Compute)
	weights := executor.weights
	cfg := &weights.cfg
	layers, layers_err := make([]Qwen4_Vk_Hybrid_Layer, cfg.trunk_block_count, executor.allocator, loc)
	if layers_err != nil {
		return .Out_Of_Memory
	}
	executor.layers = layers
	for &layer in executor.layers {
		layer.shared_ff_len = cfg.shared_ff_len
	}

	selected_ids, ids_err := make([]u32, cfg.expert_used_count, executor.allocator, loc)
	if ids_err != nil {
		return .Out_Of_Memory
	}
	executor.selected_ids_host = selected_ids
	selected_weights, selected_err := make([]f32, cfg.expert_used_count, executor.allocator, loc)
	if selected_err != nil {
		return .Out_Of_Memory
	}
	executor.selected_weights_host = selected_weights
	router_ids, router_ids_err := make([]i32, cfg.expert_used_count, executor.allocator, loc)
	if router_ids_err != nil {
		return .Out_Of_Memory
	}
	executor.router_ids_host = router_ids
	router_logits, router_logits_err := make([]f32, cfg.expert_count, executor.allocator, loc)
	if router_logits_err != nil {
		return .Out_Of_Memory
	}
	executor.router_logits_host = router_logits
	cpu_refs, refs_err := make([]Qwen4_Moe_Cpu_Expert_Ref, cfg.expert_used_count, executor.allocator, loc)
	if refs_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_refs = cpu_refs
	gpu_weights, gpu_err := make([]f32, cfg.expert_used_count, executor.allocator, loc)
	if gpu_err != nil {
		return .Out_Of_Memory
	}
	executor.gpu_weights_host = gpu_weights
	gpu_slots, slots_err := make([]int, cfg.expert_used_count, executor.allocator, loc)
	if slots_err != nil {
		return .Out_Of_Memory
	}
	executor.gpu_slots_host = gpu_slots
	route_check_ids, check_ids_err := make([]int, cfg.expert_used_count, executor.allocator, loc)
	if check_ids_err != nil {
		return .Out_Of_Memory
	}
	executor.route_check_ids = route_check_ids
	route_check_weights, check_weights_err := make([]f32, cfg.expert_used_count, executor.allocator, loc)
	if check_weights_err != nil {
		return .Out_Of_Memory
	}
	executor.route_check_weights = route_check_weights
	cpu_partial, partial_err := make([]f32, cfg.embedding_length, executor.allocator, loc)
	if partial_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_partial_host = cpu_partial
	accesses, accesses_err := make([]Residency_Access, cfg.expert_used_count, executor.allocator, loc)
	if accesses_err != nil {
		return .Out_Of_Memory
	}
	executor.accesses = accesses
	slab_indices, slab_indices_err := make([]int, cfg.expert_used_count, executor.allocator, loc)
	if slab_indices_err != nil {
		return .Out_Of_Memory
	}
	executor.slab_indices = slab_indices

	executor.ff_capacity = max(cfg.expert_ff_len, cfg.shared_ff_len)
	executor.batch_slots = 1
	executor.slot_stride = qwen4_vk_hybrid_slot_stride(cfg)
	if cfg.expert_used_count > 1 {
		executor.batch_slots = min(cfg.expert_used_count, QWEN4_VK_HYBRID_BATCH_SLOTS)
	}
	activation_floats := max(executor.ff_capacity, executor.slot_stride*(executor.batch_slots-1)+cfg.expert_ff_len)
	cpu_gate, gate_err := make([]f32, executor.ff_capacity, executor.allocator, loc)
	if gate_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_gate = cpu_gate
	cpu_up, up_err := make([]f32, executor.ff_capacity, executor.allocator, loc)
	if up_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_up = cpu_up
	cpu_swiglu, swiglu_err := make([]f32, executor.ff_capacity, executor.allocator, loc)
	if swiglu_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_swiglu = cpu_swiglu
	cpu_down, down_err := make([]f32, cfg.embedding_length, executor.allocator, loc)
	if down_err != nil {
		return .Out_Of_Memory
	}
	executor.cpu_down = cpu_down

	if err := qwen4_vk_hybrid_create_buffer(
		executor, &executor.transfer_staging,
		max(u64(executor.transfer_capacity), QWEN4_VK_HYBRID_UPLOAD_RING_SLOTS*executor.slab_stride),
		.Staging, {.TRANSFER_SRC},
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.input, u64(cfg.embedding_length*size_of(f32)), .Device_Mapped); err != .None {
		return err
	}
	if executor.hadamard_enabled {
		if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.moe_input, u64(cfg.embedding_length*size_of(f32)), .Device_Local); err != .None {
			return err
		}
		if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.hadamard_dummy_signs, u64(size_of(f32)), .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST}); err != .None {
			return err
		}
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.router_logits, u64(cfg.expert_count*size_of(f32)), .Device_Local); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.selected_ids, u64(cfg.expert_used_count*size_of(u32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.selected_weights, u64(cfg.expert_used_count*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.expert_gate, u64(activation_floats*size_of(f32)), .Device_Local); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.expert_up, u64(activation_floats*size_of(f32)), .Device_Local); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.expert_swiglu, u64(activation_floats*size_of(f32)), .Device_Local); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(
		executor,
		&executor.buffers.expert_outputs,
		u64(cfg.expert_used_count*cfg.embedding_length*size_of(f32)),
		.Device_Local,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.gpu_weights, u64((cfg.expert_used_count+2)*size_of(f32)), .Device_Mapped); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.shared_out, u64(cfg.embedding_length*size_of(f32)), .Device_Mapped); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.shared_gate, u64(size_of(f32)), .Device_Mapped); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.cpu_partial, u64(cfg.embedding_length*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.buffers.output, u64(cfg.embedding_length*size_of(f32)), .Host_Visible); err != .None {
		return err
	}
	// The batched routed path: one SwiGLU row per routed slot, the expert
	// table it addresses them through, and the host plan scratch.
	verify_slots := cfg.expert_used_count*QWEN4_VK_HYBRID_BATCH_MAX_VERIFY
	batched_slots := verify_slots
	if executor.trunk_enabled && qwen4_vk_hybrid_iq_batch_supported(executor) {
		batched_slots = cfg.expert_used_count*qwen4_vk_hybrid_resident_chunk(executor)
	}
	if err := qwen4_vk_hybrid_create_buffer(
		executor,
		&executor.buffers.batched_swiglu,
		u64(batched_slots*executor.slot_stride*size_of(f32)),
		.Device_Local,
	); err != .None {
		return err
	}
	slabs_per_chunk := qwen4_vk_hybrid_slabs_per_chunk(executor)
	chunk_count := max(1, (executor.residency.total_slabs+slabs_per_chunk-1)/slabs_per_chunk)
	if executor.residency.pool_chunks > 0 {
		chunk_count = executor.residency.pool_chunks
	}
	manager := &executor.residency
	if err := qwen4_vk_hybrid_create_buffer(
		executor,
		&executor.buffers.batched_table,
		u64(max(chunk_count*verify_slots, batched_slots)*size_of(Qwen4_Vk_Hybrid_Batched_Entry)),
		.Device_Mapped,
	); err != .None {
		return err
	}
	batched_entries, entries_err := make([]Qwen4_Vk_Hybrid_Batched_Entry, batched_slots, executor.allocator, loc)
	if entries_err != nil {
		return .Out_Of_Memory
	}
	executor.batched_entries = batched_entries
	batched_groups, groups_err := make([]Qwen4_Vk_Hybrid_Batched_Group, batched_slots, executor.allocator, loc)
	if groups_err != nil {
		return .Out_Of_Memory
	}
	executor.batched_groups = batched_groups

	total_slabs := executor.residency.total_capacity
	if total_slabs <= 0 {
		return qwen4_vk_hybrid_allocate_trunk_buffers(executor, loc)
	}
	slabs, slabs_err := make([]Qwen4_Vk_Hybrid_Slab, total_slabs, executor.allocator, loc)
	if slabs_err != nil {
		return .Out_Of_Memory
	}
	executor.slabs = slabs
	pool, pool_err := make([]vk.Buffer, chunk_count, executor.allocator, loc)
	if pool_err != nil {
		return .Out_Of_Memory
	}
	executor.slab_pool = pool
	batched_sets, sets_err := make([]Qwen4_Vk_Hybrid_Batched_Sets, chunk_count, executor.allocator, loc)
	if sets_err != nil {
		return .Out_Of_Memory
	}
	executor.batched_sets = batched_sets
	if len(executor.residency.offline) > 0 {
		sparse, sparse_err := make([]vk.Sparse_Buffer, chunk_count, executor.allocator, loc)
		if sparse_err != nil {
			return .Out_Of_Memory
		}
		executor.sparse_slabs = sparse
	}
	if len(manager.pools) > 0 {
		chunk := 0
		for pool in manager.pools {
			for local_chunk in 0 ..< pool.chunks {
				start := local_chunk*slabs_per_chunk
				count := min(slabs_per_chunk, pool.capacity-start)
				if count <= 0 {
					break
				}
				size := pool.stride*u64(count)
				if len(executor.sparse_slabs) > 0 {
					vk.mem_use(.Expert_Slabs)
					sparse, err := vk.create_sparse_buffer(
						&executor.ctx, size, executor.allocator, executor.vram_follow.block_bytes,
					)
					if err != .None {
						return qwen4_vk_hybrid_vk_failure(executor, err)
					}
					executor.sparse_slabs[chunk] = sparse
					executor.slab_pool[chunk] = sparse.buffer
					executor.slab_pool[chunk].size = size
				} else if err := qwen4_vk_hybrid_create_buffer(
					executor, &executor.slab_pool[chunk], size, .Device_Local,
				); err != .None {
					return err
				}
				base := pool.first+start
				for &slab, offset in executor.slabs[base:][:count] {
					slab.chunk = chunk
					slab.offset = u64(offset)*pool.stride
				}
				chunk += 1
			}
		}
	} else {
		first := 0
		for chunk in 0 ..< chunk_count {
			class := qwen4_slab_pool(executor, first)
			count := min(slabs_per_chunk, class.first+class.count-first)
			size := class.stride*u64(count)
			if len(executor.sparse_slabs) > 0 {
				vk.mem_use(.Expert_Slabs)
				sparse, err := vk.create_sparse_buffer(
					&executor.ctx, size, executor.allocator, executor.vram_follow.block_bytes,
				)
				if err != .None {
					return qwen4_vk_hybrid_vk_failure(executor, err)
				}
				executor.sparse_slabs[chunk] = sparse
				executor.slab_pool[chunk] = sparse.buffer
				executor.slab_pool[chunk].size = size
			} else if err := qwen4_vk_hybrid_create_buffer(
				executor, &executor.slab_pool[chunk], size, .Device_Local,
			); err != .None {
				return err
			}
			for &slab, index in executor.slabs[first:][:count] {
				slab.chunk = chunk
				slab.offset = u64(index)*class.stride
			}
			first += count
		}
	}
	if len(executor.sparse_slabs) > 0 {
		qwen4_vram_fit(executor) or_return
	}
	return qwen4_vk_hybrid_allocate_trunk_buffers(executor, loc)
}

@(private)
qwen4_vk_hybrid_upload_dense_weights :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.weights_upload")
	vk.mem_use(.Weights)
	cfg := &executor.weights.cfg
	for &block, index in executor.weights.blocks {
		layer_data := &executor.layers[index]
		layer_data.shared_gpu = executor.weights.is_fitq || qwen4_vk_hybrid_shared_supported(
			block.ffn_gate_shexp,
			block.ffn_up_shexp,
			block.ffn_down_shexp,
			cfg.embedding_length,
			cfg.shared_ff_len,
		)
		if layer_data.shared_gpu {
			layer_data.gate_kernel, _ = qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_shexp.dtype)
			layer_data.up_kernel, _ = qwen4_vk_hybrid_dtype_kernel(block.ffn_up_shexp.dtype)
			layer_data.down_kernel, _ = qwen4_vk_hybrid_dtype_kernel(block.ffn_down_shexp.dtype)
			layer_data.shared_fused_q8 = block.ffn_gate_shexp.dtype == .Q8_0 && block.ffn_up_shexp.dtype == .Q8_0 &&
				executor.pipelines.shared_gate_up_q8.pipeline != 0
		}
		views := [QWEN4_VK_HYBRID_DENSE_COUNT]Tensor_View{
			block.ffn_gate_inp,
			block.ffn_gate_shexp,
			block.ffn_up_shexp,
			block.ffn_down_shexp,
			block.ffn_gate_inp_shexp,
		}
		for view, weight_index in views {
			data := view.data
			padded := qwen4_vk_hybrid_padded_weight_bytes(view)
			router: Qwen4_Router_Cpu_Quantized
			defer qwen4_router_cpu_quantized_destroy(&router)
			router_bf16_bytes: []u16
			defer delete(router_bf16_bytes, executor.allocator)
			if weight_index == int(Qwen4_Vk_Hybrid_Dense.Router) {
				if !qwen4_router_on_gpu(executor.router_mode) {
					continue
				}
				if executor.router_bf16 && executor.router_mode == .F32_GPU {
					gate := slice.reinterpret([]f32, view.data)
					packed, packed_err := make([]u16, len(gate), executor.allocator)
					if packed_err != nil {
						return .Out_Of_Memory
					}
					for value, element in gate {
						packed[element] = qwen4_vk_hybrid_bf16_bits(value)
					}
					router_bf16_bytes = packed
					data = mem.slice_to_bytes(packed)
					padded = qwen4_vk_hybrid_align_up(u64(len(data))+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, 4)
				} else if executor.router_mode == .Q8_0_GPU {
					gate := slice.reinterpret([]f32, view.data)
					quantized, quantized_err := qwen4_router_cpu_quantized_init(gate, view.cols, view.rows, executor.allocator)
					if quantized_err == .Invalid_Argument {
						return .Unsupported_Weights
					}
					if quantized_err != nil {
						return .Out_Of_Memory
					}
					router = quantized
					data = mem.slice_to_bytes(router.blocks)
					padded = qwen4_vk_hybrid_q8_router_bytes(view.rows, view.cols)
				}
			} else if !layer_data.shared_gpu || (executor.weights.is_fitq && len(data) == 0) {
				continue // The FITQ projections are not in these views.
			}
			if padded == 0 || padded > u64(executor.transfer_capacity) {
				return .Unsupported_Weights
			}
			if err := qwen4_vk_hybrid_create_buffer(
				executor,
				&layer_data.weights[weight_index],
				padded,
				.Device_Local,
				{.STORAGE_BUFFER, .TRANSFER_DST},
			); err != .None {
				return err
			}
			// Q8_0 uploads enter the device in the 36-byte GPU block layout:
			// repack the raw 34-byte payload (GGUF shared/router weights or
			// the host-quantized router table) into a staging copy first.
			repacked: []u8
			q8_upload := view.dtype == .Q8_0 ||
				(weight_index == int(Qwen4_Vk_Hybrid_Dense.Router) && executor.router_mode == .Q8_0_GPU)
			if q8_upload {
				gpu, gpu_ok := quant.q8_0_gpu_byte_size(len(data))
				if !gpu_ok || u64(gpu) > padded {
					return .Unsupported_Weights
				}
				repacked_err: mem.Allocator_Error
				repacked, repacked_err = make([]u8, gpu, executor.allocator)
				if repacked_err != nil {
					return .Out_Of_Memory
				}
				if !quant.repack_q8_0_for_gpu_into(repacked, data) {
					delete(repacked, executor.allocator)
					return .Unsupported_Weights
				}
				data = repacked
			}
			transfer_err := qwen4_vk_hybrid_transfer_dense(executor, &layer_data.weights[weight_index], data, padded)
			if len(repacked) > 0 {
				delete(repacked, executor.allocator)
			}
			if transfer_err != .None {
				return transfer_err
			}
			// Reclaim host pages once resident in VRAM; file-backed shard pages
			// re-fault cleanly if CPU routing or verification reads them later.
			qwen4_vk_hybrid_dontneed(executor, view.data)
		}
	}
	if executor.hadamard_enabled {
		return qwen4_vk_hybrid_upload_hadamard_signs(executor)
	}
	return .None
}

@(private)
qwen4_vk_hybrid_upload_hadamard_signs :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.weights_upload")
	vk.mem_use(.Weights)
	h := &executor.weights.cfg.hadamard
	zero := [1]f32{1.0}
	if err := qwen4_vk_hybrid_upload_chunked(executor, &executor.buffers.hadamard_dummy_signs, 0, mem.slice_to_bytes(zero[:]), u64(size_of(f32))); err != .None {
		return err
	}
	if h.sign_mode == .Identity || len(h.signs) == 0 {
		return .None
	}
	bufs, bufs_err := make([]Qwen4_Vk_Hadamard_Sign_Buf, len(h.signs), executor.allocator)
	if bufs_err != nil {
		return .Out_Of_Memory
	}
	executor.hadamard_signs = bufs
	for entry, idx in h.signs {
		byte_len := u64(len(entry.values)) * size_of(f32)
		if byte_len == 0 {
			return .Invalid_Argument
		}
		bufs[idx].width = entry.width
		qwen4_vk_hybrid_create_buffer(executor, &bufs[idx].buffer, byte_len, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST}) or_return
		qwen4_vk_hybrid_upload_chunked(executor, &bufs[idx].buffer, 0, mem.slice_to_bytes(entry.values), byte_len) or_return
	}
	return .None
}

@(private)
qwen4_vk_hybrid_hadamard_sign_buffer :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, width: int) -> ^vk.Buffer {
	h := &executor.weights.cfg.hadamard
	if h.sign_mode == .Identity {
		return &executor.buffers.hadamard_dummy_signs
	}
	for &entry in executor.hadamard_signs {
		if entry.width == width {
			return &entry.buffer
		}
	}
	return nil
}

@(private)
qwen4_vk_hybrid_dispatch_hadamard :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	src, dst: ^vk.Buffer,
	src_offset, dst_offset: u64,
	rows, width: int,
	fallback_set: vulkan.DescriptorSet = 0,
) -> Qwen4_Vk_Hybrid_Error {
	if rows <= 0 || width <= 0 || !executor.hadamard_enabled {
		return .None
	}
	h := &executor.weights.cfg.hadamard
	if h.block_size <= 0 || h.block_size > 512 || width % h.block_size != 0 {
		return .Unsupported_Weights
	}
	signs := qwen4_vk_hybrid_hadamard_sign_buffer(executor, width)
	if signs == nil {
		return .Unsupported_Weights
	}
	byte_len := u64(rows * width) * size_of(f32)
	if src_offset + byte_len > src.size || dst_offset + byte_len > dst.size {
		return .Invalid_Argument
	}
	pipeline := &executor.pipelines.hadamard
	vk.cmd_bind_pipeline(command, pipeline)
	if pipeline.push_descriptors {
		ranges := [3]vk.Buffer_Range{
			{buffer = src, offset = src_offset, size = byte_len},
			{buffer = dst, offset = dst_offset, size = byte_len},
			{buffer = signs},
		}
		if err := vk.cmd_push_descriptor_ranges(command, pipeline, ranges[:]); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	} else {
		if fallback_set == 0 {
			return .Unsupported_Device
		}
		qwen4_vk_hybrid_bind_set(command, pipeline, fallback_set)
	}
	params := vk.Hadamard_Params{
		rows       = u32(rows),
		width      = u32(width),
		block_size = u32(h.block_size),
		sign_mode  = qwen4_hadamard_sign_mode_u32(h),
	}
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32(width / h.block_size), u32(rows), 1)
	return .None
}

// qwen4_vk_hybrid_upload_chunked copies `total` bytes from `src` (zero-filled
// past `len(src)`) into `dst` at `dst_offset`, through the shared staging
// buffer in transfer-capacity chunks. It is the one upload path for tensors
// larger than the staging buffer (the LM head alone is ~418 MiB).
@(private)
qwen4_vk_hybrid_upload_chunked :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	dst_offset: u64,
	src: []u8,
	total: u64,
) -> Qwen4_Vk_Hybrid_Error {
	if executor.transfer_capacity <= 0 || total == 0 || dst_offset+total > dst.size {
		return .Invalid_Argument
	}
	staging := executor.transfer_staging.mapped
	for offset: u64 = 0; offset < total; {
		chunk := min(u64(executor.transfer_capacity), total-offset)
		if offset < u64(len(src)) {
			count := min(chunk, u64(len(src))-offset)
			mem.copy(staging, raw_data(src[int(offset):]), int(count))
			if count < chunk {
				mem.set(rawptr(uintptr(staging)+uintptr(count)), 0, int(chunk-count))
			}
		} else {
			mem.set(staging, 0, int(chunk))
		}
		if err := vk.copy_buffer(&executor.ctx, dst, &executor.transfer_staging, chunk, dst_offset+offset, 0); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		offset += chunk
	}
	return .None
}

// qwen4_vk_hybrid_upload_scaled_f32 uploads an F32 view multiplied by `scale`
// (zero-padded to the same padded size the plain upload uses). It builds the
// `1/streams`-scaled HC norm copies: scaling the norm row scales every GEMV
// that reads the normed activation, which is how the HC pre-mix folds its
// `1/streams` factor into the down projection without an elementwise pass.
@(private)
qwen4_vk_hybrid_upload_scaled_f32 :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	view: Tensor_View,
	scale: f32,
) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.weights_upload")
	values := qwen4_f32_tensor(view)
	capacity := executor.transfer_capacity/size_of(f32)
	if capacity <= 0 {
		return .Invalid_Argument
	}
	staging := slice.reinterpret([]f32, slice.from_ptr((^u8)(executor.transfer_staging.mapped), executor.transfer_capacity))
	for offset := 0; offset < len(values); {
		count := min(capacity, len(values)-offset)
		for index in 0 ..< count {
			staging[index] = values[offset+index]*scale
		}
		if err := vk.copy_buffer(&executor.ctx, dst, &executor.transfer_staging, u64(count)*size_of(f32), u64(offset)*size_of(f32), 0); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		offset += count
	}
	padded := qwen4_vk_hybrid_padded_weight_bytes(view)
	if padded > u64(len(values)*size_of(f32)) {
		if err := qwen4_vk_hybrid_upload_chunked(executor, dst, u64(len(values)*size_of(f32)), nil, padded-u64(len(values)*size_of(f32))); err != .None {
			return err
		}
	}
	return .None
}

// qwen4_vk_hybrid_upload_trunk_tensor uploads one padded trunk weight to its
// device buffer and hands the host pages back afterwards. Q8_0 weights are
// repacked block by block through the staging buffer into the 36-byte GPU
// layout, so no full-size host copy is needed.
@(private)
qwen4_vk_hybrid_upload_trunk_tensor :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	view: Tensor_View,
) -> Qwen4_Vk_Hybrid_Error {
	padded := qwen4_vk_hybrid_padded_weight_bytes(view)
	if padded == 0 {
		return .Unsupported_Weights
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, dst, padded, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST}); err != .None {
		return err
	}
	if view.dtype == .Q8_0 {
		return qwen4_vk_hybrid_upload_q8_trunk(executor, dst, view, padded)
	}
	return qwen4_vk_hybrid_upload_chunked(executor, dst, 0, view.data, padded)
}

// qwen4_vk_hybrid_upload_q8_trunk streams one Q8_0 tensor into `dst` in the
// GPU layout, repacking whole blocks through the staging buffer, then
// zero-fills the tail slack.
@(private)
qwen4_vk_hybrid_upload_q8_trunk :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	view: Tensor_View,
	padded: u64,
) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.weights_upload")
	gpu, ok := quant.q8_0_gpu_byte_size(len(view.data))
	if !ok || u64(gpu) > padded || executor.transfer_capacity < quant.Q8_0_GPU_BLOCK_BYTES {
		return .Unsupported_Weights
	}
	blocks := len(view.data) / size_of(quant.Block_Q8_0)
	per_chunk := executor.transfer_capacity / quant.Q8_0_GPU_BLOCK_BYTES
	staging := slice.from_ptr((^u8)(executor.transfer_staging.mapped), executor.transfer_capacity)
	raw_stride := size_of(quant.Block_Q8_0)
	for first := 0; first < blocks; first += per_chunk {
		count := min(per_chunk, blocks - first)
		src := view.data[first * raw_stride:(first + count) * raw_stride]
		if !quant.repack_q8_0_for_gpu_into(staging[:count * quant.Q8_0_GPU_BLOCK_BYTES], src) {
			return .Unsupported_Weights
		}
		if err := vk.copy_buffer(&executor.ctx, dst, &executor.transfer_staging, u64(count * quant.Q8_0_GPU_BLOCK_BYTES), u64(first * quant.Q8_0_GPU_BLOCK_BYTES), 0); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	if u64(gpu) < padded {
		if err := qwen4_vk_hybrid_upload_chunked(executor, dst, u64(gpu), nil, padded - u64(gpu)); err != .None {
			return err
		}
	}
	return .None
}

// qwen4_vk_hybrid_dontneed hands a tensor's page-aligned host range in its
// owning shard's `mmap` back to the kernel. The mapping is file-backed
// `MAP_PRIVATE`, so a later access re-faults the exact file contents; synthetic
// fixtures (no file) and any range outside every mapped shard are left
// untouched.
@(private)
qwen4_vk_hybrid_dontneed :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, data: []u8) {
	when ODIN_OS == .Linux {
		if executor == nil || executor.weights == nil || len(data) == 0 {
			return
		}
		file := executor.weights.file
		if gguf.shard_for_range(file, data) < 0 {
			return
		}
		start := uintptr(raw_data(data))
		end := start+uintptr(len(data))
		page := uintptr(4096)
		aligned_start := start & ~(page-1)
		aligned_end := (end+page-1) & ~(page-1)
		if aligned_end <= aligned_start {
			return
		}
		// MADV_DONTNEED via the raw syscall: glibc's posix_madvise() is only
		// advisory here and the kernel ignores it, so pages would stay resident.
		MADV_DONTNEED :: 4
		linux.syscall(linux.SYS_madvise, aligned_start, aligned_end-aligned_start, MADV_DONTNEED)
		executor.host_reclaimed_bytes += u64(aligned_end-aligned_start)
	}
}

// qwen4_vk_hybrid_upload_and_reclaim uploads one padded trunk tensor and
// immediately hands its host pages back with MADV_DONTNEED.
@(private)
qwen4_vk_hybrid_upload_and_reclaim :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	view: Tensor_View,
) -> Qwen4_Vk_Hybrid_Error {
	if err := qwen4_vk_hybrid_upload_trunk_tensor(executor, dst, view); err != .None {
		return err
	}
	qwen4_vk_hybrid_dontneed(executor, view.data)
	return .None
}

// qwen4_vk_hybrid_upload_trunk_weights uploads every dense trunk tensor, the
// output HC mixer and `output.weight` into DEVICE_LOCAL buffers, then
// reclaims the corresponding host pages. Scaled HC norm copies are uploaded
// from the same source view before its pages are handed back.
@(private)
qwen4_vk_hybrid_upload_trunk_weights :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.weights_upload")
	vk.mem_use(.Weights)
	cfg := &executor.weights.cfg
	streams := cfg.hc_count
	for &block, index in executor.weights.blocks {
		layer_data := &executor.layers[index]
		weight := &layer_data.trunk_weights
		hc_attn_down_view := block.hc_attn_inject if executor.weights.is_fitq else block.hc_attn_down_inject
		hc_ffn_down_view := block.hc_ffn_inject if executor.weights.is_fitq else block.hc_ffn_down_inject
		if err := qwen4_vk_hybrid_upload_and_reclaim(executor, &weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down)], hc_attn_down_view); err != .None {
			return err
		}
		if !executor.weights.is_fitq {
			if err := qwen4_vk_hybrid_upload_and_reclaim(executor, &weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Up)], block.hc_attn_up); err != .None {
				return err
			}
		}
		if err := qwen4_vk_hybrid_upload_and_reclaim(executor, &weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down)], hc_ffn_down_view); err != .None {
			return err
		}
		if !executor.weights.is_fitq {
			if err := qwen4_vk_hybrid_upload_and_reclaim(executor, &weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Up)], block.hc_ffn_up); err != .None {
				return err
			}
		}
		norm_pairs: [2]struct {
			buffer: ^vk.Buffer,
			scaled: ^vk.Buffer,
			view:   Tensor_View,
		} = {
			{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Norm)], &weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Norm_Scaled)], block.hc_attn_norm},
			{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Norm)], &weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Norm_Scaled)], block.hc_ffn_norm},
		}
		for pair in norm_pairs {
			padded := qwen4_vk_hybrid_padded_weight_bytes(pair.view)
			if err := qwen4_vk_hybrid_create_buffer(executor, pair.buffer, padded, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST}); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_upload_chunked(executor, pair.buffer, 0, pair.view.data, padded); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_create_buffer(executor, pair.scaled, padded, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST}); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_upload_scaled_f32(executor, pair.scaled, pair.view, 1.0/f32(streams)); err != .None {
				return err
			}
			qwen4_vk_hybrid_dontneed(executor, pair.view.data)
		}
		switch block.kind {
		case .Recurrent:
			gdn_views: [7]struct {
				buffer: ^vk.Buffer,
				view:   Tensor_View,
			} = {
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Qkv_Gate)], block.attn_qkv_gate},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Beta_Alpha)], block.ssm_beta_alpha},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Out)], block.ssm_out},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Conv_Weight)], block.ssm_conv1d},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_A)], block.ssm_a},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Dt_Bias)], block.ssm_dt_bias},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Norm)], block.ssm_norm},
			}
			for entry in gdn_views {
				if executor.weights.is_fitq && len(entry.view.data) == 0 {
					continue
				}
				if err := qwen4_vk_hybrid_upload_and_reclaim(executor, entry.buffer, entry.view); err != .None {
					return err
				}
			}
		case .Full_Attention, .Mtp:
			qsa_views: [10]struct {
				buffer: ^vk.Buffer,
				view:   Tensor_View,
			} = {
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Q)], block.attn_q},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_K)], block.attn_k},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_V)], block.attn_v},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Output)], block.attn_output},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_Q)], block.indexer_q_proj},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_K)], block.indexer_k_proj},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Q_Norm)], block.attn_q_norm},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_K_Norm)], block.attn_k_norm},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Iq_Norm)], block.indexer_q_norm},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Ik_Norm)], block.indexer_k_norm},
			}
			for entry in qsa_views {
				if executor.weights.is_fitq && len(entry.view.data) == 0 {
					continue
				}
				if err := qwen4_vk_hybrid_upload_and_reclaim(executor, entry.buffer, entry.view); err != .None {
					return err
				}
			}
		}
		if block.has_ple {
			ple_views: [5]struct {
				buffer: ^vk.Buffer,
				view:   Tensor_View,
			} = {
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Key)], block.ple_key},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Value)], block.ple_value},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Norm_Key)], block.ple_norm_key},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Norm_Query)], block.ple_norm_query},
				{&weight[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Norm_Conv)], block.ple_norm_conv},
			}
			for entry in ple_views {
				if executor.weights.is_fitq && len(entry.view.data) == 0 {
					continue
				}
				if err := qwen4_vk_hybrid_upload_and_reclaim(executor, entry.buffer, entry.view); err != .None {
					return err
				}
			}
		}
		// Remember each projection's GEMV kernel; the descriptor pass and the
		// record pass both dispatch through these.
		kernels: [15]struct {
			target: ^Qwen4_Vk_Hybrid_Gemv,
			view:   Tensor_View,
		} = {
			{&layer_data.hc_attn_down_kernel, hc_attn_down_view},
			{&layer_data.hc_attn_up_kernel, block.hc_attn_up},
			{&layer_data.hc_ffn_down_kernel, hc_ffn_down_view},
			{&layer_data.hc_ffn_up_kernel, block.hc_ffn_up},
			{&layer_data.gdn_qkv_kernel, block.attn_qkv_gate},
			{&layer_data.gdn_beta_kernel, block.ssm_beta_alpha},
			{&layer_data.gdn_out_kernel, block.ssm_out},
			{&layer_data.qsa_q_kernel, block.attn_q},
			{&layer_data.qsa_k_kernel, block.attn_k},
			{&layer_data.qsa_v_kernel, block.attn_v},
			{&layer_data.qsa_out_kernel, block.attn_output},
			{&layer_data.qsa_idx_q_kernel, block.indexer_q_proj},
			{&layer_data.qsa_idx_k_kernel, block.indexer_k_proj},
			{&layer_data.ple_key_kernel, block.ple_key},
			{&layer_data.ple_val_kernel, block.ple_value},
		}
		for entry in kernels {
			if len(entry.view.data) == 0 {
				continue
			}
			kernel, supported := qwen4_vk_hybrid_dtype_kernel(entry.view.dtype)
			if !supported {
				return .Unsupported_Weights
			}
			entry.target^ = kernel
		}
	}
	if !executor.weights.is_fitq {
		if err := qwen4_vk_hybrid_upload_and_reclaim(executor, &executor.output_weight, executor.weights.output); err != .None {
			return err
		}
	}
	if err := qwen4_vk_hybrid_upload_and_reclaim(executor, &executor.head_down, executor.weights.output_hc_down); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_upload_and_reclaim(executor, &executor.head_up, executor.weights.output_hc_up); err != .None {
		return err
	}
	head_view := executor.weights.output_hc_norm
	head_padded := qwen4_vk_hybrid_padded_weight_bytes(head_view)
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.head_norm, head_padded, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST}); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_upload_chunked(executor, &executor.head_norm, 0, head_view.data, head_padded); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &executor.head_norm_scaled, head_padded, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST}); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_upload_scaled_f32(executor, &executor.head_norm_scaled, head_view, 1.0/f32(streams)); err != .None {
		return err
	}
	qwen4_vk_hybrid_dontneed(executor, head_view.data)
	output_kernel: Qwen4_Vk_Hybrid_Gemv
	output_ok := executor.weights.is_fitq
	if !executor.weights.is_fitq {
		output_kernel, output_ok = qwen4_vk_hybrid_dtype_kernel(executor.weights.output.dtype)
	}
	head_down_kernel, head_down_ok := qwen4_vk_hybrid_dtype_kernel(executor.weights.output_hc_down.dtype)
	head_up_kernel, head_up_ok := qwen4_vk_hybrid_dtype_kernel(executor.weights.output_hc_up.dtype)
	if !output_ok || !head_down_ok || !head_up_ok {
		return .Unsupported_Weights
	}
	executor.output_kernel = output_kernel
	executor.head_down_kernel = head_down_kernel
	executor.head_up_kernel = head_up_kernel
	return .None
}

@(private)
qwen4_vk_hybrid_create_descriptor_pool :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	// One set per dense tensor, three per slab, and the three static sets:
	// route, combine and SwiGLU. The GPU trunk adds, per layer, up to fifteen
	// GEMV sets, six HC sets (budgeted as eight) and the three bind-time fused sets (GDN, QSA,
	// PLE), plus eight global head/expand/silu/output sets.
	set_count := u64(len(executor.layers))*QWEN4_VK_HYBRID_DENSE_COUNT +
		u64(len(executor.layers)) + // fused shared gate/up set per layer
		u64(len(executor.slabs))*u64(2+executor.batch_slots) + 3 +
		u64(len(executor.slab_pool))*2 + 2
	if executor.trunk_enabled {
		set_count += u64(len(executor.layers))*32 + 12
	}
	if executor.hadamard_enabled {
		set_count += 4
	}
	// Descriptors are budgeted at the widest set (the 16-binding QSA set);
	// over-provisioning the arena is cheaper than auditing every set shape.
	if set_count == 0 || set_count > u64(max(u32)) || set_count*16 > u64(max(u32)) {
		return .Invalid_Argument
	}
	arena, arena_err := vk.descriptor_arena_create(&executor.ctx, u32(set_count), u32(set_count*16))
	if arena_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, arena_err)
	}
	executor.descriptors = arena
	return .None
}

@(private)
qwen4_vk_hybrid_create_descriptors :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	for &layer, index in executor.layers {
		kernels := [QWEN4_VK_HYBRID_DENSE_COUNT]Qwen4_Vk_Hybrid_Gemv{
			qwen4_vk_hybrid_router_kernel(executor, index),
			layer.gate_kernel,
			layer.up_kernel,
			layer.down_kernel,
			Qwen4_Vk_Hybrid_Gemv.F32,
		}
		for weight_index in 0 ..< QWEN4_VK_HYBRID_DENSE_COUNT {
			if weight_index == int(Qwen4_Vk_Hybrid_Dense.Router) {
				if !qwen4_router_on_gpu(executor.router_mode) {
					continue
				}
			} else if !layer.shared_gpu || layer.weights[weight_index].handle == 0 {
				continue
			}
			pipeline := &executor.pipelines.gemv[int(kernels[weight_index])]
			input := &executor.buffers.input
			output := &executor.buffers.router_logits
			switch Qwen4_Vk_Hybrid_Dense(weight_index) {
			case .Router:
				input = &executor.trunk_buffers.ffn_mixed
				output = &executor.buffers.router_logits
			case .Shared_Gate:
				output = &executor.buffers.expert_gate
			case .Shared_Up:
				output = &executor.buffers.expert_up
			case .Shared_Down:
				input = &executor.buffers.expert_swiglu
				output = &executor.buffers.shared_out
			case .Shared_Bias:
				output = &executor.buffers.shared_gate
			}
			ranges := [3]vk.Buffer_Range{
				{buffer = &layer.weights[weight_index]},
				{buffer = input},
				{buffer = output},
			}
			set, set_err := qwen4_vk_hybrid_bind_ranges(executor, &executor.descriptors, pipeline, ranges[:])
			if set_err != .None {
				return set_err
			}
			layer.sets[weight_index] = set
		}
		if layer.shared_fused_q8 {
			fused_ranges := [4]vk.Buffer_Range{
				{buffer = &layer.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Gate)]},
				{buffer = &executor.buffers.input},
				{buffer = &executor.buffers.expert_swiglu},
				{buffer = &layer.weights[int(Qwen4_Vk_Hybrid_Dense.Shared_Up)]},
			}
			fused_set, fused_err := qwen4_vk_hybrid_bind_ranges(executor, &executor.descriptors, &executor.pipelines.shared_gate_up_q8, fused_ranges[:])
			if fused_err != .None {
				return fused_err
			}
			layer.shared_gate_up_set = fused_set
		}
	}

	route_ranges := [3]vk.Buffer_Range{
		{buffer = &executor.buffers.router_logits},
		{buffer = &executor.buffers.selected_ids},
		{buffer = &executor.buffers.selected_weights},
	}
	if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.route, &executor.route_set, route_ranges[:]); err != .None {
		return err
	}
	combine_ranges := [6]vk.Buffer_Range{
		{buffer = &executor.buffers.expert_outputs},
		{buffer = &executor.buffers.gpu_weights},
		{buffer = &executor.buffers.shared_out},
		{buffer = &executor.buffers.shared_gate},
		{buffer = &executor.buffers.cpu_partial},
		{buffer = &executor.buffers.output},
	}
	if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.combine, &executor.combine_set, combine_ranges[:]); err != .None {
		return err
	}
	swiglu_ranges := [3]vk.Buffer_Range{
		{buffer = &executor.buffers.expert_gate},
		{buffer = &executor.buffers.expert_up},
		{buffer = &executor.buffers.expert_swiglu},
	}
	if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.swiglu, &executor.swiglu_set, swiglu_ranges[:]); err != .None {
		return err
	}

	// Every GEMV pipeline declares the same three storage-buffer bindings and the
	// same push range, so the set layouts are identically defined and one set is
	// valid for whichever quantized pipeline the block's dtype selects.
	layout_pipeline := &executor.pipelines.gemv[int(Qwen4_Vk_Hybrid_Gemv.Q4_K)]
	routed_in := &executor.buffers.moe_input if executor.hadamard_enabled else &executor.buffers.input
	for slab_index in 0 ..< len(executor.slabs) {
		slab := &executor.slabs[slab_index]
		layout := qwen4_slab_layout_for(&executor.residency, slab_index)
		offset := slab.offset
		buffer := &executor.slab_pool[slab.chunk]
		gate_ranges := [3]vk.Buffer_Range{
			{buffer = buffer, offset = offset, size = layout.gate_capacity},
			{buffer = routed_in},
			{buffer = &executor.buffers.expert_gate},
		}
		gate_set, gate_err := qwen4_vk_hybrid_bind_ranges(executor, &executor.descriptors, layout_pipeline, gate_ranges[:])
		if gate_err != .None {
			return gate_err
		}
		slab.gate = gate_set
		up_ranges := [3]vk.Buffer_Range{
			{buffer = buffer, offset = offset+layout.up_offset, size = layout.up_capacity},
			{buffer = routed_in},
			{buffer = &executor.buffers.expert_up},
		}
		up_set, up_err := qwen4_vk_hybrid_bind_ranges(executor, &executor.descriptors, layout_pipeline, up_ranges[:])
		if up_err != .None {
			return up_err
		}
		slab.up = up_set
		down_ranges := [3]vk.Buffer_Range{
			{buffer = buffer, offset = offset+layout.down_offset, size = layout.down_capacity},
			{buffer = &executor.buffers.expert_swiglu},
			{buffer = &executor.buffers.expert_outputs},
		}
		down_set, down_err := qwen4_vk_hybrid_bind_ranges(executor, &executor.descriptors, layout_pipeline, down_ranges[:])
		if down_err != .None {
			return down_err
		}
		slab.down = down_set
		slab.down_slots[0] = down_set
		for batch_slot in 1 ..< executor.batch_slots {
			slot_ranges := [3]vk.Buffer_Range{
				{buffer = buffer, offset = offset+layout.down_offset, size = layout.down_capacity},
				{
					buffer = &executor.buffers.expert_swiglu,
					offset = u64(batch_slot*executor.slot_stride)*size_of(f32),
					size   = u64(executor.weights.cfg.expert_ff_len)*size_of(f32),
				},
				{buffer = &executor.buffers.expert_outputs},
			}
			slot_set, slot_err := qwen4_vk_hybrid_bind_ranges(executor, &executor.descriptors, layout_pipeline, slot_ranges[:])
			if slot_err != .None {
				return slot_err
			}
			slab.down_slots[batch_slot] = slot_set
		}
	}
	if executor.hadamard_enabled && !executor.pipelines.hadamard.push_descriptors {
		cfg := &executor.weights.cfg
		in_signs := qwen4_vk_hybrid_hadamard_sign_buffer(executor, cfg.embedding_length)
		if in_signs == nil {
			return .Unsupported_Weights
		}
		in_ranges := [3]vk.Buffer_Range{
			{buffer = &executor.buffers.input},
			{buffer = &executor.buffers.moe_input},
			{buffer = in_signs},
		}
		qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.hadamard, &executor.hadamard_input_set, in_ranges[:]) or_return
		if qwen4_hadamard_any_down(&cfg.hadamard) {
			down_signs := qwen4_vk_hybrid_hadamard_sign_buffer(executor, cfg.expert_ff_len)
			if down_signs == nil {
				return .Unsupported_Weights
			}
			batched_ranges := [3]vk.Buffer_Range{
				{buffer = &executor.buffers.batched_swiglu},
				{buffer = &executor.buffers.batched_swiglu},
				{buffer = down_signs},
			}
			qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.hadamard, &executor.hadamard_batched_swiglu_set, batched_ranges[:]) or_return
			exp_ranges := [3]vk.Buffer_Range{
				{buffer = &executor.buffers.expert_swiglu},
				{buffer = &executor.buffers.expert_swiglu},
				{buffer = down_signs},
			}
			qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.hadamard, &executor.hadamard_expert_swiglu_set, exp_ranges[:]) or_return
		}
	}
	if err := qwen4_vk_hybrid_create_batched_descriptors(executor); err != .None {
		return err
	}
	return qwen4_vk_hybrid_create_trunk_descriptors(executor)
}

// qwen4_vk_hybrid_create_batched_descriptors binds every slab chunk to the two
// batched expert pipelines, picks each block's batched format, and enables
// the batched path when at least one block can use it. A chunk wider than the
// device's maxStorageBufferRange leaves every block on the per-expert path.
@(private)
qwen4_vk_hybrid_create_batched_descriptors :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	executor.batched_experts = false
	if len(executor.slab_pool) == 0 || len(executor.batched_sets) != len(executor.slab_pool) ||
	   executor.slot_stride%4 != 0 {
		return .None
	}
	max_range := u64(executor.ctx.caps.max_storage_buffer_range)
	for &buffer in executor.slab_pool {
		if max_range != 0 && buffer.size > max_range {
			return .None
		}
	}
	cfg := &executor.weights.cfg
	any_layer := false
	for &layer, layer_index in executor.layers {
		block := &executor.weights.blocks[layer_index]
		layer.routed_batch = qwen4_vk_hybrid_batched_format(
			block.ffn_gate_exps.dtype,
			block.ffn_up_exps.dtype,
			block.ffn_down_exps.dtype,
			cfg.embedding_length,
			cfg.expert_ff_len,
		)
		if layer.routed_batch == .IQ &&
		   (executor.pipelines.moe_iq_gate_up[block.ffn_gate_exps.dtype].pipeline == 0 ||
		    executor.pipelines.moe_iq_down[block.ffn_down_exps.dtype].pipeline == 0) {
			layer.routed_batch = .None
		}
		if layer.routed_batch != .None {
			any_layer = true
		}
	}
	if !any_layer {
		return .None
	}
	routed_in := &executor.buffers.moe_input if executor.hadamard_enabled else &executor.buffers.input
	qwen4_vk_hybrid_bind_batched_sets(
		executor, &executor.descriptors, executor.batched_sets,
		routed_in, &executor.buffers.expert_outputs,
	) or_return
	executor.batched_experts = true
	return .None
}

@(private)
qwen4_vk_hybrid_bind_batched_sets :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	arena: ^vk.Descriptor_Arena,
	sets: []Qwen4_Vk_Hybrid_Batched_Sets,
	input, output: ^vk.Buffer,
) -> Qwen4_Vk_Hybrid_Error {
	for &buffer, chunk in executor.slab_pool {
		gate_up_ranges := [4]vk.Buffer_Range{
			{buffer = &buffer},
			{buffer = input},
			{buffer = &executor.buffers.batched_swiglu},
			{buffer = &executor.buffers.batched_table},
		}
		sets[chunk].gate_up = qwen4_vk_hybrid_bind_ranges(executor, arena, &executor.pipelines.moe_gate_up, gate_up_ranges[:]) or_return
		down_ranges := [4]vk.Buffer_Range{
			{buffer = &buffer},
			{buffer = &executor.buffers.batched_swiglu},
			{buffer = output},
			{buffer = &executor.buffers.batched_table},
		}
		sets[chunk].down = qwen4_vk_hybrid_bind_ranges(executor, arena, &executor.pipelines.moe_down, down_ranges[:]) or_return
	}
	return .None
}

// qwen4_vk_hybrid_make_gemv_set binds one GEMV (weights, activations, output)
// triple into a fresh descriptor set.
@(private)
qwen4_vk_hybrid_make_gemv_set :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	weights, activations, output: ^vk.Buffer,
	out_offset: u64 = 0,
) -> (set: vulkan.DescriptorSet, err: Qwen4_Vk_Hybrid_Error) {
	ranges := [3]vk.Buffer_Range{
		{buffer = weights},
		{buffer = activations},
		{buffer = output, offset = out_offset},
	}
	err = qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.gemv[int(kernel)], &set, ranges[:])
	return
}

@(private)
qwen4_vk_hybrid_hc_premix_unit_values :: proc(kernel: Qwen4_Vk_Hybrid_Gemv) -> int {
	#partial switch kernel {
	case .F32:
		return 4
	case .BF16:
		return 8
	case .Q8_0:
		return 16
	}
	return 0
}

@(private)
qwen4_vk_hybrid_hc_premix_granularity :: proc(kernel: Qwen4_Vk_Hybrid_Gemv) -> int {
	#partial switch kernel {
	case .F32:
		return 4
	case .BF16:
		return 8
	case .Q8_0:
		return 32
	}
	return 0
}

@(private)
qwen4_vk_hybrid_hc_premix_available :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	down_kernel, up_kernel: Qwen4_Vk_Hybrid_Gemv,
) -> bool {
	if os.get_env("TERNSHIFT_DISABLE_HC_FUSED", context.temp_allocator) == "1" {
		return false
	}
	cfg := &executor.weights.cfg
	if cfg.hc_count != 4 || cfg.embedding_length <= 0 || cfg.hc_low_rank <= 0 {
		return false
	}
	if executor.pipelines.hc_premix_down[down_kernel].pipeline == 0 ||
	   executor.pipelines.hc_premix_up[up_kernel].pipeline == 0 {
		return false
	}
	width := cfg.embedding_length
	low_rank := cfg.hc_low_rank
	down_unit := qwen4_vk_hybrid_hc_premix_unit_values(down_kernel)
	up_unit := qwen4_vk_hybrid_hc_premix_unit_values(up_kernel)
	down_gran := qwen4_vk_hybrid_hc_premix_granularity(down_kernel)
	up_gran := qwen4_vk_hybrid_hc_premix_granularity(up_kernel)
	if down_unit == 0 || up_unit == 0 || down_gran == 0 || up_gran == 0 {
		return false
	}
	if width%down_unit != 0 || width%up_unit != 0 || low_rank%up_gran != 0 || (4*width)%down_gran != 0 {
		return false
	}
	if down_kernel == .Q8_0 && width%32 != 0 {
		return false
	}
	// `hc_premix_down` holds one stream of 2048 values and `hc_premix_up` 1024
	// low-rank values. `normed_down` (4*width values) holds 8 values and four
	// partial sums for each down row.
	if width > 2048 || low_rank > 1024 || low_rank%4 != 0 || 8+4*(low_rank+cfg.hc_count) > 4*width {
		return false
	}
	// Keep the old path when the up GEMV would take its F32 single-row variant
	// and preserve its distinct reduction order.
	if up_kernel == .F32 && 4*width <= 256 && low_rank >= 512 {
		return false
	}
	return true
}

// qwen4_vk_hybrid_make_hc_sets binds one HC mixer around the shared trunk scratch.
// `pre_inject` is read when injection runs inside normalization. `post_input`
// is present where the executor also needs a standalone post-mix injection.
@(private)
qwen4_vk_hybrid_make_hc_sets :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	norm, norm_scaled, down, up, mixed_out: ^vk.Buffer,
	down_kernel, up_kernel: Qwen4_Vk_Hybrid_Gemv,
	pre_inject: ^vk.Buffer = nil,
	post_input: ^vk.Buffer = nil,
) -> (sets: Qwen4_Vk_Hybrid_Hc_Sets, err: Qwen4_Vk_Hybrid_Error) {
	cfg := &executor.weights.cfg
	tb := &executor.trunk_buffers
	inject_view := vk.Buffer_Range{
		buffer = &tb.proj,
		offset = u64(cfg.hc_low_rank)*size_of(f32),
		size   = u64(cfg.hc_count)*size_of(f32),
	}
	// Operation 6 normalizes `res_hc` once and writes the scaled-weight row
	// (binding 1 -> 4, the down GEMV input) and the unscaled-weight row
	// (binding 2 -> 5, the stream mix input).
	up_safe := up if (up != nil && up.handle != 0) else &tb.ones
	norm_ranges := [9]vk.Buffer_Range{
		{buffer = &tb.res_hc},
		{buffer = norm_scaled},
		{buffer = norm},
		{buffer = up_safe},
		{buffer = &tb.normed_down},
		{buffer = &tb.normed_mix},
		{buffer = mixed_out},
		inject_view,
		{buffer = pre_inject if pre_inject != nil else mixed_out},
	}
	if err = qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.hc, &sets.norm, norm_ranges[:]); err != .None {
		return
	}
	// The mix set reuses operation 2 as a pure sigmoid-gate mix: its up
	// projection is bound to the GEMV gate row and its projection input to
	// the ones row, so with `low_rank = 1` pushed at dispatch the gate
	// logit collapses to exactly `gate[row] * 1.0`.
	mix_ranges := [9]vk.Buffer_Range{
		{buffer = &tb.res_hc},
		{buffer = norm},
		{buffer = down},
		{buffer = &tb.gate},
		{buffer = &tb.normed_mix},
		{buffer = &tb.ones},
		{buffer = mixed_out},
		{buffer = &tb.proj},
		{buffer = mixed_out},
	}
	if err = qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.hc, &sets.mix, mix_ranges[:]); err != .None {
		return
	}
	if up != nil && up.handle != 0 &&
	   qwen4_vk_hybrid_hc_premix_available(executor, down_kernel, up_kernel) {
		inject_input := pre_inject if pre_inject != nil else &tb.head_buf
		// The down pass writes its partial sums into `normed_down`.
		down_ranges := [6]vk.Buffer_Range{
			{buffer = &tb.res_hc},
			{buffer = norm_scaled},
			{buffer = &tb.normed_down},
			{buffer = down},
			{buffer = &tb.proj},
			{buffer = inject_input},
		}
		if err = qwen4_vk_hybrid_make_static_set(
			executor, &executor.pipelines.hc_premix_down[down_kernel], &sets.fused_down, down_ranges[:],
		); err != .None {
			return
		}
		up_ranges := [7]vk.Buffer_Range{
			{buffer = &tb.res_hc},
			{buffer = norm},
			{buffer = &tb.normed_down},
			{buffer = up},
			{buffer = &tb.proj},
			{buffer = mixed_out},
			{buffer = inject_input},
		}
		if err = qwen4_vk_hybrid_make_static_set(
			executor, &executor.pipelines.hc_premix_up[up_kernel], &sets.fused_up, up_ranges[:],
		); err != .None {
			return
		}
	}
	if post_input == nil {
		return sets, .None
	}
	post_ranges := [9]vk.Buffer_Range{
		{buffer = &tb.res_hc},
		{buffer = norm},
		{buffer = down},
		{buffer = up_safe},
		{buffer = &tb.normed_mix},
		{buffer = &tb.proj},
		{buffer = mixed_out},
		inject_view,
		{buffer = post_input},
	}
	err = qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.hc_fused, &sets.post, post_ranges[:])
	return
}

// qwen4_vk_hybrid_create_trunk_descriptors binds every trunk GEMV and HC set
// (all but the bind-time GDN/QSA/PLE sets, which need the bound state's
// caches). It runs once at init; recording never touches descriptor writes.
@(private)
qwen4_vk_hybrid_create_trunk_descriptors :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Compute)
	if !executor.trunk_enabled {
		return .None
	}
	cfg := &executor.weights.cfg
	tb := &executor.trunk_buffers
	// In-place SiLU of the low-rank projection: the SwiGLU kernel computes
	// `silu(gate) * up`, so with the ones row as `up` it is exactly `silu`.
	silu_ranges := [3]vk.Buffer_Range{
		{buffer = &tb.proj},
		{buffer = &tb.ones},
		{buffer = &tb.proj},
	}
	if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.swiglu, &executor.hc_silu_set, silu_ranges[:]); err != .None {
		return err
	}
	inject_view := vk.Buffer_Range{
		buffer = &tb.proj,
		offset = u64(cfg.hc_low_rank)*size_of(f32),
		size   = u64(cfg.hc_count)*size_of(f32),
	}
	expand_ranges := [9]vk.Buffer_Range{
		{buffer = &tb.res_hc},
		{buffer = &executor.head_norm},
		{buffer = &executor.head_down},
		{buffer = &executor.head_up},
		{buffer = &tb.normed_mix},
		{buffer = &tb.proj},
		{buffer = &tb.head_buf},
		inject_view,
		{buffer = &tb.embd_buf},
	}
	if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.hc_fused, &executor.expand_set, expand_ranges[:]); err != .None {
		return err
	}
	if !executor.weights.is_fitq {
		output_set, output_err := qwen4_vk_hybrid_make_gemv_set(executor, executor.output_kernel, &executor.output_weight, &tb.head_buf, &tb.logits_buf)
		if output_err != .None {
			return output_err
		}
		executor.output_set = output_set
	}
	executor.argmax_groups = qwen4_vk_hybrid_batch_ceil(cfg.vocab_size, QWEN4_VK_HYBRID_ARGMAX_STRIDE)
	if err := qwen4_vk_hybrid_create_buffer(
		executor,
		&executor.argmax_partials,
		u64(executor.argmax_groups)*2*size_of(u32),
		.Readback,
		{.STORAGE_BUFFER},
	); err != .None {
		return err
	}
	argmax_ranges := [2]vk.Buffer_Range{{buffer = &tb.logits_buf}, {buffer = &executor.argmax_partials}}
	if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.argmax, &executor.argmax_set, argmax_ranges[:]); err != .None {
		return err
	}
	head_down_set, head_down_err := qwen4_vk_hybrid_make_gemv_set(executor, executor.head_down_kernel, &executor.head_down, &tb.normed_down, &tb.proj)
	if head_down_err != .None {
		return head_down_err
	}
	executor.head_down_set = head_down_set
	head_up_set, head_up_err := qwen4_vk_hybrid_make_gemv_set(executor, executor.head_up_kernel, &executor.head_up, &tb.proj, &tb.gate)
	if head_up_err != .None {
		return head_up_err
	}
	executor.head_up_set = head_up_set
	head_hc, head_hc_err := qwen4_vk_hybrid_make_hc_sets(
		executor,
		&executor.head_norm,
		&executor.head_norm_scaled,
		&executor.head_down,
		&executor.head_up,
		&tb.head_buf,
		executor.head_down_kernel,
		executor.head_up_kernel,
	)
	if head_hc_err != .None {
		return head_hc_err
	}
	executor.head_hc = head_hc

	for &layer_data, layer_index in executor.layers {
		block := &executor.weights.blocks[layer_index]
		tw := &layer_data.trunk_weights
		ts := &layer_data.trunk_sets
		bindings: [4]struct {
			set:    ^vulkan.DescriptorSet,
			kernel: Qwen4_Vk_Hybrid_Gemv,
			weight: int,
			act:    ^vk.Buffer,
			out:    ^vk.Buffer,
		} = {
			{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down)], layer_data.hc_attn_down_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down), &tb.normed_down, &tb.proj},
			{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Up)], layer_data.hc_attn_up_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Up), &tb.proj, &tb.gate},
			{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down)], layer_data.hc_ffn_down_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down), &tb.normed_down, &tb.proj},
			{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Up)], layer_data.hc_ffn_up_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Up), &tb.proj, &tb.gate},
		}
		for binding in bindings {
			if tw[binding.weight].handle == 0 {
				continue
			}
			out_off: u64 = 0
			if executor.weights.is_fitq && (binding.weight == int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down) || binding.weight == int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down)) {
				out_off = u64(cfg.hc_low_rank) * size_of(f32)
			}
			set, set_err := qwen4_vk_hybrid_make_gemv_set(executor, binding.kernel, &tw[binding.weight], binding.act, binding.out, out_off)
			if set_err != .None {
				return set_err
			}
			binding.set^ = set
		}
		attn_hc, attn_err := qwen4_vk_hybrid_make_hc_sets(
			executor,
			&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Norm)],
			&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Norm_Scaled)],
			&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down)],
			&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Up)],
			&tb.attn_mixed,
			layer_data.hc_attn_down_kernel,
			layer_data.hc_attn_up_kernel,
			pre_inject = &executor.buffers.output,
			post_input = &tb.layer_out if executor.weights.is_fitq else nil,
		)
		if attn_err != .None {
			return attn_err
		}
		layer_data.hc_attn = attn_hc
		ffn_hc, ffn_err := qwen4_vk_hybrid_make_hc_sets(
			executor,
			&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Norm)],
			&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Norm_Scaled)],
			&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down)],
			&tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Up)],
			&tb.ffn_mixed,
			layer_data.hc_ffn_down_kernel,
			layer_data.hc_ffn_up_kernel,
			pre_inject = &tb.layer_out,
			post_input = &executor.buffers.output,
		)
		if ffn_err != .None {
			return ffn_err
		}
		layer_data.hc_ffn = ffn_hc
		switch block.kind {
		case .Recurrent:
			gdn_bindings: [3]struct {
				set:    ^vulkan.DescriptorSet,
				kernel: Qwen4_Vk_Hybrid_Gemv,
				weight: int,
				act:    ^vk.Buffer,
				out:    ^vk.Buffer,
			} = {
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Qkv_Gate)], layer_data.gdn_qkv_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Qkv_Gate), &tb.attn_mixed, &tb.gdn_conv_input},
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Beta_Alpha)], layer_data.gdn_beta_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Beta_Alpha), &tb.attn_mixed, &tb.gdn_beta_alpha},
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Out)], layer_data.gdn_out_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Out), &tb.gdn_out, &tb.layer_out},
			}
			for binding in gdn_bindings {
				if tw[binding.weight].handle == 0 {
					continue
				}
				set, set_err := qwen4_vk_hybrid_make_gemv_set(executor, binding.kernel, &tw[binding.weight], binding.act, binding.out)
				if set_err != .None {
					return set_err
				}
				binding.set^ = set
			}
		case .Full_Attention, .Mtp:
			qsa_bindings: [6]struct {
				set:    ^vulkan.DescriptorSet,
				kernel: Qwen4_Vk_Hybrid_Gemv,
				weight: int,
				act:    ^vk.Buffer,
				out:    ^vk.Buffer,
			} = {
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Q)], layer_data.qsa_q_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Q), &tb.attn_mixed, &tb.q_packed},
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_K)], layer_data.qsa_k_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_K), &tb.attn_mixed, &tb.k_buf},
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_V)], layer_data.qsa_v_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_V), &tb.attn_mixed, &tb.v_buf},
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Output)], layer_data.qsa_out_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Output), &tb.attn_out_buf, &tb.layer_out},
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_Q)], layer_data.qsa_idx_q_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_Q), &tb.attn_mixed, &tb.idx_q_buf},
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_K)], layer_data.qsa_idx_k_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_K), &tb.attn_mixed, &tb.idx_k_buf},
			}
			for binding in qsa_bindings {
				if tw[binding.weight].handle == 0 {
					continue
				}
				set, set_err := qwen4_vk_hybrid_make_gemv_set(executor, binding.kernel, &tw[binding.weight], binding.act, binding.out)
				if set_err != .None {
					return set_err
				}
				binding.set^ = set
			}
		}
		if block.has_ple {
			ple_bindings: [2]struct {
				set:    ^vulkan.DescriptorSet,
				kernel: Qwen4_Vk_Hybrid_Gemv,
				weight: int,
				act:    ^vk.Buffer,
				out:    ^vk.Buffer,
			} = {
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Key)], layer_data.ple_key_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Key), &tb.ple_emb_buf, &tb.ple_key_buf},
				{&ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Value)], layer_data.ple_val_kernel, int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Value), &tb.ple_emb_buf, &tb.ple_val_buf},
			}
			for binding in ple_bindings {
				if tw[binding.weight].handle == 0 {
					continue
				}
				set, set_err := qwen4_vk_hybrid_make_gemv_set(executor, binding.kernel, &tw[binding.weight], binding.act, binding.out)
				if set_err != .None {
					return set_err
				}
				binding.set^ = set
			}
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_slabs_per_chunk :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> int {
	if executor.slab_stride == 0 {
		return 1
	}
	chunk_bytes := QWEN4_VK_HYBRID_SLAB_CHUNK_BYTES
	if cap := u64(executor.ctx.caps.max_storage_buffer_range); cap > chunk_bytes {
		chunk_bytes = cap
	}
	if value, found := os.lookup_env("TERNSHIFT_QWEN4_SLAB_CHUNK_BYTES", context.temp_allocator); found {
		if parsed, ok := strconv.parse_u64(value); ok && parsed >= executor.slab_stride {
			chunk_bytes = parsed
		}
	}
	count := int(chunk_bytes/executor.slab_stride)
	return max(count, 1)
}

// qwen4_vk_hybrid_bind_ranges allocates a set shaped by `pipeline` from
// `arena` and points binding `i` at `ranges[i]` (a zero size means the rest
// of the buffer). A malformed range is `.Invalid_Argument`; a window past its
// buffer or past the device's maxStorageBufferRange is `.Unsupported_Device`;
// a spent arena or a driver failure is `.Vulkan` with `last_vk_error` set.
@(private)
qwen4_vk_hybrid_bind_ranges :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	arena: ^vk.Descriptor_Arena,
	pipeline: ^vk.Compute_Pipeline,
	ranges: []vk.Buffer_Range,
) -> (set: vulkan.DescriptorSet, err: Qwen4_Vk_Hybrid_Error) {
	bound, bind_err := vk.descriptor_arena_bind_ranges(&executor.ctx, arena, pipeline, ranges)
	#partial switch bind_err {
	case .None:
		return bound, .None
	case .Invalid_Buffer_Size, .Invalid_Binding_Count:
		executor.last_vk_error = bind_err
		return {}, .Invalid_Argument
	case .Buffer_Too_Small, .Misaligned_Buffer_Offset:
		executor.last_vk_error = bind_err
		return {}, .Unsupported_Device
	}
	return {}, qwen4_vk_hybrid_vk_failure(executor, bind_err)
}

// qwen4_vk_hybrid_make_static_set binds `ranges` into a set from the
// executor's arena and stores it in `set`.
@(private)
qwen4_vk_hybrid_make_static_set :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	pipeline: ^vk.Compute_Pipeline,
	set: ^vulkan.DescriptorSet,
	ranges: []vk.Buffer_Range,
) -> Qwen4_Vk_Hybrid_Error {
	set^ = qwen4_vk_hybrid_bind_ranges(executor, &executor.descriptors, pipeline, ranges) or_return
	return .None
}

@(private)
qwen4_vk_hybrid_create_buffer :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	size: u64,
	kind: vk.Buffer_Kind,
	usage: vulkan.BufferUsageFlags = {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST},
) -> Qwen4_Vk_Hybrid_Error {
	if size == 0 {
		return .Invalid_Argument
	}
	buffer, err := vk.create_buffer(&executor.ctx, size, kind, usage)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	dst^ = buffer
	if kind != .Device_GTT {
		executor.vram_accounted_bytes = saturating_add(executor.vram_accounted_bytes, size)
	}
	return .None
}

@(private)
qwen4_vk_hybrid_destroy_buffers :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	buffers := [17]^vk.Buffer{
		&executor.buffers.input,
		&executor.buffers.router_logits,
		&executor.buffers.selected_ids,
		&executor.buffers.selected_weights,
		&executor.buffers.expert_gate,
		&executor.buffers.expert_up,
		&executor.buffers.expert_swiglu,
		&executor.buffers.expert_outputs,
		&executor.buffers.gpu_weights,
		&executor.buffers.shared_out,
		&executor.buffers.shared_gate,
		&executor.buffers.cpu_partial,
		&executor.buffers.output,
		&executor.buffers.batched_swiglu,
		&executor.buffers.batched_table,
		&executor.buffers.moe_input,
		&executor.buffers.hadamard_dummy_signs,
	}
	for &buffer in buffers {
		vk.destroy_buffer(&executor.ctx, buffer)
	}
}

// qwen4_vk_hybrid_allocate_trunk_buffers allocates the GPU trunk's activation
// graph and host readback slots. A no-op when the trunk is disabled (synthetic
// MoE-only executors keep their previous footprint exactly).
@(private)
qwen4_vk_hybrid_allocate_trunk_buffers :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	loc := #caller_location,
) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Compute)
	if !executor.trunk_enabled {
		return .None
	}
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	streams := cfg.hc_count
	hidden := streams*width
	low_rank := cfg.hc_low_rank
	qk_dim := cfg.head_count*cfg.ssm_state_size
	v_dim := cfg.ssm_time_step_rank*cfg.ssm_state_size
	conv_channels := 2*qk_dim+2*v_dim
	kv_dim := cfg.head_count_kv*cfg.key_length
	q_dim := cfg.head_count*cfg.key_length
	idx_q_dim := cfg.indexer_head_count*cfg.indexer_key_length
	ple_in := max(2*cfg.ple.heads_per_ngram*cfg.ple.embedding_length, 1)
	dev := vk.Buffer_Kind.Device_Local
	host := vk.Buffer_Kind.Host_Visible
	Dev_Spec :: struct {
		buffer: ^vk.Buffer,
		kind:   vk.Buffer_Kind,
		elems:  int,
	}
	specs: [29]Dev_Spec = {
		{&executor.trunk_buffers.res_hc, dev, hidden},
		{&executor.trunk_buffers.normed_down, dev, hidden},
		{&executor.trunk_buffers.normed_mix, dev, hidden},
		{&executor.trunk_buffers.proj, dev, low_rank+streams},
		{&executor.trunk_buffers.gate, dev, hidden},
		{&executor.trunk_buffers.attn_mixed, dev, width},
		{&executor.trunk_buffers.ffn_mixed, dev, width},
		{&executor.trunk_buffers.layer_out, dev, width},
		{&executor.trunk_buffers.gdn_conv_input, dev, conv_channels},
		{&executor.trunk_buffers.gdn_beta_alpha, dev, 2*cfg.ssm_time_step_rank},
		{&executor.trunk_buffers.gdn_out, dev, v_dim},
		{&executor.trunk_buffers.q_packed, dev, 2*q_dim},
		{&executor.trunk_buffers.k_buf, dev, kv_dim},
		{&executor.trunk_buffers.v_buf, dev, kv_dim},
		{&executor.trunk_buffers.attn_out_buf, dev, q_dim},
		{&executor.trunk_buffers.idx_q_buf, dev, idx_q_dim},
		{&executor.trunk_buffers.idx_k_buf, dev, cfg.indexer_key_length+8},
		{&executor.trunk_buffers.ple_key_buf, dev, hidden},
		{&executor.trunk_buffers.ple_val_buf, dev, width},
		{&executor.trunk_buffers.ple_gated, dev, hidden},
		{&executor.trunk_buffers.ple_gates, dev, streams},
		{&executor.trunk_buffers.ple_normalized, dev, hidden},
		{&executor.trunk_buffers.head_buf, dev, width},
		{&executor.trunk_buffers.ones, dev, low_rank},
		{&executor.trunk_buffers.embd_buf, host, width},
		{&executor.trunk_buffers.ple_emb_buf, host, ple_in},
		{&executor.trunk_buffers.ffn_readback, .Readback, width},
		{&executor.trunk_buffers.res_readback, .Readback, hidden},
		{&executor.trunk_buffers.logits_buf, host, cfg.vocab_size},
	}
	for spec in specs {
		if spec.elems <= 0 {
			return .Invalid_Argument
		}
		if err := qwen4_vk_hybrid_create_buffer(executor, spec.buffer, u64(spec.elems)*size_of(f32), spec.kind); err != .None {
			return err
		}
	}
	// The one-tap HC mix reads a constant 1.0 lane (see the pre-mix helper);
	// fill the whole ones row once here through the staging buffer.
	ones, ones_err := make([]f32, low_rank, executor.allocator, loc)
	if ones_err != nil {
		return .Out_Of_Memory
	}
	defer delete(ones, executor.allocator, loc)
	for &value in ones {
		value = 1.0
	}
	if err := qwen4_vk_hybrid_upload_chunked(executor, &executor.trunk_buffers.ones, 0, slice.to_bytes(ones), u64(low_rank)*size_of(f32)); err != .None {
		return err
	}
	return .None
}

// qwen4_vk_hybrid_destroy_trunk_buffers releases the trunk activation graph.
// Zero buffers are safe destroys, so a trunk-less executor is a no-op.
@(private)
qwen4_vk_hybrid_destroy_trunk_buffers :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	buffers := [29]^vk.Buffer{
		&executor.trunk_buffers.res_hc,
		&executor.trunk_buffers.normed_down,
		&executor.trunk_buffers.normed_mix,
		&executor.trunk_buffers.proj,
		&executor.trunk_buffers.gate,
		&executor.trunk_buffers.attn_mixed,
		&executor.trunk_buffers.ffn_mixed,
		&executor.trunk_buffers.layer_out,
		&executor.trunk_buffers.gdn_conv_input,
		&executor.trunk_buffers.gdn_beta_alpha,
		&executor.trunk_buffers.gdn_out,
		&executor.trunk_buffers.q_packed,
		&executor.trunk_buffers.k_buf,
		&executor.trunk_buffers.v_buf,
		&executor.trunk_buffers.attn_out_buf,
		&executor.trunk_buffers.idx_q_buf,
		&executor.trunk_buffers.idx_k_buf,
		&executor.trunk_buffers.ple_key_buf,
		&executor.trunk_buffers.ple_val_buf,
		&executor.trunk_buffers.ple_gated,
		&executor.trunk_buffers.ple_gates,
		&executor.trunk_buffers.ple_normalized,
		&executor.trunk_buffers.head_buf,
		&executor.trunk_buffers.ones,
		&executor.trunk_buffers.embd_buf,
		&executor.trunk_buffers.ple_emb_buf,
		&executor.trunk_buffers.ffn_readback,
		&executor.trunk_buffers.res_readback,
		&executor.trunk_buffers.logits_buf,
	}
	for &buffer in buffers {
		vk.destroy_buffer(&executor.ctx, buffer)
	}
}

// qwen4_vk_hybrid_destroy_bind_buffers releases the bound state's device
// caches. Descriptor sets pointing at them live in the executor arena and are
// reclaimed when the arena is destroyed; a rebind simply stops using them.
@(private)
qwen4_vk_hybrid_destroy_bind_buffers :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	for &layer in executor.decode_graph.layers {
		layer.route_cached = false
	}
	bind := &executor.trunk_bind
	buffers := [10]^vk.Buffer{
		&bind.recurrent, &bind.conv, &bind.k_cache, &bind.v_cache, &bind.idx_raw,
		&bind.idx_pool, &bind.qsa_scratch, &bind.token_list, &bind.ple_conv, &bind.ple_conv_weight,
	}
	for &buffer in buffers {
		vk.destroy_buffer(&executor.ctx, buffer)
	}
	for &page in bind.pages {
		for &memory in page.memory {
			vk.free_backing(&executor.ctx, &memory)
		}
	}
	delete(bind.pages)
	bind^ = {}
}

@(private)
qwen4_vk_hybrid_transfer_dense :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	bytes: []u8,
	padded: u64,
) -> Qwen4_Vk_Hybrid_Error {
	if len(bytes) == 0 || padded < u64(len(bytes)) || padded > u64(executor.transfer_capacity) {
		return .Invalid_Argument
	}
	staging := executor.transfer_staging.mapped
	mem.copy(staging, raw_data(bytes), len(bytes))
	qwen4_vk_hybrid_zero_bytes(staging, int(padded), len(bytes))
	if err := vk.copy_buffer(&executor.ctx, dst, &executor.transfer_staging, padded); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	return .None
}

@(private)
qwen4_vk_hybrid_zero_bytes :: proc(staging: rawptr, padded, used: int) {
	if padded <= used {
		return
	}
	base := uintptr(staging)
	mem.set(rawptr(base+uintptr(used)), 0, padded-used)
}

@(private)
qwen4_vk_hybrid_upload_expert :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer, expert, slab: int,
	defer_copy := false,
) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.expert_upload")
	tracy.zone("qwen4.expert_upload", u64(layer))
	if slab < 0 || slab >= len(executor.slabs) {
		return .Invalid_Argument
	}
	slab_data := &executor.slabs[slab]
	if slab_data.chunk < 0 || slab_data.chunk >= len(executor.slab_pool) {
		return .Invalid_Argument
	}
	if defer_copy && executor.pending_upload_count >= QWEN4_VK_HYBRID_UPLOAD_RING_SLOTS {
		return .Unsupported_Weights
	}
	ring_slot := 0
	if defer_copy {
		ring_slot = executor.pending_upload_count
	}
	staging := mem.ptr_offset((^u8)(executor.transfer_staging.mapped), ring_slot*int(executor.slab_stride))
	if err := qwen4_vk_hybrid_stage_expert(executor, layer, expert, staging); err != .None {
		return err
	}
	if defer_copy {
		executor.pending_upload_slabs[ring_slot] = slab
		executor.pending_upload_count += 1
		return .None
	}
	total := residency_expert_total(&executor.residency, layer, expert)
	if err := vk.copy_buffer(
		&executor.ctx,
		&executor.slab_pool[slab_data.chunk],
		&executor.transfer_staging,
		total,
		slab_data.offset,
	); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	return .None
}

@(private)
qwen4_vk_hybrid_stage_expert :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer, expert: int, staging: rawptr,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.expert_stage", u64(layer))
	block := &executor.weights.blocks[layer]
	gate := expert_slice(block.ffn_gate_exps, expert)
	up := expert_slice(block.ffn_up_exps, expert)
	down := expert_slice(block.ffn_down_exps, expert)
	record := qwen4_expert_record(&executor.residency, layer, expert)^
	if record.fused_gate_up {
		return .Unsupported_Weights
	}
	mem.set(staging, 0, int(record.total))
	regions := [3]struct {
		offset: u64,
		used:   int,
		cap:    u64,
		data:   []u8,
		q8:     bool,
	}{
		{record.gate.offset, qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_gate_exps), record.gate.size, gate, block.ffn_gate_exps.dtype == .Q8_0},
		{record.up.offset, qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_up_exps), record.up.size, up, block.ffn_up_exps.dtype == .Q8_0},
		{record.down.offset, qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_down_exps), record.down.size, down, block.ffn_down_exps.dtype == .Q8_0},
	}
	for region in regions {
		if region.used == 0 || u64(region.used) > region.cap || len(region.data) == 0 {
			return .Unsupported_Weights
		}
		base := uintptr(staging) + uintptr(region.offset)
		if region.q8 {
			// Slab staging holds the 36-byte GPU layout for Q8_0 experts.
			dst := slice.from_ptr((^u8)(rawptr(base)), region.used)
			if !quant.repack_q8_0_for_gpu_into(dst, region.data) {
				return .Unsupported_Weights
			}
		} else {
			if region.used != len(region.data) {
				return .Unsupported_Weights
			}
			mem.copy(rawptr(base), raw_data(region.data), region.used)
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_async_promotion_cap :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, step: u64) -> int {
	if executor.freeze_promotions {
		return 0
	}
	if executor.promotion_ring.timeline == 0 {
		return min(executor.decode_max_promotions_per_token, QWEN4_VK_HYBRID_MAX_ASYNC_PROMOTIONS_PER_TOKEN)
	}
	manager := &executor.residency
	attempted := manager.step == step ? manager.promotions_this_step : 0
	return max(0, min(executor.decode_max_promotions_per_token, QWEN4_VK_HYBRID_MAX_ASYNC_PROMOTIONS_PER_TOKEN,
	                  attempted+vk.transfer_ring_available(&executor.promotion_ring)))
}

// qwen4_vk_hybrid_async_fill_cap returns the per-token cold-fill budget for
// free slabs (no eviction). When an async SDMA transfer ring is active, cold
// fills can saturate up to the available ring slots without being throttled by
// the steady-state eviction cap; without a ring, falls back to the replacement
// cap so synchronous uploads never stall the critical path.
@(private)
qwen4_vk_hybrid_async_fill_cap :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, step: u64) -> int {
	if executor.freeze_promotions || executor.decode_max_promotions_per_token <= 0 {
		return 0
	}
	if executor.promotion_ring.timeline == 0 {
		return qwen4_vk_hybrid_async_promotion_cap(executor, step)
	}
	manager := &executor.residency
	attempted_fills := manager.step == step ? manager.fills_this_step : 0
	attempted_replacements := manager.step == step ? manager.promotions_this_step : 0
	available := vk.transfer_ring_available(&executor.promotion_ring)
	ring_remaining := max(0, available - attempted_replacements)
	return max(0, min(QWEN4_VK_HYBRID_UPLOAD_RING_SLOTS, attempted_fills+ring_remaining))
}

@(private)
qwen4_vk_hybrid_queue_promotion :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slab: int, staged := false) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.expert_upload")
	occupant := executor.residency.slabs[slab]
	if executor.promotion_ring.timeline == 0 {
		err := qwen4_vk_hybrid_upload_expert(executor, int(occupant.layer), int(occupant.expert), slab)
		qwen4_vk_hybrid_finish_upload(executor, slab, err == .None)
		return err
	}
	if !staged {
		if err := qwen4_lookahead_drain(executor); err != .None {
			qwen4_vk_hybrid_finish_upload(executor, slab, false)
			return err
		}
		staging := vk.transfer_ring_staging(&executor.promotion_ring)
		if staging == nil || qwen4_vk_hybrid_stage_expert(executor, int(occupant.layer), int(occupant.expert), staging) != .None {
			qwen4_vk_hybrid_finish_upload(executor, slab, false)
			return .None
		}
	}
	return qwen4_vk_hybrid_submit_promotion(executor, slab)
}

// qwen4_vk_hybrid_submit_promotion uploads the next ring slot, which holds the
// weights of the expert in `slab`. It clears the slab if it cannot upload.
@(private)
qwen4_vk_hybrid_submit_promotion :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slab: int) -> Qwen4_Vk_Hybrid_Error {
	occupant := executor.residency.slabs[slab]
	submitted := false
	defer if !submitted {
		qwen4_vk_hybrid_finish_upload(executor, slab, false)
	}
	ring := &executor.promotion_ring
	if vk.transfer_ring_available(ring) == 0 || slab >= len(executor.slabs) {
		return .None
	}
	slab_data := &executor.slabs[slab]
	if slab_data.chunk < 0 || slab_data.chunk >= len(executor.slab_pool) {
		return .None
	}
	bytes := residency_expert_total(&executor.residency, int(occupant.layer), int(occupant.expert))
	if err := vk.transfer_ring_submit(&executor.ctx, ring, &executor.slab_pool[slab_data.chunk], slab_data.offset, slab, int(occupant.layer), bytes); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	submitted = true
	return .None
}

@(private)
qwen4_vk_hybrid_retire_promotions :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, completed: u64) {
	for {
		slab, ready := vk.transfer_ring_retire(&executor.ctx, &executor.promotion_ring, completed)
		if !ready {
			break
		}
		qwen4_vk_hybrid_finish_upload(executor, slab, true)
	}
}

@(private)
qwen4_vk_hybrid_poll_promotions :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	completed, err := vk.transfer_ring_poll(&executor.ctx, &executor.promotion_ring)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	qwen4_vk_hybrid_retire_promotions(executor, completed)
	return .None
}

qwen4_vk_hybrid_drain_promotions :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	qwen4_lookahead_drain(executor) or_return
	if err := vk.transfer_ring_wait(&executor.ctx, &executor.promotion_ring); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	qwen4_vk_hybrid_retire_promotions(executor, executor.promotion_ring.submitted)
	if executor.fitq_vk != nil {
		qwen4_vk_fitq_pool_drain(&executor.fitq_vk.pool)
	}
	return .None
}

@(private)
qwen4_vk_hybrid_upload_promotion :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slab: int) -> bool {
	manager := &executor.residency
	occupant := manager.slabs[slab]
	index := int(occupant.layer)*manager.expert_count+int(occupant.expert)
	manager.slab_for_expert[index] = -1
	queued := qwen4_vk_hybrid_upload_expert(executor, int(occupant.layer), int(occupant.expert), slab, defer_copy = true) == .None
	if !queued {
		qwen4_vk_hybrid_finish_upload(executor, slab, false)
	}
	return queued
}

@(private)
qwen4_vk_hybrid_finish_upload :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slab: int, uploaded: bool) {
	manager := &executor.residency
	occupant := &manager.slabs[slab]
	if uploaded {
		index := int(occupant.layer)*manager.expert_count+int(occupant.expert)
		manager.slab_for_expert[index] = i32(slab)
		executor.counters.uploads += 1
		executor.counters.upload_bytes += residency_expert_total(manager, int(occupant.layer), int(occupant.expert))
	} else {
		residency_clear_slab(manager, slab)
		for manager.used_slabs > 0 && !manager.slabs[manager.used_slabs-1].occupant {
			manager.used_slabs -= 1
		}
	}
}

@(private)
qwen4_vk_hybrid_finish_pending_uploads :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, uploaded: bool) {
	for slab in executor.pending_upload_slabs[:executor.pending_upload_count] {
		qwen4_vk_hybrid_finish_upload(executor, slab, uploaded)
	}
	executor.pending_upload_count = 0
}

@(private)
qwen4_vk_hybrid_record_pending_uploads :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.expert_upload")
	for index in 0 ..< executor.pending_upload_count {
		slab := executor.pending_upload_slabs[index]
		if slab < 0 || slab >= len(executor.slabs) {
			return .Invalid_Argument
		}
		slab_data := &executor.slabs[slab]
		if slab_data.chunk < 0 || slab_data.chunk >= len(executor.slab_pool) {
			return .Invalid_Argument
		}
		vk.cmd_trace_layer(command, int(executor.residency.slabs[slab].layer))
		qwen4_vk_hybrid_cmd_copy_raw(
			command,
			&executor.transfer_staging,
			u64(index)*executor.slab_stride,
			&executor.slab_pool[slab_data.chunk],
			slab_data.offset,
			residency_expert_total(
				&executor.residency,
				int(executor.residency.slabs[slab].layer),
				int(executor.residency.slabs[slab].expert),
			),
		)
	}
	if executor.pending_upload_count > 0 {
		qwen4_vk_hybrid_cmd_copy_end(command, false)
	}
	return .None
}

// qwen4_vk_hybrid_prefetch asks the kernel to start readahead for a payload the
// CPU tier is about to scan. `MADV_RANDOM` on the shard mapping disables
// per-fault readahead, so a 1.8 MiB expert scan otherwise faults 4 KiB at a time.
@(private)
qwen4_vk_hybrid_prefetch :: proc(data: []u8) {
	when ODIN_OS == .Linux {
		if len(data) == 0 {
			return
		}
		page := 4096
		base := uintptr(raw_data(data))
		start := base & ~(uintptr(page)-1)
		end := (base+uintptr(len(data))+uintptr(page)-1) & ~(uintptr(page)-1)
		if end <= start {
			return
		}
		_ = posix.posix_madvise(rawptr(start), c.size_t(end-start), .WILLNEED)
	}
}

// qwen4_vk_hybrid_prefetch_block warms the dense tensors of one block before the
// CPU trunk reads them. Routed expert tensors are excluded: they are 500 MiB per
// block and only the selected slices are ever touched.
@(private)
qwen4_vk_hybrid_prefetch_block :: proc(block: ^Qwen4_Block_Weights) {
	fields := reflect.struct_fields_zipped(type_of(block^))
	base := uintptr(rawptr(block))
	for field in fields {
		if field.type != type_info_of(Tensor_View) {
			continue
		}
		if len(field.name) >= 5 && field.name[len(field.name)-5:] == "_exps" {
			continue
		}
		view := (^Tensor_View)(rawptr(base+field.offset))^
		qwen4_vk_hybrid_prefetch(view.data)
	}
}

// qwen4_vk_hybrid_verify_route compares the selected route with the F32 reference
// route for the same activation: `cpu.mat_vec` over the router weights followed
// by `cpu.qwen4_moe_route`. It exists for parity diagnosis: a near-tie in the
// top-k can flip under a different summation order, and that shows up here
// before it shows up in the logits.
@(private)
qwen4_vk_hybrid_verify_route :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	input: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) {
	cfg := &executor.weights.cfg
	if cfg.expert_count > len(executor.cpu_down) || cfg.expert_count > len(executor.cpu_gate) {
		return
	}
	logits := executor.cpu_down[:cfg.expert_count]
	probabilities := executor.cpu_gate[:cfg.expert_count]
	block := &executor.weights.blocks[layer]
	if block.ffn_gate_inp.dtype == .F32 {
		cpu.mat_vec(logits, qwen4_vk_hybrid_mat_weight(block.ffn_gate_inp), input, scratch, pool)
	} else {
		qwen4_router_project_stored(logits, block.ffn_gate_inp, input, 1)
	}
	if !qwen4_vk_lora_apply_host_router(&executor.lora, layer, logits, input, 1) {
		return
	}
	top := cpu.qwen4_moe_route(
		executor.route_check_ids,
		executor.route_check_weights,
		logits,
		probabilities,
	)
	executor.counters.route_checks += 1
	// The selection order does not matter to the MoE sum, so compare sets.
	for slot in 0 ..< top {
		found := false
		for selected in executor.selected_ids_host[:top] {
			found ||= selected == u32(executor.route_check_ids[slot])
		}
		if !found {
			executor.counters.route_mismatches += 1
			return
		}
	}
}

@(private)
qwen4_vk_hybrid_run_cpu_shared :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	block: ^Qwen4_Block_Weights,
	input: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	cpu.mat_vec(executor.cpu_gate, qwen4_vk_hybrid_mat_weight(block.ffn_gate_shexp), input, scratch, pool)
	qwen4_vk_hybrid_apply_cpu_lora(executor, executor.cpu_gate, input, block.ffn_gate_shexp, 1)
	cpu.mat_vec(executor.cpu_up, qwen4_vk_hybrid_mat_weight(block.ffn_up_shexp), input, scratch, pool)
	qwen4_vk_hybrid_apply_cpu_lora(executor, executor.cpu_up, input, block.ffn_up_shexp, 1)
	cpu.swiglu(executor.cpu_swiglu, executor.cpu_gate, executor.cpu_up)
	cpu.mat_vec(executor.cpu_down, qwen4_vk_hybrid_mat_weight(block.ffn_down_shexp), executor.cpu_swiglu, scratch, pool)
	qwen4_vk_hybrid_apply_cpu_lora(executor, executor.cpu_down, executor.cpu_swiglu, block.ffn_down_shexp, 1)
	cpu.mat_vec(executor.shared_gate_host[:], qwen4_vk_hybrid_mat_weight(block.ffn_gate_inp_shexp), input, scratch, pool)
	mem.copy(executor.buffers.shared_out.mapped, raw_data(executor.cpu_down), cfg.embedding_length*size_of(f32))
	mem.copy(executor.buffers.shared_gate.mapped, raw_data(executor.shared_gate_host[:]), size_of(f32))
	return .None
}

@(private)
qwen4_vk_hybrid_mat_weight :: proc(view: Tensor_View) -> cpu.Mat_Weight {
	return {data = view.data, dtype = view.dtype, rows = view.rows, cols = view.cols}
}

// qwen4_vk_hybrid_upload_f16_as_f32 widens an f16 cache into a device f32
// region in transfer-capacity tiles (the GPU KV/indexer caches are f32).
@(private)
qwen4_vk_hybrid_upload_f16_as_f32 :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	dst_offset: u64,
	src: []u16,
) -> Qwen4_Vk_Hybrid_Error {
	capacity := executor.transfer_capacity/size_of(f32)
	if capacity <= 0 {
		return .Invalid_Argument
	}
	staging := slice.reinterpret([]f32, slice.from_ptr((^u8)(executor.transfer_staging.mapped), executor.transfer_capacity))
	for offset := 0; offset < len(src); {
		count := min(capacity, len(src)-offset)
		for index in 0 ..< count {
			staging[index] = quant.f16_to_f32(src[offset+index])
		}
		if err := vk.copy_buffer(&executor.ctx, dst, &executor.transfer_staging, u64(count)*size_of(f32), dst_offset+u64(offset)*size_of(f32), 0); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		offset += count
	}
	return .None
}

// qwen4_vk_hybrid_reset_or_upload_bytes fills `dst` with zeroes on the device
// (vkCmdFillBuffer) when the host source is all zero bytes, which is what a
// `qwen4_state_reset` leaves behind. Anything else takes the staged upload.
// Scanning the host bytes costs far less than moving them over PCIe.
@(private)
qwen4_vk_hybrid_reset_or_upload_bytes :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	dst_offset: u64,
	src: []byte,
	size: u64,
) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.state_upload")
	if size%4 == 0 && dst_offset%4 == 0 && mem.check_zero(src) {
		if err := vk.zero_buffer(&executor.ctx, dst, dst_offset, size); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		return .None
	}
	return qwen4_vk_hybrid_upload_chunked(executor, dst, dst_offset, src, size)
}

// qwen4_vk_hybrid_reset_or_upload_kv moves one layer's binary16 host K or V
// cache to the device in format `dtype`, or clears it when the host is zero.
@(private)
qwen4_vk_hybrid_reset_or_upload_kv :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	dst_offset: u64,
	src: []u16,
	dtype: quant.KV_Cache_Type,
) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.state_upload")
	cfg := &executor.weights.cfg
	dim := cfg.head_count_kv*cfg.key_length
	row_size := int(qwen4_vk_hybrid_kv_row_size(cfg, dtype))
	rows := len(src)/dim
	bytes := u64(rows*row_size)
	host := slice.to_bytes(src)
	if dtype == .Auto || dtype == .F16 || mem.check_zero(host) {
		return qwen4_vk_hybrid_reset_or_upload_bytes(executor, dst, dst_offset, host, bytes)
	}
	device, device_err := make([]u8, rows*row_size, context.temp_allocator)
	values, values_err := make([]f32, dim, context.temp_allocator)
	packed, packed_err := make([]u8, quant.kv_row_bytes(dtype, dim), context.temp_allocator)
	if device_err != nil || values_err != nil || packed_err != nil {
		return .Out_Of_Memory
	}
	for row in 0 ..< rows {
		quant.dequantize_row_f16(src[row*dim:][:dim], values)
		quant.quantize_kv_row(dtype, values, packed)
		quant.kv_row_to_device(dtype, packed, device[row*row_size:][:row_size])
	}
	return qwen4_vk_hybrid_upload_chunked(executor, dst, dst_offset, device, bytes)
}

// qwen4_vk_hybrid_reset_or_upload_f16 is the f16-history variant: an all-zero
// host cache clears the f32 device region instead of widening and uploading it.
@(private)
qwen4_vk_hybrid_reset_or_upload_f16 :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	dst: ^vk.Buffer,
	dst_offset: u64,
	src: []u16,
	element_bytes: u64,
) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.state_upload")
	if element_bytes == size_of(u16) {
		return qwen4_vk_hybrid_reset_or_upload_bytes(executor, dst, dst_offset, slice.to_bytes(src), u64(len(src))*size_of(u16))
	}
	if len(src) > 0 && dst_offset%4 == 0 && mem.check_zero(slice.to_bytes(src)) {
		if err := vk.zero_buffer(&executor.ctx, dst, dst_offset, u64(len(src))*size_of(f32)); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		return .None
	}
	return qwen4_vk_hybrid_upload_f16_as_f32(executor, dst, dst_offset, src)
}

// qwen4_vk_hybrid_sync_trunk_state uploads the bound host state's recurrent,
// KV, indexer and PLE histories into the device caches. It runs at bind time
// and whenever a sequence restarts at position zero, so a `qwen4_state_reset`
// on the host is adopted exactly (the device copies become the zeroed host
// caches again).
@(private)
qwen4_vk_hybrid_sync_trunk_state :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.sync_state")
	state := executor.trunk_bind.state
	if state == nil {
		return .Invalid_Argument
	}
	cfg := &executor.weights.cfg
	bind := &executor.trunk_bind
	max_seq := bind.max_seq
	kv_dim := cfg.head_count_kv*cfg.key_length
	idx_dim := cfg.indexer_key_length
	idx_bytes := qwen4_vk_hybrid_qsa_index_bytes(idx_dim)
	pools := max(qwen4_state_pool_count(cfg, max_seq), 1)
	conv_elems := (cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size
	rec_elems := cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size
	for layer := 0; layer < len(executor.layers); layer += 1 {
		block := &executor.weights.blocks[layer]
		layer_data := &executor.layers[layer]
		switch block.kind {
		case .Recurrent:
			conv := state.recurrent[layer].conv
			rec := state.recurrent[layer].state
			if len(conv) < conv_elems || len(rec) < rec_elems {
				return .Unsupported_Weights
			}
			if err := qwen4_vk_hybrid_reset_or_upload_bytes(
				executor,
				&bind.conv,
				u64(layer_data.rec_slot)*bind.conv_stride,
				slice.to_bytes(conv[:conv_elems]),
				u64(conv_elems)*size_of(f32),
			); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_reset_or_upload_bytes(
				executor,
				&bind.recurrent,
				u64(layer_data.rec_slot*rec_elems)*size_of(f32),
				slice.to_bytes(rec[:rec_elems]),
				u64(rec_elems)*size_of(f32),
			); err != .None {
				return err
			}
		case .Full_Attention, .Mtp:
			slot := layer_data.attn_slot
			if len(state.attention) == 0 {
				qwen4_kv_zero_layer(executor, slot, max_seq) or_return
				continue
			}
			attn := &state.attention[layer]
			if len(attn.k) < max_seq*kv_dim || len(attn.v) < max_seq*kv_dim ||
				len(attn.idx_raw) < max_seq*idx_dim || len(attn.idx_pooled) < pools*idx_dim {
				return .Unsupported_Weights
			}
			qwen4_vk_hybrid_reset_or_upload_kv(executor, &bind.k_cache, u64(slot)*bind.k_stride, attn.k[:max_seq*kv_dim], executor.cache_type_k) or_return
			qwen4_vk_hybrid_reset_or_upload_kv(executor, &bind.v_cache, u64(slot)*bind.v_stride, attn.v[:max_seq*kv_dim], executor.cache_type_v) or_return
			if err := qwen4_vk_hybrid_reset_or_upload_f16(executor, &bind.idx_raw, u64(slot)*bind.idx_raw_stride, attn.idx_raw[:max_seq*idx_dim], idx_bytes); err != .None {
				return err
			}
			if err := qwen4_vk_hybrid_reset_or_upload_f16(executor, &bind.idx_pool, u64(slot)*bind.idx_pool_stride, attn.idx_pooled[:pools*idx_dim], idx_bytes); err != .None {
				return err
			}
		}
	}
	if len(cfg.ple.layers) > 0 {
		ple := &state.ple
		if !ple.has_table || len(ple.conv_hist) == 0 || len(ple.conv_weight) == 0 {
			return .Unsupported_Weights
		}
		if err := qwen4_vk_hybrid_reset_or_upload_bytes(executor, &bind.ple_conv, 0, slice.to_bytes(ple.conv_hist), u64(len(ple.conv_hist))*size_of(f32)); err != .None {
			return err
		}
		if err := qwen4_vk_hybrid_reset_or_upload_bytes(executor, &bind.ple_conv_weight, 0, slice.to_bytes(ple.conv_weight), u64(len(ple.conv_weight))*size_of(f32)); err != .None {
			return err
		}
	}
	return .None
}

// qwen4_vk_hybrid_copy_kv_prefix copies the live prefix (`filled` rows) of
// every full-attention layer from the old packed buffers into the new ones at
// their per-layer strides, and the pooled indexer prefix beside it: forwards
// only ever write new pools, so the valid pooled keys must travel with K/V.
// Each copy is one bounded blocking transfer, so no single submission moves
// more than a transfer chunk.
@(private)
qwen4_vk_hybrid_copy_kv_prefix :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	old_k, old_v, old_idx, old_pool, new_k, new_v, new_idx, new_pool: ^vk.Buffer,
	old_k_stride, old_v_stride, old_idx_stride, old_pool_stride: u64,
	new_k_stride, new_v_stride, new_idx_stride, new_pool_stride: u64,
	old_capacity, filled: int,
) -> Qwen4_Vk_Hybrid_Error {
	vk.copy_scope("copy.kv_grow")
	if filled <= 0 || old_k.handle == 0 || new_k.handle == 0 {
		return .None
	}
	cfg := &executor.weights.cfg
	idx_row := u64(cfg.indexer_key_length)*qwen4_vk_hybrid_qsa_index_bytes(cfg.indexer_key_length)
	rows := min(u64(filled), u64(old_capacity))
	k_bytes := rows*qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_k)
	v_bytes := rows*qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_v)
	idx_bytes := rows*idx_row
	kpool := max(qwen4_state_compress_ratio(cfg), 1)
	pool_rows := min(u64(filled/kpool), u64(old_capacity/kpool))
	pool_bytes := pool_rows*idx_row
	slot: u64
	for layer in 0 ..< len(executor.layers) {
		if executor.weights.blocks[layer].kind == .Recurrent {
			continue
		}
		if err := vk.copy_buffer(&executor.ctx, new_k, old_k, k_bytes, slot*new_k_stride, slot*old_k_stride); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		if err := vk.copy_buffer(&executor.ctx, new_v, old_v, v_bytes, slot*new_v_stride, slot*old_v_stride); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		if err := vk.copy_buffer(&executor.ctx, new_idx, old_idx, idx_bytes, slot*new_idx_stride, slot*old_idx_stride); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		if pool_bytes > 0 {
			if err := vk.copy_buffer(&executor.ctx, new_pool, old_pool, pool_bytes, slot*new_pool_stride, slot*old_pool_stride); err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, err)
			}
		}
		slot += 1
	}
	return .None
}

// qwen4_vk_hybrid_vram_free reports the device-local VRAM the plan budget
// still has room for, when the driver reports usage through
// VK_EXT_memory_budget. The budget heuristic is advisory only: an unknown
// reading grows by doubling and lets the allocation itself fail honestly.
@(private)
qwen4_vk_hybrid_vram_free :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> (free: u64, known: bool) {
	if !executor.ctx.caps.memory_budget_supported {
		return 0, false
	}
	budget := vk.query_memory_budget(&executor.ctx)
	if budget.device_local_budget_bytes == 0 {
		return 0, false
	}
	if budget.device_local_budget_bytes > budget.device_local_usage_bytes {
		free = budget.device_local_budget_bytes - budget.device_local_usage_bytes
	}
	return free, true
}

// qwen4_vk_hybrid_ensure_capacity grows the bound state's physical KV
// capacity so it holds `needed` positions, copying the live prefix
// device-to-device. It runs before the first forward that crosses the
// current capacity: pending work is drained first (so the prefix copy and
// the slab release see an idle GPU), expert slab chunks are physically
// released to keep the plan budget, and the QSA descriptor ranges are
// rewritten in place. The recurrent, convolution and PLE buffers are
// capacity-independent and keep their storage. `filled` is the number of
// valid prefix rows (`state.pos` at the crossing).
@(private)
qwen4_vk_hybrid_ensure_capacity :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, needed, filled: int) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Kv)
	bind := &executor.trunk_bind
	if !bind.bound || needed <= bind.max_seq {
		return .None
	}
	if needed > executor.max_seq {
		return .Context_Exceeds_VRAM
	}
	// The GPU must be idle: the prefix copy reads the old buffers and the
	// slab chunks about to be released may only be touched by finished work.
	qwen4_vk_hybrid_wait_pending(executor) or_return
	qwen4_vk_hybrid_drain_promotions(executor) or_return
	// Destroy the lazy prefill batch workspace BEFORE shrinking slabs or
	// allocating the new KV buffers: it binds the old K buffer/capacity and
	// can hold hundreds of MiB of device-local scratch that would otherwise
	// stay alive alongside both old and new KV caches during the prefix copy.
	if executor.batch != nil {
		qwen4_vk_hybrid_batch_wait_pending(executor) or_return
		qwen4_vk_hybrid_batch_destroy(executor)
	}
	if bind.paged {
		return qwen4_kv_grow_paged(executor, needed)
	}
	old_capacity := bind.max_seq
	old_k_stride, old_v_stride, old_idx_stride, old_pool_stride := bind.k_stride, bind.v_stride, bind.idx_raw_stride, bind.idx_pool_stride
	old_sizes, old_state_bytes := qwen4_vk_hybrid_state_sizes(executor.weights, old_capacity, executor.alignment, executor.cache_type_k, executor.cache_type_v, executor.kv_kinds)
	free_bytes, known := qwen4_vk_hybrid_vram_free(executor)
	if !executor.slab_limit_pinned && executor.plan_budget_bytes > 0 {
		// On RADV, VK_EXT_memory_budget reports usage = 0, and on drivers that
		// do report usage the slab pool has not been shrunk yet. Plan against
		// `plan_budget_bytes` (which already accounts for other clients and
		// scanout headroom) minus everything staying alive during the copy.
		free_bytes = qwen4_vk_hybrid_kv_grow_free_bytes(
			executor.plan_budget_bytes,
			executor.residency.dense_bytes,
			old_state_bytes,
			executor.mtp_kv_growth_bytes,
		)
		known = true
	}
	capacity := qwen4_vk_hybrid_kv_grow_rows(old_capacity, needed, executor.max_seq, qwen4_vk_hybrid_kv_row_bytes(executor), free_bytes, known)
	new_sizes, _ := qwen4_vk_hybrid_state_sizes(executor.weights, capacity, executor.alignment, executor.cache_type_k, executor.cache_type_v)
	// Both old_* and new_* stay simultaneously alive during the prefix copy,
	// so shrink the slab pool against the full transient peak (`old + new`),
	// then restore `post_kv_ssm_bytes` once old_* is destroyed (or
	// `prev_kv_ssm_bytes` on failure).
	grow_qsa_scratch := bind.qsa_scratch.handle != 0 && new_sizes[.Qsa_Scratch].bytes > bind.qsa_scratch.size
	grow_token_list := bind.token_list.handle != 0 && new_sizes[.Token_List].bytes > bind.token_list.size
	previous_bytes: u64
	for kind in QWEN4_KV_PAGED {
		if executor.kv_kinds[kind] == .Device_Local {
			previous_bytes += old_sizes[kind].bytes
		}
	}
	if grow_qsa_scratch {
		previous_bytes = saturating_add(previous_bytes, bind.qsa_scratch.size)
	}
	if grow_token_list {
		previous_bytes = saturating_add(previous_bytes, bind.token_list.size)
	}
	prev_kv_ssm_bytes := executor.residency.kv_ssm_bytes
	post_kv_ssm_bytes := qwen4_kv_plan_bytes(executor, capacity)
	peak_kv_ssm_bytes := saturating_add(post_kv_ssm_bytes, previous_bytes)
	shrunk := false
	if peak_kv_ssm_bytes > prev_kv_ssm_bytes && !executor.slab_limit_pinned {
		executor.residency.kv_ssm_bytes = peak_kv_ssm_bytes
		_, shrink_err := qwen4_vk_hybrid_shrink_slab_pool(executor, executor.plan_budget_bytes)
		if shrink_err != .None {
			executor.residency.kv_ssm_bytes = prev_kv_ssm_bytes
			return shrink_err
		}
		shrunk = true
	}
	restore_on_fail :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, shrunk: bool, prev_kv_ssm_bytes: u64) {
		if !shrunk {
			return
		}
		executor.residency.kv_ssm_bytes = prev_kv_ssm_bytes
		qwen4_vk_hybrid_regrow_slab_pool(executor)
	}
	// New packed buffers; old ones stay alive until the prefix is copied.
	// Any failure below destroys every temporary and keeps the accounting
	// balanced (sizes are captured before destruction zeroes the structs).
	new_k, new_v, new_idx, new_pool, new_qsa_scratch, new_token_list: vk.Buffer
	discard_new :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, buffers: ..^vk.Buffer) {
		for buffer in buffers {
			size := buffer.kind == .Device_GTT ? 0 : buffer.size
			vk.destroy_buffer(&executor.ctx, buffer)
			executor.vram_accounted_bytes -= min(executor.vram_accounted_bytes, size)
		}
	}
	usage := vulkan.BufferUsageFlags{.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST}
	if err := qwen4_vk_hybrid_create_buffer(executor, &new_k, new_sizes[.K].bytes, executor.kv_kinds[.K], usage); err != .None {
		restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &new_v, new_sizes[.V].bytes, executor.kv_kinds[.V], usage); err != .None {
		discard_new(executor, &new_k)
		restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &new_idx, new_sizes[.Index_Raw].bytes, executor.kv_kinds[.Index_Raw], usage); err != .None {
		discard_new(executor, &new_k, &new_v)
		restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return err
	}
	if err := qwen4_vk_hybrid_create_buffer(executor, &new_pool, new_sizes[.Index_Pool].bytes, executor.kv_kinds[.Index_Pool], usage); err != .None {
		discard_new(executor, &new_k, &new_v, &new_idx)
		restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return err
	}
	if grow_qsa_scratch {
		if err := qwen4_vk_hybrid_create_buffer(executor, &new_qsa_scratch, new_sizes[.Qsa_Scratch].bytes, .Device_Local, usage); err != .None {
			discard_new(executor, &new_k, &new_v, &new_idx, &new_pool)
			restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
			return err
		}
	}
	if grow_token_list {
		if err := qwen4_vk_hybrid_create_buffer(executor, &new_token_list, new_sizes[.Token_List].bytes, .Device_Local, usage); err != .None {
			discard_new(executor, &new_k, &new_v, &new_idx, &new_pool, &new_qsa_scratch)
			restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
			return err
		}
	}
	// Zero the tails so unwritten rows read as empty caches; the live
	// prefix (including the pooled indexer keys) is copied over them next.
	if err := vk.zero_buffer(&executor.ctx, &new_k); err != .None {
		discard_new(executor, &new_k, &new_v, &new_idx, &new_pool, &new_qsa_scratch, &new_token_list)
		restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	if err := vk.zero_buffer(&executor.ctx, &new_v); err != .None {
		discard_new(executor, &new_k, &new_v, &new_idx, &new_pool, &new_qsa_scratch, &new_token_list)
		restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	if err := vk.zero_buffer(&executor.ctx, &new_idx); err != .None {
		discard_new(executor, &new_k, &new_v, &new_idx, &new_pool, &new_qsa_scratch, &new_token_list)
		restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	if err := vk.zero_buffer(&executor.ctx, &new_pool); err != .None {
		discard_new(executor, &new_k, &new_v, &new_idx, &new_pool, &new_qsa_scratch, &new_token_list)
		restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	if grow_qsa_scratch {
		if err := vk.zero_buffer(&executor.ctx, &new_qsa_scratch); err != .None {
			discard_new(executor, &new_k, &new_v, &new_idx, &new_pool, &new_qsa_scratch, &new_token_list)
			restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	if grow_token_list {
		if err := vk.zero_buffer(&executor.ctx, &new_token_list); err != .None {
			discard_new(executor, &new_k, &new_v, &new_idx, &new_pool, &new_qsa_scratch, &new_token_list)
			restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	if copy_err := qwen4_vk_hybrid_copy_kv_prefix(
		executor, &bind.k_cache, &bind.v_cache, &bind.idx_raw, &bind.idx_pool, &new_k, &new_v, &new_idx, &new_pool,
		old_k_stride, old_v_stride, old_idx_stride, old_pool_stride,
		new_sizes[.K].stride, new_sizes[.V].stride, new_sizes[.Index_Raw].stride, new_sizes[.Index_Pool].stride,
		old_capacity, filled,
	); copy_err != .None {
		discard_new(executor, &new_k, &new_v, &new_idx, &new_pool, &new_qsa_scratch, &new_token_list)
		restore_on_fail(executor, shrunk, prev_kv_ssm_bytes)
		return copy_err
	}
	// Capture sizes before destruction zeroes the handles' accounting.
	discard_new(executor, &bind.k_cache, &bind.v_cache, &bind.idx_raw, &bind.idx_pool)
	if grow_qsa_scratch {
		discard_new(executor, &bind.qsa_scratch)
		bind.qsa_scratch = new_qsa_scratch
	}
	if grow_token_list {
		discard_new(executor, &bind.token_list)
		bind.token_list = new_token_list
		bind.list_stride = new_sizes[.Token_List].stride
	}
	if shrunk {
		executor.residency.kv_ssm_bytes = post_kv_ssm_bytes
		qwen4_vk_hybrid_regrow_slab_pool(executor)
	}
	bind.k_cache = new_k
	bind.v_cache = new_v
	bind.idx_raw = new_idx
	bind.idx_pool = new_pool
	bind.k_stride = new_sizes[.K].stride
	bind.v_stride = new_sizes[.V].stride
	bind.idx_raw_stride = new_sizes[.Index_Raw].stride
	bind.idx_pool_stride = new_sizes[.Index_Pool].stride
	bind.max_seq = capacity
	// Rewrite the QSA descriptor ranges in place: the sets keep their
	// allocation, only the K/V/indexer/scratch/list windows move. In the
	// 16-binding set K is 5, V is 6, the raw indexer keys are 8 (7 is the
	// indexer's query buffer, untouched), the pooled keys are 11, scratch is
	// 12, and the compact token list is 13.
	for layer in 0 ..< len(executor.layers) {
		block := &executor.weights.blocks[layer]
		if block.kind == .Recurrent {
			continue
		}
		layer_data := &executor.layers[layer]
		slot := u64(layer_data.attn_slot)
		kv_ranges := [2]vk.Buffer_Range{
			{buffer = &bind.k_cache, offset = slot*bind.k_stride, size = new_sizes[.K].layer_bytes},
			{buffer = &bind.v_cache, offset = slot*bind.v_stride, size = new_sizes[.V].layer_bytes},
		}
		if err := vk.update_descriptor_ranges(&executor.ctx, layer_data.qsa_set, kv_ranges[:], 5); err != .None {
			bind.poisoned = true
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		idx_ranges := [1]vk.Buffer_Range{
			{buffer = &bind.idx_raw, offset = slot*bind.idx_raw_stride, size = new_sizes[.Index_Raw].layer_bytes},
		}
		if err := vk.update_descriptor_ranges(&executor.ctx, layer_data.qsa_set, idx_ranges[:], 8); err != .None {
			bind.poisoned = true
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		pool_ranges := [1]vk.Buffer_Range{
			{buffer = &bind.idx_pool, offset = slot*bind.idx_pool_stride, size = new_sizes[.Index_Pool].layer_bytes},
		}
		if err := vk.update_descriptor_ranges(&executor.ctx, layer_data.qsa_set, pool_ranges[:], 11); err != .None {
			bind.poisoned = true
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		if grow_qsa_scratch {
			scratch_ranges := [1]vk.Buffer_Range{
				{buffer = &bind.qsa_scratch},
			}
			if err := vk.update_descriptor_ranges(&executor.ctx, layer_data.qsa_set, scratch_ranges[:], 12); err != .None {
				bind.poisoned = true
				return qwen4_vk_hybrid_vk_failure(executor, err)
			}
		}
		if grow_token_list {
			list_ranges := [1]vk.Buffer_Range{
				{buffer = &bind.token_list, offset = slot*bind.list_stride, size = new_sizes[.Token_List].layer_bytes},
			}
			if err := vk.update_descriptor_ranges(&executor.ctx, layer_data.qsa_set, list_ranges[:], 13); err != .None {
				bind.poisoned = true
				return qwen4_vk_hybrid_vk_failure(executor, err)
			}
		}
	}
	return .None
}

// qwen4_vk_hybrid_bind_trunk makes `state`'s caches the device ones,
// allocating the packed device buffers and their GDN/QSA/PLE descriptor sets
// on first use (or when the state or its length changes) and uploading the
// host contents. `force_sync` re-uploads without reallocating, which is the
// position-zero restart path. Per-layer recurrent/attention slots are stamped
// into the layer table for the record passes.
@(private)
qwen4_vk_hybrid_bind_trunk :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	force_sync: bool,
) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Kv)
	executor.verify_epoch += 1
	if !executor.trunk_enabled || state == nil {
		return .Unsupported_Weights
	}
	cfg := &executor.weights.cfg
	hidden := cfg.hc_count*cfg.embedding_length
	if state.max_seq <= 0 || len(state.recurrent) != cfg.trunk_block_count ||
		len(state.attention) != 0 && len(state.attention) != cfg.trunk_block_count || len(state.res_hc) < hidden {
		return .Invalid_Argument
	}
	if state.max_seq > executor.max_seq {
		return .Context_Exceeds_VRAM
	}
	bind := &executor.trunk_bind
	if bind.poisoned && !force_sync {
		return .Invalid_Argument
	}
	qwen4_vk_hybrid_wait_pending(executor) or_return
	qwen4_vram_rebalance(executor) or_return
	if force_sync || (bind.bound && bind.state != state) {
		qwen4_vk_hybrid_drain_promotions(executor) or_return
		if executor.batch != nil {
			executor.batch.prefill_budgets = {}
			executor.batch.qsa_slice_work = 0
		}
	}
	if bind.bound && bind.state == state {
		// A position-zero restart re-uploads the host state into the existing
		// physical caches. Resetting them to the initial capacity here would
		// throw away a grown KV cache and hand the freed VRAM back to the slab
		// pool, whose chunks were already physically released.
		if force_sync && bind.max_seq <= state.max_seq {
			if bind.paged {
				qwen4_kv_release_pages(executor) or_return
			}
			sync_err := qwen4_vk_hybrid_sync_trunk_state(executor)
			bind.poisoned = sync_err != .None
			return sync_err
		}
		if bind.max_seq == state.max_seq {
			return .None
		}
		if state.max_seq > bind.max_seq && !force_sync {
			// Same state, larger logical ceiling (a caller that rebuilt the state
			// for a bigger context): keep the device prefix and grow the caches
			// to the physical capacity the initial-bind rule would choose. The
			// host caches were rebuilt empty beside the live device prefix, so
			// only the device copy is authoritative from here on.
			if grow_err := qwen4_vk_hybrid_ensure_capacity(executor, qwen4_vk_hybrid_kv_initial_rows(state.max_seq, executor.kv_initial_rows), state.pos); grow_err != .None {
				bind.poisoned = true
				return grow_err
			}
			return .None
		}
	}
	// Validate the host caches before dropping any currently bound state.
	kv_dim := cfg.head_count_kv*cfg.key_length
	idx_dim := cfg.indexer_key_length
	pools := max(qwen4_state_pool_count(cfg, state.max_seq), 1)
	conv_elems := (cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size
	rec_elems := cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size
	for layer in 0 ..< cfg.trunk_block_count {
		block := &executor.weights.blocks[layer]
		switch block.kind {
		case .Recurrent:
			if len(state.recurrent[layer].conv) < conv_elems || len(state.recurrent[layer].state) < rec_elems {
				return .Unsupported_Weights
			}
		case .Full_Attention, .Mtp:
			if len(state.attention) == 0 {
				continue
			}
			attn := &state.attention[layer]
			if len(attn.k) < state.max_seq*kv_dim || len(attn.v) < state.max_seq*kv_dim ||
				len(attn.idx_raw) < state.max_seq*idx_dim || len(attn.idx_pooled) < pools*idx_dim {
				return .Unsupported_Weights
			}
		}
		if block.has_ple {
			ple := &state.ple
			if !ple.has_table || len(ple.conv_weight) != hidden*cfg.ple.conv_kernel ||
				len(ple.conv_hist) != (cfg.ple.conv_kernel-1)*cfg.ple.ngram_size*hidden {
				return .Unsupported_Weights
			}
		}
	}

	qwen4_vk_hybrid_destroy_bind_buffers(executor)
	bind = &executor.trunk_bind
	// Physical capacity: the initial window, never the whole logical ceiling.
	capacity := qwen4_vk_hybrid_kv_initial_rows(state.max_seq, executor.kv_initial_rows)
	sizes, _ := qwen4_vk_hybrid_state_sizes(executor.weights, capacity, executor.alignment, executor.cache_type_k, executor.cache_type_v)
	paged := qwen4_kv_page_sizes(executor, &sizes)
	conv_layer := sizes[.Conv].layer_bytes
	k_layer := sizes[.K].layer_bytes
	idx_raw_layer := sizes[.Index_Raw].layer_bytes
	idx_pool_layer := sizes[.Index_Pool].layer_bytes
	list_layer := sizes[.Token_List].layer_bytes
	bind.conv_stride = sizes[.Conv].stride
	bind.k_stride = sizes[.K].stride
	bind.v_stride = sizes[.V].stride
	bind.idx_raw_stride = sizes[.Index_Raw].stride
	bind.idx_pool_stride = sizes[.Index_Pool].stride
	bind.list_stride = sizes[.Token_List].stride

	rec_count := 0
	attn_count := 0
	for layer in 0 ..< cfg.trunk_block_count {
		layer_data := &executor.layers[layer]
		if executor.weights.blocks[layer].kind == .Recurrent {
			layer_data.rec_slot = rec_count
			rec_count += 1
		} else {
			layer_data.attn_slot = attn_count
			attn_count += 1
		}
	}
	buffers := [Qwen4_Vk_State_Buffer]^vk.Buffer{
		.Recurrent   = &bind.recurrent,
		.Conv        = &bind.conv,
		.K           = &bind.k_cache,
		.V           = &bind.v_cache,
		.Index_Raw   = &bind.idx_raw,
		.Index_Pool  = &bind.idx_pool,
		.Qsa_Scratch = &bind.qsa_scratch,
		.Token_List  = &bind.token_list,
		.Ple_Conv    = &bind.ple_conv,
		.Ple_Weight  = &bind.ple_conv_weight,
	}
	for buffer, kind in buffers {
		if sizes[kind].bytes == 0 {
			continue
		}
		if paged && kind in QWEN4_KV_PAGED {
			vk_err: vk.Vk_Error
			buffer^, vk_err = vk.create_unbacked_buffer(&executor.ctx, sizes[kind].bytes, executor.kv_kinds[kind])
			if vk_err != .None {
				qwen4_vk_hybrid_destroy_bind_buffers(executor)
				return qwen4_vk_hybrid_vk_failure(executor, vk_err)
			}
			continue
		}
		usage := vulkan.BufferUsageFlags{.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST}
		if kind == .Ple_Weight {
			usage -= {.TRANSFER_SRC}
		}
		if err := qwen4_vk_hybrid_create_buffer(executor, buffer, sizes[kind].bytes, executor.kv_kinds[kind], usage); err != .None {
			qwen4_vk_hybrid_destroy_bind_buffers(executor)
			return err
		}
	}
	bind.state = state
	if paged {
		bind.paged = true
		bind.pages = make([dynamic]Qwen4_Kv_Page, executor.allocator)
		if err := qwen4_kv_add_page(executor, capacity); err != .None {
			qwen4_vk_hybrid_destroy_bind_buffers(executor)
			return err
		}
	}
	bind.max_seq = capacity

	tb := &executor.trunk_buffers
	for layer in 0 ..< cfg.trunk_block_count {
		block := &executor.weights.blocks[layer]
		layer_data := &executor.layers[layer]
		tw := &layer_data.trunk_weights
		if block.kind == .Recurrent {
			ranges := [10]vk.Buffer_Range{
				{buffer = &tb.gdn_conv_input},
				{buffer = &bind.conv, offset = u64(layer_data.rec_slot)*bind.conv_stride, size = conv_layer},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Conv_Weight)]},
				{buffer = &tb.gdn_beta_alpha},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_A)]},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Dt_Bias)]},
				{buffer = &bind.recurrent},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Norm)]},
				{buffer = &tb.gdn_out},
				// Snapshot slot: never written (snapshot_enabled = 0), bound
				// over one layer's state so the range is valid.
				{buffer = &bind.recurrent, size = u64(rec_elems)*size_of(f32)},
			}
			if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.gdn, &layer_data.gdn_set, ranges[:]); err != .None {
				qwen4_vk_hybrid_destroy_bind_buffers(executor)
				return err
			}
		} else {
			slot := u64(layer_data.attn_slot)
			ranges := [16]vk.Buffer_Range{
				{buffer = &tb.q_packed},
				{buffer = &tb.k_buf},
				{buffer = &tb.v_buf},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Q_Norm)]},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_K_Norm)]},
				{buffer = &bind.k_cache, offset = slot*bind.k_stride, size = k_layer},
				{buffer = &bind.v_cache, offset = slot*bind.v_stride, size = sizes[.V].layer_bytes},
				{buffer = &tb.idx_q_buf},
				{buffer = &bind.idx_raw, offset = slot*bind.idx_raw_stride, size = idx_raw_layer},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Iq_Norm)]},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Ik_Norm)]},
				{buffer = &bind.idx_pool, offset = slot*bind.idx_pool_stride, size = idx_pool_layer},
				{buffer = &bind.qsa_scratch},
				{buffer = &bind.token_list, offset = slot*bind.list_stride, size = list_layer},
				{buffer = &tb.attn_out_buf},
				{buffer = &tb.idx_k_buf},
			}
			if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.qsa, &layer_data.qsa_set, ranges[:]); err != .None {
				qwen4_vk_hybrid_destroy_bind_buffers(executor)
				return err
			}
		}
		if block.has_ple {
			ranges := [13]vk.Buffer_Range{
				{buffer = &tb.res_hc},
				{buffer = &tb.ple_key_buf},
				{buffer = &tb.ple_val_buf},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Norm_Key)]},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Norm_Query)]},
				{buffer = &tb.ple_gated},
				{buffer = &tb.ple_gates},
				{buffer = &tw[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Norm_Conv)]},
				{buffer = &bind.ple_conv_weight},
				{buffer = &bind.ple_conv},
				// Operation 2 writes hidden + gated + conv back over the
				// residual: the output binding aliases `res_hc` itself
				// (each lane reads its own channel before writing it).
				{buffer = &tb.res_hc},
				{buffer = &tb.ple_normalized},
				{buffer = &tb.res_hc},
			}
			if err := qwen4_vk_hybrid_make_static_set(executor, &executor.pipelines.ple, &layer_data.ple_set, ranges[:]); err != .None {
				qwen4_vk_hybrid_destroy_bind_buffers(executor)
				return err
			}
		}
	}
	bind.bound = true
	sync_err := qwen4_vk_hybrid_sync_trunk_state(executor)
	bind.poisoned = sync_err != .None
	return sync_err
}

// qwen4_vk_hybrid_cmd_copy_begin orders preceding compute writes before the
// recorded transfers that follow.
@(private)
qwen4_vk_hybrid_cmd_copy_begin :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE, .SHADER_READ, .SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ, .TRANSFER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER, .COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &barrier, 0, nil, 0, nil)
}

@(private)
qwen4_vk_hybrid_cmd_copy_raw :: proc(
	command: ^vk.Command,
	src: ^vk.Buffer,
	src_offset: u64,
	dst: ^vk.Buffer,
	dst_offset: u64,
	size: u64,
) {
	region := vulkan.BufferCopy{
		srcOffset = vulkan.DeviceSize(src.base+src_offset),
		dstOffset = vulkan.DeviceSize(dst.base+dst_offset),
		size      = vulkan.DeviceSize(size),
	}
	vk.gpu_zone(command.ctx, command.buffer, "copy", size)
	vulkan.CmdCopyBuffer(command.buffer, src.handle, dst.handle, 1, &region)
}

// qwen4_vk_hybrid_cmd_copy_end publishes recorded transfers to compute
// shaders, or to the host when the destination is a readback slot.
@(private)
qwen4_vk_hybrid_cmd_copy_end :: proc(command: ^vk.Command, to_host: bool) {
	if to_host {
		vk.cmd_barrier_host_read(command)
		return
	}
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &barrier, 0, nil, 0, nil)
}

@(private)
QWEN4_VK_HC_DUAL_NORM :: u32(6)
@(private)
QWEN4_VK_HC_INJECT_NORM :: u32(7)

// qwen4_vk_hybrid_hc_pipeline picks the 256-thread `hc_norm` kernel for the
// per-stream RMSNorm operations (0, 6, 7, 8) on rows of whole vec4s, and the
// 64-thread `hc` kernel otherwise.
@(private)
qwen4_vk_hybrid_hc_pipeline :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, operation: u32) -> ^vk.Compute_Pipeline {
	norm := operation == 0 || operation == QWEN4_VK_HC_DUAL_NORM || operation == QWEN4_VK_HC_INJECT_NORM || operation == 8
	if norm && executor.weights.cfg.embedding_length%4 == 0 && executor.pipelines.hc_norm.pipeline != 0 {
		return &executor.pipelines.hc_norm
	}
	return &executor.pipelines.hc
}

@(private)
qwen4_vk_hybrid_dispatch_hc :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	operation: u32,
	low_rank: u32,
	groups: u32,
) {
	cfg := &executor.weights.cfg
	pipeline := qwen4_vk_hybrid_hc_pipeline(executor, operation)
	params := Qwen4_Vk_Hybrid_Hc_Params{
		operation = operation,
		streams   = u32(cfg.hc_count),
		width     = u32(cfg.embedding_length),
		low_rank  = low_rank,
		eps       = cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	qwen4_trace_hc(command, cfg, int(operation), int(low_rank), 1)
	vk.cmd_dispatch(command, groups)
}

// qwen4_vk_hybrid_dispatch_hc_fused records one fused HC stage. Only modes
// 1 (post-mix inject) and 2 (expand) are ever dispatched: the projections
// in mode 0's pre-mix are far too serial for one workgroup and always run
// through the multi-CU GEMVs instead.
@(private)
qwen4_vk_hybrid_dispatch_hc_fused :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	mode: u32,
) {
	cfg := &executor.weights.cfg
	pipeline := &executor.pipelines.hc_fused
	params := Qwen4_Vk_Hybrid_Hc_Fused_Params{
		mode     = mode,
		streams  = u32(cfg.hc_count),
		width    = u32(cfg.embedding_length),
		low_rank = u32(cfg.hc_low_rank),
		eps      = cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	qwen4_trace_hc_fused(command, cfg, int(mode), 1)
	vk.cmd_dispatch(command, 1, (params.width+255)/256)
}

// Qwen4_Vk_Hybrid_Hc_Mixer identifies which HC mixer's linear projections a
// LoRA delta targets: the attention or FFN mixer of a trunk block, or the
// final output mixer whose projections are global tensors.
@(private)
Qwen4_Vk_Hybrid_Hc_Mixer :: enum u8 {
	Attn,
	Ffn,
	Head,
}

@(private)
Qwen4_Vk_Hybrid_Hc_LoRA_State :: struct {
	active:     bool,
	down:       bool,
	inject:     bool,
	fused_down: bool,
	up:         bool,
}

@(private)
qwen4_vk_hybrid_hc_lora_state :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	kind: Qwen4_Vk_Hybrid_Hc_Mixer,
	layer: int,
) -> Qwen4_Vk_Hybrid_Hc_LoRA_State {
	if executor == nil || !qwen4_vk_hybrid_lora_active(executor) {
		return {}
	}
	if kind == .Head {
		down := qwen4_vk_lora_output_hc_down_active(&executor.lora)
		up := qwen4_vk_lora_output_hc_up_active(&executor.lora)
		return Qwen4_Vk_Hybrid_Hc_LoRA_State{active = down || up, down = down, up = up}
	}
	if layer < 0 || layer >= len(executor.layers) {
		return {}
	}
	down_target := Qwen4_LoRA_Target.Hc_Attn_Down
	inject_target := Qwen4_LoRA_Target.Hc_Attn_Inject
	fused_target := Qwen4_LoRA_Target.Hc_Attn_Down_Inject
	up_target := Qwen4_LoRA_Target.Hc_Attn_Up
	if kind == .Ffn {
		down_target = .Hc_Ffn_Down
		inject_target = .Hc_Ffn_Inject
		fused_target = .Hc_Ffn_Down_Inject
		up_target = .Hc_Ffn_Up
	}
	state := Qwen4_Vk_Hybrid_Hc_LoRA_State{}
	state.down = qwen4_vk_lora_target_active(&executor.lora, layer, down_target)
	state.inject = qwen4_vk_lora_target_active(&executor.lora, layer, inject_target)
	state.fused_down = qwen4_vk_lora_target_active(&executor.lora, layer, fused_target)
	state.up = qwen4_vk_lora_target_active(&executor.lora, layer, up_target)
	state.active = state.down || state.inject || state.fused_down || state.up
	return state
}

@(private)
qwen4_vk_hybrid_apply_hc_down_lora_decode :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	kind: Qwen4_Vk_Hybrid_Hc_Mixer,
	layer: int,
	state: Qwen4_Vk_Hybrid_Hc_LoRA_State,
	low_rank, down_rows: int,
) -> Qwen4_Vk_Hybrid_Error {
	if !state.down && !state.inject && !state.fused_down {
		return .None
	}
	tb := &executor.trunk_buffers
	hidden := executor.weights.cfg.hc_count*executor.weights.cfg.embedding_length
	if kind == .Head {
		if err := qwen4_vk_lora_apply_output_hc(
			&executor.lora, command, .Down,
			&tb.normed_down, 0, hidden,
			&tb.proj, 0, down_rows, 1,
		); err != .None {
			return .Invalid_Argument
		}
		return .None
	}
	down_target := Qwen4_LoRA_Target.Hc_Attn_Down
	inject_target := Qwen4_LoRA_Target.Hc_Attn_Inject
	fused_target := Qwen4_LoRA_Target.Hc_Attn_Down_Inject
	if kind == .Ffn {
		down_target = .Hc_Ffn_Down
		inject_target = .Hc_Ffn_Inject
		fused_target = .Hc_Ffn_Down_Inject
	}
	if state.fused_down {
		if err := qwen4_vk_lora_apply(
			&executor.lora, command, layer, fused_target,
			&tb.normed_down, 0, hidden,
			&tb.proj, 0, down_rows, 1,
		); err != .None {
			return .Invalid_Argument
		}
		return .None
	}
	if state.down {
		if err := qwen4_vk_lora_apply(
			&executor.lora, command, layer, down_target,
			&tb.normed_down, 0, hidden,
			&tb.proj, 0, down_rows, 1,
		); err != .None {
			return .Invalid_Argument
		}
	}
	if state.inject {
		if err := qwen4_vk_lora_apply(
			&executor.lora, command, layer, inject_target,
			&tb.normed_down, 0, hidden,
			&tb.proj, u64(low_rank)*size_of(f32), down_rows, 1,
		); err != .None {
			return .Invalid_Argument
		}
	}
	return .None
}

@(private)
qwen4_vk_hybrid_apply_hc_up_lora_decode :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	kind: Qwen4_Vk_Hybrid_Hc_Mixer,
	layer: int,
	state: Qwen4_Vk_Hybrid_Hc_LoRA_State,
	low_rank: int,
) -> Qwen4_Vk_Hybrid_Error {
	if !state.up {
		return .None
	}
	cfg := &executor.weights.cfg
	tb := &executor.trunk_buffers
	hidden := cfg.hc_count*cfg.embedding_length
	if kind == .Head {
		if err := qwen4_vk_lora_apply_output_hc(
			&executor.lora, command, .Up,
			&tb.proj, 0, low_rank,
			&tb.gate, 0, hidden, 1,
		); err != .None {
			return .Invalid_Argument
		}
		return .None
	}
	target := Qwen4_LoRA_Target.Hc_Attn_Up
	if kind == .Ffn {
		target = .Hc_Ffn_Up
	}
	if err := qwen4_vk_lora_apply(
		&executor.lora, command, layer, target,
		&tb.proj, 0, low_rank,
		&tb.gate, 0, hidden, 1,
	); err != .None {
		return .Invalid_Argument
	}
	return .None
}

// qwen4_vk_hybrid_record_hc_premix records one HC pre-mix into `mixed_out`
// (bound into the sets). The fused path runs two dispatches: a down projection
// that injects and normalizes the residual while it reads it, and an up
// projection fused with the gated stream mix that stores the injected residual
// and the inject logits. The caller makes `res_hc` and `proj` visible. When the
// stored weight format has no fused kernel or an HC linear LoRA target is active for this mixer, it falls back to the dual
// RMSNorm, down GEMV, low-rank SiLU, up GEMV and mix so the delta can be added
// before the stream-mixing activations.
@(private)
qwen4_vk_hybrid_record_hc_premix :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	sets: Qwen4_Vk_Hybrid_Hc_Sets,
	down_set: vulkan.DescriptorSet,
	up_set: vulkan.DescriptorSet,
	down_kernel: Qwen4_Vk_Hybrid_Gemv,
	up_kernel: Qwen4_Vk_Hybrid_Gemv,
	down_rows: int,
	inject := false,
	kind: Qwen4_Vk_Hybrid_Hc_Mixer = .Attn,
	layer: int = 0,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	tb := &executor.trunk_buffers
	streams := cfg.hc_count
	width := cfg.embedding_length
	hidden := streams*width
	low_rank := cfg.hc_low_rank
	if executor.fitq_vk != nil && kind != .Head {
		fl := &executor.fitq_vk.layers[layer]
		down_ref := fl.hc_attn_down if kind == .Attn else fl.hc_ffn_down
		up_ref := fl.hc_attn_up if kind == .Attn else fl.hc_ffn_up
		return qwen4_vk_fitq_record_hc_premix(executor, command, layer, kind, down_ref, up_ref, inject)
	}
	lora_state := qwen4_vk_hybrid_hc_lora_state(executor, kind, layer)
	if !lora_state.active && sets.fused_down != 0 && sets.fused_up != 0 {
		down_params, down_plan, down_ok := qwen4_vk_hybrid_gemv_plan(
			down_kernel, down_rows, hidden, 0,
			executor.ctx.caps.max_compute_workgroup_count,
			executor.gemv_lanes_dense[down_kernel]-1,
			executor.ctx.caps.subgroup_size,
		)
		if !down_ok {
			return .Unsupported_Weights
		}
		down_pipe := &executor.pipelines.hc_premix_down[down_kernel]
		down := Qwen4_Vk_Hybrid_Hc_Premix_Down_Params{
			inject     = u32(inject),
			width      = u32(width),
			low_rank   = u32(low_rank),
			rows       = u32(down_rows),
			lanes_log2 = down_params.lanes_per_row_log2,
		}
		vk.cmd_bind_pipeline(command, down_pipe)
		qwen4_vk_hybrid_bind_set(command, down_pipe, sets.fused_down)
		vk.cmd_push_constants(command, down_pipe, &down, u32(size_of(down)))
		qwen4_trace_matrix(command, down_kernel, down_rows, hidden, 1)
		// The kernel has no single-row variant, so F32 uses four rows as well.
		down_groups := u32((down_rows+15)/16) if down_kernel == .F32 else (down_plan.groups[0]+3)/4
		vk.cmd_dispatch(command, u32(streams), down_groups)
		vk.cmd_barrier_compute(command)

		up_params, up_plan, up_ok := qwen4_vk_hybrid_gemv_plan(
			up_kernel, hidden, low_rank, 0,
			executor.ctx.caps.max_compute_workgroup_count,
			executor.gemv_lanes_dense[up_kernel]-1,
			executor.ctx.caps.subgroup_size,
		)
		if !up_ok {
			return .Unsupported_Weights
		}
		_ = up_plan
		up_log2 := 6 if up_kernel == .F32 else int(up_params.lanes_per_row_log2 & 31)
		channels_per_wg := 64 >> u32(up_log2)
		groups := (width + int(channels_per_wg)-1)/int(channels_per_wg)
		if groups <= 0 || (executor.ctx.caps.max_compute_workgroup_count[0] != 0 &&
		   u32(groups) > executor.ctx.caps.max_compute_workgroup_count[0]) {
			return .Unsupported_Weights
		}
		up_pipe := &executor.pipelines.hc_premix_up[up_kernel]
		up := Qwen4_Vk_Hybrid_Hc_Premix_Up_Params{
			inject     = u32(inject),
			width      = u32(width),
			low_rank   = u32(low_rank),
			lanes_log2 = up_params.lanes_per_row_log2,
			logits     = u32(down_rows > low_rank),
			eps        = cfg.rms_epsilon,
		}
		vk.cmd_bind_pipeline(command, up_pipe)
		qwen4_vk_hybrid_bind_set(command, up_pipe, sets.fused_up)
		vk.cmd_push_constants(command, up_pipe, &up, u32(size_of(up)))
		qwen4_trace_matrix(command, up_kernel, hidden, low_rank, 1)
		vk.cmd_dispatch(command, u32(groups), 1)
		return .None
	}
	qwen4_vk_hybrid_dispatch_hc(executor, command, sets.norm, QWEN4_VK_HC_INJECT_NORM if inject else QWEN4_VK_HC_DUAL_NORM, u32(low_rank), u32(streams))
	// The norm writes the down GEMV's input row (and, when injecting, the
	// residual it just read); the mix reads its second row much later,
	// behind the up barrier below.
	normed := [3]^vk.Buffer{&tb.normed_down, &tb.normed_mix, &tb.res_hc}
	qwen4_vk_hybrid_barrier_compute_buffers(command, normed[:(inject ? 3 : 2)])
	low_rank_lora := lora_state.down || lora_state.fused_down
	fused_silu := !low_rank_lora && qwen4_vk_hybrid_gemv_supports_fused_silu(down_kernel, low_rank)
	if err := qwen4_vk_hybrid_dispatch_gemv(
		executor, command, down_kernel, down_set, down_rows, hidden, 0,
		low_rank if fused_silu else 0,
	); err != .None {
		return err
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.proj})
	if err := qwen4_vk_hybrid_apply_hc_down_lora_decode(
		executor, command, kind, layer, lora_state, low_rank, down_rows,
	); err != .None {
		return err
	}
	if lora_state.down || lora_state.inject || lora_state.fused_down {
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.proj})
	}
	if !fused_silu {
		pipeline := &executor.pipelines.swiglu
		params := Qwen4_Vk_Hybrid_SwiGLU_Params{count = u32(low_rank)}
		vk.cmd_bind_pipeline(command, pipeline)
		qwen4_vk_hybrid_bind_set(command, pipeline, executor.hc_silu_set)
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		vk.cmd_describe_dispatch(command, cols = u32(low_rank), bytes = u64(low_rank)*12)
		vk.cmd_dispatch(command, u32((low_rank+63)/64))
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.proj})
	}
	if err := qwen4_vk_hybrid_dispatch_gemv(executor, command, up_kernel, up_set, hidden, low_rank, 0); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_apply_hc_up_lora_decode(executor, command, kind, layer, lora_state, low_rank); err != .None {
		return err
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.gate, &tb.normed_mix, &tb.proj, &tb.res_hc})
	qwen4_vk_hybrid_dispatch_hc(executor, command, sets.mix, 2, 1, u32((width+63)/64))
	return .None
}

// qwen4_vk_hybrid_record_gdn records one Gated DeltaNet mixer: the merged
// QKVZ projection and beta/alpha projection, the fused trunk recurrence,
// and the output projection into the shared layer-output buffer.
@(private)
qwen4_vk_hybrid_record_gdn :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	if executor.fitq_vk != nil {
		return qwen4_vk_fitq_record_gdn(executor, command, layer)
	}
	cfg := &executor.weights.cfg
	layer_data := &executor.layers[layer]
	tb := &executor.trunk_buffers
	bind := &executor.trunk_bind
	qk_dim := cfg.head_count*cfg.ssm_state_size
	v_dim := cfg.ssm_time_step_rank*cfg.ssm_state_size
	width := cfg.embedding_length
	if err := qwen4_vk_hybrid_dispatch_gemv(
		executor, command, layer_data.gdn_qkv_kernel,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Qkv_Gate)],
		2*qk_dim+2*v_dim, width, 0,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_apply_lora(
		executor, command, layer, .Attn_Qkv_Gate,
		&tb.attn_mixed, 0, width, &tb.gdn_conv_input, 0, 2*qk_dim+2*v_dim, 1,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_dispatch_gemv(
		executor, command, layer_data.gdn_beta_kernel,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Beta_Alpha)],
		2*cfg.ssm_time_step_rank, width, 0,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_apply_lora(
		executor, command, layer, .Ssm_Beta_Alpha,
		&tb.attn_mixed, 0, width, &tb.gdn_beta_alpha, 0, 2*cfg.ssm_time_step_rank, 1,
	); err != .None {
		return err
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.gdn_conv_input, &tb.gdn_beta_alpha})
	{
		grid, grid_ok := qwen4_vk_hybrid_gdn_decode_grid(cfg.head_count, cfg.ssm_time_step_rank, cfg.ssm_state_size)
		if !grid_ok {
			return .Unsupported_Weights
		}
		pipeline := &executor.pipelines.gdn_decode
		params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
			base = {
				n_qk_heads  = u32(cfg.head_count),
				n_v_heads   = u32(cfg.ssm_time_step_rank),
				head_dim    = u32(cfg.ssm_state_size),
				kernel_size = u32(cfg.ssm_conv_kernel),
				n_tokens    = 1,
				state_offset = u32(layer_data.rec_slot*cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size),
				eps         = cfg.rms_epsilon,
			},
		}
		vk.cmd_bind_pipeline(command, pipeline)
		qwen4_vk_hybrid_bind_set(command, pipeline, layer_data.gdn_set)
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_gdn(command, cfg, 0, 1)
		vk.cmd_dispatch(command, grid.conv_groups)
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.gdn_conv_input, &bind.conv})

		params.operation = 1
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_gdn(command, cfg, 1, 1)
		vk.cmd_dispatch(command, grid.state_x, grid.state_y)
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.gdn_out, &bind.recurrent})

		params.operation = 2
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_gdn(command, cfg, 2, 1)
		vk.cmd_dispatch(command, grid.norm_groups)
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.gdn_out})
	if err := qwen4_vk_hybrid_dispatch_gemv(
		executor, command, layer_data.gdn_out_kernel,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Out)],
		width, v_dim, 0,
	); err != .None {
		return err
	}
	return qwen4_vk_hybrid_apply_lora(
		executor, command, layer, .Ssm_Out,
		&tb.gdn_out, 0, v_dim, &tb.layer_out, 0, width, 1,
	)
}

@(private)
qwen4_vk_qsa_list_words :: proc(max_seq, kpool: int) -> int {
	if max_seq <= cpu.QWEN4_QSA_TOP_K {
		return 1
	}
	return cpu.QWEN4_QSA_TOP_K+kpool
}

@(private)
qwen4_vk_qsa_scratch_words :: proc(cfg: ^Qwen4_Config, max_seq, rows: int) -> (scores, compact_list: int) {
	return max(qwen4_state_pool_count(cfg, max_seq), 1)*rows,
		qwen4_vk_qsa_list_words(max_seq, qwen4_state_compress_ratio(cfg))*rows
}

@(private)
qwen4_vk_hybrid_qsa_decode_splits :: proc(attention_count: int) -> int {
	return (attention_count+QWEN4_VK_HYBRID_QSA_SPLIT_SIZE-1)/QWEN4_VK_HYBRID_QSA_SPLIT_SIZE
}

@(private)
qwen4_vk_qsa_dispatch_shape :: proc(cfg: ^Qwen4_Config, key_length: int, decode := true) -> (groups_x, full_op, split_op: u32) {
	if !QWEN4_VK_F32_KV && key_length == 256 && cfg.head_count_kv > 0 {
		if decode && cfg.head_count % (8*cfg.head_count_kv) == 0 {
			return u32(cfg.head_count/8), 12, QWEN4_VK_HYBRID_QSA_SPLIT_OP
		}
		if cfg.head_count % (4*cfg.head_count_kv) == 0 {
			return u32(cfg.head_count/4), 10, 11
		}
	}
	return u32(cfg.head_count), 4, 5
}

@(private)
qwen4_vk_hybrid_qsa_index_bytes :: proc(idx_dim: int) -> u64 {
	return size_of(u16) if idx_dim%2 == 0 else size_of(f32)
}

@(private)
qwen4_vk_qsa_rope :: proc(
	command: ^vk.Command, state: ^Qwen4_State, projection: ^vk.Buffer, params: ^Qwen4_Vk_Hybrid_Qsa_Params,
	capacity, slot: int,
) {
	pos, count := int(params.pos_offset), int(params.token_count)
	first := pos-pos%int(params.kpool)
	params.rope_delta = u32(state.rope_pos_delta)
	if len(state.multimodal.positions) == 0 && !(state.rope_pool.valid && state.rope_pool.start == first) {
		return
	}
	params.rope_base = u32(capacity)*params.idx_dim
	params.rope_h = u32(3*state.cfg.rope_sections[1])
	params.rope_w = u32(3*state.cfg.rope_sections[2])
	params.rope_t = u32(3*state.cfg.rope_sections[0])
	sections := state.cfg.rope_sections
	params.rope_sections = u32(sections[0]+sections[1]+sections[2]+sections[3])
	if slot == 0 {
		qwen4_vk_upload_rope(command, state, projection, params.rope_base, first, pos, count)
	}
}

@(private)
qwen4_vk_upload_rope :: proc(command: ^vk.Command, state: ^Qwen4_State, projection: ^vk.Buffer, base: u32, first, pos, count: int) {
	#assert((QWEN4_VK_HYBRID_BATCH_MAX_TOKENS+1)*size_of([4]u32) <= 65536)
	coords: [QWEN4_VK_HYBRID_BATCH_MAX_TOKENS+1][4]u32
	for index in 0 ..< count+1 {
		row := qwen4_rope_coords(state, index == 0 ? first : pos+index-1)
		coords[index] = {u32(row[0]), u32(row[1]), u32(row[2]), u32(row[3])}
	}
	qwen4_vk_hybrid_cmd_copy_begin(command)
	vk.gpu_zone(command.ctx, command.buffer, "update", u64(count+1)*16)
	vulkan.CmdUpdateBuffer(command.buffer, projection.handle, vulkan.DeviceSize(projection.base)+vulkan.DeviceSize(base)*4, vulkan.DeviceSize(count+1)*16, &coords)
	qwen4_vk_hybrid_cmd_copy_end(command, false)
}

// qwen4_vk_hybrid_record_qsa records one full-attention mixer at `pos`: the
// Q/K/V and indexer projections, the indexer-key append, QSA cache preparation,
// sparse selection when needed, and attention followed by the output projection.
@(private)
qwen4_vk_hybrid_record_qsa :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
	pos: int,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	layer_data := &executor.layers[layer]
	tb := &executor.trunk_buffers
	bind := &executor.trunk_bind
	width := cfg.embedding_length
	key_length := cfg.key_length
	kv_dim := cfg.head_count_kv*key_length
	q_dim := cfg.head_count*key_length
	idx_heads := cfg.indexer_head_count
	idx_dim := cfg.indexer_key_length
	kpool := qwen4_state_compress_ratio(cfg)
	if kpool <= 0 {
		return .Unsupported_Weights
	}
	if executor.fitq_vk != nil {
		if err := qwen4_vk_fitq_record_qsa_proj(executor, command, layer); err != .None {
			return err
		}
	} else {
		projections: [5]struct {
			set:    vulkan.DescriptorSet,
			kernel: Qwen4_Vk_Hybrid_Gemv,
			rows:   int,
			dst:    ^vk.Buffer,
			lora:   bool,
			target: Qwen4_LoRA_Target,
		} = {
			{layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Q)], layer_data.qsa_q_kernel, 2*q_dim, &tb.q_packed, true, .Attn_Q},
			{layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_K)], layer_data.qsa_k_kernel, kv_dim, &tb.k_buf, true, .Attn_K},
			{layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_V)], layer_data.qsa_v_kernel, kv_dim, &tb.v_buf, true, .Attn_V},
			{layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_Q)], layer_data.qsa_idx_q_kernel, idx_heads*idx_dim, &tb.idx_q_buf, true, .Indexer_Q},
			{layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Idx_K)], layer_data.qsa_idx_k_kernel, idx_dim, &tb.idx_k_buf, true, .Indexer_K},
		}
		for projection in projections {
			if err := qwen4_vk_hybrid_dispatch_gemv(executor, command, projection.kernel, projection.set, projection.rows, width, 0); err != .None {
				return err
			}
			if projection.lora {
				if err := qwen4_vk_hybrid_apply_lora(
					executor, command, layer, projection.target,
					&tb.attn_mixed, 0, width, projection.dst, 0, projection.rows, 1,
				); err != .None {
					return err
				}
			}
		}
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.q_packed, &tb.k_buf, &tb.v_buf, &tb.idx_q_buf, &tb.idx_k_buf})
	}
	flags := qwen4_vk_hybrid_batch_qsa_operation_flags(0, idx_dim)
	index_element_bytes := qwen4_vk_hybrid_qsa_index_bytes(idx_dim)
	append_groups := cfg.head_count+cfg.head_count_kv
	if index_element_bytes == size_of(u16) {
		append_groups += 1
	} else {
		qwen4_vk_hybrid_cmd_copy_begin(command)
		idx_offset, idx_bytes := qwen4_vk_hybrid_batch_qsa_idx_copy(layer_data.attn_slot, bind.idx_raw_stride, pos, 1, idx_dim)
		vk.copy_scope("copy.qsa_index")
		qwen4_vk_hybrid_cmd_copy_raw(command, &tb.idx_k_buf, 0, &bind.idx_raw, idx_offset, idx_bytes)
		qwen4_vk_hybrid_cmd_copy_end(command, false)
	}

	pool_total := (pos+1)/kpool
	new_pools := pool_total-pos/kpool
	params := Qwen4_Vk_Hybrid_Qsa_Params{
		operation   = 0,
		seq_len     = u32(pos+1),
		pos_offset  = u32(pos),
		token_count = 1,
		max_seq     = u32(bind.max_seq),
		n_head      = u32(cfg.head_count),
		n_head_kv   = u32(cfg.head_count_kv),
		head_dim    = u32(key_length),
		idx_heads   = u32(idx_heads),
		idx_dim     = u32(idx_dim),
		kpool       = u32(kpool),
		top_k       = u32(cpu.QWEN4_QSA_TOP_K),
		pool_top_k  = u32(cpu.QWEN4_QSA_POOL_TOP_K),
		n_rot       = u32(cfg.rope_dim),
		freq_base   = cfg.rope_freq_base,
		eps         = cfg.rms_epsilon,
		scale       = 1.0/math.sqrt_f32(f32(key_length)),
	}
	qwen4_vk_qsa_rope(command, bind.state, &tb.idx_k_buf, &params, 1, layer_data.attn_slot)
	sparse := pos+1 > cpu.QWEN4_QSA_TOP_K
	attention_count := pos+1
	if sparse {
		selected_pools := min(pool_total, cpu.QWEN4_QSA_POOL_TOP_K, cpu.QWEN4_QSA_TOP_K/kpool)
		attention_count = selected_pools*kpool + (pos+1)%kpool
	}
	splits := 1 when QWEN4_VK_F32_KV else qwen4_vk_hybrid_qsa_decode_splits(attention_count)
	attn_groups_x, attn_full_op, attn_split_op := qwen4_vk_qsa_dispatch_shape(cfg, key_length)
	score_pipeline, score_groups_x := &executor.pipelines.qsa, qwen4_vk_hybrid_qsa_decode_op2_groups(&executor.ctx.caps, pool_total, idx_heads, idx_dim)
	if qwen4_vk_qsa_lane_score(idx_heads, idx_dim) {
		score_pipeline = &executor.pipelines.qsa_score
		score_groups_x, _ = qwen4_vk_qsa_lane_score_grid(pool_total, 1)
	}
	groups := [?]struct {
		operation: u32,
		x, z:      u32,
	}{
		{0, u32(append_groups), 1},
		{1, u32(idx_heads+new_pools), 1},
		{2, sparse ? score_groups_x : 0, 1},
		{3, sparse ? 1 : 0, 1},
		{attn_full_op, splits <= 1 ? attn_groups_x : 0, 1},
		{attn_split_op, splits > 1 ? attn_groups_x : 0, u32(splits)},
		{14, splits > 1 ? u32(cfg.head_count) : 0, 4},
	}
	profile_names := [len(groups)]string{
		"attn_qsa (cache append)",
		"attn_qsa (index prepare)",
		"attn_qsa (index score)",
		"attn_qsa (rank)",
		"attn_qsa (attention)",
		"attn_qsa (KV partition)",
		"attn_qsa (merge)",
	}
	pipeline := &executor.pipelines.qsa
	bound: ^vk.Compute_Pipeline
	for grid, index in groups {
		if grid.x == 0 {
			continue
		}
		switch grid.operation {
		case 2: pipeline = score_pipeline
		case 3: pipeline = &executor.pipelines.qsa_select
		case QWEN4_VK_HYBRID_QSA_SPLIT_OP: pipeline = &executor.pipelines.qsa_split
		case: pipeline = &executor.pipelines.qsa
		}
		if pipeline != bound {
			vk.cmd_bind_pipeline(command, pipeline)
			qwen4_vk_hybrid_bind_set(command, pipeline, layer_data.qsa_set)
			bound = pipeline
		}
		params.operation = grid.operation | flags
		command.profile_name = profile_names[index]
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_qsa(executor, command, grid.operation, grid.x, pos, 1, 0, 1, splits)
		vk.cmd_dispatch(command, grid.x, 1, grid.z)
		// The QSA stages form one chain over the packed activations, the
		// caches and the scratch/list buffers; later stages read earlier
		// stages' outputs from any of them.
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.q_packed, &tb.k_buf, &tb.v_buf, &tb.idx_q_buf, &tb.idx_k_buf, &tb.attn_out_buf, &bind.k_cache, &bind.v_cache, &bind.idx_raw, &bind.idx_pool, &bind.qsa_scratch, &bind.token_list})
	}
	if executor.fitq_vk != nil {
		return qwen4_vk_fitq_record_dense_proj(command, executor.fitq_vk, executor.fitq_vk.layers[layer].attn_output, &tb.attn_out_buf, 0, &tb.layer_out, 0)
	}
	if err := qwen4_vk_hybrid_dispatch_gemv(
		executor, command, layer_data.qsa_out_kernel,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Qsa_Output)],
		width, q_dim, 0,
	); err != .None {
		return err
	}
	return qwen4_vk_hybrid_apply_lora(
		executor, command, layer, .Attn_Output,
		&tb.attn_out_buf, 0, q_dim, &tb.layer_out, 0, width, 1,
	)
}

// qwen4_vk_hybrid_record_ple records the layer-1 per-layer embedding mixer:
// the key/value projections of the gathered embedding rows, then the four
// batched PLE operations, whose output aliases the residual buffer.
@(private)
qwen4_vk_hybrid_record_ple :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	if executor.fitq_vk != nil {
		return qwen4_vk_fitq_record_ple(executor, command, layer)
	}
	cfg := &executor.weights.cfg
	layer_data := &executor.layers[layer]
	width := cfg.embedding_length
	hidden := cfg.hc_count*width
	ple_in := 2*cfg.ple.heads_per_ngram*cfg.ple.embedding_length
	if err := qwen4_vk_hybrid_dispatch_gemv(
		executor, command, layer_data.ple_key_kernel,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Key)],
		hidden, ple_in, 0,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_apply_lora(
		executor, command, layer, .Ple_Key,
		&executor.trunk_buffers.ple_emb_buf, 0, ple_in,
		&executor.trunk_buffers.ple_key_buf, 0, hidden, 1,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_dispatch_gemv(
		executor, command, layer_data.ple_val_kernel,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Ple_Value)],
		width, ple_in, 0,
	); err != .None {
		return err
	}
	if err := qwen4_vk_hybrid_apply_lora(
		executor, command, layer, .Ple_Value,
		&executor.trunk_buffers.ple_emb_buf, 0, ple_in,
		&executor.trunk_buffers.ple_val_buf, 0, width, 1,
	); err != .None {
		return err
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&executor.trunk_buffers.ple_key_buf, &executor.trunk_buffers.ple_val_buf})
	pipeline := &executor.pipelines.ple
	params := Qwen4_Vk_Hybrid_Ple_Params{
		operation   = 4,
		streams     = u32(cfg.hc_count),
		width       = u32(width),
		kernel_size = u32(cfg.ple.conv_kernel),
		dilation    = u32(cfg.ple.ngram_size),
		tokens      = 1,
		eps         = cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, layer_data.ple_set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32(cfg.hc_count))
	return .None
}

// qwen4_vk_hybrid_record_dense_block records one layer's full dense block
// (PLE, HC attn pre-mix, token mixer, HC attn post-inject, HC FFN pre-mix)
// and the copy of the FFN input into the host readback slot. The caller
// barriers around it and owns submission.
@(private)
qwen4_vk_hybrid_record_dense_block :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
	pos: int,
	inject_attn: bool,
	copy_expert_input := false,
	fused_route := false,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.record_dense", u64(layer))
	vk.cmd_trace_layer(command, layer)
	cfg := &executor.weights.cfg
	block := &executor.weights.blocks[layer]
	layer_data := &executor.layers[layer]
	tb := &executor.trunk_buffers
	low_rows := cfg.hc_low_rank+cfg.hc_count
	if block.has_ple {
		if err := qwen4_vk_hybrid_record_ple(executor, command, layer); err != .None {
			return err
		}
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.res_hc, &tb.ple_normalized, &executor.trunk_bind.ple_conv})
	}
	if err := qwen4_vk_hybrid_record_hc_premix(
		executor, command, layer_data.hc_attn,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down)],
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Up)],
		layer_data.hc_attn_down_kernel, layer_data.hc_attn_up_kernel, low_rows, inject = inject_attn,
		kind = .Attn, layer = layer,
	); err != .None {
		return err
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.attn_mixed, &tb.res_hc, &tb.proj})
	switch block.kind {
	case .Recurrent:
		if err := qwen4_vk_hybrid_record_gdn(executor, command, layer); err != .None {
			return err
		}
	case .Full_Attention, .Mtp:
		if err := qwen4_vk_hybrid_record_qsa(executor, command, layer, pos); err != .None {
			return err
		}
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.layer_out, &tb.res_hc})
	if err := qwen4_vk_hybrid_record_hc_premix(
		executor, command, layer_data.hc_ffn,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down)],
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Up)],
		layer_data.hc_ffn_down_kernel, layer_data.hc_ffn_up_kernel, low_rows, inject = true,
		kind = .Ffn, layer = layer,
	); err != .None {
		return err
	}
	vk.cmd_barrier_buffers(
		command, {&tb.ffn_mixed, &tb.res_hc, &tb.proj},
		{.SHADER_WRITE}, {.TRANSFER_READ, .SHADER_READ},
		{.COMPUTE_SHADER}, {.TRANSFER, .COMPUTE_SHADER},
	)
	copy_dsts := [2]^vk.Buffer{
		&tb.ffn_readback,
		copy_expert_input ? &executor.buffers.input : nil,
	}
	vk.cmd_barrier_buffers(
		command, copy_dsts[:],
		{.TRANSFER_WRITE, .SHADER_READ, .SHADER_WRITE}, {.TRANSFER_WRITE},
		{.TRANSFER, .COMPUTE_SHADER}, {.TRANSFER},
	)
	vk.copy_scope("copy.ffn_readback")
	qwen4_vk_hybrid_cmd_copy_raw(command, &tb.ffn_mixed, 0, &tb.ffn_readback, 0, u64(cfg.embedding_length)*size_of(f32))
	if copy_expert_input {
		vk.copy_scope("copy.moe_input")
		qwen4_vk_hybrid_cmd_copy_raw(command, &tb.ffn_mixed, 0, &executor.buffers.input, 0, u64(cfg.embedding_length)*size_of(f32))
		qwen4_vk_hybrid_cmd_copy_end(command, false)
	}
	if qwen4_router_on_gpu(executor.router_mode) {
		if err := qwen4_vk_hybrid_dispatch_gemv(
			executor, command, qwen4_vk_hybrid_router_kernel(executor, layer),
			layer_data.sets[int(Qwen4_Vk_Hybrid_Dense.Router)],
			cfg.expert_count, cfg.embedding_length, 0,
		); err != .None {
			return err
		}
		if err := qwen4_vk_hybrid_apply_lora(
			executor, command, layer, .Ffn_Gate_Inp,
			&tb.ffn_mixed, 0, cfg.embedding_length,
			&executor.buffers.router_logits, 0, cfg.expert_count, 1,
		); err != .None {
			return err
		}
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&executor.buffers.router_logits})
		if fused_route {
			qwen4_vk_decode_graph_dispatch_route_fused(executor, command, layer) or_return
		} else {
			qwen4_vk_hybrid_dispatch_route(executor, command, executor.route_set, 1)
		}
	}
	return .None
}

// qwen4_vk_hybrid_read_gpu_route copies the 64-byte `(ids[top_k], weights[top_k])`
// route produced at the tail of `record_dense_block` out of host-visible
// memory before the next submission can overwrite those slots.
@(private)
qwen4_vk_hybrid_read_gpu_route :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	tracy.zone("qwen4.route_readback")
	top_k := executor.weights.cfg.expert_used_count
	mem.copy(raw_data(executor.selected_ids_host[:top_k]), executor.buffers.selected_ids.mapped, top_k*size_of(u32))
	mem.copy(raw_data(executor.selected_weights_host[:top_k]), executor.buffers.selected_weights.mapped, top_k*size_of(f32))
}

// qwen4_vk_hybrid_compute_ple_emb gathers this token's PLE embedding rows on
// the host (the cold IQ4_NL table read, exactly as the CPU path does) and
// publishes them into the host-visible projection input slot.
@(private)
qwen4_vk_hybrid_compute_ple_emb :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	token_id: i32,
) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.ple")
	cfg := &state.cfg
	ple := &state.ple
	s := &state.scratch
	if !ple.has_table {
		return .Unsupported_Weights
	}
	heads := 2*cfg.ple.heads_per_ngram
	dim := cfg.ple.embedding_length
	history := [2]i64{i64(ple.history[0]), i64(ple.history[1])}
	cpu.qwen4_ple_hash_token(
		s.ple_rows,
		i64(token_id),
		history[:],
		cfg.ple.layer_multipliers,
		ple.head_offsets,
		ple.head_vocab_sizes,
		cfg.ple.heads_per_ngram,
		i64(cfg.ple.eos_token_id),
		i64(cfg.ple.image_token_id),
	)
	if executor.batch != nil && len(executor.batch.ple_scratch.pairs) >= heads {
		if !qwen4_ple_fetch_rows(&ple.cache, &executor.batch.ple_scratch, s.ple_rows[:heads], s.ple_emb[:heads*dim]) {
			return .Unsupported_Weights
		}
	} else {
		dummy := [1]u32{0}
		for head in 0 ..< heads {
			row := int(s.ple_rows[head])
			data, ok := ple_cold_cache_row(&ple.cache, row)
			if !ok {
				return .Unsupported_Weights
			}
			cpu.qwen4_ple_embed_rows(s.ple_emb[head*dim:(head+1)*dim], data, ple.cache.table.dtype, dummy[:], 1, dim)
		}
	}
	mem.copy(executor.trunk_buffers.ple_emb_buf.mapped, raw_data(s.ple_emb[:heads*dim]), heads*dim*size_of(f32))
	return .None
}

@(private)
qwen4_vk_hybrid_gemv_supports_fused_silu :: proc(kernel: Qwen4_Vk_Hybrid_Gemv, silu_rows: int) -> bool {
	if silu_rows <= 0 {
		return false
	}
	#partial switch kernel {
	case .F32:
		return silu_rows <= int(max(u32))
	case .BF16, .Q8_0:
		return silu_rows <= 0xFFFFFF
	}
	return false
}

// The trace bytes of the kernels below: each buffer region that the shader reads,
// plus each region that it writes, once for each dispatch. A KV region counts
// once for each workgroup that loads it. Regions that depend on data are not
// known. Route, expert combine, PLE, QK norm and the QSA selection have no bytes.

@(private, disabled = !tracy.ENABLED)
qwen4_trace_hc :: proc(command: ^vk.Command, cfg: ^Qwen4_Config, operation, low_rank, tokens: int) {
	w, s, r := u64(cfg.embedding_length), u64(cfg.hc_count), u64(low_rank)
	words, weights: u64 // for each token, and once
	switch operation {
	case 0, 6, 7, 8:
		// residual, normed, and norm_weight once. 6 to 8 add projection, 6 and 7
		// down_inject, 7 the expand input, the residual write and the inject logits.
		words, weights = 2*w*s, w*s
		if operation != 0 { words += w*s }
		if operation == 6 || operation == 7 { weights += w*s }
		if operation == 7 { words += w+w*s+s }
	case 2, 5:
		// normed, projection, mixed output, and up_weight once.
		words, weights = w*s + r + w, w*s*r
	case:
		return
	}
	vk.cmd_describe_dispatch(command, u32(cfg.hc_count), u32(cfg.embedding_length), u32(tokens), 4*(words*u64(tokens) + weights))
}

@(private, disabled = !tracy.ENABLED)
qwen4_trace_hc_fused :: proc(command: ^vk.Command, cfg: ^Qwen4_Config, mode, tokens: int) {
	w, s := u64(cfg.embedding_length), u64(cfg.hc_count)
	words: u64
	switch mode {
	case 1: words = 2*w*s + w + s // residual read and write, input, state
	case 2: words = w*s + w // residual write, input
	case: return
	}
	vk.cmd_describe_dispatch(command, u32(cfg.hc_count), u32(cfg.embedding_length), u32(tokens), 4*words*u64(tokens))
}

// `op` is the operation of the Gated DeltaNet kernels, -1 for the fused trunk
// kernel that does all three.
@(private, disabled = !tracy.ENABLED)
qwen4_trace_gdn :: proc(command: ^vk.Command, cfg: ^Qwen4_Config, op, tokens: int) {
	dim := u64(cfg.ssm_state_size)
	n_v := u64(cfg.ssm_time_step_rank)
	qk, v := u64(cfg.head_count)*dim, n_v*dim
	cc := 2*qk+v
	t := u64(tokens)
	// conv_state read and write, conv_weight, conv_input read and write.
	conv := 6*cc + 4*cc + 2*cc*t
	// recurrent state read and write, q, k, v, beta, alpha, output, ssm_a, dt_bias.
	state := 2*n_v*dim*dim + t*(2*qk+2*v+2*n_v) + 2*n_v
	// output read and write, z gate, norm weight.
	norm := 3*v*t + dim
	words := conv+state+norm if op < 0 else ([3]u64{conv, state, norm})[op]
	vk.cmd_describe_dispatch(command, u32(cfg.ssm_time_step_rank), u32(cfg.ssm_state_size), u32(tokens), 4*words)
}

// The tokens that the attention of one query reads when `visible` tokens are in
// the KV cache. Above the top-k limit, the selection takes whole pools.
@(private)
qwen4_trace_qsa_count :: proc(cfg: ^Qwen4_Config, visible: int) -> int {
	kpool := qwen4_state_compress_ratio(cfg)
	if visible <= cpu.QWEN4_QSA_TOP_K {
		return visible
	}
	pools := min(visible/kpool, cpu.QWEN4_QSA_POOL_TOP_K, cpu.QWEN4_QSA_TOP_K/kpool)
	return pools*kpool + visible%kpool
}

// The attention, split and merge dispatches of QSA for the query tokens
// `pos+first` to `pos+first+rows-1` of `tokens` at `pos`. `op` is the shader
// operation. See `trace_round_ctx` for one token or one verify round.
@(private, disabled = !tracy.ENABLED)
qwen4_trace_qsa :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, op, groups_x: u32, pos, tokens, first, rows, splits: int) {
	cfg := &executor.weights.cfg
	dim := cfg.key_length
	heads, t := u64(cfg.head_count), u64(rows)
	q := heads*u64(dim)
	rounded := tokens <= LFM3_VK_TRACE_ROUND_TOKENS
	keys, last: u64
	for i in first ..< first+rows {
		last = u64(qwen4_trace_qsa_count(cfg, trace_round_ctx(rounded ? pos+tokens : pos+i+1, tokens)))
		keys += last
	}
	used := rounded && splits > 0 ? qwen4_vk_hybrid_qsa_decode_splits(int(last)) : splits
	partials := heads*u64(used)*u64(dim+2)*4*t
	// Each of the `groups_x` workgroups loads the K and V of one KV head.
	kv := u64(groups_x)*keys*u64(quant.kv_device_row_bytes(executor.cache_type_k, dim)+quant.kv_device_row_bytes(executor.cache_type_v, dim))
	bytes: u64
	switch op {
	case 4, 10, 12: bytes = kv + 4*4*q*t // query and gate, output
	case 5, 11, 13: bytes = kv + 4*q*t + partials
	case 14: bytes = partials + 4*2*q*t // partials, gate, output
	case 2:
		// The index score reads the keys of all tokens, so its grid grows with
		// them. A `ctx` keeps the grid out of the source location.
		vk.cmd_describe_dispatch(command, ctx = u32(trace_round_ctx(pos+1, tokens)))
		return
	case: return
	}
	vk.cmd_describe_dispatch(command, u32(cfg.head_count), u32(dim), u32(rows), bytes, u32(last))
}

// qwen4_trace_matrix gives the GPU zone of the next dispatch its shape and the
// stored bytes of `matrices` weight matrices of `rows x cols`.
@(private, disabled = !tracy.ENABLED)
qwen4_trace_matrix :: proc(command: ^vk.Command, dtype: tensor.DType, rows, cols, batch: int, matrices := 1) {
	bytes := u64(matrices)*u64(rows)*u64(tensor.dtype_byte_size(dtype, cols))
	vk.cmd_describe_dispatch(command, u32(rows), u32(cols), u32(batch), bytes)
}

// qwen4_vk_hybrid_dispatch_shared_gate_up issues the fused Q8_0 shared
// gate+up GEMV+SwiGLU: one activation walk serves both matrices (binding 0
// gate, 1 input, 2 SwiGLU output, 3 up). The GateUp kernel covers two rows
// per lane, so its grid halves the plain GEMV plan's rows-per-workgroup.
@(private)
qwen4_vk_hybrid_dispatch_shared_gate_up :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
	set_override: vulkan.DescriptorSet = 0,
) -> Qwen4_Vk_Hybrid_Error {
	layer_data := &executor.layers[layer]
	set := set_override if set_override != 0 else layer_data.shared_gate_up_set
	if set == 0 || !layer_data.shared_fused_q8 {
		return .Invalid_Argument
	}
	cfg := &executor.weights.cfg
	n, k := layer_data.shared_ff_len, cfg.embedding_length
	params, _, plan_ok := qwen4_vk_hybrid_gemv_plan(
		.Q8_0, n, k, 0, executor.ctx.caps.max_compute_workgroup_count, executor.gemv_lanes_dense[.Q8_0]-1, executor.ctx.caps.subgroup_size,
	)
	if !plan_ok {
		return .Unsupported_Weights
	}
	lanes := u32(1) << params.lanes_per_row_log2
	rows_per_group := (64/lanes)*2
	groups := u32((n+int(rows_per_group)-1)/int(rows_per_group))
	pipeline := &executor.pipelines.shared_gate_up_q8
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	qwen4_trace_matrix(command, .Q8_0, n, k, 1, 2)
	vk.cmd_dispatch(command, groups)
	return .None
}

// The plain GEMV leaves the device under-filled below this many
// workgroups (about eight per CU on a 36 CU part); rows-limited decode
// matrices such as the 256-row router and the 512-row BF16 projections
// dispatch only 16..128 workgroups plain.
@(private)
QWEN4_VK_HYBRID_GEMV_SPLIT_MAX_PLAIN_GROUPS :: 288

// A K-split wave owns a quarter of the row, so the row must still give each
// lane at least half a unit on average: 128 units of the format's width.
@(private)
QWEN4_VK_HYBRID_GEMV_SPLIT_MIN_UNITS :: 128

// Only BF16 splits, at two or six rows per workgroup. Measured on the
// GSQ-RCO trunk (pp64/tg64, high priority, RADV/RX 580): BF16 K/V at r2
// rose from the plain 113 GB/s aggregate to 170 GB/s (0.37 ms/tok for
// 63 MB), while every r1 split regressed — the F32 router at r1 ran
// 91 vs 115 GB/s plain and the BF16 beta/alpha and indexer-K rows at r1
// ran 60 GB/s — because a lane then owns only a handful of elements and
// the in-workgroup reduction dominates. No other format has a split
// measurement yet, so every other kernel stays plain.
@(private)
QWEN4_VK_HYBRID_GEMV_SPLIT_MIN_ROWS :: 384

// qwen4_vk_hybrid_gemv_split_rows picks the K-split variant for one dense
// GEMV: the rows per 256-thread workgroup (2 or 6), or 0 when the plain
// row-block kernel already fills the device. `plain_groups` is the
// workgroup count of the plain plan for the same shape.
@(private)
qwen4_vk_hybrid_gemv_split_rows :: proc(
	kernel: Qwen4_Vk_Hybrid_Gemv,
	n, k, plain_groups: int,
) -> (rows_per_workgroup: int, ok: bool) {
	if kernel != .BF16 {
		return 0, false
	}
	if n < QWEN4_VK_HYBRID_GEMV_SPLIT_MIN_ROWS || k <= 0 || plain_groups <= 0 ||
	   plain_groups >= QWEN4_VK_HYBRID_GEMV_SPLIT_MAX_PLAIN_GROUPS ||
	   k/8 < QWEN4_VK_HYBRID_GEMV_SPLIT_MIN_UNITS {
		return 0, false
	}
	if n <= 576 {
		return 2, true
	}
	return 6, true
}

// qwen4_vk_hybrid_gemv_split_index maps rows per workgroup to its pipeline
// slot: 1, 2, 6 -> 0, 1, 2.
@(private)
qwen4_vk_hybrid_gemv_split_index :: proc(rows_per_workgroup: int) -> int {
	switch rows_per_workgroup {
	case 1:
		return 0
	case 2:
		return 1
	case:
		return 2
	}
}

@(private)
qwen4_vk_hybrid_dispatch_gemv :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	kernel: Qwen4_Vk_Hybrid_Gemv,
	set: vulkan.DescriptorSet,
	n, k: int,
	output_offset: int,
	silu_rows := 0,
) -> Qwen4_Vk_Hybrid_Error {
	if n <= 0 || k <= 0 || output_offset < 0 || silu_rows < 0 || n > int(max(u32)) || k > int(max(u32)) ||
		output_offset > int(max(u32)) || set == 0 {
		return .Invalid_Argument
	}
	pipeline := &executor.pipelines.gemv[int(kernel)]
	params, plan, plan_ok := qwen4_vk_hybrid_gemv_plan(kernel, n, k, output_offset, executor.ctx.caps.max_compute_workgroup_count, executor.gemv_lanes_dense[kernel]-1, executor.ctx.caps.subgroup_size)
	if !plan_ok {
		return .Unsupported_Weights
	}
	if silu_rows > 0 {
		if !qwen4_vk_hybrid_gemv_supports_fused_silu(kernel, silu_rows) {
			return .Unsupported_Weights
		}
		if kernel == .F32 {
			params.lanes_per_row_log2 = u32(silu_rows)
		} else {
			params.lanes_per_row_log2 |= u32(silu_rows) << 8
		}
	} else if !executor.gemv_split_disabled {
		// Rows-limited matrices cannot fill a 36 CU device with 64-thread
		// row blocks. The K-split kernel quarters the reduction across the
		// four waves of a 256-thread workgroup and sums the partials in
		// workgroup memory, turning the same weight bytes into several
		// times more waves. It binds the plain GEMV set (same three
		// storage bindings) and needs no fused epilogue.
		if rows_per_workgroup, split_ok := qwen4_vk_hybrid_gemv_split_rows(kernel, n, k, int(plan.groups[0])); split_ok {
			split_pipeline := &executor.pipelines.gemv_split[int(kernel)][qwen4_vk_hybrid_gemv_split_index(rows_per_workgroup)]
			if split_pipeline.pipeline != 0 {
				split_params := Qwen4_Vk_Hybrid_Gemv_Split_Params{
					n = u32(n),
					k = u32(k),
					output_offset = u32(output_offset),
					lanes_per_row_log2 = 6,
					rows = u32(rows_per_workgroup),
				}
				groups := u32((n + rows_per_workgroup - 1) / rows_per_workgroup)
				vk.cmd_bind_pipeline(command, split_pipeline)
				qwen4_vk_hybrid_bind_set(command, split_pipeline, set)
				vk.cmd_push_constants(command, split_pipeline, &split_params, u32(size_of(split_params)))
				qwen4_trace_matrix(command, kernel, n, k, 1)
				vk.cmd_dispatch(command, groups, 1, 1)
				return .None
			}
		}
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	qwen4_trace_matrix(command, kernel, n, k, 1)
	vk.cmd_dispatch_gemv(command, plan)
	return .None
}

// qwen4_vk_hybrid_gemv_plan mirrors the Wave64 GEMV dispatch planner: one
// workgroup covers ROWS_PER_LANE rows per lane group, lanes share a row as evenly
// as possible while keeping idle lanes at or below one eighth, and every kernel
// requires its own activation width granularity.
@(private)
qwen4_vk_hybrid_gemv_plan :: proc(
	kernel: Qwen4_Vk_Hybrid_Gemv,
	n, k, output_offset: int,
	max_group_count := QWEN4_VK_HYBRID_GEMV_UNBOUNDED_GRID,
	lanes_override := -1,
	subgroup_size: u32 = 64,
) -> (params: Qwen4_Vk_Hybrid_Gemv_Params, plan: vk.Gemv_Dispatch_Plan, ok: bool) {
	if n <= 0 || k <= 0 || output_offset < 0 || output_offset+n > int(max(u32)) {
		return {}, {}, false
	}
	unit_width := max(32, tensor.dtype_block_elements(kernel))
	rows_per_lane := 4
	many_units := true
	#partial switch kernel {
	case .F32:
		unit_width = 4
		rows_per_lane = vk.gemv_f32_rows_per_workgroup(n, k)
		many_units = false
	case .BF16:
		unit_width = 8
	case .I32, .U32:
		return {}, {}, false
	}
	if k%unit_width != 0 {
		return {}, {}, false
	}
	params = {
		n             = u32(n),
		k             = u32(k),
		output_offset = u32(output_offset),
	}
	if !many_units {
		params.single_row = u32(rows_per_lane == 1)
		return qwen4_vk_hybrid_gemv_finish_plan(params, n, rows_per_lane, max_group_count)
	}
	units_per_row := k/32
	log2_lanes := vk.gemv_max_lanes_log2(subgroup_size)
	for log2_lanes >= 0 {
		lanes_per_row := 1 << u32(log2_lanes)
		units_per_lane := (units_per_row+lanes_per_row-1)/lanes_per_row
		used := units_per_lane*lanes_per_row
		if (used-units_per_row)*8 <= used {
			break
		}
		log2_lanes -= 1
	}
	if log2_lanes < 0 {
		return {}, {}, false
	}
	// A measured override (`TERNSHIFT_QWEN4_GEMV_LANES`) replaces the
	// waste-based choice; every lane count from 1 to 64 is valid because the
	// kernels stride a row's units by the lane count.
	if lanes_override >= 0 && lanes_override <= 6 {
		log2_lanes = lanes_override
	}
	params.lanes_per_row_log2 = u32(log2_lanes)
	lanes_per_row := 1 << u32(log2_lanes)
	rows_per_group := 64/lanes_per_row*rows_per_lane
	return qwen4_vk_hybrid_gemv_finish_plan(params, n, rows_per_group, max_group_count)
}

// QWEN4_VK_HYBRID_GEMV_UNBOUNDED_GRID plans a GEMV for shape checks only,
// before any device limit is known.
QWEN4_VK_HYBRID_GEMV_UNBOUNDED_GRID :: [3]u32{max(u32), max(u32), max(u32)}

@(private)
qwen4_vk_hybrid_gemv_finish_plan :: proc(
	params: Qwen4_Vk_Hybrid_Gemv_Params,
	n, rows_per_workgroup: int,
	max_group_count: [3]u32,
) -> (Qwen4_Vk_Hybrid_Gemv_Params, vk.Gemv_Dispatch_Plan, bool) {
	plan, plan_err := vk.gemv_plan_make(u32(n), u32(rows_per_workgroup), 1, max_group_count)
	if plan_err != .None {
		return {}, {}, false
	}
	return params, plan, true
}

@(private)
qwen4_vk_hybrid_dispatch_route :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	tokens: int,
) {
	pipeline := &executor.pipelines.route
	params := Qwen4_Vk_Hybrid_Route_Params{
		experts = u32(executor.weights.cfg.expert_count),
		top_k = u32(executor.weights.cfg.expert_used_count),
		renorm_floor = cpu.QWEN4_MOE_RENORM_FLOOR,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32(tokens))
}

@(private)
qwen4_vk_hybrid_dispatch_swiglu :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	count: int,
) {
	pipeline := &executor.pipelines.swiglu
	params := Qwen4_Vk_Hybrid_SwiGLU_Params{count = u32(count)}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, executor.swiglu_set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_describe_dispatch(command, cols = u32(count), bytes = u64(count)*12)
	vk.cmd_dispatch(command, u32((count+63)/64))
}

@(private)
qwen4_vk_hybrid_dispatch_combine :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	width, gpu_count: int,
	has_cpu_partial: bool,
	device_route := false,
) -> Qwen4_Vk_Hybrid_Error {
	pipeline := &executor.pipelines.combine
	params := Qwen4_Vk_Hybrid_Combine_Params{
		width           = u32(width),
		gpu_experts     = u32(gpu_count),
		has_cpu_partial = device_route ? 2 : u32(has_cpu_partial),
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, executor.combine_set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32((width+63)/64))
	return .None
}

@(private)
qwen4_vk_hybrid_bind_set :: proc(
	command: ^vk.Command,
	pipeline: ^vk.Compute_Pipeline,
	set: vulkan.DescriptorSet,
) {
	bound_set := set
	vulkan.CmdBindDescriptorSets(command.buffer, .COMPUTE, pipeline.layout, 0, 1, &bound_set, 0, nil)
}

@(private)
qwen4_vk_hybrid_submit_no_fence :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	slot: ^vk.Command_Resources,
) -> vk.Vk_Error {
	ctx := &executor.ctx
	if command == nil || slot == nil || !command.active || slot.in_flight || command.buffer != slot.buffer {
		return .Command_Record_Failed
	}
	if err := vk.submission_status(ctx); err != .None {
		return err
	}
	vk.submission_sample_end(ctx, command.buffer)
	vk.gpu_trace_end(ctx, command.buffer)
	result := vulkan.EndCommandBuffer(command.buffer)
	ctx.last_result = result
	command.active = false
	if result != .SUCCESS {
		return .Command_Record_Failed
	}
	submitted := command.buffer
	submit_info := vulkan.SubmitInfo{
		sType              = .SUBMIT_INFO,
		commandBufferCount = 1,
		pCommandBuffers    = &submitted,
	}
	result = vk.queue_submit(ctx, ctx.queue, &submit_info, 0)
	ctx.last_result = result
	if result != .SUCCESS {
		if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
			vk.log_submission_failure(ctx, result, vk.submission_phase_label(slot.phase), slot.layer, slot.phase)
		}
		owner := ctx.submission_owner != nil ? ctx.submission_owner : ctx
		if result == .ERROR_DEVICE_LOST {
			owner.device_lost = true
			return .Device_Lost
		}
		if result == .TIMEOUT {
			owner.wait_error = .Submit_Timed_Out
			return .Submit_Timed_Out
		}
		return .Submit_Failed
	}
	slot.in_flight = true
	if ctx.gpu_sync_submits || (ctx.submission_owner != nil && ctx.submission_owner.gpu_sync_submits) {
		if err := vk.wait_queued_work(ctx, vk.submission_phase_label(slot.phase), false, slot.layer); err != .None {
			return err
		}
		slot.in_flight = false
		vk.gpu_trace_retire(ctx, slot.buffer)
	}
	return .None
}

@(private)
qwen4_vk_hybrid_host_to_transfer :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.HOST_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.HOST}, {.TRANSFER}, {}, 1, &barrier, 0, nil, 0, nil)
}

@(private)
qwen4_vk_hybrid_host_to_compute :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.HOST_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.HOST}, {.COMPUTE_SHADER}, {}, 1, &barrier, 0, nil, 0, nil)
}

// qwen4_vk_hybrid_barrier_compute_buffers is the buffer-scoped form of
// `vk.cmd_barrier_compute`: it orders a producer's writes before a consumer
// that reads (or overwrites) only the named buffers. Prefer it wherever the
// producer/consumer pair is known; the global barrier stays for pairs whose
// buffer set is not enumerable at the call site.
@(private)
qwen4_vk_hybrid_barrier_compute_buffers :: proc(command: ^vk.Command, buffers: []^vk.Buffer) {
	vk.cmd_barrier_compute_buffers(command, buffers)
}

// qwen4_vk_hybrid_barrier_all separates two dispatches that both read and write
// the same buffers, including across submissions (transfer + compute).
@(private)
qwen4_vk_hybrid_barrier_all :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.HOST_WRITE, .TRANSFER_WRITE, .SHADER_READ, .SHADER_WRITE},
		dstAccessMask = {.INDIRECT_COMMAND_READ, .SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.HOST, .TRANSFER, .COMPUTE_SHADER, .DRAW_INDIRECT},
		{.DRAW_INDIRECT, .COMPUTE_SHADER},
		{}, 1, &barrier, 0, nil, 0, nil,
	)
}

@(private)
qwen4_vk_hybrid_dtype_kernel :: proc(dtype: tensor.DType) -> (kernel: Qwen4_Vk_Hybrid_Gemv, supported: bool) {
	return dtype, qwen4_matrix_dtype(dtype)
}

@(private)
qwen4_matrix_shader :: proc(family: string, dtype: tensor.DType, suffix := "") -> string {
	format := strings.to_lower(tensor.dtype_name(dtype), context.temp_allocator)
	return fmt.tprintf("%s_%s%s.spv", family, format, suffix)
}

@(private)
qwen4_vk_hybrid_align_up :: proc(value, alignment: u64) -> u64 {
	if alignment <= 1 {
		return value
	}
	if value > max(u64)-(alignment-1) {
		return max(u64)
	}
	return (value+alignment-1)/alignment*alignment
}

@(private)
qwen4_vk_hybrid_vk_failure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	err: vk.Vk_Error,
) -> Qwen4_Vk_Hybrid_Error {
	executor.last_vk_error = err
	return .Vulkan
}

// qwen4_vk_hybrid_drm_card reads one `/sys/class/drm/cardN`. `match` reports
// whether the card's PCI ids agree with `ctx`; `found` reports whether the card
// exists.
@(private)
qwen4_vk_hybrid_drm_card :: proc(
	index: int,
	ctx: ^vk.Compute_Context,
) -> (used: u64, match: bool, found: bool) {
	path: [160]u8
	used_path := fmt.bprintf(path[:], "%s/card%d/device/mem_info_vram_used", QWEN4_VK_HYBRID_DRM_ROOT, index)
	value, ok := qwen4_vk_hybrid_read_u64_file(used_path)
	if !ok {
		return 0, false, false
	}
	if ctx == nil {
		return value, false, true
	}
	vendor, vendor_ok := qwen4_vk_hybrid_read_hex_file(fmt.bprintf(path[:], "%s/card%d/device/vendor", QWEN4_VK_HYBRID_DRM_ROOT, index))
	device, device_ok := qwen4_vk_hybrid_read_hex_file(fmt.bprintf(path[:], "%s/card%d/device/device", QWEN4_VK_HYBRID_DRM_ROOT, index))
	if vendor_ok && device_ok && u32(vendor) == ctx.caps.vendor_id && u32(device) == ctx.caps.device_id {
		match = true
	}
	return value, match, true
}

@(private)
qwen4_vk_hybrid_read_u64_file :: proc(path: string) -> (value: u64, ok: bool) {
	file, open_err := os.open(path)
	if open_err != nil {
		return 0, false
	}
	defer os.close(file)
	buffer: [64]u8
	count, read_err := os.read(file, buffer[:])
	if read_err != nil || count <= 0 {
		return 0, false
	}
	digits := 0
	for index in 0 ..< count {
		char := buffer[index]
		if char < '0' || char > '9' {
			if digits > 0 {
				break
			}
			continue
		}
		digits += 1
		value = value*10+u64(char-'0')
	}
	return value, digits > 0
}

@(private)
qwen4_vk_hybrid_read_hex_file :: proc(path: string) -> (value: u64, ok: bool) {
	file, open_err := os.open(path)
	if open_err != nil {
		return 0, false
	}
	defer os.close(file)
	buffer: [64]u8
	count, read_err := os.read(file, buffer[:])
	if read_err != nil || count <= 0 {
		return 0, false
	}
	digits := 0
	scan: for index in 0 ..< count {
		char := buffer[index]
		digit: u64
		switch {
		case char >= '0' && char <= '9':
			digit = u64(char-'0')
		case char >= 'a' && char <= 'f':
			digit = u64(char-'a')+10
		case char >= 'A' && char <= 'F':
			digit = u64(char-'A')+10
		case char == 'x' || char == 'X':
			continue
		case:
			if digits > 0 {
				break scan
			}
			continue
		}
		digits += 1
		value = value*16+digit
	}
	return value, digits > 0
}

// qwen4_vk_hybrid_parse_gemv_lanes reads per-kernel GEMV lane overrides for
// tuning: a comma list of `dense:<KERNEL>=<log2>` or `moe:<KERNEL>=<log2>`,
// e.g. `moe:IQ3_S=4,dense:Q8_0=5`. Unknown entries are ignored.
@(private)
qwen4_vk_hybrid_parse_gemv_lanes :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, spec: string) {
	rest := spec
	for item in strings.split_iterator(&rest, ",") {
		scope, _, tail := strings.partition(strings.trim_space(item), ":")
		name, _, digits := strings.partition(tail, "=")
		lanes, lanes_ok := strconv.parse_int(digits)
		if !lanes_ok || lanes < 0 || lanes > 6 {
			continue
		}
		for kernel in Qwen4_Vk_Hybrid_Gemv {
			if fmt.tprint(kernel) != name {
				continue
			}
			switch scope {
			case "dense":
				executor.gemv_lanes_dense[kernel] = lanes+1
			case "moe":
				executor.gemv_lanes_moe[kernel] = lanes+1
			}
		}
	}
}
