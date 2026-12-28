package model

// Vulkan tree verification and state commit for LFM3 target models used with
// DFlash2 speculative drafting.
//
// Each round runs a rooted draft tree of `M = tree.count <= max_rows` rows in
// topological order (row 0 = anchor):
//   - ShortConv layers save `bcx` into `tree_bcx_buf` and run `shortconv_tree`
//     (read-only against `conv_state`).
//   - Attention layers run `qk_norm_rope_tree` (RoPE at `pos + depth[row]`, KV
//     written at slot `pos + row`) and `attn_gqa_prefill_tree` (ancestor bitmask
//     from `tree_meta_buf`).
//   - Optional tap layers copy `acts.x_a` into `tree_taps_buf` in token-major
//     layout `[M][num_taps * emb]`.
// After greedy argmax or sampled rejection verification, a single short commit
// submission advances every ShortConv state via `shortconv_commit`, compacts
// accepted KV rows into slots `pos + 1 ..= pos + accepted_count`, and compacts
// accepted tap rows into `accepted_taps_buf` for the next DFlash2 injection.
//
// Destroy the tree state before (or with) the executor: its descriptor sets
// live in `exec.descriptors`.

import "core:math"
import "core:mem"
import "core:time"
import "vendor:vulkan"
import tracy "../tracy"
import vk "../vk"

LFM3_VK_TREE_ATTN_MAX_SPLITS :: 32
LFM3_VK_TREE_ATTN_SPLIT_MIN_KEYS :: 512
LFM3_VK_TREE_ATTN_SPLIT_TARGET_WGS :: 384
LFM3_VK_TREE_ATTN_SPLIT_KEYS_PER_WG :: 256
// Output copies the ShortConv stash holds, so in_proj can split its columns.
LFM3_VK_TREE_BCX_COPIES :: 2
LFM3_VK_TREE_ADAPTIVE_SPLIT_NS :: u64(150_000_000)
LFM3_VK_TREE_ADAPTIVE_RECOVER_NS :: u64(50_000_000)

// LFM3_Vk_Tree_State owns the pipelines, staging buffers, device buffers, and
// descriptor sets needed to verify and commit DFlash2 draft trees on an
// `LFM3_Vk_Executor`.
LFM3_Vk_Tree_State :: struct {
	exec:                   ^LFM3_Vk_Executor,
	allocator:              mem.Allocator,
	pipes:                  vk.Tree_Pipelines,
	attn_merge_pipe:        vk.Compute_Pipeline,
	gemv_m_fixed:           [Lfm3_Vk_Kernel][LFM3_VK_SPEC_MAX_M + 1]vk.Compute_Pipeline,
	gemv_lds:               [Lfm3_Vk_Kernel][LFM3_VK_SPEC_MAX_M + 1]vk.Compute_Pipeline,
	gemv_gate_up:           [LFM3_VK_SPEC_MAX_M + 1]vk.Compute_Pipeline,
	gemv_gate_up_lds:       [LFM3_VK_SPEC_MAX_M + 1]vk.Compute_Pipeline,
	tap_layers:             []i32,
	max_rows:               int,
	num_conv_layers:        int,
	trace_commit_start:     time.Tick, // Tracy builds only
	conv_layer_idx:         []int,
	conv_bcx_offsets:       []u64,

	// Host-visible coherent staging buffers (.Device_Mapped).
	parents_buf:            vk.Buffer, // [max_rows]i32
	depths_buf:             vk.Buffer, // [max_rows]u32
	tree_meta_buf:          vk.Buffer, // [max_rows][4]u32: [anc_lo, anc_hi, depth, 0]
	path_nodes_buf:         vk.Buffer, // [DFLASH2_MAX_BLOCK]i32

	// Device-local buffers.
	tree_bcx_buf:           vk.Buffer, // [num_conv_layers][BCX_COPIES * max_rows * 3 * emb]f32 (aligned)
	tree_taps_buf:          vk.Buffer, // [max_rows][num_taps * emb]f32
	accepted_taps_buf:      vk.Buffer, // [DFLASH2_MAX_BLOCK][num_taps * emb]f32
	kv_compact_buf:         vk.Buffer, // [attn_layers][DFLASH2_MAX_BLOCK][k_row + v_row]
	verify_lm_in:           vk.Buffer, // [max_rows][emb]f32
	verify_logits:          vk.Buffer, // [max_rows][vocab]f32
	attn_partials:          vk.Buffer, // [max_rows][n_head][max_splits][130]f32

	// Readback buffers.
	argmax_partials:        vk.Buffer, // [max_rows][argmax_groups * 2]u32
	verify_logits_readback: vk.Buffer, // lazily allocated only when sampling

	// Descriptor sets allocated from exec.descriptors.
	kv_generation:          u64,
	ds_qk_norm_tree:        []vulkan.DescriptorSet,
	ds_attn_tree:           []vulkan.DescriptorSet,
	ds_attn_tree_split:     []vulkan.DescriptorSet,
	ds_attn_tree_merge:     []vulkan.DescriptorSet,
	ds_in_proj_tree:        []vulkan.DescriptorSet,
	ds_shortconv_tree:      []vulkan.DescriptorSet,
	ds_shortconv_commit:    []vulkan.DescriptorSet,
	ds_final_norm:          vulkan.DescriptorSet,
	ds_lm_head:             vulkan.DescriptorSet,
	ds_argmax:              vulkan.DescriptorSet,

	ready:                  bool,
	// Adaptive slice sizing for Performance mode: starts at 8 layers and
	// halves toward 1 whenever context grows or observed GPU slice time > 150 ms.
	slice_layers_cap:       int,
	last_max_gpu_ns:        u64,
}

@(private)
lfm3_vk_tree_slice_layers :: proc(s: ^LFM3_Vk_Tree_State, ex: ^LFM3_Vk_Executor, pos, tokens: int) -> int {
	if ex.ctx.low_priority {
		return vk.cmd_slice_layers(ex.cfg.block_count, LFM3_VK_BALANCED_GENERATION_LAYERS, ex.cfg.block_count)
	}
	cap := LFM3_VK_PERFORMANCE_PREFILL_LAYERS
	if s != nil && s.slice_layers_cap > 0 {
		cap = min(cap, s.slice_layers_cap)
	}
	visible := pos + tokens
	if visible > 16384 {
		cap = min(cap, 2)
	} else if visible > 8192 {
		cap = min(cap, 4)
	}
	return clamp(cap, 1, max(ex.cfg.block_count, 1))
}

@(private)
lfm3_vk_tree_observe_slice :: proc(s: ^LFM3_Vk_Tree_State, max_gpu_ns: u64) {
	if s == nil || max_gpu_ns == 0 {
		return
	}
	s.last_max_gpu_ns = max_gpu_ns
	if s.slice_layers_cap <= 0 {
		s.slice_layers_cap = LFM3_VK_PERFORMANCE_PREFILL_LAYERS
	}
	if max_gpu_ns > LFM3_VK_TREE_ADAPTIVE_SPLIT_NS {
		s.slice_layers_cap = max(s.slice_layers_cap / 2, 1)
	} else if max_gpu_ns < LFM3_VK_TREE_ADAPTIVE_RECOVER_NS {
		s.slice_layers_cap = min(s.slice_layers_cap * 2, LFM3_VK_PERFORMANCE_PREFILL_LAYERS)
	}
}

@(private)
lfm3_vk_tree_vk_error :: proc(err: vk.Vk_Error) -> LFM3_Vk_Error {
	#partial switch err {
	case .None:
		return .None
	case .Device_Unsupported, .Shader_Features_Unsupported:
		return .Unsupported_Device
	case .Shader_Not_Found, .Shader_Read_Failed:
		return .Shader_Missing
	case .Invalid_Buffer_Size, .Invalid_Binding_Count:
		return .Invalid_Argument
	case .Buffer_Create_Failed, .Memory_Allocate_Failed, .Memory_Map_Failed:
		return .Buffer_Failed
	case .Descriptor_Set_Allocate_Failed:
		return .Descriptor_Failed
	case:
		return .Pipeline_Failed
	}
}

@(private)
lfm3_vk_tree_attn_groups :: proc(params: vk.Attn_Gqa_Tree_Params, dim128: bool) -> u32 {
	heads := params.n_head
	rows := u32(LFM3_VK_ATTN_PREFILL_TILE)
	if dim128 {
		ganged: u32
		ganged, rows = vk.attn_dim128_tile(params.n_head, params.n_head_kv, params.n_tokens)
		heads /= ganged
	}
	return heads * ((params.n_tokens + rows - 1) / rows)
}

@(private)
lfm3_vk_tree_write_kv_sets :: proc(ex: ^LFM3_Vk_Executor, s: ^LFM3_Vk_Tree_State) -> LFM3_Vk_Error {
	acts := &ex.acts
	g := lfm3_vk_gpu_slice
	for layer_index in 0 ..< ex.cfg.block_count {
		layer := &ex.layers[layer_index]
		if layer.kind != .Full_Attn && layer.kind != .SWA_Attn {
			continue
		}
		qk_parts := [vk.QK_NORM_ROPE_TREE_BINDINGS]Gpu_Slice{
			g(ex, acts.q),
			g(ex, acts.k),
			g(ex, acts.v),
			g(ex, layer.attn_q_norm),
			g(ex, layer.attn_k_norm),
			g(ex, ex.rope_freqs),
			g(ex, layer.k_cache),
			g(ex, layer.v_cache),
			lfm3_vk_host_slice(&s.depths_buf),
		}
		if vk.update_descriptor_ranges(&ex.ctx, s.ds_qk_norm_tree[layer_index], qk_parts[:]) != .None {
			return .Descriptor_Failed
		}
		attn_parts := [vk.ATTN_GQA_TREE_BINDINGS]Gpu_Slice{
			g(ex, acts.q),
			g(ex, acts.attn_out),
			g(ex, layer.k_cache),
			g(ex, layer.v_cache),
			g(ex, acts.attn_gate),
			g(ex, acts.q),
			g(ex, acts.q),
			lfm3_vk_host_slice(&s.tree_meta_buf),
		}
		if vk.update_descriptor_ranges(&ex.ctx, s.ds_attn_tree[layer_index], attn_parts[:]) != .None {
			return .Descriptor_Failed
		}
		if s.ds_attn_tree_split[layer_index] != 0 {
			split_parts := [vk.ATTN_GQA_TREE_BINDINGS]Gpu_Slice{
				g(ex, acts.q),
				lfm3_vk_host_slice(&s.attn_partials),
				g(ex, layer.k_cache),
				g(ex, layer.v_cache),
				g(ex, acts.attn_gate),
				g(ex, acts.q),
				g(ex, acts.q),
				lfm3_vk_host_slice(&s.tree_meta_buf),
			}
			if vk.update_descriptor_ranges(&ex.ctx, s.ds_attn_tree_split[layer_index], split_parts[:]) != .None {
				return .Descriptor_Failed
			}
		}
		if s.ds_attn_tree_merge[layer_index] != 0 {
			merge_parts := [LFM3_VK_ATTN_MERGE_BINDINGS]Gpu_Slice{
				g(ex, acts.q),
				g(ex, acts.attn_out),
				g(ex, layer.k_cache),
				g(ex, layer.v_cache),
				g(ex, acts.attn_gate),
				lfm3_vk_host_slice(&s.attn_partials),
			}
			if vk.update_descriptor_ranges(&ex.ctx, s.ds_attn_tree_merge[layer_index], merge_parts[:]) != .None {
				return .Descriptor_Failed
			}
		}
	}
	s.kv_generation = ex.kv_generation
	return .None
}

// lfm3_vk_tree_init initializes pipelines, staging buffers, device buffers, and
// descriptor sets for tree verification against `ex`.
//
// `tap_layers` is copied and owned by the returned state. `max_rows` must be in
// `1..=min(DFLASH2_MAX_TREE_ROWS, ex.max_batch)`. Destroy with
// `lfm3_vk_tree_destroy` before `lfm3_vk_destroy(ex)`.
lfm3_vk_tree_init :: proc(
	ex: ^LFM3_Vk_Executor,
	tap_layers: []i32,
	max_rows: int = 32,
) -> (
	state: LFM3_Vk_Tree_State,
	err: LFM3_Vk_Error,
) {
	vk.mem_use(.Compute)
	tracy.zone("load.tree_vk")
	if ex == nil || !ex.kernels_ready {
		return {}, .Invalid_Argument
	}
	if max_rows < 1 || max_rows > DFLASH2_MAX_TREE_ROWS {
		return {}, .Invalid_Argument
	}
	if max_rows > ex.max_batch {
		return {}, .Batch_Too_Large
	}
	cfg := &ex.cfg
	if cfg.key_length % 4 != 0 || cfg.key_length > LFM3_VK_ATTN_PREFILL_MAX_HEAD_DIM {
		return {}, .Unsupported_Device
	}
	if cfg.shortconv_l_cache > 9 {
		return {}, .Unsupported_Device
	}
	for l in tap_layers {
		if l < 0 || int(l) >= cfg.block_count {
			return {}, .Invalid_Argument
		}
	}

	allocator := ex.allocator
	if allocator.procedure == nil {
		allocator = context.allocator
	}
	state.exec = ex
	state.allocator = allocator
	state.max_rows = max_rows
	defer if err != .None {
		lfm3_vk_tree_destroy(&state)
	}

	if len(tap_layers) > 0 {
		copied := make([]i32, len(tap_layers), allocator)
		if copied == nil {
			return {}, .Out_Of_Memory
		}
		copy(copied, tap_layers)
		state.tap_layers = copied
	}

	// Create the 4 tree verification pipelines.
	typed := lfm3_vk_kv_typed(ex)
	kv_features := [2]vk.Bento_Feature{
		{feature = "attn_core::KvSpec", field = "Key", value = lfm3_vk_kv_feature_name(ex.cache_type_k)},
		{feature = "attn_core::KvSpec", field = "Value", value = lfm3_vk_kv_feature_name(ex.cache_type_v)},
	}
	features_slice := typed ? kv_features[:] : nil

	vk_err: vk.Vk_Error
	state.pipes.qk_norm_rope_tree, vk_err = vk.create_qk_norm_rope_tree_pipeline(&ex.ctx, typed, features_slice)
	if vk_err != .None {
		return {}, lfm3_vk_tree_vk_error(vk_err)
	}
	want_dim128 := cfg.key_length == 128 && ex.cache_type_k != .F32 && ex.cache_type_v != .F32
	state.pipes.attn_gqa_prefill_tree, state.pipes.attn_gqa_tree_is_dim128, vk_err =
		vk.create_attn_gqa_prefill_tree_pipeline(&ex.ctx, want_dim128, typed, features_slice)
	if vk_err == .Device_Unsupported && want_dim128 {
		state.pipes.attn_gqa_prefill_tree, state.pipes.attn_gqa_tree_is_dim128, vk_err =
			vk.create_attn_gqa_prefill_tree_pipeline(&ex.ctx, false, typed, features_slice)
	}
	if vk_err != .None {
		return {}, lfm3_vk_tree_vk_error(vk_err)
	}
	state.pipes.shortconv_tree, vk_err = vk.create_shortconv_tree_pipeline(&ex.ctx)
	if vk_err != .None {
		return {}, lfm3_vk_tree_vk_error(vk_err)
	}
	state.pipes.shortconv_commit, vk_err = vk.create_shortconv_commit_pipeline(&ex.ctx)
	if vk_err != .None {
		return {}, lfm3_vk_tree_vk_error(vk_err)
	}
	if cfg.key_length == 128 && cfg.value_length == 128 {
		state.attn_merge_pipe, vk_err = vk.create_compute_pipeline(
			&ex.ctx,
			"attn_gqa_merge.spv",
			LFM3_VK_ATTN_MERGE_BINDINGS,
			size_of(vk.Attn_Gqa_Tree_Params),
		)
		if vk_err != .None {
			return {}, lfm3_vk_tree_vk_error(vk_err)
		}
		partials_bytes := u64(max_rows) * u64(cfg.head_count) * u64(LFM3_VK_TREE_ATTN_MAX_SPLITS) * (128 + 2) * u64(size_of(f32))
		state.attn_partials, vk_err = vk.create_buffer(&ex.ctx, partials_bytes, .Device_Local)
		if vk_err != .None {
			return {}, .Buffer_Failed
		}
	}

	// Load multi-column GEMV and fused gate+up pipelines for small tree widths (M <= 5).
	max_m := min(max_rows, LFM3_VK_SPEC_MAX_M)
	if max_m >= 2 {
		push_size := u32(size_of(Lfm3_Vk_Gemv_M_Params))
		gate_names := [4]string{"gemv_gate_up_q4_k_m2.spv", "gemv_gate_up_q4_k_m3.spv", "gemv_gate_up_q4_k_m4.spv", "gemv_gate_up_q4_k_m5.spv"}
		for width in 2 ..= max_m {
			for names, kernel in VK_GEMV_M_SHADERS {
				if names.fixed[width - 2] == "" || ex.pipes.gemv[kernel].pipeline == 0 {
					continue
				}
				lfm3_vk_load_pipeline(ex, names.fixed[width - 2], 3, push_size, &state.gemv_m_fixed[kernel][width]) or_return
				if VK_GEMV_M_LDS[kernel][width - 2] != "" {
					lfm3_vk_load_pipeline(ex, VK_GEMV_M_LDS[kernel][width - 2], 3, push_size, &state.gemv_lds[kernel][width]) or_return
				}
			}
			if ex.pipes.gate_up.pipeline != 0 {
				lfm3_vk_load_pipeline(ex, gate_names[width - 2], 4, push_size, &state.gemv_gate_up[width]) or_return
				lfm3_vk_load_pipeline(ex, VK_GEMV_M_GATE_UP_Q4_K_LDS[width - 2], 4, push_size, &state.gemv_gate_up_lds[width]) or_return
			}
		}
	}

	// Host-visible coherent staging buffers.
	state.parents_buf, vk_err = vk.create_buffer(&ex.ctx, u64(max_rows) * u64(size_of(i32)), .Device_Mapped)
	if vk_err != .None {
		return {}, .Buffer_Failed
	}
	state.depths_buf, vk_err = vk.create_buffer(&ex.ctx, u64(max_rows) * u64(size_of(u32)), .Device_Mapped)
	if vk_err != .None {
		return {}, .Buffer_Failed
	}
	state.tree_meta_buf, vk_err = vk.create_buffer(&ex.ctx, u64(max_rows) * 4 * u64(size_of(u32)), .Device_Mapped)
	if vk_err != .None {
		return {}, .Buffer_Failed
	}
	state.path_nodes_buf, vk_err = vk.create_buffer(&ex.ctx, u64(DFLASH2_MAX_BLOCK) * u64(size_of(i32)), .Device_Mapped)
	if vk_err != .None {
		return {}, .Buffer_Failed
	}

	// Map ShortConv layers and allocate per-layer bcx stash buffer.
	emb := cfg.embedding_length
	state.conv_layer_idx = make([]int, cfg.block_count, allocator)
	if state.conv_layer_idx == nil {
		return {}, .Out_Of_Memory
	}
	conv_count := 0
	for layer_index in 0 ..< cfg.block_count {
		if ex.layers[layer_index].kind == .ShortConv {
			state.conv_layer_idx[layer_index] = conv_count
			conv_count += 1
		} else {
			state.conv_layer_idx[layer_index] = -1
		}
	}
	state.num_conv_layers = conv_count
	if conv_count > 0 {
		state.conv_bcx_offsets = make([]u64, conv_count, allocator)
		if state.conv_bcx_offsets == nil {
			return {}, .Out_Of_Memory
		}
		bcx_row_bytes := u64(LFM3_VK_TREE_BCX_COPIES * max_rows * 3 * emb) * u64(size_of(f32))
		align := max(ex.binding_alignment, 16)
		cursor := u64(0)
		for conv_idx in 0 ..< conv_count {
			state.conv_bcx_offsets[conv_idx] = lfm3_vk_align_up(cursor, align)
			cursor = state.conv_bcx_offsets[conv_idx] + bcx_row_bytes
		}
		state.tree_bcx_buf, vk_err = vk.create_buffer(&ex.ctx, cursor, .Device_Local)
		if vk_err != .None {
			return {}, .Buffer_Failed
		}
	}

	// Tap capture and compacted-taps buffers.
	if num_taps := len(state.tap_layers); num_taps > 0 {
		tap_row_bytes := u64(num_taps * emb) * u64(size_of(f32))
		state.tree_taps_buf, vk_err = vk.create_buffer(&ex.ctx, u64(max_rows) * tap_row_bytes, .Device_Local)
		if vk_err != .None {
			return {}, .Buffer_Failed
		}
		state.accepted_taps_buf, vk_err = vk.create_buffer(&ex.ctx, u64(DFLASH2_MAX_BLOCK) * tap_row_bytes, .Device_Local)
		if vk_err != .None {
			return {}, .Buffer_Failed
		}
	}

	// Scratch buffer for single-barrier KV compaction when in-place waves > 2.
	total_kv_row_bytes := u64(0)
	for layer_index in 0 ..< cfg.block_count {
		layer := &ex.layers[layer_index]
		if layer.kind != .Full_Attn && layer.kind != .SWA_Attn {
			continue
		}
		total_kv_row_bytes += lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.key_length, ex.cache_type_k)
		total_kv_row_bytes += lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.value_length, ex.cache_type_v)
	}
	if total_kv_row_bytes > 0 {
		state.kv_compact_buf, vk_err = vk.create_buffer(&ex.ctx, u64(DFLASH2_MAX_BLOCK) * total_kv_row_bytes, .Device_Local)
		if vk_err != .None {
			return {}, .Buffer_Failed
		}
	}

	// Head staging and argmax readback buffers.
	state.verify_lm_in, vk_err = vk.create_buffer(&ex.ctx, u64(max_rows * emb) * u64(size_of(f32)), .Device_Local)
	if vk_err != .None {
		return {}, .Buffer_Failed
	}
	state.verify_logits, vk_err = vk.create_buffer(&ex.ctx, u64(max_rows * cfg.vocab_size) * u64(size_of(f32)), .Device_Local)
	if vk_err != .None {
		return {}, .Buffer_Failed
	}
	partials_bytes := u64(max_rows) * u64(ex.argmax_groups) * 2 * u64(size_of(u32))
	state.argmax_partials, vk_err = vk.create_buffer(&ex.ctx, partials_bytes, .Readback)
	if vk_err != .None {
		return {}, .Buffer_Failed
	}

	// Allocate per-layer descriptor sets.
	state.ds_qk_norm_tree = make([]vulkan.DescriptorSet, cfg.block_count, allocator)
	state.ds_attn_tree = make([]vulkan.DescriptorSet, cfg.block_count, allocator)
	state.ds_attn_tree_split = make([]vulkan.DescriptorSet, cfg.block_count, allocator)
	state.ds_attn_tree_merge = make([]vulkan.DescriptorSet, cfg.block_count, allocator)
	state.ds_in_proj_tree = make([]vulkan.DescriptorSet, cfg.block_count, allocator)
	state.ds_shortconv_tree = make([]vulkan.DescriptorSet, cfg.block_count, allocator)
	state.ds_shortconv_commit = make([]vulkan.DescriptorSet, cfg.block_count, allocator)
	if state.ds_qk_norm_tree == nil || state.ds_attn_tree == nil ||
	   state.ds_attn_tree_split == nil || state.ds_attn_tree_merge == nil ||
	   state.ds_in_proj_tree == nil || state.ds_shortconv_tree == nil || state.ds_shortconv_commit == nil {
		return {}, .Out_Of_Memory
	}

	acts := &ex.acts
	g := lfm3_vk_gpu_slice
	bcx_slice_bytes := u64(LFM3_VK_TREE_BCX_COPIES * max_rows * 3 * emb) * u64(size_of(f32))
	for layer_index in 0 ..< cfg.block_count {
		layer := &ex.layers[layer_index]
		switch layer.kind {
		case .ShortConv:
			conv_idx := state.conv_layer_idx[layer_index]
			bcx_slice := Gpu_Slice{
				buffer = &state.tree_bcx_buf,
				offset = state.conv_bcx_offsets[conv_idx],
				size   = bcx_slice_bytes,
			}
			in_kernel, in_ok := lfm3_vk_kernel(layer.shortconv_in_proj.dtype)
			if !in_ok {
				return {}, .Weights_Load
			}
			// Write in_proj directly into tree_bcx_buf (zero copy).
			lfm3_vk_make_set_into(
				ex,
				lfm3_vk_gemm_pipeline(ex, in_kernel),
				&state.ds_in_proj_tree[layer_index],
				g(ex, layer.shortconv_in_proj),
				g(ex, acts.h),
				bcx_slice,
			) or_return
			lfm3_vk_make_set_into(
				ex,
				&state.pipes.shortconv_tree,
				&state.ds_shortconv_tree[layer_index],
				bcx_slice,
				g(ex, layer.shortconv_conv),
				g(ex, layer.conv_state),
				g(ex, acts.q),
				lfm3_vk_host_slice(&state.parents_buf),
			) or_return
			lfm3_vk_make_set_into(
				ex,
				&state.pipes.shortconv_commit,
				&state.ds_shortconv_commit[layer_index],
				bcx_slice,
				g(ex, layer.conv_state),
				lfm3_vk_host_slice(&state.path_nodes_buf),
			) or_return
		case .Full_Attn, .SWA_Attn:
			lfm3_vk_alloc_set(ex, &state.pipes.qk_norm_rope_tree, &state.ds_qk_norm_tree[layer_index]) or_return
			lfm3_vk_alloc_set(ex, &state.pipes.attn_gqa_prefill_tree, &state.ds_attn_tree[layer_index]) or_return
			if state.attn_partials.handle != 0 && state.attn_merge_pipe.pipeline != 0 {
				lfm3_vk_alloc_set(ex, &state.pipes.attn_gqa_prefill_tree, &state.ds_attn_tree_split[layer_index]) or_return
				lfm3_vk_alloc_set(ex, &state.attn_merge_pipe, &state.ds_attn_tree_merge[layer_index]) or_return
			}
		}
	}
	lfm3_vk_tree_write_kv_sets(ex, &state) or_return

	// Final norm, LM head, and argmax descriptor sets.
	rows_bytes := u64(max_rows * emb) * u64(size_of(f32))
	lm_in_slice := Gpu_Slice{buffer = &state.verify_lm_in, offset = 0, size = rows_bytes}
	lfm3_vk_make_set_into(
		ex,
		&ex.pipes.rms_norm,
		&state.ds_final_norm,
		Gpu_Slice{buffer = &ex.act_buffer, offset = ex.final_x.offset, size = rows_bytes},
		Gpu_Slice{buffer = &ex.act_buffer, offset = ex.final_x.offset, size = rows_bytes},
		g(ex, ex.output_norm),
		lm_in_slice,
	) or_return
	lm_kernel, lm_ok := lfm3_vk_kernel(ex.output.dtype)
	if !lm_ok {
		return {}, .Weights_Load
	}
	lfm3_vk_make_set_into(
		ex,
		lfm3_vk_gemm_pipeline(ex, lm_kernel),
		&state.ds_lm_head,
		g(ex, ex.output),
		lm_in_slice,
		lfm3_vk_host_slice(&state.verify_logits),
	) or_return
	lfm3_vk_make_set_into(
		ex,
		&ex.pipes.argmax,
		&state.ds_argmax,
		lfm3_vk_host_slice(&state.verify_logits),
		lfm3_vk_host_slice(&state.argmax_partials),
	) or_return

	state.ready = true
	return state, .None
}

// lfm3_vk_tree_destroy releases pipelines, buffers, and owned host slices. The
// descriptor sets belong to `exec.descriptors`, so destroy this state before
// (or with) the executor. Safe to call on a zeroed or already-destroyed state.
lfm3_vk_tree_destroy :: proc(s: ^LFM3_Vk_Tree_State) {
	if s == nil {
		return
	}
	allocator := s.allocator
	if allocator.procedure == nil {
		allocator = context.allocator
	}
	if s.exec != nil && s.exec.ctx.device != nil {
		ctx := &s.exec.ctx
		vk.destroy_tree_pipelines(ctx, &s.pipes)
		vk.destroy_compute_pipeline(ctx, &s.attn_merge_pipe)
		for &widths in s.gemv_m_fixed {
			for &pipeline in widths {
				vk.destroy_compute_pipeline(ctx, &pipeline)
			}
		}
		for &widths in s.gemv_lds {
			for &pipeline in widths {
				vk.destroy_compute_pipeline(ctx, &pipeline)
			}
		}
		for &pipeline in s.gemv_gate_up {
			vk.destroy_compute_pipeline(ctx, &pipeline)
		}
		for &pipeline in s.gemv_gate_up_lds {
			vk.destroy_compute_pipeline(ctx, &pipeline)
		}
		vk.destroy_buffer(ctx, &s.parents_buf)
		vk.destroy_buffer(ctx, &s.depths_buf)
		vk.destroy_buffer(ctx, &s.tree_meta_buf)
		vk.destroy_buffer(ctx, &s.path_nodes_buf)
		vk.destroy_buffer(ctx, &s.tree_bcx_buf)
		vk.destroy_buffer(ctx, &s.tree_taps_buf)
		vk.destroy_buffer(ctx, &s.accepted_taps_buf)
		vk.destroy_buffer(ctx, &s.kv_compact_buf)
		vk.destroy_buffer(ctx, &s.verify_lm_in)
		vk.destroy_buffer(ctx, &s.verify_logits)
		vk.destroy_buffer(ctx, &s.attn_partials)
		vk.destroy_buffer(ctx, &s.argmax_partials)
		vk.destroy_buffer(ctx, &s.verify_logits_readback)
	}
	delete(s.tap_layers, allocator)
	delete(s.conv_layer_idx, allocator)
	delete(s.conv_bcx_offsets, allocator)
	delete(s.ds_qk_norm_tree, allocator)
	delete(s.ds_attn_tree, allocator)
	delete(s.ds_attn_tree_split, allocator)
	delete(s.ds_attn_tree_merge, allocator)
	delete(s.ds_in_proj_tree, allocator)
	delete(s.ds_shortconv_tree, allocator)
	delete(s.ds_shortconv_commit, allocator)
	s^ = {}
}

@(private)
lfm3_vk_tree_ensure_logits_readback :: proc(s: ^LFM3_Vk_Tree_State) -> LFM3_Vk_Error {
	if s.verify_logits_readback.handle != 0 {
		return .None
	}
	bytes := u64(s.max_rows) * u64(s.exec.cfg.vocab_size) * u64(size_of(f32))
	buf, err := vk.create_buffer(&s.exec.ctx, bytes, .Readback)
	if err != .None {
		return .Buffer_Failed
	}
	s.verify_logits_readback = buf
	return .None
}

@(private)
lfm3_vk_tree_dispatch_argmax :: proc(
	ex: ^LFM3_Vk_Executor,
	s: ^LFM3_Vk_Tree_State,
	command: ^vk.Command,
	tokens: int,
) {
	params := Lfm3_Vk_Argmax_Params {
		count  = u32(ex.cfg.vocab_size),
		groups = u32(ex.argmax_groups),
		stride = u32(LFM3_VK_ARGMAX_LANES * LFM3_VK_ARGMAX_PER_THREAD),
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.argmax)
	lfm3_vk_bind_set(command, s.ds_argmax)
	vk.cmd_push_constants(command, &ex.pipes.argmax, &params, size_of(params))
	vk.cmd_dispatch(command, params.groups, u32(tokens), 1)
}

@(private)
lfm3_vk_tree_finish_argmax :: proc(ex: ^LFM3_Vk_Executor, s: ^LFM3_Vk_Tree_State, step: int) -> i32 {
	groups := ex.argmax_groups
	base := step * groups * 2
	partials := (cast([^]u32)s.argmax_partials.mapped)[base:base + groups * 2]
	best_key := u32(0)
	best_index := u32(0)
	for group in 0 ..< groups {
		key := partials[group * 2 + 0]
		if key > best_key {
			best_key = key
			best_index = partials[group * 2 + 1]
		}
	}
	return i32(best_index)
}

// lfm3_vk_tree_dispatch_matmul records one matmul of the tree pass. `output_tokens`
// is the token capacity of the bound output, which bounds how far a small GEMM
// may split; end each group with lfm3_vk_matmul_barrier.
@(private)
lfm3_vk_tree_dispatch_matmul :: proc(
	ex: ^LFM3_Vk_Executor,
	s: ^LFM3_Vk_Tree_State,
	command: ^vk.Command,
	gemv_set, gemm_set: vulkan.DescriptorSet,
	weight: Gpu_Tensor,
	tokens: int,
	output_tokens: int,
) {
	kernel, supported := lfm3_vk_kernel(weight.dtype)
	ensure(supported, "weight dtype has no LFM3 kernel")
	if tokens >= 2 && tokens <= LFM3_VK_SPEC_MAX_M && !lfm3_vk_small_m_prefers_gemm(ex, weight) {
		pipeline := &s.gemv_m_fixed[kernel][tokens]
		if pipeline.pipeline != 0 {
			plan, groups := lfm3_vk_dense_plan(weight)
			if weight.cols % 256 == 0 && weight.rows >= 1024 && s.gemv_lds[kernel][tokens].pipeline != 0 {
				pipeline = &s.gemv_lds[kernel][tokens]
				groups = u32((weight.rows + VK_GEMV_M_LDS_ROWS - 1) / VK_GEMV_M_LDS_ROWS)
			}
			params := Lfm3_Vk_Gemv_M_Params {
				n                  = plan.n,
				k                  = plan.k,
				output_offset      = plan.output_offset,
				lanes_per_row_log2 = plan.lanes_per_row_log2,
				m                  = u32(tokens),
				x_offset           = 0,
			}
			vk.cmd_bind_pipeline(command, pipeline)
			lfm3_vk_bind_set(command, gemv_set)
			vk.cmd_push_constants(command, pipeline, &params, size_of(params))
			lfm3_vk_describe(command, weight, tokens)
			vk.cmd_dispatch(command, groups)
			return
		}
	}
	lfm3_vk_dispatch_matmul(ex, command, gemv_set, gemm_set, weight, tokens, split_room = output_tokens / tokens)
}

@(private)
lfm3_vk_tree_record_slice :: proc(
	ex: ^LFM3_Vk_Executor,
	s: ^LFM3_Vk_Tree_State,
	command: ^vk.Command,
	m, pos: int,
	first_layer, end_layer: int,
	readback_logits: bool,
) {
	tracy.zone("lfm3.record", u64(first_layer))
	vk.cmd_trace_phase(command, "verify")
	cfg := &ex.cfg
	emb := cfg.embedding_length
	ff := cfg.feed_forward_length

	if first_layer == 0 {
		lfm3_vk_dispatch_embed(ex, command, m)
	}
	vk.cmd_barrier_compute(command)

	layer_cap := ex.ctx.low_priority ? vk.MAX_LAYERS_PER_SUBMIT : LFM3_VK_PERFORMANCE_PREFILL_LAYERS
	for layer_index in first_layer ..< end_layer {
		vk.cmd_record_layer(command, cap = layer_cap, label = "lfm3_tree")
		vk.cmd_trace_layer(command, layer_index)
		layer := &ex.layers[layer_index]

		if layer_index == 0 {
			lfm3_vk_dispatch_norm(ex, command, layer.ds_norm, m)
			vk.cmd_barrier_compute(command)
		}

		switch layer.kind {
		case .ShortConv:
			// in_proj writes directly into s.tree_bcx_buf[conv_bcx_offsets[conv_idx]].
			lfm3_vk_tree_dispatch_matmul(ex, s, command, s.ds_in_proj_tree[layer_index], s.ds_in_proj_tree[layer_index], layer.shortconv_in_proj, m, LFM3_VK_TREE_BCX_COPIES * s.max_rows)
			lfm3_vk_matmul_barrier(ex, command)

			conv_params := vk.Shortconv_Tree_Params {
				n_tokens = u32(m),
				d_inner  = u32(emb),
				l_cache  = u32(cfg.shortconv_l_cache),
			}
			vk.cmd_bind_pipeline(command, &s.pipes.shortconv_tree)
			lfm3_vk_bind_set(command, s.ds_shortconv_tree[layer_index])
			vk.cmd_push_constants(command, &s.pipes.shortconv_tree, &conv_params, size_of(conv_params))
			vk.cmd_dispatch(command, u32((emb + 63) / 64), u32(m), 1)
			vk.cmd_barrier_compute(command)

			lfm3_vk_tree_dispatch_matmul(ex, s, command, layer.ds_out_proj_g, layer.ds_out_proj_m, layer.shortconv_out_proj, m, ex.max_batch)
			lfm3_vk_matmul_barrier(ex, command)

		case .Full_Attn, .SWA_Attn:
			lfm3_vk_tree_dispatch_matmul(ex, s, command, layer.ds_q_g, layer.ds_q_m, layer.attn_q, m, ex.max_batch)
			lfm3_vk_tree_dispatch_matmul(ex, s, command, layer.ds_k_g, layer.ds_k_m, layer.attn_k, m, ex.max_batch)
			lfm3_vk_tree_dispatch_matmul(ex, s, command, layer.ds_v_g, layer.ds_v_m, layer.attn_v, m, ex.max_batch)
			lfm3_vk_tree_dispatch_matmul(ex, s, command, layer.ds_gate_g, layer.ds_gate_m, layer.attn_gate, m, ex.max_batch)
			lfm3_vk_matmul_barrier(ex, command)

			qk_params := vk.Qk_Norm_Rope_Tree_Params {
				n_tokens     = u32(m),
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
			vk.cmd_bind_pipeline(command, &s.pipes.qk_norm_rope_tree)
			lfm3_vk_bind_set(command, s.ds_qk_norm_tree[layer_index])
			vk.cmd_push_constants(command, &s.pipes.qk_norm_rope_tree, &qk_params, size_of(qk_params))
			vk.cmd_dispatch(command, u32(m * (cfg.head_count + layer.n_head_kv)))
			vk.cmd_barrier_compute(command)

			attn_params := vk.Attn_Gqa_Tree_Params {
				n_tokens     = u32(m),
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
			groups_x := lfm3_vk_tree_attn_groups(attn_params, s.pipes.attn_gqa_tree_is_dim128)
			visible := layer.kind == .SWA_Attn && cfg.sliding_window > 0 ? min(pos + m, cfg.sliding_window) : (pos + m)
			splits := 1
			if s.attn_partials.handle != 0 && s.attn_merge_pipe.pipeline != 0 && visible >= LFM3_VK_TREE_ATTN_SPLIT_MIN_KEYS {
				max_splits := min(
					LFM3_VK_TREE_ATTN_MAX_SPLITS,
					max(1, LFM3_VK_TREE_ATTN_SPLIT_TARGET_WGS / max(int(groups_x), 1)),
					int(ex.ctx.caps.max_compute_workgroup_count[1]),
				)
				splits = clamp((visible + LFM3_VK_TREE_ATTN_SPLIT_KEYS_PER_WG - 1) / LFM3_VK_TREE_ATTN_SPLIT_KEYS_PER_WG, 1, max_splits)
			}
			if splits > 1 {
				attn_params.splits = u32(splits)
				vk.cmd_bind_pipeline(command, &s.pipes.attn_gqa_prefill_tree)
				lfm3_vk_bind_set(command, s.ds_attn_tree_split[layer_index])
				vk.cmd_push_constants(command, &s.pipes.attn_gqa_prefill_tree, &attn_params, size_of(attn_params))
				vk.cmd_dispatch(command, groups_x, u32(splits), 1)
				vk.cmd_barrier_compute(command)
				vk.cmd_bind_pipeline(command, &s.attn_merge_pipe)
				lfm3_vk_bind_set(command, s.ds_attn_tree_merge[layer_index])
				vk.cmd_push_constants(command, &s.attn_merge_pipe, &attn_params, size_of(attn_params))
				vk.cmd_dispatch(command, u32(cfg.head_count), LFM3_VK_ATTN_MERGE_GROUPS, u32(m))
			} else {
				vk.cmd_bind_pipeline(command, &s.pipes.attn_gqa_prefill_tree)
				lfm3_vk_bind_set(command, s.ds_attn_tree[layer_index])
				vk.cmd_push_constants(command, &s.pipes.attn_gqa_prefill_tree, &attn_params, size_of(attn_params))
				vk.cmd_dispatch(command, groups_x)
			}
			vk.cmd_barrier_compute(command)

			lfm3_vk_tree_dispatch_matmul(ex, s, command, layer.ds_attn_out_g, layer.ds_attn_out_m, layer.attn_output, m, ex.max_batch)
			lfm3_vk_matmul_barrier(ex, command)
		}

		lfm3_vk_dispatch_res_norm(ex, command, layer.ds_res_mid, m, layer.has_post_attention_norm, true)
		vk.cmd_barrier_compute(command)

		if m >= 2 && m <= LFM3_VK_SPEC_MAX_M && layer.ds_gate_up != 0 && s.gemv_gate_up[m].pipeline != 0 {
			pipeline := &s.gemv_gate_up[m]
			plan, groups := lfm3_vk_gemv_plan(ff, layer.ffn_gate.cols, LFM3_VK_GEMV_FUSED_ROWS_PER_LANE, ex.ctx.caps.subgroup_size)
			if layer.ffn_gate.cols % 256 == 0 && s.gemv_gate_up_lds[m].pipeline != 0 {
				pipeline = &s.gemv_gate_up_lds[m]
				groups = u32((ff + VK_GEMV_M_LDS_GATE_UP_ROWS - 1) / VK_GEMV_M_LDS_GATE_UP_ROWS)
			}
			params := Lfm3_Vk_Gemv_M_Params{n = plan.n, k = plan.k, lanes_per_row_log2 = plan.lanes_per_row_log2, m = u32(m)}
			vk.cmd_bind_pipeline(command, pipeline)
			lfm3_vk_bind_set(command, layer.ds_gate_up)
			vk.cmd_push_constants(command, pipeline, &params, size_of(params))
			lfm3_vk_describe(command, layer.ffn_gate, m, layer.ffn_up.bytes)
			vk.cmd_dispatch(command, groups)
		} else if lfm3_vk_dispatch_gemm_gate_up(ex, command, layer, m) {
			// Fused small-M gate + up + SwiGLU directly into acts.buf.
		} else {
			lfm3_vk_tree_dispatch_matmul(ex, s, command, layer.ds_ffn_gate_g, layer.ds_ffn_gate_m, layer.ffn_gate, m, ex.max_batch)
			lfm3_vk_tree_dispatch_matmul(ex, s, command, layer.ds_ffn_up_g, layer.ds_ffn_up_m, layer.ffn_up, m, ex.max_batch)
			lfm3_vk_matmul_barrier(ex, command)
			lfm3_vk_dispatch_swiglu(ex, command, layer.ds_swiglu, m * ff)
		}
		vk.cmd_barrier_compute(command)

		lfm3_vk_tree_dispatch_matmul(ex, s, command, layer.ds_ffn_down_g, layer.ds_ffn_down_m, layer.ffn_down, m, ex.max_batch)
		lfm3_vk_matmul_barrier(ex, command)

		lfm3_vk_dispatch_res_norm(
			ex,
			command,
			layer.ds_res_tail,
			m,
			layer.has_post_ffw_norm,
			layer_index + 1 < cfg.block_count,
		)
		vk.cmd_barrier_compute(command)

		if len(s.tap_layers) > 0 && s.tree_taps_buf.handle != 0 {
			lfm3_vk_record_layer_taps(
				ex, command, layer_index, m,
				s.tap_layers, s.tree_taps_buf.handle, 0, s.max_rows,
			)
		}
	}

	vk.cmd_trace_layer(command, nil)
	if end_layer < cfg.block_count {
		return
	}

	lfm3_vk_dispatch_norm(ex, command, s.ds_final_norm, m)
	vk.cmd_barrier_compute(command)
	lfm3_vk_tree_dispatch_matmul(ex, s, command, s.ds_lm_head, s.ds_lm_head, ex.output, m, s.max_rows)
	if readback_logits {
		to_transfer := vulkan.MemoryBarrier {
			sType         = .MEMORY_BARRIER,
			srcAccessMask = {.SHADER_WRITE},
			dstAccessMask = {.TRANSFER_READ},
		}
		vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &to_transfer, 0, nil, 0, nil)
		copy_region := vulkan.BufferCopy {
			size = vulkan.DeviceSize(m * cfg.vocab_size) * vulkan.DeviceSize(size_of(f32)),
		}
		{
			vk.gpu_zone(&ex.ctx, command.buffer, "copy.logits", u64(copy_region.size))
			vulkan.CmdCopyBuffer(command.buffer, s.verify_logits.handle, s.verify_logits_readback.handle, 1, &copy_region)
		}
	} else {
		vk.cmd_barrier_compute(command)
		lfm3_vk_tree_dispatch_argmax(ex, s, command, m)
	}
	vk.cmd_barrier_host_read(command)
}

@(private)
lfm3_vk_tree_commit :: proc(
	ex: ^LFM3_Vk_Executor,
	s: ^LFM3_Vk_Tree_State,
	pos: int,
	res: ^DFlash2_Verify_Result,
	inject_drafter: ^DFlash2_Vk_Engine = nil,
) -> LFM3_Vk_Error {
	tracy.zone("lfm3.tree_commit")
	cfg := &ex.cfg
	emb := cfg.embedding_length
	path_len := res.accepted_count + 1
	path_dst := (cast([^]i32)s.path_nodes_buf.mapped)[:path_len]
	copy(path_dst, res.path_nodes[:path_len])

	slot := ex.active_slot
	command, cmd_err := lfm3_vk_cmd_begin(ex, slot)
	if cmd_err != .None {
		return cmd_err
	}
	vk.cmd_trace_phase(&command, "verify")

	// 1. Advance every ShortConv layer's state along the accepted path.
	if cfg.shortconv_l_cache > 1 {
		commit_params := vk.Shortconv_Commit_Params {
			path_len = u32(path_len),
			d_inner  = u32(emb),
			l_cache  = u32(cfg.shortconv_l_cache),
		}
		groups := u32((emb + 63) / 64)
		for layer_index in 0 ..< cfg.block_count {
			if ex.layers[layer_index].kind != .ShortConv {
				continue
			}
			vk.cmd_trace_layer(&command, layer_index)
			vk.cmd_bind_pipeline(&command, &s.pipes.shortconv_commit)
			lfm3_vk_bind_set(&command, s.ds_shortconv_commit[layer_index])
			vk.cmd_push_constants(&command, &s.pipes.shortconv_commit, &commit_params, size_of(commit_params))
			vk.cmd_dispatch(&command, groups, 1, 1)
		}
		vk.cmd_trace_layer(&command, nil)
	}

	// 2. Compact accepted KV rows into slots pos + 1 ..= pos + accepted_count.
	// Topological order guarantees src > dst for every moving step.
	// Batch disjoint copies across all layers with zero TRANSFER -> TRANSFER
	// barriers; emit a single barrier for 2-wave overlaps or when staging
	// through `kv_compact_buf` for chains of 3+ overlapping rows.
	Copy_Step :: struct {
		src: int,
		dst: int,
	}
	steps: [DFLASH2_MAX_BLOCK]Copy_Step
	step_count := 0
	min_dst := max(int)
	max_src := 0
	waves := 0
	wave_reads: u64 = 0
	split_idx := -1
	for j in 1 ..= res.accepted_count {
		src := int(res.path_nodes[j])
		if src == j {
			continue
		}
		if step_count == 0 {
			waves = 1
		} else if (wave_reads & (u64(1) << u64(j))) != 0 {
			if waves == 1 {
				split_idx = step_count
			}
			waves += 1
			wave_reads = 0
		}
		wave_reads |= u64(1) << u64(src)
		steps[step_count] = {src = src, dst = j}
		step_count += 1
		if j < min_dst {
			min_dst = j
		}
		if src > max_src {
			max_src = src
		}
	}

	if step_count > 0 {
		ring_alias := false
		for layer_index in 0 ..< cfg.block_count {
			layer := &ex.layers[layer_index]
			if (layer.kind != .Full_Attn && layer.kind != .SWA_Attn) || layer.kv_ring_mask == 0 {
				continue
			}
			if max_src - min_dst >= int(layer.kv_ring_mask) + 1 {
				ring_alias = true
				break
			}
		}

		emit_barrier := proc(cb: vulkan.CommandBuffer) {
			order := vulkan.MemoryBarrier {
				sType         = .MEMORY_BARRIER,
				srcAccessMask = {.TRANSFER_READ, .TRANSFER_WRITE},
				dstAccessMask = {.TRANSFER_READ, .TRANSFER_WRITE},
			}
			vulkan.CmdPipelineBarrier(cb, {.TRANSFER}, {.TRANSFER}, {}, 1, &order, 0, nil, 0, nil)
		}

		Copy_Batch :: struct {
			ctx:     ^vk.Compute_Context,
			cb:      vulkan.CommandBuffer,
			src_buf: vulkan.Buffer,
			dst_buf: vulkan.Buffer,
			regions: [64]vulkan.BufferCopy,
			count:   int,
		}
		flush_batch :: proc(b: ^Copy_Batch) {
			if b.count > 0 {
				{
					bytes: u64
					when tracy.ENABLED {
						for region in b.regions[:b.count] {
							bytes += u64(region.size)
						}
					}
					vk.gpu_zone(b.ctx, b.cb, "copy.kv", bytes)
					vulkan.CmdCopyBuffer(b.cb, b.src_buf, b.dst_buf, u32(b.count), &b.regions[0])
				}
				b.count = 0
			}
		}
		push_copy :: proc(b: ^Copy_Batch, region: vulkan.BufferCopy) {
			if b.count == len(b.regions) {
				flush_batch(b)
			}
			b.regions[b.count] = region
			b.count += 1
		}

		if !ring_alias && waves <= 2 {
			batch := Copy_Batch {
				ctx     = &ex.ctx,
				cb      = command.buffer,
				src_buf = ex.state_buffer.handle,
				dst_buf = ex.state_buffer.handle,
			}
			first_end := waves == 2 ? split_idx : step_count
			for w in 0 ..< waves {
				if w > 0 {
					flush_batch(&batch)
					emit_barrier(command.buffer)
				}
				lo := w == 0 ? 0 : first_end
				hi := w == 0 ? first_end : step_count
				for layer_index in 0 ..< cfg.block_count {
					layer := &ex.layers[layer_index]
					if layer.kind != .Full_Attn && layer.kind != .SWA_Attn {
						continue
					}
					k_row_bytes := lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.key_length, ex.cache_type_k)
					v_row_bytes := lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.value_length, ex.cache_type_v)
					for i in lo ..< hi {
						st := steps[i]
						src_row := u64(pos + st.src)
						dst_row := u64(pos + st.dst)
						if layer.kv_ring_mask != 0 {
							mask := u64(layer.kv_ring_mask)
							src_row &= mask
							dst_row &= mask
						}
						push_copy(&batch, {
							srcOffset = vulkan.DeviceSize(layer.k_cache.offset + src_row * k_row_bytes),
							dstOffset = vulkan.DeviceSize(layer.k_cache.offset + dst_row * k_row_bytes),
							size      = vulkan.DeviceSize(k_row_bytes),
						})
						push_copy(&batch, {
							srcOffset = vulkan.DeviceSize(layer.v_cache.offset + src_row * v_row_bytes),
							dstOffset = vulkan.DeviceSize(layer.v_cache.offset + dst_row * v_row_bytes),
							size      = vulkan.DeviceSize(v_row_bytes),
						})
					}
				}
			}
			flush_batch(&batch)
		} else if !ring_alias && s.kv_compact_buf.handle != 0 {
			to_scratch := Copy_Batch {
				ctx     = &ex.ctx,
				cb      = command.buffer,
				src_buf = ex.state_buffer.handle,
				dst_buf = s.kv_compact_buf.handle,
			}
			scratch_off := u64(0)
			for layer_index in 0 ..< cfg.block_count {
				layer := &ex.layers[layer_index]
				if layer.kind != .Full_Attn && layer.kind != .SWA_Attn {
					continue
				}
				k_row_bytes := lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.key_length, ex.cache_type_k)
				v_row_bytes := lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.value_length, ex.cache_type_v)
				stride := k_row_bytes + v_row_bytes
				for i in 0 ..< step_count {
					src_row := u64(pos + steps[i].src)
					if layer.kv_ring_mask != 0 {
						src_row &= u64(layer.kv_ring_mask)
					}
					row_scratch := scratch_off + u64(i) * stride
					push_copy(&to_scratch, {
						srcOffset = vulkan.DeviceSize(layer.k_cache.offset + src_row * k_row_bytes),
						dstOffset = vulkan.DeviceSize(row_scratch),
						size      = vulkan.DeviceSize(k_row_bytes),
					})
					push_copy(&to_scratch, {
						srcOffset = vulkan.DeviceSize(layer.v_cache.offset + src_row * v_row_bytes),
						dstOffset = vulkan.DeviceSize(row_scratch + k_row_bytes),
						size      = vulkan.DeviceSize(v_row_bytes),
					})
				}
				scratch_off += u64(DFLASH2_MAX_BLOCK) * stride
			}
			flush_batch(&to_scratch)
			emit_barrier(command.buffer)

			from_scratch := Copy_Batch {
				ctx     = &ex.ctx,
				cb      = command.buffer,
				src_buf = s.kv_compact_buf.handle,
				dst_buf = ex.state_buffer.handle,
			}
			scratch_off = 0
			for layer_index in 0 ..< cfg.block_count {
				layer := &ex.layers[layer_index]
				if layer.kind != .Full_Attn && layer.kind != .SWA_Attn {
					continue
				}
				k_row_bytes := lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.key_length, ex.cache_type_k)
				v_row_bytes := lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.value_length, ex.cache_type_v)
				stride := k_row_bytes + v_row_bytes
				for i in 0 ..< step_count {
					dst_row := u64(pos + steps[i].dst)
					if layer.kv_ring_mask != 0 {
						dst_row &= u64(layer.kv_ring_mask)
					}
					row_scratch := scratch_off + u64(i) * stride
					push_copy(&from_scratch, {
						srcOffset = vulkan.DeviceSize(row_scratch),
						dstOffset = vulkan.DeviceSize(layer.k_cache.offset + dst_row * k_row_bytes),
						size      = vulkan.DeviceSize(k_row_bytes),
					})
					push_copy(&from_scratch, {
						srcOffset = vulkan.DeviceSize(row_scratch + k_row_bytes),
						dstOffset = vulkan.DeviceSize(layer.v_cache.offset + dst_row * v_row_bytes),
						size      = vulkan.DeviceSize(v_row_bytes),
					})
				}
				scratch_off += u64(DFLASH2_MAX_BLOCK) * stride
			}
			flush_batch(&from_scratch)
		} else {
			for i in 0 ..< step_count {
				if i > 0 {
					emit_barrier(command.buffer)
				}
				st := steps[i]
				for layer_index in 0 ..< cfg.block_count {
					layer := &ex.layers[layer_index]
					if layer.kind != .Full_Attn && layer.kind != .SWA_Attn {
						continue
					}
					src_row := u64(pos + st.src)
					dst_row := u64(pos + st.dst)
					if layer.kv_ring_mask != 0 {
						mask := u64(layer.kv_ring_mask)
						src_row &= mask
						dst_row &= mask
					}
					k_row_bytes := lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.key_length, ex.cache_type_k)
					v_row_bytes := lfm3_vk_kv_cache_bytes(1, layer.n_head_kv * cfg.value_length, ex.cache_type_v)
					regions := [2]vulkan.BufferCopy{
						{
							srcOffset = vulkan.DeviceSize(layer.k_cache.offset + src_row * k_row_bytes),
							dstOffset = vulkan.DeviceSize(layer.k_cache.offset + dst_row * k_row_bytes),
							size      = vulkan.DeviceSize(k_row_bytes),
						},
						{
							srcOffset = vulkan.DeviceSize(layer.v_cache.offset + src_row * v_row_bytes),
							dstOffset = vulkan.DeviceSize(layer.v_cache.offset + dst_row * v_row_bytes),
							size      = vulkan.DeviceSize(v_row_bytes),
						},
					}
					vk.cmd_trace_layer(&command, layer_index)
					{
						vk.gpu_zone(&ex.ctx, command.buffer, "copy.kv", u64(regions[0].size + regions[1].size))
						vulkan.CmdCopyBuffer(command.buffer, ex.state_buffer.handle, ex.state_buffer.handle, 2, &regions[0])
					}
				}
			}
		}
	}

	vk.cmd_trace_layer(&command, nil)

	// 3. Compact accepted target taps into `accepted_taps_buf` for DFlash2 injection.
	if num_taps := len(s.tap_layers); num_taps > 0 && s.tree_taps_buf.handle != 0 && s.accepted_taps_buf.handle != 0 {
		tap_row_bytes := u64(num_taps * emb) * u64(size_of(f32))
		regions: [DFLASH2_MAX_BLOCK]vulkan.BufferCopy
		for j in 0 ..< path_len {
			regions[j] = vulkan.BufferCopy {
				srcOffset = vulkan.DeviceSize(u64(res.path_nodes[j]) * tap_row_bytes),
				dstOffset = vulkan.DeviceSize(u64(j) * tap_row_bytes),
				size      = vulkan.DeviceSize(tap_row_bytes),
			}
		}
		{
			vk.gpu_zone(&ex.ctx, command.buffer, "copy.taps", u64(path_len) * tap_row_bytes)
			vulkan.CmdCopyBuffer(command.buffer, s.tree_taps_buf.handle, s.accepted_taps_buf.handle, u32(path_len), &regions[0])
		}

		// 4. Fuse DFlash2 tap injection into the same command buffer and fence wait.
		if inject_drafter != nil {
			to_compute := vulkan.MemoryBarrier {
				sType         = .MEMORY_BARRIER,
				srcAccessMask = {.TRANSFER_WRITE},
				dstAccessMask = {.SHADER_READ},
			}
			vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &to_compute, 0, nil, 0, nil)
			if !dflash2_vk_record_inject(inject_drafter, &command, s.accepted_taps_buf, pos, path_len) {
				_ = lfm3_vk_discard_recording(ex)
				return .Pipeline_Failed
			}
		}
	}

	if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
		return submit_err
	}
	if wait_err := lfm3_vk_wait(ex, slot, label = "LFM3 tree commit"); wait_err != .None {
		return wait_err
	}
	ex.active_slot = slot ~ 1
	return .None
}

// lfm3_vk_tree_verify_and_commit verifies `tree` against the target model at
// starting position `pos`, runs greedy or sampled tree verification, commits
// the accepted ShortConv state, KV rows, and target taps, and returns the
// accepted path plus bonus token.
lfm3_vk_tree_verify_and_commit :: proc(
	ex: ^LFM3_Vk_Executor,
	s: ^LFM3_Vk_Tree_State,
	tree: ^DFlash2_Tree,
	pos: int,
	sampler: ^Sampler = nil,
	history: []i32 = nil,
	inject_drafter: ^DFlash2_Vk_Engine = nil,
) -> (
	res: DFlash2_Verify_Result,
	err: LFM3_Vk_Error,
) {
	tracy.zone("lfm3.tree_verify")
	if ex == nil || s == nil || tree == nil || s.exec != ex || !s.ready || !ex.kernels_ready {
		return {}, .Invalid_Argument
	}
	m := tree.count
	if m < 1 || m > s.max_rows {
		return {}, .Batch_Too_Large
	}
	cfg := &ex.cfg
	sampling := sampler != nil && !sampler_is_greedy(sampler.params)
	if sampling {
		if sampler.vocab_size < cfg.vocab_size {
			return {}, .Invalid_Argument
		}
		lfm3_vk_tree_ensure_logits_readback(s) or_return
	}

	lfm3_vk_validate_forward(ex, m, pos) or_return
	if s.kv_generation != ex.kv_generation {
		lfm3_vk_tree_write_kv_sets(ex, s) or_return
	}
	if ex.token_buffer.mapped == nil {
		return {}, .Transfer_Failed
	}

	ex.recorded_slot = -1
	ex.recorded_verify_width = 0
	ex.recorded_spec_owner = nil

	// Upload tree tokens and metadata.
	ids := (cast([^]u32)ex.token_buffer.mapped)[:m]
	parents := (cast([^]i32)s.parents_buf.mapped)[:m]
	depths := (cast([^]u32)s.depths_buf.mapped)[:m]
	meta := (cast([^][4]u32)s.tree_meta_buf.mapped)[:m]
	for i in 0 ..< m {
		ids[i] = u32(tree.tokens[i])
		parents[i] = tree.parent[i]
		d := u32(tree.depth[i])
		depths[i] = d
		anc := tree.anc_mask[i]
		meta[i] = {u32(anc), u32(anc >> 32), d, 0}
	}

	// Execute trunk + head in sliced, double-buffered submissions so GPU work stays short.
	{
		tracy.zone("dflash2.verify")
		ex.prefill_timing[0].duration = {}
		ex.prefill_timing[1].duration = {}
		slot := ex.active_slot
		prev_slot := -1
		prev_first_layer := 0
		slice_layers := lfm3_vk_tree_slice_layers(s, ex, pos, m)
		for first_layer := 0; first_layer < cfg.block_count; first_layer += slice_layers {
			end_layer := min(first_layer + slice_layers, cfg.block_count)
			cur_sample := &ex.prefill_timing[slot]
			command, cmd_err := lfm3_vk_cmd_begin(ex, slot, .Split, first_layer)
			if cmd_err != .None {
				if prev_slot >= 0 {
					_ = lfm3_vk_wait(ex, prev_slot, prev_first_layer, &ex.prefill_timing[prev_slot], "LFM3 tree verify")
				}
				return {}, cmd_err
			}
			vk.cmd_begin_submission_sample(&command, cur_sample)
			lfm3_vk_tree_record_slice(ex, s, &command, m, pos, first_layer, end_layer, sampling)
			vk.cmd_end_submission_sample(&command, cur_sample)
			if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
				if prev_slot >= 0 {
					_ = lfm3_vk_wait(ex, prev_slot, prev_first_layer, &ex.prefill_timing[prev_slot], "LFM3 tree verify")
				}
				return {}, submit_err
			}
			if prev_slot >= 0 {
				lfm3_vk_wait(ex, prev_slot, prev_first_layer, &ex.prefill_timing[prev_slot], "LFM3 tree verify") or_return
			}
			prev_slot = slot
			prev_first_layer = first_layer
			slot ~= 1
		}
		if prev_slot >= 0 {
			lfm3_vk_wait(ex, prev_slot, prev_first_layer, &ex.prefill_timing[prev_slot], "LFM3 tree verify") or_return
		}
		lfm3_vk_tree_observe_slice(s, max(ex.prefill_timing[0].duration.max_gpu_ns, ex.prefill_timing[1].duration.max_gpu_ns))
		ex.active_slot = slot
	}

	// Verify draft tree against target predictions.
	{
		tracy.zone("dflash2.sample")
		if sampling {
			vocab := cfg.vocab_size
			logits := (cast([^]f32)s.verify_logits_readback.mapped)[:m * vocab]
			res = dflash2_verify_tree_sampled(tree, logits, vocab, history, sampler)
			if res.bonus_token < 0 {
				return {}, .Invalid_Argument
			}
		} else {
			argmax: [DFLASH2_MAX_TREE_ROWS]i32
			for step in 0 ..< m {
				argmax[step] = lfm3_vk_tree_finish_argmax(ex, s, step)
			}
			res = dflash2_verify_tree_greedy(tree, argmax[:m])
		}
	}

	// Commit accepted ShortConv state, KV rows, and target taps (plus optional fused inject).
	{
		tracy.zone("dflash2.commit")
		when tracy.ENABLED {
			s.trace_commit_start = time.tick_now()
		}
		lfm3_vk_tree_commit(ex, s, pos, &res, inject_drafter) or_return
	}
	return res, .None
}
