package vk

// Shared compute pipeline descriptors and push-constant mirrors for the
// DFlash2 dynamic conv and LFM3 tree-verification shaders.

DFLASH2_DYN_CONV_SHADER :: "dflash2_dyn_conv.spv"
DFLASH2_TOP16_LSE_PARTIAL_SHADER :: "dflash2_top16_lse_partial.spv"
DFLASH2_TOP16_STRIDE :: 17
QK_NORM_ROPE_TREE_SHADER :: "qk_norm_rope_tree.spv"
QK_NORM_ROPE_TREE_TYPED_SHADER :: "qk_norm_rope_tree_typed.spv"
ATTN_GQA_PREFILL_TREE_SHADER :: "attn_gqa_prefill_tree.spv"
ATTN_GQA_PREFILL_TREE_DIM128_SHADER :: "attn_gqa_prefill_tree_dim128.spv"
ATTN_GQA_PREFILL_TREE_TYPED_SHADER :: "attn_gqa_prefill_tree_typed.spv"
SHORTCONV_TREE_SHADER :: "shortconv_tree.spv"
SHORTCONV_COMMIT_SHADER :: "shortconv_commit.spv"
HADAMARD_BLOCK_SHADER :: "hadamard_block.spv"

DFLASH2_DYN_CONV_BINDINGS :: 4
DFLASH2_TOP16_LSE_BINDINGS :: 2
QK_NORM_ROPE_TREE_BINDINGS :: 9
ATTN_GQA_TREE_BINDINGS :: 8
SHORTCONV_TREE_BINDINGS :: 5
SHORTCONV_COMMIT_BINDINGS :: 3
HADAMARD_BLOCK_BINDINGS :: 3

// DFlash2_Dyn_Conv_Params mirrors DynConvParams in shaders/kernels/dflash.bento.
// Bindings: 0 x, 1 kc, 2 base, 3 out.
// Dispatch: (ceil(width / 64), tokens, 1).
DFlash2_Dyn_Conv_Params :: struct #packed {
	tokens:       u32,
	width:        u32,
	group_size:   u32,
	side:         u32,
	add_residual: u32,
}

// DFlash2_Top16_Lse_Params mirrors Top16LseParams in shaders/kernels/dflash.bento.
// Bindings: 0 logits, 1 partials.
// Dispatch: (groups, pred_rows, 1).
DFlash2_Top16_Lse_Params :: struct #packed {
	count:  u32,
	groups: u32,
	top_k:  u32,
	_pad:   u32,
}

// Qk_Norm_Rope_Tree_Params mirrors Params in shaders/kernels/qk_norm_rope.bento.
// Bindings: 0 q, 1 k, 2 v, 3 q_norm, 4 k_norm, 5 rope_factors, 6 k_cache,
// 7 v_cache, 8 depths.
// Dispatch: (n_tokens * (n_head + n_head_kv), 1, 1).
Qk_Norm_Rope_Tree_Params :: struct #packed {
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

// Attn_Gqa_Tree_Params mirrors DecodeParams in shaders/kernels/attn_gqa.bento.
// Bindings: 0 q, 1 out, 2 k_cache, 3 v_cache, 4 gate, 5 sinks, 6 rel_table,
// 7 tree_meta ([anc_lo, anc_hi, depth, 0] per query row).
Attn_Gqa_Tree_Params :: struct #packed {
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
	rel_rows:     u32,
}

// Shortconv_Tree_Params mirrors ShortconvTreeParams in shaders/kernels/norm_scalar.bento.
// Bindings: 0 bcx, 1 conv_weight, 2 conv_state (read-only), 3 out, 4 parents.
// Dispatch: (ceil(d_inner / 64), n_tokens, 1).
Shortconv_Tree_Params :: struct #packed {
	n_tokens: u32,
	d_inner:  u32,
	l_cache:  u32,
}

// Shortconv_Commit_Params mirrors ShortconvCommitParams in shaders/kernels/norm_scalar.bento.
// Bindings: 0 bcx, 1 conv_state (read-write), 2 path_nodes.
// Dispatch: (ceil(d_inner / 64), 1, 1).
Shortconv_Commit_Params :: struct #packed {
	path_len: u32,
	d_inner:  u32,
	l_cache:  u32,
}

// Hadamard_Params mirrors HadamardParams in shaders/kernels/norm_scalar.bento.
// Bindings: 0 src, 1 dst (may alias src), 2 signs.
// Dispatch: (width / block_size, rows, 1).
Hadamard_Params :: struct #packed {
	rows:       u32,
	width:      u32,
	block_size: u32,
	sign_mode:  u32,
}

#assert(size_of(DFlash2_Dyn_Conv_Params) == 20)
#assert(size_of(DFlash2_Top16_Lse_Params) == 16)
#assert(size_of(Qk_Norm_Rope_Tree_Params) == 48)
#assert(size_of(Attn_Gqa_Tree_Params) == 72)
#assert(size_of(Shortconv_Tree_Params) == 12)
#assert(size_of(Shortconv_Commit_Params) == 12)
#assert(size_of(Hadamard_Params) == 16)

// Tree_Pipelines groups the compute pipelines used by DFlash2 drafting and
// LFM3 tree verification.
Tree_Pipelines :: struct {
	dflash2_dyn_conv:        Compute_Pipeline,
	qk_norm_rope_tree:       Compute_Pipeline,
	attn_gqa_prefill_tree:   Compute_Pipeline,
	attn_gqa_tree_is_dim128: bool,
	shortconv_tree:          Compute_Pipeline,
	shortconv_commit:        Compute_Pipeline,
}

destroy_tree_pipelines :: proc(ctx: ^Compute_Context, pipes: ^Tree_Pipelines) {
	if pipes == nil {
		return
	}
	destroy_compute_pipeline(ctx, &pipes.dflash2_dyn_conv)
	destroy_compute_pipeline(ctx, &pipes.qk_norm_rope_tree)
	destroy_compute_pipeline(ctx, &pipes.attn_gqa_prefill_tree)
	destroy_compute_pipeline(ctx, &pipes.shortconv_tree)
	destroy_compute_pipeline(ctx, &pipes.shortconv_commit)
	pipes^ = {}
}

create_dflash2_dyn_conv_pipeline :: proc(ctx: ^Compute_Context) -> (Compute_Pipeline, Vk_Error) {
	return create_compute_pipeline(
		ctx,
		DFLASH2_DYN_CONV_SHADER,
		DFLASH2_DYN_CONV_BINDINGS,
		u32(size_of(DFlash2_Dyn_Conv_Params)),
	)
}

create_dflash2_top16_lse_pipeline :: proc(ctx: ^Compute_Context) -> (Compute_Pipeline, Vk_Error) {
	return create_compute_pipeline(
		ctx,
		DFLASH2_TOP16_LSE_PARTIAL_SHADER,
		DFLASH2_TOP16_LSE_BINDINGS,
		u32(size_of(DFlash2_Top16_Lse_Params)),
	)
}

create_qk_norm_rope_tree_pipeline :: proc(
	ctx: ^Compute_Context,
	typed := false,
	kv_features: []Bento_Feature = nil,
) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	if !typed {
		return create_compute_pipeline(
			ctx,
			QK_NORM_ROPE_TREE_SHADER,
			QK_NORM_ROPE_TREE_BINDINGS,
			u32(size_of(Qk_Norm_Rope_Tree_Params)),
		)
	}
	if len(kv_features) > 0 {
		pipeline, err = create_compute_pipeline(
			ctx,
			QK_NORM_ROPE_TREE_SHADER,
			QK_NORM_ROPE_TREE_BINDINGS,
			u32(size_of(Qk_Norm_Rope_Tree_Params)),
			extra_features = kv_features,
		)
		if err != .Shader_Features_Unsupported {
			return
		}
	}
	return create_compute_pipeline(
		ctx,
		QK_NORM_ROPE_TREE_TYPED_SHADER,
		QK_NORM_ROPE_TREE_BINDINGS,
		u32(size_of(Qk_Norm_Rope_Tree_Params)),
	)
}

// attn_dim128_tile returns how the 128-wide attention prefill kernels fill the 64
// query slots of a workgroup: `heads` query heads that share one KV head, `rows`
// tokens each. Short batches gang more heads instead of leaving slots empty.
// Dispatch `(n_head / heads) * ceil(n_tokens / rows)` workgroups.
attn_dim128_tile :: proc(n_head, n_head_kv, n_tokens: u32) -> (heads, rows: u32) {
	heads = 1
	if n_head % (2 * n_head_kv) == 0 {
		heads = 2
	}
	if n_tokens <= 16 && n_head % (4 * n_head_kv) == 0 {
		heads = 4
	}
	if n_tokens <= 8 && n_head % (8 * n_head_kv) == 0 {
		heads = 8
	}
	return heads, 64 / heads
}

create_attn_gqa_prefill_tree_pipeline :: proc(
	ctx: ^Compute_Context,
	dim128 := false,
	typed := false,
	kv_features: []Bento_Feature = nil,
) -> (pipeline: Compute_Pipeline, is_dim128: bool, err: Vk_Error) {
	base := ATTN_GQA_PREFILL_TREE_DIM128_SHADER if dim128 else ATTN_GQA_PREFILL_TREE_SHADER
	if !typed {
		pipeline, err = create_compute_pipeline(
			ctx,
			base,
			ATTN_GQA_TREE_BINDINGS,
			u32(size_of(Attn_Gqa_Tree_Params)),
		)
		return pipeline, err == .None && dim128, err
	}
	if len(kv_features) > 0 {
		pipeline, err = create_compute_pipeline(
			ctx,
			base,
			ATTN_GQA_TREE_BINDINGS,
			u32(size_of(Attn_Gqa_Tree_Params)),
			extra_features = kv_features,
		)
		if err != .Shader_Features_Unsupported {
			return pipeline, err == .None && dim128, err
		}
	}
	pipeline, err = create_compute_pipeline(
		ctx,
		ATTN_GQA_PREFILL_TREE_TYPED_SHADER,
		ATTN_GQA_TREE_BINDINGS,
		u32(size_of(Attn_Gqa_Tree_Params)),
	)
	return pipeline, false, err
}

create_shortconv_tree_pipeline :: proc(ctx: ^Compute_Context) -> (Compute_Pipeline, Vk_Error) {
	return create_compute_pipeline(
		ctx,
		SHORTCONV_TREE_SHADER,
		SHORTCONV_TREE_BINDINGS,
		u32(size_of(Shortconv_Tree_Params)),
	)
}

create_shortconv_commit_pipeline :: proc(ctx: ^Compute_Context) -> (Compute_Pipeline, Vk_Error) {
	return create_compute_pipeline(
		ctx,
		SHORTCONV_COMMIT_SHADER,
		SHORTCONV_COMMIT_BINDINGS,
		u32(size_of(Shortconv_Commit_Params)),
	)
}

create_hadamard_block_pipeline :: proc(ctx: ^Compute_Context, push_descriptors := false) -> (Compute_Pipeline, Vk_Error) {
	return create_compute_pipeline(
		ctx,
		HADAMARD_BLOCK_SHADER,
		HADAMARD_BLOCK_BINDINGS,
		u32(size_of(Hadamard_Params)),
		push_descriptors = push_descriptors,
	)
}
