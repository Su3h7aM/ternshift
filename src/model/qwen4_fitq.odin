package model

import "core:fmt"
import "core:math"
import "core:mem"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"

// Fitq_Expert_Pair holds the borrowed FITQ entries for one routed expert.
Fitq_Expert_Pair :: struct {
	gate_up: ^Fitq_Entry,
	down:    ^Fitq_Entry,
}

// qwen4_fitq_reorder_v_heads reorders V-head slices from original grouped order
// `[k_head, v_per_k, elem_stride]` to the tiled order `[v_per_k, k_head, elem_stride]`
// used by standard GGUF checkpoints and Ternshift's GDN kernels.
qwen4_fitq_reorder_v_heads :: proc "contextless" (dst, src: []f32, nk, nv, elem_stride: int) {
	r := nv / nk
	out_idx := 0
	for j in 0 ..< r {
		for i in 0 ..< nk {
			src_idx := (i * r + j) * elem_stride
			copy(dst[out_idx : out_idx + elem_stride], src[src_idx : src_idx + elem_stride])
			out_idx += elem_stride
		}
	}
}

// qwen4_fitq_unreorder_v_heads is the inverse permutation of qwen4_fitq_reorder_v_heads:
// tiled order `[v_per_k, k_head, elem_stride]` back to grouped order `[k_head, v_per_k, elem_stride]`.
qwen4_fitq_unreorder_v_heads :: proc "contextless" (dst, src: []f32, nk, nv, elem_stride: int) {
	r := nv / nk
	src_idx := 0
	for j in 0 ..< r {
		for i in 0 ..< nk {
			dst_idx := (i * r + j) * elem_stride
			copy(dst[dst_idx : dst_idx + elem_stride], src[src_idx : src_idx + elem_stride])
			src_idx += elem_stride
		}
	}
}

@(private)
qwen4_weights_load_fitq :: proc(
	file: ^gguf.File,
	built: ^Qwen4_Weights,
	options: Qwen4_Load_Options,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	_ = options
	built.is_fitq = true
	built.fitq_owned_f32 = make([dynamic][]f32, 0, 512, allocator, loc)

	idx, idx_err := fitq_index_build(file, allocator, loc)
	if idx_err != .None {
		return .Invalid_Metadata
	}
	built.fitq = idx

	cfg := &built.cfg
	emb := cfg.embedding_length
	streams := cfg.hc_count * emb
	low_rank := cfg.hc_low_rank

	built.fitq_token_embd = qwen4_fitq_require_entry(&built.fitq, "token_embd.weight", .Int8row) or_return
	if built.fitq_token_embd.n != cfg.vocab_size || built.fitq_token_embd.k != emb {
		return .Invalid_Tensor_Shape
	}
	built.fitq_output = qwen4_fitq_require_entry(&built.fitq, "output.weight", .Packed) or_return
	if built.fitq_output.n != cfg.vocab_size || built.fitq_output.k != emb {
		return .Invalid_Tensor_Shape
	}
	built.output_hc_norm = qwen4_fitq_widen_f32(built, "output_hc.hc_norm.weight", 1, streams, 1.0, allocator, loc) or_return
	built.output_hc_down = qwen4_fitq_exact_view(&built.fitq, "output_hc.input_mix_weight_down.weight", low_rank, streams) or_return
	built.output_hc_up = qwen4_fitq_exact_view(&built.fitq, "output_hc.input_mix_weight_up.weight", streams, low_rank) or_return

	blocks, blocks_err := make([]Qwen4_Block_Weights, cfg.trunk_block_count, allocator, loc)
	if blocks_err != nil {
		return .Out_Of_Memory
	}
	built.blocks = blocks

	for layer in 0 ..< cfg.trunk_block_count {
		qwen4_fitq_load_block(built, layer, &built.blocks[layer], allocator, loc) or_return
	}

	loaded_ple := 0
	ple_table, ple_err := qwen4_cold_ref(file, QWEN4_PLE_TABLE_NAME, cfg.ple.embedding_length, 0, &loaded_ple)
	if ple_err != .None {
		return ple_err
	}
	if ple_table.cols != cfg.ple.embedding_length ||
	   ple_table.row_bytes != tensor.dtype_byte_size(ple_table.dtype, cfg.ple.embedding_length) {
		return .Invalid_Cold_Tensor
	}
	built.ple_table = ple_table
	built.tensor_count = gguf.tensor_count(file)
	return .None
}

@(private)
qwen4_fitq_load_block :: proc(
	built: ^Qwen4_Weights,
	layer: int,
	out: ^Qwen4_Block_Weights,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	cfg := &built.cfg
	emb := cfg.embedding_length
	streams := cfg.hc_count * emb
	low_rank := cfg.hc_low_rank
	exp := cfg.expert_count
	ff := cfg.expert_ff_len
	sh_ff := cfg.shared_ff_len

	out.kind = qwen4_block_kind(cfg, layer)

	buf: [QWEN4_TENSOR_NAME_BYTES]u8
	name := proc(b: []u8, l: int, suffix: string) -> string {
		return fmt.bprintf(b, "blk.%d.%s", l, suffix)
	}

	out.ffn_gate_inp = qwen4_fitq_widen_f32(built, name(buf[:], layer, "mlp.gate.weight"), exp, emb, 0.0, allocator, loc) or_return
	out.ffn_gate_inp_shexp = qwen4_fitq_widen_f32(built, name(buf[:], layer, "mlp.shared_expert_gate.weight"), 1, emb, 0.0, allocator, loc) or_return

	experts, exp_err := make([]Fitq_Expert_Pair, exp, allocator, loc)
	if exp_err != nil {
		return .Out_Of_Memory
	}
	out.fitq_experts = experts
	for e in 0 ..< exp {
		gu_name := fmt.bprintf(buf[:], "blk.%d.mlp.experts.%d.gate_up", layer, e)
		gu := qwen4_fitq_require_quant(&built.fitq, gu_name, 2 * ff, emb) or_return
		dn_name := fmt.bprintf(buf[:], "blk.%d.mlp.experts.%d.down", layer, e)
		dn := qwen4_fitq_require_quant(&built.fitq, dn_name, emb, ff) or_return
		out.fitq_experts[e] = {gate_up = gu, down = dn}
	}

	out.fitq_ffn_gate_shexp = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp.shared_expert.gate_proj.weight"), sh_ff, emb) or_return
	out.fitq_ffn_up_shexp = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp.shared_expert.up_proj.weight"), sh_ff, emb) or_return
	out.fitq_ffn_down_shexp = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp.shared_expert.down_proj.weight"), emb, sh_ff) or_return

	out.hc_attn_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "attn_hyper_connection.hc_norm.weight"), 1, streams, 1.0, allocator, loc) or_return
	out.hc_attn_inject = qwen4_fitq_exact_view(&built.fitq, name(buf[:], layer, "attn_hyper_connection.block_inject_weight.weight"), cfg.hc_count, streams) or_return
	out.fitq_hc_attn_down = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "attn_hyper_connection.input_mix_weight_down.weight"), low_rank, streams) or_return
	out.fitq_hc_attn_up = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "attn_hyper_connection.input_mix_weight_up.weight"), streams, low_rank) or_return

	out.hc_ffn_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "mlp_hyper_connection.hc_norm.weight"), 1, streams, 1.0, allocator, loc) or_return
	out.hc_ffn_inject = qwen4_fitq_exact_view(&built.fitq, name(buf[:], layer, "mlp_hyper_connection.block_inject_weight.weight"), cfg.hc_count, streams) or_return
	out.fitq_hc_ffn_down = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp_hyper_connection.input_mix_weight_down.weight"), low_rank, streams) or_return
	out.fitq_hc_ffn_up = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp_hyper_connection.input_mix_weight_up.weight"), streams, low_rank) or_return

	switch out.kind {
	case .Recurrent:
		qwen4_fitq_load_recurrent(built, layer, out, allocator, loc) or_return
	case .Full_Attention, .Mtp:
		qwen4_fitq_load_full(built, layer, out, allocator, loc) or_return
	}

	for ple_layer in cfg.ple.layers {
		if int(ple_layer) == layer {
			out.fitq_ple_key = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "ple.key_proj.weight"), streams, emb) or_return
			out.fitq_ple_value = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "ple.value_proj.weight"), emb, emb) or_return
			out.ple_conv1d = qwen4_fitq_exact_view(&built.fitq, name(buf[:], layer, "ple.conv1d.weight"), streams, cfg.ple.conv_kernel) or_return
			out.ple_norm_key = qwen4_fitq_widen_f32(built, name(buf[:], layer, "ple.norm_key.weight"), 1, streams, 1.0, allocator, loc) or_return
			out.ple_norm_query = qwen4_fitq_widen_f32(built, name(buf[:], layer, "ple.norm_query.weight"), 1, streams, 1.0, allocator, loc) or_return
			out.ple_norm_conv = qwen4_fitq_widen_f32(built, name(buf[:], layer, "ple.norm_conv.weight"), 1, streams, 1.0, allocator, loc) or_return
			out.has_ple = true
		}
	}
	return .None
}

@(private)
qwen4_fitq_load_recurrent :: proc(
	built: ^Qwen4_Weights,
	layer: int,
	out: ^Qwen4_Block_Weights,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	cfg := &built.cfg
	emb := cfg.embedding_length
	nk := cfg.head_count
	nv := cfg.ssm_time_step_rank
	sd := cfg.ssm_state_size
	qk_dim := 2 * nk * sd
	v_dim := nv * sd
	conv_ch := qk_dim + v_dim
	ks := cfg.ssm_conv_kernel

	buf: [QWEN4_TENSOR_NAME_BYTES]u8
	name := proc(b: []u8, l: int, suffix: string) -> string {
		return fmt.bprintf(b, "blk.%d.%s", l, suffix)
	}

	out.fitq_attn_qkv = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "linear_attn.in_proj_qkv.weight"), qk_dim + v_dim, emb) or_return
	out.fitq_attn_z = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "linear_attn.in_proj_z.weight"), v_dim, emb) or_return
	out.fitq_ssm_out = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "linear_attn.out_proj.weight"), emb, v_dim) or_return

	// linear_attn.norm.weight has NO +1 offset in Qwen4 checkpoints.
	out.ssm_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "linear_attn.norm.weight"), 1, sd, 0.0, allocator, loc) or_return

	// ssm_a = reorder_v(-exp(A_log))
	a_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.A_log"), nv, 0.0, allocator, loc) or_return
	a_dst, a_err := qwen4_fitq_alloc_f32(built, nv, allocator, loc)
	if a_err != .None {
		return a_err
	}
	for i in 0 ..< nv {
		a_raw[i] = -math.exp_f32(a_raw[i])
	}
	qwen4_fitq_reorder_v_heads(a_dst, a_raw, nk, nv, 1)
	out.ssm_a = qwen4_fitq_f32_view(a_dst, 1, nv)

	// ssm_dt.bias = reorder_v(dt_bias)
	dt_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.dt_bias"), nv, 0.0, allocator, loc) or_return
	dt_dst, dt_err := qwen4_fitq_alloc_f32(built, nv, allocator, loc)
	if dt_err != .None {
		return dt_err
	}
	qwen4_fitq_reorder_v_heads(dt_dst, dt_raw, nk, nv, 1)
	out.ssm_dt_bias = qwen4_fitq_f32_view(dt_dst, 1, nv)

	// ssm_conv1d: keep Q/K channels, reorder V channels.
	conv_n := conv_ch * ks
	conv_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.conv1d.weight"), conv_n, 0.0, allocator, loc) or_return
	conv_dst, conv_err := qwen4_fitq_alloc_f32(built, conv_n, allocator, loc)
	if conv_err != .None {
		return conv_err
	}
	qk_elems := qk_dim * ks
	copy(conv_dst[:qk_elems], conv_raw[:qk_elems])
	qwen4_fitq_reorder_v_heads(conv_dst[qk_elems:], conv_raw[qk_elems:], nk, nv, sd * ks)
	out.ssm_conv1d = qwen4_fitq_f32_view(conv_dst, conv_ch, ks)

	// ssm_beta_alpha = [reorder_v(in_proj_b); reorder_v(in_proj_a)]
	ba_n := 2 * nv * emb
	ba_dst, ba_err := qwen4_fitq_alloc_f32(built, ba_n, allocator, loc)
	if ba_err != .None {
		return ba_err
	}
	b_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.in_proj_b.weight"), nv * emb, 0.0, allocator, loc) or_return
	a_proj_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.in_proj_a.weight"), nv * emb, 0.0, allocator, loc) or_return
	qwen4_fitq_reorder_v_heads(ba_dst[:nv * emb], b_raw, nk, nv, emb)
	qwen4_fitq_reorder_v_heads(ba_dst[nv * emb:], a_proj_raw, nk, nv, emb)
	out.ssm_beta_alpha = qwen4_fitq_f32_view(ba_dst, 2 * nv, emb)
	return .None
}

@(private)
qwen4_fitq_load_full :: proc(
	built: ^Qwen4_Weights,
	layer: int,
	out: ^Qwen4_Block_Weights,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	cfg := &built.cfg
	emb := cfg.embedding_length
	kd := cfg.key_length
	kv_dim := cfg.head_count_kv * kd
	q_dim := 2 * cfg.head_count * kd
	o_dim := cfg.head_count * kd
	idx_q := cfg.indexer_head_count * cfg.indexer_key_length
	idx_k := cfg.indexer_key_length

	buf: [QWEN4_TENSOR_NAME_BYTES]u8
	name := proc(b: []u8, l: int, suffix: string) -> string {
		return fmt.bprintf(b, "blk.%d.%s", l, suffix)
	}

	out.fitq_attn_q = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.q_proj.weight"), q_dim, emb) or_return
	out.fitq_attn_k = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.k_proj.weight"), kv_dim, emb) or_return
	out.fitq_attn_v = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.v_proj.weight"), kv_dim, emb) or_return
	out.fitq_attn_output = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.o_proj.weight"), emb, o_dim) or_return
	out.fitq_indexer_qk = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.indexer.index_qk_proj.weight"), idx_q + idx_k, emb) or_return

	out.attn_q_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "self_attn.q_norm.weight"), 1, kd, 1.0, allocator, loc) or_return
	out.attn_k_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "self_attn.k_norm.weight"), 1, kd, 1.0, allocator, loc) or_return
	out.indexer_q_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "self_attn.indexer.q_layernorm.weight"), 1, idx_k, 1.0, allocator, loc) or_return
	out.indexer_k_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "self_attn.indexer.k_layernorm.weight"), 1, idx_k, 1.0, allocator, loc) or_return
	return .None
}

@(private)
qwen4_fitq_require_entry :: proc(idx: ^Fitq_Index, name: string, kind: Fitq_Entry_Kind) -> (^Fitq_Entry, Qwen4_Error) {
	entry, _, ok := fitq_index_lookup(idx, name)
	if !ok {
		return nil, .Missing_Tensor
	}
	if entry.kind != kind {
		return nil, .Invalid_Tensor_Type
	}
	return entry, .None
}

@(private)
qwen4_fitq_require_quant :: proc(idx: ^Fitq_Index, name: string, rows, cols: int) -> (^Fitq_Entry, Qwen4_Error) {
	entry, _, ok := fitq_index_lookup(idx, name)
	if !ok {
		return nil, .Missing_Tensor
	}
	if entry.kind != .Packed && entry.kind != .Plain8 {
		return nil, .Invalid_Tensor_Type
	}
	if entry.n != rows || entry.k != cols {
		return nil, .Invalid_Tensor_Shape
	}
	return entry, .None
}

@(private)
qwen4_fitq_exact_view :: proc(idx: ^Fitq_Index, name: string, rows, cols: int) -> (Tensor_View, Qwen4_Error) {
	entry, err := qwen4_fitq_require_entry(idx, name, .Exact)
	if err != .None {
		return {}, err
	}
	if len(entry.data) == 0 || entry.info == nil {
		return {}, .Missing_Tensor
	}
	if entry.n != rows || entry.k != cols {
		return {}, .Invalid_Tensor_Shape
	}
	return Tensor_View{
		info  = entry.info,
		data  = entry.data,
		dtype = entry.dtype,
		rows  = rows,
		cols  = cols,
	}, .None
}

@(private)
qwen4_fitq_alloc_f32 :: proc(
	built: ^Qwen4_Weights,
	count: int,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> ([]f32, Qwen4_Error) {
	buf, alloc_err := make([]f32, count, allocator, loc)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	append(&built.fitq_owned_f32, buf)
	return buf, .None
}

@(private)
qwen4_fitq_f32_view :: proc(vals: []f32, rows, cols: int) -> Tensor_View {
	raw := (cast([^]u8)raw_data(vals))[:len(vals) * size_of(f32)]
	return Tensor_View{
		info  = nil,
		data  = raw,
		dtype = .F32,
		rows  = rows,
		cols  = cols,
	}
}

@(private)
qwen4_fitq_widen_f32_slice :: proc(
	built: ^Qwen4_Weights,
	name: string,
	count: int,
	offset: f32,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> ([]f32, Qwen4_Error) {
	entry, err := qwen4_fitq_require_entry(&built.fitq, name, .Exact)
	if err != .None {
		return nil, err
	}
	dst, alloc_err := qwen4_fitq_alloc_f32(built, count, allocator, loc)
	if alloc_err != .None {
		return nil, alloc_err
	}
	#partial switch entry.dtype {
	case .F32:
		if len(entry.data) < count * 4 {
			return nil, .Invalid_Tensor_Shape
		}
		src := (cast([^]f32)raw_data(entry.data))[:count]
		for i in 0 ..< count {
			dst[i] = src[i] + offset
		}
	case .BF16:
		if len(entry.data) < count * 2 {
			return nil, .Invalid_Tensor_Shape
		}
		src := (cast([^]u16)raw_data(entry.data))[:count]
		for i in 0 ..< count {
			bits := u32(src[i]) << 16
			dst[i] = transmute(f32)bits + offset
		}
	case .F16:
		if len(entry.data) < count * 2 {
			return nil, .Invalid_Tensor_Shape
		}
		src := (cast([^]u16)raw_data(entry.data))[:count]
		for i in 0 ..< count {
			dst[i] = quant.f16_to_f32(src[i]) + offset
		}
	case:
		return nil, .Invalid_Tensor_Type
	}
	return dst, .None
}

@(private)
qwen4_fitq_widen_f32 :: proc(
	built: ^Qwen4_Weights,
	name: string,
	rows, cols: int,
	offset: f32,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (Tensor_View, Qwen4_Error) {
	vals, err := qwen4_fitq_widen_f32_slice(built, name, rows * cols, offset, allocator, loc)
	if err != .None {
		return {}, err
	}
	return qwen4_fitq_f32_view(vals, rows, cols), .None
}
