package model

import "core:mem"
import "vendor:vulkan"
import quant "../quant"
import tensor "../tensor"
import tracy "../tracy"
import vk "../vk"

@(private)
Qwen4_Mtp_Vk_Fitq :: struct {
	enabled:           bool,
	rt:                vk.Fitq_Runtime,
	dense_rt:          vk.Fitq_Dense_Runtime,
	a8_block_size:     int,
	a8_block_size_req: int,
	align:             u64,
	output_shared:     bool,
	index:             ^Fitq_Index,
	token_embd:        ^Fitq_Entry,
	fc_hidden_view:    Tensor_View,

	weight_buf:        vk.Buffer,
	signs_buf:         vk.Buffer,
	hc_norms_buf:      vk.Buffer,
	hc_partials_buf:   vk.Buffer,
	fc_hidden_buf:     vk.Buffer,
	fc_embed_out:      vk.Buffer,
	zeros_4:           vk.Buffer,
	rot_buf:           vk.Buffer,
	a_q_buf:           vk.Buffer,
	a_scales_buf:      vk.Buffer,
	a_sums_buf:        vk.Buffer,
	y_buf:             vk.Buffer,
	y_rot_buf:         vk.Buffer,

	fc_embedding:      Qwen4_Vk_Fitq_Ref,
	hc_attn_down:      Qwen4_Vk_Fitq_Ref,
	hc_attn_up:        Qwen4_Vk_Fitq_Ref,
	hc_ffn_down:       Qwen4_Vk_Fitq_Ref,
	hc_ffn_up:         Qwen4_Vk_Fitq_Ref,
	hc_head_down:      Qwen4_Vk_Fitq_Ref,
	hc_head_up:        Qwen4_Vk_Fitq_Ref,
	hc_attn_norm_bf16: vk.Buffer_Range,
	hc_ffn_norm_bf16:  vk.Buffer_Range,
	attn_q:            Qwen4_Vk_Fitq_Ref,
	attn_k:            Qwen4_Vk_Fitq_Ref,
	attn_v:            Qwen4_Vk_Fitq_Ref,
	attn_output:       Qwen4_Vk_Fitq_Ref,
	indexer_qk:        Qwen4_Vk_Fitq_Ref,
	sh_gate:           Qwen4_Vk_Fitq_Ref,
	sh_up:             Qwen4_Vk_Fitq_Ref,
	sh_down:           Qwen4_Vk_Fitq_Ref,
	output:            Qwen4_Vk_Fitq_Ref,

	// Resident routed expert bank (variable-size packed experts, matching Qwen4_Vk_Fitq_Pool).
	experts_buf:       vk.Buffer,
	expert_meta:       []Qwen4_Vk_Fitq_Expert_Meta,
	expert_offs:       []u64,
	expert_sizes:      []u64,
	slot_bytes:        [QWEN4_MTP_VK_MAX_EXPERTS]u64,
	route_heat:        [QWEN4_MTP_VK_MAX_EXPERTS]f32,
	heat_ticks:        int,
	promo_stage:       vk.Buffer,
	promo_size:        u64,
	promo_offset:      u64,
	gu_in_signs_buf:   vk.Buffer,
	moe_aq_in:         vk.Buffer,
	moe_as_in:         vk.Buffer,
	moe_am_in:         vk.Buffer,
	moe_gu_out:        vk.Buffer,
	moe_aq_h:          vk.Buffer,
	moe_as_h:          vk.Buffer,
	moe_am_h:          vk.Buffer,
	moe_dn_out:        vk.Buffer,
	moe_gu_os:         vk.Buffer,
	moe_dn_is:         vk.Buffer,
	moe_dn_os:         vk.Buffer,
	moe_weights:       vk.Buffer,
	hit_ids:           [QWEN4_MTP_VK_MAX_TOP_K]int,
	hit_weights:       [QWEN4_MTP_VK_MAX_TOP_K]f32,
	// Scratch for CPU misses via qwen4_moe_cpu_run_decode_fitq.
	cpu_state:         Qwen4_State,
	cpu_weights:       Qwen4_Weights,
	cpu_ready:         bool,
	// Multi-column KV prefill batch scratch (embedded; allocator left zero).
	batch:             Qwen4_Vk_Fitq_Batch,
	batch_idx_qk:      vk.Buffer,
	batch_add_pipe:    vk.Compute_Pipeline,
	// Stable arena wrapper passed to qwen4_vk_fitq_upload_entry so returned
	// vk.Buffer_Range.buffer pointers point into heap/state memory, not the stack.
	upload_arena:      Qwen4_Vk_Fitq,
}

@(private)
qwen4_mtp_vk_fitq_destroy :: proc(state: ^Qwen4_Mtp_Vk_State) {
	f := &state.fitq
	if !f.enabled {
		return
	}
	vk.fitq_dense_runtime_destroy(&f.dense_rt, &state.ctx)
	vk.fitq_runtime_destroy(&f.rt, &state.ctx)
	qwen4_vk_fitq_batch_destroy(&state.ctx, &f.batch)
	vk.destroy_compute_pipeline(&state.ctx, &f.batch_add_pipe)
	if f.cpu_ready {
		qwen4_fitq_scratch_destroy(&f.cpu_state.fitq, state.allocator)
		delete(f.cpu_state.scratch.expert_outputs, state.allocator)
		delete(f.cpu_state.scratch.expert_buf, state.allocator)
		delete(f.cpu_state.scratch.expert_down, state.allocator)
		f.cpu_ready = false
	}
	delete(f.expert_meta, state.allocator)
	delete(f.expert_offs, state.allocator)
	delete(f.expert_sizes, state.allocator)
	f^ = {}
}

@(private)
qwen4_mtp_vk_fitq_entry_ok :: proc(e: ^Fitq_Entry, rows, cols: int) -> bool {
	return e != nil && (e.kind == .Packed || e.kind == .Plain8) && e.n == rows && e.k == cols
}

@(private)
qwen4_mtp_vk_fitq_block_supported :: proc(weights: ^Qwen4_Mtp_Weights, dims: Qwen4_Mtp_Vk_Dims) -> bool {
	b := &weights.block
	hidden := dims.hidden
	if !qwen4_mtp_vk_fitq_entry_ok(weights.fitq_fc_embedding, dims.width, dims.width) ||
	   weights.fitq_fc_hidden.dtype != .BF16 || weights.fitq_fc_hidden.rows != dims.width || weights.fitq_fc_hidden.cols != dims.width ||
	   !qwen4_mtp_vk_fitq_entry_ok(weights.fitq_hc_head_down, dims.low_rank, hidden) ||
	   !qwen4_mtp_vk_fitq_entry_ok(weights.fitq_hc_head_up, hidden, dims.low_rank) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_hc_attn_down, dims.low_rank, hidden) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_hc_attn_up, hidden, dims.low_rank) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_hc_ffn_down, dims.low_rank, hidden) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_hc_ffn_up, hidden, dims.low_rank) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_attn_q, 2*dims.n_heads*dims.head_dim, dims.width) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_attn_k, dims.kv_dim, dims.width) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_attn_v, dims.kv_dim, dims.width) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_attn_output, dims.width, dims.n_heads*dims.head_dim) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_indexer_qk, dims.idx_heads*dims.idx_dim+dims.idx_dim, dims.width) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_ffn_gate_shexp, dims.shared_ff, dims.width) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_ffn_up_shexp, dims.shared_ff, dims.width) ||
	   !qwen4_mtp_vk_fitq_entry_ok(b.fitq_ffn_down_shexp, dims.width, dims.shared_ff) ||
	   weights.fitq_output == nil || weights.fitq_output.kind != .Packed ||
	   weights.fitq_output.n != dims.vocab || weights.fitq_output.k != dims.width ||
	   weights.fitq_token_embd == nil || weights.fitq_token_embd.kind != .Int8row ||
	   b.hc_attn_inject.dtype != .BF16 || b.hc_ffn_inject.dtype != .BF16 ||
	   b.ffn_gate_inp.dtype != .F32 || b.ffn_gate_inp.rows != dims.experts || b.ffn_gate_inp.cols != dims.width ||
	   b.ffn_gate_inp_shexp.dtype != .F32 || b.ffn_gate_inp_shexp.cols != dims.width ||
	   len(b.fitq_experts) != dims.experts {
		return false
	}
	for pair in b.fitq_experts {
		if !qwen4_mtp_vk_fitq_entry_ok(pair.gate_up, 2*dims.ff, dims.width) ||
		   !qwen4_mtp_vk_fitq_entry_ok(pair.down, dims.width, dims.ff) {
			return false
		}
	}
	return true
}

@(private)
qwen4_mtp_vk_fitq_expert_layout :: proc(
	gu, dn: ^Fitq_Entry, align: u64, gu_in_signs: vk.Buffer_Range,
) -> (em: Qwen4_Vk_Fitq_Expert_Meta, total: u64) {
	cur := u64(0)
	em.gu_code = gu.code
	em.gu_unit = gu.unit
	em.gu_in_signs = gu_in_signs
	em.gu_out_bits = gu.out_signs
	em.gu_streams_off = cur
	em.gu_streams_size = u64(len(gu.streams))
	cur = qwen4_vk_fitq_align_up(cur + em.gu_streams_size, align)
	em.gu_srow_off = cur
	em.gu_srow_size = u64(len(gu.s_row))
	cur = qwen4_vk_fitq_align_up(cur + em.gu_srow_size, align)

	em.dn_code = dn.code
	em.dn_unit = dn.unit
	em.dn_in_bits = nil
	em.dn_out_bits = dn.out_signs
	em.dn_streams_off = cur
	em.dn_streams_size = u64(len(dn.streams))
	cur = qwen4_vk_fitq_align_up(cur + em.dn_streams_size, align)
	em.dn_srow_off = cur
	em.dn_srow_size = u64(len(dn.s_row))
	cur = qwen4_vk_fitq_align_up(cur + em.dn_srow_size, align)
	return em, cur
}

@(private)
qwen4_mtp_vk_fitq_estimate_bytes :: proc(
	weights: ^Qwen4_Mtp_Weights,
	dims: Qwen4_Mtp_Vk_Dims,
	resident_experts: int,
	include_output: bool,
) -> u64 {
	b := &weights.block
	align := u64(256)
	total: u64
	add_entry :: proc(t: ^u64, e: ^Fitq_Entry, align: u64) {
		if e == nil {
			return
		}
		w := e.streams if e.kind == .Packed else e.u8_data
		t^ += qwen4_vk_fitq_align_up(u64(len(w)), align)
		t^ += qwen4_vk_fitq_align_up(u64(len(e.s_row)), align)
	}
	entries := [?]^Fitq_Entry{
		weights.fitq_fc_embedding, weights.fitq_hc_head_down, weights.fitq_hc_head_up,
		b.fitq_hc_attn_down, b.fitq_hc_attn_up, b.fitq_hc_ffn_down, b.fitq_hc_ffn_up,
		b.fitq_attn_q, b.fitq_attn_k, b.fitq_attn_v, b.fitq_attn_output, b.fitq_indexer_qk,
		b.fitq_ffn_gate_shexp, b.fitq_ffn_up_shexp, b.fitq_ffn_down_shexp,
	}
	for e in entries {
		add_entry(&total, e, align)
	}
	if include_output {
		add_entry(&total, weights.fitq_output, align)
	}
	total += u64(len(weights.fitq_fc_hidden.data)) + u64(len(b.hc_attn_inject.data)) + u64(len(b.hc_ffn_inject.data))
	total += u64(dims.experts+1)*u64(dims.width)*size_of(f32)
	if resident_experts > 0 && len(b.fitq_experts) > 0 {
		count := min(resident_experts, len(b.fitq_experts))
		avg_total: u64
		for i in 0 ..< min(len(b.fitq_experts), 8) {
			_, sz := qwen4_mtp_vk_fitq_expert_layout(b.fitq_experts[i].gate_up, b.fitq_experts[i].down, align, {})
			avg_total += sz
		}
		avg_total /= u64(min(len(b.fitq_experts), 8))
		total += u64(count) * qwen4_vk_fitq_align_up(avg_total, align)
	}
	// Scratch + signs + alignment slack.
	total += u64(16 << 20)
	return total
}

@(private)
qwen4_mtp_vk_fitq_upload_entry :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	fv_tmp: ^Qwen4_Vk_Fitq,
	staging: ^vk.Buffer,
	w_cur, s_cur, sp_cur, op_cur: ^u64,
	sign_offs, sign_pack_offs: map[int]u64,
	sign_uploaded, sign_pack_uploaded: ^map[int]bool,
	e: ^Fitq_Entry,
) -> (ref: Qwen4_Vk_Fitq_Ref, err: Qwen4_Mtp_Vk_Error) {
	r, r_err := qwen4_vk_fitq_upload_entry(
		&state.ctx, fv_tmp, staging,
		w_cur, s_cur, sp_cur, op_cur,
		sign_offs, sign_pack_offs, sign_uploaded, sign_pack_uploaded,
		state.fitq.index, e,
	)
	if r_err != .None {
		state.err = .Vulkan
		return {}, .Vulkan
	}
	return r, .None
}

@(private)
qwen4_mtp_vk_fitq_upload :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	weights: ^Qwen4_Mtp_Weights,
	options: Qwen4_Mtp_Vk_Options,
) -> Qwen4_Mtp_Vk_Error {
	vk.mem_use(.Drafter)
	f := &state.fitq
	dims := state.dims
	block := &state.block
	b := &state.bufs
	idx := qwen4_mtp_fitq_index(weights)
	f.enabled = true
	f.index = idx
	f.token_embd = weights.fitq_token_embd
	f.fc_hidden_view = weights.fitq_fc_hidden
	f.a8_block_size_req = idx.a8_block_size
	f.a8_block_size = quant.fitq_a8_effective_block_size(dims.width, idx.a8_block_size)
	f.align = max(u64(256), state.ctx.caps.min_storage_buffer_offset_alignment)
	vk.fitq_runtime_init(&f.rt, &state.ctx)
	vk.fitq_dense_runtime_init(&f.dense_rt, &state.ctx)

	mtp_alloc(state, &b.staging, QWEN4_MTP_VK_STAGING_CHUNK_BYTES, .Staging)
	if state.err != .None {
		return state.err
	}

	builder := Qwen4_Vk_Fitq_Builder{
		align          = f.align,
		sign_offs      = make(map[int]u64, 64, context.temp_allocator),
		sign_pack_offs = make(map[int]u64, 64, context.temp_allocator),
	}
	shared_out := options.shared_fitq_output != nil
	if !shared_out {
		qwen4_vk_fitq_measure(&builder, idx, weights.fitq_output)
	}
	dense_entries := [?]^Fitq_Entry{
		weights.fitq_fc_embedding,
		weights.fitq_hc_head_down, weights.fitq_hc_head_up,
		block.fitq_hc_attn_down, block.fitq_hc_attn_up,
		block.fitq_hc_ffn_down, block.fitq_hc_ffn_up,
		block.fitq_attn_q, block.fitq_attn_k, block.fitq_attn_v,
		block.fitq_attn_output, block.fitq_indexer_qk,
		block.fitq_ffn_gate_shexp, block.fitq_ffn_up_shexp, block.fitq_ffn_down_shexp,
	}
	for e in dense_entries {
		qwen4_vk_fitq_measure(&builder, idx, e)
	}
	total_weight := qwen4_vk_fitq_align_up(builder.weight_size, f.align)
	total_sign_in := qwen4_vk_fitq_align_up(builder.sign_in_size, f.align)
	total_sign_pack := qwen4_vk_fitq_align_up(builder.sign_in_pack_size, f.align)
	total_out_s := qwen4_vk_fitq_align_up(builder.out_signs_size, f.align)
	total_out_pack := qwen4_vk_fitq_align_up(builder.out_pack_size, f.align)
	total_signs := max(f.align, total_sign_in + total_sign_pack + total_out_s + total_out_pack)

	mtp_alloc(state, &f.weight_buf, max(f.align, total_weight), .Device_Local)
	mtp_alloc(state, &f.signs_buf, total_signs, .Device_Local)
	if state.err != .None {
		return state.err
	}

	// Store arena wrapper on state so returned vk.Buffer_Range pointers stay valid.
	f.upload_arena = Qwen4_Vk_Fitq{
		weight_buf = f.weight_buf,
		signs_buf  = f.signs_buf,
		align      = f.align,
	}
	w_cur := u64(0)
	sp_cur := total_sign_in
	s_cur := total_sign_in + total_sign_pack
	op_cur := total_sign_in + total_sign_pack + total_out_s
	sign_pack_offs := make(map[int]u64, len(builder.sign_pack_offs), context.temp_allocator)
	for k, v in builder.sign_pack_offs {
		sign_pack_offs[k] = sp_cur + v
	}
	sign_uploaded := make(map[int]bool, 64, context.temp_allocator)
	sign_pack_uploaded := make(map[int]bool, 64, context.temp_allocator)

	f.fc_embedding = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, weights.fitq_fc_embedding) or_return
	f.hc_head_down = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, weights.fitq_hc_head_down) or_return
	f.hc_head_up   = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, weights.fitq_hc_head_up) or_return
	f.hc_attn_down = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_hc_attn_down) or_return
	f.hc_attn_up   = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_hc_attn_up) or_return
	f.hc_ffn_down  = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_hc_ffn_down) or_return
	f.hc_ffn_up    = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_hc_ffn_up) or_return
	f.attn_q       = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_attn_q) or_return
	f.attn_k       = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_attn_k) or_return
	f.attn_v       = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_attn_v) or_return
	f.attn_output  = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_attn_output) or_return
	f.indexer_qk   = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_indexer_qk) or_return
	f.sh_gate      = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_ffn_gate_shexp) or_return
	f.sh_up        = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_ffn_up_shexp) or_return
	f.sh_down      = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, block.fitq_ffn_down_shexp) or_return
	if shared_out {
		f.output = options.shared_fitq_output^
		f.output_shared = true
	} else {
		f.output = qwen4_mtp_vk_fitq_upload_entry(state, &f.upload_arena, &b.staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, weights.fitq_output) or_return
	}

	// Upload BF16 fc_hidden and BF16 HC block_inject weights.
	mtp_upload(state, &f.fc_hidden_buf, weights.fitq_fc_hidden.data)
	mtp_upload(state, &b.hc_attn_down, block.hc_attn_inject.data)
	mtp_upload(state, &b.hc_ffn_down, block.hc_ffn_inject.data)
	if state.err != .None {
		return state.err
	}

	// Upload BF16 HC norms (already +1.0 offset in widened f32 views).
	norm_bytes := u64(dims.hidden) * size_of(u16)
	attn_off := u64(0)
	ffn_off := qwen4_vk_fitq_align_up(norm_bytes, f.align)
	mtp_alloc(state, &f.hc_norms_buf, ffn_off + norm_bytes, .Device_Local)
	if state.err != .None {
		return state.err
	}
	if _, e := qwen4_vk_fitq_upload_f32_as_bf16(&state.ctx, &f.hc_norms_buf, &b.staging, block.hc_attn_norm.data, attn_off); e != .None {
		return qwen4_mtp_vk_fail(state, e)
	}
	if _, e := qwen4_vk_fitq_upload_f32_as_bf16(&state.ctx, &f.hc_norms_buf, &b.staging, block.hc_ffn_norm.data, ffn_off); e != .None {
		return qwen4_mtp_vk_fail(state, e)
	}
	f.hc_attn_norm_bf16 = {buffer = &f.hc_norms_buf, offset = attn_off, size = norm_bytes}
	f.hc_ffn_norm_bf16  = {buffer = &f.hc_norms_buf, offset = ffn_off, size = norm_bytes}

	// Upload standard F32 norms.
	mtp_upload(state, &b.norm_hc_attn, block.hc_attn_norm.data)
	mtp_upload(state, &b.norm_hc_ffn, block.hc_ffn_norm.data)
	mtp_upload(state, &b.norm_hc_head, block.nextn_hc_head_norm.data)
	mtp_upload(state, &b.norm_attn_q, block.attn_q_norm.data)
	mtp_upload(state, &b.norm_attn_k, block.attn_k_norm.data)
	mtp_upload(state, &b.norm_idx_q, block.indexer_q_norm.data)
	mtp_upload(state, &b.norm_idx_k, block.indexer_k_norm.data)
	if state.err != .None {
		return state.err
	}

	// Scratch buffers for dense FITQ projections.
	max_k := max(dims.hidden, max(dims.width, max(dims.n_heads*dims.head_dim, dims.shared_ff)))
	max_y := max(dims.vocab, max(2*dims.n_heads*dims.head_dim, max(dims.hidden, dims.idx_heads*dims.idx_dim+dims.idx_dim)))
	nb_max := (max_k + f.a8_block_size - 1) / f.a8_block_size
	mtp_alloc(state, &f.hc_partials_buf, u64(vk.fitq_dense_hc_partial_words(dims.low_rank))*size_of(f32), .Device_Local)
	mtp_alloc(state, &f.fc_embed_out, u64(dims.width)*size_of(f32), .Device_Local)
	mtp_alloc(state, &f.zeros_4, 4*size_of(f32), .Staging)
	mtp_alloc(state, &f.rot_buf, u64(max_k)*size_of(f32), .Device_Local)
	mtp_alloc(state, &f.a_q_buf, u64(max_k), .Device_Local)
	mtp_alloc(state, &f.a_scales_buf, u64(nb_max)*size_of(f32), .Device_Local)
	mtp_alloc(state, &f.a_sums_buf, u64(nb_max)*size_of(i32), .Device_Local)
	mtp_alloc(state, &f.y_buf, u64(max_y)*size_of(f32), .Device_Local)
	mtp_alloc(state, &f.y_rot_buf, u64(max_y)*size_of(f32), .Device_Local)
	if state.err != .None {
		return state.err
	}
	mem.zero(f.zeros_4.mapped, 4*size_of(f32))

	hnorm, hnorm_ok := tensor_view_f32(block.nextn_hnorm)
	enorm, enorm_ok := tensor_view_f32(block.nextn_enorm)
	router, router_ok := tensor_view_f32(block.ffn_gate_inp)
	shared_gate, shared_ok := tensor_view_f32(block.ffn_gate_inp_shexp)
	if !hnorm_ok || !enorm_ok || !router_ok || !shared_ok {
		return .Unsupported_Weights
	}
	state.hnorm_host = hnorm
	state.enorm_host = enorm
	state.shared_gate_inp = shared_gate

	// Upload router + nextn norms + resident expert bank.
	mtp_upload(state, &state.gpu.hidden_norm, block.nextn_hnorm.data)
	mtp_upload(state, &state.gpu.embed_norm, block.nextn_enorm.data)
	router_and_gate, rg_err := make([]f32, (dims.experts+1)*dims.width, state.allocator)
	if rg_err != nil {
		return .Out_Of_Memory
	}
	defer delete(router_and_gate, state.allocator)
	copy(router_and_gate, router[:dims.experts*dims.width])
	copy(router_and_gate[dims.experts*dims.width:], shared_gate[:dims.width])
	mtp_upload(state, &b.router, mem.slice_to_bytes(router_and_gate))
	if state.err != .None {
		return state.err
	}

	// Build expert metadata and upload top-ranked resident experts.
	meta, m_err := make([]Qwen4_Vk_Fitq_Expert_Meta, dims.experts, state.allocator)
	if m_err != nil {
		return .Out_Of_Memory
	}
	f.expert_meta = meta
	offs, o_err := make([]u64, dims.experts, state.allocator)
	if o_err != nil {
		return .Out_Of_Memory
	}
	f.expert_offs = offs
	sizes, sz_err := make([]u64, dims.experts, state.allocator)
	if sz_err != nil {
		return .Out_Of_Memory
	}
	f.expert_sizes = sizes
	for &o in f.expert_offs {
		o = max(u64)
	}

	first_gu := block.fitq_experts[0].gate_up
	gu_in_bits := idx.entries[first_gu.sign_in_id].bits
	mtp_upload(state, &f.gu_in_signs_buf, gu_in_bits)
	if state.err != .None {
		return state.err
	}
	gu_in_range := vk.Buffer_Range{buffer = &f.gu_in_signs_buf, offset = 0, size = u64(len(gu_in_bits))}

	for e in 0 ..< dims.experts {
		pair := block.fitq_experts[e]
		em, sz := qwen4_mtp_vk_fitq_expert_layout(pair.gate_up, pair.down, f.align, gu_in_range)
		em.dn_in_bits = idx.entries[pair.down.sign_in_id].bits
		f.expert_meta[e] = em
		f.expert_sizes[e] = sz
	}

	quota := min(max(state.gpu.bank.count, 0), dims.experts)
	if quota > 0 {
		qwen4_mtp_gpu_begin_heat(state, weights)
		scores: [QWEN4_MTP_VK_MAX_EXPERTS]f32
		row := mtp_host_f32(b.staging, dims.width)
		qwen4_mtp_gpu_rank(block.ffn_gate_inp, row, scores[:dims.experts], state.gpu.heat.scores)
		top, rank_err := residency_profile_top_experts(scores[:dims.experts], 1, dims.experts, quota, state.allocator)
		if rank_err != .None {
			return .Out_Of_Memory
		}
		defer delete(top, state.allocator)
		bank_bytes := u64(0)
		for sel in top {
			f.expert_offs[sel.expert] = bank_bytes
			f.slot_bytes[sel.expert] = f.expert_sizes[sel.expert]
			bank_bytes = qwen4_vk_fitq_align_up(bank_bytes + f.expert_sizes[sel.expert], f.align)
		}
		mtp_alloc(state, &f.experts_buf, max(f.align, bank_bytes), .Device_Local)
		if state.err != .None {
			return state.err
		}
		for sel in top {
			eid := sel.expert
			pair := block.fitq_experts[eid]
			sz := f.expert_sizes[eid]
			dst := ([^]u8)(b.staging.mapped)[:sz]
			qwen4_vk_fitq_pack_expert(dst, pair.gate_up, pair.down, &f.expert_meta[eid])
			if err := vk.copy_buffer(&state.ctx, &f.experts_buf, &b.staging, sz, f.expert_offs[eid]); err != .None {
				return qwen4_mtp_vk_fail(state, err)
			}
		}
	}

	// MoE scratch buffers (sized for up to top_k_experts hits).
	active := dims.top_k_experts
	w_u := u64(dims.width)
	ff_u := u64(dims.ff)
	a_u := u64(active)
	mtp_alloc(state, &f.moe_aq_in, w_u, .Device_Local)
	mtp_alloc(state, &f.moe_as_in, (w_u / 128) * size_of(f32), .Device_Local)
	mtp_alloc(state, &f.moe_am_in, (w_u / 128) * size_of(i32), .Device_Local)
	mtp_alloc(state, &f.moe_gu_out, a_u * 2 * ff_u * size_of(f32), .Device_Local)
	mtp_alloc(state, &f.moe_aq_h, a_u * ff_u, .Device_Local)
	mtp_alloc(state, &f.moe_as_h, a_u * (ff_u / 128) * size_of(f32), .Device_Local)
	mtp_alloc(state, &f.moe_am_h, a_u * (ff_u / 128) * size_of(i32), .Device_Local)
	mtp_alloc(state, &f.moe_dn_out, a_u * w_u * size_of(f32), .Device_Local)
	mtp_alloc(state, &f.moe_gu_os, a_u * u64((2*dims.ff)/8), .Device_Mapped)
	mtp_alloc(state, &f.moe_dn_is, a_u * u64(dims.ff/8), .Device_Mapped)
	mtp_alloc(state, &f.moe_dn_os, a_u * u64(dims.width/8), .Device_Mapped)
	mtp_alloc(state, &f.moe_weights, a_u * size_of(f32), .Device_Mapped)
	if state.err != .None {
		return state.err
	}

	// Prepare lightweight CPU scratch for qwen4_moe_cpu_run_decode_fitq on misses.
	f.cpu_weights = Qwen4_Weights{
		cfg     = weights.cfg,
		is_fitq = true,
		fitq    = idx^,
	}
	f.cpu_state.allocator = state.allocator
	if s_err := qwen4_fitq_scratch_init(&f.cpu_state, &f.cpu_weights); s_err != .None {
		return .Out_Of_Memory
	}
	f.cpu_state.scratch.expert_outputs = make([]f32, dims.top_k_experts * dims.ff, state.allocator)
	f.cpu_state.scratch.expert_buf     = make([]f32, dims.ff, state.allocator)
	f.cpu_state.scratch.expert_down    = make([]f32, dims.width, state.allocator)
	f.cpu_ready = true

	// Release upload staging buffer.
	mtp_release_staging(state)
	if quota > 0 && quota < dims.experts {
		largest: u64
		for capacity in f.slot_bytes {
			largest = max(largest, capacity)
		}
		mtp_alloc(state, &f.promo_stage, largest, .Staging)
	}
	return state.err
}

@(private)
qwen4_mtp_vk_fitq_replacement :: proc(f: ^Qwen4_Mtp_Vk_Fitq, misses: []Qwen4_Moe_Cpu_Expert_Ref) -> (incoming, victim: int) {
	incoming, victim = -1, -1
	best_gain: f32
	for miss in misses {
		expert := miss.expert_id
		size := f.expert_sizes[expert]
		density := f.route_heat[expert] / f32(size)
		for capacity, resident in f.slot_bytes[:len(f.expert_sizes)] {
			if capacity < size {
				continue
			}
			gain := density - f.route_heat[resident] / f32(f.expert_sizes[resident])
			if gain > best_gain {
				best_gain = gain
				incoming, victim = expert, resident
			}
		}
	}
	return
}

// qwen4_mtp_vk_fitq_split_routes separates top-k routed experts into GPU bank
// hits (staged into `f.hit_*` and `f.moe_*` sign buffers) and CPU misses (`state.route_refs`).
@(private)
qwen4_mtp_vk_fitq_split_routes :: proc(state: ^Qwen4_Mtp_Vk_State) -> int {
	f := &state.fitq
	gpu := &state.gpu
	dims := state.dims
	gu_os_bytes := (2 * dims.ff) / 8
	dn_is_bytes := dims.ff / 8
	dn_os_bytes := dims.width / 8
	wt_dst := (cast([^]f32)f.moe_weights.mapped)[:dims.top_k_experts]
	gu_os_dst := (cast([^]u8)f.moe_gu_os.mapped)[:dims.top_k_experts * gu_os_bytes]
	dn_is_dst := (cast([^]u8)f.moe_dn_is.mapped)[:dims.top_k_experts * dn_is_bytes]
	dn_os_dst := (cast([^]u8)f.moe_dn_os.mapped)[:dims.top_k_experts * dn_os_bytes]

	gpu.hits = 0
	misses := 0
	f.heat_ticks += dims.top_k_experts
	if f.heat_ticks >= dims.experts {
		qwen4_vk_fitq_decay_heat(f.route_heat[:dims.experts])
		f.heat_ticks = 0
	}
	for expert, rank in state.route_ids[:dims.top_k_experts] {
		eid := int(expert)
		f.route_heat[eid] += 1
		if rank < gpu.heat_count {
			mtp_host_u32(gpu.heat_buffer, dims.experts)[eid] += 1
		}
		weight := state.route_weights[rank]
		if f.expert_offs[eid] == max(u64) {
			state.route_refs[misses] = {expert_id = eid, weight = weight}
			misses += 1
		} else {
			h := gpu.hits
			em := &f.expert_meta[eid]
			f.hit_ids[h] = eid
			f.hit_weights[h] = weight
			wt_dst[h] = weight
			copy(gu_os_dst[h * gu_os_bytes : (h + 1) * gu_os_bytes], em.gu_out_bits[:gu_os_bytes])
			copy(dn_is_dst[h * dn_is_bytes : (h + 1) * dn_is_bytes], em.dn_in_bits[:dn_is_bytes])
			copy(dn_os_dst[h * dn_os_bytes : (h + 1) * dn_os_bytes], em.dn_out_bits[:dn_os_bytes])
			gpu.hits += 1
		}
	}
	return misses
}

@(private)
qwen4_mtp_vk_fitq_host_routed :: proc(state: ^Qwen4_Mtp_Vk_State, pool: ^tensor.Thread_Pool, count: int) -> Qwen4_Mtp_Vk_Error {
	tracy.zone("qwen4.mtp_experts")
	dims := state.dims
	partial := mtp_host_f32(state.bufs.cpu_partial, dims.width)
	if count <= 0 {
		mem.zero_slice(partial)
		return .None
	}
	mixed := qwen4_mtp_vk_host_mixed(state)
	qwen4_moe_cpu_run_decode_fitq(
		partial, &state.fitq.cpu_weights, &state.fitq.cpu_state, &state.block,
		mixed, state.route_refs[:count], pool,
	)
	qwen4_mtp_vk_fitq_stage_miss(&state.fitq, state.block.fitq_experts, state.route_refs[:count])
	return .None
}

@(private)
qwen4_mtp_vk_fitq_stage_miss :: proc(f: ^Qwen4_Mtp_Vk_Fitq, pairs: []Fitq_Expert_Pair, misses: []Qwen4_Moe_Cpu_Expert_Ref) {
	if f.promo_stage.mapped == nil {
		return
	}
	incoming, victim := qwen4_mtp_vk_fitq_replacement(f, misses)
	if incoming < 0 {
		return
	}
	pair := pairs[incoming]
	f.promo_size = f.expert_sizes[incoming]
	f.promo_offset = f.expert_offs[victim]
	dst := ([^]u8)(f.promo_stage.mapped)[:f.promo_size]
	qwen4_vk_fitq_pack_expert(dst, pair.gate_up, pair.down, &f.expert_meta[incoming])
	f.expert_offs[incoming], f.expert_offs[victim] = f.promo_offset, max(u64)
	f.slot_bytes[incoming], f.slot_bytes[victim] = f.slot_bytes[victim], 0
}

@(private)
qwen4_mtp_vk_fitq_record_dense :: proc(
	state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, ref: Qwen4_Vk_Fitq_Ref,
	src: ^vk.Buffer, src_off: u64, dst: ^vk.Buffer, dst_off: u64,
) {
	if state.err != .None {
		return
	}
	f := &state.fitq
	projection := Qwen4_Vk_Fitq_Projection_State{
		rt            = &f.rt,
		dense_rt      = &f.dense_rt,
		a8_block_size = f.a8_block_size,
		rot_buf       = &f.rot_buf,
		a_q_buf       = &f.a_q_buf,
		a_scales_buf  = &f.a_scales_buf,
		a_sums_buf    = &f.a_sums_buf,
		y_buf         = &f.y_buf,
	}
	if err := qwen4_vk_fitq_record_dense_proj(cmd, projection, ref, src, src_off, dst, dst_off); err != .None {
		state.err = .Vulkan
	}
}

@(private)
qwen4_mtp_vk_fitq_record_promotion :: proc(f: ^Qwen4_Mtp_Vk_Fitq, cmd: ^vk.Command) {
	if f.promo_size > 0 {
		qwen4_vk_hybrid_cmd_copy_raw(cmd, &f.promo_stage, 0, &f.experts_buf, f.promo_offset, f.promo_size)
		qwen4_vk_hybrid_cmd_copy_end(cmd, false)
		f.promo_size = 0
	}
}

@(private)
qwen4_mtp_vk_fitq_record_eh :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command) {
	f := &state.fitq
	qwen4_mtp_vk_fitq_record_promotion(f, cmd)
	b := &state.bufs
	dims := state.dims
	width := dims.width
	// Run fc_hidden (BF16) for each stream -> b.res[s*width : +width].
	stride := u64(2 * width) * size_of(f32)
	for s in 0 ..< dims.streams {
		row := Qwen4_Mtp_Vk_Bind{b.x_in.handle, u64(s)*stride + u64(width)*size_of(f32), u64(width)*size_of(f32)}
		mtp_gemv(state, cmd, .BF16, mtp_whole(f.fc_hidden_buf), row, mtp_whole(b.res), width, width, s*width)
	}
	// Run fc_embedding (FITQ2) once on normed embedding -> f.fc_embed_out.
	qwen4_mtp_vk_fitq_record_dense(state, cmd, f.fc_embedding, &b.x_in, 0, &f.fc_embed_out, 0)
	mtp_barrier(cmd)
	// Add fc_embed_out to all 4 streams of b.res via hc_post with zeros (2*sigmoid(0) == 1.0).
	mtp_hc_post(state, cmd, b.res, mtp_whole(f.fc_embed_out), mtp_whole(f.zeros_4))
}

@(private)
qwen4_mtp_vk_fitq_record_hc_premix :: proc(
	state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command,
	is_attn: bool, head: bool,
) {
	if state.err != .None {
		return
	}
	f := &state.fitq
	b := &state.bufs
	dims := state.dims
	down_ref := f.hc_attn_down if is_attn else f.hc_ffn_down
	up_ref := f.hc_attn_up if is_attn else f.hc_ffn_up
	if head || down_ref.kind != .Plain8 || up_ref.kind != .Plain8 {
		norm, normed, raw := b.norm_hc_head, b.normed_head, b.raw_head
		proj, gate, mixed := b.proj_head, b.gate_head, b.head_vec
		if head {
			down_ref, up_ref = f.hc_head_down, f.hc_head_up
		} else if is_attn {
			norm, normed, raw = b.norm_hc_attn, b.normed_attn, b.raw_attn
			proj, gate, mixed = b.proj_attn, b.gate_attn, b.mixed_attn
		} else {
			norm, normed, raw = b.norm_hc_ffn, b.normed_ffn, b.raw_ffn
			proj, gate, mixed = b.proj_ffn, b.gate_ffn, b.mixed_ffn
		}
		mtp_hc_norm(state, cmd, b.res, norm, normed)
		mtp_barrier(cmd)
		if !head {
			inject := b.hc_attn_down if is_attn else b.hc_ffn_down
			mtp_gemv(state, cmd, .BF16, mtp_whole(inject), mtp_whole(b.normed_down), mtp_whole(raw), dims.streams, dims.hidden, dims.low_rank)
		}
		qwen4_mtp_vk_fitq_record_dense(state, cmd, down_ref, &b.normed_down, 0, &raw, 0)
		mtp_barrier(cmd)
		mtp_swiglu(state, cmd, mtp_whole(raw), mtp_whole(b.ones), mtp_whole(proj), dims.low_rank)
		mtp_barrier(cmd)
		qwen4_mtp_vk_fitq_record_dense(state, cmd, up_ref, &proj, 0, &gate, 0)
		mtp_barrier(cmd)
		mtp_hc_mix_gpu(state, cmd, gate, normed, mixed)
		return
	}
	norm_r := f.hc_attn_norm_bf16 if is_attn else f.hc_ffn_norm_bf16
	inject_buf := &b.hc_attn_down if is_attn else &b.hc_ffn_down
	normed_buf := &b.normed_attn if is_attn else &b.normed_ffn
	mixed_buf := &b.mixed_attn if is_attn else &b.mixed_ffn
	raw_buf := &b.raw_attn if is_attn else &b.raw_ffn
	hidden := dims.hidden
	params := vk.Fitq_Dense_HC_Params{
		streams        = dims.streams,
		width          = dims.width,
		low_rank       = dims.low_rank,
		eps            = dims.eps,
		residual       = qwen4_vk_fitq_buf_range(&b.res, hidden, size_of(f32)),
		norm_weight    = norm_r,
		block_inject   = qwen4_vk_fitq_buf_range(inject_buf, dims.streams * hidden, size_of(u16)),
		down_weights   = down_ref.weights_range,
		down_scales    = down_ref.s_row_range,
		down_in_signs  = down_ref.in_signs_packed,
		down_out_signs = down_ref.out_signs_packed,
		up_weights     = up_ref.weights_range,
		up_scales      = up_ref.s_row_range,
		up_in_signs    = up_ref.in_signs_packed,
		up_out_signs   = up_ref.out_signs_packed,
		injected       = qwen4_vk_fitq_buf_range(normed_buf, hidden, size_of(f32)),
		down_partials  = {buffer = &f.hc_partials_buf},
		mixed_out      = qwen4_vk_fitq_buf_range(mixed_buf, dims.width, size_of(f32)),
		inject_logits  = qwen4_vk_fitq_range(raw_buf, u64(dims.low_rank)*size_of(f32), u64(dims.streams)*size_of(f32)),
	}
	if err := vk.cmd_fitq_dense_hc(cmd, &f.dense_rt, params); err != .None {
		qwen4_mtp_vk_fail(state, err)
	}
}

@(private)
qwen4_mtp_vk_fitq_record_qsa_proj :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, pos: int, kv_only: bool) {
	if state.err != .None {
		return
	}
	f := &state.fitq
	b := &state.bufs
	dims := state.dims
	width := dims.width
	idx_q := dims.idx_heads * dims.idx_dim
	idx_k := dims.idx_dim
	bs := f.a8_block_size
	nb := width / bs

	if kv_only {
		projs := [3]vk.Fitq_Dense_Projection{
			{mat = qwen4_vk_fitq_dense_matrix(f.attn_k), raw = qwen4_vk_fitq_buf_range(&f.y_buf, f.attn_k.n, size_of(f32)), out = qwen4_vk_fitq_buf_range(&b.key, f.attn_k.n, size_of(f32)), out_signs = f.attn_k.out_signs_packed, scale = 1.0},
			{mat = qwen4_vk_fitq_dense_matrix(f.attn_v), raw = qwen4_vk_fitq_range(&f.y_buf, u64(f.attn_k.n)*size_of(f32), u64(f.attn_v.n)*size_of(f32)), out = qwen4_vk_fitq_buf_range(&b.value, f.attn_v.n, size_of(f32)), out_signs = f.attn_v.out_signs_packed, scale = 1.0},
			{mat = qwen4_vk_fitq_dense_matrix(f.indexer_qk), raw = qwen4_vk_fitq_range(&f.y_buf, u64(f.attn_k.n+f.attn_v.n)*size_of(f32), u64(f.indexer_qk.n)*size_of(f32)), out = qwen4_vk_fitq_buf_range(&f.y_rot_buf, f.indexer_qk.n, size_of(f32)), out_signs = f.indexer_qk.out_signs_packed, scale = 1.0},
		}
		params := vk.Fitq_Dense_Attention_In_Params{
			width = width, x = qwen4_vk_fitq_buf_range(&b.mixed_attn, width, size_of(f32)),
			in_signs = f.attn_k.in_signs_packed,
			a_q = qwen4_vk_fitq_buf_range(&f.a_q_buf, width, 1),
			a_scales = qwen4_vk_fitq_buf_range(&f.a_scales_buf, nb, size_of(f32)),
			a_sums = qwen4_vk_fitq_buf_range(&f.a_sums_buf, nb, size_of(i32)),
			projections = projs[:],
		}
		if err := vk.cmd_fitq_dense_attention_in(cmd, &f.dense_rt, params); err != .None {
			qwen4_mtp_vk_fail(state, err)
			return
		}
		ik_region := vulkan.BufferCopy{srcOffset = vulkan.DeviceSize(u64(idx_q)*size_of(f32)), dstOffset = vulkan.DeviceSize(u64(pos*idx_k)*size_of(f32)), size = vulkan.DeviceSize(u64(idx_k)*size_of(f32))}
		qwen4_vk_fitq_barrier_bufs(cmd, {&f.y_rot_buf})
		vulkan.CmdCopyBuffer(cmd.buffer, f.y_rot_buf.handle, b.index_keys.handle, 1, &ik_region)
		qwen4_vk_fitq_barrier_bufs(cmd, {&b.index_keys})
		return
	}

	off_q := u64(0)
	off_k := off_q + u64(f.attn_q.n)*size_of(f32)
	off_v := off_k + u64(f.attn_k.n)*size_of(f32)
	off_idx := off_v + u64(f.attn_v.n)*size_of(f32)
	projs := [4]vk.Fitq_Dense_Projection{
		{mat = qwen4_vk_fitq_dense_matrix(f.attn_q), raw = qwen4_vk_fitq_range(&f.y_buf, off_q, u64(f.attn_q.n)*size_of(f32)), out = qwen4_vk_fitq_buf_range(&b.query, f.attn_q.n, size_of(f32)), out_signs = f.attn_q.out_signs_packed, scale = 1.0},
		{mat = qwen4_vk_fitq_dense_matrix(f.attn_k), raw = qwen4_vk_fitq_range(&f.y_buf, off_k, u64(f.attn_k.n)*size_of(f32)), out = qwen4_vk_fitq_buf_range(&b.key, f.attn_k.n, size_of(f32)), out_signs = f.attn_k.out_signs_packed, scale = 1.0},
		{mat = qwen4_vk_fitq_dense_matrix(f.attn_v), raw = qwen4_vk_fitq_range(&f.y_buf, off_v, u64(f.attn_v.n)*size_of(f32)), out = qwen4_vk_fitq_buf_range(&b.value, f.attn_v.n, size_of(f32)), out_signs = f.attn_v.out_signs_packed, scale = 1.0},
		{mat = qwen4_vk_fitq_dense_matrix(f.indexer_qk), raw = qwen4_vk_fitq_range(&f.y_buf, off_idx, u64(f.indexer_qk.n)*size_of(f32)), out = qwen4_vk_fitq_buf_range(&f.y_rot_buf, f.indexer_qk.n, size_of(f32)), out_signs = f.indexer_qk.out_signs_packed, scale = 1.0},
	}
	params := vk.Fitq_Dense_Attention_In_Params{
		width = width, x = qwen4_vk_fitq_buf_range(&b.mixed_attn, width, size_of(f32)),
		in_signs = f.attn_q.in_signs_packed,
		a_q = qwen4_vk_fitq_buf_range(&f.a_q_buf, width, 1),
		a_scales = qwen4_vk_fitq_buf_range(&f.a_scales_buf, nb, size_of(f32)),
		a_sums = qwen4_vk_fitq_buf_range(&f.a_sums_buf, nb, size_of(i32)),
		projections = projs[:],
	}
	if err := vk.cmd_fitq_dense_attention_in(cmd, &f.dense_rt, params); err != .None {
		qwen4_mtp_vk_fail(state, err)
		return
	}
	iq_region := vulkan.BufferCopy{srcOffset = 0, dstOffset = 0, size = vulkan.DeviceSize(u64(idx_q)*size_of(f32))}
	ik_region := vulkan.BufferCopy{srcOffset = vulkan.DeviceSize(u64(idx_q)*size_of(f32)), dstOffset = vulkan.DeviceSize(u64(pos*idx_k)*size_of(f32)), size = vulkan.DeviceSize(u64(idx_k)*size_of(f32))}
	qwen4_vk_fitq_barrier_bufs(cmd, {&f.y_rot_buf})
	vulkan.CmdCopyBuffer(cmd.buffer, f.y_rot_buf.handle, b.index_query.handle, 1, &iq_region)
	vulkan.CmdCopyBuffer(cmd.buffer, f.y_rot_buf.handle, b.index_keys.handle, 1, &ik_region)
	qwen4_vk_fitq_barrier_bufs(cmd, {&b.index_query, &b.index_keys})
}

@(private)
qwen4_mtp_vk_fitq_record_experts :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, n_hits: int) {
	if state.err != .None || n_hits <= 0 {
		return
	}
	f := &state.fitq
	dims := state.dims
	width := dims.width
	ff := dims.ff
	gu_os_bytes := (2 * ff) / 8
	dn_is_bytes := ff / 8
	dn_os_bytes := width / 8

	moe_experts: [QWEN4_MTP_VK_MAX_TOP_K]vk.Fitq_Moe_Expert
	for i in 0 ..< n_hits {
		eid := f.hit_ids[i]
		em := &f.expert_meta[eid]
		off := f.expert_offs[eid]
		moe_experts[i] = vk.Fitq_Moe_Expert{
			gate_code    = em.gu_code,
			gate_streams = {buffer = &f.experts_buf, offset = off + em.gu_streams_off, size = em.gu_streams_size},
			gate_s_row   = {buffer = &f.experts_buf, offset = off + em.gu_srow_off, size = em.gu_srow_size},
			gate_unit    = em.gu_unit,
			down_code    = em.dn_code,
			down_streams = {buffer = &f.experts_buf, offset = off + em.dn_streams_off, size = em.dn_streams_size},
			down_s_row   = {buffer = &f.experts_buf, offset = off + em.dn_srow_off, size = em.dn_srow_size},
			down_unit    = em.dn_unit,
		}
	}
	nh := u64(n_hits)
	w_u := u64(width)
	ff_u := u64(ff)
	moe_layer := vk.Fitq_Moe_Layer{
		width             = width,
		hidden            = ff,
		block_size        = f.a8_block_size,
		experts           = moe_experts[:n_hits],
		has_shared        = false,
		gate_splits       = 1,
		down_splits       = 1,
		gate_up_in_signs  = f.expert_meta[f.hit_ids[0]].gu_in_signs,
		gate_up_out_signs = {buffer = &f.moe_gu_os, offset = 0, size = nh * u64(gu_os_bytes)},
		down_in_signs     = {buffer = &f.moe_dn_is, offset = 0, size = nh * u64(dn_is_bytes)},
		down_out_signs    = {buffer = &f.moe_dn_os, offset = 0, size = nh * u64(dn_os_bytes)},
	}
	moe_scratch := vk.Fitq_Moe_Scratch{
		x               = {buffer = &state.bufs.mixed_ffn, offset = 0, size = w_u * size_of(f32)},
		a_q_in          = {buffer = &f.moe_aq_in, offset = 0, size = w_u},
		a_scales_in     = {buffer = &f.moe_as_in, offset = 0, size = (w_u / 128) * size_of(f32)},
		a_sums_in       = {buffer = &f.moe_am_in, offset = 0, size = (w_u / 128) * size_of(i32)},
		gate_up_out     = {buffer = &f.moe_gu_out, offset = 0, size = nh * 2 * ff_u * size_of(f32)},
		a_q_hidden      = {buffer = &f.moe_aq_h, offset = 0, size = nh * ff_u},
		a_scales_hidden = {buffer = &f.moe_as_h, offset = 0, size = nh * (ff_u / 128) * size_of(f32)},
		a_sums_hidden   = {buffer = &f.moe_am_h, offset = 0, size = nh * (ff_u / 128) * size_of(i32)},
		down_out        = {buffer = &f.moe_dn_out, offset = 0, size = nh * w_u * size_of(f32)},
		route_weights   = {buffer = &f.moe_weights, offset = 0, size = nh * size_of(f32)},
		shared_gates    = {buffer = &f.moe_weights, offset = 0, size = size_of(f32)},
		residual        = {buffer = &state.gpu.outputs, offset = 0, size = w_u * size_of(f32)},
		output          = {buffer = &state.gpu.outputs, offset = 0, size = w_u * size_of(f32)},
	}
	if err := vk.fitq_moe_record_layer(cmd, &f.rt, &moe_layer, &moe_scratch, 1, false); err != .None {
		qwen4_mtp_vk_fail(state, err)
	}
}

@(private)
qwen4_mtp_vk_fitq_record_head :: proc(state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, tile_count := 0) {
	if state.err != .None {
		return
	}
	f := &state.fitq
	b := &state.bufs
	width := f.output.k
	nb := width / f.a8_block_size
	out_elems := tile_count * 16 if tile_count > 0 else f.output.n
	params := vk.Fitq_Dense_Head_Params{
		width      = width,
		x          = qwen4_vk_fitq_buf_range(&b.head_vec, width, size_of(f32)),
		in_signs   = f.output.in_signs_packed,
		a_q        = qwen4_vk_fitq_buf_range(&f.a_q_buf, width, 1),
		a_scales   = qwen4_vk_fitq_buf_range(&f.a_scales_buf, nb, size_of(f32)),
		a_sums     = qwen4_vk_fitq_buf_range(&f.a_sums_buf, nb, size_of(i32)),
		proj       = qwen4_vk_fitq_dense_matrix(f.output),
		out        = qwen4_vk_fitq_buf_range(&b.logits, out_elems, size_of(f32)),
		tile_ids   = qwen4_vk_fitq_buf_range(&b.shortlist_ids, max(tile_count, 1), size_of(u32)),
		tile_count = tile_count,
	}
	if err := vk.cmd_fitq_dense_head(cmd, &f.dense_rt, params); err != .None {
		qwen4_mtp_vk_fail(state, err)
	}
}

@(private)
qwen4_mtp_vk_fitq_kv_batch_alloc :: proc(state: ^Qwen4_Mtp_Vk_State, rows: int) -> bool {
	f := &state.fitq
	d := state.dims
	max_k := max(d.hidden, max(d.width, d.low_rank))
	max_n := max(d.hidden, max(d.kv_dim, max(d.low_rank, d.idx_heads*d.idx_dim+d.idx_dim)))
	if qwen4_vk_fitq_batch_alloc_scratch(&state.ctx, &f.batch, rows, max_k, max_n) != .None {
		return false
	}
	idx_n := d.idx_heads*d.idx_dim + d.idx_dim
	mtp_alloc(state, &f.batch_idx_qk, u64(rows*idx_n)*size_of(f32), .Device_Local)
	if state.err != .None {
		return false
	}
	if f.batch_add_pipe.pipeline == 0 {
		shader, s_err := vk.load_shader("hc_fused.spv", state.allocator, &state.ctx)
		if s_err != .None {
			return false
		}
		defer vk.destroy_shader(&shader, state.allocator)
		p, p_err := vk.create_compute_pipeline(&state.ctx, shader, 9, u32(size_of(Qwen4_Mtp_Vk_HC_Params)), push_descriptors = true)
		if p_err != .None {
			return false
		}
		f.batch_add_pipe = p
	}
	return f.batch_add_pipe.push_descriptors
}

@(private)
qwen4_mtp_vk_fitq_project_batch :: proc(
	state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, ref: Qwen4_Vk_Fitq_Ref,
	src, dst: ^vk.Buffer, rows: int, input_ready := false,
) {
	if state.err != .None {
		return
	}
	f := &state.fitq
	src_r := vk.Buffer_Range{buffer = src, size = u64(rows * ref.k) * size_of(f32)}
	dst_r := vk.Buffer_Range{buffer = dst, size = u64(rows * ref.n) * size_of(f32)}
	if err := qwen4_vk_fitq_batch_project_rows(
		&state.ctx, cmd, &f.rt, &f.batch, ref, src_r, dst_r, rows, f.a8_block_size_req, input_ready = input_ready,
	); err != .None {
		state.err = .Vulkan
	}
}

// qwen4_mtp_vk_fitq_record_kv_batch executes the FITQ 2.0 projections inside
// the shared `qwen4_mtp_vk_record_kv_batch` prompt prefill path.
@(private)
qwen4_mtp_vk_fitq_record_kv_batch :: proc(
	state: ^Qwen4_Mtp_Vk_State, cmd: ^vk.Command, pos, count: int,
) {
	f := &state.fitq
	b := &state.bufs
	kb := &state.kv_batch
	d := state.dims
	dummy := mtp_whole(b.dummy)

	// Gather `normed_h` (all count*streams rows) into kb.normed and `normed_emb`
	// (count rows) into kb.mixed before `hc_norm` / `hc_mix` use those buffers.
	qwen4_vk_fitq_batch_copy_columns(cmd, &kb.x_in, &kb.normed, count*d.streams, 2*d.width, d.width, d.width, 0, d.width)
	qwen4_vk_fitq_batch_copy_columns(cmd, &kb.x_in, &kb.mixed, count, d.streams*2*d.width, 0, d.width, 0, d.width)

	// fc_hidden (BF16) for all count*streams rows into kb.res.
	mtp_gemm(state, cmd, .BF16, mtp_whole(f.fc_hidden_buf), mtp_whole(kb.normed), mtp_whole(kb.res), d.width, d.width, count*d.streams)
	// fc_embedding (FITQ2) once per token into kb.gate (dead before hc_attn_up).
	qwen4_mtp_vk_fitq_project_batch(state, cmd, f.fc_embedding, &kb.mixed, &kb.gate, count)
	mtp_barrier(cmd)

	// Broadcast-add fc_embedding[t] into all streams of kb.res[t] using hc_fused mode 1
	// with zeros_4 (2*sigmoid(0) == 1.0) via push descriptors (zero cache growth).
	add_pipe := &f.batch_add_pipe
	add_params := Qwen4_Mtp_Vk_HC_Params{op = 1, streams = u32(d.streams), width = u32(d.width), low_rank = u32(d.low_rank), eps = d.eps}
	vk.cmd_bind_pipeline(cmd, add_pipe)
	vk.cmd_push_constants(cmd, add_pipe, &add_params, u32(size_of(add_params)))
	hidden_bytes := u64(d.hidden) * size_of(f32)
	width_bytes := u64(d.width) * size_of(f32)
	dummy_r := vk.Buffer_Range{buffer = &b.dummy, size = b.dummy.size}
	zeros_r := vk.Buffer_Range{buffer = &f.zeros_4, size = f.zeros_4.size}
	for t in 0 ..< count {
		ranges := [9]vk.Buffer_Range{
			{buffer = &kb.res, offset = u64(t)*hidden_bytes, size = hidden_bytes},
			dummy_r, dummy_r, dummy_r, dummy_r, dummy_r, dummy_r,
			zeros_r,
			{buffer = &kb.gate, offset = u64(t)*width_bytes, size = width_bytes},
		}
		if err := vk.cmd_push_descriptor_ranges(cmd, add_pipe, ranges[:]); err != .None {
			qwen4_mtp_vk_fail(state, err)
			return
		}
		vk.cmd_dispatch(cmd, 1, u32((d.width+255)/256))
	}
	mtp_barrier(cmd)

	vk.cmd_trace_layer(cmd, state.dims.layer)
	norm_params := Qwen4_Mtp_Vk_HC_Params{op = 8, streams = u32(d.streams), width = u32(d.width), low_rank = u32(d.low_rank), eps = d.eps}
	norm_binds := [9]Qwen4_Mtp_Vk_Bind{mtp_whole(kb.res), mtp_whole(b.norm_hc_attn), dummy, dummy, mtp_whole(kb.normed), mtp_whole(kb.normed_down), dummy, dummy, dummy}
	mtp_dispatch(state, cmd, &kb.hc_norm, norm_binds[:], &norm_params, size_of(norm_params), u32(d.streams), u32(count))
	mtp_barrier(cmd)

	qwen4_mtp_vk_fitq_project_batch(state, cmd, f.hc_attn_down, &kb.normed_down, &kb.raw, count)
	mtp_barrier(cmd)
	mtp_swiglu(state, cmd, mtp_whole(kb.raw), mtp_whole(kb.ones), mtp_whole(kb.proj), count*d.low_rank)
	mtp_barrier(cmd)
	qwen4_mtp_vk_fitq_project_batch(state, cmd, f.hc_attn_up, &kb.proj, &kb.gate, count)
	mtp_barrier(cmd)

	mix_params := Qwen4_Mtp_Vk_HC_Params{op = 5, streams = u32(d.streams), width = u32(d.width), low_rank = 1, eps = d.eps}
	mix_binds := [9]Qwen4_Mtp_Vk_Bind{dummy, dummy, dummy, mtp_whole(kb.gate), mtp_whole(kb.normed), mtp_whole(kb.ones), mtp_whole(kb.mixed), dummy, dummy}
	mtp_dispatch(state, cmd, &state.pipes.hc, mix_binds[:], &mix_params, size_of(mix_params), u32((d.width+63)/64), u32(count))
	mtp_barrier(cmd)

	// attn_k, attn_v, and indexer_qk share the exact same input activation and rotation.
	qwen4_mtp_vk_fitq_project_batch(state, cmd, f.attn_k, &kb.mixed, &kb.key, count)
	mtp_barrier(cmd)
	same_v := f.attn_v.kind == .Packed && f.attn_k.kind == .Packed &&
		f.attn_v.rot_in == f.attn_k.rot_in && f.attn_v.in_signs_packed == f.attn_k.in_signs_packed
	qwen4_mtp_vk_fitq_project_batch(state, cmd, f.attn_v, &kb.mixed, &kb.value, count, input_ready = same_v)
	mtp_barrier(cmd)
	same_idx := f.indexer_qk.kind == .Packed && f.attn_v.kind == .Packed &&
		f.indexer_qk.rot_in == f.attn_v.rot_in && f.indexer_qk.in_signs_packed == f.attn_v.in_signs_packed
	qwen4_mtp_vk_fitq_project_batch(state, cmd, f.indexer_qk, &kb.mixed, &f.batch_idx_qk, count, input_ready = same_idx)
	mtp_barrier(cmd)

	idx_q := d.idx_heads * d.idx_dim
	idx_k := d.idx_dim
	// Copy only the indexer key columns into `b.index_keys` starting at row `pos`.
	regions: [QWEN4_MTP_KV_PREFILL_ROWS]vulkan.BufferCopy = ---
	if count > len(regions) {
		state.err = .Invalid_Argument
		return
	}
	for row in 0 ..< count {
		regions[row] = {
			vulkan.DeviceSize(f.batch_idx_qk.base + u64(row*(idx_q+idx_k)+idx_q)*size_of(f32)),
			vulkan.DeviceSize(b.index_keys.base + u64((pos+row)*idx_k)*size_of(f32)),
			vulkan.DeviceSize(idx_k * size_of(f32)),
		}
	}
	qwen4_vk_fitq_barrier_bufs(cmd, {&f.batch_idx_qk})
	vulkan.CmdCopyBuffer(cmd.buffer, f.batch_idx_qk.handle, b.index_keys.handle, u32(count), &regions[0])
	qwen4_vk_fitq_barrier_bufs(cmd, {&b.index_keys})
}
