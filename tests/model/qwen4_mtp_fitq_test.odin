package model

import "core:testing"
import quant "../quant"
import vk "../vk"

@(test)
test_qwen4_mtp_fitq_block_supported_and_layout :: proc(t: ^testing.T) {
	dims := Qwen4_Mtp_Vk_Dims{
		width         = 256,
		streams       = 4,
		hidden        = 1024,
		low_rank      = 16,
		n_heads       = 4,
		n_kv          = 2,
		head_dim      = 256,
		kv_dim        = 512,
		idx_heads     = 2,
		idx_dim       = 64,
		vocab         = 512,
		experts       = 2,
		top_k_experts = 1,
		ff            = 256,
		shared_ff     = 256,
	}

	make_packed :: proc(n, k: int) -> Fitq_Entry {
		return Fitq_Entry{kind = .Packed, code = .FQ2P5, n = n, k = k, streams = make([]u8, 128), s_row = make([]u8, n * 4)}
	}
	fc_emb := make_packed(dims.width, dims.width)
	hc_hd_dn := make_packed(dims.low_rank, dims.hidden)
	hc_hd_up := make_packed(dims.hidden, dims.low_rank)
	hc_a_dn := make_packed(dims.low_rank, dims.hidden)
	hc_a_up := make_packed(dims.hidden, dims.low_rank)
	hc_f_dn := make_packed(dims.low_rank, dims.hidden)
	hc_f_up := make_packed(dims.hidden, dims.low_rank)
	aq := make_packed(2*dims.n_heads*dims.head_dim, dims.width)
	ak := make_packed(dims.kv_dim, dims.width)
	av := make_packed(dims.kv_dim, dims.width)
	ao := make_packed(dims.width, dims.n_heads*dims.head_dim)
	iqk := make_packed(dims.idx_heads*dims.idx_dim+dims.idx_dim, dims.width)
	shg := make_packed(dims.shared_ff, dims.width)
	shu := make_packed(dims.shared_ff, dims.width)
	shd := make_packed(dims.width, dims.shared_ff)
	out_e := make_packed(dims.vocab, dims.width)
	gu := make_packed(2*dims.ff, dims.width)
	dn := make_packed(dims.width, dims.ff)
	tok := Fitq_Entry{kind = .Int8row, n = dims.vocab, k = dims.width}

	defer {
		for e in ([?]^Fitq_Entry{&fc_emb, &hc_hd_dn, &hc_hd_up, &hc_a_dn, &hc_a_up, &hc_f_dn, &hc_f_up, &aq, &ak, &av, &ao, &iqk, &shg, &shu, &shd, &out_e, &gu, &dn}) {
			delete(e.streams)
			delete(e.s_row)
		}
	}

	experts := [2]Fitq_Expert_Pair{{gate_up = &gu, down = &dn}, {gate_up = &gu, down = &dn}}
	w := Qwen4_Mtp_Weights{
		is_fitq           = true,
		fitq_token_embd   = &tok,
		fitq_output       = &out_e,
		fitq_fc_embedding = &fc_emb,
		fitq_fc_hidden    = {dtype = .BF16, rows = dims.width, cols = dims.width},
		fitq_hc_head_down = &hc_hd_dn,
		fitq_hc_head_up   = &hc_hd_up,
		block = {
			fitq_hc_attn_down   = &hc_a_dn,
			fitq_hc_attn_up     = &hc_a_up,
			fitq_hc_ffn_down    = &hc_f_dn,
			fitq_hc_ffn_up      = &hc_f_up,
			fitq_attn_q         = &aq,
			fitq_attn_k         = &ak,
			fitq_attn_v         = &av,
			fitq_attn_output    = &ao,
			fitq_indexer_qk     = &iqk,
			fitq_ffn_gate_shexp = &shg,
			fitq_ffn_up_shexp   = &shu,
			fitq_ffn_down_shexp = &shd,
			fitq_experts        = experts[:],
			hc_attn_inject      = {dtype = .BF16, rows = dims.streams, cols = dims.hidden},
			hc_ffn_inject       = {dtype = .BF16, rows = dims.streams, cols = dims.hidden},
			ffn_gate_inp        = {dtype = .F32, rows = dims.experts, cols = dims.width},
			ffn_gate_inp_shexp  = {dtype = .F32, rows = 1, cols = dims.width},
		},
	}

	testing.expect(t, qwen4_mtp_vk_fitq_block_supported(&w, dims))

	// A missing projection is rejected.
	saved := w.fitq_fc_embedding
	w.fitq_fc_embedding = nil
	testing.expect(t, !qwen4_mtp_vk_fitq_block_supported(&w, dims))
	w.fitq_fc_embedding = saved

	// Expert layout aligns every part to 256 bytes and preserves sizes.
	em, total := qwen4_mtp_vk_fitq_expert_layout(&gu, &dn, 256, {})
	testing.expect_value(t, em.gu_streams_off % 256, u64(0))
	testing.expect_value(t, em.gu_srow_off % 256, u64(0))
	testing.expect_value(t, em.dn_streams_off % 256, u64(0))
	testing.expect_value(t, em.dn_srow_off % 256, u64(0))
	testing.expect(t, total >= em.dn_srow_off + em.dn_srow_size)

	// Shared reserve includes the dense projections without the shared output head.
	without_out := qwen4_mtp_vk_fitq_estimate_bytes(&w, dims, 2, false)
	with_out := qwen4_mtp_vk_fitq_estimate_bytes(&w, dims, 2, true)
	testing.expect(t, with_out > without_out)

	// qwen4_mtp_fitq_index resolves owned vs borrowed index safely.
	borrowed: Fitq_Index
	w.fitq_index = &borrowed
	w.fitq_owns_index = false
	testing.expect_value(t, qwen4_mtp_fitq_index(&w), &borrowed)
	w.fitq_owns_index = true
	testing.expect_value(t, qwen4_mtp_fitq_index(&w), &w.fitq_owned_index)

	// Tile-shifted shortlist deduplicates tokens within the same 16-row tile.
	spec := Qwen4_Vk_Spec_State{
		vocab                = 1024,
		shortlist_tile_shift = 4,
		shortlist_base       = 16,
		shortlist_pin_cap    = 4,
		shortlist            = make([]u32, 24),
		shortlist_seen       = make([]u64, 2),
		shortlist_hist       = make([]u32, 4),
	}
	defer {
		delete(spec.shortlist)
		delete(spec.shortlist_seen)
		delete(spec.shortlist_hist)
	}
	qwen4_vk_spec_shortlist_fill_base(spec.shortlist, spec.shortlist_base)
	// Tokens 320 and 335 are both in tile 20 (320 >> 4 == 20, 335 >> 4 == 20).
	qwen4_vk_spec_shortlist_note(&spec, 320, pin = true)
	qwen4_vk_spec_shortlist_note(&spec, 335, pin = true)
	testing.expect_value(t, spec.shortlist_pin_n, 1)
	testing.expect_value(t, spec.shortlist[spec.shortlist_base], u32(20))
}

@(test)
test_qwen4_spec_gate_auto_limit :: proc(t: ^testing.T) {
	// Verify constant separation keeps prefill/fixed-width kernels at 5 and n-gram at 4.
	testing.expect_value(t, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY_DEFAULT, 5)
	testing.expect_value(t, QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX, 5)
	testing.expect_value(t, QWEN4_VK_HYBRID_BATCH_SMALL_WINDOW_MAX, 5)
	testing.expect_value(t, QWEN4_VK_SPEC_MAX_DRAFT, 4)
	testing.expect_value(t, QWEN4_VK_SPEC_MAX_DRAFT_NGRAM, 4)
	testing.expect(t, QWEN4_VK_SPEC_MAX_DRAFT_MTP > QWEN4_VK_SPEC_DEFAULT_MTP_CAP)

	// High acceptance: the gate selects the approved cap 4. An unmeasured
	// window 6 does not reuse the M=4 to M=5 slope, so it cannot promote.
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	for _ in 0 ..< QWEN4_VK_SPEC_GATE_M1_WARMUP {
		qwen4_vk_spec_gate_record_m1(&gate, 30_000_000)
	}
	for _ in 0 ..< 12 {
		qwen4_vk_spec_gate_record_round(&gate, .Mtp, 4, 4, 34_000_000)
	}
	chosen := qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 4)
	testing.expect_value(t, chosen, 4)
	gain4 := qwen4_vk_spec_gate_gain(&gate, .Mtp, 4)
	gain5 := qwen4_vk_spec_gate_gain(&gate, .Mtp, 5)
	testing.expect(t, gain5 <= gain4)
	testing.expect(t, qwen4_vk_spec_gate_cost(&gate, &gate.sources[.Mtp], 5) >=
		34_000_000 + QWEN4_VK_SPEC_GATE_BOUNDARY_COST*30_000_000)

	// Three measured probe samples at 35 ms make window 6 profitable. The gate
	// then promotes to 5 with its 1.05 margin.
	for _ in 0 ..< QWEN4_VK_SPEC_GATE_WINDOW_WARMUP {
		qwen4_vk_spec_gate_record_round(&gate, .Mtp, 5, 5, 35_000_000)
	}
	gain5 = qwen4_vk_spec_gate_gain(&gate, .Mtp, 5)
	testing.expect(t, gain5 > gain4*QWEN4_VK_SPEC_GATE_PROMOTE_GAIN)
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 5), 5)

	// A bad measured window 6 demotes after the second confirming decision.
	for _ in 0 ..< QWEN4_VK_SPEC_GATE_WINDOW_WARMUP {
		qwen4_vk_spec_gate_record_round(&gate, .Mtp, 5, 5, 90_000_000)
	}
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 5), 5)
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 5), 4)

	// Low acceptance: gate stays small and does not retry longer windows.
	low_gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	for _ in 0 ..< QWEN4_VK_SPEC_GATE_M1_WARMUP {
		qwen4_vk_spec_gate_record_m1(&low_gate, 30_000_000)
	}
	for _ in 0 ..< 12 {
		qwen4_vk_spec_gate_record_round(&low_gate, .Mtp, 2, 0, 45_000_000)
	}
	testing.expect(t, qwen4_vk_spec_gate_draft_len(&low_gate, .Mtp, 4) < 4)
	testing.expect(t, qwen4_vk_spec_gate_draft_len(&low_gate, .Mtp, 8) < 4)
}

@(test)
test_qwen4_mtp_fitq_record_dense_keeps_runtime_pipelines :: proc(t: ^testing.T) {
	state: Qwen4_Mtp_Vk_State
	if vk.vk_init(&state.ctx) != .None {
		return
	}
	defer vk.vk_destroy(&state.ctx)
	if !state.ctx.caps.push_descriptor || state.ctx.cmd_push_descriptor_set == nil {
		return
	}

	f := &state.fitq
	vk.fitq_runtime_init(&f.rt, &state.ctx)
	defer vk.fitq_runtime_destroy(&f.rt, &state.ctx)
	vk.fitq_dense_runtime_init(&f.dense_rt, &state.ctx)
	defer vk.fitq_dense_runtime_destroy(&f.dense_rt, &state.ctx)
	f.a8_block_size = 128

	n :: 128
	k :: 128
	code :: quant.Fitq_Code.FQ0P5
	spec := quant.FITQ_SPECS[code]
	tile_count := (n / quant.FITQ_TILE_SIDE) * (k / quant.FITQ_TILE_SIDE)
	stream_bytes := tile_count * spec.words_per_tile * size_of(u32)
	weight_buf, _ := vk.create_buffer(&state.ctx, u64(stream_bytes), .Device_Local)
	scale_buf, _ := vk.create_buffer(&state.ctx, u64(n * size_of(f32)), .Device_Local)
	sign_buf, _ := vk.create_buffer(&state.ctx, u64((k / 32) * size_of(u32)), .Device_Local)
	out_sign_buf, _ := vk.create_buffer(&state.ctx, u64((n / 32) * size_of(u32)), .Device_Local)
	src_buf, _ := vk.create_buffer(&state.ctx, u64(k * size_of(f32)), .Device_Local)
	dst_buf, _ := vk.create_buffer(&state.ctx, u64(n * size_of(f32)), .Device_Local)
	f.rot_buf, _ = vk.create_buffer(&state.ctx, u64(k * size_of(f32)), .Device_Local)
	f.a_q_buf, _ = vk.create_buffer(&state.ctx, u64(k), .Device_Local)
	f.a_scales_buf, _ = vk.create_buffer(&state.ctx, 16, .Device_Local)
	f.a_sums_buf, _ = vk.create_buffer(&state.ctx, 16, .Device_Local)
	f.y_buf, _ = vk.create_buffer(&state.ctx, u64(n * size_of(f32)), .Device_Local)
	defer vk.destroy_buffer(&state.ctx, &weight_buf)
	defer vk.destroy_buffer(&state.ctx, &scale_buf)
	defer vk.destroy_buffer(&state.ctx, &sign_buf)
	defer vk.destroy_buffer(&state.ctx, &out_sign_buf)
	defer vk.destroy_buffer(&state.ctx, &src_buf)
	defer vk.destroy_buffer(&state.ctx, &dst_buf)
	defer vk.destroy_buffer(&state.ctx, &f.rot_buf)
	defer vk.destroy_buffer(&state.ctx, &f.a_q_buf)
	defer vk.destroy_buffer(&state.ctx, &f.a_scales_buf)
	defer vk.destroy_buffer(&state.ctx, &f.a_sums_buf)
	defer vk.destroy_buffer(&state.ctx, &f.y_buf)

	ref := Qwen4_Vk_Fitq_Ref{
		kind = .Packed, code = code, n = n, k = k, unit = spec.default_unit,
		rot_in = 128, rot_out = 128,
		weights_range = {buffer = &weight_buf, size = u64(stream_bytes)},
		s_row_range = {buffer = &scale_buf, size = u64(n * size_of(f32))},
		in_signs_packed = {buffer = &sign_buf, size = u64((k / 32) * size_of(u32))},
		out_signs_packed = {buffer = &out_sign_buf, size = u64((n / 32) * size_of(u32))},
	}

	first, first_err := vk.cmd_begin(&state.ctx)
	testing.expect_value(t, first_err, .None)
	qwen4_mtp_vk_fitq_record_dense(&state, &first, ref, &src_buf, 0, &dst_buf, 0)
	testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None)
	testing.expect(t, f.dense_rt.fitq.gemv_ok[code])
	pipeline := f.dense_rt.fitq.gemv[code]
	vk.cmd_cancel(&first)

	second, second_err := vk.cmd_begin(&state.ctx)
	testing.expect_value(t, second_err, .None)
	qwen4_mtp_vk_fitq_record_dense(&state, &second, ref, &src_buf, 0, &dst_buf, 0)
	testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None)
	testing.expect_value(t, f.dense_rt.fitq.gemv[code], pipeline)
	vk.cmd_cancel(&second)
}
