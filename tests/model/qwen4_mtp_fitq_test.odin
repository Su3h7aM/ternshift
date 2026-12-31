package model

import "core:testing"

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
