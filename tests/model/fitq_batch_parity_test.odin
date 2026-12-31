package model

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:testing"
import gguf "../gguf"
import vk "../vk"

@(private)
fitq_parity_cos_err :: proc(a, b: []f32) -> (cos: f64, max_err: f32) {
	n := min(len(a), len(b))
	dot: f64 = 0
	na: f64 = 0
	nb: f64 = 0
	for i in 0 ..< n {
		av := f64(a[i])
		bv := f64(b[i])
		dot += av * bv
		na += av * av
		nb += bv * bv
		e := math.abs(a[i] - b[i])
		if e > max_err {
			max_err = e
		}
	}
	if na == 0 && nb == 0 {
		return 1.0, max_err
	}
	if na == 0 || nb == 0 {
		return 0.0, max_err
	}
	return dot / (math.sqrt(na) * math.sqrt(nb)), max_err
}

@(test)
test_fitq_batch_dense_parity_real_model :: proc(t: ^testing.T) {
	if os.get_env("TERNSHIFT_TEST_FITQ_BATCH_PARITY", context.temp_allocator) != "1" {
		return
	}
	model_path := "/home/su3h7am/Models/Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw.gguf"
	ngram_path := "/home/su3h7am/Models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-ngram-BF16.gguf"
	if !os.exists(model_path) || !os.exists(ngram_path) {
		fmt.println("SKIP: model missing:", model_path)
		return
	}

	file, g_err := gguf.open_split_with_companion(model_path, ngram_path, QWEN4_PLE_TABLE_NAME, .Auto)
	if !testing.expectf(t, g_err == .None, "gguf.open_split_with_companion: %v", g_err) {
		return
	}
	defer gguf.close(file)

	weights, w_err := qwen4_weights_load(file)
	if !testing.expectf(t, w_err == .None, "qwen4_weights_load: %v", w_err) {
		return
	}
	defer qwen4_weights_destroy(&weights)

	state, s_err := qwen4_state_init(&weights, 256)
	if !testing.expectf(t, s_err == .None, "qwen4_state_init: %v", s_err) {
		return
	}
	defer qwen4_state_destroy(&state)

	executor: Qwen4_Vk_Hybrid_Executor
	e_err := qwen4_vk_hybrid_init(&executor, &weights, Qwen4_Vk_Hybrid_Options{
		max_seq          = 256,
		vram_total_bytes = 5500 << 20,
	})
	if !testing.expectf(t, e_err == .None, "qwen4_vk_hybrid_init: %v", e_err) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)

	if !testing.expect(t, executor.fitq_vk != nil && executor.trunk_enabled) {
		return
	}
	executor.batch_tokens = 64
	if !testing.expect(t, qwen4_vk_hybrid_bind_trunk(&executor, &state, true) == .None) {
		return
	}
	if !testing.expect(t, qwen4_vk_hybrid_ensure_capacity(&executor, 128, 0) == .None) {
		return
	}
	be_err := qwen4_vk_hybrid_batch_ensure(&executor, &state)
	if !testing.expectf(t, be_err == .None, "qwen4_vk_hybrid_batch_ensure: %v", be_err) {
		return
	}

	cfg := &weights.cfg
	batch := executor.batch
	tb := &executor.trunk_buffers
	fv := executor.fitq_vk
	width := cfg.embedding_length
	hidden := cfg.hc_count * width
	qk_dim := cfg.head_count * cfg.ssm_state_size
	v_dim := cfg.ssm_time_step_rank * cfg.ssm_state_size
	q_dim := cfg.head_count * cfg.key_length
	kv_dim := cfg.head_count_kv * cfg.key_length
	idx_q := cfg.indexer_head_count * cfg.indexer_key_length
	idx_k := cfg.indexer_key_length
	ple_in := 2 * cfg.ple.heads_per_ngram * cfg.ple.embedding_length if cfg.ple.embedding_length > 0 else 0

	qsa_layer := -1
	ple_layer := -1
	for i in 0 ..< len(weights.blocks) {
		if qsa_layer < 0 && weights.blocks[i].kind == .Full_Attention {
			qsa_layer = i
		}
		if ple_layer < 0 && weights.blocks[i].has_ple {
			ple_layer = i
		}
	}
	fmt.printf("layers: gdn=0 ple=%d qsa=%d\n", ple_layer, qsa_layer)

	check_buf :: proc(
		t: ^testing.T,
		ctx: ^vk.Compute_Context,
		label: string,
		batch_buf: ^vk.Buffer,
		batch_off: u64,
		single_buf: ^vk.Buffer,
		single_off: u64,
		count: int,
	) {
		b_data := make([]f32, count)
		s_data := make([]f32, count)
		defer delete(b_data)
		defer delete(s_data)
		bytes_b := make([]u8, count * 4)
		bytes_s := make([]u8, count * 4)
		defer delete(bytes_b)
		defer delete(bytes_s)
		cmd, err := vk.cmd_begin(ctx)
		if err != .None {
			testing.expectf(t, false, "%s cmd_begin: %v", label, err)
			return
		}
		rb, _ := vk.create_buffer(ctx, u64(count * 4), .Readback)
		rs, _ := vk.create_buffer(ctx, u64(count * 4), .Readback)
		defer vk.destroy_buffer(ctx, &rb)
		defer vk.destroy_buffer(ctx, &rs)
		qwen4_vk_hybrid_cmd_copy_raw(&cmd, batch_buf, batch_off, &rb, 0, u64(count * 4))
		qwen4_vk_hybrid_cmd_copy_raw(&cmd, single_buf, single_off, &rs, 0, u64(count * 4))
		testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
		testing.expect(t, vk.download_bytes(ctx, &rb, bytes_b) == .None)
		testing.expect(t, vk.download_bytes(ctx, &rs, bytes_s) == .None)
		copy(slice.reinterpret([]u8, b_data), bytes_b)
		copy(slice.reinterpret([]u8, s_data), bytes_s)
		cos, max_err := fitq_parity_cos_err(b_data, s_data)
		fmt.printf("  %-24s cos=%.6f max_err=%.6f\n", label, cos, max_err)
		testing.expectf(t, cos >= 0.995, "%s cosine too low: %.6f (max_err=%.6f)", label, cos, max_err)
	}

	for tokens in ([?]int{4, 64}) {
		fmt.printf("=== tokens=%d ===\n", tokens)
		testing.expect(t, qwen4_vk_hybrid_batch_resize(&executor, tokens) == .None)
		res_in := make([]f32, tokens * hidden)
		defer delete(res_in)
		for &v, i in res_in {
			v = math.sin(f32(i) * 0.017) * 0.5 + math.cos(f32(i) * 0.007) * 0.25
		}
		res_bytes := slice.reinterpret([]u8, res_in)

		// 1. Layer 0 HC Attn premix.
		testing.expect(t, vk.upload_bytes(&executor.ctx, &batch.res_b, res_bytes) == .None)
		attn_mixer := qwen4_vk_hybrid_batch_mixer_for(&executor, batch, 0, false)
		cmd, _ := vk.cmd_begin(&executor.ctx)
		fl0 := &fv.layers[0]
		testing.expect(t, qwen4_vk_fitq_batch_record_premix(&executor, batch, &cmd, attn_mixer, fl0.hc_attn_down, fl0.hc_attn_up, &batch.attn_mixed_b, tokens, false) == .None)
		testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)

		// Compare last token against single-token HC premix.
		last := tokens - 1
		testing.expect(t, vk.upload_bytes(&executor.ctx, &tb.res_hc, res_bytes[last*hidden*4:(last+1)*hidden*4]) == .None)
		cmd, _ = vk.cmd_begin(&executor.ctx)
		testing.expect(t, qwen4_vk_fitq_record_hc_premix(&executor, &cmd, 0, .Attn, fl0.hc_attn_down, fl0.hc_attn_up, false) == .None)
		testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
		check_buf(t, &executor.ctx, "L0.hc_attn_mixed", &batch.attn_mixed_b, u64(last*width*4), &tb.attn_mixed, 0, width)

		// 2a. Check GDN in projections (qkv+z) before conv/recurrent runs!
		{
			qkv_n := 2 * qk_dim + v_dim
			stride := qkv_n + v_dim
			cmd, _ = vk.cmd_begin(&executor.ctx)
			perm_qkv := Qwen4_Vk_Fitq_Perm{heads = u32(cfg.head_count), stride = u32(cfg.ssm_time_step_rank / cfg.head_count), start = u32((2 * qk_dim) / 128)}
			perm_v := Qwen4_Vk_Fitq_Perm{heads = u32(cfg.head_count), stride = u32(cfg.ssm_time_step_rank / cfg.head_count), start = 0}
			act_r := vk.Buffer_Range{buffer = &batch.attn_mixed_b, size = u64(tokens * width) * size_of(f32)}
			qkv_r := vk.Buffer_Range{buffer = &batch.fitq_batch.gdn_qkv, size = u64(tokens * qkv_n) * size_of(f32)}
			z_r := vk.Buffer_Range{buffer = &batch.fitq_batch.gdn_z, size = u64(tokens * v_dim) * size_of(f32)}
			testing.expect(t, qwen4_vk_fitq_batch_quantize_rows(&executor.ctx, &cmd, &fv.rt, batch.fitq_batch, act_r, fl0.attn_qkv.in_signs_packed, width, tokens, fl0.attn_qkv.rot_in, fv.a8_block_size) == .None)
			testing.expect(t, qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, &cmd, batch.fitq_batch, fl0.attn_qkv, qkv_r, tokens, fv.a8_block_size, 0, 0, 1.0, false, perm_qkv) == .None)
			vk.cmd_barrier_compute_buffers(&cmd, {&batch.fitq_batch.y})
			testing.expect(t, qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, &cmd, batch.fitq_batch, fl0.attn_z, z_r, tokens, fv.a8_block_size, 0, 0, 1.0, false, perm_v) == .None)
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			// Compare single-token qkv+z on last token via dense_gdn_in.
			cmd, _ = vk.cmd_begin(&executor.ctx)
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &batch.attn_mixed_b, u64(last*width*4), &tb.attn_mixed, 0, u64(width*4))
			qwen4_vk_fitq_barrier_bufs(&cmd, {&tb.attn_mixed})
			in_params := vk.Fitq_Dense_GDN_In_Params{
				width = width, qk_dim = qk_dim, v_dim = v_dim,
				num_k_heads = cfg.head_count, v_per_k = cfg.ssm_time_step_rank / cfg.head_count, head_dim = cfg.ssm_state_size,
				x = qwen4_vk_fitq_buf_range(&tb.attn_mixed, width, size_of(f32)),
				in_signs = fl0.attn_qkv.in_signs_packed,
				a_q = qwen4_vk_fitq_buf_range(&fv.a_q_buf, width, 1),
				a_scales = qwen4_vk_fitq_buf_range(&fv.a_scales_buf, width / fv.a8_block_size, size_of(f32)),
				a_sums = qwen4_vk_fitq_buf_range(&fv.a_sums_buf, width / fv.a8_block_size, size_of(i32)),
				qkv = {mat = qwen4_vk_fitq_dense_matrix(fl0.attn_qkv), raw = qwen4_vk_fitq_buf_range(&fv.y_buf, qkv_n, size_of(f32)), out = qwen4_vk_fitq_buf_range(&tb.gdn_conv_input, qkv_n, size_of(f32)), out_signs = fl0.attn_qkv.out_signs_packed, scale = 1.0},
				z = {mat = qwen4_vk_fitq_dense_matrix(fl0.attn_z), raw = qwen4_vk_fitq_range(&fv.y_buf, u64(qkv_n)*4, u64(v_dim)*4), out = qwen4_vk_fitq_range(&tb.gdn_conv_input, u64(qkv_n)*4, u64(v_dim)*4), out_signs = fl0.attn_z.out_signs_packed, scale = 1.0},
			}
			testing.expect(t, vk.cmd_fitq_dense_gdn_in(&cmd, &fv.dense_rt, in_params) == .None)
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			check_buf(t, &executor.ctx, "L0.gdn_qkv_raw", &batch.fitq_batch.gdn_qkv, u64(last*qkv_n*4), &tb.gdn_conv_input, 0, qkv_n)
			check_buf(t, &executor.ctx, "L0.gdn_z_raw", &batch.fitq_batch.gdn_z, u64(last*v_dim*4), &tb.gdn_conv_input, u64(qkv_n*4), v_dim)
			_ = stride
		}

		// Check gdn_conv_in_b copy vs gdn_qkv before running gdn_prefill_pipe.
		{
			qkv_n := 2 * qk_dim + v_dim
			stride := qkv_n + v_dim
			qkv_bytes := u64(qkv_n) * 4
			stride_bytes := u64(stride) * 4
			cmd, _ = vk.cmd_begin(&executor.ctx)
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &batch.fitq_batch.gdn_qkv, u64(last)*qkv_bytes, &batch.gdn_conv_in_b, u64(last)*stride_bytes, qkv_bytes)
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			check_buf(t, &executor.ctx, "L0.gdn_copy_check", &batch.gdn_conv_in_b, u64(last)*stride_bytes, &tb.gdn_conv_input, 0, qkv_n)
		}
		// 2. Layer 0 GDN (same attn_mixed_b input -> compare single token 0..tokens-1).
		// Reset recurrent/conv state to zero for both.
		bind := &executor.trunk_bind
		zero_rec := make([]u8, int(bind.recurrent.size))
		zero_conv := make([]u8, int(bind.conv.size))
		defer delete(zero_rec)
		defer delete(zero_conv)
		testing.expect(t, vk.upload_bytes(&executor.ctx, &bind.recurrent, zero_rec) == .None)
		// Save attn_mixed_b before record_gdn because layer_out_b aliases attn_mixed_b!
		attn_mixed_save := make([]u8, tokens * width * 4)
		defer delete(attn_mixed_save)
		{
			rs, _ := vk.create_buffer(&executor.ctx, u64(len(attn_mixed_save)), .Readback)
			defer vk.destroy_buffer(&executor.ctx, &rs)
			cmd, _ = vk.cmd_begin(&executor.ctx)
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &batch.attn_mixed_b, 0, &rs, 0, u64(len(attn_mixed_save)))
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rs, attn_mixed_save) == .None)
		}

		// Run batch record_gdn.
		testing.expect(t, vk.upload_bytes(&executor.ctx, &bind.conv, zero_conv) == .None)
		cmd, _ = vk.cmd_begin(&executor.ctx)
		testing.expect(t, qwen4_vk_fitq_batch_record_gdn(&executor, batch, &cmd, 0, tokens, nil) == .None)
		testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)

		// Save batch GDN outputs to host.
		b_gdn_out := make([]f32, width)
		b_rec := make([]f32, cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size)
		b_conv := make([]f32, (cfg.ssm_conv_kernel - 1) * 2 * cfg.ssm_inner_size)
		defer delete(b_gdn_out)
		defer delete(b_rec)
		defer delete(b_conv)
		{
			rb, _ := vk.create_buffer(&executor.ctx, u64(width*4), .Readback)
			rr, _ := vk.create_buffer(&executor.ctx, u64(len(b_rec)*4), .Readback)
			rc, _ := vk.create_buffer(&executor.ctx, u64(len(b_conv)*4), .Readback)
			defer vk.destroy_buffer(&executor.ctx, &rb)
			defer vk.destroy_buffer(&executor.ctx, &rr)
			defer vk.destroy_buffer(&executor.ctx, &rc)
			cmd, _ = vk.cmd_begin(&executor.ctx)
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &batch.layer_out_b, u64(last*width*4), &rb, 0, u64(width*4))
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &bind.recurrent, 0, &rr, 0, u64(len(b_rec)*4))
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &bind.conv, 0, &rc, 0, u64(len(b_conv)*4))
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rb, slice.reinterpret([]u8, b_gdn_out)) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rr, slice.reinterpret([]u8, b_rec)) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rc, slice.reinterpret([]u8, b_conv)) == .None)
		}

		// Run single-token GDN sequentially from zero state over tokens 0..tokens-1.
		testing.expect(t, vk.upload_bytes(&executor.ctx, &bind.recurrent, zero_rec) == .None)
		testing.expect(t, vk.upload_bytes(&executor.ctx, &bind.conv, zero_conv) == .None)
		for tok in 0 ..< tokens {
			testing.expect(t, vk.upload_bytes(&executor.ctx, &tb.attn_mixed, attn_mixed_save[tok*width*4:(tok+1)*width*4]) == .None)
			cmd, _ = vk.cmd_begin(&executor.ctx)
			testing.expect(t, qwen4_vk_fitq_record_gdn(&executor, &cmd, 0) == .None)
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
		}
		{
			s_gdn_out := make([]f32, width)
			s_rec := make([]f32, len(b_rec))
			s_conv := make([]f32, len(b_conv))
			defer delete(s_gdn_out)
			defer delete(s_rec)
			defer delete(s_conv)
			rb, _ := vk.create_buffer(&executor.ctx, u64(width*4), .Readback)
			rr, _ := vk.create_buffer(&executor.ctx, u64(len(b_rec)*4), .Readback)
			rc, _ := vk.create_buffer(&executor.ctx, u64(len(b_conv)*4), .Readback)
			defer vk.destroy_buffer(&executor.ctx, &rb)
			defer vk.destroy_buffer(&executor.ctx, &rr)
			defer vk.destroy_buffer(&executor.ctx, &rc)
			cmd, _ = vk.cmd_begin(&executor.ctx)
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &tb.layer_out, 0, &rb, 0, u64(width*4))
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &bind.recurrent, 0, &rr, 0, u64(len(s_rec)*4))
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &bind.conv, 0, &rc, 0, u64(len(s_conv)*4))
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rb, slice.reinterpret([]u8, s_gdn_out)) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rr, slice.reinterpret([]u8, s_rec)) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rc, slice.reinterpret([]u8, s_conv)) == .None)

			c1, e1 := fitq_parity_cos_err(b_gdn_out, s_gdn_out)
			c2, e2 := fitq_parity_cos_err(b_rec, s_rec)
			c3, e3 := fitq_parity_cos_err(b_conv, s_conv)
			fmt.printf("  %-24s cos=%.6f max_err=%.6f\n", "L0.gdn_layer_out", c1, e1)
			fmt.printf("  %-24s cos=%.6f max_err=%.6f\n", "L0.gdn_recurrent", c2, e2)
			fmt.printf("  %-24s cos=%.6f max_err=%.6f\n", "L0.gdn_conv", c3, e3)
			testing.expectf(t, c1 >= 0.995, "L0.gdn_layer_out cos=%.6f", c1)
			testing.expectf(t, c2 >= 0.995, "L0.gdn_recurrent cos=%.6f", c2)
			testing.expectf(t, c3 >= 0.995, "L0.gdn_conv cos=%.6f", c3)
		}
		check_buf(t, &executor.ctx, "L0.gdn_conv_in_last", &batch.gdn_conv_in_b, u64(last*(2*qk_dim+2*v_dim)*4), &tb.gdn_conv_input, 0, 2*qk_dim+2*v_dim)

		// 3. Layer 0 HC FFN premix with inject=true.
		ffn_mixer := qwen4_vk_hybrid_batch_mixer_for(&executor, batch, 0, true)
		cmd, _ = vk.cmd_begin(&executor.ctx)
		testing.expect(t, qwen4_vk_fitq_batch_record_premix(&executor, batch, &cmd, ffn_mixer, fl0.hc_ffn_down, fl0.hc_ffn_up, &batch.ffn_mixed_b, tokens, true) == .None)
		testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
		cmd, _ = vk.cmd_begin(&executor.ctx)
		testing.expect(t, qwen4_vk_fitq_record_hc_premix(&executor, &cmd, 0, .Ffn, fl0.hc_ffn_down, fl0.hc_ffn_up, true) == .None)
		testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
		check_buf(t, &executor.ctx, "L0.res_after_inject", &batch.res_b, u64(last*hidden*4), &tb.res_hc, 0, hidden)
		check_buf(t, &executor.ctx, "L0.hc_ffn_mixed", &batch.ffn_mixed_b, u64(last*width*4), &tb.ffn_mixed, 0, width)

		// 4. QSA projections check (layer qsa_layer) BEFORE RoPE/RMSNorm mutates q/k/v/idx.
		if qsa_layer >= 0 {
			flq := &fv.layers[qsa_layer]
			act_r := vk.Buffer_Range{buffer = &batch.attn_mixed_b, size = u64(tokens * width) * size_of(f32)}
			q_r := vk.Buffer_Range{buffer = &batch.q_packed_b, size = u64(tokens * 2 * q_dim) * size_of(f32)}
			k_r := vk.Buffer_Range{buffer = &batch.k_buf_b, size = u64(tokens * kv_dim) * size_of(f32)}
			v_r := vk.Buffer_Range{buffer = &batch.v_buf_b, size = u64(tokens * kv_dim) * size_of(f32)}
			idx_qk_r := vk.Buffer_Range{buffer = &batch.fitq_batch.idx_qk, size = u64(tokens * (idx_q + idx_k)) * size_of(f32)}
			cmd, _ = vk.cmd_begin(&executor.ctx)
			testing.expect(t, qwen4_vk_fitq_batch_quantize_rows(&executor.ctx, &cmd, &fv.rt, batch.fitq_batch, act_r, flq.attn_q.in_signs_packed, width, tokens, flq.attn_q.rot_in, fv.a8_block_size) == .None)
			testing.expect(t, qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, &cmd, batch.fitq_batch, flq.attn_q, q_r, tokens, fv.a8_block_size) == .None)
			vk.cmd_barrier_compute_buffers(&cmd, {&batch.fitq_batch.y})
			testing.expect(t, qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, &cmd, batch.fitq_batch, flq.attn_k, k_r, tokens, fv.a8_block_size) == .None)
			vk.cmd_barrier_compute_buffers(&cmd, {&batch.fitq_batch.y})
			testing.expect(t, qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, &cmd, batch.fitq_batch, flq.attn_v, v_r, tokens, fv.a8_block_size) == .None)
			vk.cmd_barrier_compute_buffers(&cmd, {&batch.fitq_batch.y})
			testing.expect(t, qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, &cmd, batch.fitq_batch, flq.indexer_qk, idx_qk_r, tokens, fv.a8_block_size) == .None)
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			cmd, _ = vk.cmd_begin(&executor.ctx)
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &batch.attn_mixed_b, u64(last*width*4), &tb.attn_mixed, 0, u64(width*4))
			qwen4_vk_fitq_barrier_bufs(&cmd, {&tb.attn_mixed})
			testing.expect(t, qwen4_vk_fitq_record_qsa_proj(&executor, &cmd, qsa_layer) == .None)
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			check_buf(t, &executor.ctx, "QSA.q_packed_pre_rope", &batch.q_packed_b, u64(last*2*q_dim*4), &tb.q_packed, 0, 2*q_dim)
			check_buf(t, &executor.ctx, "QSA.k_buf_pre_rope", &batch.k_buf_b, u64(last*kv_dim*4), &tb.k_buf, 0, kv_dim)
			check_buf(t, &executor.ctx, "QSA.v_buf_pre_rope", &batch.v_buf_b, u64(last*kv_dim*4), &tb.v_buf, 0, kv_dim)
			check_buf(t, &executor.ctx, "QSA.idx_q_pre_rope", &batch.fitq_batch.idx_qk, u64(last*(idx_q+idx_k)*4), &tb.idx_q_buf, 0, idx_q)
			check_buf(t, &executor.ctx, "QSA.idx_k_pre_rope", &batch.fitq_batch.idx_qk, u64((last*(idx_q+idx_k)+idx_q)*4), &tb.idx_k_buf, 0, idx_k)
			_ = flq
		}

		// 5. PLE check (layer ple_layer).
		if ple_layer >= 0 && ple_in > 0 {
			ple_in_data := make([]f32, tokens * ple_in)
			defer delete(ple_in_data)
			for &v, i in ple_in_data {
				v = math.sin(f32(i) * 0.023) * 0.4
			}
			testing.expect(t, vk.upload_bytes(&executor.ctx, &batch.ple_emb_b, slice.reinterpret([]u8, ple_in_data)) == .None)
			testing.expect(t, vk.upload_bytes(&executor.ctx, &tb.ple_emb_buf, slice.reinterpret([]u8, ple_in_data[last*ple_in:])) == .None)
			cmd, _ = vk.cmd_begin(&executor.ctx)
			testing.expect(t, qwen4_vk_fitq_batch_record_ple(&executor, batch, &cmd, ple_layer, tokens, nil) == .None)
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			cmd, _ = vk.cmd_begin(&executor.ctx)
			testing.expect(t, qwen4_vk_fitq_record_ple(&executor, &cmd, ple_layer) == .None)
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			check_buf(t, &executor.ctx, "PLE.key", &batch.ple_key_b, u64(last*hidden*4), &tb.ple_key_buf, 0, hidden)
			check_buf(t, &executor.ctx, "PLE.val", &batch.ple_val_b, u64(last*width*4), &tb.ple_val_buf, 0, width)
		}
		_ = qk_dim
		_ = v_dim
	}

	// End-to-end logits comparison: batch vs token loop across 1, 4, 64, 100 tokens.
	for count in ([?]int{1, 4, 64, 100}) {
		toks := make([]i32, count)
		defer delete(toks)
		for idx in 0 ..< count {
			toks[idx] = i32((idx * 97 + 1) % 1000 + 1)
		}
		if count <= 4 {
			base := [4]i32{1, 100, 200, 300}
			copy(toks, base[:count])
		}
		vocab := cfg.vocab_size
		batch_all := make([]f32, count * vocab)
		single_all := make([]f32, count * vocab)
		defer delete(batch_all)
		defer delete(single_all)

		s_state, _ := qwen4_state_init(&weights, 256)
		defer qwen4_state_destroy(&s_state)
		for idx in 0 ..< count {
			l, err := qwen4_vk_hybrid_forward_token(&weights, &s_state, &executor.batch.scratch, nil, &executor, toks[idx], idx, true)
			testing.expectf(t, err == .None, "single count=%d tok %d: %v", count, idx, err)
			copy(single_all[idx*vocab:(idx+1)*vocab], l)
		}

		b_state, _ := qwen4_state_init(&weights, 256)
		defer qwen4_state_destroy(&b_state)
		_, b_err := qwen4_vk_hybrid_forward_batch(&weights, &b_state, &executor.batch.scratch, nil, &executor, toks, 0, true, batch_all, 64)
		testing.expectf(t, b_err == .None, "batch count=%d: %v", count, b_err)
		min_cos: f64 = 1.0
		sum_cos: f64 = 0.0
		min_idx := 0
		mismatches := 0
		for idx in 0 ..< count {
			c, _ := fitq_parity_cos_err(batch_all[idx*vocab:(idx+1)*vocab], single_all[idx*vocab:(idx+1)*vocab])
			bt := qwen4_batch_argmax(batch_all[idx*vocab:(idx+1)*vocab])
			st := qwen4_batch_argmax(single_all[idx*vocab:(idx+1)*vocab])
			sum_cos += c
			if c < min_cos { min_cos = c; min_idx = idx }
			if bt != st { mismatches += 1 }
		}
		last_cos, last_err := fitq_parity_cos_err(batch_all[(count-1)*vocab:count*vocab], single_all[(count-1)*vocab:count*vocab])
		res_cos, res_err := fitq_parity_cos_err(b_state.res_hc[:hidden], s_state.res_hc[:hidden])
		mean_cos := sum_cos / f64(count)
		fmt.printf("=== E2E count=%d: res_cos=%.6f(err=%.4f) last_cos=%.6f(err=%.4f) mean_cos=%.6f min_cos=%.6f(@%d) top1_miss=%d/%d ===\n",
			count, res_cos, res_err, last_cos, last_err, mean_cos, min_cos, min_idx, mismatches, count)
		testing.expectf(t, mean_cos >= 0.99, "E2E count=%d mean_cos=%.6f", count, mean_cos)
		if count <= 4 {
			testing.expectf(t, mismatches == 0, "E2E count=%d top1_miss=%d", count, mismatches)
		}
	}

}
