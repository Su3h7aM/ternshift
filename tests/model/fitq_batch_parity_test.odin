package model

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:testing"
import gguf "../gguf"
import tokenizer "../tokenizer"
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

@(private)
fitq_parity_kld_cos :: proc(ref_logits, test_logits: []f32) -> (cos: f64, kld: f64, ref_top: int, test_top: int) {
	n := len(ref_logits)
	dot: f64 = 0
	na: f64 = 0
	nb: f64 = 0
	max_r: f64 = -1e30
	max_t: f64 = -1e30
	for i in 0 ..< n {
		rv := f64(ref_logits[i])
		tv := f64(test_logits[i])
		dot += rv * tv
		na += rv * rv
		nb += tv * tv
		if rv > max_r { max_r = rv; ref_top = i }
		if tv > max_t { max_t = tv; test_top = i }
	}
	cos = dot / (math.sqrt(na) * math.sqrt(nb)) if na > 0 && nb > 0 else 0
	sum_r: f64 = 0
	sum_t: f64 = 0
	for i in 0 ..< n {
		sum_r += math.exp(f64(ref_logits[i]) - max_r)
		sum_t += math.exp(f64(test_logits[i]) - max_t)
	}
	log_zr := max_r + math.ln(sum_r)
	log_zt := max_t + math.ln(sum_t)
	for i in 0 ..< n {
		log_pr := f64(ref_logits[i]) - log_zr
		log_pt := f64(test_logits[i]) - log_zt
		pr := math.exp(log_pr)
		if pr > 1e-12 {
			kld += pr * (log_pr - log_pt)
		}
	}
	return
}

@(private)
g_parity_rec_ids: []i32
@(private)
g_parity_rec_weights: []f32
@(private)
g_parity_rec_stride: int
@(private)
g_parity_rec_top_k: int

@(private)
fitq_parity_record_route :: proc(layer, pos: int, ids: []u32, weights: []f32) {
	if g_parity_rec_ids == nil || pos >= g_parity_rec_stride {
		return
	}
	off := (layer*g_parity_rec_stride + pos) * g_parity_rec_top_k
	for k in 0 ..< g_parity_rec_top_k {
		g_parity_rec_ids[off+k] = i32(ids[k])
		g_parity_rec_weights[off+k] = weights[k]
	}
}

// The budgets start with chunks of 4 scored rows. The test needs chunks of full size.
@(private)
fitq_parity_open_budgets :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	for &budget in executor.batch.prefill_budgets {
		budget = vk.submit_budget_init(vk.submit_policy(executor.ctx.low_priority), 1 << 40, 1 << 40)
	}
}

@(test)
test_fitq_batch_dense_parity_real_model :: proc(t: ^testing.T) {
	if os.get_env("TERNSHIFT_TEST_FITQ_BATCH_PARITY", context.temp_allocator) != "1" {
		return
	}
	// TERNSHIFT_TEST_FITQ_BATCH_TOKENS=600 compares a longer text and prints the numbers.
	total := 100
	verbose := false
	if text, found := os.lookup_env("TERNSHIFT_TEST_FITQ_BATCH_TOKENS", context.temp_allocator); found {
		value, parsed := strconv.parse_int(text)
		if !testing.expect(t, parsed && value >= 64) { return }
		total, verbose = value, true
	}
	max_seq := total + 156
	home := os.get_env("HOME", context.temp_allocator)
	model_path := fmt.tprintf("%s/Models/Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw.gguf", home)
	ngram_path := fmt.tprintf("%s/Models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-ngram-BF16.gguf", home)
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

	state, s_err := qwen4_state_init(&weights, max_seq)
	if !testing.expectf(t, s_err == .None, "qwen4_state_init: %v", s_err) {
		return
	}
	defer qwen4_state_destroy(&state)

	executor: Qwen4_Vk_Hybrid_Executor
	e_err := qwen4_vk_hybrid_init(&executor, &weights, Qwen4_Vk_Hybrid_Options{
		max_seq          = max_seq,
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
	if !testing.expect(t, qwen4_vk_hybrid_ensure_capacity(&executor, max_seq, 0) == .None) {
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
		testing.expectf(t, cos >= 0.995, "%s cosine too low: %.6f (max_err=%.6f)", label, cos, max_err)
	}

	// The pre-mix makes the quantized input of the token mixer. This test writes the
	// mixed row itself, so it must also make that input.
	quantize_mixed :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, cmd: ^vk.Command, signs: vk.Buffer_Range) -> vk.Vk_Error {
		fv := executor.fitq_vk
		vk.cmd_fitq_rotate_quantize_a8(
			cmd, &fv.rt, {buffer = &executor.trunk_buffers.attn_mixed}, signs,
			{buffer = &fv.a_q_buf}, {buffer = &fv.a_scales_buf}, {buffer = &fv.a_sums_buf}, executor.weights.cfg.embedding_length, 1,
		) or_return
		vk.cmd_barrier_compute(cmd)
		return .None
	}

	// More tokens than a verify window, which has its own recorders.
	for tokens in ([?]int{8, 64}) {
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
		testing.expect(t, qwen4_vk_hybrid_batch_record_premix(&executor, batch, &cmd, attn_mixer, tokens) == .None)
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
			testing.expect(t, qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, &cmd, batch.fitq_batch, fl0.attn_qkv, qkv_r, tokens, fv.a8_block_size, 0, 1.0, false, perm_qkv) == .None)
			vk.cmd_barrier_compute_buffers(&cmd, {&batch.fitq_batch.y})
			testing.expect(t, qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, &cmd, batch.fitq_batch, fl0.attn_z, z_r, tokens, fv.a8_block_size, 0, 1.0, false, perm_v) == .None)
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
		testing.expect(t, qwen4_vk_hybrid_batch_record_gdn(&executor, batch, &cmd, 0, tokens, nil) == .None)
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
			testing.expect(t, quantize_mixed(&executor, &cmd, fl0.attn_qkv.in_signs_packed) == .None)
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
			// The output keeps its rotation until the FFN pre-mix.
			testing.expect(t, vk.cmd_fitq_dense_unrotate(
				&cmd, &fv.dense_rt, qwen4_vk_fitq_buf_range(&tb.layer_out, width, 4), fl0.ssm_out.out_signs_packed,
				qwen4_vk_fitq_buf_range(&fv.y_rot_buf, width, 4), width,
			) == .None)
			qwen4_vk_fitq_barrier_bufs(&cmd, {&fv.y_rot_buf})
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &fv.y_rot_buf, 0, &rb, 0, u64(width*4))
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &bind.recurrent, 0, &rr, 0, u64(len(s_rec)*4))
			qwen4_vk_hybrid_cmd_copy_raw(&cmd, &bind.conv, 0, &rc, 0, u64(len(s_conv)*4))
			testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rb, slice.reinterpret([]u8, s_gdn_out)) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rr, slice.reinterpret([]u8, s_rec)) == .None)
			testing.expect(t, vk.download_bytes(&executor.ctx, &rc, slice.reinterpret([]u8, s_conv)) == .None)

			c1, _ := fitq_parity_cos_err(b_gdn_out, s_gdn_out)
			c2, _ := fitq_parity_cos_err(b_rec, s_rec)
			c3, _ := fitq_parity_cos_err(b_conv, s_conv)
			testing.expectf(t, c1 >= 0.995, "L0.gdn_layer_out cos=%.6f", c1)
			testing.expectf(t, c2 >= 0.995, "L0.gdn_recurrent cos=%.6f", c2)
			testing.expectf(t, c3 >= 0.995, "L0.gdn_conv cos=%.6f", c3)
		}
		check_buf(t, &executor.ctx, "L0.gdn_conv_in_last", &batch.gdn_conv_in_b, u64(last*(2*qk_dim+2*v_dim)*4), &tb.gdn_conv_input, 0, 2*qk_dim+2*v_dim)

		// 3. Layer 0 HC FFN premix with inject=true.
		ffn_mixer := qwen4_vk_hybrid_batch_mixer_for(&executor, batch, 0, true)
		cmd, _ = vk.cmd_begin(&executor.ctx)
		qwen4_vk_hybrid_batch_dispatch_hc_fused(&executor, &cmd, batch.hc_post[0], 1, tokens)
		vk.cmd_barrier_compute(&cmd)
		testing.expect(t, qwen4_vk_hybrid_batch_record_premix(&executor, batch, &cmd, ffn_mixer, tokens) == .None)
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
			testing.expect(t, quantize_mixed(&executor, &cmd, flq.attn_q.in_signs_packed) == .None)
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
			testing.expect(t, qwen4_vk_hybrid_batch_record_ple(&executor, batch, &cmd, ple_layer, tokens, nil) == .None)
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

	// End-to-end logits comparison on real corpus text (crossing 64-token chunk border).
	// Limits justified against Q3_K_XXS batch-vs-single noise floor:
	//   unforced Q3_K_XXS: count=64 cos=0.9974 kld=0.0117 top1=59/64 (92.2%);
	//                      count=100 cos=0.9974 kld=0.0087 top1=95/100 (95.0%).
	//   forced   FITQ2:    count=100 cos=0.9999 kld=0.0004 top1=99/100.
	tok, tok_err := load_tokenizer(file)
	if !testing.expectf(t, tok_err == .None, "load_tokenizer: %v", tok_err) { return }
	defer tokenizer.destroy(&tok)
	corpus, read_err := os.read_entire_file("testdata/baselines/ppl_corpus.txt", context.allocator)
	if !testing.expectf(t, read_err == nil, "read ppl_corpus.txt: %v", read_err) { return }
	defer delete(corpus)
	all_ids, enc_err := tokenizer.encode(&tok, string(corpus[:min(len(corpus), 16*total)]), false)
	if !testing.expectf(t, enc_err == .None && len(all_ids) >= total, "encode corpus: %v (%d)", enc_err, len(all_ids)) {
		if len(all_ids) > 0 { delete(all_ids) }
		return
	}
	defer delete(all_ids)
	toks := all_ids[:total]
	vocab := cfg.vocab_size
	n_layers := cfg.trunk_block_count
	top_k := cfg.expert_used_count

	single_all := make([]f32, total * vocab)
	defer delete(single_all)
	rec_ids := make([]i32, n_layers * total * top_k)
	rec_weights := make([]f32, n_layers * total * top_k)
	defer delete(rec_ids)
	defer delete(rec_weights)
	g_parity_rec_ids = rec_ids
	g_parity_rec_weights = rec_weights
	g_parity_rec_stride = total
	g_parity_rec_top_k = top_k
	fitq_single_route_hook = fitq_parity_record_route
	defer { fitq_single_route_hook = nil; g_parity_rec_ids = nil; g_parity_rec_weights = nil }
	testing.expect(t, qwen4_vk_hybrid_batch_resize(&executor, 64) == .None)

	s_state, _ := qwen4_state_init(&weights, max_seq)
	defer qwen4_state_destroy(&s_state)
	for idx in 0 ..< total {
		l, err := qwen4_vk_hybrid_forward_token(&weights, &s_state, &executor.batch.scratch, nil, &executor, toks[idx], idx, true)
		testing.expectf(t, err == .None, "single tok %d: %v", idx, err)
		copy(single_all[idx*vocab:(idx+1)*vocab], l)
	}
	fitq_single_route_hook = nil

	for forced in ([?]bool{true, false}) {
		for count in ([?]int{4, 64, total}) {
			batch_all := make([]f32, count * vocab)
			defer delete(batch_all)
			b_state, _ := qwen4_state_init(&weights, max_seq)
			defer qwen4_state_destroy(&b_state)
			if forced {
				fitq_batch_force_route_ids = g_parity_rec_ids
				fitq_batch_force_route_weights = g_parity_rec_weights
				fitq_batch_force_route_stride_tok = total
			}
			fitq_parity_open_budgets(&executor)
			_, b_err := qwen4_vk_hybrid_forward_batch(&weights, &b_state, &executor.batch.scratch, nil, &executor, toks[:count], 0, true, batch_all, 64)
			// Without score rows, one chunk holds the complete text.
			l_state, _ := qwen4_state_init(&weights, max_seq)
			defer qwen4_state_destroy(&l_state)
			last, l_err := qwen4_vk_hybrid_forward_batch(&weights, &l_state, &executor.batch.scratch, nil, &executor, toks[:count], 0, true)
			if testing.expectf(t, l_err == .None, "last row forced=%v count=%d: %v", forced, count, l_err) {
				c, kld, rt, bt := fitq_parity_kld_cos(single_all[(count-1)*vocab:count*vocab], last)
				if verbose {
					fmt.printfln("one chunk: forced=%v count=%d cos=%.6f kld=%.6f top1=%v", forced, count, c, kld, rt == bt)
				}
				testing.expectf(t, c >= (forced ? 0.999 : 0.98), "last row forced=%v count=%d: cos=%.6f kld=%.6f", forced, count, c, kld)
				// The decode graph continues from the state of the batch path.
				_, next_err := qwen4_vk_hybrid_forward_token(&weights, &l_state, &executor.batch.scratch, nil, &executor, toks[0], count, true)
				testing.expectf(t, next_err == .None, "decode after the batch: %v", next_err)
			}
			fitq_batch_force_route_ids = nil
			fitq_batch_force_route_weights = nil
			testing.expectf(t, b_err == .None, "batch forced=%v count=%d: %v", forced, count, b_err)
			sum_cos: f64 = 0
			sum_kld: f64 = 0
			agree := 0
			min_cos: f64 = 1
			for idx in 0 ..< count {
				c, kld, rt, bt := fitq_parity_kld_cos(single_all[idx*vocab:(idx+1)*vocab], batch_all[idx*vocab:(idx+1)*vocab])
				sum_cos += c
				min_cos = min(min_cos, c)
				sum_kld += kld
				if rt == bt { agree += 1 }
			}
			mean_cos := sum_cos / f64(count)
			mean_kld := sum_kld / f64(count)
			if verbose {
				fmt.printfln("forced=%v count=%d mean_cos=%.6f min_cos=%.6f mean_kld=%.6f top1=%d/%d", forced, count, mean_cos, min_cos, mean_kld, agree, count)
			}
			if forced {
				testing.expectf(t, mean_cos >= 0.9995 && mean_kld <= 0.002 && agree*100 >= count*98,
					"forced count=%d: mean_cos=%.6f mean_kld=%.6f top1=%d/%d", count, mean_cos, mean_kld, agree, count)
			} else {
				testing.expectf(t, mean_cos >= 0.995 && mean_kld <= 0.03 && agree*100 >= count*92,
					"unforced count=%d: mean_cos=%.6f mean_kld=%.6f top1=%d/%d", count, mean_cos, mean_kld, agree, count)
			}
		}
	}
}
