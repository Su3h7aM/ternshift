package model

import "core:c"
import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:sys/posix"
import "core:testing"
import "vendor:vulkan"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

@(private)
qwen4_mtp_vk_lora_test_max_diff :: proc(a, b: []f32) -> f32 {
	worst: f32
	for value, index in a {
		worst = max(worst, math.abs(value-b[index]))
	}
	return worst
}

@(private)
qwen4_mtp_vk_lora_test_finite :: proc(values: []f32) -> bool {
	for value in values {
		if math.is_nan(value) || math.is_inf(value) {
			return false
		}
	}
	return true
}

@(private)
qwen4_mtp_vk_lora_test_ready_tiny :: proc(tiny: ^Qwen4_LoRA_Test_Tiny_Weights) {
	qwen4_lora_test_init_tiny_weights(tiny)
	tiny.weights.cfg.block_count = 3
	tiny.weights.cfg.nextn_predict_layers = 1
}

@(private)
qwen4_mtp_vk_lora_test_reject :: proc(
	t: ^testing.T,
	weights: ^Qwen4_Weights,
	name: string,
	rank, rows, cols: int,
	want: string,
) {
	bad: LoRA_Adapter
	bad.user_scale = 1
	if !testing.expectf(
		t, qwen4_lora_test_add_pair(&bad, name, rank, rows, cols, 1, .F32, .F32, 0),
		"add rejected adapter tin %s", name,
	) {
		qwen4_lora_test_adapter_destroy(&bad)
		return
	}
	defer qwen4_lora_test_adapter_destroy(&bad)
	failure := qwen4_vk_lora_validate_adapter(weights, &bad, 8, context.allocator)
	testing.expectf(
		t, failure != "" && strings.contains(failure, want),
		"target %s: failure %q must contain %q", name, failure, want,
	)
	if failure != "" {
		delete(failure, context.allocator)
	}
}

@(test)
test_qwen4_vk_lora_mtp_targets_geometry_and_validation :: proc(t: ^testing.T) {
	tiny: Qwen4_LoRA_Test_Tiny_Weights
	qwen4_mtp_vk_lora_test_ready_tiny(&tiny)
	cfg := &tiny.weights.cfg
	if !testing.expect(t, qwen4_mtp_lora_model_ready(cfg), "MTP-ready tiny config must be accepted") {
		return
	}
	for target in Qwen4_Mtp_LoRA_Target {
		suffix := qwen4_mtp_lora_target_suffix(target)
		parsed_suffix, suffix_ok := qwen4_mtp_lora_target_from_suffix(suffix)
		testing.expect(t, suffix_ok && parsed_suffix == target)
		name := fmt.tprintf("blk.%d.%s", cfg.trunk_block_count, suffix)
		layer, parsed, ok := qwen4_mtp_lora_parse_target_name(name)
		testing.expect(t, ok)
		testing.expect_value(t, layer, cfg.trunk_block_count)
		testing.expect_value(t, parsed, target)
	}
	testing.expect(t, !qwen4_mtp_lora_model_ready(nil))
	saved_nextn := cfg.nextn_predict_layers
	cfg.nextn_predict_layers = 0
	testing.expect(t, !qwen4_mtp_lora_model_ready(cfg))
	cfg.nextn_predict_layers = saved_nextn

	width := cfg.embedding_length
	hidden := cfg.hc_count*width
	eh_rows, eh_cols, eh_ok := qwen4_mtp_lora_target_geometry(cfg, .Eh_Proj)
	testing.expect(t, eh_ok && eh_rows == width && eh_cols == 2*width)
	down_rows, down_cols, down_ok := qwen4_mtp_lora_target_geometry(cfg, .Hc_Head_Down)
	testing.expect(t, down_ok && down_rows == cfg.hc_low_rank && down_cols == hidden)
	up_rows, up_cols, up_ok := qwen4_mtp_lora_target_geometry(cfg, .Hc_Head_Up)
	testing.expect(t, up_ok && up_rows == hidden && up_cols == cfg.hc_low_rank)

	adapter: LoRA_Adapter
	adapter.user_scale = 1
	defer qwen4_lora_test_adapter_destroy(&adapter)
	formats := [3]tensor.DType{.F32, .F16, .BF16}
	for target, index in ([3]Qwen4_Mtp_LoRA_Target{.Eh_Proj, .Hc_Head_Down, .Hc_Head_Up}) {
		rows, cols, ok := qwen4_mtp_lora_target_geometry(cfg, target)
		if !testing.expect(t, ok) {
			return
		}
		name := fmt.tprintf("blk.%d.%s", cfg.trunk_block_count, qwen4_mtp_lora_target_suffix(target))
		if !testing.expect(t, qwen4_lora_test_add_pair(
			&adapter, name, 2, rows, cols, 0.5,
			formats[index%3], formats[(index+1)%3], f32(index),
		)) {
			return
		}
	}
	if !testing.expect(t, qwen4_lora_test_add_pair(
		&adapter, "output.weight", 2,
		tiny.weights.output.rows, tiny.weights.output.cols, 0.5, .BF16, .F32, 5,
	)) {
		return
	}
	if failure := qwen4_vk_lora_validate_adapter(&tiny.weights, &adapter, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "supported MTP adapter must validate: %s", failure)
		delete(failure, context.allocator)
		return
	}

	mtp_layer := cfg.trunk_block_count
	norm_names := [?]string{
		"nextn.hnorm.weight",
		"nextn.enorm.weight",
		"nextn.hc_head_norm.weight",
		"attn_q_norm.weight",
		"attn_k_norm.weight",
		"indexer.q_norm.weight",
		"indexer.k_norm.weight",
		"hc_attn_norm.weight",
		"hc_ffn_norm.weight",
		"ssm_norm.weight",
	}
	for suffix in norm_names {
		name := fmt.tprintf("blk.%d.%s", mtp_layer, suffix)
		qwen4_mtp_vk_lora_test_reject(t, &tiny.weights, name, 2, 2, 2, "MTP norm parameter")
	}
	for suffix in ([2]string{"ssm_a", "ssm_dt.bias"}) {
		name := fmt.tprintf("blk.%d.%s", mtp_layer, suffix)
		qwen4_mtp_vk_lora_test_reject(t, &tiny.weights, name, 2, 2, 2, "MTP recurrent-state parameter")
	}
	for suffix in ([2]string{"ssm_conv1d.weight", "ple_conv1d.weight"}) {
		name := fmt.tprintf("blk.%d.%s", mtp_layer, suffix)
		qwen4_mtp_vk_lora_test_reject(t, &tiny.weights, name, 2, 2, 2, "MTP convolution")
	}
	for suffix in ([2]string{"ple_key.weight", "ple_value.weight"}) {
		name := fmt.tprintf("blk.%d.%s", mtp_layer, suffix)
		qwen4_mtp_vk_lora_test_reject(t, &tiny.weights, name, 2, 2, 2, "PLE projection")
	}
	for suffix in ([3]string{"attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight"}) {
		name := fmt.tprintf("blk.%d.%s", mtp_layer, suffix)
		qwen4_mtp_vk_lora_test_reject(t, &tiny.weights, name, 2, 2, 2, "recurrent-block projection")
	}
	for suffix in ([5]string{
		"nextn.embed_tokens.weight",
		"nextn.shared_head_head.weight",
		"nextn.shared_head_norm.weight",
		"nextn.pre_projection.weight",
		"nextn.post_projection.weight",
	}) {
		name := fmt.tprintf("blk.%d.%s", mtp_layer, suffix)
		qwen4_mtp_vk_lora_test_reject(t, &tiny.weights, name, 2, 2, 2, "separate MTP embedding")
	}
	qwen4_mtp_vk_lora_test_reject(
		t, &tiny.weights,
		fmt.tprintf("blk.%d.nextn.unknown.weight", mtp_layer), 2, 2, 2,
		"not one of the supported Qwen4 MTP linear projections",
	)
	qwen4_mtp_vk_lora_test_reject(
		t, &tiny.weights,
		fmt.tprintf("blk.%d.attn_q.weight", mtp_layer), 2, 2, 2,
		"MTP draft block",
	)
	qwen4_mtp_vk_lora_test_reject(
		t, &tiny.weights,
		fmt.tprintf("blk.%d.nextn.eh_proj.weight", mtp_layer), 2, 5, 9,
		"does not match base",
	)
	qwen4_mtp_vk_lora_test_reject(
		t, &tiny.weights,
		fmt.tprintf("blk.%d.nextn.hc_head_down.weight", mtp_layer), 0, 3, 20,
		"does not match base",
	)

	bad_dtype: LoRA_Adapter
	bad_dtype.user_scale = 1
	defer qwen4_lora_test_adapter_destroy(&bad_dtype)
	name_eh := fmt.tprintf("blk.%d.nextn.eh_proj.weight", mtp_layer)
	if !testing.expect(t, qwen4_lora_test_add_pair(
		&bad_dtype, name_eh, 2, eh_rows, eh_cols, 0.5, .F32, .F32, 0,
	)) {
		return
	}
	pair := bad_dtype.pairs[name_eh]
	pair.a_dtype = .Q4_0
	bad_dtype.pairs[name_eh] = pair
	failure := qwen4_vk_lora_validate_adapter(&tiny.weights, &bad_dtype, 8, context.allocator)
	testing.expectf(
		t, failure != "" && strings.contains(failure, "unsupported dtype"),
		"MTP Q4_0 A operand must fail with unsupported dtype, got %q", failure,
	)
	if failure != "" {
		delete(failure, context.allocator)
	}
	pair.a_dtype = .Q8_0
	bad_dtype.pairs[name_eh] = pair
	failure = qwen4_vk_lora_validate_adapter(&tiny.weights, &bad_dtype, 8, context.allocator)
	testing.expectf(
		t, failure != "" && strings.contains(failure, "whole number of blocks"),
		"MTP Q8_0 A operand on unaligned cols must fail row-block validation, got %q", failure,
	)
	if failure != "" {
		delete(failure, context.allocator)
	}

	bad_scale: LoRA_Adapter
	bad_scale.user_scale = 1
	defer qwen4_lora_test_adapter_destroy(&bad_scale)
	if qwen4_lora_test_add_pair(&bad_scale, name_eh, 2, eh_rows, eh_cols, 0, .F32, .F32, 0) {
		failure = qwen4_vk_lora_validate_adapter(&tiny.weights, &bad_scale, 8, context.allocator)
		testing.expectf(
			t, failure != "" && strings.contains(failure, "invalid scale"),
			"zero MTP pair scale must fail, got %q", failure,
		)
		if failure != "" {
			delete(failure, context.allocator)
		}
	}

	bad_unready: LoRA_Adapter
	bad_unready.user_scale = 1
	defer qwen4_lora_test_adapter_destroy(&bad_unready)
	cfg.nextn_predict_layers = 0
	if qwen4_lora_test_add_pair(&bad_unready, name_eh, 2, eh_rows, eh_cols, 0.5, .F32, .F32, 0) {
		failure = qwen4_vk_lora_validate_adapter(&tiny.weights, &bad_unready, 8, context.allocator)
		testing.expectf(
			t, failure != "" && strings.contains(failure, "declares no MTP draft block"),
			"unready MTP model must reject MTP target, got %q", failure,
		)
		if failure != "" {
			delete(failure, context.allocator)
		}
	}
	cfg.nextn_predict_layers = saved_nextn
}

@(test)
test_qwen4_vk_lora_mtp_spec_begin_preserves_cache_identity :: proc(t: ^testing.T) {
	residual := [8]f32{}
	state := Qwen4_State{res_hc = residual[:], pos = 5, max_seq = 16}
	rt: Qwen4_Vk_LoRA_Runtime
	rt.layers = make([]Qwen4_Vk_LoRA_Layer, 1)
	defer delete(rt.layers)

	spec := Qwen4_Vk_Spec_State{}
	spec.ready = true
	spec.width = 4
	spec.hidden = len(residual)
	spec.vocab = 32
	spec.state = &state
	spec.enable_ngram = false
	spec.max_draft_mtp = 3
	spec.adaptive_mtp_depth = 3
	spec.h_seed = make([]f32, spec.hidden)
	defer delete(spec.h_seed)
	spec.h_chain = make([]f32, spec.hidden)
	defer delete(spec.h_chain)
	spec.mtp_ready = true
	spec.mtp.ready = true
	spec.mtp.gpu.active = 1
	spec.mtp.lora = &rt

	prompt := [4]i32{1, 2, 3, 4}

	// Baseline: the executor prefilled four MTP cells while no adapter is
	// active. spec_begin resets the cursor and restores the prefilled position,
	// so it must preserve the cache identity too.
	testing.expect_value(t, rt.generation, u64(0))
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&spec.mtp))
	spec.mtp.pos = len(prompt)
	testing.expect_value(t, qwen4_vk_spec_begin(&spec, prompt[:], 5), Qwen4_Vk_Spec_Error.None)
	testing.expect_value(t, spec.mtp.pos, len(prompt))
	testing.expect(
		t, qwen4_mtp_vk_lora_cache_begin(&spec.mtp),
		"baseline prefilled MTP cache must stay usable after spec_begin",
	)

	// An active adapter's generation is preserved across spec_begin, and a
	// real swap still invalidates the populated cache until rewind/reset.
	rt.pair_count = 1
	rt.generation = 7
	qwen4_mtp_vk_reset(&spec.mtp)
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&spec.mtp))
	spec.mtp.pos = len(prompt)
	testing.expect_value(t, qwen4_vk_spec_begin(&spec, prompt[:], 5), Qwen4_Vk_Spec_Error.None)
	testing.expect_value(t, spec.mtp.pos, len(prompt))
	testing.expect(
		t, qwen4_mtp_vk_lora_cache_begin(&spec.mtp),
		"LoRA prefilled MTP cache must stay usable after spec_begin",
	)
	rt.generation = 8
	testing.expect(
		t, !qwen4_mtp_vk_lora_cache_begin(&spec.mtp),
		"adapter swap must invalidate the prefilled MTP cache",
	)
	testing.expect_value(t, spec.mtp.pos, len(prompt))
	testing.expect(t, qwen4_mtp_vk_rewind(&spec.mtp, 0))
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&spec.mtp))
	testing.expect_value(t, spec.mtp.pos, 0)

	// A skipped prefill (image prompt) keeps MTP disabled.
	spec.mtp.prefill_skipped = true
	testing.expect_value(t, qwen4_vk_spec_begin(&spec, prompt[:], 5), Qwen4_Vk_Spec_Error.None)
	testing.expect(t, spec.mtp.prefill_skipped)
	testing.expect_value(t, spec.mtp.pos, 0)
	testing.expect(t, !qwen4_vk_hybrid_mtp_aligned(&spec.mtp, &state))
}

@(test)
test_qwen4_vk_lora_mtp_preflight_and_shortlist_bounds :: proc(t: ^testing.T) {
	ctx := vk.Compute_Context{device = vulkan.Device(cast(rawptr)uintptr(1))}
	rt: Qwen4_Vk_LoRA_Runtime
	rt.ctx = &ctx
	rt.pipelines_loaded = true
	rt.tmp_tokens = 4
	rt.tmp_rank = 8
	rt.pair_count = 4
	rt.layers = make([]Qwen4_Vk_LoRA_Layer, 1)
	defer delete(rt.layers)
	rt.storage = vk.Buffer{handle = vulkan.Buffer(1), size = 1 << 20}
	rt.tmp = vk.Buffer{handle = vulkan.Buffer(1), size = 1 << 20}
	rt.mtp.active = true
	rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Eh_Proj)] = Qwen4_Vk_LoRA_Entry{
		active = true, rank = 2, rows = 8, cols = 16, scale = 1,
		a_format = .F32, b_format = .F32,
	}
	rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Hc_Head_Down)] = Qwen4_Vk_LoRA_Entry{
		active = true, rank = 2, rows = 4, cols = 16, scale = 1,
		a_format = .F32, b_format = .F32,
	}
	rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Hc_Head_Up)] = Qwen4_Vk_LoRA_Entry{
		active = true, rank = 2, rows = 16, cols = 4, scale = 1,
		a_format = .F32, b_format = .F32,
	}
	rt.output = Qwen4_Vk_LoRA_Entry{
		active = true, rank = 2, rows = 32, cols = 8, scale = 1,
		a_format = .F32, b_format = .F32,
	}
	indexed_pipeline := vk.Compute_Pipeline{pipeline = vulkan.Pipeline(1)}
	rt.pipeline_b_indexed[int(vk.LoRA_Delta_Format.F32)] = indexed_pipeline

	state: Qwen4_Mtp_Vk_State
	state.lora = &rt
	state.dims = Qwen4_Mtp_Vk_Dims{width = 8, vocab = 32, hidden = 16, low_rank = 4}
	state.shortlist_capacity = 6
	state.bufs.shortlist_ids = vk.Buffer{handle = vulkan.Buffer(1), size = 6*size_of(u32)}

	testing.expect(t, qwen4_mtp_vk_lora_eh_preflight(&state, 4))
	testing.expect(t, !qwen4_mtp_vk_lora_eh_preflight(&state, 5))
	testing.expect(t, qwen4_mtp_vk_lora_head_preflight(&state, 0))
	testing.expect(t, qwen4_mtp_vk_lora_head_preflight(&state, 6))
	testing.expect(t, !qwen4_mtp_vk_lora_head_preflight(&state, 7))
	state.bufs.shortlist_ids.size = 4*size_of(u32)
	testing.expect(t, !qwen4_mtp_vk_lora_head_preflight(&state, 5))
	state.bufs.shortlist_ids.size = 6*size_of(u32)
	rt.pipeline_b_indexed[int(vk.LoRA_Delta_Format.F32)] = {}
	testing.expect(t, qwen4_mtp_vk_lora_head_preflight(&state, 0))
	testing.expect(t, !qwen4_mtp_vk_lora_head_preflight(&state, 3))
	rt.pipeline_b_indexed[int(vk.LoRA_Delta_Format.F32)] = indexed_pipeline
	rt.output.cols = 7
	testing.expect(t, !qwen4_mtp_vk_lora_head_preflight(&state, 0))
	rt.output.cols = 8
	rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Hc_Head_Down)].rank = 9
	testing.expect(t, !qwen4_mtp_vk_lora_head_preflight(&state, 0))
	rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Hc_Head_Down)].rank = 2
	rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Eh_Proj)].active = false
	testing.expect(t, qwen4_mtp_vk_lora_eh_preflight(&state, 5))
	rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Eh_Proj)].active = true
	rt.output.active = false
	testing.expect(t, qwen4_mtp_vk_lora_head_preflight(&state, 7))

	// Quantized MTP entries size spans from device row bytes: Q4_K A uses
	// 144-byte superblocks and Q8_0 B uses 36-byte GPU blocks at rank 32.
	rt.tmp_tokens = 4
	rt.tmp_rank = 32
	rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Eh_Proj)] = Qwen4_Vk_LoRA_Entry{
		active = true, rank = 32, rows = 8, cols = 256, scale = 1,
		a_offset = 0, b_offset = 8192,
		a_format = .Q4_K, b_format = .Q8_0,
	}
	saved_storage_size := rt.storage.size
	rt.storage.size = 8192 + 8*quant.Q8_0_GPU_BLOCK_BYTES
	testing.expect(t, qwen4_mtp_vk_lora_entry_preflight(
		&rt, &rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Eh_Proj)], 4,
	))
	rt.storage.size = 8192 + 8*size_of(quant.Block_Q8_0)
	testing.expect(t, !qwen4_mtp_vk_lora_entry_preflight(
		&rt, &rt.mtp.entries[int(Qwen4_Mtp_LoRA_Target.Eh_Proj)], 4,
	))
	rt.storage.size = saved_storage_size
}

@(private)
qwen4_mtp_vk_lora_test_apply_mtp_parity :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	adapter: ^LoRA_Adapter,
	cfg: ^Qwen4_Config,
	target: Qwen4_Mtp_LoRA_Target,
) -> bool {
	rows, cols, geometry_ok := qwen4_mtp_lora_target_geometry(cfg, target)
	if !testing.expect(t, geometry_ok) {
		return false
	}
	tokens := 3
	src_offset_bytes := u64(4)*size_of(f32)
	dst_offset_bytes := u64(3)*size_of(f32)
	src_stride := cols+2
	dst_stride := rows+1
	src_host := make([]f32, int(src_offset_bytes/size_of(f32))+tokens*src_stride)
	dst_host := make([]f32, int(dst_offset_bytes/size_of(f32))+tokens*dst_stride)
	defer delete(src_host)
	defer delete(dst_host)
	for &value, index in src_host {
		value = f32(index%9-4)*0.11
	}
	for &value, index in dst_host {
		value = f32(index%5-2)*0.07
	}
	src_buf, src_err := vk.create_buffer(ctx, u64(len(src_host))*size_of(f32), .Device_Local)
	if !testing.expect_value(t, src_err, vk.Vk_Error.None) {
		return false
	}
	defer vk.destroy_buffer(ctx, &src_buf)
	dst_buf, dst_err := vk.create_buffer(ctx, u64(len(dst_host))*size_of(f32), .Device_Local)
	if !testing.expect_value(t, dst_err, vk.Vk_Error.None) {
		return false
	}
	defer vk.destroy_buffer(ctx, &dst_buf)
	if err := vk.upload_bytes(ctx, &src_buf, slice.to_bytes(src_host)); err != .None {
		testing.expectf(t, false, "upload MTP LoRA source: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(ctx, &dst_buf, slice.to_bytes(dst_host)); err != .None {
		testing.expectf(t, false, "upload MTP LoRA destination: %s", vk.vk_error_string(err))
		return false
	}
	command, cmd_err := vk.cmd_begin(ctx)
	if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
		return false
	}
	if !testing.expect_value(
		t,
		qwen4_vk_lora_apply_mtp(
			rt, &command, target, &src_buf, src_offset_bytes, src_stride,
			&dst_buf, dst_offset_bytes, dst_stride, tokens,
		),
		vk.Vk_Error.None,
	) {
		vk.cmd_cancel(&command)
		return false
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "submit MTP LoRA apply: %s", vk.vk_error_string(err))
		return false
	}
	got := make([]f32, len(dst_host))
	defer delete(got)
	if err := vk.download_bytes(ctx, &dst_buf, slice.to_bytes(got)); err != .None {
		testing.expectf(t, false, "download MTP LoRA result: %s", vk.vk_error_string(err))
		return false
	}
	want := make([]f32, len(dst_host))
	defer delete(want)
	copy(want, dst_host)
	dense_src := make([]f32, tokens*cols)
	defer delete(dense_src)
	dense_dst := make([]f32, tokens*rows)
	defer delete(dense_dst)
	src_base := int(src_offset_bytes/size_of(f32))
	dst_base := int(dst_offset_bytes/size_of(f32))
	for token in 0 ..< tokens {
		copy(dense_src[token*cols:][:cols], src_host[src_base+token*src_stride:][:cols])
		copy(dense_dst[token*rows:][:rows], want[dst_base+token*dst_stride:][:rows])
	}
	name := fmt.tprintf("blk.%d.%s", cfg.trunk_block_count, qwen4_mtp_lora_target_suffix(target))
	pair, found := adapter.pairs[name]
	if !testing.expectf(t, found, "MTP pair %s missing", name) {
		return false
	}
	lora_apply_pair(adapter, pair, dense_dst, dense_src, tokens)
	worst: f32
	for token in 0 ..< tokens {
		for row in 0 ..< rows {
			worst = max(worst, math.abs(
				got[dst_base+token*dst_stride+row]-dense_dst[token*rows+row],
			))
		}
	}
	testing.expectf(t, worst < 1.0e-4, "MTP target %s parity max error %g", name, worst)
	return true
}

@(private)
qwen4_mtp_vk_lora_test_output_shortlist_parity :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	adapter: ^LoRA_Adapter,
	output: Tensor_View,
) -> bool {
	tokens := 2
	indices := [3]u32{2, 0, 3}
	indices_count := len(indices)
	src_offset_bytes := u64(2)*size_of(f32)
	dst_offset_bytes := u64(1)*size_of(f32)
	src_stride := output.cols+1
	dst_stride := indices_count+2
	src_host := make([]f32, int(src_offset_bytes/size_of(f32))+tokens*src_stride)
	dst_host := make([]f32, int(dst_offset_bytes/size_of(f32))+tokens*dst_stride)
	defer delete(src_host)
	defer delete(dst_host)
	for &value, index in src_host {
		value = f32(index%11-5)*0.09
	}
	for &value, index in dst_host {
		value = f32(index%7-3)*0.13
	}
	indices_host := make([]u32, len(indices))
	defer delete(indices_host)
	copy(indices_host[:], indices[:])
	indices_bytes := slice.to_bytes(indices_host)

	src_buf, src_err := vk.create_buffer(ctx, u64(len(src_host))*size_of(f32), .Device_Local)
	if !testing.expect_value(t, src_err, vk.Vk_Error.None) {
		return false
	}
	defer vk.destroy_buffer(ctx, &src_buf)
	dst_buf, dst_err := vk.create_buffer(ctx, u64(len(dst_host))*size_of(f32), .Device_Local)
	if !testing.expect_value(t, dst_err, vk.Vk_Error.None) {
		return false
	}
	defer vk.destroy_buffer(ctx, &dst_buf)
	idx_buf, idx_err := vk.create_buffer(ctx, u64(len(indices_bytes)), .Device_Local)
	if !testing.expect_value(t, idx_err, vk.Vk_Error.None) {
		return false
	}
	defer vk.destroy_buffer(ctx, &idx_buf)
	if err := vk.upload_bytes(ctx, &src_buf, slice.to_bytes(src_host)); err != .None {
		testing.expectf(t, false, "upload shortlist source: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(ctx, &dst_buf, slice.to_bytes(dst_host)); err != .None {
		testing.expectf(t, false, "upload shortlist destination: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(ctx, &idx_buf, indices_bytes); err != .None {
		testing.expectf(t, false, "upload shortlist indices: %s", vk.vk_error_string(err))
		return false
	}
	command, cmd_err := vk.cmd_begin(ctx)
	if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
		return false
	}
	if !testing.expect_value(
		t,
		qwen4_vk_lora_apply_output_indexed(
			rt, &command, &idx_buf, indices_count,
			&src_buf, src_offset_bytes, src_stride,
			&dst_buf, dst_offset_bytes, dst_stride, tokens,
		),
		vk.Vk_Error.None,
	) {
		vk.cmd_cancel(&command)
		return false
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "submit shortlist output LoRA: %s", vk.vk_error_string(err))
		return false
	}
	got := make([]f32, len(dst_host))
	defer delete(got)
	if err := vk.download_bytes(ctx, &dst_buf, slice.to_bytes(got)); err != .None {
		testing.expectf(t, false, "download shortlist output result: %s", vk.vk_error_string(err))
		return false
	}
	dense_src := make([]f32, tokens*output.cols)
	defer delete(dense_src)
	delta := make([]f32, tokens*output.rows)
	defer delete(delta)
	src_base := int(src_offset_bytes/size_of(f32))
	dst_base := int(dst_offset_bytes/size_of(f32))
	for token in 0 ..< tokens {
		copy(dense_src[token*output.cols:][:output.cols], src_host[src_base+token*src_stride:][:output.cols])
	}
	pair, found := adapter.pairs["output.weight"]
	if !testing.expect(t, found) {
		return false
	}
	lora_apply_pair(adapter, pair, delta, dense_src, tokens)
	expected := make([]f32, len(dst_host))
	defer delete(expected)
	copy(expected, dst_host)
	for token in 0 ..< tokens {
		for slot in 0 ..< indices_count {
			row := int(indices[slot])
			expected[dst_base+token*dst_stride+slot] += delta[token*output.rows+row]
		}
	}
	worst: f32
	for value, index in got {
		worst = max(worst, math.abs(value-expected[index]))
	}
	testing.expectf(t, worst < 1.0e-4, "shortlist output LoRA parity max error %g", worst)

	// Out-of-range slot counts and undersized index storage fail before submit.
	if !testing.expect_value(
		t,
		qwen4_vk_lora_apply_output_indexed(
			rt, &command, &idx_buf, output.rows+1,
			&src_buf, src_offset_bytes, src_stride,
			&dst_buf, dst_offset_bytes, dst_stride, tokens,
		),
		vk.Vk_Error.Invalid_Buffer_Size,
	) {
		return false
	}
	small_idx, small_err := vk.create_buffer(ctx, u64((indices_count-1)*size_of(u32)), .Device_Local)
	if !testing.expect_value(t, small_err, vk.Vk_Error.None) {
		return false
	}
	defer vk.destroy_buffer(ctx, &small_idx)
	if !testing.expect_value(
		t,
		qwen4_vk_lora_apply_output_indexed(
			rt, &command, &small_idx, indices_count,
			&src_buf, src_offset_bytes, src_stride,
			&dst_buf, dst_offset_bytes, dst_stride, tokens,
		),
		vk.Vk_Error.Invalid_Buffer_Size,
	) {
		return false
	}
	vk.cmd_cancel(&command)
	return true
}

@(private)
qwen4_mtp_vk_lora_test_output_full_parity :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	adapter: ^LoRA_Adapter,
	view: Tensor_View,
) -> bool {
	tokens := 3
	src_offset_bytes := u64(4)*size_of(f32)
	dst_offset_bytes := u64(3)*size_of(f32)
	src_stride := view.cols+2
	dst_stride := view.rows+1
	src_host := make([]f32, int(src_offset_bytes/size_of(f32))+tokens*src_stride)
	dst_host := make([]f32, int(dst_offset_bytes/size_of(f32))+tokens*dst_stride)
	defer delete(src_host)
	defer delete(dst_host)
	for &value, index in src_host {
		value = f32(index%9-4)*0.11
	}
	for &value, index in dst_host {
		value = f32(index%5-2)*0.07
	}
	src_buf, src_err := vk.create_buffer(ctx, u64(len(src_host))*size_of(f32), .Device_Local)
	if !testing.expect_value(t, src_err, vk.Vk_Error.None) {
		return false
	}
	defer vk.destroy_buffer(ctx, &src_buf)
	dst_buf, dst_err := vk.create_buffer(ctx, u64(len(dst_host))*size_of(f32), .Device_Local)
	if !testing.expect_value(t, dst_err, vk.Vk_Error.None) {
		return false
	}
	defer vk.destroy_buffer(ctx, &dst_buf)
	if err := vk.upload_bytes(ctx, &src_buf, slice.to_bytes(src_host)); err != .None {
		testing.expectf(t, false, "upload output source: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(ctx, &dst_buf, slice.to_bytes(dst_host)); err != .None {
		testing.expectf(t, false, "upload output destination: %s", vk.vk_error_string(err))
		return false
	}
	command, cmd_err := vk.cmd_begin(ctx)
	if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
		return false
	}
	if !testing.expect_value(
		t,
		qwen4_vk_lora_apply_output(
			rt, &command, &src_buf, src_offset_bytes, src_stride,
			&dst_buf, dst_offset_bytes, dst_stride, tokens,
		),
		vk.Vk_Error.None,
	) {
		vk.cmd_cancel(&command)
		return false
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "submit output LoRA: %s", vk.vk_error_string(err))
		return false
	}
	got := make([]f32, len(dst_host))
	defer delete(got)
	if err := vk.download_bytes(ctx, &dst_buf, slice.to_bytes(got)); err != .None {
		testing.expectf(t, false, "download output result: %s", vk.vk_error_string(err))
		return false
	}
	want := make([]f32, len(dst_host))
	defer delete(want)
	copy(want, dst_host)
	dense_src := make([]f32, tokens*view.cols)
	defer delete(dense_src)
	dense_dst := make([]f32, tokens*view.rows)
	defer delete(dense_dst)
	src_base := int(src_offset_bytes/size_of(f32))
	dst_base := int(dst_offset_bytes/size_of(f32))
	for token in 0 ..< tokens {
		copy(dense_src[token*view.cols:][:view.cols], src_host[src_base+token*src_stride:][:view.cols])
		copy(dense_dst[token*view.rows:][:view.rows], want[dst_base+token*dst_stride:][:view.rows])
	}
	lora_apply_pair(adapter, adapter.pairs["output.weight"], dense_dst, dense_src, tokens)
	worst: f32
	for token in 0 ..< tokens {
		for row in 0 ..< view.rows {
			worst = max(worst, math.abs(
				got[dst_base+token*dst_stride+row]-dense_dst[token*view.rows+row],
			))
		}
	}
	testing.expectf(t, worst < 1.0e-4, "full output LoRA parity max error %g", worst)
	return true
}

@(test)
test_qwen4_vk_lora_mtp_runtime_parity_and_rollback :: proc(t: ^testing.T) {
	tiny: Qwen4_LoRA_Test_Tiny_Weights
	qwen4_mtp_vk_lora_test_ready_tiny(&tiny)
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 MTP LoRA runtime test: %s", vk.vk_error_string(err))
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping Qwen4 MTP LoRA runtime test: device has no push descriptors")
		return
	}

	adapter_a: LoRA_Adapter
	adapter_a.user_scale = 1
	defer qwen4_lora_test_adapter_destroy(&adapter_a)
	formats := [3]tensor.DType{.F32, .F16, .BF16}
	cfg := &tiny.weights.cfg
	for target, index in ([3]Qwen4_Mtp_LoRA_Target{.Eh_Proj, .Hc_Head_Down, .Hc_Head_Up}) {
		rows, cols, geometry_ok := qwen4_mtp_lora_target_geometry(cfg, target)
		if !testing.expect(t, geometry_ok) {
			return
		}
		name := fmt.tprintf("blk.%d.%s", cfg.trunk_block_count, qwen4_mtp_lora_target_suffix(target))
		if !testing.expect(t, qwen4_lora_test_add_pair(
			&adapter_a, name, 2, rows, cols, 0.75,
			formats[index%3], formats[(index+1)%3], f32(index),
		)) {
			return
		}
	}
	if !testing.expect(t, qwen4_lora_test_add_pair(
		&adapter_a, "output.weight", 2,
		tiny.weights.output.rows, tiny.weights.output.cols, 0.75, .BF16, .F16, 7,
	)) {
		return
	}

	rt: Qwen4_Vk_LoRA_Runtime
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt, &tiny.weights, &adapter_a, 8, context.allocator,
	); failure != "" {
		testing.expectf(t, false, "MTP runtime set: %s", failure)
		delete(failure, context.allocator)
		return
	}
	defer qwen4_vk_lora_runtime_destroy(&rt)
	testing.expect(t, qwen4_vk_lora_active(&rt))
	testing.expect(t, qwen4_vk_lora_mtp_target_active(&rt, .Eh_Proj))
	testing.expect(t, qwen4_vk_lora_mtp_target_active(&rt, .Hc_Head_Down))
	testing.expect(t, qwen4_vk_lora_mtp_target_active(&rt, .Hc_Head_Up))
	testing.expect(t, qwen4_vk_lora_output_active(&rt))
	testing.expect(t, qwen4_vk_lora_trunk_active(&rt))
	testing.expect_value(t, rt.generation, u64(1))
	for index in 0 ..< 3 {
		testing.expect(t, rt.pipeline_b[index].pipeline != 0)
		testing.expect(t, rt.pipeline_b_indexed[index].pipeline != 0)
	}

	for target in ([3]Qwen4_Mtp_LoRA_Target{.Eh_Proj, .Hc_Head_Down, .Hc_Head_Up}) {
		if !qwen4_mtp_vk_lora_test_apply_mtp_parity(t, &ctx, &rt, &adapter_a, cfg, target) {
			return
		}
	}
	if !qwen4_mtp_vk_lora_test_output_shortlist_parity(t, &ctx, &rt, &adapter_a, tiny.weights.output) {
		return
	}
	if !qwen4_mtp_vk_lora_test_output_full_parity(
		t, &ctx, &rt, &adapter_a, tiny.weights.output,
	) {
		return
	}

	// Output-only adapters do not activate MTP targets and do affect the trunk.
	output_only: LoRA_Adapter
	output_only.user_scale = 1
	defer qwen4_lora_test_adapter_destroy(&output_only)
	if !testing.expect(t, qwen4_lora_test_add_pair(
		&output_only, "output.weight", 2,
		tiny.weights.output.rows, tiny.weights.output.cols, 0.5, .F32, .F32, 0,
	)) {
		return
	}
	rt_output: Qwen4_Vk_LoRA_Runtime
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt_output, &tiny.weights, &output_only, 8, context.allocator,
	); failure != "" {
		delete(failure, context.allocator)
		testing.expect(t, false, "output-only runtime set must succeed")
		return
	} else {
		defer qwen4_vk_lora_runtime_destroy(&rt_output)
		testing.expect(t, !rt_output.mtp.active)
		testing.expect(t, qwen4_vk_lora_output_active(&rt_output))
		testing.expect(t, qwen4_vk_lora_trunk_active(&rt_output))
	}

	// Failed swaps leave the runtime, generation, pipelines and pending queue
	// untouched.
	snapshot := rt
	pending: vk.Command_Resources
	pending_cmd, pending_begin_err := vk.cmd_begin_reuse(&ctx, &pending)
	if !testing.expect_value(t, pending_begin_err, vk.Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, vk.cmd_end_and_submit_reuse(&ctx, &pending_cmd, &pending), vk.Vk_Error.None) {
		return
	}
	testing.expect(t, pending.in_flight)
	pending_reuse := pending.reuse_count
	pipelines_created := ctx.pipelines_created
	defer {
		_ = vk.cmd_wait_reuse(&ctx, &pending)
		_ = vk.destroy_command_resources(&ctx, &pending)
	}
	bad_cases := [3]struct {
		name: string,
		rank: int,
		rows: int,
		cols: int,
	}{
		{"blk.2.nextn.hnorm.weight", 2, 2, 2},
		{"blk.2.ssm_conv1d.weight", 2, 2, 2},
		{"blk.2.nextn.eh_proj.weight", 2, cfg.embedding_length, 2*cfg.embedding_length+1},
	}
	for test_case in bad_cases {
		bad: LoRA_Adapter
		bad.user_scale = 1
		if !testing.expect(t, qwen4_lora_test_add_pair(
			&bad, test_case.name, test_case.rank, test_case.rows, test_case.cols,
			0.5, .F32, .F32, 0,
		)) {
			qwen4_lora_test_adapter_destroy(&bad)
			return
		}
		failure := qwen4_vk_lora_runtime_set(&ctx, &rt, &tiny.weights, &bad, 8, context.allocator)
		testing.expectf(t, failure != "", "bad MTP swap %s must fail", test_case.name)
		if failure != "" {
			delete(failure, context.allocator)
		}
		qwen4_lora_test_adapter_destroy(&bad)
		testing.expect_value(t, rt.storage.handle, snapshot.storage.handle)
		testing.expect_value(t, rt.tmp.handle, snapshot.tmp.handle)
		testing.expect_value(t, rt.pair_count, snapshot.pair_count)
		testing.expect_value(t, rt.generation, snapshot.generation)
		testing.expect_value(t, rt.pipelines_loaded, snapshot.pipelines_loaded)
		testing.expect_value(t, rt.mtp.active, snapshot.mtp.active)
		for index in 0 ..< QWEN4_MTP_LORA_TARGET_COUNT {
			testing.expect_value(t, rt.mtp.entries[index], snapshot.mtp.entries[index])
		}
		testing.expect_value(t, rt.output, snapshot.output)
		testing.expect(t, pending.in_flight)
		testing.expect_value(t, pending.reuse_count, pending_reuse)
		testing.expect_value(t, ctx.pipelines_created, pipelines_created)
	}
	// The preserved runtime still applies adapter A's delta after a failed swap.
	if !qwen4_mtp_vk_lora_test_apply_mtp_parity(t, &ctx, &rt, &adapter_a, cfg, .Eh_Proj) {
		return
	}

	// A valid swap updates storage and generation and drops the old MTP targets
	// when the new adapter only targets Eh_Proj.
	adapter_b: LoRA_Adapter
	adapter_b.user_scale = 1
	defer qwen4_lora_test_adapter_destroy(&adapter_b)
	eh_rows, eh_cols, eh_ok := qwen4_mtp_lora_target_geometry(cfg, .Eh_Proj)
	if !testing.expect(t, eh_ok) {
		return
	}
	if !testing.expect(t, qwen4_lora_test_add_pair(
		&adapter_b, "blk.2.nextn.eh_proj.weight", 3, eh_rows, eh_cols, 1.75, .BF16, .F16, 9,
	)) {
		return
	}
	old_generation := rt.generation
	old_storage := rt.storage.handle
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt, &tiny.weights, &adapter_b, 8, context.allocator,
	); failure != "" {
		testing.expectf(t, false, "valid MTP swap: %s", failure)
		delete(failure, context.allocator)
		return
	}
	testing.expect_value(t, rt.generation, old_generation+1)
	testing.expect(t, rt.storage.handle != old_storage)
	testing.expect(t, qwen4_vk_lora_mtp_target_active(&rt, .Eh_Proj))
	testing.expect(t, !qwen4_vk_lora_mtp_target_active(&rt, .Hc_Head_Down))
	testing.expect(t, !qwen4_vk_lora_mtp_target_active(&rt, .Hc_Head_Up))
	testing.expect(t, !qwen4_vk_lora_output_active(&rt))
	testing.expect(t, !qwen4_vk_lora_trunk_active(&rt))
	if !qwen4_mtp_vk_lora_test_apply_mtp_parity(t, &ctx, &rt, &adapter_b, cfg, .Eh_Proj) {
		return
	}

	// MTP KV cache identity follows the runtime pointer and generation.
	state: Qwen4_Mtp_Vk_State
	state.dims = Qwen4_Mtp_Vk_Dims{width = cfg.embedding_length, vocab = 4}
	state.shortlist_capacity = 8
	state.bufs.shortlist_ids.size = 32
	state.lora = &rt
	state.pos = 0
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&state))
	state.pos = 2
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&state))
	testing.expect(t, qwen4_mtp_vk_lora_eh_preflight(&state, 3))
	testing.expect(t, !qwen4_mtp_vk_lora_eh_preflight(&state, 9))
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&state))

	// Swap clears the old output target; cache identity changes until reset.
	generation_before := rt.generation
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt, &tiny.weights, &adapter_a, 8, context.allocator,
	); failure != "" {
		delete(failure, context.allocator)
		testing.expect(t, false, "swap back to MTP adapter A must succeed")
		return
	}
	testing.expect_value(t, rt.generation, generation_before+1)
	testing.expect(t, !qwen4_mtp_vk_lora_cache_begin(&state))
	testing.expect_value(t, state.pos, 2)
	qwen4_mtp_vk_reset(&state)
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&state))
	state.pos = 2
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&state))
	testing.expect(t, qwen4_mtp_vk_lora_head_preflight(&state, 0))
	testing.expect(t, qwen4_mtp_vk_lora_head_preflight(&state, 3))
	testing.expect(t, !qwen4_mtp_vk_lora_head_preflight(&state, 9))

	// Clearing the runtime invalidates a populated cache, but an empty cache
	// adopts the cleared generation.
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt, &tiny.weights, nil, 8, context.allocator,
	); failure != "" {
		delete(failure, context.allocator)
		testing.expect(t, false, "clearing MTP runtime must succeed")
		return
	}
	testing.expect(t, !qwen4_vk_lora_active(&rt))
	testing.expect(t, !rt.mtp.active)
	testing.expect_value(t, rt.generation, generation_before+2)
	testing.expect(t, !qwen4_mtp_vk_lora_cache_begin(&state))
	qwen4_mtp_vk_reset(&state)
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&state))

	// With no active adapter the MTP helpers are no-ops.
	testing.expect(t, qwen4_mtp_vk_lora_eh_preflight(&state, 8))
	testing.expect(t, qwen4_mtp_vk_lora_head_preflight(&state, 3))
	testing.expect_value(t, qwen4_vk_lora_apply_mtp(
		&rt, nil, .Eh_Proj, nil, 0, 0, nil, 0, 0, 1,
	), vk.Vk_Error.None)
	testing.expect_value(t, qwen4_vk_lora_apply_output(
		&rt, nil, nil, 0, 0, nil, 0, 0, 1,
	), vk.Vk_Error.None)
}

@(private)
Qwen4_Mtp_Vk_LoRA_Test_Fixture :: struct {
	tmp_dir:        string,
	data:           []u8,
	mapped:         []u8,
	cfg:            Qwen4_Config,
	ratios:         [3]i32,
	expert_infos:   [3]gguf.Tensor,
	block:          Qwen4_Block_Weights,
	output:         Tensor_View,
	token_embd:     Tensor_View,
	weights:        Qwen4_Mtp_Weights,
	trunk_blocks:   []Qwen4_Block_Weights,
	runtime_weights: Qwen4_Weights,
}

@(private)
qwen4_mtp_vk_lora_test_view :: proc(
	data: []u8,
	offset: ^int,
	rows, cols: int,
	scale, bias: f32,
	seed: int,
	fill := true,
) -> Tensor_View {
	offset^ = (offset^ + 15) & ~int(15)
	bytes := rows*cols*size_of(f32)
	start := offset^
	offset^ += bytes
	if data == nil {
		return Tensor_View{rows = rows, cols = cols, dtype = .F32}
	}
	raw := data[start:start+bytes]
	if fill {
		values := (cast([^]f32)raw_data(raw))[:rows*cols]
		for &value, index in values {
			value = bias + f32((index*37 + seed*11)%101 - 50)*scale
		}
	}
	return Tensor_View{data = raw, dtype = .F32, rows = rows, cols = cols}
}

@(private)
qwen4_mtp_vk_lora_test_build_block :: proc(
	data: []u8,
	offset: ^int,
	infos: ^[3]gguf.Tensor,
	cfg: ^Qwen4_Config,
	fill := true,
) -> (
	block: Qwen4_Block_Weights,
	output, token_embd: Tensor_View,
) {
	width := cfg.embedding_length
	streams := cfg.hc_count
	hidden := streams*width
	low_rank := cfg.hc_low_rank
	head_dim := cfg.key_length
	kv_dim := cfg.head_count_kv*head_dim
	idx_dim := cfg.indexer_key_length
	idx_q_rows := cfg.indexer_head_count*idx_dim
	ff := cfg.expert_ff_len
	shared_ff := cfg.shared_ff_len
	experts := cfg.expert_count

	block.nextn_hnorm = qwen4_mtp_vk_lora_test_view(data, offset, 1, hidden, 0.01, 0.95, 1, fill)
	block.nextn_enorm = qwen4_mtp_vk_lora_test_view(data, offset, 1, width, 0.01, 0.95, 2, fill)
	block.nextn_eh_proj = qwen4_mtp_vk_lora_test_view(data, offset, width, 2*width, 8e-4, 0, 3, fill)
	block.hc_attn_norm = qwen4_mtp_vk_lora_test_view(data, offset, 1, hidden, 0.01, 0.95, 4, fill)
	block.hc_ffn_norm = qwen4_mtp_vk_lora_test_view(data, offset, 1, hidden, 0.01, 0.95, 5, fill)
	block.nextn_hc_head_norm = qwen4_mtp_vk_lora_test_view(data, offset, 1, hidden, 0.01, 0.95, 6, fill)
	block.attn_q_norm = qwen4_mtp_vk_lora_test_view(data, offset, 1, head_dim, 0.01, 0.95, 7, fill)
	block.attn_k_norm = qwen4_mtp_vk_lora_test_view(data, offset, 1, head_dim, 0.01, 0.95, 8, fill)
	block.indexer_q_norm = qwen4_mtp_vk_lora_test_view(data, offset, 1, idx_dim, 0.01, 0.95, 9, fill)
	block.indexer_k_norm = qwen4_mtp_vk_lora_test_view(data, offset, 1, idx_dim, 0.01, 0.95, 10, fill)

	block.hc_attn_down_inject = qwen4_mtp_vk_lora_test_view(data, offset, low_rank+streams, hidden, 8e-4, 0, 11, fill)
	block.hc_attn_up = qwen4_mtp_vk_lora_test_view(data, offset, hidden, low_rank, 8e-4, 0, 12, fill)
	block.hc_ffn_down_inject = qwen4_mtp_vk_lora_test_view(data, offset, low_rank+streams, hidden, 8e-4, 0, 13, fill)
	block.hc_ffn_up = qwen4_mtp_vk_lora_test_view(data, offset, hidden, low_rank, 8e-4, 0, 14, fill)
	block.nextn_hc_head_down = qwen4_mtp_vk_lora_test_view(data, offset, low_rank, hidden, 8e-4, 0, 15, fill)
	block.nextn_hc_head_up = qwen4_mtp_vk_lora_test_view(data, offset, hidden, low_rank, 8e-4, 0, 16, fill)

	block.attn_q = qwen4_mtp_vk_lora_test_view(
		data, offset, 2*cfg.head_count*head_dim, width, 8e-4, 0, 17, fill,
	)
	block.attn_k = qwen4_mtp_vk_lora_test_view(data, offset, kv_dim, width, 8e-4, 0, 18, fill)
	block.attn_v = qwen4_mtp_vk_lora_test_view(data, offset, kv_dim, width, 8e-4, 0, 19, fill)
	block.attn_output = qwen4_mtp_vk_lora_test_view(
		data, offset, width, cfg.head_count*head_dim, 8e-4, 0, 20, fill,
	)
	block.indexer_q_proj = qwen4_mtp_vk_lora_test_view(data, offset, idx_q_rows, width, 8e-4, 0, 21, fill)
	block.indexer_k_proj = qwen4_mtp_vk_lora_test_view(data, offset, idx_dim, width, 8e-4, 0, 22, fill)

	block.ffn_gate_inp = qwen4_mtp_vk_lora_test_view(data, offset, experts, width, 5e-3, 0, 23, fill)
	block.ffn_gate_inp_shexp = qwen4_mtp_vk_lora_test_view(data, offset, 1, width, 5e-3, 0, 24, fill)
	block.ffn_gate_shexp = qwen4_mtp_vk_lora_test_view(data, offset, shared_ff, width, 8e-4, 0, 25, fill)
	block.ffn_up_shexp = qwen4_mtp_vk_lora_test_view(data, offset, shared_ff, width, 8e-4, 0, 26, fill)
	block.ffn_down_shexp = qwen4_mtp_vk_lora_test_view(data, offset, width, shared_ff, 8e-4, 0, 27, fill)

	block.ffn_gate_exps = qwen4_mtp_vk_lora_test_view(data, offset, ff*experts, width, 8e-4, 0, 28, fill)
	block.ffn_up_exps = qwen4_mtp_vk_lora_test_view(data, offset, ff*experts, width, 8e-4, 0, 29, fill)
	block.ffn_down_exps = qwen4_mtp_vk_lora_test_view(data, offset, width*experts, ff, 8e-4, 0, 30, fill)
	output = qwen4_mtp_vk_lora_test_view(data, offset, cfg.vocab_size, width, 2e-3, 0, 31, fill)
	token_embd = qwen4_mtp_vk_lora_test_view(data, offset, cfg.vocab_size, width, 1e-2, 0, 32, fill)

	if infos != nil {
		for index in 0 ..< 3 {
			infos[index] = gguf.Tensor{}
			infos[index].type = .F32
			infos[index].n_dims = 3
		}
		infos[0].dims[0] = u64(width)
		infos[0].dims[1] = u64(ff)
		infos[0].dims[2] = u64(experts)
		infos[0].nbytes = u64(len(block.ffn_gate_exps.data))
		infos[1].dims[0] = u64(width)
		infos[1].dims[1] = u64(ff)
		infos[1].dims[2] = u64(experts)
		infos[1].nbytes = u64(len(block.ffn_up_exps.data))
		infos[2].dims[0] = u64(ff)
		infos[2].dims[1] = u64(width)
		infos[2].dims[2] = u64(experts)
		infos[2].nbytes = u64(len(block.ffn_down_exps.data))
		block.ffn_gate_exps.info = &infos[0]
		block.ffn_up_exps.info = &infos[1]
		block.ffn_down_exps.info = &infos[2]
	}
	return
}

@(private)
qwen4_mtp_vk_lora_test_fixture_init :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Mtp_Vk_LoRA_Test_Fixture,
) -> bool {
	fx.ratios = [3]i32{1, 4, 1}
	fx.cfg = Qwen4_Config{
		block_count           = 3,
		trunk_block_count     = 2,
		nextn_predict_layers  = 1,
		context_length        = 8,
		embedding_length      = 256,
		head_count            = 4,
		head_count_kv         = 2,
		key_length            = 256,
		value_length          = 256,
		rope_dim              = 64,
		rope_freq_base        = 1.0e4,
		rms_epsilon           = 1.0e-5,
		expert_count          = 4,
		expert_used_count     = 2,
		expert_ff_len         = 256,
		shared_ff_len         = 256,
		hc_count              = 4,
		hc_low_rank           = 32,
		indexer_head_count    = 2,
		indexer_key_length    = 128,
		indexer_top_k         = 4,
		vocab_size            = 32,
	}
	fx.cfg.compress_ratios = fx.ratios[:]
	used := 0
	qwen4_mtp_vk_lora_test_build_block(nil, &used, nil, &fx.cfg)
	used = (used + 63) & ~int(63)
	fx.data = make([]u8, used)
	offset := 0
	fx.block, fx.output, fx.token_embd = qwen4_mtp_vk_lora_test_build_block(
		fx.data, &offset, &fx.expert_infos, &fx.cfg,
	)

	dir, dir_err := os.make_directory_temp("", "ternshift-mtp-vk-lora-*", context.allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return false
	}
	fx.tmp_dir = dir
	path := fmt.aprintf("%s/weights.bin", fx.tmp_dir, allocator = context.allocator)
	defer delete(path, context.allocator)
	if err := os.write_entire_file(path, fx.data); err != nil {
		testing.expectf(t, false, "write synthetic MTP weights: %v", err)
		return false
	}
	file, open_err := os.open(path)
	if !testing.expectf(t, open_err == nil, "open synthetic MTP weights: %v", open_err) {
		return false
	}
	addr := posix.mmap(
		nil, c.size_t(len(fx.data)), {.READ}, {.PRIVATE}, posix.FD(os.fd(file)), 0,
	)
	_ = os.close(file)
	if !testing.expectf(
		t, addr != nil && addr != posix.MAP_FAILED, "mmap synthetic MTP weights",
	) {
		return false
	}
	fx.mapped = (cast([^]u8)addr)[:len(fx.data)]
	offset = 0
	fx.block, fx.output, fx.token_embd = qwen4_mtp_vk_lora_test_build_block(
		fx.mapped, &offset, &fx.expert_infos, &fx.cfg, false,
	)
	fx.weights = Qwen4_Mtp_Weights{cfg = fx.cfg, block = fx.block, output = fx.output}
	fx.trunk_blocks = make([]Qwen4_Block_Weights, fx.cfg.trunk_block_count)
	fx.runtime_weights = Qwen4_Weights{
		cfg    = fx.cfg,
		blocks = fx.trunk_blocks,
		output = fx.output,
	}
	return true
}

@(private)
qwen4_mtp_vk_lora_test_fixture_destroy :: proc(fx: ^Qwen4_Mtp_Vk_LoRA_Test_Fixture) {
	if len(fx.mapped) > 0 {
		posix.munmap(raw_data(fx.mapped), c.size_t(len(fx.mapped)))
	}
	delete(fx.data)
	delete(fx.trunk_blocks)
	if fx.tmp_dir != "" {
		os.remove_all(fx.tmp_dir)
		delete(fx.tmp_dir, context.allocator)
	}
	fx^ = {}
}

@(private)
qwen4_mtp_vk_lora_test_add_pairs :: proc(
	adapter: ^LoRA_Adapter,
	cfg: ^Qwen4_Config,
	output: Tensor_View,
	scale: f32,
	include_output: bool,
) -> bool {
	adapter.user_scale = 1
	formats := [3]tensor.DType{.F32, .F16, .BF16}
	for target, index in ([3]Qwen4_Mtp_LoRA_Target{.Eh_Proj, .Hc_Head_Down, .Hc_Head_Up}) {
		rows, cols, ok := qwen4_mtp_lora_target_geometry(cfg, target)
		if !ok {
			return false
		}
		name := fmt.tprintf("blk.%d.%s", cfg.trunk_block_count, qwen4_mtp_lora_target_suffix(target))
		if !qwen4_lora_test_add_pair(
			adapter, name, 2, rows, cols, scale,
			formats[index%3], formats[(index+1)%3], f32(index),
		) {
			return false
		}
	}
	if include_output {
		if !qwen4_lora_test_add_pair(
			adapter, "output.weight", 2, output.rows, output.cols, scale, .BF16, .F16, 7,
		) {
			return false
		}
	}
	return true
}

@(private)
qwen4_mtp_vk_lora_test_state_init :: proc(
	t: ^testing.T,
	state: ^Qwen4_Mtp_Vk_State,
	fx: ^Qwen4_Mtp_Vk_LoRA_Test_Fixture,
	ctx: ^vk.Compute_Context,
	pool: ^tensor.Thread_Pool,
	gpu: Qwen4_Mtp_Gpu_Options,
	max_seq := 8,
) -> bool {
	options := Qwen4_Mtp_Vk_Options{
		ctx = ctx,
		shortlist_capacity = 8,
		gpu = gpu,
	}
	err := qwen4_mtp_vk_init(state, &fx.weights, max_seq, pool, options)
	if !testing.expectf(
		t, err == .None, "synthetic MTP state init: %s (vk=%v)",
		qwen4_mtp_vk_error_string(err), state.vk_error,
	) {
		return false
	}
	return true
}

@(private)
qwen4_mtp_vk_lora_test_download_prefix :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	buffer: ^vk.Buffer,
	bytes: int,
) -> (out: []u8, ok: bool) {
	out = make([]u8, bytes)
	if err := vk.download_bytes(ctx, buffer, out); err != .None {
		testing.expectf(t, false, "download MTP buffer prefix: %s", vk.vk_error_string(err))
		delete(out)
		return nil, false
	}
	return out, true
}

@(test)
test_qwen4_vk_lora_mtp_draft_state_decode_prefill_verify :: proc(t: ^testing.T) {
	fx: Qwen4_Mtp_Vk_LoRA_Test_Fixture
	if !testing.expect(t, qwen4_mtp_vk_lora_test_fixture_init(t, &fx), "synthetic MTP fixture") {
		qwen4_mtp_vk_lora_test_fixture_destroy(&fx)
		return
	}
	defer qwen4_mtp_vk_lora_test_fixture_destroy(&fx)

	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping synthetic MTP Vulkan LoRA draft test: %s", vk.vk_error_string(err))
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping synthetic MTP Vulkan LoRA draft test: no push descriptors")
		return
	}
	pool: tensor.Thread_Pool
	if err := tensor.thread_pool_init(&pool, 1); err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	adapter: LoRA_Adapter
	defer qwen4_lora_test_adapter_destroy(&adapter)
	if !testing.expect(t, qwen4_mtp_vk_lora_test_add_pairs(
		&adapter, &fx.cfg, fx.output, 1.0, true,
	)) {
		return
	}
	rt: Qwen4_Vk_LoRA_Runtime
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt, &fx.runtime_weights, &adapter, 256, context.allocator,
	); failure != "" {
		testing.expectf(t, false, "synthetic MTP LoRA runtime set: %s", failure)
		delete(failure, context.allocator)
		return
	}
	defer qwen4_vk_lora_runtime_destroy(&rt)

	gpu_opts := Qwen4_Mtp_Gpu_Options{
		resident_experts = fx.cfg.expert_count,
		active_experts   = fx.cfg.expert_used_count,
	}
	base_state, adapted_state: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_lora_test_state_init(t, &base_state, &fx, &ctx, &pool, gpu_opts) {
		return
	}
	defer qwen4_mtp_vk_destroy(&base_state)
	if !qwen4_mtp_vk_lora_test_state_init(t, &adapted_state, &fx, &ctx, &pool, gpu_opts) {
		return
	}
	defer qwen4_mtp_vk_destroy(&adapted_state)
	adapted_state.lora = &rt
	testing.expect(t, !qwen4_mtp_hybrid(&base_state))
	testing.expect(t, base_state.kv_batch.ready)

	dims := base_state.dims
	hidden := make([]f32, dims.hidden)
	embedding := make([]f32, dims.width)
	defer delete(hidden)
	defer delete(embedding)
	for &value, index in hidden {
		value = f32((index*13)%29-14)*0.01 + 0.02
	}
	for &value, index in embedding {
		value = f32((index*7)%17-8)*0.015 - 0.01
	}
	base_logits := make([]f32, dims.vocab)
	adapter_logits := make([]f32, dims.vocab)
	base_h := make([]f32, dims.hidden)
	adapter_h := make([]f32, dims.hidden)
	defer delete(base_logits)
	defer delete(adapter_logits)
	defer delete(base_h)
	defer delete(adapter_h)
	base_res, base_err := qwen4_mtp_vk_step(
		&base_state, &pool, hidden, embedding,
		logits_out = base_logits, h_nextn_out = base_h,
	)
	if !testing.expectf(t, base_err == .None, "base MTP decode: %s", qwen4_mtp_vk_error_string(base_err)) {
		return
	}
	adapter_res, adapter_err := qwen4_mtp_vk_step(
		&adapted_state, &pool, hidden, embedding,
		logits_out = adapter_logits, h_nextn_out = adapter_h,
	)
	if !testing.expectf(
		t, adapter_err == .None, "adapted MTP decode: %s", qwen4_mtp_vk_error_string(adapter_err),
	) {
		return
	}
	testing.expect(t, qwen4_mtp_vk_lora_test_finite(base_logits))
	testing.expect(t, qwen4_mtp_vk_lora_test_finite(adapter_logits))
	testing.expect(t, qwen4_mtp_vk_lora_test_finite(adapter_h))
	testing.expect(t, base_res.draft_token >= 0 && base_res.draft_token < i32(dims.vocab))
	testing.expect(t, adapter_res.draft_token >= 0 && adapter_res.draft_token < i32(dims.vocab))
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(base_logits, adapter_logits) > 1.0e-4,
		"MTP LoRA must change decode logits",
	)
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(base_h, adapter_h) > 1.0e-4,
		"MTP LoRA must change the draft residual",
	)

	// Shortlist head deltas gather exactly the selected vocabulary rows.
	qwen4_mtp_vk_reset(&adapted_state)
	shortlist := [6]u32{3, 7, 11, 19, 25, 30}
	short_logits := make([]f32, len(shortlist))
	short_h := make([]f32, dims.hidden)
	defer delete(short_logits)
	defer delete(short_h)
	short_res, short_err := qwen4_mtp_vk_step(
		&adapted_state, &pool, hidden, embedding,
		logits_out = short_logits, h_nextn_out = short_h, shortlist_ids = shortlist[:],
	)
	if !testing.expectf(t, short_err == .None, "shortlist MTP decode: %s", qwen4_mtp_vk_error_string(short_err)) {
		return
	}
	worst_short: f32
	best_slot := 0
	for value, slot in short_logits {
		worst_short = max(worst_short, math.abs(value-adapter_logits[shortlist[slot]]))
		if value > short_logits[best_slot] {
			best_slot = slot
		}
	}
	testing.expectf(t, worst_short < 1.0e-4, "shortlist output LoRA parity max error %g", worst_short)
	testing.expect_value(t, short_res.draft_token, i32(shortlist[best_slot]))
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(short_h, adapter_h) < 1.0e-4,
		"shortlist residual must match full head residual",
	)

	// Prefill writes the MTP KV/index caches through eh_proj LoRA. Compare the
	// batched and per-token paths and the host append path.
	prefill_tokens := [4]i32{5, 2, 9, 13}
	prefill_h := make([]f32, len(prefill_tokens)*dims.hidden)
	defer delete(prefill_h)
	for i in 0 ..< len(prefill_tokens) {
		for c in 0 ..< dims.hidden {
			prefill_h[i*dims.hidden+c] = f32(((i*31+c*7)%37)-18)*0.013 + 0.01
		}
	}
	h_buf, h_err := vk.create_buffer(&ctx, u64(len(prefill_h))*size_of(f32), .Device_Local)
	if !testing.expect_value(t, h_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &h_buf)
	if err := vk.upload_bytes(&ctx, &h_buf, slice.to_bytes(prefill_h)); err != .None {
		testing.expectf(t, false, "upload prefill hidden rows: %s", vk.vk_error_string(err))
		return
	}

	qwen4_mtp_vk_reset(&base_state)
	qwen4_mtp_vk_reset(&adapted_state)
	if !testing.expect_value(
		t,
		qwen4_mtp_vk_prefill_kv_gpu(&base_state, &h_buf, 0, prefill_tokens[:], fx.token_embd, 0),
		Qwen4_Mtp_Vk_Error.None,
	) {
		return
	}
	if !testing.expect_value(
		t,
		qwen4_mtp_vk_prefill_kv_gpu(&adapted_state, &h_buf, 0, prefill_tokens[:], fx.token_embd, 0),
		Qwen4_Mtp_Vk_Error.None,
	) {
		return
	}
	testing.expect_value(t, base_state.pos, len(prefill_tokens))
	testing.expect_value(t, adapted_state.pos, len(prefill_tokens))
	k_bytes := len(prefill_tokens)*dims.kv_dim*size_of(f32)
	v_bytes := k_bytes
	idx_bytes := len(prefill_tokens)*dims.idx_dim*size_of(f32)
	base_k, base_k_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &base_state.bufs.k_cache, k_bytes)
	if !base_k_ok {
		return
	}
	defer delete(base_k)
	adapted_k, adapted_k_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &adapted_state.bufs.k_cache, k_bytes)
	if !adapted_k_ok {
		return
	}
	defer delete(adapted_k)
	base_v, base_v_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &base_state.bufs.v_cache, v_bytes)
	if !base_v_ok {
		return
	}
	defer delete(base_v)
	adapted_v, adapted_v_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &adapted_state.bufs.v_cache, v_bytes)
	if !adapted_v_ok {
		return
	}
	defer delete(adapted_v)
	base_idx, base_idx_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &base_state.bufs.index_keys, idx_bytes)
	if !base_idx_ok {
		return
	}
	defer delete(base_idx)
	adapted_idx, adapted_idx_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &adapted_state.bufs.index_keys, idx_bytes)
	if !adapted_idx_ok {
		return
	}
	defer delete(adapted_idx)
	base_k_f32 := slice.reinterpret([]f32, base_k)
	adapted_k_f32 := slice.reinterpret([]f32, adapted_k)
	base_v_f32 := slice.reinterpret([]f32, base_v)
	adapted_v_f32 := slice.reinterpret([]f32, adapted_v)
	base_idx_f32 := slice.reinterpret([]f32, base_idx)
	adapted_idx_f32 := slice.reinterpret([]f32, adapted_idx)
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(base_k_f32, adapted_k_f32) > 1.0e-4,
		"MTP prefill key cache must reflect eh_proj LoRA",
	)
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(base_v_f32, adapted_v_f32) > 1.0e-4,
		"MTP prefill value cache must reflect eh_proj LoRA",
	)
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(base_idx_f32, adapted_idx_f32) > 1.0e-4,
		"MTP prefill indexer key cache must reflect eh_proj LoRA",
	)

	qwen4_mtp_vk_reset(&adapted_state)
	adapted_state.kv_batch_disabled = true
	if !testing.expect_value(
		t,
		qwen4_mtp_vk_prefill_kv_gpu(&adapted_state, &h_buf, 0, prefill_tokens[:], fx.token_embd, 0),
		Qwen4_Mtp_Vk_Error.None,
	) {
		return
	}
	adapted_state.kv_batch_disabled = false
	token_k, token_k_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &adapted_state.bufs.k_cache, k_bytes)
	if !token_k_ok {
		return
	}
	defer delete(token_k)
	token_idx, token_idx_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &adapted_state.bufs.index_keys, idx_bytes)
	if !token_idx_ok {
		return
	}
	defer delete(token_idx)
	testing.expectf(
		t,
		qwen4_mtp_vk_lora_test_max_diff(
			slice.reinterpret([]f32, token_k), adapted_k_f32,
		) < 1.0e-2,
		"batched and per-token MTP prefill must agree",
	)
	testing.expectf(
		t,
		qwen4_mtp_vk_lora_test_max_diff(
			slice.reinterpret([]f32, token_idx), adapted_idx_f32,
		) < 1.0e-2,
		"batched and per-token MTP indexer keys must agree",
	)

	qwen4_mtp_vk_reset(&adapted_state)
	if !testing.expect_value(
		t,
		qwen4_mtp_vk_append_kv_host(&adapted_state, prefill_h, prefill_tokens[:], fx.token_embd, 0),
		Qwen4_Mtp_Vk_Error.None,
	) {
		return
	}
	testing.expect_value(t, adapted_state.pos, len(prefill_tokens))
	append_k, append_k_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &adapted_state.bufs.k_cache, k_bytes)
	if !append_k_ok {
		return
	}
	defer delete(append_k)
	testing.expectf(
		t,
		qwen4_mtp_vk_lora_test_max_diff(
			slice.reinterpret([]f32, append_k), slice.reinterpret([]f32, token_k),
		) < 1.0e-4,
		"host append and per-token prefill must agree",
	)

	// A populated cache rejects an adapter generation change until reset.
	adapter_b: LoRA_Adapter
	defer qwen4_lora_test_adapter_destroy(&adapter_b)
	if !testing.expect(t, qwen4_mtp_vk_lora_test_add_pairs(
		&adapter_b, &fx.cfg, fx.output, 0.5, true,
	)) {
		return
	}
	old_generation := rt.generation
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt, &fx.runtime_weights, &adapter_b, 256, context.allocator,
	); failure != "" {
		delete(failure, context.allocator)
		testing.expect(t, false, "swap synthetic MTP runtime")
		return
	}
	testing.expect_value(t, rt.generation, old_generation+1)
	pos_before := adapted_state.pos
	fences_before := adapted_state.profile.fences
	testing.expect_value(
		t,
		qwen4_mtp_vk_prefill_kv_gpu(
			&adapted_state, &h_buf, 0, prefill_tokens[:1], fx.token_embd, pos_before,
		),
		Qwen4_Mtp_Vk_Error.Invalid_Argument,
	)
	testing.expect_value(t, adapted_state.pos, pos_before)
	testing.expect_value(t, adapted_state.profile.fences, fences_before)
	testing.expect_value(
		t,
		qwen4_mtp_vk_append_kv_host(
			&adapted_state, prefill_h, prefill_tokens[:1], fx.token_embd, pos_before,
		),
		Qwen4_Mtp_Vk_Error.Invalid_Argument,
	)
	testing.expect_value(t, adapted_state.pos, pos_before)
	_, run_rejected := qwen4_mtp_vk_step(
		&adapted_state, &pool, hidden, embedding, logits_out = base_logits,
	)
	testing.expect_value(t, run_rejected, Qwen4_Mtp_Vk_Error.Invalid_Argument)
	testing.expect_value(t, adapted_state.pos, pos_before)
	testing.expect_value(t, adapted_state.profile.fences, fences_before)

	qwen4_mtp_vk_reset(&adapted_state)
	if !testing.expect_value(
		t,
		qwen4_mtp_vk_prefill_kv_gpu(&adapted_state, &h_buf, 0, prefill_tokens[:], fx.token_embd, 0),
		Qwen4_Mtp_Vk_Error.None,
	) {
		return
	}
	adapter_b_k, adapter_b_k_ok := qwen4_mtp_vk_lora_test_download_prefix(t, &ctx, &adapted_state.bufs.k_cache, k_bytes)
	if !adapter_b_k_ok {
		return
	}
	defer delete(adapter_b_k)
	testing.expectf(
		t,
		qwen4_mtp_vk_lora_test_max_diff(
			slice.reinterpret([]f32, adapter_b_k), adapted_k_f32,
		) > 1.0e-4,
		"adapter B prefill cache must differ from adapter A",
	)

	// Clearing the adapter invalidates the populated cache, then reset restores
	// the exact base output.
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt, &fx.runtime_weights, nil, 256, context.allocator,
	); failure != "" {
		delete(failure, context.allocator)
		testing.expect(t, false, "clear synthetic MTP runtime")
		return
	}
	_, cleared_rejected := qwen4_mtp_vk_step(
		&adapted_state, &pool, hidden, embedding, logits_out = base_logits,
	)
	testing.expect_value(t, cleared_rejected, Qwen4_Mtp_Vk_Error.Invalid_Argument)
	qwen4_mtp_vk_reset(&adapted_state)
	cleared_logits := make([]f32, dims.vocab)
	defer delete(cleared_logits)
	_, cleared_err := qwen4_mtp_vk_step(
		&adapted_state, &pool, hidden, embedding, logits_out = cleared_logits,
	)
	if !testing.expect_value(t, cleared_err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	qwen4_mtp_vk_reset(&base_state)
	base_again := make([]f32, dims.vocab)
	defer delete(base_again)
	_, base_again_err := qwen4_mtp_vk_step(
		&base_state, &pool, hidden, embedding, logits_out = base_again,
	)
	if !testing.expect_value(t, base_again_err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(base_again, base_logits) < 1.0e-5,
		"base MTP decode must be repeatable after reset",
	)
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(cleared_logits, base_again) < 1.0e-5,
		"cleared MTP adapter must reproduce the base logits",
	)

	// Reattaching adapter A reproduces the earlier adapted logits, and the
	// hybrid resident bank path uses the same MTP head LoRA.
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt, &fx.runtime_weights, &adapter, 256, context.allocator,
	); failure != "" {
		delete(failure, context.allocator)
		testing.expect(t, false, "reattach synthetic MTP adapter A")
		return
	}
	qwen4_mtp_vk_reset(&adapted_state)
	repeat_logits := make([]f32, dims.vocab)
	defer delete(repeat_logits)
	_, repeat_err := qwen4_mtp_vk_step(
		&adapted_state, &pool, hidden, embedding, logits_out = repeat_logits,
	)
	if !testing.expect_value(t, repeat_err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(repeat_logits, adapter_logits) < 1.0e-5,
		"reattached adapter A must reproduce its earlier decode logits",
	)

	hybrid_gpu := Qwen4_Mtp_Gpu_Options{resident_experts = 2, active_experts = 2}
	hybrid_state: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_lora_test_state_init(t, &hybrid_state, &fx, &ctx, &pool, hybrid_gpu) {
		return
	}
	defer qwen4_mtp_vk_destroy(&hybrid_state)
	testing.expect(t, qwen4_mtp_hybrid(&hybrid_state))
	hybrid_state.lora = &rt
	hybrid_logits := make([]f32, dims.vocab)
	defer delete(hybrid_logits)
	_, hybrid_err := qwen4_mtp_vk_step(
		&hybrid_state, &pool, hidden, embedding, logits_out = hybrid_logits,
	)
	if !testing.expectf(
		t, hybrid_err == .None, "hybrid MTP decode: %s", qwen4_mtp_vk_error_string(hybrid_err),
	) {
		return
	}
	testing.expect(t, qwen4_mtp_vk_lora_test_finite(hybrid_logits))
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(hybrid_logits, base_logits) > 1.0e-4,
		"hybrid MTP decode must reflect LoRA",
	)
	qwen4_mtp_vk_reset(&hybrid_state)
	hybrid_state.lora = nil
	hybrid_base := make([]f32, dims.vocab)
	defer delete(hybrid_base)
	_, hybrid_base_err := qwen4_mtp_vk_step(
		&hybrid_state, &pool, hidden, embedding, logits_out = hybrid_base,
	)
	if !testing.expect_value(t, hybrid_base_err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	testing.expectf(
		t, qwen4_mtp_vk_lora_test_max_diff(hybrid_logits, hybrid_base) > 1.0e-4,
		"hybrid MTP decode must change when the adapter is attached",
	)
	hybrid_state.lora = &rt

	// Catch-up + draft + rewind exercises the verify catch-up hook and reuses
	// the same cache identity.
	qwen4_mtp_vk_reset(&adapted_state)
	catchup_tokens := [2]i32{4, 8}
	catchup_logits := make([]f32, dims.vocab)
	catchup_residual := make([]f32, dims.hidden)
	defer delete(catchup_logits)
	defer delete(catchup_residual)
	_, catchup_err := qwen4_mtp_vk_run_step(
		&adapted_state, &pool, hidden, embedding, nil,
		catchup_logits, catchup_residual, catchup_h = prefill_h[:2*dims.hidden],
		catchup_tokens = catchup_tokens[:], token_embd = fx.token_embd,
	)
	if !testing.expectf(
		t, catchup_err == .None, "catch-up MTP draft: %s", qwen4_mtp_vk_error_string(catchup_err),
	) {
		return
	}
	testing.expect_value(t, adapted_state.pos, 3)
	testing.expect(t, qwen4_mtp_vk_lora_test_finite(catchup_logits))
	testing.expect(t, qwen4_mtp_vk_rewind(&adapted_state, 1))
	testing.expect_value(t, adapted_state.pos, 1)
	testing.expect(t, qwen4_mtp_vk_lora_cache_begin(&adapted_state))
}

@(test)
test_qwen4_vk_lora_mtp_executor_graphs_and_rollback :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)

	// Declare a draft block over the existing two-block trunk fixture.
	cfg := &executor.weights.cfg
	cfg.block_count = 3
	cfg.nextn_predict_layers = 1
	graphs_decode_before := qwen4_vk_decode_graph_supported(&executor)
	graphs_verify_before := qwen4_vk_verify_graph_supported(&executor, 3)

	mtp_only: LoRA_Adapter
	if !testing.expect(t, qwen4_mtp_vk_lora_test_add_pairs(
		&mtp_only, cfg, executor.weights.output, 0.75, false,
	)) {
		qwen4_lora_test_adapter_destroy(&mtp_only)
		return
	}
	defer qwen4_lora_test_adapter_destroy(&mtp_only)
	if failure := qwen4_vk_hybrid_set_lora(&executor, &mtp_only, context.allocator); failure != "" {
		testing.expectf(t, false, "MTP-only executor adapter: %s", failure)
		delete(failure, context.allocator)
		return
	}
	testing.expect(t, !qwen4_vk_lora_trunk_active(&executor.lora))
	testing.expect(t, !qwen4_vk_lora_output_active(&executor.lora))
	for target in ([3]Qwen4_Mtp_LoRA_Target{.Eh_Proj, .Hc_Head_Down, .Hc_Head_Up}) {
		testing.expect(t, qwen4_vk_lora_mtp_target_active(&executor.lora, target))
	}
	testing.expect_value(t, qwen4_vk_decode_graph_supported(&executor), graphs_decode_before)
	testing.expect_value(t, qwen4_vk_verify_graph_supported(&executor, 3), graphs_verify_before)

	mtp_with_output: LoRA_Adapter
	if !testing.expect(t, qwen4_mtp_vk_lora_test_add_pairs(
		&mtp_with_output, cfg, executor.weights.output, 0.5, true,
	)) {
		qwen4_lora_test_adapter_destroy(&mtp_with_output)
		return
	}
	defer qwen4_lora_test_adapter_destroy(&mtp_with_output)
	if failure := qwen4_vk_hybrid_set_lora(&executor, &mtp_with_output, context.allocator); failure != "" {
		testing.expectf(t, false, "MTP+output executor adapter: %s", failure)
		delete(failure, context.allocator)
		return
	}
	testing.expect(t, qwen4_vk_lora_trunk_active(&executor.lora))
	testing.expect(t, qwen4_vk_lora_output_active(&executor.lora))
	testing.expect(t, !qwen4_vk_decode_graph_supported(&executor))
	testing.expect(t, !qwen4_vk_verify_graph_supported(&executor, 3))

	// Failed MTP swaps leave pending work, pipelines and the active runtime
	// untouched; the previous adapter remains active.
	pending := &executor.decode_submits[QWEN4_VK_HYBRID_COMBINE_SLOT]
	command, begin_err := vk.cmd_begin_reuse(&executor.ctx, pending)
	if !testing.expect_value(t, begin_err, vk.Vk_Error.None) {
		return
	}
	if !testing.expect_value(
		t, vk.cmd_end_and_submit_reuse(&executor.ctx, &command, pending), vk.Vk_Error.None,
	) {
		return
	}
	testing.expect(t, pending.in_flight)
	pending_reuse := pending.reuse_count
	pipelines_before := executor.ctx.pipelines_created
	gen_before := executor.lora.generation
	storage_before := executor.lora.storage.handle
	pairs_before := executor.lora.pair_count
	bad_names := [2]string{"blk.2.nextn.hnorm.weight", "blk.2.nextn.hc_head_down.weight"}
	for name, index in bad_names {
		bad: LoRA_Adapter
		bad.user_scale = 1
		rows, cols := 2, 2
		if index == 1 {
			rows = cfg.hc_low_rank
			cols = cfg.hc_count*cfg.embedding_length+1
		}
		if !testing.expect(t, qwen4_lora_test_add_pair(&bad, name, 2, rows, cols, 0.5, .F32, .F32, 0)) {
			qwen4_lora_test_adapter_destroy(&bad)
			return
		}
		failure := qwen4_vk_hybrid_set_lora(&executor, &bad, context.allocator)
		testing.expectf(t, failure != "", "bad MTP swap %s must fail", name)
		if failure != "" {
			delete(failure, context.allocator)
		}
		qwen4_lora_test_adapter_destroy(&bad)
		testing.expect(t, pending.in_flight)
		testing.expect_value(t, pending.reuse_count, pending_reuse)
		testing.expect_value(t, executor.ctx.pipelines_created, pipelines_before)
		testing.expect_value(t, executor.lora.generation, gen_before)
		testing.expect_value(t, executor.lora.storage.handle, storage_before)
		testing.expect_value(t, executor.lora.pair_count, pairs_before)
		testing.expect(t, qwen4_vk_lora_mtp_target_active(&executor.lora, .Eh_Proj))
		testing.expect(t, qwen4_vk_lora_trunk_active(&executor.lora))
	}

	if failure := qwen4_vk_hybrid_set_lora(&executor, &mtp_only, context.allocator); failure != "" {
		testing.expectf(t, false, "restore MTP-only adapter: %s", failure)
		delete(failure, context.allocator)
		return
	}
	testing.expect(t, !pending.in_flight)
	testing.expect(t, !qwen4_vk_lora_trunk_active(&executor.lora))
	if failure := qwen4_vk_hybrid_set_lora(&executor, nil, context.allocator); failure != "" {
		testing.expectf(t, false, "clear MTP adapter: %s", failure)
		delete(failure, context.allocator)
		return
	}
	testing.expect(t, !qwen4_vk_lora_active(&executor.lora))
}
