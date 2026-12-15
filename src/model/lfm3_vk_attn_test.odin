package model

// Device tests for the tiled Flash-Attention prefill kernel
// (`shaders/kernels/attn_gqa.bento`).
//
// Two layers of coverage:
//
//   - `test_lfm3_vk_attn_prefill_parity` runs the kernel against
//     `cpu.gqa_attention_prefill` on deterministic inputs and requires a
//     relative error below 1e-4 for full causal attention and for both sliding
//     windows, at sequence lengths that are not multiples of the query tile
//     (17, 64) and at the full prefill depth (512), with and without a
//     `start_pos` offset so chunked prefill is pinned to the same result as a
//     one-shot prefill.
//   - `test_lfm3_vk_attn_prefill_bench` times the eleven LFM3 attention layers
//     (five SWA layers with a 256-token window, six full layers) at T = 512 with
//     GPU timestamps and compares the total against the 6 ms budget.
//
// The kernel is a Wave64 kernel, so both tests skip cleanly when the GPU or the
// compiled shaders are missing.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

// LFM3_VK_ATTN_TARGET_MS is the prefill attention budget for the eleven
// attention layers of one T = 512 forward pass.
LFM3_VK_ATTN_TARGET_MS :: 6.0

// LFM3_VK_ATTN_LAYERS is the number of attention layers in the model; five of
// them (layers 4, 8, 12, 16, 20) are sliding-window layers.
LFM3_VK_ATTN_LAYERS :: 11

// LFM3_VK_ATTN_SWA_LAYERS is how many of those run with the sliding window.
LFM3_VK_ATTN_SWA_LAYERS :: 5

// Geometry shared by the benchmark and the wide parity cases.
ATTN_TEST_N_HEAD :: 16
ATTN_TEST_N_HEAD_KV :: 4
ATTN_TEST_HEAD_DIM :: 128

@(private)
Vk_Attn_Harness :: struct {
	ctx:      vk.Compute_Context,
	shader:   vk.Shader_Bytecode,
	pipeline: vk.Compute_Pipeline,
	q:        vk.Buffer,
	out:      vk.Buffer,
	k:        vk.Buffer,
	v:        vk.Buffer,
	gate:     vk.Buffer,
	set:      vulkan.DescriptorSet,
}

@(private)
vk_attn_harness_destroy :: proc(h: ^Vk_Attn_Harness) {
	if h.ctx.device == nil {
		return
	}
	vk.destroy_buffer(&h.ctx, &h.gate)
	vk.destroy_buffer(&h.ctx, &h.v)
	vk.destroy_buffer(&h.ctx, &h.k)
	vk.destroy_buffer(&h.ctx, &h.out)
	vk.destroy_buffer(&h.ctx, &h.q)
	vk.destroy_compute_pipeline(&h.ctx, &h.pipeline)
	vk.destroy_shader(&h.shader)
	vk.vk_destroy(&h.ctx)
}

@(private)
vk_attn_harness_begin :: proc(t: ^testing.T, h: ^Vk_Attn_Harness) -> bool {
	if err := vk.vk_init(&h.ctx); err != .None {
		fmt.printfln("skipping device test: %s", vk.vk_error_string(err))
		return false
	}
	shader, shader_err := vk.load_shader("attn_gqa_prefill_typed.spv", ctx = &h.ctx)
	if shader_err != .None {
		fmt.printfln(
			"skipping device test: %s; run `mise run shaders` first",
			vk.vk_error_string(shader_err),
		)
		vk.vk_destroy(&h.ctx)
		return false
	}
	h.shader = shader
	pipeline, pipeline_err := vk.create_compute_pipeline(
		&h.ctx,
		h.shader,
		5,
		size_of(Lfm3_Vk_Attn_Params),
	)
	if pipeline_err != .None {
		testing.expectf(
			t,
			false,
			"attn_gqa_prefill_typed.spv: %s",
			vk.vk_error_string(pipeline_err),
		)
		vk_attn_harness_destroy(h)
		return false
	}
	h.pipeline = pipeline
	return true
}

// vk_attn_test_fill writes a deterministic sequence of values in [-1, 1] so runs
// are reproducible without a random source.
@(private)
vk_attn_test_fill :: proc(values: []f32, seed: u32) {
	state := seed | 1
	for &value in values {
		state = state * 1664525 + 1013904223
		value = f32(state >> 8 & 0xffff) / 32768.0 - 1.0
	}
}

// vk_attn_test_upload allocates the five storage buffers, uploads the inputs and
// builds the descriptor set. Sizes are element counts.
@(private)
vk_attn_test_upload :: proc(
	t: ^testing.T,
	h: ^Vk_Attn_Harness,
	q, out, k, v, gate: []f32,
) -> bool {
	upload := proc(
		t: ^testing.T,
		ctx: ^vk.Compute_Context,
		data: []f32,
		label: string,
		buffer: ^vk.Buffer,
	) -> bool {
		created, err := vk.create_buffer(
			ctx,
			u64(max(len(data), 1) * size_of(f32)),
			.Device_Local,
		)
		if err != .None {
			testing.expectf(t, false, "%s buffer: %s", label, vk.vk_error_string(err))
			return false
		}
		buffer^ = created
		if len(data) == 0 {
			return true
		}
		if upload_err := vk.upload_bytes(ctx, buffer, slice.to_bytes(data)); upload_err != .None {
			testing.expectf(
				t,
				false,
				"%s upload: %s",
				label,
				vk.vk_error_string(upload_err),
			)
			return false
		}
		return true
	}

	if !upload(t, &h.ctx, q, "q", &h.q) {
		return false
	}
	if !upload(t, &h.ctx, out, "out", &h.out) {
		return false
	}
	if !upload(t, &h.ctx, k, "k", &h.k) {
		return false
	}
	if !upload(t, &h.ctx, v, "v", &h.v) {
		return false
	}
	if !upload(t, &h.ctx, gate, "gate", &h.gate) {
		return false
	}
	set, set_err := vk.allocate_descriptor_set(&h.ctx, &h.pipeline)
	if set_err != .None {
		testing.expectf(t, false, "descriptor set: %s", vk.vk_error_string(set_err))
		return false
	}
	h.set = set
	return true
}

// vk_attn_test_record records one dispatch into a fresh command buffer and
// submits it.
@(private)
vk_attn_test_record :: proc(
	t: ^testing.T,
	h: ^Vk_Attn_Harness,
	params: Lfm3_Vk_Attn_Params,
	groups: u32,
) -> bool {
	command, command_err := vk.cmd_begin(&h.ctx)
	if command_err != .None {
		testing.expectf(t, false, "command buffer: %s", vk.vk_error_string(command_err))
		return false
	}
	vk.cmd_bind_pipeline(&command, &h.pipeline)
	if bind_err := vk.cmd_bind_buffers(
		&command,
		h.set,
		[]^vk.Buffer{&h.q, &h.out, &h.k, &h.v, &h.gate},
	); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "descriptor bind: %s", vk.vk_error_string(bind_err))
		return false
	}
	push := params
	vk.cmd_push_constants(&command, &h.pipeline, &push, size_of(push))
	vk.cmd_dispatch(&command, groups)
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "submit: %s", vk.vk_error_string(submit_err))
		return false
	}
	return true
}

@(test)
test_lfm3_vk_attn_prefill_groups :: proc(t: ^testing.T) {
	params := Lfm3_Vk_Attn_Params{
		n_tokens = 65, n_head = 16, n_head_kv = 4, head_dim = 128,
		kv_type_k = u32(quant.KV_Cache_Type.F16), kv_type_v = u32(quant.KV_Cache_Type.F16),
	}
	testing.expect_value(t, lfm3_vk_attn_prefill_groups(params), u32(24))
	params.n_head_kv = 8
	testing.expect_value(t, lfm3_vk_attn_prefill_groups(params), u32(24))
	params.n_head_kv = 16
	testing.expect_value(t, lfm3_vk_attn_prefill_groups(params), u32(32))
	params.n_head_kv = 3
	testing.expect_value(t, lfm3_vk_attn_prefill_groups(params), u32(32))
	params.n_head_kv = 4
	params.kv_type_v = u32(quant.KV_Cache_Type.Q8_0)
	testing.expect_value(t, lfm3_vk_attn_prefill_groups(params), u32(48))
}

// vk_attn_test_compare returns the worst absolute deviation and the worst
// relative deviation of a head, measured against that head's peak output. An
// attention head averages many V rows, so its individual dimensions scatter
// around zero; normalizing by the peak keeps the ratio meaningful instead of
// dividing by a cancelling element.
@(private)
vk_attn_test_compare :: proc(
	actual, expected: []f32,
	n_head, head_dim: int,
) -> (max_abs, max_rel: f32) {
	head_width := n_head * head_dim
	for base in 0 ..< len(expected) / head_width {
		group := base * head_width
		peak := f32(1e-6)
		for index in group ..< group + head_width {
			peak = math.max(peak, math.abs(expected[index]))
		}
		for index in group ..< group + head_width {
			abs_error := math.abs(actual[index] - expected[index])
			max_abs = math.max(max_abs, abs_error)
			max_rel = math.max(max_rel, abs_error / peak)
		}
	}
	return
}

// Vk_Attn_Case is one parity configuration. Each case keeps the KV cache exactly
// as long as the positions it holds, so a nonzero `pos` also exercises attention
// over rows written by an earlier chunk.
@(private)
Vk_Attn_Case :: struct {
	n_head:    int,
	n_head_kv: int,
	head_dim:  int,
	swa:       int,
	tokens:    int,
	pos:       int,
}

// vk_attn_test_case runs one configuration on the device and compares it with
// `cpu.gqa_attention_prefill`.
@(private)
vk_attn_test_case :: proc(
	t: ^testing.T,
	h: ^Vk_Attn_Harness,
	test_case: Vk_Attn_Case,
	pool: ^tensor.Thread_Pool,
) -> bool {
	n_head := test_case.n_head
	n_head_kv := test_case.n_head_kv
	head_dim := test_case.head_dim
	tokens := test_case.tokens
	start_pos := test_case.pos
	if tokens <= 0 {
		return false
	}
	max_seq := start_pos + tokens
	kv_dim := n_head_kv * head_dim

	q := make([]f32, tokens * n_head * head_dim)
	defer delete(q)
	k := make([]f32, tokens * kv_dim)
	defer delete(k)
	v := make([]f32, tokens * kv_dim)
	defer delete(v)
	gate := make([]f32, tokens * n_head)
	defer delete(gate)
	actual := make([]f32, tokens * n_head * head_dim)
	defer delete(actual)
	expected := make([]f32, tokens * n_head * head_dim)
	defer delete(expected)
	cache_k := make([]f32, max_seq * kv_dim)
	defer delete(cache_k)
	cache_v := make([]f32, max_seq * kv_dim)
	defer delete(cache_v)

	vk_attn_test_fill(q, 0x51ed2701)
	vk_attn_test_fill(k, 0x1b873593)
	vk_attn_test_fill(v, 0x9e3779b9)
	vk_attn_test_fill(gate, 0x85ebca6b)
	// Positions before `start_pos` were written by an earlier chunk; the prefill
	// rows are copied on top so both backends see the same cache.
	vk_attn_test_fill(cache_k, 0x2f8a5c11)
	vk_attn_test_fill(cache_v, 0x6c8e9cf5)
	for token in 0 ..< tokens {
		copy(
			cache_k[(start_pos + token) * kv_dim:(start_pos + token + 1) * kv_dim],
			k[token * kv_dim:(token + 1) * kv_dim],
		)
		copy(
			cache_v[(start_pos + token) * kv_dim:(start_pos + token + 1) * kv_dim],
			v[token * kv_dim:(token + 1) * kv_dim],
		)
	}

	// CPU reference, including the attention gate the CPU kernel leaves to its
	// caller.
	reference: cpu.KV_Cache
	if err := cpu.kv_cache_init(&reference, max_seq, n_head_kv, head_dim, .F32); err != nil {
		testing.expectf(t, false, "cpu cache: %v", err)
		return false
	}
	for pos in 0 ..< max_seq {
		cpu.kv_cache_store(
			&reference,
			pos,
			cache_k[pos * kv_dim:(pos + 1) * kv_dim],
			cache_v[pos * kv_dim:(pos + 1) * kv_dim],
		)
	}
	cpu.gqa_attention_prefill(
		expected,
		q,
		k,
		v,
		&reference,
		start_pos,
		tokens,
		cpu.attention_config(n_head, n_head_kv, head_dim, test_case.swa),
		pool,
	)
	cpu.kv_cache_destroy(&reference)
	for token in 0 ..< tokens {
		for head in 0 ..< n_head {
			scale := 1.0 / (1.0 + math.exp(-gate[token * n_head + head]))
			base := (token * n_head + head) * head_dim
			for dim in 0 ..< head_dim {
				expected[base + dim] *= scale
			}
		}
	}

	if !vk_attn_test_upload(t, h, q, actual, cache_k, cache_v, gate) {
		return false
	}
	defer vk.destroy_buffer(&h.ctx, &h.q)
	defer vk.destroy_buffer(&h.ctx, &h.out)
	defer vk.destroy_buffer(&h.ctx, &h.k)
	defer vk.destroy_buffer(&h.ctx, &h.v)
	defer vk.destroy_buffer(&h.ctx, &h.gate)

	params := Lfm3_Vk_Attn_Params {
		n_tokens   = u32(tokens),
		n_head     = u32(n_head),
		n_head_kv  = u32(n_head_kv),
		head_dim   = u32(head_dim),
		start_pos  = u32(start_pos),
		swa_window = u32(test_case.swa),
		has_gate   = 1,
		kv_type_k  = u32(quant.KV_Cache_Type.F32),
		kv_type_v  = u32(quant.KV_Cache_Type.F32),
		scale      = 1.0 / math.sqrt_f32(f32(head_dim)),
	}
	if !vk_attn_test_record(t, h, params, lfm3_vk_attn_prefill_groups(params)) {
		return false
	}
	if err := vk.download_bytes(&h.ctx, &h.out, slice.to_bytes(actual)); err != .None {
		testing.expectf(t, false, "result download: %s", vk.vk_error_string(err))
		return false
	}

	max_abs, max_rel := vk_attn_test_compare(actual, expected, n_head, head_dim)
	fmt.printfln(
		"flash attn prefill %d heads/%d kv/%d dim swa %d tokens %d pos %d: max abs %v, max rel %v",
		n_head,
		n_head_kv,
		head_dim,
		test_case.swa,
		tokens,
		start_pos,
		max_abs,
		max_rel,
	)
	testing.expectf(
		t,
		max_rel <= 1e-4,
		"swa %d tokens %d pos %d: max relative error %v",
		test_case.swa,
		tokens,
		start_pos,
		max_rel,
	)
	return true
}

// test_lfm3_vk_attn_prefill_parity pins the prefill kernel to the CPU reference.
@(test)
test_lfm3_vk_attn_prefill_parity :: proc(t: ^testing.T) {
	cases := []Vk_Attn_Case {
		{1, 1, 128, 0, 65, 7},
		{16, 4, 128, 17, 65, 63},
		// Shipped geometry: 16 query heads over 4 KV heads at head_dim 128.
		{16, 4, 128, 0, 17, 0},
		{16, 4, 128, 0, 17, 33},
		{16, 4, 128, 128, 17, 0},
		{16, 4, 128, 128, 17, 33},
		{16, 4, 128, 256, 17, 33},
		{16, 4, 128, 0, 64, 0},
		{16, 4, 128, 128, 64, 33},
		{16, 4, 128, 256, 64, 0},
		{16, 4, 128, 256, 64, 33},
		// The narrower head: 32 query heads over 8 KV heads at head_dim 64.
		{32, 8, 64, 0, 17, 0},
		{32, 8, 64, 128, 17, 33},
		{32, 8, 64, 256, 64, 33},
		// Full prefill depth, one-shot and chunked.
		{16, 4, 128, 0, 512, 0},
		{16, 4, 128, 256, 512, 33},
	}

	harness: Vk_Attn_Harness
	if !vk_attn_harness_begin(t, &harness) {
		return
	}
	defer vk_attn_harness_destroy(&harness)

	// The reference is pure scalar Odin, so the T = 512 cases would otherwise
	// dominate the package's test time. Every (token, head) pair is independent,
	// which keeps the comparison deterministic.
	pool: tensor.Thread_Pool
	if err := tensor.thread_pool_init(&pool, 16); err != .None {
		fmt.printfln("thread pool unavailable (%v); running the reference serially", err)
	}
	defer tensor.thread_pool_destroy(&pool)
	reference_pool := pool.num_threads > 0 ? &pool : nil

	for test_case in cases {
		if !vk_attn_test_case(t, &harness, test_case, reference_pool) {
			return
		}
	}
}

// test_lfm3_vk_attn_prefill_bench times the eleven attention layers of one LFM3
// prefill at T = 512 on the GPU. The `<= 6 ms` assertion is only enforced when
// TERNSHIFT_TEST_LFM3_VK_FULL=1, because it is a hardware budget.
@(test)
test_lfm3_vk_attn_prefill_bench :: proc(t: ^testing.T) {
	n_head := ATTN_TEST_N_HEAD
	n_head_kv := ATTN_TEST_N_HEAD_KV
	head_dim := ATTN_TEST_HEAD_DIM
	tokens := 512
	kv_dim := n_head_kv * head_dim

	harness: Vk_Attn_Harness
	if !vk_attn_harness_begin(t, &harness) {
		return
	}
	defer vk_attn_harness_destroy(&harness)

	q := make([]f32, tokens * n_head * head_dim)
	defer delete(q)
	out := make([]f32, len(q))
	defer delete(out)
	k := make([]f32, tokens * kv_dim)
	defer delete(k)
	v := make([]f32, tokens * kv_dim)
	defer delete(v)
	gate := make([]f32, tokens * n_head)
	defer delete(gate)
	vk_attn_test_fill(q, 0x51ed2701)
	vk_attn_test_fill(k, 0x1b873593)
	vk_attn_test_fill(v, 0x9e3779b9)
	vk_attn_test_fill(gate, 0x85ebca6b)

	if !vk_attn_test_upload(t, &harness, q, out, k, v, gate) {
		return
	}
	defer vk.destroy_buffer(&harness.ctx, &harness.q)
	defer vk.destroy_buffer(&harness.ctx, &harness.out)
	defer vk.destroy_buffer(&harness.ctx, &harness.k)
	defer vk.destroy_buffer(&harness.ctx, &harness.v)
	defer vk.destroy_buffer(&harness.ctx, &harness.gate)

	queries, query_err := vk.create_timestamp_queries(
		&harness.ctx,
		LFM3_VK_ATTN_LAYERS + 1,
	)
	if query_err != .None {
		testing.expectf(t, false, "timestamp pool: %s", vk.vk_error_string(query_err))
		return
	}
	defer vk.destroy_timestamp_queries(&harness.ctx, &queries)

	command, command_err := vk.cmd_begin(&harness.ctx)
	if command_err != .None {
		testing.expectf(t, false, "command buffer: %s", vk.vk_error_string(command_err))
		return
	}
	vk.cmd_bind_pipeline(&command, &harness.pipeline)
	if bind_err := vk.cmd_bind_buffers(
		&command,
		harness.set,
		[]^vk.Buffer{&harness.q, &harness.out, &harness.k, &harness.v, &harness.gate},
	); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "descriptor bind: %s", vk.vk_error_string(bind_err))
		return
	}
	vk.cmd_reset_timestamps(&command, &queries)
	vk.cmd_write_timestamp(&command, &queries, 0)
	for layer in 0 ..< LFM3_VK_ATTN_LAYERS {
		// The model interleaves five sliding-window attention layers into the
		// eleven; the rest are full causal.
		swa := layer < LFM3_VK_ATTN_SWA_LAYERS ? 256 : 0
		params := Lfm3_Vk_Attn_Params {
			n_tokens   = u32(tokens),
			n_head     = u32(n_head),
			n_head_kv  = u32(n_head_kv),
			head_dim   = u32(head_dim),
			start_pos  = 0,
			swa_window = u32(swa),
			has_gate   = 1,
			kv_type_k  = u32(quant.KV_Cache_Type.F32),
			kv_type_v  = u32(quant.KV_Cache_Type.F32),
			scale      = 1.0 / math.sqrt_f32(f32(head_dim)),
		}
		vk.cmd_push_constants(&command, &harness.pipeline, &params, size_of(params))
		vk.cmd_dispatch(&command, lfm3_vk_attn_prefill_groups(params))
		vk.cmd_write_timestamp(&command, &queries, u32(layer + 1))
		if layer + 1 < LFM3_VK_ATTN_LAYERS {
			vk.cmd_barrier_compute(&command)
		}
	}
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "submit: %s", vk.vk_error_string(submit_err))
		return
	}

	if !queries.valid {
		fmt.printfln("flash attn prefill bench: the queue reports no timestamps")
		return
	}
	total_ms := f64(0)
	for layer in 0 ..< LFM3_VK_ATTN_LAYERS {
		nanoseconds, err := vk.elapsed_ns(&harness.ctx, queries, u32(layer), u32(layer + 1))
		if err != .None {
			testing.expectf(t, false, "timestamp readback: %s", vk.vk_error_string(err))
			return
		}
		layer_ms := f64(nanoseconds) / 1.0e6
		total_ms += layer_ms
		fmt.printfln(
			"flash attn prefill layer %d (%s): %.3f ms",
			layer,
			layer < LFM3_VK_ATTN_SWA_LAYERS ? "swa 256" : "full",
			layer_ms,
		)
	}
	fmt.printfln(
		"flash attn prefill %d layers at T = %d: %.3f ms total (%.3f ms/layer, target <= %.3f ms)",
		LFM3_VK_ATTN_LAYERS,
		tokens,
		total_ms,
		total_ms / f64(LFM3_VK_ATTN_LAYERS),
		LFM3_VK_ATTN_TARGET_MS,
	)
	if os.get_env_alloc(LFM3_VK_TEST_GATE, context.temp_allocator) == "1" {
		testing.expectf(
			t,
			total_ms <= LFM3_VK_ATTN_TARGET_MS,
			"11-layer prefill attention took %.3f ms, budget %.3f ms",
			total_ms,
			LFM3_VK_ATTN_TARGET_MS,
		)
	}
}
