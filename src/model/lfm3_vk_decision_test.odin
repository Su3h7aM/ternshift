package model

import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"
import "core:testing"
import "core:time"
import "../chat"
import "../cpu"
import "../decision"
import "../gguf"
import "../mmproj"
import "../modeldir"
import "../quant"
import "../tensor"
import "../tokenizer"
import "../vk"

// vk_decision_expect_rows compares Vulkan readout rows with the CPU reference
// by cosine and, when `top1` is set, the top-1 token.
@(private)
vk_decision_expect_rows :: proc(t: ^testing.T, label: string, got, want: []f32, vocab: int, top1 := true) {
	if !testing.expect_value(t, len(got), len(want)) {
		return
	}
	for row in 0 ..< len(want) / vocab {
		a := got[row * vocab:][:vocab]
		b := want[row * vocab:][:vocab]
		cosine := vk_test_cosine(a, b)
		testing.expectf(t, cosine > 0.999, "%s row %d: cosine %.6f", label, row, cosine)
		testing.expectf(t, !top1 || vk_decision_argmax(a) == vk_decision_argmax(b), "%s row %d: top-1 differs", label, row)
	}
}

@(private)
vk_decision_argmax :: proc(row: []f32) -> int {
	best := 0
	for value, index in row {
		if value > row[best] {
			best = index
		}
	}
	return best
}

// test_lfm3_vk_decision_parity runs a packed three-scope set through the
// synthetic model (ShortConv, SWA shorter than the set, full attention) on the
// device and checks the readout rows against lfm3_decision_forward, with real
// scopes and with every position in scope 0, plus the batch limits.
//
// The synthetic model's logits barely depend on context, so
// test_lfm3_vk_attn_prefill_scope pins the mask rule itself.
@(test)
test_lfm3_vk_decision_parity :: proc(t: ^testing.T) {
	model: Synthetic_Model
	if !synthetic_open(t, &model) {
		return
	}
	defer synthetic_close(&model)
	weights := &model.weights
	weights.cfg.causal = false

	ex: LFM3_Vk_Executor
	options := LFM3_Vk_Options{max_seq = SYNTHETIC_CONTEXT, max_batch = LFM3_VK_GEMM_TILE, score_batch = 3}
	if err := lfm3_vk_init(&ex, weights, options); err != .None {
		fmt.printfln("skipping device test: %s", lfm3_vk_error_string(err))
		return
	}
	defer lfm3_vk_destroy(&ex)

	tokens := SYNTHETIC_TOKENS
	scoped := []i32{0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2}
	shared := []i32{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	positions := []i32{11, 6, 2}
	results: [2][]f32
	for scopes, pass in ([][]i32{scoped, shared}) {
		want, ok := lfm3_decision_forward(weights, &model.scratch, &model.pool, tokens[:], scopes, positions)
		if !testing.expect(t, ok) {
			return
		}
		defer delete(want)
		got, err := lfm3_vk_decision_forward(&ex, tokens[:], scopes, positions)
		if !testing.expect_value(t, err, LFM3_Vk_Error.None) {
			return
		}
		results[pass] = got
		vk_decision_expect_rows(t, pass == 0 ? "scoped" : "shared", got, want, SYNTHETIC_VOCAB)
	}
	defer delete(results[0])
	defer delete(results[1])
	// The scope-0 row (position 2) sees the same keys either way.
	vocab := SYNTHETIC_VOCAB
	expect_slices_close(t, "scope-0 row", results[0][2 * vocab:], results[1][2 * vocab:], 1e-4)

	// A lone question repeats on a reused executor: no state carries over.
	lone, lone_err := lfm3_vk_decision_forward(&ex, tokens[3:7], scoped[3:7], []i32{3})
	if testing.expect_value(t, lone_err, LFM3_Vk_Error.None) {
		want, _ := lfm3_decision_forward(weights, &model.scratch, &model.pool, tokens[3:7], scoped[3:7], []i32{3})
		vk_decision_expect_rows(t, "lone", lone, want, vocab)
		delete(want)
		delete(lone)
	}

	long := make([]i32, LFM3_VK_GEMM_TILE + 1)
	defer delete(long)
	_, err := lfm3_vk_decision_forward(&ex, long, long, []i32{0})
	testing.expect_value(t, err, LFM3_Vk_Error.Batch_Too_Large)
	_, err = lfm3_vk_decision_forward(&ex, tokens[:], scoped, []i32{0, 1, 2, 3})
	testing.expect_value(t, err, LFM3_Vk_Error.Batch_Too_Large)
	_, err = lfm3_vk_decision_forward(&ex, tokens[:], scoped[:4], positions)
	testing.expect_value(t, err, LFM3_Vk_Error.Invalid_Argument)
}

// test_lfm3_vk_decision_golden runs the §5 billing set on the device: readout
// probabilities against the goldens (CPU tolerance) and against the CPU rows,
// and reports the set's latency on both backends.
@(test)
test_lfm3_vk_decision_golden :: proc(t: ^testing.T) {
	path := modeldir.d1_path()
	if path == "" {
		return
	}
	file, open_err := gguf.open(path, .Mmap)
	if !testing.expect(t, open_err == .None) {
		return
	}
	defer gguf.close(file)
	weights, load_err := lfm3_weights_load(file)
	if !testing.expect(t, load_err == .None) {
		return
	}
	defer lfm3_weights_destroy(&weights)
	tok, tok_err := load_tokenizer(file)
	if !testing.expect(t, tok_err == .None) {
		return
	}
	defer tokenizer.destroy(&tok)
	cfg := &weights.cfg

	ex: LFM3_Vk_Executor
	options := LFM3_Vk_Options{max_seq = 4096, max_batch = 512, score_batch = 256, profile = false}
	if !testing.expect_value(t, lfm3_vk_init(&ex, &weights, options), LFM3_Vk_Error.None) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	pool: tensor.Thread_Pool
	if !testing.expect(t, tensor.thread_pool_init(&pool, 8) == .None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	scratch: cpu.Scratch
	if !testing.expect(t, cpu.scratch_init(&scratch, max(cfg.feed_forward_length, 3 * cfg.embedding_length), 1) == nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)

	tokens, scopes, positions := decision_test_prompt(t, &tok)
	defer delete(tokens)
	defer delete(scopes)
	defer delete(positions)
	for count in ([]int{1, 3}) {
		end := positions[count - 1] + 1
		rows, err := lfm3_vk_decision_forward(&ex, tokens[:end], scopes[:end], positions[:count])
		if !testing.expect_value(t, err, LFM3_Vk_Error.None) {
			return
		}
		defer delete(rows)
		decision_test_goldens(t, &tok, cfg, rows, count)
		want, ok := lfm3_decision_forward(&weights, &scratch, &pool, tokens[:end], scopes[:end], positions[:count])
		if !testing.expect(t, ok) {
			return
		}
		defer delete(want)
		vk_decision_expect_rows(t, "d1", rows, want, cfg.vocab_size)
	}

	// Latency of the lone refund question (warm, median of 5 runs).
	end := positions[0] + 1
	RUNS :: 5
	vk_ns, cpu_ns: [RUNS]i64
	for run in 0 ..< RUNS {
		start := time.tick_now()
		rows, _ := lfm3_vk_decision_forward(&ex, tokens[:end], scopes[:end], positions[:1])
		vk_ns[run] = i64(time.tick_since(start))
		delete(rows)
		start = time.tick_now()
		want, _ := lfm3_decision_forward(&weights, &scratch, &pool, tokens[:end], scopes[:end], positions[:1])
		cpu_ns[run] = i64(time.tick_since(start))
		delete(want)
	}
	median :: proc(values: []i64) -> f64 {
		for i in 1 ..< len(values) {
			for j := i; j > 0 && values[j] < values[j - 1]; j -= 1 {
				values[j], values[j - 1] = values[j - 1], values[j]
			}
		}
		return f64(values[len(values) / 2]) / 1e6
	}
	fmt.printfln("d1 refund decision (%d tokens): vulkan %.2f ms, cpu %.2f ms", end, median(vk_ns[:]), median(cpu_ns[:]))
}

// test_lfm3_vk_attn_prefill_scope runs the scope-masked prefill kernel
// (attn_gqa PrefillSpec.Mask Scope) against cpu.gqa_attention_cached_f32 with
// the same scopes: the runtime-width path over an F32 cache and the Dim128 path
// over an F16 cache, at a length that is not a multiple of either query tile.
@(test)
test_lfm3_vk_attn_prefill_scope :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping device test: %s", vk.vk_error_string(err))
		return
	}
	defer vk.vk_destroy(&ctx)
	Case :: struct {
		shader:                    string,
		n_head, n_head_kv, head_dim: int,
		f16:                       bool,
	}
	cases := []Case {
		{"attn_gqa_prefill_scope_typed.spv", 4, 2, 64, false},
		{"attn_gqa_prefill_scope_typed.spv", 16, 4, 128, false},
		{"attn_gqa_prefill_scope_dim128.spv", 16, 4, 128, true},
	}
	tokens := 71
	scopes := make([]i32, tokens)
	defer delete(scopes)
	for &scope, index in scopes {
		// Shared head, three questions, then a shared tail row.
		scope = index < 9 ? 0 : index < 30 ? 1 : index < 60 ? 2 : index < 70 ? 3 : 0
	}
	for test_case in cases {
		vk_attn_scope_case(t, &ctx, test_case.shader, test_case.n_head, test_case.n_head_kv, test_case.head_dim, test_case.f16, scopes)
	}
}

@(private)
vk_attn_scope_case :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	shader_name: string,
	n_head, n_head_kv, head_dim: int,
	f16_cache: bool,
	scopes: []i32,
) {
	shader, shader_err := vk.load_shader(shader_name, ctx = ctx)
	if shader_err != .None {
		fmt.printfln("skipping %s: %s", shader_name, vk.vk_error_string(shader_err))
		return
	}
	defer vk.destroy_shader(&shader)
	pipeline, pipeline_err := vk.create_compute_pipeline(ctx, shader, LFM3_VK_ATTN_SCOPE_BINDINGS, size_of(Lfm3_Vk_Attn_Params))
	if pipeline_err != .None {
		fmt.printfln("skipping %s: %s", shader_name, vk.vk_error_string(pipeline_err))
		return
	}
	defer vk.destroy_compute_pipeline(ctx, &pipeline)

	tokens := len(scopes)
	kv_dim := n_head_kv * head_dim
	q := make([]f32, tokens * n_head * head_dim)
	defer delete(q)
	k := make([]f32, tokens * kv_dim)
	defer delete(k)
	v := make([]f32, tokens * kv_dim)
	defer delete(v)
	gate := make([]f32, tokens * n_head)
	defer delete(gate)
	expected := make([]f32, len(q))
	defer delete(expected)
	actual := make([]f32, len(q))
	defer delete(actual)
	vk_attn_test_fill(q, 0x51ed2701)
	vk_attn_test_fill(k, 0x1b873593)
	vk_attn_test_fill(v, 0x9e3779b9)
	vk_attn_test_fill(gate, 0x85ebca6b)
	// Scale the scores up so the mask visibly moves the softmax.
	for &value in q {
		value *= 4
	}
	k_half := make([]f16, len(k))
	defer delete(k_half)
	v_half := make([]f16, len(v))
	defer delete(v_half)
	if f16_cache {
		// The reference reads the values the F16 cache stores.
		for index in 0 ..< len(k) {
			k_half[index] = f16(k[index])
			v_half[index] = f16(v[index])
			k[index] = f32(k_half[index])
			v[index] = f32(v_half[index])
		}
	}
	cpu.gqa_attention_cached_f32(expected, q, k, v, kv_dim, 0, tokens, cpu.attention_config(n_head, n_head_kv, head_dim), nil, scopes)
	for token in 0 ..< tokens {
		for head in 0 ..< n_head {
			scale := 1.0 / (1.0 + math.exp(-gate[token * n_head + head]))
			for &value in expected[(token * n_head + head) * head_dim:][:head_dim] {
				value *= scale
			}
		}
	}

	buffers: [7]vk.Buffer
	defer for &buffer in buffers {
		vk.destroy_buffer(ctx, &buffer)
	}
	data := [7][]u8 {
		slice.to_bytes(q), slice.to_bytes(actual),
		f16_cache ? slice.to_bytes(k_half) : slice.to_bytes(k),
		f16_cache ? slice.to_bytes(v_half) : slice.to_bytes(v),
		slice.to_bytes(gate), slice.to_bytes(q), slice.to_bytes(scopes),
	}
	for bytes, index in data {
		buffer, err := vk.create_buffer(ctx, u64(len(bytes)), .Device_Local)
		if !testing.expect_value(t, err, vk.Vk_Error.None) {
			return
		}
		buffers[index] = buffer
		if !testing.expect_value(t, vk.upload_bytes(ctx, &buffers[index], bytes), vk.Vk_Error.None) {
			return
		}
	}
	set, set_err := vk.allocate_descriptor_set(ctx, &pipeline)
	if !testing.expect_value(t, set_err, vk.Vk_Error.None) {
		return
	}
	cache_type := f16_cache ? quant.KV_Cache_Type.F16 : quant.KV_Cache_Type.F32
	params := Lfm3_Vk_Attn_Params {
		n_tokens  = u32(tokens),
		n_head    = u32(n_head),
		n_head_kv = u32(n_head_kv),
		head_dim  = u32(head_dim),
		has_gate  = 1,
		kv_type_k = u32(cache_type),
		kv_type_v = u32(cache_type),
		scale     = 1.0 / math.sqrt_f32(f32(head_dim)),
	}
	command, command_err := vk.cmd_begin(ctx)
	if !testing.expect_value(t, command_err, vk.Vk_Error.None) {
		return
	}
	vk.cmd_bind_pipeline(&command, &pipeline)
	bound := []^vk.Buffer{&buffers[0], &buffers[1], &buffers[2], &buffers[3], &buffers[4], &buffers[5], &buffers[5], &buffers[6]}
	if bind_err := vk.cmd_bind_buffers(&command, set, bound); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expect_value(t, bind_err, vk.Vk_Error.None)
		return
	}
	vk.cmd_push_constants(&command, &pipeline, &params, size_of(params))
	vk.cmd_dispatch(&command, lfm3_vk_attn_prefill_groups(params, f16_cache))
	if !testing.expect_value(t, vk.cmd_end_and_submit(&command), vk.Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, vk.download_bytes(ctx, &buffers[1], slice.to_bytes(actual)), vk.Vk_Error.None) {
		return
	}
	_, max_rel := vk_attn_test_compare(actual, expected, n_head, head_dim)
	testing.expectf(t, max_rel <= 1e-4, "%s %d/%d/%d: max relative error %v", shader_name, n_head, n_head_kv, head_dim, max_rel)

	// The mask must matter: plain bidirectional attention gives other rows.
	cpu.gqa_attention_cached_f32(expected, q, k, v, kv_dim, 0, tokens, cpu.attention_config(n_head, n_head_kv, head_dim), nil, make([]i32, tokens, context.temp_allocator))
	for token in 0 ..< tokens {
		for head in 0 ..< n_head {
			scale := 1.0 / (1.0 + math.exp(-gate[token * n_head + head]))
			for &value in expected[(token * n_head + head) * head_dim:][:head_dim] {
				value *= scale
			}
		}
	}
	_, open_rel := vk_attn_test_compare(actual, expected, n_head, head_dim)
	testing.expectf(t, open_rel > 1e-2, "%s: scopes did not change the output (%v)", shader_name, open_rel)
}

// IMAGE_QUESTIONS is the §5 picture request: one choice level with key
// "photo" and a noul about the picture.
@(private)
D1_IMAGE_QUESTIONS :: `"questions":{"pic":{"type":"choice","instructions":"What is this image?","criteria":{"photo":null}},"has":{"type":"noul","instructions":"Does the image contain text?"}}`

@(private)
d1_image_body :: proc() -> string {
	return strings.concatenate({`{"state":null,"images":["data:image/jpeg;base64,AAAA"],`, D1_IMAGE_QUESTIONS, "}"})
}

// test_lfm3_decision_image_golden runs the §5 picture request on the CPU and
// the device: the lfm3vl encoder's rows are injected at the media positions and
// both backends match the llama.cpp answer.
@(test)
test_lfm3_decision_image_golden :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	path := modeldir.d1_path()
	mmproj_path := modeldir.d1_mmproj_path()
	if path == "" || mmproj_path == "" {
		return
	}
	file, open_err := gguf.open(path, .Mmap)
	if !testing.expect(t, open_err == .None) {
		return
	}
	defer gguf.close(file)
	weights, load_err := lfm3_weights_load(file)
	if !testing.expect(t, load_err == .None) {
		return
	}
	defer lfm3_weights_destroy(&weights)
	tok, tok_err := load_tokenizer(file)
	if !testing.expect(t, tok_err == .None) {
		return
	}
	defer tokenizer.destroy(&tok)
	projector, proj_err := mmproj.open(mmproj_path)
	if !testing.expect(t, proj_err == .None) {
		return
	}
	defer mmproj.close(&projector)
	image, image_err := mmproj.decode_image_file("testdata/vision/test-1.jpeg", context.allocator)
	if !testing.expect(t, image_err == .None) {
		return
	}
	defer mmproj.image_destroy(&image)
	encoded, encode_err := mmproj.encode_image(&projector, image, context.allocator)
	if !testing.expect(t, encode_err == .None) {
		return
	}
	defer mmproj.encoded_image_destroy(&encoded)
	testing.expect_value(t, encoded.n_tokens, 300)

	body := d1_image_body()
	plan, plan_err := decision.build(&tok, body, 0, []int{encoded.n_tokens})
	if !testing.expect_value(t, plan_err, decision.Error.None) {
		return
	}
	testing.expect_value(t, plan.input_tokens, 350)
	testing.expect_value(t, len(plan.sets), 1)
	set := plan.sets[0]
	spans := []Embedding_Span{{plan.image_spans[0].start, plan.image_spans[0].count, encoded.embeddings, nil, 0}}
	cfg := &weights.cfg

	pool: tensor.Thread_Pool
	if !testing.expect(t, tensor.thread_pool_init(&pool, 8) == .None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	scratch: cpu.Scratch
	if !testing.expect(t, cpu.scratch_init(&scratch, max(cfg.feed_forward_length, 3*cfg.embedding_length), 1) == nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	cpu_rows, ok := lfm3_decision_forward(&weights, &scratch, &pool, set.tokens, set.scopes, set.positions, spans)
	if !testing.expect(t, ok) {
		return
	}
	defer delete(cpu_rows)
	vocab := cfg.vocab_size
	cpu_answer := [][]f32{cpu_rows[:vocab], cpu_rows[vocab:]}
	check_image_golden(t, plan, cpu_answer, "cpu", cfg)

	ex: LFM3_Vk_Executor
	options := LFM3_Vk_Options{max_seq = 1024, max_batch = 512, score_batch = 256, profile = false}
	if !testing.expect_value(t, lfm3_vk_init(&ex, &weights, options), LFM3_Vk_Error.None) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	// The Vulkan ViT encodes the same picture on the device and its projected
	// rows feed the device decision pass without a host readback (the download
	// below only checks parity against the CPU encoder).
	vision: Vision_Vk
	if !testing.expect_value(t, vision_vk_init(&vision, &ex.ctx, &projector), LFM3_Vk_Error.None) {
		return
	}
	defer vision_vk_destroy(&vision)
	vk_out, vk_encode_err := vision_vk_encode(&vision, &projector, image)
	if !testing.expect_value(t, vk_encode_err, LFM3_Vk_Error.None) {
		return
	}
	defer vision_vk_output_destroy(&vision, &vk_out)
	testing.expect_value(t, vk_out.n_tokens, encoded.n_tokens)
	testing.expect_value(t, vk_out.n_embd, encoded.n_embd)
	host_vk := make([]f32, vk_out.n_tokens*vk_out.n_embd, context.temp_allocator)
	if !testing.expect_value(t, vk.download_bytes(&ex.ctx, &vk_out.buffer, slice.to_bytes(host_vk)), vk.Vk_Error.None) {
		return
	}
	embed_cosine := forward_test_cosine(host_vk, encoded.embeddings)
	fmt.printfln("lfm3vl VK vs CPU embedding cosine: %.7f", embed_cosine)
	testing.expectf(t, embed_cosine >= 0.999, "viT cosine %v below 0.999", embed_cosine)

	device_spans := []Embedding_Span{
		vision_vk_output_span(&vk_out, plan.image_spans[0].start, plan.image_spans[0].count),
	}
	vk_rows, vk_err := lfm3_vk_decision_forward(&ex, set.tokens, set.scopes, set.positions, device_spans)
	if !testing.expect_value(t, vk_err, LFM3_Vk_Error.None) {
		return
	}
	defer delete(vk_rows)
	vk_decision_expect_rows(t, "image", vk_rows, cpu_rows, vocab)
	vk_answer := [][]f32{vk_rows[:vocab], vk_rows[vocab:]}
	check_image_golden(t, plan, vk_answer, "vk", cfg)
}

@(private)
check_image_golden :: proc(t: ^testing.T, plan: decision.Plan, rows: [][]f32, label: string, cfg: ^LFM3_Config) {
	body, err := decision.response(plan, rows, "d1", f64(cfg.decision_temperature_choice))
	if !testing.expect_value(t, err, decision.Error.None) {
		return
	}
	root, valid := chat.json_parse(body)
	if !testing.expectf(t, valid, "%s: %s", label, body) {
		return
	}
	answers, _ := chat.json_get(root, "answers")
	pic, _ := chat.json_get(answers, "pic")
	pick, _ := chat.json_get_string(pic, "choice")
	testing.expectf(t, pick == "photo", "%s pic: %s", label, body)
	has, _ := chat.json_get(answers, "has")
	value, _ := chat.json_get(has, "noul")
	noul, _ := chat.json_number_f64(value)
	fmt.printfln("d1 image golden %s: has.noul %.7f", label, noul)
	testing.expectf(t, math.abs(noul - 0.9859742) < 1e-3, "%s has.noul %.7f: %s", label, noul, body)
}
