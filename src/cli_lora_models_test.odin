package main

import "base:runtime"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import model "./model"
import modeldir "./modeldir"
import vk "./vk"

@(private = "file")
LORA_MODELS_LFM3_BASE :: "LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Q4_K_S.gguf"
@(private = "file")
LORA_MODELS_QWEN4_BASE :: "Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
@(private = "file")
LORA_MODELS_LFM3_Q4 :: "harness-hub/LFM3-1.7B-pi-GGUF/LFM3-1.7B-harbor-pi-lora-Q4_K_S.gguf"
@(private = "file")
LORA_MODELS_LFM3_Q8 :: "harness-hub/LFM3-1.7B-pi-GGUF/LFM3-1.7B-harbor-pi-lora-Q8_0.gguf"
@(private = "file")
LORA_MODELS_QWEN4_Q4 :: "harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF/Qwen4-35B-A3B-pi-adapted-lora-UD-Q4_K_S.gguf"
@(private = "file")
LORA_MODELS_QWEN4_Q8 :: "harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF/Qwen4-35B-A3B-pi-adapted-lora-Q8_0.gguf"

@(private = "file")
LORA_MODELS_CTX :: 64

@(private = "file")
LORA_MODELS_DECODE_TOKEN :: i32(103)

@(private = "file")
Lora_Models_Capture :: struct {
	prefill: []f32,
	decode:  []f32,
}

@(private = "file")
lora_models_capture_destroy :: proc(c: ^Lora_Models_Capture) {
	delete(c.prefill)
	delete(c.decode)
	c^ = {}
}

@(private = "file")
lora_models_capture :: proc(
	t: ^testing.T,
	session: ^Session,
	prompt: []i32,
	decode_token: i32 = LORA_MODELS_DECODE_TOKEN,
) -> (
	cap: Lora_Models_Capture,
	ok: bool,
) {
	session_reset(session)
	logits := prefill_tokens(session, prompt, 0)
	if !testing.expect(t, len(logits) > 0, "prefill must return logits") {
		return
	}
	cap.prefill = slice.clone(logits)
	decoded := session_forward_token(session, decode_token, len(prompt))
	if !testing.expect(t, len(decoded) == len(logits), "decode logits width must match prefill") {
		lora_models_capture_destroy(&cap)
		return
	}
	cap.decode = make([]f32, len(decoded))
	copy(cap.decode, decoded)
	ok = true
	return
}

@(private = "file")
lora_models_prefill :: proc(session: ^Session, prompt: []i32) -> (logits: []f32) {
	session_reset(session)
	source := prefill_tokens(session, prompt, 0)
	logits = make([]f32, len(source))
	copy(logits, source)
	return
}

@(private = "file")
lora_models_max_diff :: proc(a, b: []f32) -> f32 {
	if len(a) != len(b) {
		return math.INF_F32
	}
	worst := f32(0)
	for value, index in a {
		worst = max(worst, abs(value - b[index]))
	}
	return worst
}

@(private = "file")
lora_models_relative :: proc(got, want: []f32) -> (cosine: f64, worst: f32) {
	if len(got) != len(want) || len(got) == 0 {
		return 0, math.INF_F32
	}
	dot, got_norm, want_norm := f64(0), f64(0), f64(0)
	worst = 0
	for value, index in got {
		other := want[index]
		dot += f64(value) * f64(other)
		got_norm += f64(value) * f64(value)
		want_norm += f64(other) * f64(other)
		worst = max(worst, abs(value - other))
	}
	if got_norm == 0 || want_norm == 0 {
		return 0, worst
	}
	return dot / math.sqrt(got_norm*want_norm), worst
}

@(private = "file")
lora_models_expect_finite :: proc(t: ^testing.T, label: string, values: []f32) -> bool {
	for value, index in values {
		if math.is_nan(value) || math.is_inf(value, 0) {
			testing.expectf(t, false, "%s: non-finite logit at %d: %v", label, index, value)
			return false
		}
	}
	return true
}

@(private = "file")
lora_models_expect_close :: proc(
	t: ^testing.T,
	label: string,
	got, want: []f32,
	tolerance: f32,
) -> bool {
	worst := lora_models_max_diff(got, want)
	testing.expectf(
		t, worst <= tolerance,
		"%s: max absolute difference %v exceeds %v", label, worst, tolerance,
	)
	return worst <= tolerance
}

@(private = "file")
lora_models_expect_changed :: proc(
	t: ^testing.T,
	label: string,
	got, base: []f32,
	minimum: f32 = 1e-5,
) -> bool {
	worst := lora_models_max_diff(got, base)
	testing.expectf(
		t, worst > minimum,
		"%s: adapter did not change logits (max difference %v)", label, worst,
	)
	return worst > minimum
}

@(private = "file")
lora_models_load :: proc(t: ^testing.T, session: ^Session, path: string, label: string) -> bool {
	failure := session_lora_load(session, path, 1.0)
	if failure != "" {
		testing.expectf(t, false, "%s: %s", label, failure)
		delete(failure, runtime.heap_allocator())
		return false
	}
	testing.expectf(
		t, session.lora != nil && session.lora.path == path,
		"%s: active adapter path must be %q", label, path,
	)
	return session.lora != nil && session.lora.path == path
}

@(private = "file")
lora_models_load_must_fail :: proc(
	t: ^testing.T,
	session: ^Session,
	path: string,
	scale: f32,
	label: string,
) -> bool {
	failure := session_lora_load(session, path, scale)
	if failure == "" {
		testing.expectf(t, false, "%s: expected failure", label)
		return false
	}
	delete(failure, runtime.heap_allocator())
	return true
}

@(private = "file")
lora_models_verify_window :: proc(
	t: ^testing.T,
	session: ^Session,
	window: []i32,
) -> (
	worst: f32,
	ok: bool,
) {
	session_reset(session)
	batch := prefill_tokens(session, window, 0)
	if !testing.expect(t, len(batch) > 0, "verify batch must return logits") {
		return math.INF_F32, false
	}
	batch_copy := make([]f32, len(batch))
	copy(batch_copy, batch)
	defer delete(batch_copy)

	session_reset(session)
	want: []f32
	for token, index in window {
		last := index + 1 == len(window)
		row := session_forward_tokens(session, []i32{token}, index, last)
		if last {
			want = make([]f32, len(row))
			copy(want, row)
		}
	}
	defer delete(want)
	if !testing.expect(t, len(want) == len(batch_copy), "sequential verify logits width") {
		return math.INF_F32, false
	}
	worst = lora_models_max_diff(batch_copy, want)
	return worst, true
}

@(private = "file")
lora_models_file_digest :: proc(session: ^Session) -> (digest: u64, ok: bool) {
	if session == nil || session.file == nil || len(session.file.shards) == 0 {
		return 0, false
	}
	mapped := session.file.shards[0].mapped
	if len(mapped) == 0 {
		return 0, false
	}
	digest = 14695981039346656037
	chunk := min(4096, len(mapped))
	offsets := [3]int{0, max(0, len(mapped)/2 - chunk/2), len(mapped) - chunk}
	for offset in offsets {
		for value in mapped[offset:][:chunk] {
			digest = (digest ~ u64(value)) * 1099511628211
		}
	}
	return digest, true
}

@(private = "file")
lora_models_buffer_digest :: proc(
	ctx: ^vk.Compute_Context,
	buffer: ^vk.Buffer,
) -> (
	digest: u64,
	ok: bool,
) {
	if ctx == nil || buffer == nil || buffer.handle == 0 || buffer.size < 4096 {
		return 0, false
	}
	CHUNK :: u64(4096)
	readback, create_err := vk.create_buffer(ctx, CHUNK, .Readback, {.TRANSFER_DST})
	if create_err != .None {
		return 0, false
	}
	defer vk.destroy_buffer(ctx, &readback)

	digest = 14695981039346656037
	offsets := [3]u64{0, ((buffer.size / 2) / CHUNK) * CHUNK, buffer.size - CHUNK}
	for offset in offsets {
		if copy_err := vk.copy_buffer(ctx, &readback, buffer, CHUNK, 0, offset); copy_err != .None {
			return 0, false
		}
		bytes := (cast([^]u8)readback.mapped)[:int(CHUNK)]
		for value in bytes {
			digest = (digest ~ u64(value)) * 1099511628211
		}
	}
	return digest, true
}

@(private = "file")
lora_models_qwen4_gpu_digest :: proc(engine: ^Qwen4_Vk_Engine) -> (digest: u64, ok: bool) {
	digests: [3]u64
	checked := 0
	output_digest, output_ok := lora_models_buffer_digest(&engine.exec.ctx, &engine.exec.output_weight)
	if output_ok {
		digests[checked] = output_digest
		checked += 1
	}
	for layer_index in 0 ..< min(2, len(engine.exec.layers)) {
		layer := &engine.exec.layers[layer_index]
		for index in 0 ..< len(layer.weights) {
			buffer := &layer.weights[index]
			if buffer.handle != 0 && buffer.size >= 4096 {
				value, buffer_ok := lora_models_buffer_digest(&engine.exec.ctx, buffer)
				if buffer_ok {
					digests[checked] = value
					checked += 1
					break
				}
			}
		}
	}
	if checked == 0 {
		return 0, false
	}
	digest = 14695981039346656037
	for value in digests[:checked] {
		digest = (digest ~ value) * 1099511628211
	}
	return digest, true
}

@(private = "file")
lfm3_lora_models_spec_rollback :: proc(
	t: ^testing.T,
	session: ^Session,
	engine: ^Lfm3_Vk_Engine,
	prompt: []i32,
	label: string,
) -> bool {
	session_reset(session)
	logits := prefill_tokens(session, prompt, 0)
	if !testing.expect(t, len(logits) > 0, "%s: prefill", label) {
		return false
	}
	first := argmax_token(logits)
	next_logits := session_forward_token(session, first, len(prompt))
	next_token := argmax_token(next_logits)
	after_logits := session_forward_token(session, next_token, len(prompt) + 1)
	after_token := argmax_token(after_logits)

	session_reset(session)
	logits = prefill_tokens(session, prompt, 0)
	if !testing.expect(t, argmax_token(logits) == first, "%s: prefill must be repeatable", label) {
		return false
	}
	spec := new(model.LFM3_Vk_Spec_State)
	defer {
		model.lfm3_vk_spec_destroy(spec)
		free(spec)
	}
	if init_err := model.lfm3_vk_spec_init(
		spec, &engine.exec, max(model.NGRAM_MIN_WINDOW, session.ctx), 3,
	); !testing.expect_value(t, init_err, .None) {
		return false
	}
	spec.gate.enabled = false
	if begin_err := model.lfm3_vk_spec_begin(&engine.exec, spec, prompt, first); begin_err != .None {
		testing.expectf(t, false, "%s: spec begin: %v", label, begin_err)
		return false
	}
	// Rewrite the n-gram history so the drafter proposes a known wrong token:
	// the verify pass must reject it and restore the ShortConv state before the
	// accepted output, leaving the following token equal to plain decode.
	wrong := next_token == 0 ? i32(1) : i32(0)
	model.ngram_drafter_reset(&spec.drafter)
	model.ngram_drafter_ingest(&spec.drafter, []i32{first, wrong, first})
	out: [4]i32
	stats: model.Spec_Stats
	written, _, round_err := model.lfm3_vk_spec_round(
		&engine.exec, spec, first, len(prompt), out[:], nil, &stats,
	)
	if !testing.expectf(
		t, round_err == .None, "%s: spec round: %v", label, round_err,
	) {
		return false
	}
	testing.expectf(t, stats.drafted >= 1, "%s: drafter must propose a draft", label)
	testing.expectf(t, written == 1, "%s: rejected draft must commit only the bonus token, got %d", label, written)
	testing.expectf(t, out[0] == next_token, "%s: bonus token %d != plain %d", label, out[0], next_token)
	follow := argmax_token(session_forward_token(session, out[0], len(prompt) + 1))
	testing.expectf(
		t, follow == after_token,
		"%s: post-rollback token %d != plain %d", label, follow, after_token,
	)
	return written == 1 && out[0] == next_token && follow == after_token
}

@(private = "file")
qwen4_lora_models_verify_rollback :: proc(
	t: ^testing.T,
	session: ^Session,
	engine: ^Qwen4_Vk_Engine,
	prefix: []i32,
	verify: []i32,
	label: string,
) -> bool {
	session_reset(session)
	if !testing.expect(
		t, len(session_forward_tokens(session, prefix, 0, false)) >= 0,
		"%s: prefix forward", label,
	) {
		return false
	}
	vocab := session.qwen4.cfg.vocab_size
	sequential := make([]f32, len(verify)*vocab)
	defer delete(sequential)
	for token, index in verify {
		row := session_forward_token(session, token, len(prefix) + index)
		copy(sequential[index*vocab:][:vocab], row)
	}

	session_reset(session)
	if !testing.expect(
		t, len(session_forward_tokens(session, prefix, 0, false)) >= 0,
		"%s: rollback prefix forward", label,
	) {
		return false
	}
	snap: model.Qwen4_Vk_Hybrid_Snapshot
	if snap_err := model.qwen4_vk_hybrid_snapshot_init(&snap, &engine.exec, &engine.state); snap_err != .None {
		testing.expectf(t, false, "%s: snapshot init: %s", label, model.qwen4_vk_hybrid_error_string(snap_err))
		return false
	}
	defer model.qwen4_vk_hybrid_snapshot_destroy(&snap)
	if save_err := model.qwen4_vk_hybrid_snapshot_save(&engine.exec, &engine.state, &snap); save_err != .None {
		testing.expectf(t, false, "%s: snapshot save: %s", label, model.qwen4_vk_hybrid_error_string(save_err))
		return false
	}
	verify_logits := make([]f32, len(verify)*vocab)
	defer delete(verify_logits)
	result, verify_err := model.qwen4_vk_hybrid_verify_batch(
		&engine.exec, &engine.state, verify, verify_logits, nil, &engine.scratch, &engine.pool,
	)
	if !testing.expectf(
		t, verify_err == .None, "%s: verify: %s", label, model.qwen4_vk_hybrid_error_string(verify_err),
	) {
		return false
	}
	if !testing.expect_value(t, result.count, len(verify)) {
		return false
	}
	verify_cosine, verify_worst := lora_models_relative(verify_logits, sequential)
	fmt.printfln(
		"%s: verify/sequential cosine %.6f max diff %.3g",
		label, verify_cosine, verify_worst,
	)
	testing.expectf(t, verify_cosine >= 0.99, "%s: verify/sequential cosine %.6f", label, verify_cosine)
	if commit_err := model.qwen4_vk_hybrid_commit_or_rollback(
		&engine.exec, &engine.state, &snap, len(prefix), 0, nil, &engine.scratch, &engine.pool,
	); commit_err != .None {
		testing.expectf(t, false, "%s: rollback: %s", label, model.qwen4_vk_hybrid_error_string(commit_err))
		return false
	}
	rolled := make([]f32, len(verify)*vocab)
	defer delete(rolled)
	for token, index in verify {
		row := session_forward_token(session, token, len(prefix) + index)
		copy(rolled[index*vocab:][:vocab], row)
	}
	rollback_worst := lora_models_max_diff(rolled, sequential)
	fmt.printfln("%s: rollback max diff %.3g", label, rollback_worst)
	testing.expectf(t, rollback_worst <= 1e-3, "%s: rollback max diff %.3g", label, rollback_worst)
	if rollback_worst > 1e-3 {
		return false
	}

	session_reset(session)
	_ = session_forward_tokens(session, prefix, 0, false)
	if save_err := model.qwen4_vk_hybrid_snapshot_save(&engine.exec, &engine.state, &snap); save_err != .None {
		testing.expectf(t, false, "%s: partial snapshot save: %s", label, model.qwen4_vk_hybrid_error_string(save_err))
		return false
	}
	if _, verify_err = model.qwen4_vk_hybrid_verify_batch(
		&engine.exec, &engine.state, verify, verify_logits, nil, &engine.scratch, &engine.pool,
	); verify_err != .None {
		testing.expectf(t, false, "%s: partial verify: %s", label, model.qwen4_vk_hybrid_error_string(verify_err))
		return false
	}
	if commit_err := model.qwen4_vk_hybrid_commit_or_rollback(
		&engine.exec, &engine.state, &snap, len(prefix), 1, verify[:1], &engine.scratch, &engine.pool,
	); commit_err != .None {
		testing.expectf(t, false, "%s: partial commit: %s", label, model.qwen4_vk_hybrid_error_string(commit_err))
		return false
	}
	partial := session_forward_token(session, verify[1], len(prefix) + 1)
	partial_worst := lora_models_max_diff(partial, sequential[vocab:][:vocab])
	fmt.printfln("%s: partial commit max diff %.3g", label, partial_worst)
	testing.expectf(t, partial_worst <= 1e-3, "%s: partial commit max diff %.3g", label, partial_worst)
	return partial_worst <= 1e-3
}

@(private = "file")
lora_models_cross_backend :: proc(
	t: ^testing.T,
	label: string,
	cpu, gpu: []f32,
	minimum_cosine: f64 = 0.99,
	maximum_diff: f32 = 4.0,
) {
	cosine, worst := lora_models_relative(gpu, cpu)
	fmt.printfln("%s: CPU/VK cosine %.6f max diff %.3g", label, cosine, worst)
	testing.expectf(t, cosine >= minimum_cosine, "%s: CPU/VK cosine %.6f", label, cosine)
	testing.expectf(t, worst < maximum_diff, "%s: CPU/VK max diff %.3g", label, worst)
}

@(test)
lfm3_quantized_lora_real_adapters_cpu_and_vk :: proc(t: ^testing.T) {
	base := modeldir.resolve(LORA_MODELS_LFM3_BASE)
	q4_path := modeldir.resolve(LORA_MODELS_LFM3_Q4)
	q8_path := modeldir.resolve(LORA_MODELS_LFM3_Q8)
	wrong_path := modeldir.resolve(LORA_MODELS_QWEN4_Q4)
	if base == "" || q4_path == "" || q8_path == "" {
		return
	}
	prompt := []i32{100, 101, 102}
	window := []i32{100, 101, 102, 103}

	// --- CPU: base -> Q4_K_S -> zero scale -> Q8_0 -> rollback -> unload ---
	cpu, cpu_opened := open_session(base, LORA_MODELS_CTX, 8, .Cpu, .Performance, false)
	if !testing.expect(t, cpu_opened, "LFM3 CPU base session must open") {
		return
	}
	defer destroy_session(cpu)
	base_cpu, base_cpu_ok := lora_models_capture(t, cpu, prompt)
	if !testing.expect(t, base_cpu_ok) {
		return
	}
	defer lora_models_capture_destroy(&base_cpu)
	mapped_before, mapped_ok := lora_models_file_digest(cpu)

	if !lora_models_load(t, cpu, q4_path, "LFM3 CPU Q4_K_S") {
		return
	}
	q4_cpu, q4_cpu_ok := lora_models_capture(t, cpu, prompt)
	if !testing.expect(t, q4_cpu_ok) {
		return
	}
	defer lora_models_capture_destroy(&q4_cpu)
	lora_models_expect_finite(t, "LFM3 CPU Q4_K_S prefill", q4_cpu.prefill)
	lora_models_expect_changed(t, "LFM3 CPU Q4_K_S prefill vs base", q4_cpu.prefill, base_cpu.prefill)
	lora_models_expect_changed(t, "LFM3 CPU Q4_K_S decode vs base", q4_cpu.decode, base_cpu.decode)

	saved_user_scale := cpu.lora.user_scale
	cpu.lora.user_scale = 0
	zero_cpu := lora_models_prefill(cpu, prompt)
	cpu.lora.user_scale = saved_user_scale
	defer delete(zero_cpu)
	lora_models_expect_close(t, "LFM3 CPU zero scale", zero_cpu, base_cpu.prefill, 1e-4)

	if !lora_models_load(t, cpu, q8_path, "LFM3 CPU Q8_0") {
		return
	}
	q8_cpu, q8_cpu_ok := lora_models_capture(t, cpu, prompt)
	if !testing.expect(t, q8_cpu_ok) {
		return
	}
	defer lora_models_capture_destroy(&q8_cpu)
	lora_models_expect_finite(t, "LFM3 CPU Q8_0 prefill", q8_cpu.prefill)
	lora_models_expect_changed(t, "LFM3 CPU Q8_0 prefill vs base", q8_cpu.prefill, base_cpu.prefill)
	lora_models_expect_changed(t, "LFM3 CPU Q8_0 decode vs Q4_K_S", q8_cpu.decode, q4_cpu.decode)
	lora_models_load_must_fail(t, cpu, q4_path, 0, "LFM3 CPU zero-scale swap")
	if wrong_path != "" {
		lora_models_load_must_fail(t, cpu, wrong_path, 1, "LFM3 CPU wrong-arch swap")
	}
	rollback_cpu := lora_models_prefill(cpu, prompt)
	lora_models_expect_close(t, "LFM3 CPU rollback keeps Q8_0", rollback_cpu, q8_cpu.prefill, 1e-4)
	delete(rollback_cpu)
	verify_cpu, verify_cpu_ok := lora_models_verify_window(t, cpu, window)
	if testing.expect(t, verify_cpu_ok, "LFM3 CPU verify window") {
		fmt.printfln("LFM3 CPU Q8_0 verify window max diff %.3g", verify_cpu)
		testing.expectf(t, verify_cpu <= 5e-2, "LFM3 CPU verify window max diff %.3g", verify_cpu)
	}
	if lora_models_load(t, cpu, q4_path, "LFM3 CPU swap back to Q4_K_S") {
		back_cpu := lora_models_prefill(cpu, prompt)
		lora_models_expect_close(t, "LFM3 CPU swap back to Q4_K_S", back_cpu, q4_cpu.prefill, 1e-4)
		delete(back_cpu)
	}
	if unload_failure := session_lora_unload(cpu); unload_failure != "" {
		testing.expectf(t, false, "LFM3 CPU unload: %s", unload_failure)
		delete(unload_failure, runtime.heap_allocator())
	}
	base_again_cpu := lora_models_prefill(cpu, prompt)
	lora_models_expect_close(t, "LFM3 CPU unload restores base", base_again_cpu, base_cpu.prefill, 1e-4)
	delete(base_again_cpu)
	if mapped_ok {
		mapped_after, after_ok := lora_models_file_digest(cpu)
		testing.expect(t, after_ok && mapped_after == mapped_before, "LFM3 CPU base file bytes changed")
	}
	destroy_session(cpu)
	cpu = nil

	// --- Vulkan: base -> Q4_K_S -> zero scale -> Q8_0 -> rollback -> unload ---
	gpu, gpu_opened := open_session(base, LORA_MODELS_CTX, 8, .Vk, .Performance, false)
	if !testing.expect(t, gpu_opened, "LFM3 Vulkan base session must open") {
		return
	}
	defer destroy_session(gpu)
	engine, on_vk := gpu.engine.(^Lfm3_Vk_Engine)
	if !testing.expect(t, on_vk, "LFM3 must run on the Vulkan backend") {
		return
	}
	base_vk, base_vk_ok := lora_models_capture(t, gpu, prompt)
	if !testing.expect(t, base_vk_ok) {
		return
	}
	defer lora_models_capture_destroy(&base_vk)
	gpu_mapped_before, gpu_mapped_ok := lora_models_file_digest(gpu)
	weight_digest_before, weight_ok := lora_models_buffer_digest(&engine.exec.ctx, &engine.exec.weight_buffer)

	if !lora_models_load(t, gpu, q4_path, "LFM3 Vulkan Q4_K_S") {
		return
	}
	testing.expect(t, len(engine.exec.lora.pairs) > 0, "Q4_K_S must upload GPU LoRA pairs")
	testing.expect(t, session_on_gpu(gpu), "LoRA must not move the session to CPU")
	q4_vk, q4_vk_ok := lora_models_capture(t, gpu, prompt)
	if !testing.expect(t, q4_vk_ok) {
		return
	}
	defer lora_models_capture_destroy(&q4_vk)
	lora_models_expect_finite(t, "LFM3 Vulkan Q4_K_S prefill", q4_vk.prefill)
	lora_models_expect_changed(t, "LFM3 Vulkan Q4_K_S prefill vs base", q4_vk.prefill, base_vk.prefill)
	lora_models_expect_changed(t, "LFM3 Vulkan Q4_K_S decode vs base", q4_vk.decode, base_vk.decode)
	lora_models_cross_backend(t, "LFM3 Q4_K_S prefill", q4_cpu.prefill, q4_vk.prefill)
	lora_models_cross_backend(t, "LFM3 Q4_K_S decode", q4_cpu.decode, q4_vk.decode)

	saved := gpu.lora.user_scale
	gpu.lora.user_scale = 0
	engine.exec.lora.user_scale = 0
	zero_vk := lora_models_prefill(gpu, prompt)
	gpu.lora.user_scale = saved
	engine.exec.lora.user_scale = saved
	defer delete(zero_vk)
	lora_models_expect_close(t, "LFM3 Vulkan zero scale", zero_vk, base_vk.prefill, 1e-4)

	if !lora_models_load(t, gpu, q8_path, "LFM3 Vulkan Q8_0") {
		return
	}
	testing.expect(t, len(engine.exec.lora.pairs) > 0, "Q8_0 must upload GPU LoRA pairs")
	testing.expect(t, session_on_gpu(gpu), "Q8_0 swap must keep the Vulkan backend")
	q8_vk, q8_vk_ok := lora_models_capture(t, gpu, prompt)
	if !testing.expect(t, q8_vk_ok) {
		return
	}
	defer lora_models_capture_destroy(&q8_vk)
	lora_models_expect_finite(t, "LFM3 Vulkan Q8_0 prefill", q8_vk.prefill)
	lora_models_expect_changed(t, "LFM3 Vulkan Q8_0 prefill vs base", q8_vk.prefill, base_vk.prefill)
	lora_models_expect_changed(t, "LFM3 Vulkan Q8_0 decode vs Q4_K_S", q8_vk.decode, q4_vk.decode)
	lora_models_cross_backend(t, "LFM3 Q8_0 prefill", q8_cpu.prefill, q8_vk.prefill)
	lora_models_cross_backend(t, "LFM3 Q8_0 decode", q8_cpu.decode, q8_vk.decode)

	verify_vk, verify_vk_ok := lora_models_verify_window(t, gpu, window)
	if testing.expect(t, verify_vk_ok, "LFM3 Vulkan verify window") {
		fmt.printfln("LFM3 Vulkan Q8_0 verify window max diff %.3g", verify_vk)
		testing.expectf(t, verify_vk <= 5e-2, "LFM3 Vulkan verify window max diff %.3g", verify_vk)
	}
	lfm3_lora_models_spec_rollback(t, gpu, engine, prompt, "LFM3 Vulkan Q8_0 spec rollback")

	lora_models_load_must_fail(t, gpu, q4_path, 0, "LFM3 Vulkan zero-scale swap")
	if wrong_path != "" {
		lora_models_load_must_fail(t, gpu, wrong_path, 1, "LFM3 Vulkan wrong-arch swap")
	}
	testing.expect(t, session_on_gpu(gpu), "failed swap must keep the Vulkan backend")
	rollback_vk := lora_models_prefill(gpu, prompt)
	lora_models_expect_close(t, "LFM3 Vulkan rollback keeps Q8_0", rollback_vk, q8_vk.prefill, 1e-4)
	delete(rollback_vk)
	if lora_models_load(t, gpu, q4_path, "LFM3 Vulkan swap back to Q4_K_S") {
		back_vk := lora_models_prefill(gpu, prompt)
		lora_models_expect_close(t, "LFM3 Vulkan swap back to Q4_K_S", back_vk, q4_vk.prefill, 1e-4)
		delete(back_vk)
	}
	if unload_failure := session_lora_unload(gpu); unload_failure != "" {
		testing.expectf(t, false, "LFM3 Vulkan unload: %s", unload_failure)
		delete(unload_failure, runtime.heap_allocator())
	}
	base_again_vk := lora_models_prefill(gpu, prompt)
	lora_models_expect_close(t, "LFM3 Vulkan unload restores base", base_again_vk, base_vk.prefill, 1e-4)
	delete(base_again_vk)
	lora_models_cross_backend(t, "LFM3 base prefill", base_cpu.prefill, base_vk.prefill)
	if gpu_mapped_ok {
		gpu_mapped_after, after_ok := lora_models_file_digest(gpu)
		testing.expect(t, after_ok && gpu_mapped_after == gpu_mapped_before, "LFM3 Vulkan base file bytes changed")
	}
	if weight_ok {
		weight_digest_after, after_ok := lora_models_buffer_digest(&engine.exec.ctx, &engine.exec.weight_buffer)
		testing.expect(
			t, after_ok && weight_digest_after == weight_digest_before,
			"LFM3 Vulkan base weight buffer bytes changed",
		)
	}
}

@(test)
qwen4_quantized_lora_real_adapters_cpu_and_vk :: proc(t: ^testing.T) {
	base := modeldir.resolve(LORA_MODELS_QWEN4_BASE)
	q4_path := modeldir.resolve(LORA_MODELS_QWEN4_Q4)
	q8_path := modeldir.resolve(LORA_MODELS_QWEN4_Q8)
	wrong_path := modeldir.resolve(LORA_MODELS_LFM3_Q4)
	if base == "" || q4_path == "" || q8_path == "" {
		return
	}
	prompt := []i32{100, 101, 102}
	prefix := []i32{100, 101}
	verify_tokens := []i32{103, 104}
	window := []i32{100, 101, 102, 103}

	// --- CPU: base -> Q4_K_S -> zero scale -> Q8_0 -> rollback -> unload ---
	cpu, cpu_opened := open_session(base, LORA_MODELS_CTX, 8, .Cpu, .Performance, false)
	if !testing.expect(t, cpu_opened, "Qwen4 CPU base session must open") {
		return
	}
	defer destroy_session(cpu)
	base_cpu, base_cpu_ok := lora_models_capture(t, cpu, prompt)
	if !testing.expect(t, base_cpu_ok) {
		return
	}
	defer lora_models_capture_destroy(&base_cpu)
	mapped_before, mapped_ok := lora_models_file_digest(cpu)

	if !lora_models_load(t, cpu, q4_path, "Qwen4 CPU Q4_K_S") {
		return
	}
	q4_cpu, q4_cpu_ok := lora_models_capture(t, cpu, prompt)
	if !testing.expect(t, q4_cpu_ok) {
		return
	}
	defer lora_models_capture_destroy(&q4_cpu)
	lora_models_expect_finite(t, "Qwen4 CPU Q4_K_S prefill", q4_cpu.prefill)
	lora_models_expect_changed(t, "Qwen4 CPU Q4_K_S prefill vs base", q4_cpu.prefill, base_cpu.prefill)
	lora_models_expect_changed(t, "Qwen4 CPU Q4_K_S decode vs base", q4_cpu.decode, base_cpu.decode)

	saved_user_scale := cpu.lora.user_scale
	cpu.lora.user_scale = 0
	zero_cpu := lora_models_prefill(cpu, prompt)
	cpu.lora.user_scale = saved_user_scale
	defer delete(zero_cpu)
	lora_models_expect_close(t, "Qwen4 CPU zero scale", zero_cpu, base_cpu.prefill, 1e-4)

	if !lora_models_load(t, cpu, q8_path, "Qwen4 CPU Q8_0") {
		return
	}
	q8_cpu, q8_cpu_ok := lora_models_capture(t, cpu, prompt)
	if !testing.expect(t, q8_cpu_ok) {
		return
	}
	defer lora_models_capture_destroy(&q8_cpu)
	lora_models_expect_finite(t, "Qwen4 CPU Q8_0 prefill", q8_cpu.prefill)
	lora_models_expect_changed(t, "Qwen4 CPU Q8_0 prefill vs base", q8_cpu.prefill, base_cpu.prefill)
	lora_models_expect_changed(t, "Qwen4 CPU Q8_0 decode vs Q4_K_S", q8_cpu.decode, q4_cpu.decode)
	lora_models_load_must_fail(t, cpu, q4_path, 0, "Qwen4 CPU zero-scale swap")
	if wrong_path != "" {
		lora_models_load_must_fail(t, cpu, wrong_path, 1, "Qwen4 CPU wrong-arch swap")
	}
	rollback_cpu := lora_models_prefill(cpu, prompt)
	lora_models_expect_close(t, "Qwen4 CPU rollback keeps Q8_0", rollback_cpu, q8_cpu.prefill, 1e-4)
	delete(rollback_cpu)
	verify_cpu, verify_cpu_ok := lora_models_verify_window(t, cpu, window)
	if testing.expect(t, verify_cpu_ok, "Qwen4 CPU verify window") {
		fmt.printfln("Qwen4 CPU Q8_0 verify window max diff %.3g", verify_cpu)
		testing.expectf(t, verify_cpu <= 5e-2, "Qwen4 CPU verify window max diff %.3g", verify_cpu)
	}
	if lora_models_load(t, cpu, q4_path, "Qwen4 CPU swap back to Q4_K_S") {
		back_cpu := lora_models_prefill(cpu, prompt)
		lora_models_expect_close(t, "Qwen4 CPU swap back to Q4_K_S", back_cpu, q4_cpu.prefill, 1e-4)
		delete(back_cpu)
	}
	if unload_failure := session_lora_unload(cpu); unload_failure != "" {
		testing.expectf(t, false, "Qwen4 CPU unload: %s", unload_failure)
		delete(unload_failure, runtime.heap_allocator())
	}
	base_again_cpu := lora_models_prefill(cpu, prompt)
	lora_models_expect_close(t, "Qwen4 CPU unload restores base", base_again_cpu, base_cpu.prefill, 1e-4)
	delete(base_again_cpu)
	if mapped_ok {
		mapped_after, after_ok := lora_models_file_digest(cpu)
		testing.expect(t, after_ok && mapped_after == mapped_before, "Qwen4 CPU base file bytes changed")
	}
	destroy_session(cpu)
	cpu = nil

	// --- Vulkan: base -> Q4_K_S -> zero scale rejection -> Q8_0 -> verify/rollback -> unload ---
	gpu, gpu_opened := open_session(base, LORA_MODELS_CTX, 8, .Vk, .Performance, false)
	if !testing.expect(t, gpu_opened, "Qwen4 Vulkan base session must open") {
		return
	}
	defer destroy_session(gpu)
	engine, on_vk := gpu.engine.(^Qwen4_Vk_Engine)
	if !testing.expect(t, on_vk, "Qwen4 must run on the Vulkan backend") {
		return
	}
	if !testing.expect(t, engine.exec.trunk_enabled, "Qwen4 Vulkan LoRA requires the GPU dense trunk") {
		return
	}
	// Expert residency changes which experts run on CPU vs GPU and therefore
	// small rounding differences; freeze it so swap and rollback comparisons
	// measure the adapter path rather than a residency change.
	model.qwen4_vk_hybrid_set_freeze_promotions(&engine.exec, true)
	base_vk, base_vk_ok := lora_models_capture(t, gpu, prompt)
	if !testing.expect(t, base_vk_ok) {
		return
	}
	defer lora_models_capture_destroy(&base_vk)
	lora_models_cross_backend(
		t, "Qwen4 base decode", base_cpu.decode, base_vk.decode, minimum_cosine = 0.985, maximum_diff = 2.5,
	)
	gpu_mapped_before, gpu_mapped_ok := lora_models_file_digest(gpu)
	gpu_digest_before, gpu_digest_ok := lora_models_qwen4_gpu_digest(engine)

	if !lora_models_load(t, gpu, q4_path, "Qwen4 Vulkan Q4_K_S") {
		return
	}
	testing.expect(t, engine.exec.lora.pair_count > 0, "Q4_K_S must upload GPU LoRA pairs")
	testing.expect(t, session_on_gpu(gpu), "LoRA must not move the session to CPU")
	q4_vk, q4_vk_ok := lora_models_capture(t, gpu, prompt)
	if !testing.expect(t, q4_vk_ok) {
		return
	}
	defer lora_models_capture_destroy(&q4_vk)
	lora_models_expect_finite(t, "Qwen4 Vulkan Q4_K_S prefill", q4_vk.prefill)
	lora_models_expect_changed(t, "Qwen4 Vulkan Q4_K_S prefill vs base", q4_vk.prefill, base_vk.prefill)
	lora_models_expect_changed(t, "Qwen4 Vulkan Q4_K_S decode vs base", q4_vk.decode, base_vk.decode)
	lora_models_cross_backend(t, "Qwen4 Q4_K_S prefill", q4_cpu.prefill, q4_vk.prefill)
	lora_models_cross_backend(
		t, "Qwen4 Q4_K_S decode", q4_cpu.decode, q4_vk.decode, minimum_cosine = 0.985, maximum_diff = 2.5,
	)

	// Scale zero is rejected at the runtime API; the active adapter stays intact.
	lora_models_load_must_fail(t, gpu, q8_path, 0, "Qwen4 Vulkan zero-scale swap")
	testing.expect(t, session_on_gpu(gpu), "zero-scale rejection must keep Vulkan")
	zero_rejected := lora_models_prefill(gpu, prompt)
	lora_models_expect_close(t, "Qwen4 Vulkan zero-scale rejection", zero_rejected, q4_vk.prefill, 1e-4)
	delete(zero_rejected)

	if !lora_models_load(t, gpu, q8_path, "Qwen4 Vulkan Q8_0") {
		return
	}
	testing.expect(t, engine.exec.lora.pair_count > 0, "Q8_0 must upload GPU LoRA pairs")
	testing.expect(t, session_on_gpu(gpu), "Q8_0 swap must keep the Vulkan backend")
	q8_vk, q8_vk_ok := lora_models_capture(t, gpu, prompt)
	if !testing.expect(t, q8_vk_ok) {
		return
	}
	defer lora_models_capture_destroy(&q8_vk)
	lora_models_expect_finite(t, "Qwen4 Vulkan Q8_0 prefill", q8_vk.prefill)
	lora_models_expect_changed(t, "Qwen4 Vulkan Q8_0 prefill vs base", q8_vk.prefill, base_vk.prefill)
	lora_models_expect_changed(t, "Qwen4 Vulkan Q8_0 decode vs Q4_K_S", q8_vk.decode, q4_vk.decode)
	lora_models_cross_backend(t, "Qwen4 Q8_0 prefill", q8_cpu.prefill, q8_vk.prefill)
	lora_models_cross_backend(
		t, "Qwen4 Q8_0 decode", q8_cpu.decode, q8_vk.decode, minimum_cosine = 0.985, maximum_diff = 2.5,
	)

	verify_vk, verify_vk_ok := lora_models_verify_window(t, gpu, window)
	if testing.expect(t, verify_vk_ok, "Qwen4 Vulkan verify window") {
		fmt.printfln("Qwen4 Vulkan Q8_0 verify window max diff %.3g", verify_vk)
		testing.expectf(t, verify_vk <= 5e-2, "Qwen4 Vulkan verify window max diff %.3g", verify_vk)
	}
	qwen4_lora_models_verify_rollback(t, gpu, engine, prefix, verify_tokens, "Qwen4 Vulkan Q8_0")

	lora_models_load_must_fail(t, gpu, q4_path, 0, "Qwen4 Vulkan zero-scale swap after Q8_0")
	if wrong_path != "" {
		lora_models_load_must_fail(t, gpu, wrong_path, 1, "Qwen4 Vulkan wrong-arch swap")
	}
	testing.expect(t, session_on_gpu(gpu), "failed swap must keep the Vulkan backend")
	rollback_vk := lora_models_prefill(gpu, prompt)
	lora_models_expect_close(t, "Qwen4 Vulkan rollback keeps Q8_0", rollback_vk, q8_vk.prefill, 1e-4)
	delete(rollback_vk)
	if lora_models_load(t, gpu, q4_path, "Qwen4 Vulkan swap back to Q4_K_S") {
		back_vk := lora_models_prefill(gpu, prompt)
		lora_models_expect_close(t, "Qwen4 Vulkan swap back to Q4_K_S", back_vk, q4_vk.prefill, 1e-4)
		delete(back_vk)
	}
	if unload_failure := session_lora_unload(gpu); unload_failure != "" {
		testing.expectf(t, false, "Qwen4 Vulkan unload: %s", unload_failure)
		delete(unload_failure, runtime.heap_allocator())
	}
	base_again_vk := lora_models_prefill(gpu, prompt)
	lora_models_expect_close(t, "Qwen4 Vulkan unload restores base", base_again_vk, base_vk.prefill, 1e-4)
	delete(base_again_vk)
	lora_models_cross_backend(t, "Qwen4 base prefill", base_cpu.prefill, base_vk.prefill)
	if gpu_mapped_ok {
		gpu_mapped_after, after_ok := lora_models_file_digest(gpu)
		testing.expect(t, after_ok && gpu_mapped_after == gpu_mapped_before, "Qwen4 Vulkan base file bytes changed")
	}
	if gpu_digest_ok {
		gpu_digest_after, after_ok := lora_models_qwen4_gpu_digest(engine)
		testing.expect(
			t, after_ok && gpu_digest_after == gpu_digest_before,
			"Qwen4 Vulkan base weight bytes changed",
		)
	}
}
