package main

import "core:testing"
import model "./model"

@(test)
serve_repeated_forward_failure_discards_checkpoint :: proc(t: ^testing.T) {
	engine := new(Lfm3_Vk_Engine)
	defer free(engine)
	engine.exec.kernels_ready = true
	session := Session{engine = engine}
	state := Serve_State{session = &session}
	defer delete(state.cached)
	for _ in 0 ..< 16 {
		append(&state.cached, 1, 2)
		state.checkpoint.valid = true
		engine.exec.submission_failed = true
		_, _, failure := serve_decode_token(&session, 1, 2, false)
		testing.expect_value(t, failure, model.lfm3_vk_error_string(.Submit_Failed))
		job := Serve_Job{allocator = context.allocator}
		serve_forward_failure(&state, &job, "decode", 2, failure)
		testing.expect(t, job.status == .Internal_Server_Error && len(job.body) > 0)
		delete(job.body)
		testing.expect(t, len(state.cached) == 0 && !state.checkpoint.valid)
		job = Serve_Job{allocator = context.allocator}
		serve_run(&state, &job)
		testing.expect(t, job.status == .Service_Unavailable)
		delete(job.body)
		engine.exec.submission_failed = false
		testing.expect_value(t, session_submission_failure(&session), "")
		engine.exec.recorded_pos = 2
		testing.expect_value(t, serve_reset(&session), "")
		testing.expect_value(t, engine.exec.recorded_pos, 0)
	}
}

@(test)
serve_qwen4_fault_prevents_prefill :: proc(t: ^testing.T) {
	engine := new(Qwen4_Vk_Engine)
	defer free(engine)
	session := Session{engine = engine}
	state := Serve_State{session = &session}
	defer delete(state.cached)
	engine.exec.ctx.wait_error = .Submit_Timed_Out
	for _ in 0 ..< 2 {
		append(&state.cached, 1)
		state.checkpoint.valid = true
		job := Serve_Job{allocator = context.allocator}
		serve_run(&state, &job)
		testing.expect(t, job.status == .Service_Unavailable)
		testing.expect(t, len(state.cached) == 0 && !state.checkpoint.valid)
		delete(job.body)
		engine.exec.ctx.wait_error = .None
		engine.exec.ctx.device_lost = true
	}
}

@(test)
serve_watchdog_returns_errors :: proc(t: ^testing.T) {
	options := run_options(nil)
	defer options_destroy(&options)
	testing.expect(t, session_watchdog(session_options(&options)) == fail_gpu_watchdog)
	testing.expect(t, session_watchdog(serve_session_options(&options)) == nil)
}

@(test)
serve_lfm3_submission_failure_is_not_fatal :: proc(t: ^testing.T) {
	engine := new(Lfm3_Vk_Engine)
	defer free(engine)
	engine.exec.kernels_ready = true
	engine.exec.submission_failed = true
	session := Session{engine = engine}
	state := Serve_State{session = &session}
	defer delete(state.cached)
	expected := model.lfm3_vk_error_string(.Submit_Failed)
	prompt := []i32{1, 2}
	_, _, reset_failure := serve_prefill(&state, prompt)
	testing.expect_value(t, reset_failure, expected)
	append(&state.cached, prompt[0])
	_, reused, prefill_failure := serve_prefill(&state, prompt)
	testing.expect_value(t, reused, 1)
	testing.expect_value(t, prefill_failure, expected)
	testing.expect_value(t, len(state.cached), 0)
	for greedy in ([2]bool{false, true}) {
		logits, pending, failure := serve_decode_token(&session, 1, 0, greedy)
		testing.expect_value(t, failure, expected)
		testing.expect_value(t, pending, i32(-1))
		testing.expect(t, logits == nil)
	}
}

@(test)
model_arch_follows_the_gguf_architecture :: proc(t: ^testing.T) {
	arch, ok := model_arch_from_architecture(model.LFM3_ARCHITECTURE)
	testing.expect(t, ok, "lfm3 must be a known architecture")
	testing.expect_value(t, arch, Model_Arch.Lfm3)

	for name in ([]string{"inkling2", "inkling2_loop"}) {
		arch, ok = model_arch_from_architecture(name)
		testing.expect(t, ok && arch == .Inkling2)
	}

	arch, ok = model_arch_from_architecture("qwen4")
	testing.expect(t, ok, "qwen4 must be a known architecture")
	testing.expect_value(t, arch, Model_Arch.Qwen4)

	// The Qwen4 loader accepts the family prefix, so dispatch must too.
	arch, ok = model_arch_from_architecture("qwen3next")
	testing.expect(t, ok)
	testing.expect_value(t, arch, Model_Arch.Qwen4)

	_, ok = model_arch_from_architecture("llama")
	testing.expect(t, !ok, "an unknown architecture must be rejected")
}

@(test)
inkling2_cpu_session_vocabulary :: proc(t: ^testing.T) {
	session := Session{arch = .Inkling2}
	session.inkling2.cfg.n_vocab_padded = 201024
	session.inkling2.cfg.n_vocab_unpadded = 200058
	testing.expect_value(t, session_vocab_size(&session), 200058)
	testing.expect(t, model.inkling2_backend_select(.Auto).backend == .Cpu)
	testing.expect(t, model.inkling2_backend_select(.Cpu).backend == .Cpu)
	testing.expect(t, model.inkling2_backend_select(.Vulkan).backend == .None)
	testing.expect(t, cache_types_error(.Inkling2, {cache_type_k = .F16, cache_type_v = .Q4_0}) == "")
	testing.expect(t, cache_types_error(.Inkling2, {cache_type_v = .BF16}) != "")
}

@(test)
session_resource_limits :: proc(t: ^testing.T) {
	allowed := []string{VRAM_LIMIT_OPTION, RAM_LIMIT_OPTION}
	options := options_parse([]string{"--vram-limit-mib", "4096", "--ram-limit-mib=8192"}, allowed)
	defer options_destroy(&options)
	limits := session_options(&options)
	testing.expect_value(t, limits.vram_limit_bytes, u64(4) << 30)
	testing.expect_value(t, limits.ram_limit_bytes, u64(8) << 30)
	defaults := options_parse([]string{"--ram-limit-mib", "0"}, allowed)
	defer options_destroy(&defaults)
	testing.expect_value(t, session_options(&defaults).vram_limit_bytes, u64(0))
	testing.expect_value(t, session_options(&defaults).ram_limit_bytes, u64(0))
}

@(test)
qwen4_vk_budget_comes_from_os_profile :: proc(t: ^testing.T) {
	// An idle 8 GiB card under the Balanced profile yields the 6.5 GiB
	// total-use ceiling as the budget the hybrid init must receive, which is the
	// known-safe value, not the 4600 MiB device cap it used before plumbing.
	snap := model.Linux_Resource_Snapshot {
		mem_total_bytes     = u64(16) << 30,
		mem_available_bytes = u64(12) << 30,
		vram_total_bytes    = u64(8) << 30,
		vram_used_bytes     = 0,
		physical_cores      = 8,
		logical_cores       = 16,
	}
	budget := model.os_profile_compute_budget(.Balanced, snap)
	ceiling := u64(8) << 30 - model.BALANCED_VRAM_MARGIN_BYTES - model.BALANCED_VRAM_SLACK_BYTES
	testing.expect_value(t, budget.vram_budget_bytes, ceiling)
	testing.expect(t, budget.vram_budget_bytes > model.QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES,
		"OS budget must exceed the old 4600 MiB cap")

	// And the layout derived from that budget sizes more slabs than the cap.
	before := model.residency_layout_for({
		dense_vram_bytes  = 2_500 << 20,
		kv_ssm_vram_bytes = 256 << 20,
		expert_slab_bytes = 1_900_000,
		total_experts     = 40 * 256,
		vram_budget_bytes = model.QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES,
	})
	after := model.residency_layout_for({
		dense_vram_bytes  = 2_500 << 20,
		kv_ssm_vram_bytes = 256 << 20,
		expert_slab_bytes = 1_900_000,
		total_experts     = 40 * 256,
		vram_budget_bytes = budget.vram_budget_bytes,
	})
	testing.expect(t, after.total_slabs > before.total_slabs, "larger budget must fit more slabs")
}

@(test)
qwen4_vk_budget_separates_unknown_vram_from_a_full_card :: proc(t: ^testing.T) {
	unknown := model.Resource_Budget{vram_budget_bytes = 0, vram_known = false}
	testing.expect_value(t, qwen4_vk_vram_budget_for(unknown), u64(0))

	full := model.Resource_Budget{vram_budget_bytes = 0, vram_known = true}
	testing.expect(
		t,
		qwen4_vk_vram_budget_for(full) == QWEN4_HYBRID_MIN_EXPLICIT_VRAM_BYTES,
		"a measured empty card must not fall back to auto-detection",
	)

	sized := model.Resource_Budget{vram_budget_bytes = u64(7) << 30, vram_known = true}
	testing.expect_value(t, qwen4_vk_vram_budget_for(sized), u64(7) << 30)
}

@(test)
qwen4_sessions_label_their_backend_and_vocabulary :: proc(t: ^testing.T) {
	gpu := new(Qwen4_Vk_Engine)
	defer free(gpu)
	session := Session {
		arch   = .Qwen4,
		qwen4  = {cfg = {vocab_size = 248_320}},
		engine = gpu,
	}
	testing.expect_value(t, session_device_name(&session), "vk")
	testing.expect(t, session_on_gpu(&session))
	testing.expect_value(t, session_vocab_size(&session), 248_320)
	testing.expect_value(t, session_prefill_chunk(&session), model.qwen4_vk_hybrid_prefill_chunk(&gpu.exec))

	cpu := new(Qwen4_Cpu_Engine)
	defer free(cpu)
	session.engine = cpu
	testing.expect_value(t, session_device_name(&session), "cpu")
	testing.expect(t, !session_on_gpu(&session))
}
