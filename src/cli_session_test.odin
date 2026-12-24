package main

import "core:testing"
import gguf "./gguf"
import model "./model"
import quant "./quant"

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
cache_options_are_independent :: proc(t: ^testing.T) {
	defaults := run_options(nil)
	defer options_destroy(&defaults)
	testing.expect_value(t, session_options(&defaults), Session_Options{})
	testing.expect_value(t, cache_types_error(.Qwen4, Session_Options{}), "")
	names := [quant.KV_Cache_Type]string{
		.Auto = "", .F32 = "F32", .F16 = "F16", .BF16 = "bF16", .Q8_0 = "Q8_0",
		.Q4_0 = "Q4_0", .Q4_1 = "q4_1", .Q5_0 = "Q5_0", .Q5_1 = "q5_1", .IQ4_NL = "iQ4_nL",
	}
	for name, dtype in names {
		if dtype == .Auto {
			continue
		}
		options := run_options([]string{"--chat", "--cache-type-k", name})
		defer options_destroy(&options)
		selected := session_options(&options)
		testing.expect_value(t, selected.cache_type_k, dtype)
		testing.expect_value(t, selected.cache_type_v, quant.KV_Cache_Type.Auto)
		testing.expect_value(t, cache_types_error(.Lfm3, selected), "")
		testing.expect_value(t, cache_types_error(.Lfm3, Session_Options{cache_type_k = .F16, cache_type_v = dtype}), "")
		testing.expect_value(t, cache_types_error(.Qwen4, selected) == "", dtype == .F16)
		testing.expect_value(t, cache_types_error(.Qwen4, Session_Options{cache_type_v = dtype}) == "", dtype == .F16)
	}
	for invalid in ([]string{"", "auto", "q4_k", "q8", "f32x"}) {
		_, ok := quant.parse_kv_cache_type(invalid)
		testing.expect(t, !ok)
	}
}

@(test)
backend_request_mixed_lfm3 :: proc(t: ^testing.T) {
	info: gguf.Tensor
	weights := model.LFM3_Weights {
		token_embd = {info = &info, dtype = .Q8_0},
		output = {info = &info, dtype = .F8_E4M3},
	}
	testing.expect_value(t, model.lfm3_backend_select(&weights, backend_request(.Auto)).backend, model.Backend.Vulkan)
	testing.expect_value(t, model.lfm3_backend_select(&weights, backend_request(.Vk)).backend, model.Backend.Vulkan)
	testing.expect_value(t, model.lfm3_backend_select(&weights, backend_request(.Cpu)).backend, model.Backend.Cpu)
}

@(test)
qwen4_prefetch_router_flag :: proc(t: ^testing.T) {
	previous := cli_prefetch_router_q8
	accuracy := cli_accuracy
	defer {
		cli_prefetch_router_q8 = previous
		cli_accuracy = accuracy
	}
	allowed := []string{PREFETCH_ROUTER_Q8_OPTION, FREEZE_RESIDENCY_OPTION}
	options := options_parse([]string{"--prefetch-router-q8", "model.gguf"}, allowed)
	testing.expect_value(t, len(options.positional), 1)
	testing.expect_value(t, cli_accuracy, Accuracy.Exact)
	testing.expect(t, cli_prefetch_router_q8 == !freeze_residency_requested(&options))
	options_destroy(&options)
	disabled := [][]string{{"--prefetch-router-q8", "--freeze-residency"}, {"--prefetch-router-q8=off"}, {}}
	for args in disabled {
		parsed := options_parse(args, allowed)
		testing.expect(t, !cli_prefetch_router_q8)
		options_destroy(&parsed)
	}
}

// A Balanced run asks for a low GPU queue priority in the resource profile; the
// Qwen4 Vulkan path must carry that flag into the executor options instead of
// dropping it on the way.
@(test)
qwen4_vk_exec_options_keep_low_priority :: proc(t: ^testing.T) {
	balanced := qwen4_vk_exec_options(1 << 30, 6, false, true, .Exact)
	testing.expect(
		t,
		balanced.low_priority,
		"a balanced Qwen4 run must keep the low queue priority",
	)
	testing.expect_value(t, balanced.vram_total_bytes, u64(1 << 30))
	testing.expect_value(t, balanced.cpu_threads, 6)
	testing.expect(t, !balanced.profile, "profile stays off unless --profile-vk is given")
	testing.expect(t, !balanced.quantized_router, "exact accuracy keeps the F32 gate router")
}

// The performance profile takes the whole machine, so it must not ask for the
// low priority queue.
@(test)
qwen4_vk_exec_options_drop_low_priority_for_performance :: proc(t: ^testing.T) {
	performance := qwen4_vk_exec_options(2 << 30, 12, true, false, .Exact)
	testing.expect(
		t,
		!performance.low_priority,
		"a performance run must keep the default queue priority",
	)
	testing.expect(t, performance.profile)
}

// The residency warm-start fields are the caller's job: the helper leaves them
// empty so a caller that has no saved profile cannot hand over a dangling one.
@(test)
qwen4_vk_exec_options_leave_residency_to_the_caller :: proc(t: ^testing.T) {
	options := qwen4_vk_exec_options(1 << 30, 4, false, true, .Exact)
	testing.expect(t, options.residency_profile == nil)
	testing.expect_value(t, options.profile_path, "")
	testing.expect(t, !options.freeze_promotions)
	testing.expect_value(t, options.reserved_vram_bytes, u64(0))
	testing.expect_value(t, options.slab_limit, 0)
}

// `--accuracy fast` must reach the executor as its opt-in Q8_0 router; `exact`
// must leave the executor on the F32 gate projection.
@(test)
qwen4_vk_exec_options_wire_the_router_accuracy :: proc(t: ^testing.T) {
	exact := qwen4_vk_exec_options(1 << 30, 4, false, true, .Exact)
	testing.expect(t, !exact.quantized_router)

	fast := qwen4_vk_exec_options(1 << 30, 4, false, true, .Fast)
	testing.expect(t, fast.quantized_router, "fast accuracy must enable the Q8_0 router")

	// Omitting the argument keeps the default exact mode.
	defaulted := qwen4_vk_exec_options(1 << 30, 4, false, true)
	testing.expect(t, !defaulted.quantized_router)
}

@(test)
qwen4_vk_prefill_chunk_follows_executor_profile :: proc(t: ^testing.T) {
	// The Qwen4 Vulkan executor sizes its own prefill scratch from the
	// profile it was created with, and the CLI hands it batches of that size.
	engine := new(Qwen4_Vk_Engine)
	defer free(engine)
	session := Session{
		engine = engine,
		exec_profile = .Balanced,
	}
	engine.exec.ctx.low_priority = true
	testing.expect_value(t, session_prefill_chunk(&session), model.QWEN4_VK_HYBRID_BATCH_BALANCED_TOKENS)

	session.exec_profile = .Performance
	engine.exec.ctx.low_priority = false
	testing.expect_value(t, session_prefill_chunk(&session), model.QWEN4_VK_HYBRID_BATCH_MAX_TOKENS)
}

// The CLI device choice and the model's backend request must stay in step, so a
// `--device vk` run never falls back and `--device cpu` never touches Vulkan.
@(test)
backend_request_follows_device :: proc(t: ^testing.T) {
	testing.expect_value(t, backend_request(.Auto), model.Backend_Request.Auto)
	testing.expect_value(t, backend_request(.Vk), model.Backend_Request.Vulkan)
	testing.expect_value(t, backend_request(.Cpu), model.Backend_Request.Cpu)
	testing.expect_value(t, device_option_name(.Vk), "--device vk")
}
