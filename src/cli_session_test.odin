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
