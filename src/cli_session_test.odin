package main

import "core:testing"
import "model"

// A Balanced run asks for a low GPU queue priority in the resource profile; the
// Qwen4 Vulkan path must carry that flag into the executor options instead of
// dropping it on the way.
@(test)
qwen4_vk_exec_options_keep_low_priority :: proc(t: ^testing.T) {
	balanced := qwen4_vk_exec_options(1 << 30, 6, false, true)
	testing.expect(
		t,
		balanced.low_priority,
		"a balanced Qwen4 run must keep the low queue priority",
	)
	testing.expect_value(t, balanced.vram_total_bytes, u64(1 << 30))
	testing.expect_value(t, balanced.cpu_threads, 6)
	testing.expect(t, !balanced.profile, "profile stays off unless --profile-vk is given")
}

// The performance profile takes the whole machine, so it must not ask for the
// low priority queue.
@(test)
qwen4_vk_exec_options_drop_low_priority_for_performance :: proc(t: ^testing.T) {
	performance := qwen4_vk_exec_options(2 << 30, 12, true, false)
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
	options := qwen4_vk_exec_options(1 << 30, 4, false, true)
	testing.expect(t, options.residency_profile == nil)
	testing.expect_value(t, options.profile_path, "")
	testing.expect(t, !options.freeze_promotions)
	testing.expect_value(t, options.reserved_vram_bytes, u64(0))
	testing.expect_value(t, options.slab_limit, 0)
}
@(test)
qwen4_vk_prefill_chunk_follows_profile :: proc(t: ^testing.T) {
	engine := new(Qwen4_Vk_Engine)
	defer free(engine)
	session := Session{
		engine = engine,
		exec_profile = .Balanced,
		gpu_submit_tokens = model.BALANCED_GPU_SUBMIT_TOKENS,
	}
	testing.expect_value(t, session_prefill_chunk(&session), model.BALANCED_GPU_SUBMIT_TOKENS)

	session.exec_profile = .Performance
	session.gpu_submit_tokens = 0
	testing.expect_value(t, session_prefill_chunk(&session), PREFILL_CHUNK)
}
