package vk

import "core:fmt"
import "core:slice"
import "core:testing"
import "vendor:vulkan"

// Runs a predicated vec_add on the compute queue. When `gpu_written` is set, a
// first command buffer in the same batch writes the predicate with vec_add
// (2 * `predicate_value`); otherwise the host writes it. Returns the gated
// output's first element, or -1 when the test cannot run.
@(private)
run_conditional_vec_add :: proc(t: ^testing.T, predicate_value: f32, gpu_written: bool) -> f32 {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return -1
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.conditional_rendering {
		fmt.println("skipping GPU test: no conditional rendering")
		return -1
	}
	shader, shader_err := load_shader("lfm3_vec_add.spv")
	if shader_err != .None {
		fmt.printfln("skipping GPU test: %s; run `mise run shaders` first", vk_error_string(shader_err))
		return -1
	}
	defer destroy_shader(&shader)
	pipeline, pipeline_err := create_compute_pipeline(&ctx, shader.words, 3, size_of(u32))
	if !testing.expect_value(t, pipeline_err, Vk_Error.None) {
		return -1
	}
	defer destroy_compute_pipeline(&ctx, &pipeline)
	writer_set, writer_set_err := allocate_descriptor_set(&ctx, &pipeline)
	gated_set, gated_set_err := allocate_descriptor_set(&ctx, &pipeline)
	if !testing.expect_value(t, writer_set_err, Vk_Error.None) || !testing.expect_value(t, gated_set_err, Vk_Error.None) {
		return -1
	}

	N :: VEC_ADD_LOCAL_SIZE
	buffers: [4]Buffer
	defer for &buffer in buffers {
		destroy_buffer(&ctx, &buffer)
	}
	errs: [4]Vk_Error
	buffers[0], errs[0] = create_buffer(&ctx, N*size_of(f32), .Host_Visible) // a
	buffers[1], errs[1] = create_buffer(&ctx, N*size_of(f32), .Host_Visible) // b
	buffers[2], errs[2] = create_buffer(&ctx, N*size_of(f32), .Host_Visible) // gated output
	buffers[3], errs[3] = create_buffer(&ctx, N*size_of(f32), .Host_Visible, {.STORAGE_BUFFER, .CONDITIONAL_RENDERING_EXT})
	for err in errs {
		if !testing.expect_value(t, err, Vk_Error.None) {
			return -1
		}
	}
	a := slice.from_ptr((^f32)(buffers[0].mapped), N)
	b := slice.from_ptr((^f32)(buffers[1].mapped), N)
	out := slice.from_ptr((^f32)(buffers[2].mapped), N)
	predicate := slice.from_ptr((^f32)(buffers[3].mapped), N)
	for i in 0 ..< N {
		a[i] = 2
		b[i] = 3
		out[i] = 0
		predicate[i] = gpu_written ? 1 - predicate_value : predicate_value
	}

	writer, gated: Command_Resources
	defer destroy_command_resources(&ctx, &writer)
	defer destroy_command_resources(&ctx, &gated)
	count := u32(N)
	if gpu_written {
		command, err := cmd_begin_reuse(&ctx, &writer)
		if !testing.expect_value(t, err, Vk_Error.None) {
			return -1
		}
		cmd_bind_pipeline(&command, &pipeline)
		// predicate = a + a = 2 * predicate_value, written by a shader.
		for i in 0 ..< N {
			a[i] = predicate_value
		}
		testing.expect_value(t, cmd_bind_buffers(&command, writer_set, []^Buffer{&buffers[0], &buffers[0], &buffers[3]}), Vk_Error.None)
		cmd_push_constants(&command, &pipeline, &count, size_of(count))
		cmd_dispatch(&command, 1)
		testing.expect_value(t, cmd_end_reuse(&ctx, &command, &writer), Vk_Error.None)
	}
	command, err := cmd_begin_reuse(&ctx, &gated)
	if !testing.expect_value(t, err, Vk_Error.None) {
		return -1
	}
	cmd_barrier_to_conditional(&command)
	cmd_begin_conditional(&command, &buffers[3], 0)
	cmd_bind_pipeline(&command, &pipeline)
	// The gated dispatch adds b to itself: out = 3 + 3 = 6 when it runs.
	testing.expect_value(t, cmd_bind_buffers(&command, gated_set, []^Buffer{&buffers[1], &buffers[1], &buffers[2]}), Vk_Error.None)
	cmd_push_constants(&command, &pipeline, &count, size_of(count))
	cmd_dispatch(&command, 1)
	cmd_end_conditional(&command)
	cmd_barrier_host_read(&command)
	testing.expect_value(t, cmd_end_reuse(&ctx, &command, &gated), Vk_Error.None)

	chain: [2]vulkan.CommandBuffer
	chain_len := 0
	if gpu_written {
		chain[chain_len] = writer.buffer
		chain_len += 1
	}
	chain[chain_len] = gated.buffer
	chain_len += 1
	if !testing.expect_value(t, cmd_submit_reuse_chain(&ctx, chain[:chain_len], &gated), Vk_Error.None) {
		return -1
	}
	if !testing.expect_value(t, cmd_wait_reuse(&ctx, &gated), Vk_Error.None) {
		return -1
	}
	if gpu_written {
		testing.expect_value(t, predicate[0], 2*predicate_value)
	}
	for value in out[1:] {
		testing.expect_value(t, value, out[0])
	}
	return out[0]
}

@(test)
test_conditional_dispatch_host_predicate :: proc(t: ^testing.T) {
	if got := run_conditional_vec_add(t, 0, false); got >= 0 {
		testing.expect_value(t, got, 0)
	}
	if got := run_conditional_vec_add(t, 1, false); got >= 0 {
		testing.expect_value(t, got, 6)
	}
}

@(test)
test_conditional_dispatch_gpu_predicate_in_chain :: proc(t: ^testing.T) {
	if got := run_conditional_vec_add(t, 0, true); got >= 0 {
		testing.expect_value(t, got, 0)
	}
	if got := run_conditional_vec_add(t, 1, true); got >= 0 {
		testing.expect_value(t, got, 6)
	}
}
