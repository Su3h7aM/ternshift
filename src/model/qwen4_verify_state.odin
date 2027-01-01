package model

import "../tracy"
import "core:slice"
import "vendor:vulkan"
import vk "../vk"

@(private)
QWEN4_VERIFY_GDN_TAIL_ROWS :: QWEN4_VK_HYBRID_BATCH_MAX_VERIFY - 2

@(private)
Qwen4_Vk_Verify_State :: struct {
	ready: bool,
	descriptors: vk.Descriptor_Arena,
	gdn_sets: []vulkan.DescriptorSet,
	gdn_inputs: vk.Buffer,
	ple_history: vk.Buffer,
	input_row: u64,
	beta_row: u64,
	beta_offset: u64,
	layer_stride: u64,
}

@(private)
qwen4_vk_hybrid_gdn_ranges :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	layer: int,
	input, beta: vk.Buffer_Range,
) -> [10]vk.Buffer_Range {
	cfg := &executor.weights.cfg
	bind := &executor.trunk_bind
	data := &executor.layers[layer]
	weights := &data.trunk_weights
	conv_bytes := u64((cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size)*size_of(f32)
	rec_bytes := u64(cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size)*size_of(f32)
	return {
		input,
		qwen4_vk_hybrid_batch_range(&bind.conv, u64(data.rec_slot)*bind.conv_stride, conv_bytes),
		qwen4_vk_hybrid_batch_whole(&weights[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Conv_Weight)]),
		beta,
		qwen4_vk_hybrid_batch_whole(&weights[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_A)]),
		qwen4_vk_hybrid_batch_whole(&weights[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Dt_Bias)]),
		qwen4_vk_hybrid_batch_whole(&bind.recurrent),
		qwen4_vk_hybrid_batch_whole(&weights[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Ssm_Norm)]),
		qwen4_vk_hybrid_batch_whole(&batch.gdn_out_b),
		qwen4_vk_hybrid_batch_range(&bind.recurrent, 0, rec_bytes),
	}
}

@(private)
qwen4_vk_hybrid_verify_state_destroy :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, history: ^Qwen4_Vk_Verify_State) {
	vk.descriptor_arena_destroy(&executor.ctx, &history.descriptors)
	vk.destroy_buffer(&executor.ctx, &history.gdn_inputs)
	vk.destroy_buffer(&executor.ctx, &history.ple_history)
	delete(history.gdn_sets, executor.allocator)
	history^ = {}
}

@(private)
qwen4_vk_hybrid_verify_state_ensure :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location) -> (err: Qwen4_Vk_Hybrid_Error) {
	batch := executor.batch
	history := &batch.verify_state
	if history.ready {
		return .None
	}
	defer if err != .None {
		qwen4_vk_hybrid_verify_state_destroy(executor, history)
	}
	cfg := &executor.weights.cfg
	bind := &executor.trunk_bind
	rec_layers := 0
	for &block in executor.weights.blocks[:cfg.trunk_block_count] {
		rec_layers += int(block.kind == .Recurrent)
	}
	if rec_layers > 0 {
		history.input_row = u64(2*cfg.ssm_state_size*(cfg.head_count+cfg.ssm_time_step_rank))*size_of(f32)
		history.beta_row = u64(2*cfg.ssm_time_step_rank)*size_of(f32)
		input_bytes := history.input_row*QWEN4_VERIFY_GDN_TAIL_ROWS
		beta_bytes := history.beta_row*QWEN4_VERIFY_GDN_TAIL_ROWS
		history.beta_offset = qwen4_vk_hybrid_align_up(input_bytes, executor.alignment)
		history.layer_stride = qwen4_vk_hybrid_align_up(history.beta_offset+beta_bytes, executor.alignment)
		qwen4_vk_hybrid_create_buffer(
			executor, &history.gdn_inputs, u64(rec_layers)*history.layer_stride, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST},
		) or_return
		arena, arena_err := vk.descriptor_arena_create(&executor.ctx, u32(rec_layers), u32(rec_layers*10))
		if arena_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, arena_err)
		}
		history.descriptors = arena
		if !qwen4_vk_hybrid_batch_alloc_set_array(&history.gdn_sets, cfg.trunk_block_count, executor.allocator, loc) {
			return .Out_Of_Memory
		}
		for &block, layer in executor.weights.blocks[:cfg.trunk_block_count] {
			if block.kind != .Recurrent {
				continue
			}
			offset := u64(executor.layers[layer].rec_slot)*history.layer_stride
			ranges := qwen4_vk_hybrid_gdn_ranges(
				executor, batch, layer,
				qwen4_vk_hybrid_batch_range(&history.gdn_inputs, offset, input_bytes),
				qwen4_vk_hybrid_batch_range(&history.gdn_inputs, offset+history.beta_offset, beta_bytes),
			)
			history.gdn_sets[layer] = qwen4_vk_hybrid_bind_ranges(executor, &history.descriptors, &executor.pipelines.gdn, ranges[:]) or_return
		}
	}
	if bind.ple_conv.size > 0 {
		qwen4_vk_hybrid_create_buffer(
			executor, &history.ple_history, bind.ple_conv.size*(QWEN4_VK_HYBRID_BATCH_MAX_VERIFY-1),
			.Device_Local, {.STORAGE_BUFFER, .TRANSFER_SRC},
		) or_return
		range := [1]vk.Buffer_Range{qwen4_vk_hybrid_batch_whole(&history.ple_history)}
		for &block, layer in executor.weights.blocks[:cfg.trunk_block_count] {
			if block.has_ple {
				if update_err := vk.update_descriptor_ranges(&executor.ctx, batch.ple_set[layer], range[:], 12); update_err != .None {
					return qwen4_vk_hybrid_vk_failure(executor, update_err)
				}
			}
		}
	}
	history.ready = true
	return .None
}

@(private)
qwen4_vk_hybrid_verify_commit_prefix :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
	accepted: int,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.verify_state_copy")
	batch := executor.batch
	bind := &executor.trunk_bind
	history := &batch.verify_state
	cfg := &executor.weights.cfg
	command, begin_err := vk.cmd_begin_reuse(&executor.ctx, &batch.submit)
	if begin_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, begin_err)
	}
	defer vk.cmd_abandon_reuse(&command)
	vk.cmd_trace_layer(&command, nil)
	defer if err != .None {
		bind.poisoned = true
	}
	before_copy := vulkan.MemoryBarrier{
		sType = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE, .TRANSFER_WRITE},
		dstAccessMask = {.TRANSFER_READ, .TRANSFER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer, {.COMPUTE_SHADER, .TRANSFER}, {.TRANSFER}, {}, 1, &before_copy, 0, nil, 0, nil,
	)
	if len(history.gdn_sets) > 0 {
		vk.copy_scope("copy.state_snapshot")
		qwen4_vk_hybrid_cmd_copy_raw(&command, &snap.recurrent, 0, &bind.recurrent, 0, snap.recurrent_sz)
		vk.copy_scope("copy.state_snapshot")
		qwen4_vk_hybrid_cmd_copy_raw(&command, &snap.conv, 0, &bind.conv, 0, snap.conv_sz)
	}
	if bind.ple_conv.size > 0 {
		vk.copy_scope("copy.state_snapshot")
		qwen4_vk_hybrid_cmd_copy_raw(
			&command, &history.ple_history, u64(accepted-1)*bind.ple_conv.size, &bind.ple_conv, 0, bind.ple_conv.size,
		)
	}
	qwen4_vk_hybrid_cmd_copy_end(&command, false)
	if accepted > 1 && len(history.gdn_sets) > 0 {
		rec_elems := cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size
		if qwen4_vk_hybrid_batch_gdn_prefill_capable(cfg) && batch.gdn_prefill_pipe.pipeline != 0 {
			wide := batch.gdn_prefill_wg256_pipe.pipeline != 0
			pipeline := wide ? &batch.gdn_prefill_wg256_pipe : &batch.gdn_prefill_pipe
			n_qk := u32(cfg.head_count)
			n_v := u32(cfg.ssm_time_step_rank)
			conv_groups := wide ? (n_qk+1)/2 + (n_v+1)/2 : n_qk+n_v
			vk.cmd_bind_pipeline(&command, pipeline)
			for set, layer in history.gdn_sets {
				if set == 0 {
					continue
				}
				vk.cmd_trace_layer(&command, layer)
				params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
					base = {
						n_qk_heads = n_qk, n_v_heads = n_v, head_dim = u32(cfg.ssm_state_size),
						kernel_size = u32(cfg.ssm_conv_kernel), n_tokens = u32(accepted-1),
						state_offset = u32(executor.layers[layer].rec_slot*rec_elems),
						eps = cfg.rms_epsilon,
					},
					operation = 0, window_start = 0,
				}
				qwen4_vk_hybrid_bind_set(&command, pipeline, set)
				vk.cmd_push_constants(&command, pipeline, &params, u32(size_of(params)))
				vk.cmd_dispatch(&command, conv_groups, 1)
			}
			vk.cmd_barrier_compute(&command)
			for set, layer in history.gdn_sets {
				if set == 0 {
					continue
				}
				vk.cmd_trace_layer(&command, layer)
				params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
					base = {
						n_qk_heads = n_qk, n_v_heads = n_v, head_dim = u32(cfg.ssm_state_size),
						kernel_size = u32(cfg.ssm_conv_kernel), n_tokens = u32(accepted-1),
						snapshot_enabled = 3,
						state_offset = u32(executor.layers[layer].rec_slot*rec_elems),
						eps = cfg.rms_epsilon,
					},
					operation = 1, window_start = 0,
				}
				qwen4_vk_hybrid_bind_set(&command, pipeline, set)
				vk.cmd_push_constants(&command, pipeline, &params, u32(size_of(params)))
				vk.cmd_dispatch(&command, 4, n_v)
			}
			vk.cmd_barrier_compute(&command)
		} else {
			pipeline := &executor.pipelines.gdn
			vk.cmd_bind_pipeline(&command, pipeline)
			for set, layer in history.gdn_sets {
				if set == 0 {
					continue
				}
				vk.cmd_trace_layer(&command, layer)
				params := Qwen4_Vk_Hybrid_Gdn_Trunk_Params{
					base = {
						n_qk_heads   = u32(cfg.head_count),
						n_v_heads    = u32(cfg.ssm_time_step_rank),
						head_dim     = u32(cfg.ssm_state_size),
						kernel_size  = u32(cfg.ssm_conv_kernel),
						n_tokens     = u32(accepted-1),
						state_offset = u32(executor.layers[layer].rec_slot*rec_elems),
						eps          = cfg.rms_epsilon,
					},
					state_only = 1,
				}
				qwen4_vk_hybrid_bind_set(&command, pipeline, set)
				vk.cmd_push_constants(&command, pipeline, &params, u32(size_of(params)))
				vk.cmd_dispatch(&command, u32(cfg.head_count))
			}
			vk.cmd_barrier_compute(&command)
		}
	}
	if submit_err := vk.cmd_end_and_submit_reuse(&executor.ctx, &command, &batch.submit); submit_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, submit_err)
	}
	if wait_err := vk.cmd_wait_reuse(&executor.ctx, &batch.submit); wait_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, wait_err)
	}
	hidden := cfg.hc_count*cfg.embedding_length
	rows := slice.from_ptr((^f32)(batch.res_read_b.mapped), snap.verified_count*hidden)
	copy(state.res_hc[:hidden], rows[(accepted-1)*hidden:][:hidden])
	state.ple.history = snap.ple_history
	if accepted > 1 {
		state.ple.history = {snap.verified_tokens[accepted-2], snap.verified_tokens[accepted-1]}
	}
	state.pos = snap.pos+accepted-1
	state.rope_pos_delta = snap.rope_pos_delta
	state.rope_pool = snap.rope_pool
	executor.verify_epoch += 1
	return .None
}
