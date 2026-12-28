package model

import "core:fmt"
import "core:math"
import "core:slice"
import "vendor:vulkan"
import cpu "../cpu"
import vk "../vk"

@(private)
qwen4_vk_decode_failure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, pos: int, logits: []f32, device_argmax: bool,
) {
	cfg := &executor.weights.cfg
	last_layer := cfg.trunk_block_count-1
	fmt.eprintfln("Qwen4 decode diagnostics: position=%d final_trunk_layer=%d", pos, last_layer)
	if device_argmax {
		buffers := &executor.trunk_buffers
		hidden := cfg.embedding_length*cfg.hc_count
		checkpoints := [?]struct {name: string, buffer: ^vk.Buffer, elements: int}{
			{"embedding", &buffers.embd_buf, cfg.embedding_length},
			{"final_layer_ffn_input", &buffers.ffn_readback, cfg.embedding_length},
			{"final_residual", &buffers.res_readback, hidden},
			{"logits", &buffers.logits_buf, cfg.vocab_size},
		}
		found := false
		for checkpoint in checkpoints {
			values := qwen4_diagnostic_row(checkpoint.buffer, 0, checkpoint.elements)
			found = qwen4_decode_check_buffer(checkpoint.name, values, !found) || found
		}
		if !found {
			fmt.eprintln("Qwen4 decode diagnostics: no non-finite value found in available checkpoints")
		}
	} else {
		qwen4_decode_check_buffer("host_logits", logits, true)
	}

	ring := &executor.promotion_ring
	completed, poll_err := vk.transfer_ring_poll(&executor.ctx, ring)
	fmt.eprintfln("  promotion timeline=%v submitted=%d retired=%d completed=%d poll=%v",
		ring.timeline, ring.submitted, ring.retired, completed, poll_err)
	for point in ring.retired ..< ring.submitted {
		slot := point % len(ring.tags)
		fmt.eprintfln("  pending point=%d staging_slot=%d expert_slot=%d layer=%v", point+1, slot, ring.tags[slot], ring.layers[slot])
	}

	manager := &executor.residency
	for index in manager.event_count-min(manager.event_count, len(manager.recent_events)) ..< manager.event_count {
		event := manager.recent_events[index % len(manager.recent_events)]
		fmt.eprintfln("  residency %v step=%d layer=%d expert=%d slot=%d",
			event.kind, event.step, event.layer, event.expert, event.slot)
	}
	qwen4_decode_print_slots("current residency", manager.slab_for_expert, manager.expert_count)
	graph := &executor.decode_graph
	if device_argmax && graph.residency.mapped != nil {
		snapshot := slice.from_ptr((^i32)(graph.residency.mapped), len(manager.slab_for_expert))
		qwen4_decode_print_slots("decode graph residency snapshot", snapshot, manager.expert_count)
	}
}

@(private)
qwen4_diagnostic_offset :: proc(capacity, stride, size: u64, slot: int) -> (u64, bool) {
	if slot < 0 || size == 0 || stride < size || size > capacity || u64(slot) > (capacity-size)/stride {
		return 0, false
	}
	return u64(slot)*stride, true
}

@(private)
qwen4_diagnostic_row :: proc(buffer: ^vk.Buffer, row, width: int) -> []f32 {
	if buffer.mapped == nil || row < 0 || width <= 0 || u64(row) >= buffer.size/size_of(f32)/u64(width) {
		return nil
	}
	return slice.from_ptr((^f32)(buffer.mapped), (row+1)*width)[row*width:]
}

@(private)
qwen4_first_nonfinite :: proc(values: []f32) -> int {
	for value, index in values {
		if math.is_nan(value) || math.is_inf(value) {
			return index
		}
	}
	return -1
}

@(private)
qwen4_decode_check_buffer :: proc(name: string, values: []f32, first: bool) -> bool {
	if len(values) == 0 {
		fmt.eprintfln("  checkpoint=%s unavailable", name)
		return false
	}
	if index := qwen4_first_nonfinite(values); index >= 0 {
		fmt.eprintfln("  checkpoint=%s first_bad_index=%d value=%v first_bad_checkpoint=%v", name, index, values[index], first)
		return true
	}
	fmt.eprintfln("  checkpoint=%s finite (%d elements)", name, len(values))
	return false
}

@(private)
qwen4_read_gdn_layer :: proc(ctx: ^vk.Compute_Context, src, dst: ^vk.Buffer, offset, size: u64) -> vk.Vk_Error {
	command := vk.cmd_begin(ctx) or_return
	barrier := vulkan.MemoryBarrier{
		sType = .MEMORY_BARRIER, srcAccessMask = {.MEMORY_WRITE}, dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.ALL_COMMANDS}, {.TRANSFER}, {}, 1, &barrier, 0, nil, 0, nil)
	vk.copy_scope("copy.diagnostic_readback")
	qwen4_vk_hybrid_cmd_copy_raw(&command, src, offset, dst, 0, size)
	vk.cmd_barrier_host_read(&command)
	return vk.cmd_end_and_submit(&command)
}

@(private)
qwen4_vk_check_device_f32 :: proc(
	ctx: ^vk.Compute_Context, readback: ^vk.Buffer, name: string, buffer: ^vk.Buffer,
) {
	if buffer == nil || buffer.handle == 0 || buffer.size < size_of(f32) {
		return
	}
	check_bytes := min(buffer.size, readback.size)
	check_bytes -= check_bytes % size_of(f32)
	if check_bytes == 0 {
		return
	}
	if err := qwen4_read_gdn_layer(ctx, buffer, readback, 0, check_bytes); err != .None {
		fmt.eprintfln("  checkpoint=%s readback failed: %v", name, err)
		return
	}
	values := slice.from_ptr((^f32)(readback.mapped), int(check_bytes/size_of(f32)))
	if index := qwen4_first_nonfinite(values); index >= 0 {
		fmt.eprintfln("  checkpoint=%s first_bad_index=%d value=%v (scanned %d/%d floats)",
			name, index, values[index], len(values), buffer.size/size_of(f32))
	} else {
		fmt.eprintfln("  checkpoint=%s finite (scanned %d/%d floats)",
			name, len(values), buffer.size/size_of(f32))
	}
}

@(private)
qwen4_vk_check_qsa_token_list :: proc(
	ctx: ^vk.Compute_Context, readback: ^vk.Buffer, batch: ^Qwen4_Vk_Hybrid_Batch, cfg: ^Qwen4_Config,
	base_pos, count: int,
) {
	list := &batch.list_b
	if list.handle == 0 || list.size < size_of(u32) {
		return
	}
	kpool := max(qwen4_state_compress_ratio(cfg), 1)
	seq_len := base_pos + count
	stride := cpu.QWEN4_QSA_TOP_K + kpool
	if seq_len <= cpu.QWEN4_QSA_TOP_K {
		return
	}
	max_count := min(seq_len, cpu.QWEN4_QSA_TOP_K + kpool - 1)
	for row in 0 ..< count {
		offset := u64(row*stride)*size_of(u32)
		size := u64(stride)*size_of(u32)
		if offset + size > list.size || size > readback.size {
			return
		}
		if err := qwen4_read_gdn_layer(ctx, list, readback, offset, size); err != .None {
			fmt.eprintfln("  state=batch.list_b row=%d readback failed: %v", row, err)
			return
		}
		words := slice.from_ptr((^u32)(readback.mapped), stride)
		tok_count := int(words[0])
		if tok_count > max_count {
			fmt.eprintfln("  state=batch.list_b row=%d bad_count=%d max_count=%d seq_len=%d", row, tok_count, max_count, seq_len)
			return
		}
		for i in 0 ..< tok_count {
			if int(words[i+1]) >= seq_len {
				fmt.eprintfln("  state=batch.list_b row=%d slot=%d bad_tok=%d seq_len=%d count=%d", row, i, words[i+1], seq_len, tok_count)
				return
			}
		}
	}
	fmt.eprintfln("  state=batch.list_b valid (%d rows, seq_len=%d)", count, seq_len)
}

@(private)
qwen4_vk_verify_failure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, base_pos, row, count: int, snap: ^Qwen4_Vk_Hybrid_Snapshot,
) {
	fmt.eprintfln("Qwen4 verification has no finite logits. position=%d row=%d count=%d", base_pos+row, row, count)
	cfg := &executor.weights.cfg
	batch := executor.batch
	residual := qwen4_diagnostic_row(&batch.res_read_b, row, cfg.embedding_length*cfg.hc_count)
	found := qwen4_decode_check_buffer("final_residual", residual, true)
	qwen4_decode_check_buffer("logits", qwen4_diagnostic_row(&batch.logits_b, row, cfg.vocab_size), !found)
	qwen4_decode_check_buffer("batch.ffn_read_b", qwen4_diagnostic_row(&batch.ffn_read_b, row, cfg.embedding_length), false)
	if batch.argmax_part_b.mapped != nil && batch.argmax_groups > 0 {
		words := batch.argmax_groups*2
		if u64((row+1)*words)*size_of(u32) <= batch.argmax_part_b.size {
			partials := slice.from_ptr((^u32)(batch.argmax_part_b.mapped), (row+1)*words)[row*words:]
			bad_groups := 0
			first_bad := -1
			for g in 0 ..< batch.argmax_groups {
				if partials[2*g] == 0 {
					if first_bad < 0 {
						first_bad = g
					}
					bad_groups += 1
				}
			}
			fmt.eprintfln("  checkpoint=batch.argmax_part_b row=%d bad_groups=%d/%d first_bad_group=%d",
				row, bad_groups, batch.argmax_groups, first_bad)
		}
	}

	bind := &executor.trunk_bind
	rec := u64(cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size)*size_of(f32)
	conv := u64((cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size)*size_of(f32)
	ctx := &executor.ctx
	diag_bytes := max(max(rec, conv), u64(256 << 10))
	readback, err := vk.create_buffer(ctx, diag_bytes, .Readback, {.TRANSFER_DST})
	if err != .None {
		fmt.eprintfln("  diagnostic readback unavailable: %v", err)
		return
	}
	defer vk.destroy_buffer(ctx, &readback)
	qwen4_vk_check_device_f32(ctx, &readback, "batch.attn_out_b", &batch.attn_out_b)
	qwen4_vk_check_device_f32(ctx, &readback, "batch.moe_out_b", &batch.moe_out_b)
	qwen4_vk_check_device_f32(ctx, &readback, "batch.score_b", &batch.score_b)
	qwen4_vk_check_qsa_token_list(ctx, &readback, batch, cfg, base_pos, count)
	if rec == 0 || bind.recurrent.handle == 0 {
		return
	}
	checkpoints := [?]struct {name: string, buffer: ^vk.Buffer, stride, size: u64}{
		{"bind.recurrent", &bind.recurrent, rec, rec},
		{"bind.conv", &bind.conv, bind.conv_stride, conv},
		{"snap.recurrent", snap != nil ? &snap.recurrent : nil, rec, rec},
		{"snap.conv", snap != nil ? &snap.conv : nil, bind.conv_stride, conv},
	}
	checkpoint_loop: for item in checkpoints {
		if item.buffer == nil || item.size == 0 {
			continue
		}
		for &block, layer in executor.weights.blocks[:cfg.trunk_block_count] {
			if block.kind != .Recurrent {
				continue
			}
			offset, ok := qwen4_diagnostic_offset(item.buffer.size, item.stride, item.size, executor.layers[layer].rec_slot)
			if item.buffer.handle == 0 || !ok {
				fmt.eprintfln("  state=%s unavailable at layer=%d", item.name, layer)
				continue checkpoint_loop
			}
			if submit_err := qwen4_read_gdn_layer(ctx, item.buffer, &readback, offset, item.size); submit_err != .None {
				fmt.eprintfln("  GDN readback failed: %v", submit_err)
				return
			}
			values := slice.from_ptr((^f32)(readback.mapped), int(item.size/size_of(f32)))
			if index := qwen4_first_nonfinite(values); index >= 0 {
				fmt.eprintfln("  state=%s first_bad_layer=%d index=%d value=%v", item.name, layer, index, values[index])
				continue checkpoint_loop
			}
		}
		fmt.eprintfln("  state=%s finite", item.name)
	}
}

@(private)
qwen4_host_route_failure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer: int,
	tokens: int,
	mixed: []f32,
	phase: string,
) {
	if executor == nil || executor.weights == nil {
		return
	}
	cfg := &executor.weights.cfg
	width := max(cfg.embedding_length, 1)
	kind_name := "unknown"
	if layer >= 0 && layer < len(executor.weights.blocks) {
		kind_name = executor.weights.blocks[layer].kind == .Recurrent ? "GDN" : "QSA"
	}
	bad := 0
	first_tok := -1
	first_dim := -1
	first_val: f32 = 0
	for v, idx in mixed {
		if math.is_nan(v) || math.is_inf(v) {
			if first_tok < 0 {
				first_tok = idx / width
				first_dim = idx % width
				first_val = v
			}
			bad += 1
		}
	}
	vk.trace_logf(
		&executor.ctx,
		"ternshift: host route non-finite phase=%s layer=%d(%s) tokens=%d ffn_nonfinite=%d (first_tok=%d dim=%d val=%v)",
		phase, layer, kind_name, tokens, bad, first_tok, first_dim, first_val,
	)
}

@(private)
qwen4_gpu_route_failure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	stage: string,
	layer: int,
	pos: int,
	tokens: int,
	ids: []u32,
	ffn_buf: ^vk.Buffer,
) {
	if executor == nil || executor.weights == nil {
		return
	}
	cfg := &executor.weights.cfg
	top_k := max(cfg.expert_used_count, 1)
	kind_name := "unknown"
	if layer >= 0 && layer < len(executor.weights.blocks) {
		kind_name = executor.weights.blocks[layer].kind == .Recurrent ? "GDN" : "QSA"
	}
	bad_count := 0
	first_bad_idx := -1
	for expert, idx in ids {
		if expert == max(u32) {
			if first_bad_idx < 0 {
				first_bad_idx = idx
			}
			bad_count += 1
		}
	}
	first_tok := first_bad_idx >= 0 ? first_bad_idx / top_k : -1
	first_slot := first_bad_idx >= 0 ? first_bad_idx % top_k : -1
	ffn_bad := 0
	ffn_first_tok := -1
	ffn_first_dim := -1
	ffn_first_val: f32 = 0
	width := cfg.embedding_length
	if ffn_buf != nil && ffn_buf.mapped != nil && width > 0 && tokens > 0 {
		max_elems := int(min(ffn_buf.size/size_of(f32), u64(tokens*width)))
		vals := slice.from_ptr((^f32)(ffn_buf.mapped), max_elems)
		for v, idx in vals {
			if math.is_nan(v) || math.is_inf(v) {
				if ffn_first_tok < 0 {
					ffn_first_tok = idx / width
					ffn_first_dim = idx % width
					ffn_first_val = v
				}
				ffn_bad += 1
			}
		}
	}
	vk.trace_logf(
		&executor.ctx,
		"ternshift: gpu route non-finite stage=%s layer=%d(%s) pos=%d tokens=%d bad_slots=%d/%d first=(tok=%d slot=%d) ffn_nonfinite=%d (first_tok=%d dim=%d val=%v)",
		stage, layer, kind_name, pos, tokens, bad_count, len(ids), first_tok, first_slot,
		ffn_bad, ffn_first_tok, ffn_first_dim, ffn_first_val,
	)
	qwen4_gpu_route_dump_stages(executor, stage, layer, tokens, first_tok)
}

@(private)
QWEN4_ROUTE_DIAG_READBACK_BYTES :: u64(256 << 10)

@(private)
qwen4_gpu_route_dump_stages :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	stage: string,
	layer: int,
	tokens: int,
	first_bad_tok: int,
) {
	ctx := &executor.ctx
	if ctx.device == nil || ctx.device_lost || ctx.wait_error != .None || vk.submission_status(ctx) != .None || executor.weights == nil || tokens <= 0 {
		return
	}
	cfg := &executor.weights.cfg
	width := max(cfg.embedding_length, 0)
	hidden := max(cfg.hc_count, 1) * width
	gdn_dim := max(cfg.ssm_time_step_rank, 0) * max(cfg.ssm_state_size, 0)
	moe_row := max(cfg.expert_used_count, 1) * width

	Stage_Check :: struct {
		name:      string,
		buffer:    ^vk.Buffer,
		max_elems: int,
		row_elems: int,
		per_token: bool,
	}
	checks: [7]Stage_Check
	check_count := 0
	if stage != "decode_graph" && executor.batch != nil {
		batch := executor.batch
		checks = {
			{"res_hc", &batch.res_b, tokens * hidden, hidden, true},
			{"attn_mixed", &batch.attn_mixed_b, tokens * width, width, true},
			{"gdn_out", &batch.gdn_out_b, tokens * gdn_dim, gdn_dim, true},
			{"layer_out", &batch.layer_out_b, tokens * width, width, true},
			{"buffers.output", &executor.buffers.output, width, width, false},
			{"batch.moe_out_b", &batch.moe_out_b, tokens * moe_row, moe_row, true},
			{"ffn_mixed", &batch.ffn_mixed_b, tokens * width, width, true},
		}
		check_count = 7
	} else {
		tb := &executor.trunk_buffers
		checks = {
			{"res_hc", &tb.res_hc, tokens * hidden, hidden, true},
			{"attn_mixed", &tb.attn_mixed, tokens * width, width, true},
			{"gdn_out", &tb.gdn_out, tokens * gdn_dim, gdn_dim, true},
			{"layer_out", &tb.layer_out, tokens * width, width, true},
			{"buffers.output", &executor.buffers.output, tokens * width, width, true},
			{"ffn_mixed", &tb.ffn_mixed, tokens * width, width, true},
			{},
		}
		check_count = 6
	}

	readback, rb_err := vk.create_buffer(ctx, QWEN4_ROUTE_DIAG_READBACK_BYTES, .Readback, {.TRANSFER_DST})
	if rb_err != .None {
		vk.trace_logf(ctx, "  postmortem_stages readback alloc failed: %v", rb_err)
		return
	}
	defer vk.destroy_buffer(ctx, &readback)

	Seen_Buffer :: struct {
		handle: vulkan.Buffer,
		base:   u64,
		name:   string,
	}
	seen: [7]Seen_Buffer
	seen_count := 0
	bad_stages := 0
	for item in checks[:check_count] {
		if ctx.device_lost || ctx.wait_error != .None || vk.submission_status(ctx) != .None {
			vk.trace_logf(ctx, "  postmortem_stages aborted (device_lost=%v wait_error=%v)", ctx.device_lost, vk.submission_status(ctx))
			return
		}
		buf := item.buffer
		if buf == nil || buf.handle == 0 || buf.size < size_of(f32) {
			vk.trace_logf(ctx, "  postmortem_stages stage=%s unavailable", item.name)
			continue
		}
		alias_of := ""
		for prev in seen[:seen_count] {
			if buf.handle == prev.handle && buf.base == prev.base {
				alias_of = prev.name
				break
			}
		}
		if alias_of != "" {
			vk.trace_logf(ctx, "  postmortem_stages stage=%s aliases=%s (skipped duplicate)", item.name, alias_of)
			continue
		}
		seen[seen_count] = {buf.handle, buf.base, item.name}
		seen_count += 1

		end_byte := buf.size
		if item.max_elems > 0 {
			end_byte = min(end_byte, u64(item.max_elems) * size_of(f32))
		}
		end_byte -= end_byte % size_of(f32)
		if end_byte == 0 {
			vk.trace_logf(ctx, "  postmortem_stages stage=%s skipped (0 bytes)", item.name)
			continue
		}
		start_byte: u64 = 0
		if first_bad_tok > 0 && item.per_token && item.row_elems > 0 {
			desired := u64(first_bad_tok) * u64(item.row_elems) * size_of(f32)
			if desired >= end_byte {
				window := min(end_byte, readback.size)
				start_byte = end_byte - window
			} else {
				start_byte = desired
			}
			start_byte -= start_byte % size_of(f32)
		}
		check_bytes := min(end_byte - start_byte, readback.size)
		check_bytes -= check_bytes % size_of(f32)
		if check_bytes == 0 {
			vk.trace_logf(ctx, "  postmortem_stages stage=%s skipped (0 bytes)", item.name)
			continue
		}
		if copy_err := qwen4_read_gdn_layer(ctx, buf, &readback, start_byte, check_bytes); copy_err != .None {
			vk.trace_logf(ctx, "  postmortem_stages stage=%s readback failed: %v", item.name, copy_err)
			return
		}
		values := slice.from_ptr((^f32)(readback.mapped), int(check_bytes / size_of(f32)))
		start_elem := int(start_byte / size_of(f32))
		total_elems := buf.size / size_of(f32)
		if index := qwen4_first_nonfinite(values); index >= 0 {
			val := values[index]
			bits := transmute(u32)val
			bad_stages += 1
			vk.trace_logf(
				ctx,
				"  postmortem_stages stage=%s first_bad_index=%d val=%v bits=0x%08x (scanned [%d..%d)/%d floats)",
				item.name, start_elem + index, val, bits, start_elem, start_elem + len(values), total_elems,
			)
		} else {
			vk.trace_logf(
				ctx,
				"  postmortem_stages stage=%s finite (scanned [%d..%d)/%d floats)",
				item.name, start_elem, start_elem + len(values), total_elems,
			)
		}
	}

	if layer >= 0 && layer < len(executor.weights.blocks) && layer < len(executor.layers) &&
		executor.weights.blocks[layer].kind == .Recurrent {
		bind := &executor.trunk_bind
		rec_size := u64(cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size) * size_of(f32)
		conv_size := u64((cfg.ssm_conv_kernel - 1) * 2 * cfg.ssm_inner_size) * size_of(f32)
		rec_slot := executor.layers[layer].rec_slot
		states := [?]struct {
			name:   string,
			buffer: ^vk.Buffer,
			stride: u64,
			size:   u64,
		}{
			{"bind.recurrent", &bind.recurrent, rec_size, rec_size},
			{"bind.conv", &bind.conv, bind.conv_stride, conv_size},
		}
		state_loop: for state in states {
			if ctx.device_lost || ctx.wait_error != .None || vk.submission_status(ctx) != .None {
				vk.trace_logf(ctx, "  postmortem_stages aborted (device_lost=%v wait_error=%v)", ctx.device_lost, vk.submission_status(ctx))
				return
			}
			offset, ok := qwen4_diagnostic_offset(state.buffer.size, state.stride, state.size, rec_slot)
			if state.buffer.handle == 0 || !ok {
				vk.trace_logf(ctx, "  postmortem_stages state=%s layer=%d unavailable", state.name, layer)
				continue
			}
			for chunk_off: u64 = 0; chunk_off < state.size; chunk_off += readback.size {
				if ctx.device_lost || ctx.wait_error != .None || vk.submission_status(ctx) != .None {
					vk.trace_logf(ctx, "  postmortem_stages aborted (device_lost=%v wait_error=%v)", ctx.device_lost, vk.submission_status(ctx))
					return
				}
				chunk_bytes := min(state.size - chunk_off, readback.size)
				chunk_bytes -= chunk_bytes % size_of(f32)
				if chunk_bytes == 0 {
					break
				}
				if copy_err := qwen4_read_gdn_layer(ctx, state.buffer, &readback, offset + chunk_off, chunk_bytes); copy_err != .None {
					vk.trace_logf(ctx, "  postmortem_stages state=%s layer=%d readback failed: %v", state.name, layer, copy_err)
					return
				}
				values := slice.from_ptr((^f32)(readback.mapped), int(chunk_bytes / size_of(f32)))
				if index := qwen4_first_nonfinite(values); index >= 0 {
					abs_index := int(chunk_off / size_of(f32)) + index
					val := values[index]
					bits := transmute(u32)val
					bad_stages += 1
					vk.trace_logf(
						ctx,
						"  postmortem_stages state=%s layer=%d first_bad_index=%d val=%v bits=0x%08x (slice_floats=%d)",
						state.name, layer, abs_index, val, bits, state.size / size_of(f32),
					)
					continue state_loop
				}
			}
			vk.trace_logf(ctx, "  postmortem_stages state=%s layer=%d finite (%d floats)", state.name, layer, state.size / size_of(f32))
		}
	}
	if bad_stages > 0 {
		vk.trace_logf(ctx, "  postmortem_stages nonfinite_count=%d (post-mortem snapshot; buffers may be reused/aliased)", bad_stages)
	}
}

@(private)
qwen4_decode_print_slots :: proc(label: string, slots: []i32, experts: int) {
	fmt.eprintfln("  %s (expert, slot; -2 means upload reserved)", label)
	for offset := 0; offset < len(slots); offset += experts {
		fmt.eprintf("  layer=%d", offset / experts)
		for slot, expert in slots[offset:][:experts] {
			if slot >= 0 || slot == RESIDENCY_UPLOAD_PENDING {
				fmt.eprintf(" %d:%d", expert, slot)
			}
		}
		fmt.eprintln()
	}
}
