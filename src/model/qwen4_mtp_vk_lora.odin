package model

import "../vk"

// Qwen4 Vulkan LoRA for the MTP draft head.
//
// Block 40's draft head has three dense linear projections that are applied
// outside the trunk model: `blk.40.nextn.eh_proj.weight` fuses the trunk
// hidden state with the next-token embedding into the four HC streams, and
// `blk.40.nextn.hc_head_down.weight` / `hc_head_up.weight` form its HC output
// mixer. They are stored in the executor's LoRA runtime beside the trunk
// entries, so an adapter swap validates and uploads them atomically under the
// same queue drain. Base weights stay immutable.
//
// The three targets are matched by the same canonical `blk.<layer>.` name and
// `nextn.*` suffix contract as the CPU loader. Norms, recurrent state,
// convolutions and the other block-40 projections are rejected before any
// device state changes.

Qwen4_Mtp_LoRA_Target :: enum u8 {
	Eh_Proj,
	Hc_Head_Down,
	Hc_Head_Up,
}

QWEN4_MTP_LORA_TARGET_COUNT :: 3

qwen4_mtp_lora_target_suffix :: proc(target: Qwen4_Mtp_LoRA_Target) -> string {
	switch target {
	case .Eh_Proj:
		return "nextn.eh_proj.weight"
	case .Hc_Head_Down:
		return "nextn.hc_head_down.weight"
	case .Hc_Head_Up:
		return "nextn.hc_head_up.weight"
	}
	return ""
}

qwen4_mtp_lora_target_from_suffix :: proc(suffix: string) -> (target: Qwen4_Mtp_LoRA_Target, ok: bool) {
	for candidate in Qwen4_Mtp_LoRA_Target {
		if qwen4_mtp_lora_target_suffix(candidate) == suffix {
			return candidate, true
		}
	}
	return {}, false
}

qwen4_mtp_lora_parse_target_name :: proc(name: string) -> (layer: int, target: Qwen4_Mtp_LoRA_Target, ok: bool) {
	parsed_layer, suffix, has_layer := qwen4_lora_split_layer_name(name)
	if !has_layer {
		return 0, {}, false
	}
	parsed, target_ok := qwen4_mtp_lora_target_from_suffix(suffix)
	if !target_ok {
		return 0, {}, false
	}
	return parsed_layer, parsed, true
}

// qwen4_mtp_lora_model_ready reports whether the loaded Qwen4 config declares
// a draft block after the trunk and the HC/width metadata the MTP head needs.
qwen4_mtp_lora_model_ready :: proc(cfg: ^Qwen4_Config) -> bool {
	return cfg != nil &&
		cfg.embedding_length > 0 &&
		cfg.hc_count > 0 &&
		cfg.hc_low_rank > 0 &&
		cfg.trunk_block_count > 0 &&
		cfg.nextn_predict_layers > 0 &&
		cfg.block_count > cfg.trunk_block_count
}

// qwen4_mtp_lora_target_geometry returns the logical rows x cols of one MTP
// linear projection from the base model config.
qwen4_mtp_lora_target_geometry :: proc(
	cfg: ^Qwen4_Config,
	target: Qwen4_Mtp_LoRA_Target,
) -> (
	rows, cols: int,
	ok: bool,
) {
	if !qwen4_mtp_lora_model_ready(cfg) {
		return 0, 0, false
	}
	width := cfg.embedding_length
	hidden, hidden_ok := lora_mul_ok(width, cfg.hc_count)
	if !hidden_ok {
		return 0, 0, false
	}
	switch target {
	case .Eh_Proj:
		eh_cols, cols_ok := lora_mul_ok(2, width)
		if !cols_ok {
			return 0, 0, false
		}
		return width, eh_cols, true
	case .Hc_Head_Down:
		return cfg.hc_low_rank, hidden, true
	case .Hc_Head_Up:
		return hidden, cfg.hc_low_rank, true
	}
	return 0, 0, false
}

@(private)
Qwen4_Vk_LoRA_Mtp :: struct {
	active:  bool,
	entries: [QWEN4_MTP_LORA_TARGET_COUNT]Qwen4_Vk_LoRA_Entry,
}

@(private)
qwen4_vk_lora_mtp_entry :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	target: Qwen4_Mtp_LoRA_Target,
) -> ^Qwen4_Vk_LoRA_Entry {
	if rt == nil || int(target) >= QWEN4_MTP_LORA_TARGET_COUNT {
		return nil
	}
	return &rt.mtp.entries[int(target)]
}

qwen4_vk_lora_mtp_target_active :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	target: Qwen4_Mtp_LoRA_Target,
) -> bool {
	if !qwen4_vk_lora_active(rt) || !rt.mtp.active {
		return false
	}
	entry := qwen4_vk_lora_mtp_entry(rt, target)
	return entry != nil && entry.active
}

// qwen4_vk_lora_apply_mtp records one MTP head target's delta after its base
// projection. Source and destination are F32 activation windows addressed by
// byte offsets and element row strides. A target absent from the active adapter
// is a no-op.
qwen4_vk_lora_apply_mtp :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	command: ^vk.Command,
	target: Qwen4_Mtp_LoRA_Target,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if !qwen4_vk_lora_active(rt) || !rt.mtp.active {
		return .None
	}
	entry := qwen4_vk_lora_mtp_entry(rt, target)
	if entry == nil {
		return .Invalid_Buffer_Size
	}
	if !entry.active {
		return .None
	}
	return qwen4_vk_lora_apply_entry(
		rt, entry, &rt.storage, command,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
}
qwen4_mtp_vk_lora_target_active :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	target: Qwen4_Mtp_LoRA_Target,
) -> bool {
	return state != nil && qwen4_vk_lora_mtp_target_active(state.lora, target)
}

qwen4_mtp_vk_output_lora_active :: proc(state: ^Qwen4_Mtp_Vk_State) -> bool {
	return state != nil && qwen4_vk_lora_output_active(state.lora)
}

// qwen4_mtp_vk_lora_cache_begin binds the MTP KV cache to the adapter
// generation that produced it. An empty cache adopts the current runtime; a
// populated cache rejects any adapter swap or clear until the caller resets.
qwen4_mtp_vk_lora_cache_begin :: proc(state: ^Qwen4_Mtp_Vk_State) -> bool {
	if state == nil {
		return false
	}
	generation: u64
	if state.lora != nil {
		generation = state.lora.generation
	}
	if state.pos > 0 {
		return state.lora_cache_runtime == state.lora &&
			state.lora_cache_generation == generation
	}
	state.lora_cache_runtime = state.lora
	state.lora_cache_generation = generation
	return true
}

@(private)
qwen4_mtp_vk_lora_entry_preflight :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	entry: ^Qwen4_Vk_LoRA_Entry,
	tokens: int,
) -> bool {
	if rt == nil || entry == nil {
		return false
	}
	if !entry.active {
		return true
	}
	if rt.ctx == nil || rt.ctx.device == nil || !rt.pipelines_loaded ||
	   rt.storage.handle == 0 || rt.tmp.handle == 0 ||
	   tokens <= 0 || rt.tmp_tokens <= 0 || rt.tmp_rank <= 0 ||
	   tokens > rt.tmp_tokens || entry.rank <= 0 || entry.rank > rt.tmp_rank ||
	   entry.rows <= 0 || entry.cols <= 0 {
		return false
	}
	a_row_bytes, a_row_ok := lora_operand_row_bytes(entry.a_format, entry.cols)
	b_row_bytes, b_row_ok := lora_operand_row_bytes(entry.b_format, entry.rank)
	if !a_row_ok || !b_row_ok || a_row_bytes <= 0 || b_row_bytes <= 0 {
		return false
	}
	a_span := u128(entry.a_offset)+u128(entry.rank)*u128(a_row_bytes)
	b_span := u128(entry.b_offset)+u128(entry.rows)*u128(b_row_bytes)
	return a_span <= u128(rt.storage.size) && b_span <= u128(rt.storage.size)
}

// qwen4_mtp_vk_lora_eh_preflight checks the resources the nextn fusion delta
// needs before any command buffer is begun or any chunk is submitted.
qwen4_mtp_vk_lora_eh_preflight :: proc(state: ^Qwen4_Mtp_Vk_State, tokens: int) -> bool {
	if state == nil || state.lora == nil || !qwen4_vk_lora_active(state.lora) ||
	   !qwen4_vk_lora_mtp_target_active(state.lora, .Eh_Proj) {
		return true
	}
	return qwen4_mtp_vk_lora_entry_preflight(
		state.lora, qwen4_vk_lora_mtp_entry(state.lora, .Eh_Proj), tokens,
	)
}

// qwen4_mtp_vk_lora_head_preflight checks the HC head and tied output-head
// deltas for one draft step, including the indexed B pipeline in shortlist
// mode.
qwen4_mtp_vk_lora_head_preflight :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	shortlist_len: int,
) -> bool {
	if state == nil || state.lora == nil || !qwen4_vk_lora_active(state.lora) {
		return true
	}
	rt := state.lora
	if qwen4_vk_lora_mtp_target_active(rt, .Hc_Head_Down) &&
	   !qwen4_mtp_vk_lora_entry_preflight(
		rt, qwen4_vk_lora_mtp_entry(rt, .Hc_Head_Down), 1,
	   ) {
		return false
	}
	if qwen4_vk_lora_mtp_target_active(rt, .Hc_Head_Up) &&
	   !qwen4_mtp_vk_lora_entry_preflight(
		rt, qwen4_vk_lora_mtp_entry(rt, .Hc_Head_Up), 1,
	   ) {
		return false
	}
	if !rt.output.active {
		return true
	}
	if !qwen4_mtp_vk_lora_entry_preflight(rt, &rt.output, 1) ||
	   rt.output.rows != state.dims.vocab || rt.output.cols != state.dims.width {
		return false
	}
	if shortlist_len == 0 {
		return true
	}
	if shortlist_len < 0 || shortlist_len > state.shortlist_capacity ||
	   shortlist_len > rt.output.rows ||
	   u128(shortlist_len)*size_of(u32) > u128(state.bufs.shortlist_ids.size) {
		return false
	}
	b_index := qwen4_lora_format_index(rt.output.b_format)
	return rt.pipeline_b_indexed[b_index].pipeline != 0
}

// qwen4_mtp_vk_lora_apply records one MTP head delta through the state's
// borrowed runtime. Dispatch errors latch onto the MTP state so the caller's
// existing abandon/submit checks surface them before queuing the command.
qwen4_mtp_vk_lora_apply :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	command: ^vk.Command,
	target: Qwen4_Mtp_LoRA_Target,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> bool {
	if state == nil || !qwen4_mtp_vk_lora_target_active(state, target) {
		return true
	}
	if state.err != .None {
		return false
	}
	if command == nil || state.lora == nil || src_buffer == nil || dst_buffer == nil {
		state.err = .Invalid_Argument
		return false
	}
	err := qwen4_vk_lora_apply_mtp(
		state.lora, command, target,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
	if err == .None {
		return true
	}
	state.vk_error = err
	#partial switch err {
	case .Device_Unsupported:
		state.err = .Unsupported_Device
	case:
		state.err = .Vulkan
	}
	return false
}

// qwen4_mtp_vk_lora_apply_output applies the shared `output.weight` delta to
// the MTP LM head. In shortlist mode it gathers only the shortlisted rows so
// tied output semantics match the full head without scanning the vocabulary.
qwen4_mtp_vk_lora_apply_output :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	command: ^vk.Command,
	shortlist_len: int,
) -> bool {
	if state == nil || !qwen4_mtp_vk_output_lora_active(state) {
		return true
	}
	if state.err != .None {
		return false
	}
	rt := state.lora
	if command == nil || rt == nil || rt.output.rows != state.dims.vocab ||
	   rt.output.cols != state.dims.width {
		state.err = .Invalid_Argument
		return false
	}
	b := &state.bufs
	width := state.dims.width
	err: vk.Vk_Error
	if shortlist_len == 0 {
		err = qwen4_vk_lora_apply_output(
			rt, command,
			&b.head_vec, 0, width,
			&b.logits, 0, state.dims.vocab,
			1,
		)
	} else {
		err = qwen4_vk_lora_apply_output_indexed(
			rt, command,
			&b.shortlist_ids, shortlist_len,
			&b.head_vec, 0, width,
			&b.logits, 0, shortlist_len,
			1,
		)
	}
	if err == .None {
		return true
	}
	state.vk_error = err
	#partial switch err {
	case .Device_Unsupported:
		state.err = .Unsupported_Device
	case:
		state.err = .Vulkan
	}
	return false
}

// mtp_eh_proj_lora applies the nextn fusion projection's delta after its base
// matmul. `src` is token-major `[tokens, 2*width]` and `dst` is
// `[tokens, width]`, matching `mtp_gemv_m` (decode and per-token KV prefill)
// and the batched GEMM (KV prefill/catch-up).
mtp_eh_proj_lora :: proc(
	state: ^Qwen4_Mtp_Vk_State,
	command: ^vk.Command,
	src, dst: vk.Buffer,
	tokens: int,
) {
	if state == nil || state.lora == nil {
		return
	}
	width := state.dims.width
	src_buf := src
	dst_buf := dst
	qwen4_mtp_vk_lora_apply(
		state, command, .Eh_Proj,
		&src_buf, 0, 2*width,
		&dst_buf, 0, width,
		tokens,
	)
}
