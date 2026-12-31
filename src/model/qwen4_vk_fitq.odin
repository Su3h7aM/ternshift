package model

import "core:mem"
import "core:sys/linux"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import tracy "../tracy"
import vk "../vk"

// Qwen4_Vk_Fitq_Ref describes one dense FITQ 2.0 matrix uploaded into the
// executor's device-local weight and sign arenas.
Qwen4_Vk_Fitq_Ref :: struct {
	kind:             Fitq_Entry_Kind,
	code:             quant.Fitq_Code,
	n:                int,
	k:                int,
	unit:             f32,
	rot_in:           int,
	rot_out:          int,
	weights_range:    vk.Buffer_Range, // streams (Packed) or u8_data (Plain8)
	s_row_range:      vk.Buffer_Range, // f32 row scales
	in_signs:         vk.Buffer_Range, // deduplicated packed (Packed) or f32 (Plain8) sign_in
	out_signs:        vk.Buffer_Range, // f32 output sign vector (when rot_out > 1)
	in_signs_packed:  vk.Buffer_Range, // deduplicated packed u32 sign_in bits (fitq_dense)
	out_signs_packed: vk.Buffer_Range, // packed u32 out_signs bits (fitq_dense)
}

Qwen4_Vk_Fitq_Layer :: struct {
	hc_attn_down:      Qwen4_Vk_Fitq_Ref,
	hc_attn_up:        Qwen4_Vk_Fitq_Ref,
	hc_ffn_down:       Qwen4_Vk_Fitq_Ref,
	hc_ffn_up:         Qwen4_Vk_Fitq_Ref,
	hc_attn_norm_bf16: vk.Buffer_Range, // BF16 with +1.0 offset applied (fitq_hc_prep)
	hc_ffn_norm_bf16:  vk.Buffer_Range, // BF16 with +1.0 offset applied (fitq_hc_prep)
	// Recurrent Gated DeltaNet.
	attn_qkv:     Qwen4_Vk_Fitq_Ref,
	attn_z:       Qwen4_Vk_Fitq_Ref,
	ssm_out:      Qwen4_Vk_Fitq_Ref,
	// Full attention + QSA indexer.
	attn_q:       Qwen4_Vk_Fitq_Ref,
	attn_k:       Qwen4_Vk_Fitq_Ref,
	attn_v:       Qwen4_Vk_Fitq_Ref,
	attn_output:  Qwen4_Vk_Fitq_Ref,
	indexer_qk:   Qwen4_Vk_Fitq_Ref,
	// PLE projections (present when block.has_ple).
	ple_key:      Qwen4_Vk_Fitq_Ref,
	ple_value:    Qwen4_Vk_Fitq_Ref,
	// Shared expert.
	sh_gate:      Qwen4_Vk_Fitq_Ref,
	sh_up:        Qwen4_Vk_Fitq_Ref,
	sh_down:      Qwen4_Vk_Fitq_Ref,
}

// Qwen4_Vk_Fitq holds device-local dense FITQ 2.0 weights, shared scratch
// buffers, and a `vk.Fitq_Runtime`. Step 1 runs every dense FITQ projection on
// the GPU and every routed expert through `qwen4_moe_cpu_run_decode_fitq`.
Qwen4_Vk_Fitq :: struct {
	allocator:       mem.Allocator,
	rt:              vk.Fitq_Runtime,
	dense_rt:        vk.Fitq_Dense_Runtime,
	weight_buf:      vk.Buffer,
	signs_buf:       vk.Buffer,
	hc_norms_buf:    vk.Buffer,
	hc_partials_buf: vk.Buffer,
	x_buf:           vk.Buffer,
	rot_buf:        vk.Buffer,
	a_q_buf:        vk.Buffer,
	a_scales_buf:   vk.Buffer,
	a_sums_buf:     vk.Buffer,
	y_buf:          vk.Buffer,
	y_rot_buf:      vk.Buffer,
	cmd_res:        vk.Command_Resources,
	output:         Qwen4_Vk_Fitq_Ref,
	layers:         []Qwen4_Vk_Fitq_Layer,
	a8_block_size:  int,
	vram_bytes:     u64,
	align:          u64,
	max_k:          int,
	max_y:          int,
	expert_refs:    []Qwen4_Moe_Cpu_Expert_Ref,
	pool:           Qwen4_Vk_Fitq_Pool,
	// Persistent command buffers for the FITQ decode graph (30 recurrent dense
	// layers and the tail are recorded once and resubmitted every token).
	dense_cmds:     []vk.Command_Resources,
	dense_cached:   []bool,
	moe_cmd:        vk.Command_Resources,
	tail_cmd:       vk.Command_Resources,
	tail_cached:    bool,
	tail_hidden:    int,
	tail_logits:    bool,
	tail_argmax:    bool,
}

@(private)
qwen4_vk_fitq_align_up :: proc "contextless" (v, align: u64) -> u64 {
	if align <= 1 {
		return v
	}
	return (v + align - 1) & ~(align - 1)
}

@(private)
Qwen4_Vk_Fitq_Builder :: struct {
	weight_size:       u64,
	sign_in_size:      u64,
	sign_in_pack_size: u64,
	out_signs_size:    u64,
	out_pack_size:     u64,
	align:             u64,
	sign_offs:         map[int]u64,
	sign_pack_offs:    map[int]u64,
}

@(private)
qwen4_vk_fitq_measure :: proc(b: ^Qwen4_Vk_Fitq_Builder, idx: ^Fitq_Index, e: ^Fitq_Entry) {
	if e == nil {
		return
	}
	w := e.streams if e.kind == .Packed else e.u8_data
	b.weight_size = qwen4_vk_fitq_align_up(b.weight_size, b.align) + u64(len(w))
	b.weight_size = qwen4_vk_fitq_align_up(b.weight_size, b.align) + u64(len(e.s_row))
	if e.rot_in > 1 && e.sign_in_id >= 0 {
		if _, seen := b.sign_offs[e.sign_in_id]; !seen {
			off := qwen4_vk_fitq_align_up(b.sign_in_size, b.align)
			b.sign_offs[e.sign_in_id] = off
			if e.kind == .Packed {
				// `fitq_rotate_quantize_a8` reads packed u32 sign bits.
				b.sign_in_size = off + u64(len(idx.entries[e.sign_in_id].bits))
			} else {
				// `hadamard_block` (used by plain8 rotate_in) reads f32 signs.
				b.sign_in_size = off + u64(e.k * size_of(f32))
			}
		}
		if _, seen := b.sign_pack_offs[e.sign_in_id]; !seen {
			off := qwen4_vk_fitq_align_up(b.sign_in_pack_size, b.align)
			b.sign_pack_offs[e.sign_in_id] = off
			b.sign_in_pack_size = off + u64(len(idx.entries[e.sign_in_id].bits))
		}
	}
	if e.rot_out > 1 && len(e.out_signs) > 0 {
		// `hadamard_block` (used by cmd_fitq_rotate_out) reads f32 signs.
		b.out_signs_size = qwen4_vk_fitq_align_up(b.out_signs_size, b.align) + u64(e.n * size_of(f32))
		b.out_pack_size = qwen4_vk_fitq_align_up(b.out_pack_size, b.align) + u64(len(e.out_signs))
	}
}

@(private)
qwen4_vk_fitq_upload_signs_f32 :: proc(
	ctx: ^vk.Compute_Context,
	dst, staging: ^vk.Buffer,
	packed_bits: []u8,
	count: int,
	dst_offset: u64,
) -> vk.Vk_Error {
	words := fitq_bytes_as_u32(packed_bits)
	out := make([]f32, count, context.temp_allocator)
	for i in 0 ..< count {
		out[i] = quant.fitq_sign_bit_to_f32(words, i)
	}
	raw := (cast([^]u8)raw_data(out))[:count * size_of(f32)]
	return qwen4_vk_fitq_stage_copy(ctx, dst, staging, raw, dst_offset)
}

@(private)
qwen4_vk_fitq_dontneed :: proc "contextless" (data: []u8) {
	when ODIN_OS == .Linux {
		if len(data) < 4096 {
			return
		}
		start := uintptr(raw_data(data))
		end := start + uintptr(len(data))
		page := uintptr(4096)
		// Round inward so neighboring tensors sharing a page stay resident.
		aligned_start := (start + page - 1) & ~(page - 1)
		aligned_end := end & ~(page - 1)
		if aligned_end <= aligned_start {
			return
		}
		MADV_DONTNEED :: 4
		linux.syscall(linux.SYS_madvise, aligned_start, aligned_end - aligned_start, MADV_DONTNEED)
	}
}

@(private)
qwen4_vk_fitq_upload_f32_as_bf16 :: proc(
	ctx: ^vk.Compute_Context,
	dst, staging: ^vk.Buffer,
	data: []u8,
	dst_offset: u64,
) -> (size: u64, err: vk.Vk_Error) {
	vals := (cast([^]f32)raw_data(data))[:len(data)/size_of(f32)]
	out := make([]u16, len(vals), context.temp_allocator)
	for v, i in vals {
		bits := transmute(u32)v
		rounding := u32(0x7FFF) + ((bits >> 16) & 1)
		out[i] = u16((bits + rounding) >> 16)
	}
	raw := (cast([^]u8)raw_data(out))[:len(out)*size_of(u16)]
	return u64(len(raw)), qwen4_vk_fitq_stage_copy(ctx, dst, staging, raw, dst_offset)
}

@(private)
qwen4_vk_fitq_upload_entry :: proc(
	ctx: ^vk.Compute_Context,
	fv: ^Qwen4_Vk_Fitq,
	staging: ^vk.Buffer,
	w_cur, s_cur, sp_cur, op_cur: ^u64,
	sign_offs: map[int]u64,
	sign_pack_offs: map[int]u64,
	sign_uploaded: ^map[int]bool,
	sign_pack_uploaded: ^map[int]bool,
	idx: ^Fitq_Index,
	e: ^Fitq_Entry,
	reclaim := false,
) -> (ref: Qwen4_Vk_Fitq_Ref, err: Qwen4_Vk_Hybrid_Error) {
	_ = sp_cur
	if e == nil {
		return {}, .None
	}
	w := e.streams if e.kind == .Packed else e.u8_data
	w_off := qwen4_vk_fitq_align_up(w_cur^, fv.align)
	if vk_err := qwen4_vk_fitq_stage_copy(ctx, &fv.weight_buf, staging, w, w_off); vk_err != .None {
		return {}, .Vulkan
	}
	w_cur^ = w_off + u64(len(w))
	if reclaim {
		qwen4_vk_fitq_dontneed(w)
	}

	sr_off := qwen4_vk_fitq_align_up(w_cur^, fv.align)
	if vk_err := qwen4_vk_fitq_stage_copy(ctx, &fv.weight_buf, staging, e.s_row, sr_off); vk_err != .None {
		return {}, .Vulkan
	}
	w_cur^ = sr_off + u64(len(e.s_row))

	in_range := vk.Buffer_Range{}
	in_pack_range := vk.Buffer_Range{}
	if e.rot_in > 1 && e.sign_in_id >= 0 {
		off := sign_offs[e.sign_in_id]
		bits := idx.entries[e.sign_in_id].bits
		sz := u64(len(bits)) if e.kind == .Packed else u64(e.k * size_of(f32))
		if !sign_uploaded[e.sign_in_id] {
			u_err: vk.Vk_Error
			if e.kind == .Packed {
				u_err = qwen4_vk_fitq_stage_copy(ctx, &fv.signs_buf, staging, bits, off)
			} else {
				u_err = qwen4_vk_fitq_upload_signs_f32(ctx, &fv.signs_buf, staging, bits, e.k, off)
			}
			if u_err != .None {
				return {}, .Vulkan
			}
			sign_uploaded[e.sign_in_id] = true
		}
		in_range = vk.Buffer_Range{buffer = &fv.signs_buf, offset = off, size = sz}

		poff := sign_pack_offs[e.sign_in_id]
		if !sign_pack_uploaded[e.sign_in_id] {
			if u_err := qwen4_vk_fitq_stage_copy(ctx, &fv.signs_buf, staging, bits, poff); u_err != .None {
				return {}, .Vulkan
			}
			sign_pack_uploaded[e.sign_in_id] = true
		}
		in_pack_range = vk.Buffer_Range{buffer = &fv.signs_buf, offset = poff, size = u64(len(bits))}
	}

	out_range := vk.Buffer_Range{}
	out_pack_range := vk.Buffer_Range{}
	if e.rot_out > 1 && len(e.out_signs) > 0 {
		off := qwen4_vk_fitq_align_up(s_cur^, fv.align)
		f32_bytes := u64(e.n * size_of(f32))
		if vk_err := qwen4_vk_fitq_upload_signs_f32(ctx, &fv.signs_buf, staging, e.out_signs, e.n, off); vk_err != .None {
			return {}, .Vulkan
		}
		s_cur^ = off + f32_bytes
		out_range = vk.Buffer_Range{buffer = &fv.signs_buf, offset = off, size = f32_bytes}

		poff := qwen4_vk_fitq_align_up(op_cur^, fv.align)
		if vk_err := qwen4_vk_fitq_stage_copy(ctx, &fv.signs_buf, staging, e.out_signs, poff); vk_err != .None {
			return {}, .Vulkan
		}
		op_cur^ = poff + u64(len(e.out_signs))
		out_pack_range = vk.Buffer_Range{buffer = &fv.signs_buf, offset = poff, size = u64(len(e.out_signs))}
	}

	return Qwen4_Vk_Fitq_Ref{
		kind             = e.kind,
		code             = e.code,
		n                = e.n,
		k                = e.k,
		unit             = e.unit,
		rot_in           = e.rot_in,
		rot_out          = e.rot_out,
		weights_range    = vk.Buffer_Range{buffer = &fv.weight_buf, offset = w_off, size = u64(len(w))},
		s_row_range      = vk.Buffer_Range{buffer = &fv.weight_buf, offset = sr_off, size = u64(len(e.s_row))},
		in_signs         = in_range,
		out_signs        = out_range,
		in_signs_packed  = in_pack_range,
		out_signs_packed = out_pack_range,
	}, .None
}

@(private)
qwen4_vk_fitq_stage_copy :: proc(
	ctx: ^vk.Compute_Context,
	dst, staging: ^vk.Buffer,
	src: []u8,
	dst_offset: u64,
) -> vk.Vk_Error {
	if len(src) == 0 {
		return .None
	}
	done := 0
	for done < len(src) {
		chunk := min(len(src) - done, int(staging.size))
		mem.copy(staging.mapped, raw_data(src[done:]), chunk)
		if err := vk.copy_buffer(ctx, dst, staging, u64(chunk), dst_offset + u64(done), 0); err != .None {
			return err
		}
		done += chunk
	}
	return .None
}

@(private)
qwen4_vk_fitq_init :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	weights: ^Qwen4_Weights,
	options: Qwen4_Vk_Hybrid_Options,
	allocator: mem.Allocator,
	loc := #caller_location,
	init_pool := true,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	ctx := &executor.ctx
	cfg := &weights.cfg
	fv, alloc_err := new(Qwen4_Vk_Fitq, allocator, loc)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	fv.allocator = allocator
	fv.a8_block_size = weights.fitq.a8_block_size
	fv.align = max(u64(256), ctx.caps.min_storage_buffer_offset_alignment)
	vk.fitq_runtime_init(&fv.rt, ctx)
	vk.fitq_dense_runtime_init(&fv.dense_rt, ctx)
	executor.fitq_vk = fv
	defer if err != .None {
		qwen4_vk_fitq_destroy(executor, loc)
	}

	// Pass 1: measure device-local weight and deduplicated sign arenas.
	builder := Qwen4_Vk_Fitq_Builder{
		align          = fv.align,
		sign_offs      = make(map[int]u64, 256, context.temp_allocator),
		sign_pack_offs = make(map[int]u64, 256, context.temp_allocator),
	}
	qwen4_vk_fitq_measure(&builder, &weights.fitq, weights.fitq_output)
	for &block in weights.blocks {
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_hc_attn_down)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_hc_attn_up)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_hc_ffn_down)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_hc_ffn_up)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_attn_qkv)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_attn_z)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_ssm_out)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_attn_q)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_attn_k)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_attn_v)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_attn_output)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_indexer_qk)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_ple_key)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_ple_value)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_ffn_gate_shexp)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_ffn_up_shexp)
		qwen4_vk_fitq_measure(&builder, &weights.fitq, block.fitq_ffn_down_shexp)
	}
	sign_in_total := qwen4_vk_fitq_align_up(builder.sign_in_size, fv.align)
	sign_in_pack_base := sign_in_total
	for key, off in builder.sign_pack_offs {
		builder.sign_pack_offs[key] = sign_in_pack_base + off
	}
	out_signs_base := qwen4_vk_fitq_align_up(sign_in_pack_base + builder.sign_in_pack_size, fv.align)
	out_pack_base := qwen4_vk_fitq_align_up(out_signs_base + builder.out_signs_size, fv.align)
	signs_total := max(u64(256), out_pack_base + builder.out_pack_size)
	weight_total := max(u64(256), builder.weight_size)

	emb := cfg.embedding_length
	streams := cfg.hc_count * emb
	hc_norm_stride := qwen4_vk_fitq_align_up(u64(streams) * size_of(u16), fv.align)
	hc_norms_total := max(u64(256), u64(len(weights.blocks)) * 2 * hc_norm_stride)
	hc_partials_total := max(u64(256), u64(cfg.hc_count * cfg.hc_low_rank) * size_of(f32))
	qk_dim := 2 * cfg.head_count * cfg.ssm_state_size
	v_dim := cfg.ssm_time_step_rank * cfg.ssm_state_size
	idx_q := cfg.indexer_head_count * cfg.indexer_key_length
	idx_k := cfg.indexer_key_length
	fv.max_k = max(streams, max(emb, max(v_dim, cfg.shared_ff_len)))
	// Largest batched output is q+k+v+indexer_qk (or vocab logits).
	fv.max_y = max(cfg.vocab_size, max(qk_dim + 2 * v_dim, max(2 * cfg.head_count * cfg.key_length + 2 * cfg.head_count_kv * cfg.key_length + idx_q + idx_k, max(2 * cfg.shared_ff_len, streams + emb))))
	max_blocks := u64(fv.max_k / 16 + 1)

	fv.vram_bytes = weight_total + signs_total + hc_norms_total + hc_partials_total +
		u64(fv.max_k * 4) * 2 + u64(fv.max_k) + max_blocks * 8 + u64(fv.max_y * 4) * 2
	if options.vram_total_bytes > 0 && fv.vram_bytes > options.vram_total_bytes {
		return .Context_Exceeds_VRAM
	}

	w_buf, w_err := vk.create_buffer(ctx, weight_total, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST})
	if w_err != .None {
		executor.last_vk_error = w_err
		return .Vulkan
	}
	fv.weight_buf = w_buf

	s_buf, s_err := vk.create_buffer(ctx, signs_total, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST})
	if s_err != .None {
		executor.last_vk_error = s_err
		return .Vulkan
	}
	fv.signs_buf = s_buf

	hcn_b, hcn_err := vk.create_buffer(ctx, hc_norms_total, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST})
	hcp_b, hcp_err := vk.create_buffer(ctx, hc_partials_total, .Device_Local, {.STORAGE_BUFFER})
	if hcn_err != .None || hcp_err != .None {
		return .Vulkan
	}
	fv.hc_norms_buf = hcn_b
	fv.hc_partials_buf = hcp_b

	// Activation + output buffers (device-local in GPU-graph mode).
	y_kind: vk.Buffer_Kind = .Readback if init_pool else .Device_Local
	x_b, x_err := vk.create_buffer(ctx, u64(fv.max_k * size_of(f32)), .Host_Visible, {.STORAGE_BUFFER})
	r_b, r_err := vk.create_buffer(ctx, u64(fv.max_k * size_of(f32)), .Device_Local, {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST})
	aq_b, aq_err := vk.create_buffer(ctx, u64(fv.max_k), .Device_Local, {.STORAGE_BUFFER})
	as_b, as_err := vk.create_buffer(ctx, max(max_blocks * size_of(f32), u64(16) * fv.align), .Device_Local, {.STORAGE_BUFFER})
	am_b, am_err := vk.create_buffer(ctx, max(max_blocks * size_of(i32), u64(16) * fv.align), .Device_Local, {.STORAGE_BUFFER})
	y_b, y_err := vk.create_buffer(ctx, u64(fv.max_y * size_of(f32)), y_kind, {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST})
	yr_b, yr_err := vk.create_buffer(ctx, u64(fv.max_y * size_of(f32)), .Device_Local, {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST})
	if x_err != .None || r_err != .None || aq_err != .None || as_err != .None || am_err != .None || y_err != .None || yr_err != .None {
		return .Vulkan
	}
	fv.x_buf = x_b
	fv.rot_buf = r_b
	fv.a_q_buf = aq_b
	fv.a_scales_buf = as_b
	fv.a_sums_buf = am_b
	fv.y_buf = y_b
	fv.y_rot_buf = yr_b

	staging, st_err := vk.create_buffer(ctx, 16 * 1024 * 1024, .Staging, {.TRANSFER_SRC})
	if st_err != .None {
		executor.last_vk_error = st_err
		return .Vulkan
	}
	defer vk.destroy_buffer(ctx, &staging)

	w_cur: u64 = 0
	s_cur: u64 = out_signs_base
	sp_cur: u64 = sign_in_pack_base
	op_cur: u64 = out_pack_base
	sign_uploaded := make(map[int]bool, len(builder.sign_offs), context.temp_allocator)
	sign_pack_uploaded := make(map[int]bool, len(builder.sign_pack_offs), context.temp_allocator)
	idx := &weights.fitq

	reclaim_dense := !init_pool
	fv.output = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, weights.fitq_output, reclaim_dense) or_return

	layers, layers_err := make([]Qwen4_Vk_Fitq_Layer, len(weights.blocks), allocator, loc)
	if layers_err != nil {
		return .Out_Of_Memory
	}
	fv.layers = layers

	norm_cur: u64 = 0
	for &block, l in weights.blocks {
		dst := &fv.layers[l]
		dst.hc_attn_down = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_hc_attn_down, reclaim_dense) or_return
		dst.hc_attn_up = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_hc_attn_up, reclaim_dense) or_return
		dst.hc_ffn_down = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_hc_ffn_down, reclaim_dense) or_return
		dst.hc_ffn_up = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_hc_ffn_up, reclaim_dense) or_return
		if len(block.hc_attn_norm.data) > 0 {
			sz, ne := qwen4_vk_fitq_upload_f32_as_bf16(ctx, &fv.hc_norms_buf, &staging, block.hc_attn_norm.data, norm_cur)
			if ne != .None {
				return .Vulkan
			}
			dst.hc_attn_norm_bf16 = vk.Buffer_Range{buffer = &fv.hc_norms_buf, offset = norm_cur, size = sz}
			norm_cur += hc_norm_stride
		}
		if len(block.hc_ffn_norm.data) > 0 {
			sz, ne := qwen4_vk_fitq_upload_f32_as_bf16(ctx, &fv.hc_norms_buf, &staging, block.hc_ffn_norm.data, norm_cur)
			if ne != .None {
				return .Vulkan
			}
			dst.hc_ffn_norm_bf16 = vk.Buffer_Range{buffer = &fv.hc_norms_buf, offset = norm_cur, size = sz}
			norm_cur += hc_norm_stride
		}
		dst.attn_qkv = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_qkv, reclaim_dense) or_return
		dst.attn_z = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_z, reclaim_dense) or_return
		dst.ssm_out = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ssm_out, reclaim_dense) or_return
		dst.attn_q = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_q, reclaim_dense) or_return
		dst.attn_k = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_k, reclaim_dense) or_return
		dst.attn_v = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_v, reclaim_dense) or_return
		dst.attn_output = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_output, reclaim_dense) or_return
		dst.indexer_qk = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_indexer_qk, reclaim_dense) or_return
		dst.ple_key = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ple_key, reclaim_dense) or_return
		dst.ple_value = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ple_value, reclaim_dense) or_return
		dst.sh_gate = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ffn_gate_shexp, reclaim_dense) or_return
		dst.sh_up = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ffn_up_shexp, reclaim_dense) or_return
		dst.sh_down = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ffn_down_shexp, reclaim_dense) or_return
	}

	if cmd_err := vk.create_command_resources(ctx, &fv.cmd_res); cmd_err != .None {
		executor.last_vk_error = cmd_err
		return .Vulkan
	}
	if !init_pool {
		n_l := len(weights.blocks)
		d_cmds, dc_err := make([]vk.Command_Resources, n_l, allocator, loc)
		d_cached, dca_err := make([]bool, n_l, allocator, loc)
		if dc_err != nil || dca_err != nil {
			delete(d_cmds, allocator, loc)
			delete(d_cached, allocator, loc)
			return .Out_Of_Memory
		}
		fv.dense_cmds = d_cmds
		fv.dense_cached = d_cached
		for l in 0 ..< n_l {
			if e := vk.create_command_resources(ctx, &fv.dense_cmds[l]); e != .None {
				executor.last_vk_error = e
				return .Vulkan
			}
		}
		if e := vk.create_command_resources(ctx, &fv.moe_cmd); e != .None {
			executor.last_vk_error = e
			return .Vulkan
		}
		if e := vk.create_command_resources(ctx, &fv.tail_cmd); e != .None {
			executor.last_vk_error = e
			return .Vulkan
		}
	}

	refs, refs_err := make([]Qwen4_Moe_Cpu_Expert_Ref, cfg.expert_used_count, allocator, loc)
	if refs_err != nil {
		return .Out_Of_Memory
	}
	fv.expert_refs = refs
	if init_pool {
		if pool_err := qwen4_vk_fitq_pool_init(ctx, fv, weights, options, &staging, allocator, loc); pool_err != .None {
			return pool_err
		}
	}
	return .None
}

@(private)
qwen4_vk_fitq_pool_init_standalone :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	weights: ^Qwen4_Weights,
	options: Qwen4_Vk_Hybrid_Options,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> Qwen4_Vk_Hybrid_Error {
	ctx := &executor.ctx
	staging, st_err := vk.create_buffer(ctx, 16 * 1024 * 1024, .Staging, {.TRANSFER_SRC})
	if st_err != .None {
		executor.last_vk_error = st_err
		return .Vulkan
	}
	defer vk.destroy_buffer(ctx, &staging)
	qwen4_vk_fitq_pool_init(ctx, executor.fitq_vk, weights, options, &staging, allocator, loc) or_return
	// The offload tier of the batch path stages one expert in each slot.
	largest: u64
	for record in executor.fitq_vk.pool.records {
		largest = max(largest, record.total)
	}
	executor.scratch_layout.slab_stride = qwen4_vk_fitq_align_up(largest, executor.fitq_vk.align)
	// The GPU runs every expert of a prefill: the CPU gets no share.
	executor.prefill_cpu_permille = 0
	executor.prefill_cpu_fixed = true
	return .None
}

@(private)
qwen4_vk_fitq_destroy :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, loc := #caller_location) {
	fv := executor.fitq_vk
	if fv == nil {
		return
	}
	ctx := &executor.ctx
	qwen4_vk_fitq_pool_destroy(ctx, &fv.pool, loc)
	for &c in fv.dense_cmds {
		vk.destroy_command_resources(ctx, &c)
	}
	delete(fv.dense_cmds, fv.allocator, loc)
	delete(fv.dense_cached, fv.allocator, loc)
	vk.destroy_command_resources(ctx, &fv.moe_cmd)
	vk.destroy_command_resources(ctx, &fv.tail_cmd)
	vk.destroy_command_resources(ctx, &fv.cmd_res)
	vk.destroy_buffer(ctx, &fv.weight_buf)
	vk.destroy_buffer(ctx, &fv.signs_buf)
	vk.destroy_buffer(ctx, &fv.hc_norms_buf)
	vk.destroy_buffer(ctx, &fv.hc_partials_buf)
	vk.destroy_buffer(ctx, &fv.x_buf)
	vk.destroy_buffer(ctx, &fv.rot_buf)
	vk.destroy_buffer(ctx, &fv.a_q_buf)
	vk.destroy_buffer(ctx, &fv.a_scales_buf)
	vk.destroy_buffer(ctx, &fv.a_sums_buf)
	vk.destroy_buffer(ctx, &fv.y_buf)
	vk.destroy_buffer(ctx, &fv.y_rot_buf)
	vk.fitq_dense_runtime_destroy(&fv.dense_rt, ctx)
	vk.fitq_runtime_destroy(&fv.rt, ctx)
	delete(fv.layers, fv.allocator, loc)
	delete(fv.expert_refs, fv.allocator, loc)
	free(fv, fv.allocator, loc)
	executor.fitq_vk = nil
}

@(private)
qwen4_vk_fitq_project_one :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	ref: ^Qwen4_Vk_Fitq_Ref,
	src: []f32,
	dst: []f32,
) -> Qwen4_Vk_Hybrid_Error {
	return qwen4_vk_fitq_project_batch(executor, {ref}, src, {dst})
}

// qwen4_vk_fitq_project_batch runs 1 or more FITQ matrices that share `src`
// and (for Packed) share `in_signs`, rotating & quantizing once when possible.
@(private)
qwen4_vk_fitq_project_batch :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	refs: []^Qwen4_Vk_Fitq_Ref,
	src: []f32,
	dsts: [][]f32,
) -> Qwen4_Vk_Hybrid_Error {
	fv := executor.fitq_vk
	ctx := &executor.ctx
	if len(refs) == 0 {
		return .None
	}
	k := refs[0].k
	mem.copy(fv.x_buf.mapped, raw_data(src[:k]), k * size_of(f32))

	command, begin_err := vk.cmd_begin_reuse(ctx, &fv.cmd_res)
	if begin_err != .None {
		executor.last_vk_error = begin_err
		return .Vulkan
	}

	x_range := vk.Buffer_Range{buffer = &fv.x_buf, offset = 0, size = u64(k * size_of(f32))}
	rot_range := vk.Buffer_Range{buffer = &fv.rot_buf, offset = 0, size = u64(k * size_of(f32))}
	bs := quant.fitq_a8_effective_block_size(k, fv.a8_block_size)
	n_blocks := k / bs
	aq_range := vk.Buffer_Range{buffer = &fv.a_q_buf, offset = 0, size = u64(k)}
	as_range := vk.Buffer_Range{buffer = &fv.a_scales_buf, offset = 0, size = u64(n_blocks * size_of(f32))}
	am_range := vk.Buffer_Range{buffer = &fv.a_sums_buf, offset = 0, size = u64(n_blocks * size_of(i32))}

	// Check whether all refs are Packed sharing the same in_signs and block_size.
	all_packed_shared := refs[0].kind == .Packed
	for r in refs[1:] {
		if r.kind != .Packed || r.k != k || r.rot_in != refs[0].rot_in ||
		   r.in_signs.offset != refs[0].in_signs.offset {
			all_packed_shared = false
			break
		}
	}

	y_offsets: [8]int
	y_cursor := 0
	for r, i in refs {
		y_offsets[i] = y_cursor
		y_cursor += r.n
	}

	if all_packed_shared {
		r0 := refs[0]
		if r0.rot_in == 128 && bs == 128 {
			if err := vk.cmd_fitq_rotate_quantize_a8(&command, &fv.rt, x_range, r0.in_signs, aq_range, as_range, am_range, k, 1); err != .None {
				executor.last_vk_error = err
				return .Vulkan
			}
		} else {
			q_src := x_range
			if r0.rot_in > 1 {
				if err := vk.cmd_fitq_rotate_in(&command, &fv.rt, x_range, rot_range, r0.in_signs, k, r0.rot_in); err != .None {
					executor.last_vk_error = err
					return .Vulkan
				}
				vk.cmd_barrier_compute(&command)
				q_src = rot_range
			}
			if err := vk.cmd_fitq_quantize_a8(&command, &fv.rt, q_src, aq_range, as_range, am_range, k, bs); err != .None {
				executor.last_vk_error = err
				return .Vulkan
			}
		}
		vk.cmd_barrier_compute(&command)

		// All GEMVs share the prepared A8 buffers with no barriers between them.
		for r, i in refs {
			off_b := u64(y_offsets[i] * size_of(f32))
			sz_b := u64(r.n * size_of(f32))
			dst_r := vk.Buffer_Range{
				buffer = &fv.y_rot_buf if r.rot_out > 1 else &fv.y_buf,
				offset = off_b,
				size   = sz_b,
			}
			spec := quant.FITQ_SPECS[r.code]
			if err := vk.cmd_fitq_gemv_a8(
				&command, &fv.rt, r.code, r.weights_range, r.s_row_range,
				aq_range, as_range, am_range, dst_r,
				r.n, r.k, bs, 0, r.unit, spec.centre,
			); err != .None {
				executor.last_vk_error = err
				return .Vulkan
			}
		}

		any_rot_out := false
		for r in refs {
			if r.rot_out > 1 {
				any_rot_out = true
				break
			}
		}
		if any_rot_out {
			vk.cmd_barrier_compute(&command)
			for r, i in refs {
				if r.rot_out <= 1 {
					continue
				}
				off_b := u64(y_offsets[i] * size_of(f32))
				sz_b := u64(r.n * size_of(f32))
				src_r := vk.Buffer_Range{buffer = &fv.y_rot_buf, offset = off_b, size = sz_b}
				out_r := vk.Buffer_Range{buffer = &fv.y_buf, offset = off_b, size = sz_b}
				if err := vk.cmd_fitq_rotate_out(&command, &fv.rt, src_r, out_r, r.out_signs, r.n, r.rot_out); err != .None {
					executor.last_vk_error = err
					return .Vulkan
				}
			}
		}
	} else {
		for r, i in refs {
			off_b := u64(y_offsets[i] * size_of(f32))
			sz_b := u64(r.n * size_of(f32))
			out_r := vk.Buffer_Range{buffer = &fv.y_buf, offset = off_b, size = sz_b}
			yr_r := vk.Buffer_Range{buffer = &fv.y_rot_buf, offset = off_b, size = sz_b}
			if r.kind == .Packed {
				spec := quant.FITQ_SPECS[r.code]
				if err := vk.cmd_fitq_linear(
					&command, &fv.rt, r.code, r.weights_range, r.s_row_range, r.in_signs, r.out_signs,
					x_range, rot_range, aq_range, as_range, am_range,
					out_r, yr_r, r.n, r.k, bs, r.rot_in, r.rot_out, r.unit, spec.centre,
				); err != .None {
					executor.last_vk_error = err
					return .Vulkan
				}
			} else {
				if err := vk.cmd_fitq_row_i8_linear(
					&command, &fv.rt, r.weights_range, r.s_row_range, r.in_signs, r.out_signs,
					x_range, rot_range, out_r, yr_r, r.n, r.k, r.rot_in, r.rot_out, false,
				); err != .None {
					executor.last_vk_error = err
					return .Vulkan
				}
			}
		}
	}

	vk.cmd_barrier_host_read(&command)
	if sub_err := vk.cmd_end_and_submit_reuse_sync(ctx, &command, &fv.cmd_res); sub_err != .None {
		executor.last_vk_error = sub_err
		return .Vulkan
	}
	if wait_err := vk.cmd_wait_reuse(ctx, &fv.cmd_res); wait_err != .None {
		executor.last_vk_error = wait_err
		return .Vulkan
	}

	y_host := (cast([^]f32)fv.y_buf.mapped)[:y_cursor]
	for r, i in refs {
		copy(dsts[i][:r.n], y_host[y_offsets[i]:y_offsets[i] + r.n])
	}
	return .None
}

// qwen4_vk_fitq_forward_token runs one Qwen4 FITQ 2.0 token with all dense
// FITQ projections on the GPU (device-local memory) and all routed experts on
// the CPU miss path (`qwen4_moe_cpu_run_decode_fitq`).
qwen4_vk_fitq_forward_token :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	token_id: i32,
	pos: int,
	compute_logits: bool,
) -> (logits: []f32, err: Qwen4_Vk_Hybrid_Error) {
	tracy.zone("qwen4.vk_fitq_token", u64(pos))
	defer vk.mem_sample(&executor.ctx)
	cfg := &weights.cfg
	fv := executor.fitq_vk
	s := &state.scratch

	if pos == 0 {
		state.ple.history = {-1, -1}
	}
	qwen4_embed_token(weights, state, token_id, pos, s.embd)
	for stream in 0 ..< state.streams {
		copy(state.res_hc[stream * state.width : (stream + 1) * state.width], s.embd)
	}

	for layer in 0 ..< cfg.trunk_block_count {
		tracy.zone("qwen4.vk_fitq_layer", u64(layer))
		block := &weights.blocks[layer]
		fl := &fv.layers[layer]

		if block.has_ple {
			tracy.zone("qwen4.vk_fitq_ple")
			qwen4_ple_embed(state, s.ple_emb, token_id, state.ple.history)
			refs := [2]^Qwen4_Vk_Fitq_Ref{&fl.ple_key, &fl.ple_value}
			dsts := [2][]f32{s.ple_key, s.ple_value}
			qwen4_vk_fitq_project_batch(executor, refs[:], s.ple_emb, dsts[:]) or_return
			qwen4_ple_apply_projected(state, block, state.res_hc, s.ple_key, s.ple_value)
		}

		// Attn HC mix.
		tracy.zone("qwen4.vk_fitq_hc_attn")
		qwen4_vk_fitq_hc_mix(executor, state, scratch, pool, block, &fl.hc_attn_down, &fl.hc_attn_up, true) or_return

		switch block.kind {
		case .Recurrent:
			tracy.zone("qwen4.vk_fitq_gdn")
			nk := cfg.head_count
			nv := cfg.ssm_time_step_rank
			sd := cfg.ssm_state_size
			qk_dim := 2 * nk * sd
			v_dim := nv * sd
			refs := [2]^Qwen4_Vk_Fitq_Ref{&fl.attn_qkv, &fl.attn_z}
			dsts := [2][]f32{s.gdn_projected[:qk_dim + v_dim], s.gdn_projected[qk_dim + v_dim : qk_dim + 2 * v_dim]}
			qwen4_vk_fitq_project_batch(executor, refs[:], s.mixed, dsts[:]) or_return
			copy(state.fitq.y_tmp[:v_dim], s.gdn_projected[qk_dim : qk_dim + v_dim])
			qwen4_fitq_reorder_v_heads(s.gdn_projected[qk_dim : qk_dim + v_dim], state.fitq.y_tmp[:v_dim], nk, nv, sd)
			copy(state.fitq.y_tmp[:v_dim], s.gdn_projected[qk_dim + v_dim : qk_dim + 2 * v_dim])
			qwen4_fitq_reorder_v_heads(s.gdn_projected[qk_dim + v_dim : qk_dim + 2 * v_dim], state.fitq.y_tmp[:v_dim], nk, nv, sd)
			qwen4_project_vec(weights, s.gdn_beta_alpha, block.ssm_beta_alpha, s.mixed, scratch, pool)
			input := Qwen4_Gdn_Input{s.gdn_q, s.gdn_k, s.gdn_v, s.gdn_z, s.gdn_beta, s.gdn_decay}
			qwen4_gdn_prepare(state, block, &state.recurrent[layer], s.gdn_projected, s.gdn_beta_alpha, input)
			cpu.qwen4_gdn_recurrent_step(
				s.gdn_rec, state.recurrent[layer].state, input.q, input.k, input.v, input.decay, input.beta,
				nk, nv, sd, pool, .Interleaved,
			)
			qwen4_gdn_finish(cfg, block, s.gdn_gated, s.gdn_rec, input.z)
			qwen4_fitq_unreorder_v_heads(state.fitq.y_tmp[:v_dim], s.gdn_gated[:v_dim], nk, nv, sd)
			qwen4_vk_fitq_project_one(executor, &fl.ssm_out, state.fitq.y_tmp[:v_dim], s.layer_out) or_return

		case .Full_Attention, .Mtp:
			tracy.zone("qwen4.vk_fitq_attn")
			projected := Qwen4_Attention_Projected{s.attn_q_packed, s.attn_k, s.attn_v, s.idx_q, s.idx_k_raw}
			idx_q_dim := len(projected.idx_q)
			idx_k_dim := len(projected.idx_k)
			refs := [4]^Qwen4_Vk_Fitq_Ref{&fl.attn_q, &fl.attn_k, &fl.attn_v, &fl.indexer_qk}
			dsts := [4][]f32{projected.q_packed, projected.k, projected.v, state.fitq.y_tmp[:idx_q_dim + idx_k_dim]}
			qwen4_vk_fitq_project_batch(executor, refs[:], s.mixed, dsts[:]) or_return
			copy(projected.idx_q, state.fitq.y_tmp[:idx_q_dim])
			copy(projected.idx_k, state.fitq.y_tmp[idx_q_dim : idx_q_dim + idx_k_dim])
			qwen4_attention_step(state, block, layer, pos, projected, s.attn_out)
			qwen4_vk_fitq_project_one(executor, &fl.attn_output, s.attn_out, s.layer_out) or_return
		}
		cpu.qwen4_hc_inject(state.res_hc, s.layer_out, s.inject, state.streams, state.width)

		// FFN HC mix.
		tracy.zone("qwen4.vk_fitq_hc_ffn")
		qwen4_vk_fitq_hc_mix(executor, state, scratch, pool, block, &fl.hc_ffn_down, &fl.hc_ffn_up, false) or_return

		// MoE: GPU shared expert + CPU AVX2 routed experts.
		if !qwen4_router_logits(weights, s.router_logits, block, s.mixed, 1, scratch, pool) {
			return nil, .Non_Finite_Logits
		}
		if !qwen4_router_finite(s.router_logits) {
			return nil, .Non_Finite_Logits
		}
		top := cpu.qwen4_moe_route(s.experts, s.expert_weights, s.router_logits, s.router_probs)
		qwen4_vk_fitq_moe_run(executor, weights, state, block, layer, pos, top, pool) or_return

		sh_refs := [2]^Qwen4_Vk_Fitq_Ref{&fl.sh_gate, &fl.sh_up}
		sh_dsts := [2][]f32{s.shared_gate, s.shared_up}
		qwen4_vk_fitq_project_batch(executor, sh_refs[:], s.mixed, sh_dsts[:]) or_return
		cpu.swiglu(s.shared_buf, s.shared_gate, s.shared_up)
		qwen4_vk_fitq_project_one(executor, &fl.sh_down, s.shared_buf, s.shared_out) or_return
		cpu.qwen4_moe_add_shared(s.routed, s.shared_out, qwen4_f32_tensor(block.ffn_gate_inp_shexp), s.mixed)
		copy(s.layer_out, s.routed)
		cpu.qwen4_hc_inject(state.res_hc, s.layer_out, s.inject, state.streams, state.width)
	}

	qwen4_hc_head(weights, state, scratch, pool, lora = weights.lora)
	if state.ple.has_table {
		state.ple.history[0] = state.ple.history[1]
		state.ple.history[1] = token_id
	}
	state.pos = pos + 1
	executor.counters.tokens += 1
	if !compute_logits {
		return nil, .None
	}
	tracy.zone("qwen4.vk_fitq_head")
	qwen4_vk_fitq_project_one(executor, &fv.output, s.head, s.logits) or_return
	return s.logits, .None
}

@(private)
qwen4_vk_fitq_hc_mix :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	block: ^Qwen4_Block_Weights,
	down_ref, up_ref: ^Qwen4_Vk_Fitq_Ref,
	attn: bool,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &state.cfg
	s := &state.scratch
	width := state.width
	streams := state.streams
	low_rank := cfg.hc_low_rank
	flat_width := streams * width
	norm := block.hc_attn_norm if attn else block.hc_ffn_norm
	inject_view := block.hc_attn_inject if attn else block.hc_ffn_inject

	cpu.qwen4_rms_norm_streams(s.hc_normed, state.res_hc, qwen4_f32_tensor(norm), streams, width, cfg.rms_epsilon)
	qwen4_vk_fitq_project_one(executor, down_ref, s.hc_normed[:flat_width], s.hc_projection[:low_rank]) or_return
	cpu.mat_vec(s.inject[:streams], qwen4_mat_weight(inject_view), s.hc_normed[:flat_width], scratch, pool)
	for i in 0 ..< low_rank {
		s.hc_projection[i] = cpu.silu(s.hc_projection[i] / f32(streams))
	}
	for i in 0 ..< streams {
		s.inject[i] /= f32(streams)
	}
	qwen4_vk_fitq_project_one(executor, up_ref, s.hc_projection[:low_rank], s.hc_gate[:flat_width]) or_return
	for channel in 0 ..< width {
		acc := f32(0)
		for stream in 0 ..< streams {
			index := stream * width + channel
			acc += s.hc_normed[index] * cpu.sigmoid(s.hc_gate[index])
		}
		s.mixed[channel] = acc / f32(streams)
	}
	return .None
}
