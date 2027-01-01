package model

import "core:mem"
import "core:sys/linux"
import quant "../quant"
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
	in_signs:         vk.Buffer_Range, // f32 sign_in vector (when rot_in > 1)
	out_signs:        vk.Buffer_Range, // f32 output sign vector (when rot_out > 1)
	in_signs_packed:  vk.Buffer_Range, // deduplicated packed u32 sign_in bits (fitq_dense)
	out_signs_packed: vk.Buffer_Range, // packed u32 out_signs bits (fitq_dense)
}

Qwen4_Vk_Fitq_Layer :: struct {
	hc_attn_down:      Qwen4_Vk_Fitq_Ref,
	hc_attn_up:        Qwen4_Vk_Fitq_Ref,
	hc_ffn_down:       Qwen4_Vk_Fitq_Ref,
	hc_ffn_up:         Qwen4_Vk_Fitq_Ref,
	hc_attn_norm_bf16: vk.Buffer_Range, // BF16 with +1.0 offset applied (fitq_hc_down)
	hc_ffn_norm_bf16:  vk.Buffer_Range, // BF16 with +1.0 offset applied (fitq_hc_down)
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
// buffers, and a `vk.Fitq_Runtime`. The shared decode and batch graphs use it for
// each FITQ matrix.
Qwen4_Vk_Fitq :: struct {
	allocator:       mem.Allocator,
	rt:              vk.Fitq_Runtime,
	dense_rt:        vk.Fitq_Dense_Runtime,
	weight_buf:      vk.Buffer,
	signs_buf:       vk.Buffer,
	hc_norms_buf:    vk.Buffer,
	hc_partials_buf: vk.Buffer,
	rot_buf:        vk.Buffer,
	a_q_buf:        vk.Buffer,
	a_scales_buf:   vk.Buffer,
	a_sums_buf:     vk.Buffer,
	y_buf:          vk.Buffer,
	y_rot_buf:      vk.Buffer,
	output:         Qwen4_Vk_Fitq_Ref,
	layers:         []Qwen4_Vk_Fitq_Layer,
	a8_block_size:  int,
	vram_bytes:     u64,
	align:          u64,
	max_k:          int,
	max_y:          int,
	pool:           Qwen4_Vk_Fitq_Pool,
	plan_pipelines: vk.Fitq_Moe_Plan_Pipelines,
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
			// Generic `hadamard_block` rotation reads f32 signs for every matrix kind.
			b.sign_in_size = off + u64(e.k * size_of(f32))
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
	qwen4_vk_fitq_dontneed(w)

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
		sz := u64(e.k * size_of(f32))
		if !sign_uploaded[e.sign_in_id] {
			if u_err := qwen4_vk_fitq_upload_signs_f32(ctx, &fv.signs_buf, staging, bits, e.k, off); u_err != .None {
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
) -> (err: Qwen4_Vk_Hybrid_Error) {
	vk.mem_use(.Weights)
	vk.copy_scope("copy.weights_upload")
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
	hc_partials_total := max(u64(256), u64(vk.fitq_dense_hc_partial_words(cfg.hc_low_rank)) * size_of(f32))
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

	// Activation + output buffers.
	r_b, r_err := vk.create_buffer(ctx, u64(fv.max_k * size_of(f32)), .Device_Local, {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST})
	aq_b, aq_err := vk.create_buffer(ctx, u64(fv.max_k), .Device_Local, {.STORAGE_BUFFER})
	as_b, as_err := vk.create_buffer(ctx, max(max_blocks * size_of(f32), u64(16) * fv.align), .Device_Local, {.STORAGE_BUFFER})
	am_b, am_err := vk.create_buffer(ctx, max(max_blocks * size_of(i32), u64(16) * fv.align), .Device_Local, {.STORAGE_BUFFER})
	y_b, y_err := vk.create_buffer(ctx, u64(fv.max_y * size_of(f32)), .Device_Local, {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST})
	yr_b, yr_err := vk.create_buffer(ctx, u64(fv.max_y * size_of(f32)), .Device_Local, {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST})
	if r_err != .None || aq_err != .None || as_err != .None || am_err != .None || y_err != .None || yr_err != .None {
		return .Vulkan
	}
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

	fv.output = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, weights.fitq_output) or_return

	layers, layers_err := make([]Qwen4_Vk_Fitq_Layer, len(weights.blocks), allocator, loc)
	if layers_err != nil {
		return .Out_Of_Memory
	}
	fv.layers = layers

	norm_cur: u64 = 0
	for &block, l in weights.blocks {
		dst := &fv.layers[l]
		dst.hc_attn_down = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_hc_attn_down) or_return
		dst.hc_attn_up = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_hc_attn_up) or_return
		dst.hc_ffn_down = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_hc_ffn_down) or_return
		dst.hc_ffn_up = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_hc_ffn_up) or_return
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
		dst.attn_qkv = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_qkv) or_return
		dst.attn_z = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_z) or_return
		dst.ssm_out = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ssm_out) or_return
		dst.attn_q = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_q) or_return
		dst.attn_k = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_k) or_return
		dst.attn_v = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_v) or_return
		dst.attn_output = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_attn_output) or_return
		dst.indexer_qk = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_indexer_qk) or_return
		dst.ple_key = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ple_key) or_return
		dst.ple_value = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ple_value) or_return
		dst.sh_gate = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ffn_gate_shexp) or_return
		dst.sh_up = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ffn_up_shexp) or_return
		dst.sh_down = qwen4_vk_fitq_upload_entry(ctx, fv, &staging, &w_cur, &s_cur, &sp_cur, &op_cur, builder.sign_offs, builder.sign_pack_offs, &sign_uploaded, &sign_pack_uploaded, idx, block.fitq_ffn_down_shexp) or_return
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
	qwen4_vk_fitq_pool_init(executor, weights, options, &staging, allocator, loc) or_return
	codes: vk.Fitq_Code_Set
	for layer in executor.fitq_vk.pool.layer_codes {
		codes += layer[0] + layer[1]
	}
	if pipeline_err := vk.fitq_moe_plan_pipelines_init(ctx, &executor.fitq_vk.plan_pipelines, codes); pipeline_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, pipeline_err)
	}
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
	vk.fitq_moe_plan_pipelines_destroy(ctx, &fv.plan_pipelines)
	vk.destroy_buffer(ctx, &fv.weight_buf)
	vk.destroy_buffer(ctx, &fv.signs_buf)
	vk.destroy_buffer(ctx, &fv.hc_norms_buf)
	vk.destroy_buffer(ctx, &fv.hc_partials_buf)
	vk.destroy_buffer(ctx, &fv.rot_buf)
	vk.destroy_buffer(ctx, &fv.a_q_buf)
	vk.destroy_buffer(ctx, &fv.a_scales_buf)
	vk.destroy_buffer(ctx, &fv.a_sums_buf)
	vk.destroy_buffer(ctx, &fv.y_buf)
	vk.destroy_buffer(ctx, &fv.y_rot_buf)
	vk.fitq_dense_runtime_destroy(&fv.dense_rt, ctx)
	vk.fitq_runtime_destroy(&fv.rt, ctx)
	delete(fv.layers, fv.allocator, loc)
	free(fv, fv.allocator, loc)
	executor.fitq_vk = nil
}

// qwen4_vk_fitq_warm_pipelines compiles every FITQ dense and packed pipeline
// once at executor load and drops it again, so the shared pipeline cache holds
// them before the first decode, MTP draft or verify step.
@(private)
qwen4_vk_fitq_warm_pipelines :: proc(ctx: ^vk.Compute_Context) {
	last_result := ctx.last_result
	rt: vk.Fitq_Dense_Runtime
	vk.fitq_dense_runtime_init(&rt, ctx)
	vk.fitq_dense_runtime_warm(&rt)
	vk.fitq_dense_runtime_destroy(&rt, ctx)
	ctx.last_result = last_result
}
