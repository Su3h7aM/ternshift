package model

import "core:fmt"
import "core:mem"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import tracy "../tracy"
import vk "../vk"

// Qwen4_Vk_Fitq_Expert_Meta holds the within-slot byte offsets and FITQ metadata
// for one routed expert stored in the variable slab pool.
@(private)
Qwen4_Vk_Fitq_Expert_Meta :: struct {
	gu_streams_off:   u64,
	gu_streams_size:  u64,
	gu_srow_off:      u64,
	gu_srow_size:     u64,
	gu_out_signs_off: u64,
	gu_out_signs_sz:  u64,
	gu_code:          quant.Fitq_Code,
	gu_unit:          f32,
	gu_rot_in:        int,
	gu_rot_out:       int,
	gu_in_signs:      vk.Buffer_Range,

	dn_streams_off:   u64,
	dn_streams_size:  u64,
	dn_srow_off:      u64,
	dn_srow_size:     u64,
	dn_out_signs_off: u64,
	dn_out_signs_sz:  u64,
	dn_code:          quant.Fitq_Code,
	dn_unit:          f32,
	dn_rot_in:        int,
	dn_rot_out:       int,
	dn_in_signs:      vk.Buffer_Range,
}

// Qwen4_Vk_Fitq_Pool owns the variable-size VRAM slab pool for FITQ 2.0 routed
// experts, backed by `Residency_Manager` and `qwen4_slab_init`.
@(private)
Qwen4_Vk_Fitq_Pool :: struct {
	allocator:    mem.Allocator,
	residency:    Residency_Manager,
	records:      []Qwen4_Expert_Record,
	meta:         []Qwen4_Vk_Fitq_Expert_Meta,
	pool_bufs:    []vk.Buffer,
	expert_signs: vk.Buffer, // device-local deduplicated f32 sign_in vectors for experts
	uploaded:     []bool,
	slot_owner:   []i32, // flat expert index currently uploaded in each slab, or -1
	pack_buf:     []u8,
	promo_stage:  vk.Buffer,
	layer_count:  int,
	expert_count: int,
	resident:     int,
	vram_bytes:   u64,
	hits:         u64,
	misses:       u64,
	promotions:   u64,
}

@(private)
qwen4_vk_fitq_pool_init :: proc(
	ctx: ^vk.Compute_Context,
	fv: ^Qwen4_Vk_Fitq,
	weights: ^Qwen4_Weights,
	options: Qwen4_Vk_Hybrid_Options,
	staging: ^vk.Buffer,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	cfg := &weights.cfg
	n_layers := cfg.trunk_block_count
	n_experts := cfg.expert_count
	total_experts := n_layers * n_experts
	if n_layers <= 0 || n_experts <= 0 {
		return .None
	}

	align := fv.align
	records, rec_err := make([]Qwen4_Expert_Record, total_experts, allocator, loc)
	if rec_err != nil {
		return .Out_Of_Memory
	}
	meta, meta_err := make([]Qwen4_Vk_Fitq_Expert_Meta, total_experts, allocator, loc)
	if meta_err != nil {
		delete(records, allocator, loc)
		return .Out_Of_Memory
	}

	// Deduplicate all routed-expert sign_in vectors into one device-local buffer.
	sign_offs := make(map[int]u64, total_experts, context.temp_allocator)
	sign_size: u64 = 0
	for layer in 0 ..< n_layers {
		block := &weights.blocks[layer]
		for expert in 0 ..< n_experts {
			pair := block.fitq_experts[expert]
			for e in ([2]^Fitq_Entry{pair.gate_up, pair.down}) {
				if e != nil && e.rot_in > 1 && e.sign_in_id >= 0 {
					if _, seen := sign_offs[e.sign_in_id]; !seen {
						off := qwen4_vk_fitq_align_up(sign_size, align)
						sign_offs[e.sign_in_id] = off
						sign_size = off + u64(e.k * size_of(f32))
					}
				}
			}
		}
	}
	sign_total := max(u64(256), sign_size)
	exp_signs_buf, es_err := vk.create_buffer(ctx, sign_total, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST})
	if es_err != .None {
		delete(records, allocator, loc)
		delete(meta, allocator, loc)
		return .Vulkan
	}

	sign_uploaded := make(map[int]bool, len(sign_offs), context.temp_allocator)
	for layer in 0 ..< n_layers {
		block := &weights.blocks[layer]
		for expert in 0 ..< n_experts {
			flat := layer * n_experts + expert
			pair := block.fitq_experts[expert]
			gu := pair.gate_up
			dn := pair.down

			gu_in := vk.Buffer_Range{}
			if gu.rot_in > 1 && gu.sign_in_id >= 0 {
				off := sign_offs[gu.sign_in_id]
				sz := u64(gu.k * size_of(f32))
				if !sign_uploaded[gu.sign_in_id] {
					if u_err := qwen4_vk_fitq_upload_signs_f32(ctx, &exp_signs_buf, staging, weights.fitq.entries[gu.sign_in_id].bits, gu.k, off); u_err != .None {
						vk.destroy_buffer(ctx, &exp_signs_buf)
						delete(records, allocator, loc)
						delete(meta, allocator, loc)
						return .Vulkan
					}
					sign_uploaded[gu.sign_in_id] = true
				}
				gu_in = vk.Buffer_Range{buffer = &fv.pool.expert_signs, offset = off, size = sz}
			}
			dn_in := vk.Buffer_Range{}
			if dn.rot_in > 1 && dn.sign_in_id >= 0 {
				off := sign_offs[dn.sign_in_id]
				sz := u64(dn.k * size_of(f32))
				if !sign_uploaded[dn.sign_in_id] {
					if u_err := qwen4_vk_fitq_upload_signs_f32(ctx, &exp_signs_buf, staging, weights.fitq.entries[dn.sign_in_id].bits, dn.k, off); u_err != .None {
						vk.destroy_buffer(ctx, &exp_signs_buf)
						delete(records, allocator, loc)
						delete(meta, allocator, loc)
						return .Vulkan
					}
					sign_uploaded[dn.sign_in_id] = true
				}
				dn_in = vk.Buffer_Range{buffer = &fv.pool.expert_signs, offset = off, size = sz}
			}

			cur: u64 = 0
			gu_off := cur
			gu_st_off := qwen4_vk_fitq_align_up(cur, align)
			gu_st_sz := u64(len(gu.streams))
			cur = gu_st_off + gu_st_sz
			gu_sr_off := qwen4_vk_fitq_align_up(cur, align)
			gu_sr_sz := u64(len(gu.s_row))
			cur = gu_sr_off + gu_sr_sz
			gu_os_off: u64 = 0
			gu_os_sz: u64 = 0
			if gu.rot_out > 1 && len(gu.out_signs) > 0 {
				gu_os_off = qwen4_vk_fitq_align_up(cur, align)
				gu_os_sz = u64(gu.n * size_of(f32))
				cur = gu_os_off + gu_os_sz
			}
			gu_end := qwen4_vk_fitq_align_up(cur, align)

			dn_off := gu_end
			cur = dn_off
			dn_st_off := qwen4_vk_fitq_align_up(cur, align)
			dn_st_sz := u64(len(dn.streams))
			cur = dn_st_off + dn_st_sz
			dn_sr_off := qwen4_vk_fitq_align_up(cur, align)
			dn_sr_sz := u64(len(dn.s_row))
			cur = dn_sr_off + dn_sr_sz
			dn_os_off: u64 = 0
			dn_os_sz: u64 = 0
			if dn.rot_out > 1 && len(dn.out_signs) > 0 {
				dn_os_off = qwen4_vk_fitq_align_up(cur, align)
				dn_os_sz = u64(dn.n * size_of(f32))
				cur = dn_os_off + dn_os_sz
			}
			total := qwen4_vk_fitq_align_up(cur, 16)

			records[flat] = Qwen4_Expert_Record{
				fused_gate_up = true,
				gate_up       = {offset = gu_off, size = gu_end - gu_off},
				down          = {offset = dn_off, size = total - dn_off},
				total         = total,
			}
			meta[flat] = Qwen4_Vk_Fitq_Expert_Meta{
				gu_streams_off   = gu_st_off,
				gu_streams_size  = gu_st_sz,
				gu_srow_off      = gu_sr_off,
				gu_srow_size     = gu_sr_sz,
				gu_out_signs_off = gu_os_off,
				gu_out_signs_sz  = gu_os_sz,
				gu_code          = gu.code,
				gu_unit          = gu.unit,
				gu_rot_in        = gu.rot_in,
				gu_rot_out       = gu.rot_out,
				gu_in_signs      = gu_in,

				dn_streams_off   = dn_st_off,
				dn_streams_size  = dn_st_sz,
				dn_srow_off      = dn_sr_off,
				dn_srow_size     = dn_sr_sz,
				dn_out_signs_off = dn_os_off,
				dn_out_signs_sz  = dn_os_sz,
				dn_code          = dn.code,
				dn_unit          = dn.unit,
				dn_rot_in        = dn.rot_in,
				dn_rot_out       = dn.rot_out,
				dn_in_signs      = dn_in,
			}
		}
	}

	budget := vk.query_memory_budget(ctx)
	free_vram: u64 = 0
	if budget.device_local_budget_bytes > budget.device_local_usage_bytes {
		free_vram = budget.device_local_budget_bytes - budget.device_local_usage_bytes
	}
	// Do not double-subtract headroom: `residency_layout_for` applies
	// `RESIDENCY_HEADROOM_BYTES` once to `vram_budget_bytes`.
	total_budget := budget.device_local_budget_bytes
	if options.vram_total_bytes > 0 {
		total_budget = max(options.vram_total_bytes, fv.vram_bytes + sign_total + free_vram)
	}
	// Never exceed what the device actually has free right now (minus 128 MiB driver slack).
	slack: u64 = 128 * 1024 * 1024
	usable_free := free_vram - slack if free_vram > slack else 0
	fixed_bytes := fv.vram_bytes + sign_total
	if total_budget > fixed_bytes + usable_free {
		total_budget = fixed_bytes + usable_free
	}

	p := &fv.pool
	p.allocator = allocator
	p.records = records
	p.meta = meta
	p.expert_signs = exp_signs_buf
	p.layer_count = n_layers
	p.expert_count = n_experts

	layout := Residency_Layout{
		dense_vram_bytes  = fixed_bytes,
		kv_ssm_vram_bytes = 0,
		expert_slab_bytes = 1,
		vram_budget_bytes = total_budget,
	}
	packing := Qwen4_Slab_Packing{
		records    = records,
		alignment  = align,
		limit      = options.slab_limit,
		per_chunk  = 16,
		expandable = false,
	}
	// Use the residency profile only if it covers most experts; otherwise
	// `qwen4_slab_allocate_ranked` leaves VRAM unused on zero-scored entries.
	use_profile: ^Residency_Profile = nil
	if options.residency_profile != nil && len(options.residency_profile.scores) == total_experts {
		nonzero := 0
		for v in options.residency_profile.scores {
			if v > 0 {
				nonzero += 1
			}
		}
		if nonzero >= total_experts / 2 {
			use_profile = options.residency_profile
		}
	}
	if r_err := residency_manager_init(&p.residency, layout, n_layers, n_experts, allocator, loc, packing, use_profile); r_err != .None {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Residency_Init_Failed
	}

	uploaded, up_err := make([]bool, total_experts, allocator, loc)
	if up_err != nil {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Out_Of_Memory
	}
	p.uploaded = uploaded
	slot_owner, so_err := make([]i32, max(p.residency.total_capacity, 1), allocator, loc)
	if so_err != nil {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Out_Of_Memory
	}
	for &o in slot_owner {
		o = -1
	}
	p.slot_owner = slot_owner

	n_pools := len(p.residency.pools)
	pool_bufs, pb_err := make([]vk.Buffer, n_pools, allocator, loc)
	if pb_err != nil {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Out_Of_Memory
	}
	p.pool_bufs = pool_bufs

	total_pool_bytes: u64 = 0
	for &cls, c in p.residency.pools {
		if cls.count <= 0 {
			continue
		}
		bytes := u64(cls.count) * cls.stride
		buf, b_err := vk.create_buffer(ctx, bytes, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST})
		if b_err != .None {
			qwen4_vk_fitq_pool_destroy(ctx, p, loc)
			return .Vulkan
		}
		p.pool_bufs[c] = buf
		total_pool_bytes += bytes
	}
	p.vram_bytes = sign_total + total_pool_bytes

	// Pre-fill VRAM pools sequentially across layers/experts so token 1 starts warm.
	pack_cap: u64 = 0
	for &cls in p.residency.pools {
		if cls.count > 0 && cls.stride > pack_cap {
			pack_cap = cls.stride
		}
	}
		pack_buf, pk_err := make([]u8, pack_cap, allocator, loc)
		if pk_err == nil && pack_cap > 0 {
			p.pack_buf = pack_buf
			if ps, ps_err := vk.create_buffer(ctx, pack_cap, .Staging, {.TRANSFER_SRC}); ps_err == .None {
				p.promo_stage = ps
			}
		for layer in 0 ..< n_layers {
			block := &weights.blocks[layer]
			for expert in 0 ..< n_experts {
				flat := layer * n_experts + expert
				rec := &p.records[flat]
				cls := &p.residency.pools[rec.class]
				if cls.next >= cls.first + cls.count {
					continue
				}
				slab := cls.next
				cls.next += 1
				local := slab - cls.first
				slot_off := u64(local) * cls.stride
				pair := block.fitq_experts[expert]
				em := &p.meta[flat]
				qwen4_vk_fitq_pack_expert(p.pack_buf[:rec.total], pair.gate_up, pair.down, em)
				if c_err := qwen4_vk_fitq_stage_copy(ctx, &p.pool_bufs[rec.class], staging, p.pack_buf[:rec.total], slot_off); c_err != .None {
					qwen4_vk_fitq_pool_destroy(ctx, p, loc)
					return .Vulkan
				}
				p.residency.slab_for_expert[flat] = i32(slab)
				p.residency.slabs[slab] = {occupant = true, layer = i32(layer), expert = i32(expert)}
				p.slot_owner[slab] = i32(flat)
				p.uploaded[flat] = true
				p.resident += 1
			}
		}
	}
	fmt.eprintfln("fitq-vk: VRAM table (MiB): size=%.1f budget=%.1f usage=%.1f free=%.1f dense_w=%.1f dense_s=%.1f exp_s=%.1f scratch=%.1f avail=%.1f pool=%.1f resident=%d/%d (%d classes)",
		f64(budget.device_local_size_bytes)/(1024*1024),
		f64(budget.device_local_budget_bytes)/(1024*1024),
		f64(budget.device_local_usage_bytes)/(1024*1024),
		f64(free_vram)/(1024*1024),
		f64(fv.weight_buf.size)/(1024*1024),
		f64(fv.signs_buf.size)/(1024*1024),
		f64(sign_total)/(1024*1024),
		f64(fv.vram_bytes - fv.weight_buf.size - fv.signs_buf.size)/(1024*1024),
		f64(usable_free)/(1024*1024),
		f64(total_pool_bytes)/(1024*1024),
		p.resident, total_experts, n_pools)
	return .None
}

@(private)
qwen4_vk_fitq_pack_expert :: proc(dst: []u8, gu, dn: ^Fitq_Entry, em: ^Qwen4_Vk_Fitq_Expert_Meta) {
	copy(dst[em.gu_streams_off : em.gu_streams_off + em.gu_streams_size], gu.streams)
	copy(dst[em.gu_srow_off : em.gu_srow_off + em.gu_srow_size], gu.s_row)
	if em.gu_out_signs_sz > 0 {
		words := fitq_bytes_as_u32(gu.out_signs)
		out := (cast([^]f32)raw_data(dst[em.gu_out_signs_off:]))[:gu.n]
		for i in 0 ..< gu.n {
			out[i] = quant.fitq_sign_bit_to_f32(words, i)
		}
	}
	copy(dst[em.dn_streams_off : em.dn_streams_off + em.dn_streams_size], dn.streams)
	copy(dst[em.dn_srow_off : em.dn_srow_off + em.dn_srow_size], dn.s_row)
	if em.dn_out_signs_sz > 0 {
		words := fitq_bytes_as_u32(dn.out_signs)
		out := (cast([^]f32)raw_data(dst[em.dn_out_signs_off:]))[:dn.n]
		for i in 0 ..< dn.n {
			out[i] = quant.fitq_sign_bit_to_f32(words, i)
		}
	}
}

@(private)
qwen4_vk_fitq_pool_destroy :: proc(
	ctx: ^vk.Compute_Context,
	p: ^Qwen4_Vk_Fitq_Pool,
	loc := #caller_location,
) {
	if p == nil {
		return
	}
	if p.hits + p.misses > 0 {
		total_acc := p.hits + p.misses
		fmt.eprintfln("fitq-vk: expert cache hits=%d misses=%d (miss_rate=%.1f%%) promotions=%d",
			p.hits, p.misses, 100.0 * f64(p.misses) / f64(total_acc), p.promotions)
	}
	for &buf in p.pool_bufs {
		vk.destroy_buffer(ctx, &buf)
	}
	delete(p.pool_bufs, p.allocator, loc)
	delete(p.uploaded, p.allocator, loc)
	delete(p.slot_owner, p.allocator, loc)
	delete(p.pack_buf, p.allocator, loc)
	vk.destroy_buffer(ctx, &p.expert_signs)
	vk.destroy_buffer(ctx, &p.promo_stage)
	residency_manager_destroy(&p.residency, loc)
	delete(p.records, p.allocator, loc)
	delete(p.meta, p.allocator, loc)
	p^ = {}
}

@(private)
qwen4_vk_fitq_pool_slot :: proc(
	p: ^Qwen4_Vk_Fitq_Pool,
	layer, expert: int,
) -> (buf: ^vk.Buffer, slot_off: u64, em: ^Qwen4_Vk_Fitq_Expert_Meta, resident: bool) {
	flat := layer * p.expert_count + expert
	if !p.uploaded[flat] {
		return nil, 0, nil, false
	}
	slab := p.residency.slab_for_expert[flat]
	if slab < 0 {
		return nil, 0, nil, false
	}
	rec := &p.records[flat]
	cls := &p.residency.pools[rec.class]
	local := int(slab) - cls.first
	return &p.pool_bufs[rec.class], u64(local) * cls.stride, &p.meta[flat], true
}

@(private)
Fitq_Vk_Hit :: struct {
	expert_id: int,
	weight:    f32,
	buf:       ^vk.Buffer,
	slot_off:  u64,
	em:        ^Qwen4_Vk_Fitq_Expert_Meta,
}

// qwen4_vk_fitq_moe_run runs all VRAM-resident experts on the GPU (batched
// gate_up sharing one prepared input, grouped by code with no barrier inside
// the phase; then batched down) and all misses on CPU AVX2.
@(private)
qwen4_vk_fitq_moe_run :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	block: ^Qwen4_Block_Weights,
	layer, pos: int,
	top: int,
	pool: ^tensor.Thread_Pool,
) -> Qwen4_Vk_Hybrid_Error {
	fv := executor.fitq_vk
	fp := &fv.pool
	ctx := &executor.ctx
	cfg := &weights.cfg
	s := &state.scratch
	width := cfg.embedding_length
	ff := cfg.expert_ff_len

	hits: [16]Fitq_Vk_Hit
	n_hits := 0
	n_misses := 0
	for slot in 0 ..< top {
		eid := s.experts[slot]
		w := s.expert_weights[slot]
		buf, off, em, ok := qwen4_vk_fitq_pool_slot(fp, layer, eid)
		// Only read slots that were uploaded; dynamic promotion is wired separately.
		if ok && n_hits < len(hits) {
			_ = residency_record_access(&fp.residency, layer, eid, u64(pos))
			hits[n_hits] = {expert_id = eid, weight = w, buf = buf, slot_off = off, em = em}
			n_hits += 1
			fp.hits += 1
		} else {
			fv.expert_refs[n_misses] = {expert_id = eid, weight = w}
			n_misses += 1
			fp.misses += 1
		}
	}

	qwen4_moe_cpu_clear(s.routed[:width])

	if n_hits > 0 {
		tracy.zone("qwen4.vk_fitq_moe_hits")
		gu_n := 2 * ff
		gu_bs := quant.fitq_a8_effective_block_size(width, fv.a8_block_size)
		gu_nb := width / gu_bs

		// Phase 1: gate_up for all resident hits (1 shared rotate+quantize, GEMVs grouped by code).
		mem.copy(fv.x_buf.mapped, raw_data(s.mixed[:width]), width * size_of(f32))
		command, begin_err := vk.cmd_begin_reuse(ctx, &fv.cmd_res)
		if begin_err != .None {
			executor.last_vk_error = begin_err
			return .Vulkan
		}
		x_r := vk.Buffer_Range{buffer = &fv.x_buf, offset = 0, size = u64(width * size_of(f32))}
		aq_r := vk.Buffer_Range{buffer = &fv.a_q_buf, offset = 0, size = u64(width)}
		as_r := vk.Buffer_Range{buffer = &fv.a_scales_buf, offset = 0, size = u64(gu_nb * size_of(f32))}
		am_r := vk.Buffer_Range{buffer = &fv.a_sums_buf, offset = 0, size = u64(gu_nb * size_of(i32))}
		if err := vk.cmd_fitq_rotate_quantize_a8(&command, &fv.rt, x_r, hits[0].em.gu_in_signs, aq_r, as_r, am_r, width, 1); err != .None {
			executor.last_vk_error = err
			return .Vulkan
		}
		vk.cmd_barrier_compute(&command)

		// Emit GEMVs grouped by code so pipelines bind once per code; no barrier inside phase.
		for code in quant.Fitq_Code {
			for i in 0 ..< n_hits {
				h := hits[i]
				if h.em.gu_code != code {
					continue
				}
				off_b := u64(i * gu_n * size_of(f32))
				sz_b := u64(gu_n * size_of(f32))
				dst_r := vk.Buffer_Range{
					buffer = &fv.y_rot_buf if h.em.gu_rot_out > 1 else &fv.y_buf,
					offset = off_b,
					size   = sz_b,
				}
				st_r := vk.Buffer_Range{buffer = h.buf, offset = h.slot_off + h.em.gu_streams_off, size = h.em.gu_streams_size}
				sr_r := vk.Buffer_Range{buffer = h.buf, offset = h.slot_off + h.em.gu_srow_off, size = h.em.gu_srow_size}
				if err := vk.cmd_fitq_gemv_a8(
					&command, &fv.rt, h.em.gu_code, st_r, sr_r, aq_r, as_r, am_r, dst_r,
					gu_n, width, gu_bs, 0, h.em.gu_unit, quant.FITQ_SPECS[h.em.gu_code].centre,
				); err != .None {
					executor.last_vk_error = err
					return .Vulkan
				}
			}
		}
		vk.cmd_barrier_compute(&command)
		for i in 0 ..< n_hits {
			h := hits[i]
			if h.em.gu_rot_out <= 1 {
				continue
			}
			off_b := u64(i * gu_n * size_of(f32))
			sz_b := u64(gu_n * size_of(f32))
			src_r := vk.Buffer_Range{buffer = &fv.y_rot_buf, offset = off_b, size = sz_b}
			out_r := vk.Buffer_Range{buffer = &fv.y_buf, offset = off_b, size = sz_b}
			os_r := vk.Buffer_Range{buffer = h.buf, offset = h.slot_off + h.em.gu_out_signs_off, size = h.em.gu_out_signs_sz}
			if err := vk.cmd_fitq_rotate_out(&command, &fv.rt, src_r, out_r, os_r, gu_n, h.em.gu_rot_out); err != .None {
				executor.last_vk_error = err
				return .Vulkan
			}
		}
		vk.cmd_barrier_host_read(&command)
		if err := vk.cmd_end_and_submit_reuse_sync(ctx, &command, &fv.cmd_res); err != .None {
			executor.last_vk_error = err
			return .Vulkan
		}
		if err := vk.cmd_wait_reuse(ctx, &fv.cmd_res); err != .None {
			executor.last_vk_error = err
			return .Vulkan
		}

		// SwiGLU into x_buf for phase 2 (`down`).
		gu_host := (cast([^]f32)fv.y_buf.mapped)[:n_hits * gu_n]
		x_host := (cast([^]f32)fv.x_buf.mapped)[:n_hits * ff]
		for i in 0 ..< n_hits {
			base := i * gu_n
			cpu.swiglu(x_host[i * ff : (i + 1) * ff], gu_host[base : base + ff], gu_host[base + ff : base + gu_n])
		}

		// Phase 2: down for all resident hits (separate per-expert sign_in, grouped by code).
		dn_bs := quant.fitq_a8_effective_block_size(ff, fv.a8_block_size)
		dn_nb := ff / dn_bs
		command, begin_err = vk.cmd_begin_reuse(ctx, &fv.cmd_res)
		if begin_err != .None {
			executor.last_vk_error = begin_err
			return .Vulkan
		}
		scale_stride := qwen4_vk_fitq_align_up(u64(dn_nb * size_of(f32)), fv.align)
		for i in 0 ..< n_hits {
			h := hits[i]
			dx_r := vk.Buffer_Range{buffer = &fv.x_buf, offset = u64(i * ff * size_of(f32)), size = u64(ff * size_of(f32))}
			daq_r := vk.Buffer_Range{buffer = &fv.a_q_buf, offset = u64(i * ff), size = u64(ff)}
			das_r := vk.Buffer_Range{buffer = &fv.a_scales_buf, offset = u64(i) * scale_stride, size = u64(dn_nb * size_of(f32))}
			dam_r := vk.Buffer_Range{buffer = &fv.a_sums_buf, offset = u64(i) * scale_stride, size = u64(dn_nb * size_of(i32))}
			if err := vk.cmd_fitq_rotate_quantize_a8(&command, &fv.rt, dx_r, h.em.dn_in_signs, daq_r, das_r, dam_r, ff, 1); err != .None {
				executor.last_vk_error = err
				return .Vulkan
			}
		}
		vk.cmd_barrier_compute(&command)

		for code in quant.Fitq_Code {
			for i in 0 ..< n_hits {
				h := hits[i]
				if h.em.dn_code != code {
					continue
				}
				daq_r := vk.Buffer_Range{buffer = &fv.a_q_buf, offset = u64(i * ff), size = u64(ff)}
				das_r := vk.Buffer_Range{buffer = &fv.a_scales_buf, offset = u64(i) * scale_stride, size = u64(dn_nb * size_of(f32))}
				dam_r := vk.Buffer_Range{buffer = &fv.a_sums_buf, offset = u64(i) * scale_stride, size = u64(dn_nb * size_of(i32))}
				off_b := u64(i * width * size_of(f32))
				sz_b := u64(width * size_of(f32))
				dst_r := vk.Buffer_Range{
					buffer = &fv.y_rot_buf if h.em.dn_rot_out > 1 else &fv.y_buf,
					offset = off_b,
					size   = sz_b,
				}
				st_r := vk.Buffer_Range{buffer = h.buf, offset = h.slot_off + h.em.dn_streams_off, size = h.em.dn_streams_size}
				sr_r := vk.Buffer_Range{buffer = h.buf, offset = h.slot_off + h.em.dn_srow_off, size = h.em.dn_srow_size}
				if err := vk.cmd_fitq_gemv_a8(
					&command, &fv.rt, h.em.dn_code, st_r, sr_r, daq_r, das_r, dam_r, dst_r,
					width, ff, dn_bs, 0, h.em.dn_unit, quant.FITQ_SPECS[h.em.dn_code].centre,
				); err != .None {
					executor.last_vk_error = err
					return .Vulkan
				}
			}
		}
		vk.cmd_barrier_compute(&command)
		for i in 0 ..< n_hits {
			h := hits[i]
			if h.em.dn_rot_out <= 1 {
				continue
			}
			off_b := u64(i * width * size_of(f32))
			sz_b := u64(width * size_of(f32))
			src_r := vk.Buffer_Range{buffer = &fv.y_rot_buf, offset = off_b, size = sz_b}
			out_r := vk.Buffer_Range{buffer = &fv.y_buf, offset = off_b, size = sz_b}
			os_r := vk.Buffer_Range{buffer = h.buf, offset = h.slot_off + h.em.dn_out_signs_off, size = h.em.dn_out_signs_sz}
			if err := vk.cmd_fitq_rotate_out(&command, &fv.rt, src_r, out_r, os_r, width, h.em.dn_rot_out); err != .None {
				executor.last_vk_error = err
				return .Vulkan
			}
		}
		vk.cmd_barrier_host_read(&command)
		if err := vk.cmd_end_and_submit_reuse_sync(ctx, &command, &fv.cmd_res); err != .None {
			executor.last_vk_error = err
			return .Vulkan
		}
		if err := vk.cmd_wait_reuse(ctx, &fv.cmd_res); err != .None {
			executor.last_vk_error = err
			return .Vulkan
		}

		dn_host := (cast([^]f32)fv.y_buf.mapped)[:n_hits * width]
		for i in 0 ..< n_hits {
			wt := hits[i].weight
			base := i * width
			for j in 0 ..< width {
				s.routed[j] += wt * dn_host[base + j]
			}
		}
	}

	if n_misses > 0 {
		tracy.zone("qwen4.vk_fitq_moe_misses")
		qwen4_moe_cpu_run_decode_fitq(s.expert_down[:width], weights, state, block, s.mixed, fv.expert_refs[:n_misses], pool)
		for j in 0 ..< width {
			s.routed[j] += s.expert_down[j]
		}
		// Promote hot missed experts after the GPU hits and CPU misses finish.
		if fp.promo_stage.handle != 0 && len(fp.pack_buf) > 0 {
			for m in 0 ..< n_misses {
				eid := fv.expert_refs[m].expert_id
				flat := layer * fp.expert_count + eid
				if residency_record_access(&fp.residency, layer, eid, u64(pos)) == .Promoted {
					slab := fp.residency.slab_for_expert[flat]
					if slab < 0 || int(slab) >= len(fp.slot_owner) {
						continue
					}
					if old := fp.slot_owner[slab]; old >= 0 && int(old) < len(fp.uploaded) {
						fp.uploaded[old] = false
					}
					rec := &fp.records[flat]
					cls := &fp.residency.pools[rec.class]
					local := int(slab) - cls.first
					slot_off := u64(local) * cls.stride
					pair := block.fitq_experts[eid]
					em := &fp.meta[flat]
					qwen4_vk_fitq_pack_expert(fp.pack_buf[:rec.total], pair.gate_up, pair.down, em)
					if qwen4_vk_fitq_stage_copy(ctx, &fp.pool_bufs[rec.class], &fp.promo_stage, fp.pack_buf[:rec.total], slot_off) == .None {
						fp.slot_owner[slab] = i32(flat)
						fp.uploaded[flat] = true
						fp.promotions += 1
					} else {
						fp.slot_owner[slab] = -1
						fp.uploaded[flat] = false
					}
				}
			}
		}
	}
	return .None
}
