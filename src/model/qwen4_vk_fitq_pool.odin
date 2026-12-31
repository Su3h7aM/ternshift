package model

import "core:mem"
import "core:slice"
import "core:sync"
import "core:thread"
import "core:time"
import "vendor:vulkan"
import quant "../quant"
import tensor "../tensor"
import tracy "../tracy"
import vk "../vk"

// Qwen4_Vk_Fitq_Expert_Meta holds within-slot offsets and FITQ metadata for
// one routed expert stored in the variable slab pool (packed u32 signs only).
@(private)
Qwen4_Vk_Fitq_Expert_Meta :: struct {
	gu_streams_off:  u64,
	gu_streams_size: u64,
	gu_srow_off:     u64,
	gu_srow_size:    u64,
	gu_code:         quant.Fitq_Code,
	gu_unit:         f32,
	gu_in_signs:     vk.Buffer_Range, // packed u32 bits (shared per layer)
	gu_out_bits:     []u8,            // borrowed packed u32 bits for fitq_swiglu_a8

	dn_streams_off:  u64,
	dn_streams_size: u64,
	dn_srow_off:     u64,
	dn_srow_size:    u64,
	dn_code:         quant.Fitq_Code,
	dn_unit:         f32,
	dn_in_bits:      []u8, // borrowed packed u32 bits for fitq_swiglu_a8
	dn_out_bits:     []u8, // borrowed packed u32 bits for fitq_moe_combine
}

// Qwen4_Vk_Fitq_Pool owns the variable-size VRAM slab pool for FITQ 2.0 routed
// experts and the scratch buffers required by `vk.fitq_moe_record_layer`.
@(private)
FITQ_ARENA_GRANULE :: u64(64 * 1024)
FITQ_ARENA_CHUNK_MAX_BYTES :: u64(1024 * 1024 * 1024)
// Owners of a segment without an expert: free, or with no memory behind it.
@(private)
FITQ_ARENA_HOLE :: i32(-1)
@(private)
FITQ_ARENA_OFFLINE :: i32(-2)

@(private)
Qwen4_Vk_Fitq_Arena_Seg :: struct {
	start_g:  u32,
	len_g:    u32,
	owner:    i32, // flat expert id, FITQ_ARENA_HOLE or FITQ_ARENA_OFFLINE
	inflight: bool,
}

@(private)
Qwen4_Vk_Fitq_Promo_Item :: struct {
	layer: int,
	eid:   int,
	flat:  int,
}

@(private)
Qwen4_Vk_Fitq_Pool :: struct {
	allocator:       mem.Allocator,
	residency:       Residency_Manager,
	records:         []Qwen4_Expert_Record,
	meta:            []Qwen4_Vk_Fitq_Expert_Meta,
	expert_signs:    vk.Buffer, // device-local packed u32 sign_in bits (deduplicated)
	// Global 64 KiB-granule arena (replaces rigid 15-class slot walls).
	arena_chunks:      []vk.Buffer,
	// The chunks are the sparse buffers of the executor, which follow the free VRAM.
	sparse:            bool,
	arena_segs:        [][dynamic]Qwen4_Vk_Fitq_Arena_Seg,
	expert_chunk:      []i32,
	expert_start_g:    []u32,
	expert_len_g:      []u32,
	expert_in_use_pos: []u64,
	uploaded:          []bool,
	expert_in_flight:  []bool,
	last_use:        []u64,
	lru_tick:        u64,
	pack_buf:           []u8,
	promo_stage:        vk.Buffer,
	stream_stage:       vk.Buffer, // Host_Visible GTT: up to 8 streamed expert records
	stream_dev:         vk.Buffer, // Device_Local: up to 8 streamed expert records
	stream_slot_stride: u64,
	// Async promotion worker (dedicated transfer queue, off critical path).
	promo_ring:         vk.Transfer_Ring,
	promo_ctx:          ^vk.Compute_Context,
	promo_weights:      ^Qwen4_Weights,
	promo_mu:           sync.Mutex,
	promo_cond:         sync.Cond,
	promo_thread:       ^thread.Thread,
	promo_stop:         bool,
	promo_busy:         bool, // the worker holds an item that is not in the queue
	promo_cur_epoch:    u64,
	promo_q:            [256]Qwen4_Vk_Fitq_Promo_Item,
	promo_head:         int,
	promo_tail:         int,
	ring_flat:          [vk.TRANSFER_RING_MAX_SLOTS]i32,
	ring_chunk:         [vk.TRANSFER_RING_MAX_SLOTS]i32,
	ring_start_g:       [vk.TRANSFER_RING_MAX_SLOTS]u32,
	// Scratch buffers for `vk.fitq_moe_record_layer` (up to 8 routed experts).
	moe_x:           vk.Buffer, // Host_Visible: [width] f32
	moe_aq_in:       vk.Buffer, // Device_Local: [width] i8
	moe_as_in:       vk.Buffer, // Device_Local: [width/128] f32
	moe_am_in:       vk.Buffer, // Device_Local: [width/128] i32
	moe_gu_out:      vk.Buffer, // Device_Local: [8 * 2 * ff] f32
	moe_aq_h:        vk.Buffer, // Device_Local: [8 * ff] i8
	moe_as_h:        vk.Buffer, // Device_Local: [8 * ff/128] f32
	moe_am_h:        vk.Buffer, // Device_Local: [8 * ff/128] i32
	moe_dn_out:      vk.Buffer, // Device_Local: [8 * width] f32
	moe_weights:     vk.Buffer, // Host_Visible: [8] f32
	moe_gu_os:       vk.Buffer, // Host_Visible: packed u32 gate_up out_signs for hits
	moe_dn_is:       vk.Buffer, // Host_Visible: packed u32 down in_signs for hits
	moe_dn_os:       vk.Buffer, // Host_Visible: packed u32 down out_signs for hits
	moe_out:         vk.Buffer, // Readback: [width] f32
	layer_count:     int,
	expert_count:    int,
	resident:        int,
	vram_bytes:      u64,
	hits:            u64,
	misses:          u64,
	streamed:        u64,
	cpu_misses:      u64,
	promotions:      u64,
}

@(private)
qwen4_vk_fitq_pool_init :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	weights: ^Qwen4_Weights,
	options: Qwen4_Vk_Hybrid_Options,
	staging: ^vk.Buffer,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Vk_Hybrid_Error) {
	ctx := &executor.ctx
	fv := executor.fitq_vk
	cfg := &weights.cfg
	n_layers := cfg.trunk_block_count
	n_experts := cfg.expert_count
	total_experts := n_layers * n_experts
	if n_layers <= 0 || n_experts <= 0 {
		return .None
	}

	align := fv.align
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	max_hits := u64(min(cfg.expert_used_count, 8))

	records, rec_err := make([]Qwen4_Expert_Record, total_experts, allocator, loc)
	if rec_err != nil {
		return .Out_Of_Memory
	}
	meta, meta_err := make([]Qwen4_Vk_Fitq_Expert_Meta, total_experts, allocator, loc)
	if meta_err != nil {
		delete(records, allocator, loc)
		return .Out_Of_Memory
	}

	// Deduplicate packed u32 gate_up sign_in bitvectors (tiny: ~0.01 MiB).
	sign_offs := make(map[int]u64, n_layers, context.temp_allocator)
	sign_size: u64 = 0
	for layer in 0 ..< n_layers {
		block := &weights.blocks[layer]
		for expert in 0 ..< n_experts {
			gu := block.fitq_experts[expert].gate_up
			if gu != nil && gu.rot_in > 1 && gu.sign_in_id >= 0 {
				if _, seen := sign_offs[gu.sign_in_id]; !seen {
					off := qwen4_vk_fitq_align_up(sign_size, align)
					sign_offs[gu.sign_in_id] = off
					sign_size = off + u64(len(weights.fitq.entries[gu.sign_in_id].bits))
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
				bits := weights.fitq.entries[gu.sign_in_id].bits
				if !sign_uploaded[gu.sign_in_id] {
					if u_err := qwen4_vk_fitq_stage_copy(ctx, &exp_signs_buf, staging, bits, off); u_err != .None {
						vk.destroy_buffer(ctx, &exp_signs_buf)
						delete(records, allocator, loc)
						delete(meta, allocator, loc)
						return .Vulkan
					}
					sign_uploaded[gu.sign_in_id] = true
				}
				gu_in = vk.Buffer_Range{buffer = &fv.pool.expert_signs, offset = off, size = u64(len(bits))}
			}
			dn_in_bits := weights.fitq.entries[dn.sign_in_id].bits if (dn.rot_in > 1 && dn.sign_in_id >= 0) else nil

			// Pack only streams + s_row in the VRAM slab (signs are packed u32, staged per layer).
			cur: u64 = 0
			gu_off := cur
			gu_st_off := qwen4_vk_fitq_align_up(cur, align)
			gu_st_sz := u64(len(gu.streams))
			cur = gu_st_off + gu_st_sz
			gu_sr_off := qwen4_vk_fitq_align_up(cur, align)
			gu_sr_sz := u64(len(gu.s_row))
			gu_end := qwen4_vk_fitq_align_up(gu_sr_off + gu_sr_sz, align)

			dn_off := gu_end
			cur = dn_off
			dn_st_off := qwen4_vk_fitq_align_up(cur, align)
			dn_st_sz := u64(len(dn.streams))
			cur = dn_st_off + dn_st_sz
			dn_sr_off := qwen4_vk_fitq_align_up(cur, align)
			dn_sr_sz := u64(len(dn.s_row))
			total := qwen4_vk_fitq_align_up(dn_sr_off + dn_sr_sz, 16)

			records[flat] = Qwen4_Expert_Record{
				fused_gate_up = true,
				gate_up       = {offset = gu_off, size = gu_end - gu_off},
				down          = {offset = dn_off, size = total - dn_off},
				total         = total,
			}
			meta[flat] = Qwen4_Vk_Fitq_Expert_Meta{
				gu_streams_off  = gu_st_off,
				gu_streams_size = gu_st_sz,
				gu_srow_off     = gu_sr_off,
				gu_srow_size    = gu_sr_sz,
				gu_code         = gu.code,
				gu_unit         = gu.unit,
				gu_in_signs     = gu_in,
				gu_out_bits     = gu.out_signs,

				dn_streams_off  = dn_st_off,
				dn_streams_size = dn_st_sz,
				dn_srow_off     = dn_sr_off,
				dn_srow_size    = dn_sr_sz,
				dn_code         = dn.code,
				dn_unit         = dn.unit,
				dn_in_bits      = dn_in_bits,
				dn_out_bits     = dn.out_signs,
			}
		}
	}

	p := &fv.pool
	p.allocator = allocator
	p.records = records
	p.meta = meta
	p.expert_signs = exp_signs_buf
	p.layer_count = n_layers
	p.expert_count = n_experts

	// Allocate fused MoE scratch buffers once before querying remaining VRAM.
	w_u := u64(width)
	ff_u := u64(ff)
	e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14: vk.Vk_Error
	p.moe_x, e1 = vk.create_buffer(ctx, w_u * size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
	p.moe_aq_in, e2 = vk.create_buffer(ctx, w_u, .Device_Local, {.STORAGE_BUFFER})
	p.moe_as_in, e3 = vk.create_buffer(ctx, max(u64(4), (w_u / 128) * size_of(f32)), .Device_Local, {.STORAGE_BUFFER})
	p.moe_am_in, e4 = vk.create_buffer(ctx, max(u64(4), (w_u / 128) * size_of(i32)), .Device_Local, {.STORAGE_BUFFER})
	p.moe_gu_out, e5 = vk.create_buffer(ctx, max_hits * 2 * ff_u * size_of(f32), .Device_Local, {.STORAGE_BUFFER})
	p.moe_aq_h, e6 = vk.create_buffer(ctx, max_hits * ff_u, .Device_Local, {.STORAGE_BUFFER})
	p.moe_as_h, e7 = vk.create_buffer(ctx, max(u64(4), max_hits * (ff_u / 128) * size_of(f32)), .Device_Local, {.STORAGE_BUFFER})
	p.moe_am_h, e8 = vk.create_buffer(ctx, max(u64(4), max_hits * (ff_u / 128) * size_of(i32)), .Device_Local, {.STORAGE_BUFFER})
	p.moe_dn_out, e9 = vk.create_buffer(ctx, max_hits * w_u * size_of(f32), .Device_Local, {.STORAGE_BUFFER})
	p.moe_weights, e10 = vk.create_buffer(ctx, max_hits * size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
	p.moe_gu_os, e11 = vk.create_buffer(ctx, max(u64(16), max_hits * 2 * ff_u / 8), .Host_Visible, {.STORAGE_BUFFER})
	p.moe_dn_is, e12 = vk.create_buffer(ctx, max(u64(16), max_hits * ff_u / 8), .Host_Visible, {.STORAGE_BUFFER})
	p.moe_dn_os, e13 = vk.create_buffer(ctx, max(u64(16), max_hits * w_u / 8), .Host_Visible, {.STORAGE_BUFFER})
	p.moe_out, e14 = vk.create_buffer(ctx, w_u * size_of(f32), .Readback, {.STORAGE_BUFFER})
	if e1 != .None || e2 != .None || e3 != .None || e4 != .None || e5 != .None || e6 != .None || e7 != .None ||
	   e8 != .None || e9 != .None || e10 != .None || e11 != .None || e12 != .None || e13 != .None || e14 != .None {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Vulkan
	}

	// The plan of the executor has the KV caches, the batch workspace and the other
	// dense buffers. Add what only FITQ has: its dense weights, the signs, the slots
	// of the streamed experts, and the slots of the offload tier of a prefill, which
	// have the size of the largest expert.
	max_rec: u64
	address_bytes: u64
	for rec in records {
		max_rec = max(max_rec, rec.total)
		address_bytes += (rec.total + FITQ_ARENA_GRANULE - 1) / FITQ_ARENA_GRANULE * FITQ_ARENA_GRANULE
	}
	executor.scratch_layout.slab_stride = qwen4_vk_fitq_align_up(max_rec, align)
	slots := max_hits + u64(qwen4_vk_hybrid_batch_offload_scratch_slots(executor.slab_stride))
	manager := &executor.residency
	manager.dense_bytes = saturating_add(manager.dense_bytes, fv.vram_bytes + sign_total + slots * executor.slab_stride)
	reserved := qwen4_vram_reserved_bytes(manager)
	follow := &executor.vram_follow
	p.sparse = follow.total_bytes > 0
	if p.sparse {
		used, _, _ := qwen4_vk_hybrid_drm_card(follow.card, ctx)
		used = saturating_add(used, qwen4_vram_evicted_bytes(follow))
		executor.plan_budget_bytes = reserved + qwen4_vram_free_target(executor, used, 0)
	}
	target_bytes := executor.plan_budget_bytes - min(executor.plan_budget_bytes, reserved)

	layout := Residency_Layout{
		dense_vram_bytes  = 0,
		kv_ssm_vram_bytes = 0,
		expert_slab_bytes = 1,
		vram_budget_bytes = target_bytes,
	}
	packing := Qwen4_Slab_Packing{
		records    = records,
		alignment  = align,
		limit      = options.slab_limit,
		per_chunk  = 16,
		expandable = false,
	}
	has_profile := false
	use_profile: ^Residency_Profile = nil
	if options.residency_profile != nil && len(options.residency_profile.scores) == total_experts {
		nonzero := 0
		for v in options.residency_profile.scores {
			if v > 0 {
				nonzero += 1
			}
		}
		if nonzero > 0 {
			has_profile = true
		}
		if nonzero >= total_experts / 2 {
			use_profile = options.residency_profile
		}
	}
	if r_err := residency_manager_init(&p.residency, layout, n_layers, n_experts, allocator, loc, packing, use_profile); r_err != .None {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Residency_Init_Failed
	}
	if has_profile {
		_ = residency_profile_seed_table(&p.residency, options.residency_profile.scores, RESIDENCY_PROFILE_PRIOR_WEIGHT)
	}

	uploaded, up_err := make([]bool, total_experts, allocator, loc)
	if up_err != nil {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Out_Of_Memory
	}
	p.uploaded = uploaded
	last_use, lu_err := make([]u64, total_experts, allocator, loc)
	if lu_err != nil {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Out_Of_Memory
	}
	p.last_use = last_use
	p.lru_tick = 1
	eif, eif_err := make([]bool, total_experts, allocator, loc)
	if eif_err != nil {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Out_Of_Memory
	}
	p.expert_in_flight = eif
	p.promo_ctx = ctx
	p.promo_weights = weights
	for &rf in p.ring_flat {
		rf = -1
	}

	total_pool_bytes: u64 = 0
	for &cls in p.residency.pools {
		if cls.count > 0 {
			total_pool_bytes += u64(cls.count) * cls.stride
		}
	}
	if p.sparse {
		// Each expert that the card can hold has an address. Memory follows.
		block := max(follow.block_bytes, FITQ_ARENA_GRANULE)
		total_pool_bytes = (min(address_bytes, follow.total_bytes) + block - 1) / block * block
	}
	// Allocate global 64 KiB-granule arena in <= 1 GiB chunks (respects maxStorageBufferRange).
	n_chunks := int((total_pool_bytes + FITQ_ARENA_CHUNK_MAX_BYTES - 1) / FITQ_ARENA_CHUNK_MAX_BYTES)
	if total_pool_bytes > 0 && n_chunks > 0 {
		arena_chunks, ac_err := make([]vk.Buffer, n_chunks, allocator, loc)
		arena_segs, as_err := make([][dynamic]Qwen4_Vk_Fitq_Arena_Seg, n_chunks, allocator, loc)
		ec, ec_err := make([]i32, total_experts, allocator, loc)
		esg, esg_err := make([]u32, total_experts, allocator, loc)
		elg, elg_err := make([]u32, total_experts, allocator, loc)
		eiup, eiup_err := make([]u64, total_experts, allocator, loc)
		if ac_err != nil || as_err != nil || ec_err != nil || esg_err != nil || elg_err != nil || eiup_err != nil {
			delete(arena_chunks, allocator, loc)
			delete(arena_segs, allocator, loc)
			delete(ec, allocator, loc)
			delete(esg, allocator, loc)
			delete(elg, allocator, loc)
			delete(eiup, allocator, loc)
			qwen4_vk_fitq_pool_destroy(ctx, p, loc)
			return .Out_Of_Memory
		}
		for &v in ec { v = -1 }
		p.arena_chunks = arena_chunks
		p.arena_segs = arena_segs
		p.expert_chunk = ec
		p.expert_start_g = esg
		p.expert_len_g = elg
		p.expert_in_use_pos = eiup

		if p.sparse {
			sparse, sparse_err := make([]vk.Sparse_Buffer, n_chunks, executor.allocator, loc)
			if sparse_err != nil {
				qwen4_vk_fitq_pool_destroy(ctx, p, loc)
				return .Out_Of_Memory
			}
			executor.sparse_slabs = sparse
		}
		vk.mem_use(.Expert_Slabs)
		rem := total_pool_bytes
		actual_total: u64 = 0
		for ci in 0 ..< n_chunks {
			chunk_bytes := min(rem, FITQ_ARENA_CHUNK_MAX_BYTES)
			chunk_bytes = (chunk_bytes / FITQ_ARENA_GRANULE) * FITQ_ARENA_GRANULE
			if chunk_bytes == 0 {
				break
			}
			buf: vk.Buffer
			b_err: vk.Vk_Error
			if p.sparse {
				executor.sparse_slabs[ci], b_err = vk.create_sparse_buffer(ctx, chunk_bytes, executor.allocator, follow.block_bytes)
				buf = executor.sparse_slabs[ci].buffer
				buf.size = chunk_bytes
			} else {
				buf, b_err = vk.create_buffer(ctx, chunk_bytes, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST})
			}
			if b_err != .None {
				executor.last_vk_error = b_err
				qwen4_vk_fitq_pool_destroy(ctx, p, loc)
				return .Vulkan
			}
			p.arena_chunks[ci] = buf
			p.arena_segs[ci] = make([dynamic]Qwen4_Vk_Fitq_Arena_Seg, 0, 1024, allocator, loc)
			append(&p.arena_segs[ci], Qwen4_Vk_Fitq_Arena_Seg{
				start_g = 0,
				len_g   = u32(chunk_bytes / FITQ_ARENA_GRANULE),
				owner   = FITQ_ARENA_OFFLINE if p.sparse else FITQ_ARENA_HOLE,
			})
			rem -= chunk_bytes
			actual_total += chunk_bytes
		}
		if p.sparse {
			if fit_err := qwen4_vram_fit(executor); fit_err != .None {
				qwen4_vk_fitq_pool_destroy(ctx, p, loc)
				return fit_err
			}
			actual_total = qwen4_vram_backed_bytes(executor)
		}
		total_pool_bytes = actual_total
	}
	p.vram_bytes = sign_total + total_pool_bytes

	pack_cap := executor.slab_stride if total_pool_bytes > 0 else 0
	if pack_cap > 0 {
		pack_buf, pk_err := make([]u8, pack_cap, allocator, loc)
		if pk_err == nil {
			p.pack_buf = pack_buf
			if ps, ps_err := vk.create_buffer(ctx, pack_cap, .Staging, {.TRANSFER_SRC}); ps_err == .None {
				p.promo_stage = ps
			}
			p.stream_slot_stride = qwen4_vk_fitq_align_up(pack_cap, align)
			stream_bytes := max_hits * p.stream_slot_stride
			if ss, ss_err := vk.create_buffer(ctx, stream_bytes, .Staging, {.TRANSFER_SRC}); ss_err == .None {
				if sd, sd_err := vk.create_buffer(ctx, stream_bytes, .Device_Local, {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST}); sd_err == .None {
					p.stream_stage = ss
					p.stream_dev = sd
				} else {
					vk.destroy_buffer(ctx, &ss)
				}
			}
			// Order preload by heat/byte from the saved profile when available;
			// otherwise round-robin across layers so every layer starts balanced.
			order := make([]int, total_experts, context.temp_allocator)
			if has_profile {
				for flat in 0 ..< total_experts {
					order[flat] = flat
				}
				scores := options.residency_profile.scores
				recs := p.records
				Sort_Ctx :: struct {
					scores: []f32,
					recs:   []Qwen4_Expert_Record,
				}
				sc := Sort_Ctx{scores, recs}
				context.user_ptr = &sc
				slice.sort_by(order, proc(a, b: int) -> bool {
					ctx := (^Sort_Ctx)(context.user_ptr)
					ra := f64(ctx.scores[a]) / f64(max(ctx.recs[a].total, 1))
					rb := f64(ctx.scores[b]) / f64(max(ctx.recs[b].total, 1))
					if ra != rb {
						return ra > rb
					}
					return a < b
				})
			} else {
				idx := 0
				for expert in 0 ..< n_experts {
					for layer in 0 ..< n_layers {
						order[idx] = layer * n_experts + expert
						idx += 1
					}
				}
			}
			for flat in order {
				layer := flat / n_experts
				expert := flat % n_experts
				block := &weights.blocks[layer]
				rec := &p.records[flat]
				need_g := u32((rec.total + FITQ_ARENA_GRANULE - 1) / FITQ_ARENA_GRANULE)
				ci, start_g, ok := qwen4_vk_fitq_arena_find_free(p, need_g, i32(flat))
				if !ok {
					continue
				}
				slot_off := u64(start_g) * FITQ_ARENA_GRANULE
				pair := block.fitq_experts[expert]
				em := &p.meta[flat]
				qwen4_vk_fitq_pack_expert(p.pack_buf[:rec.total], pair.gate_up, pair.down, em)
				if c_err := qwen4_vk_fitq_stage_copy(ctx, &p.arena_chunks[ci], staging, p.pack_buf[:rec.total], slot_off); c_err != .None {
					qwen4_vk_fitq_pool_destroy(ctx, p, loc)
					return .Vulkan
				}
				p.expert_chunk[flat] = i32(ci)
				p.expert_start_g[flat] = start_g
				p.expert_len_g[flat] = need_g
				p.uploaded[flat] = true
				p.resident += 1
				qwen4_vk_fitq_dontneed(pair.gate_up.streams)
				qwen4_vk_fitq_dontneed(pair.down.streams)
			}
		}
	}
	expert_trace_cache(total_pool_bytes, executor.plan_budget_bytes, reserved, p.resident, total_experts)
	if pack_cap > 0 && ctx.has_dedicated_transfer && ctx.caps.timeline_semaphore &&
	   vk.transfer_ring_init(ctx, &p.promo_ring, pack_cap, vk.TRANSFER_RING_MAX_SLOTS) == .None {
		if t := thread.create_and_start_with_data(rawptr(p), qwen4_vk_fitq_promo_worker); t != nil {
			p.promo_thread = t
		}
	}
	return .None
}

@(private)
qwen4_vk_fitq_pack_expert :: proc(dst: []u8, gu, dn: ^Fitq_Entry, em: ^Qwen4_Vk_Fitq_Expert_Meta) {
	copy(dst[em.gu_streams_off : em.gu_streams_off + em.gu_streams_size], gu.streams)
	copy(dst[em.gu_srow_off : em.gu_srow_off + em.gu_srow_size], gu.s_row)
	copy(dst[em.dn_streams_off : em.dn_streams_off + em.dn_streams_size], dn.streams)
	copy(dst[em.dn_srow_off : em.dn_srow_off + em.dn_srow_size], dn.s_row)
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
	if p.promo_thread != nil {
		sync.mutex_lock(&p.promo_mu)
		p.promo_stop = true
		sync.cond_broadcast(&p.promo_cond)
		sync.mutex_unlock(&p.promo_mu)
		thread.join(p.promo_thread)
		thread.destroy(p.promo_thread)
		p.promo_thread = nil
	}
	if p.promo_ring.timeline != 0 {
		// Wait directly on the timeline semaphore without touching shared ctx state.
		if p.promo_ring.retired < p.promo_ring.submitted {
			val := p.promo_ring.submitted
			wait := vulkan.SemaphoreWaitInfo{
				sType          = .SEMAPHORE_WAIT_INFO,
				semaphoreCount = 1,
				pSemaphores    = &p.promo_ring.timeline,
				pValues        = &val,
			}
			_ = vulkan.WaitSemaphores(ctx.device, &wait, max(u64))
			p.promo_ring.retired = p.promo_ring.submitted
		}
		_ = vk.transfer_ring_destroy(ctx, &p.promo_ring)
	}
	if !p.sparse {
		for &buf in p.arena_chunks {
			vk.destroy_buffer(ctx, &buf)
		}
	}
	for &segs in p.arena_segs {
		delete(segs)
	}
	delete(p.arena_chunks, p.allocator, loc)
	delete(p.arena_segs, p.allocator, loc)
	delete(p.expert_chunk, p.allocator, loc)
	delete(p.expert_start_g, p.allocator, loc)
	delete(p.expert_len_g, p.allocator, loc)
	delete(p.expert_in_use_pos, p.allocator, loc)
	delete(p.uploaded, p.allocator, loc)
	delete(p.expert_in_flight, p.allocator, loc)
	delete(p.last_use, p.allocator, loc)
	delete(p.pack_buf, p.allocator, loc)
	vk.destroy_buffer(ctx, &p.expert_signs)
	vk.destroy_buffer(ctx, &p.promo_stage)
	vk.destroy_buffer(ctx, &p.stream_stage)
	vk.destroy_buffer(ctx, &p.stream_dev)
	vk.destroy_buffer(ctx, &p.moe_x)
	vk.destroy_buffer(ctx, &p.moe_aq_in)
	vk.destroy_buffer(ctx, &p.moe_as_in)
	vk.destroy_buffer(ctx, &p.moe_am_in)
	vk.destroy_buffer(ctx, &p.moe_gu_out)
	vk.destroy_buffer(ctx, &p.moe_aq_h)
	vk.destroy_buffer(ctx, &p.moe_as_h)
	vk.destroy_buffer(ctx, &p.moe_am_h)
	vk.destroy_buffer(ctx, &p.moe_dn_out)
	vk.destroy_buffer(ctx, &p.moe_weights)
	vk.destroy_buffer(ctx, &p.moe_gu_os)
	vk.destroy_buffer(ctx, &p.moe_dn_is)
	vk.destroy_buffer(ctx, &p.moe_dn_os)
	vk.destroy_buffer(ctx, &p.moe_out)
	residency_manager_destroy(&p.residency, loc)
	delete(p.records, p.allocator, loc)
	delete(p.meta, p.allocator, loc)
	p^ = {}
}

@(private)
qwen4_vk_fitq_pool_touch :: #force_inline proc "contextless" (p: ^Qwen4_Vk_Fitq_Pool, flat: int) {
	p.lru_tick += 1
	p.last_use[flat] = p.lru_tick
}

@(private)
qwen4_vk_fitq_promo_enqueue :: proc(p: ^Qwen4_Vk_Fitq_Pool, layer, eid, flat: int) {
	if p.promo_thread == nil {
		return
	}
	sync.mutex_lock(&p.promo_mu)
	next := (p.promo_tail + 1) % len(p.promo_q)
	if next != p.promo_head {
		p.promo_q[p.promo_tail] = {layer = layer, eid = eid, flat = flat}
		p.promo_tail = next
		sync.cond_signal(&p.promo_cond)
	}
	sync.mutex_unlock(&p.promo_mu)
}

// qwen4_vk_fitq_pool_drain waits until the worker makes no more submissions. The
// offload stream of the batch path uses the same transfer queue and command pool,
// and Vulkan lets only one thread at a time use them.
@(private)
qwen4_vk_fitq_pool_drain :: proc(p: ^Qwen4_Vk_Fitq_Pool) {
	if p.promo_thread == nil {
		return
	}
	for {
		sync.mutex_lock(&p.promo_mu)
		idle := p.promo_head == p.promo_tail && !p.promo_busy
		sync.mutex_unlock(&p.promo_mu)
		if idle {
			return
		}
		time.sleep(50 * time.Microsecond)
	}
}

// qwen4_vk_fitq_pool_next_epoch releases the pins of the experts looked up before.
// Call it only after the submissions that read these experts are complete.
@(private)
qwen4_vk_fitq_pool_next_epoch :: proc(p: ^Qwen4_Vk_Fitq_Pool) {
	sync.mutex_lock(&p.promo_mu)
	p.promo_cur_epoch += 1
	sync.mutex_unlock(&p.promo_mu)
}

// qwen4_vk_fitq_arena_find_free places `owner` into the first free 64 KiB
// granule hole of size >= `need_g` during initial preload.
@(private)
qwen4_vk_fitq_arena_find_free :: proc(p: ^Qwen4_Vk_Fitq_Pool, need_g: u32, owner: i32) -> (chunk: int, start_g: u32, ok: bool) {
	for ci in 0 ..< len(p.arena_segs) {
		segs := &p.arena_segs[ci]
		for si in 0 ..< len(segs^) {
			seg := segs[si]
			if seg.owner == FITQ_ARENA_HOLE && seg.len_g >= need_g {
				start := seg.start_g
				if seg.len_g > need_g {
					segs[si] = {start_g = start, len_g = need_g, owner = owner}
					inject_at(segs, si + 1, Qwen4_Vk_Fitq_Arena_Seg{
						start_g = start + need_g,
						len_g   = seg.len_g - need_g,
						owner   = -1,
					})
				} else {
					segs[si].owner = owner
				}
				return ci, start, true
			}
		}
	}
	return 0, 0, false
}

// qwen4_vk_fitq_arena_alloc allocates a contiguous `need_g`-granule window in
// the global arena by evicting the coldest contiguous run containing no
// in-flight segment and no expert used in `cur_epoch`. Caller holds `promo_mu`.
@(private)
qwen4_vk_fitq_arena_alloc :: proc(
	p: ^Qwen4_Vk_Fitq_Pool,
	need_g: u32,
	flat: int,
	cur_epoch: u64,
	mark_inflight: bool,
) -> (chunk: int, start_g: u32, ok: bool) {
	best_c := -1
	best_i := -1
	best_j := -1
	best_max_t := max(u64)

	for ci in 0 ..< len(p.arena_segs) {
		segs := p.arena_segs[ci]
		n := len(segs)
		for si in 0 ..< n {
			seg := segs[si]
			if seg.owner == FITQ_ARENA_HOLE && !seg.inflight && seg.len_g >= need_g {
				best_c = ci; best_i = si; best_j = si + 1; best_max_t = 0
				break
			}
		}
		if best_max_t == 0 {
			break
		}
		j := 0
		cur_len: u32 = 0
		for i in 0 ..< n {
			for j < n && cur_len < need_g {
				cur_len += segs[j].len_g
				j += 1
			}
			if cur_len < need_g {
				break
			}
			blocked := false
			mx: u64 = 0
			for k := i; k < j; k += 1 {
				seg := segs[k]
				if seg.inflight || seg.owner == FITQ_ARENA_OFFLINE {
					blocked = true
					break
				}
				if seg.owner >= 0 {
					ow := int(seg.owner)
					if cur_epoch > 0 && p.expert_in_use_pos[ow] >= cur_epoch {
						blocked = true
						break
					}
					t := p.last_use[ow]
					if t > mx {
						mx = t
					}
				}
			}
			if !blocked && mx < best_max_t {
				best_max_t = mx
				best_c = ci
				best_i = i
				best_j = j
			}
			cur_len -= segs[i].len_g
		}
	}
	if best_c < 0 {
		return 0, 0, false
	}
	segs := &p.arena_segs[best_c]
	start := segs[best_i].start_g
	span_g: u32 = 0
	for k := best_i; k < best_j; k += 1 {
		span_g += segs[k].len_g
		ow := int(segs[k].owner)
		if ow >= 0 {
			p.uploaded[ow] = false
			p.expert_chunk[ow] = -1
			p.expert_len_g[ow] = 0
		}
	}
	segs[best_i] = Qwen4_Vk_Fitq_Arena_Seg{
		start_g  = start,
		len_g    = need_g,
		owner    = i32(flat),
		inflight = mark_inflight,
	}
	remove_from := best_i + 1
	if span_g > need_g {
		hole := Qwen4_Vk_Fitq_Arena_Seg{
			start_g = start + need_g,
			len_g   = span_g - need_g,
			owner   = -1,
		}
		if remove_from < best_j {
			segs[remove_from] = hole
			remove_from += 1
		} else {
			inject_at(segs, remove_from, hole)
			best_j += 1
			remove_from += 1
		}
	}
	if remove_from < best_j {
		remove_range(segs, remove_from, best_j)
	}
	p.expert_chunk[flat] = i32(best_c)
	p.expert_start_g[flat] = start
	p.expert_len_g[flat] = need_g
	if mark_inflight {
		p.expert_in_flight[flat] = true
	} else {
		p.uploaded[flat] = true
		p.expert_in_use_pos[flat] = cur_epoch
		qwen4_vk_fitq_pool_touch(p, flat)
		p.promotions += 1
	}
	return best_c, start, true
}

// qwen4_vk_fitq_arena_heat gives each sparse block the last use of its hottest
// expert, so that the least recently used blocks leave first. A block that a
// promotion writes cannot leave. Caller holds `promo_mu`.
@(private)
qwen4_vk_fitq_arena_heat :: proc(p: ^Qwen4_Vk_Fitq_Pool, heat: [][]f64, block_bytes: u64) {
	per_block := u32(block_bytes / FITQ_ARENA_GRANULE)
	for segs, chunk in p.arena_segs {
		for seg in segs {
			if seg.owner < 0 {
				continue
			}
			value := max(f64) if seg.inflight else f64(p.last_use[seg.owner] + 1)
			for block in seg.start_g / per_block ..= (seg.start_g + seg.len_g - 1) / per_block {
				heat[chunk][block] = max(heat[chunk][block], value)
			}
		}
	}
}

// qwen4_vk_fitq_arena_set_offline takes sparse block `block` out of the arena with
// the experts that touch it, or puts it back as a free hole. Caller holds
// `promo_mu`.
@(private)
qwen4_vk_fitq_arena_set_offline :: proc(p: ^Qwen4_Vk_Fitq_Pool, chunk, block: int, block_bytes: u64, offline: bool) {
	push :: proc(segs: ^[dynamic]Qwen4_Vk_Fitq_Arena_Seg, start, end: u32, owner: i32, inflight := false) {
		if start >= end {
			return
		}
		if last := len(segs) - 1; last >= 0 && owner < 0 && segs[last].owner == owner {
			segs[last].len_g += end - start
			return
		}
		append(segs, Qwen4_Vk_Fitq_Arena_Seg{start_g = start, len_g = end - start, owner = owner, inflight = inflight})
	}
	per_block := u32(block_bytes / FITQ_ARENA_GRANULE)
	first := u32(block) * per_block
	old := p.arena_segs[chunk]
	segs := make([dynamic]Qwen4_Vk_Fitq_Arena_Seg, 0, len(old) + 2, old.allocator)
	for seg in old {
		seg_end := seg.start_g + seg.len_g
		from, to := max(seg.start_g, first), min(seg_end, first + per_block)
		if from >= to {
			push(&segs, seg.start_g, seg_end, seg.owner, seg.inflight)
			continue
		}
		owner := seg.owner
		if owner >= 0 {
			ensure(!seg.inflight, "a FITQ block left the pool during an upload")
			p.uploaded[owner] = false
			p.expert_chunk[owner] = -1
			p.expert_len_g[owner] = 0
			owner = FITQ_ARENA_HOLE
		}
		push(&segs, seg.start_g, from, owner)
		push(&segs, from, to, FITQ_ARENA_OFFLINE if offline else FITQ_ARENA_HOLE)
		push(&segs, to, seg_end, owner)
	}
	delete(old)
	p.arena_segs[chunk] = segs
}

@(private)
qwen4_vk_fitq_arena_clear_inflight :: proc "contextless" (p: ^Qwen4_Vk_Fitq_Pool, chunk: int, start_g: u32, flat: int, success: bool) {
	if chunk >= 0 && chunk < len(p.arena_segs) {
		segs := p.arena_segs[chunk]
		for &seg in segs {
			if seg.start_g == start_g && seg.owner == i32(flat) {
				seg.inflight = false
				if !success {
					seg.owner = -1
				}
				break
			}
		}
	}
	if flat >= 0 && flat < len(p.expert_in_flight) {
		p.expert_in_flight[flat] = false
		if success {
			p.uploaded[flat] = true
			qwen4_vk_fitq_pool_touch(p, flat)
			p.promotions += 1
		} else {
			p.uploaded[flat] = false
			p.expert_chunk[flat] = -1
			p.expert_len_g[flat] = 0
		}
	}
}

@(private)
qwen4_vk_fitq_promo_retire :: proc(p: ^Qwen4_Vk_Fitq_Pool) {
	completed, err := vk.transfer_ring_poll(p.promo_ctx, &p.promo_ring)
	if err != .None {
		return
	}
	for p.promo_ring.retired < completed {
		ring_slot := int(p.promo_ring.retired % u64(p.promo_ring.slots))
		_, ready := vk.transfer_ring_retire(p.promo_ctx, &p.promo_ring, completed)
		if !ready {
			break
		}
		flat := int(p.ring_flat[ring_slot])
		chunk := int(p.ring_chunk[ring_slot])
		start_g := p.ring_start_g[ring_slot]
		p.ring_flat[ring_slot] = -1
		sync.mutex_lock(&p.promo_mu)
		qwen4_vk_fitq_arena_clear_inflight(p, chunk, start_g, flat, true)
		sync.mutex_unlock(&p.promo_mu)
	}
}

// qwen4_vk_fitq_promo_submit records and submits a single BufferCopy on the
// dedicated transfer queue without touching shared `ctx` tracing, sample, or
// `last_result` state used concurrently by the decode thread.
@(private)
qwen4_vk_fitq_promo_submit :: proc(
	ctx: ^vk.Compute_Context,
	ring: ^vk.Transfer_Ring,
	dst: ^vk.Buffer,
	offset: u64,
	tag: int,
	layer: int,
	copy_bytes: u64,
) -> bool {
	if vk.transfer_ring_available(ring) == 0 || dst.handle == 0 || offset > dst.size ||
	   copy_bytes == 0 || copy_bytes > ring.slot_bytes || copy_bytes > dst.size-offset ||
	   (offset|copy_bytes)%4 != 0 {
		return false
	}
	slot := ring.submitted % u64(max(ring.slots, vk.TRANSFER_RING_SLOTS))
	command := &ring.commands[slot]
	if vulkan.ResetCommandBuffer(command^, {}) != .SUCCESS {
		return false
	}
	begin := vulkan.CommandBufferBeginInfo{sType = .COMMAND_BUFFER_BEGIN_INFO}
	if vulkan.BeginCommandBuffer(command^, &begin) != .SUCCESS {
		return false
	}
	region := vulkan.BufferCopy{
		srcOffset = vulkan.DeviceSize(slot * ring.slot_bytes),
		dstOffset = vulkan.DeviceSize(dst.base + offset),
		size      = vulkan.DeviceSize(copy_bytes),
	}
	vulkan.CmdCopyBuffer(command^, ring.staging.handle, dst.handle, 1, &region)
	if vulkan.EndCommandBuffer(command^) != .SUCCESS {
		return false
	}
	value := ring.submitted + 1
	timeline := vulkan.TimelineSemaphoreSubmitInfo{
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues    = &value,
	}
	info := vulkan.SubmitInfo{
		sType                = .SUBMIT_INFO,
		pNext                = &timeline,
		commandBufferCount   = 1,
		pCommandBuffers      = command,
		signalSemaphoreCount = 1,
		pSignalSemaphores    = &ring.timeline,
	}
	if vulkan.QueueSubmit(ring.queue, 1, &info, 0) != .SUCCESS {
		return false
	}
	ring.tags[slot] = tag
	ring.layers[slot] = layer
	ring.submitted = value
	return true
}

@(private)
qwen4_vk_fitq_promo_worker :: proc(data: rawptr) {
	p := (^Qwen4_Vk_Fitq_Pool)(data)
	for {
		qwen4_vk_fitq_promo_retire(p)

		sync.mutex_lock(&p.promo_mu)
		p.promo_busy = false
		for p.promo_head == p.promo_tail && !p.promo_stop {
			if p.promo_ring.retired < p.promo_ring.submitted {
				sync.mutex_unlock(&p.promo_mu)
				time.sleep(50 * time.Microsecond)
				qwen4_vk_fitq_promo_retire(p)
				sync.mutex_lock(&p.promo_mu)
				continue
			}
			sync.cond_wait(&p.promo_cond, &p.promo_mu)
		}
		if p.promo_head == p.promo_tail && p.promo_stop {
			sync.mutex_unlock(&p.promo_mu)
			return
		}
		item := p.promo_q[p.promo_head]
		p.promo_head = (p.promo_head + 1) % len(p.promo_q)
		p.promo_busy = true
		sync.mutex_unlock(&p.promo_mu)

		for vk.transfer_ring_available(&p.promo_ring) == 0 {
			qwen4_vk_fitq_promo_retire(p)
			if vk.transfer_ring_available(&p.promo_ring) == 0 {
				time.sleep(50 * time.Microsecond)
			}
		}

		flat := item.flat
		rec := &p.records[flat]
		need_g := u32((rec.total + FITQ_ARENA_GRANULE - 1) / FITQ_ARENA_GRANULE)
		sync.mutex_lock(&p.promo_mu)
		if p.uploaded[flat] || p.expert_in_flight[flat] {
			sync.mutex_unlock(&p.promo_mu)
			continue
		}
		chunk, start_g, ok := qwen4_vk_fitq_arena_alloc(p, need_g, flat, p.promo_cur_epoch, mark_inflight = true)
		sync.mutex_unlock(&p.promo_mu)
		if !ok {
			continue
		}

		staging := vk.transfer_ring_staging(&p.promo_ring)
		if staging == nil {
			sync.mutex_lock(&p.promo_mu)
			qwen4_vk_fitq_arena_clear_inflight(p, chunk, start_g, flat, false)
			sync.mutex_unlock(&p.promo_mu)
			continue
		}
		dst_slice := (cast([^]u8)staging)[:rec.total]
		pair := p.promo_weights.blocks[item.layer].fitq_experts[item.eid]
		qwen4_vk_fitq_pack_expert(dst_slice, pair.gate_up, pair.down, &p.meta[flat])

		slot_off := u64(start_g) * FITQ_ARENA_GRANULE
		ring_slot := int(p.promo_ring.submitted % u64(p.promo_ring.slots))
		p.ring_flat[ring_slot] = i32(flat)
		p.ring_chunk[ring_slot] = i32(chunk)
		p.ring_start_g[ring_slot] = start_g
		if !qwen4_vk_fitq_promo_submit(p.promo_ctx, &p.promo_ring, &p.arena_chunks[chunk], slot_off, int(start_g), item.layer, rec.total) {
			p.ring_flat[ring_slot] = -1
			sync.mutex_lock(&p.promo_mu)
			qwen4_vk_fitq_arena_clear_inflight(p, chunk, start_g, flat, false)
			sync.mutex_unlock(&p.promo_mu)
		}
	}
}

@(private)
qwen4_vk_fitq_pool_slot :: proc(
	p: ^Qwen4_Vk_Fitq_Pool,
	layer, expert: int,
) -> (buf: ^vk.Buffer, slot_off: u64, em: ^Qwen4_Vk_Fitq_Expert_Meta, resident: bool) {
	flat := layer * p.expert_count + expert
	if p.promo_thread != nil {
		sync.mutex_lock(&p.promo_mu)
		defer sync.mutex_unlock(&p.promo_mu)
		if !p.uploaded[flat] || p.expert_in_flight[flat] {
			return nil, 0, nil, false
		}
		ci := int(p.expert_chunk[flat])
		if ci < 0 || ci >= len(p.arena_chunks) {
			return nil, 0, nil, false
		}
		assert(p.expert_len_g[flat] > 0, "FITQ arena resident expert has zero length")
		p.expert_in_use_pos[flat] = p.promo_cur_epoch
		qwen4_vk_fitq_pool_touch(p, flat)
		return &p.arena_chunks[ci], u64(p.expert_start_g[flat]) * FITQ_ARENA_GRANULE, &p.meta[flat], true
	}
	if !p.uploaded[flat] {
		return nil, 0, nil, false
	}
	ci := int(p.expert_chunk[flat])
	if ci < 0 || ci >= len(p.arena_chunks) {
		return nil, 0, nil, false
	}
	assert(p.expert_len_g[flat] > 0, "FITQ arena resident expert has zero length")
	return &p.arena_chunks[ci], u64(p.expert_start_g[flat]) * FITQ_ARENA_GRANULE, &p.meta[flat], true
}

@(private)
Fitq_Vk_Hit :: struct {
	expert_id: int,
	weight:    f32,
	buf:       ^vk.Buffer,
	slot_off:  u64,
	em:        ^Qwen4_Vk_Fitq_Expert_Meta,
}

// qwen4_vk_fitq_moe_run dispatches all VRAM-resident experts on the GPU via
// `vk.fitq_moe_record_layer` (packed u32 signs, fused SwiGLU+A8, fused combine)
// and overlaps all CPU AVX2 misses while the GPU executes.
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

	hits: [8]Fitq_Vk_Hit
	n_hits := 0
	n_misses := 0
	for slot in 0 ..< top {
		eid := s.experts[slot]
		w := s.expert_weights[slot]
		buf, off, em, ok := qwen4_vk_fitq_pool_slot(fp, layer, eid)
		if ok && n_hits < len(hits) {
			residency_record_stat(&fp.residency, layer, eid, u64(pos))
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

	gpu_submitted := false
	command: vk.Command
	if n_hits > 0 {
		tracy.zone("qwen4.vk_fitq_moe_hits")
		gu_os_bytes := (2 * ff) / 8
		dn_is_bytes := ff / 8
		dn_os_bytes := width / 8
		mem.copy(fp.moe_x.mapped, raw_data(s.mixed[:width]), width * size_of(f32))
		wt_dst := (cast([^]f32)fp.moe_weights.mapped)[:n_hits]
		gu_os_dst := (cast([^]u8)fp.moe_gu_os.mapped)[:n_hits * gu_os_bytes]
		dn_is_dst := (cast([^]u8)fp.moe_dn_is.mapped)[:n_hits * dn_is_bytes]
		dn_os_dst := (cast([^]u8)fp.moe_dn_os.mapped)[:n_hits * dn_os_bytes]

		moe_experts: [8]vk.Fitq_Moe_Expert
		for i in 0 ..< n_hits {
			h := hits[i]
			wt_dst[i] = h.weight
			copy(gu_os_dst[i * gu_os_bytes : (i + 1) * gu_os_bytes], h.em.gu_out_bits[:gu_os_bytes])
			copy(dn_is_dst[i * dn_is_bytes : (i + 1) * dn_is_bytes], h.em.dn_in_bits[:dn_is_bytes])
			copy(dn_os_dst[i * dn_os_bytes : (i + 1) * dn_os_bytes], h.em.dn_out_bits[:dn_os_bytes])
			moe_experts[i] = vk.Fitq_Moe_Expert{
				gate_code    = h.em.gu_code,
				gate_streams = {buffer = h.buf, offset = h.slot_off + h.em.gu_streams_off, size = h.em.gu_streams_size},
				gate_s_row   = {buffer = h.buf, offset = h.slot_off + h.em.gu_srow_off, size = h.em.gu_srow_size},
				gate_unit    = h.em.gu_unit,
				down_code    = h.em.dn_code,
				down_streams = {buffer = h.buf, offset = h.slot_off + h.em.dn_streams_off, size = h.em.dn_streams_size},
				down_s_row   = {buffer = h.buf, offset = h.slot_off + h.em.dn_srow_off, size = h.em.dn_srow_size},
				down_unit    = h.em.dn_unit,
			}
		}

		moe_layer := vk.Fitq_Moe_Layer{
			width             = width,
			hidden            = ff,
			block_size        = 128,
			experts           = moe_experts[:n_hits],
			has_shared        = false,
			gate_splits       = 1,
			down_splits       = 1,
			gate_up_in_signs  = hits[0].em.gu_in_signs,
			gate_up_out_signs = {buffer = &fp.moe_gu_os, offset = 0, size = u64(n_hits * gu_os_bytes)},
			down_in_signs     = {buffer = &fp.moe_dn_is, offset = 0, size = u64(n_hits * dn_is_bytes)},
			down_out_signs    = {buffer = &fp.moe_dn_os, offset = 0, size = u64(n_hits * dn_os_bytes)},
		}
		moe_scratch := vk.Fitq_Moe_Scratch{
			x               = {buffer = &fp.moe_x, offset = 0, size = fp.moe_x.size},
			a_q_in          = {buffer = &fp.moe_aq_in, offset = 0, size = fp.moe_aq_in.size},
			a_scales_in     = {buffer = &fp.moe_as_in, offset = 0, size = fp.moe_as_in.size},
			a_sums_in       = {buffer = &fp.moe_am_in, offset = 0, size = fp.moe_am_in.size},
			gate_up_out     = {buffer = &fp.moe_gu_out, offset = 0, size = u64(n_hits * 2 * ff * size_of(f32))},
			a_q_hidden      = {buffer = &fp.moe_aq_h, offset = 0, size = u64(n_hits * ff)},
			a_scales_hidden = {buffer = &fp.moe_as_h, offset = 0, size = u64(n_hits * (ff / 128) * size_of(f32))},
			a_sums_hidden   = {buffer = &fp.moe_am_h, offset = 0, size = u64(n_hits * (ff / 128) * size_of(i32))},
			down_out        = {buffer = &fp.moe_dn_out, offset = 0, size = u64(n_hits * width * size_of(f32))},
			route_weights   = {buffer = &fp.moe_weights, offset = 0, size = u64(n_hits * size_of(f32))},
			shared_gates    = {buffer = &fp.moe_weights, offset = 0, size = u64(size_of(f32))},
			residual        = {buffer = &fp.moe_x, offset = 0, size = fp.moe_x.size},
			output          = {buffer = &fp.moe_out, offset = 0, size = fp.moe_out.size},
		}

		begin_err: vk.Vk_Error
		command, begin_err = vk.cmd_begin_reuse(ctx, &fv.cmd_res)
		if begin_err != .None {
			executor.last_vk_error = begin_err
			return .Vulkan
		}
		if rec_err := vk.fitq_moe_record_layer(&command, &fv.rt, &moe_layer, &moe_scratch, 1, false); rec_err != .None {
			executor.last_vk_error = rec_err
			return .Vulkan
		}
		vk.cmd_barrier_host_read(&command)
		if sub_err := vk.cmd_end_and_submit_reuse_sync(ctx, &command, &fv.cmd_res); sub_err != .None {
			executor.last_vk_error = sub_err
			return .Vulkan
		}
		gpu_submitted = true
	}

	// Overlap CPU AVX2 misses with the in-flight GPU `fitq_moe_record_layer`!
	if n_misses > 0 {
		tracy.zone("qwen4.vk_fitq_moe_misses")
		qwen4_moe_cpu_run_decode_fitq(s.expert_down[:width], weights, state, block, s.mixed, fv.expert_refs[:n_misses], pool)
	}

	if gpu_submitted {
		if wait_err := vk.cmd_wait_reuse(ctx, &fv.cmd_res); wait_err != .None {
			executor.last_vk_error = wait_err
			return .Vulkan
		}
		gpu_out := (cast([^]f32)fp.moe_out.mapped)[:width]
		copy(s.routed[:width], gpu_out)
	}
	if n_misses > 0 {
		for j in 0 ..< width {
			s.routed[j] += s.expert_down[j]
		}
		// Promote missed experts into the global 64 KiB arena via the single slot API.
		if fp.promo_stage.handle != 0 && len(fp.pack_buf) > 0 {
			for m in 0 ..< n_misses {
				eid := fv.expert_refs[m].expert_id
				flat := layer * fp.expert_count + eid
				residency_record_stat(&fp.residency, layer, eid, u64(pos))
				if fp.promo_thread != nil {
					qwen4_vk_fitq_promo_enqueue(fp, layer, eid, flat)
					continue
				}
				if fp.uploaded[flat] {
					continue
				}
				rec := &fp.records[flat]
				need_g := u32((rec.total + FITQ_ARENA_GRANULE - 1) / FITQ_ARENA_GRANULE)
				ci, start_g, ok := qwen4_vk_fitq_arena_alloc(fp, need_g, flat, u64(pos) + 1, mark_inflight = true)
				if !ok {
					continue
				}
				slot_off := u64(start_g) * FITQ_ARENA_GRANULE
				pair := block.fitq_experts[eid]
				em := &fp.meta[flat]
				qwen4_vk_fitq_pack_expert(fp.pack_buf[:rec.total], pair.gate_up, pair.down, em)
				ok_copy := qwen4_vk_fitq_stage_copy(ctx, &fp.arena_chunks[ci], &fp.promo_stage, fp.pack_buf[:rec.total], slot_off) == .None
				qwen4_vk_fitq_arena_clear_inflight(fp, ci, start_g, flat, ok_copy)
			}
		}
	}
	return .None
}
