package model

import "core:mem"
import "core:slice"
import "core:sync"
import "core:thread"
import "core:time"
import "vendor:vulkan"
import quant "../quant"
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
// QWEN4_VK_FITQ_PLAN_TOKENS is the largest window that a GPU plan has.
@(private)
QWEN4_VK_FITQ_PLAN_TOKENS :: 5

@(private)
FITQ_ARENA_GRANULE :: u64(64 * 1024)
FITQ_ARENA_CHUNK_MAX_BYTES :: u64(1024 * 1024 * 1024)
// Owners of a segment without an expert: free, or with no memory behind it.
@(private)
FITQ_ARENA_HOLE :: i32(-1)
@(private)
FITQ_ARENA_OFFLINE :: i32(-2)
@(private)
FITQ_HEAT_DECAY_TICKS :: u64(8192)
@(private)
FITQ_HEAT_PRELOAD_CAP :: f32(64.0)
@(private)
FITQ_HEAT_FLOOR :: f32(1e-4)

@(private)
Qwen4_Vk_Fitq_Arena_Seg :: struct {
	start_g:  u32,
	len_g:    u32,
	owner:    i32, // flat expert id, FITQ_ARENA_HOLE or FITQ_ARENA_OFFLINE
	inflight: bool,
}

@(private)
Qwen4_Vk_Fitq_Promo_Item :: struct {
	layer:   int,
	eid:     int,
	flat:    int,
	chunk:   int,
	start_g: u32,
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
	heat:            []f32,
	heat_window:     u64,
	pack_buf:           []u8,
	promo_stage:        vk.Buffer,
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
	promo_ready:        int, // the worker takes the items before this one
	ring_flat:          [vk.TRANSFER_RING_MAX_SLOTS]i32,
	ring_chunk:         [vk.TRANSFER_RING_MAX_SLOTS]i32,
	ring_start_g:       [vk.TRANSFER_RING_MAX_SLOTS]u32,
	// Activations of the planned layer, for each token of the largest window, device-local.
	moe_aq_in:       vk.Buffer, // [width] i8
	moe_as_in:       vk.Buffer, // [width / 128] f32
	moe_am_in:       vk.Buffer, // [width / 128] i32
	moe_gu_out:      vk.Buffer, // [8 * 2 * ff] f32
	moe_aq_h:        vk.Buffer, // [8 * ff] i8
	moe_as_h:        vk.Buffer, // [8 * ff/128] f32
	moe_am_h:        vk.Buffer, // [8 * ff/128] i32
	moe_dn_out:      vk.Buffer, // [8 * width] f32
	// What a GPU plan reads of each expert of the model, a row for each [layer][expert].
	moe_gu_os:       vk.Buffer, // packed gate_up out_signs
	moe_dn_is:       vk.Buffer, // packed down in_signs
	moe_dn_os:       vk.Buffer, // packed down out_signs
	moe_codes:       vk.Buffer, // vk.Fitq_Moe_Plan_Codes
	moe_plan:        vk.Buffer, // vk.Fitq_Moe_Plan_Row, written by the planner
	layer_codes:     [][2]vk.Fitq_Code_Set, // codes of gate_up and down
	layer_count:     int,
	expert_count:    int,
	resident:        int,
	vram_bytes:      u64,
	hits:            u64,
	misses:          u64,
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
	vk.mem_use(.Expert_Slabs)
	vk.copy_scope("copy.expert_upload")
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
	Scratch :: struct {
		buffer: ^vk.Buffer,
		bytes:  u64,
		kind:   vk.Buffer_Kind,
	}
	rows := u64(QWEN4_VK_FITQ_PLAN_TOKENS)
	scratch := [?]Scratch{
		{&p.moe_aq_in, rows * w_u, .Device_Local},
		{&p.moe_as_in, rows * w_u / 128 * size_of(f32), .Device_Local},
		{&p.moe_am_in, rows * w_u / 128 * size_of(i32), .Device_Local},
		{&p.moe_gu_out, rows * max_hits * 2 * ff_u * size_of(f32), .Device_Local},
		{&p.moe_aq_h, rows * max_hits * ff_u, .Device_Local},
		{&p.moe_as_h, rows * max_hits * (ff_u / 128) * size_of(f32), .Device_Local},
		{&p.moe_am_h, rows * max_hits * (ff_u / 128) * size_of(i32), .Device_Local},
		{&p.moe_dn_out, rows * max_hits * w_u * size_of(f32), .Device_Local},
		{&p.moe_plan, u64(vk.fitq_moe_plan_table_rows(QWEN4_VK_FITQ_PLAN_TOKENS * cfg.expert_used_count) * size_of(vk.Fitq_Moe_Plan_Row)), .Device_Local},
		{&p.moe_gu_os, u64(total_experts) * 2 * ff_u / 8, .Device_Mapped},
		{&p.moe_dn_is, u64(total_experts) * ff_u / 8, .Device_Mapped},
		{&p.moe_dn_os, u64(total_experts) * w_u / 8, .Device_Mapped},
		{&p.moe_codes, u64(total_experts * size_of(vk.Fitq_Moe_Plan_Codes)), .Device_Mapped},
	}
	for item in scratch {
		vk.mem_use(.Compute)
		buffer, buffer_err := vk.create_buffer(ctx, item.bytes, item.kind, {.STORAGE_BUFFER})
		if buffer_err != .None {
			qwen4_vk_fitq_pool_destroy(ctx, p, loc)
			return .Vulkan
		}
		item.buffer^ = buffer
	}
	layer_codes, codes_err := make([][2]vk.Fitq_Code_Set, n_layers, allocator, loc)
	if codes_err != nil {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Out_Of_Memory
	}
	p.layer_codes = layer_codes
	plan_codes := ([^]vk.Fitq_Moe_Plan_Codes)(p.moe_codes.mapped)
	for &em, flat in meta {
		copy(qwen4_vk_fitq_sign_row(&p.moe_gu_os, total_experts, flat), em.gu_out_bits)
		copy(qwen4_vk_fitq_sign_row(&p.moe_dn_is, total_experts, flat), em.dn_in_bits)
		copy(qwen4_vk_fitq_sign_row(&p.moe_dn_os, total_experts, flat), em.dn_out_bits)
		plan_codes[flat] = {
			gate_streams = u32(em.gu_streams_off / 4), gate_s_row = u32(em.gu_srow_off / 4), gate_unit = em.gu_unit,
			down_streams = u32(em.dn_streams_off / 4), down_s_row = u32(em.dn_srow_off / 4), down_unit = em.dn_unit,
			codes = u32(em.gu_code) | u32(em.dn_code) << 8,
		}
		p.layer_codes[flat / n_experts] |= {{em.gu_code}, {em.dn_code}}
	}

	// The plan of the executor has the KV caches, the batch workspace and the other
	// dense buffers. Add what only FITQ has: its dense weights, the signs, and the
	// slots of the offload tier of a prefill, which have the size of the largest expert.
	max_rec: u64
	address_bytes: u64
	for rec in records {
		max_rec = max(max_rec, rec.total)
		address_bytes += (rec.total + FITQ_ARENA_GRANULE - 1) / FITQ_ARENA_GRANULE * FITQ_ARENA_GRANULE
	}
	executor.scratch_layout.slab_stride = qwen4_vk_fitq_align_up(max_rec, align)
	slots := u64(qwen4_vk_hybrid_batch_offload_scratch_slots(executor.slab_stride))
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
	heat, h_err := make([]f32, total_experts, allocator, loc)
	if h_err != nil {
		qwen4_vk_fitq_pool_destroy(ctx, p, loc)
		return .Out_Of_Memory
	}
	p.heat = heat
	if has_profile {
		for score, flat in options.residency_profile.scores {
			seeded := score * RESIDENCY_PROFILE_PRIOR_WEIGHT
			if seeded > 0 && seeded < max(f32) {
				p.heat[flat] = min(seeded, FITQ_HEAT_PRELOAD_CAP)
			}
		}
	}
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
	// A GPU plan can bind only so many of them, thus a large pool has larger chunks.
	chunk_max := max(FITQ_ARENA_CHUNK_MAX_BYTES, qwen4_vk_fitq_align_up(total_pool_bytes/vk.FITQ_MOE_PLAN_POOLS + 1, FITQ_ARENA_GRANULE))
	if limit := u64(ctx.caps.max_storage_buffer_range); limit != 0 {
		chunk_max = min(chunk_max, limit / FITQ_ARENA_GRANULE * FITQ_ARENA_GRANULE)
	}
	n_chunks := min(int((total_pool_bytes + chunk_max - 1) / chunk_max), vk.FITQ_MOE_PLAN_POOLS)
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
			chunk_bytes := min(rem, chunk_max)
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
	delete(p.heat, p.allocator, loc)
	delete(p.pack_buf, p.allocator, loc)
	vk.destroy_buffer(ctx, &p.expert_signs)
	vk.destroy_buffer(ctx, &p.promo_stage)
	for buffer in ([?]^vk.Buffer{
		&p.moe_aq_in, &p.moe_as_in, &p.moe_am_in, &p.moe_gu_out, &p.moe_aq_h, &p.moe_as_h, &p.moe_am_h, &p.moe_dn_out,
		&p.moe_gu_os, &p.moe_dn_is, &p.moe_dn_os, &p.moe_codes, &p.moe_plan,
	}) {
		vk.destroy_buffer(ctx, buffer)
	}
	delete(p.layer_codes, p.allocator, loc)
	residency_manager_destroy(&p.residency, loc)
	delete(p.records, p.allocator, loc)
	delete(p.meta, p.allocator, loc)
	p^ = {}
}

@(private)
qwen4_vk_fitq_pool_decay_heat :: proc "contextless" (p: ^Qwen4_Vk_Fitq_Pool) {
	qwen4_vk_fitq_decay_heat(p.heat)
	p.heat_window = 0
}

@(private)
qwen4_vk_fitq_decay_heat :: proc "contextless" (heat: []f32) {
	for &h in heat {
		h *= 0.5
		if h < FITQ_HEAT_FLOOR {
			h = 0
		}
	}
}

@(private)
qwen4_vk_fitq_seg_density :: #force_inline proc "contextless" (p: ^Qwen4_Vk_Fitq_Pool, owner: int, len_g: u32) -> f32 {
	if owner >= len(p.heat) || len_g == 0 {
		return 0
	}
	return p.heat[owner] / f32(len_g)
}

@(private)
qwen4_vk_fitq_pool_touch :: #force_inline proc "contextless" (p: ^Qwen4_Vk_Fitq_Pool, flat: int) {
	p.lru_tick += 1
	p.last_use[flat] = p.lru_tick
	if flat >= 0 && flat < len(p.heat) {
		p.heat[flat] += 1
		p.heat_window += 1
		if p.heat_window >= FITQ_HEAT_DECAY_TICKS {
			qwen4_vk_fitq_pool_decay_heat(p)
		}
	}
}

// qwen4_vk_fitq_sign_row is the row of expert `flat` in a sign buffer of all experts.
@(private)
qwen4_vk_fitq_sign_row :: proc(buffer: ^vk.Buffer, experts, flat: int) -> []u8 {
	stride := int(buffer.size) / experts
	return ([^]u8)(buffer.mapped)[flat*stride:][:stride]
}

// qwen4_vk_fitq_pool_place gives an expert a place in the pool for
// qwen4_vk_fitq_pool_flush. It takes the place of experts that this epoch did not
// use, and the residency snapshots after it do not have these.
@(private)
qwen4_vk_fitq_pool_place :: proc(p: ^Qwen4_Vk_Fitq_Pool, layer, eid: int) {
	flat := layer*p.expert_count + eid
	need_g := u32((p.records[flat].total + FITQ_ARENA_GRANULE - 1) / FITQ_ARENA_GRANULE)
	sync.mutex_lock(&p.promo_mu)
	defer sync.mutex_unlock(&p.promo_mu)
	next := (p.promo_tail + 1) % len(p.promo_q)
	if p.uploaded[flat] || p.expert_in_flight[flat] || next == p.promo_head || p.promo_stage.handle == 0 {
		return
	}
	chunk, start_g, ok := qwen4_vk_fitq_arena_alloc(p, need_g, flat, p.promo_cur_epoch, mark_inflight = true)
	if ok {
		p.promo_q[p.promo_tail] = {layer, eid, flat, chunk, start_g}
		p.promo_tail = next
	}
}

// qwen4_vk_fitq_pool_flush starts the uploads of the placed experts. Call it only when
// no submission reads the pool: the uploads write over the experts they replace.
@(private)
qwen4_vk_fitq_pool_flush :: proc(p: ^Qwen4_Vk_Fitq_Pool) {
	if p.promo_ready == p.promo_tail {
		return
	}
	if p.promo_thread != nil {
		sync.mutex_lock(&p.promo_mu)
		p.promo_ready = p.promo_tail
		sync.cond_signal(&p.promo_cond)
		sync.mutex_unlock(&p.promo_mu)
		return
	}
	for p.promo_head != p.promo_tail {
		item := p.promo_q[p.promo_head]
		p.promo_head = (p.promo_head + 1) % len(p.promo_q)
		packed := p.pack_buf[:p.records[item.flat].total]
		pair := p.promo_weights.blocks[item.layer].fitq_experts[item.eid]
		qwen4_vk_fitq_pack_expert(packed, pair.gate_up, pair.down, &p.meta[item.flat])
		copied := qwen4_vk_fitq_stage_copy(p.promo_ctx, &p.arena_chunks[item.chunk], &p.promo_stage, packed, u64(item.start_g)*FITQ_ARENA_GRANULE) == .None
		qwen4_vk_fitq_arena_clear_inflight(p, item.chunk, item.start_g, item.flat, copied)
	}
	p.promo_ready = p.promo_tail
}

// qwen4_vk_fitq_pool_snapshot writes the place of each expert for the GPU planner:
// chunk << 16 | granule, or -1 for an expert that is not in the pool.
@(private)
qwen4_vk_fitq_pool_snapshot :: proc(p: ^Qwen4_Vk_Fitq_Pool, mapped: rawptr) {
	places := ([^]i32)(mapped)
	sync.mutex_lock(&p.promo_mu)
	for uploaded, flat in p.uploaded {
		resident := uploaded && !p.expert_in_flight[flat]
		places[flat] = p.expert_chunk[flat]<<16 | i32(p.expert_start_g[flat]) if resident else -1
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
		idle := p.promo_head == p.promo_ready && !p.promo_busy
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
// the global arena by evicting the lowest heat-per-byte contiguous run
// containing no in-flight segment and no expert used in `cur_epoch`. Ties in
// heat-per-byte fall back to the oldest LRU timestamp. Caller holds `promo_mu`.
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
	best_max_d := max(f32)
	best_max_t := max(u64)

	for ci in 0 ..< len(p.arena_segs) {
		segs := p.arena_segs[ci]
		n := len(segs)
		for si in 0 ..< n {
			seg := segs[si]
			if seg.owner == FITQ_ARENA_HOLE && !seg.inflight && seg.len_g >= need_g {
				best_c = ci; best_i = si; best_j = si + 1; best_max_d = -1; best_max_t = 0
				break
			}
		}
		if best_max_d < 0 {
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
			mx_d: f32 = 0
			mx_t: u64 = 0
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
					d := qwen4_vk_fitq_seg_density(p, ow, seg.len_g)
					if d > mx_d {
						mx_d = d
					}
					t := p.last_use[ow]
					if t > mx_t {
						mx_t = t
					}
				}
			}
			if !blocked && (mx_d < best_max_d || (mx_d == best_max_d && mx_t < best_max_t)) {
				best_max_d = mx_d
				best_max_t = mx_t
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

// qwen4_vk_fitq_arena_heat gives each sparse block the heat-per-byte of its
// hottest expert (with recency as a tie-breaker), so that the least valuable
// blocks leave first. A block that a promotion writes cannot leave. Caller
// holds `promo_mu`.
@(private)
qwen4_vk_fitq_arena_heat :: proc(p: ^Qwen4_Vk_Fitq_Pool, heat: [][]f64, block_bytes: u64) {
	per_block := u32(block_bytes / FITQ_ARENA_GRANULE)
	for segs, chunk in p.arena_segs {
		for seg in segs {
			if seg.owner < 0 {
				continue
			}
			ow := int(seg.owner)
			value: f64
			if seg.inflight {
				value = max(f64)
			} else {
				d := f64(qwen4_vk_fitq_seg_density(p, ow, seg.len_g))
				recency := 1.0 - 1.0 / f64(p.last_use[ow] + 2)
				value = d + recency * 1e-6 + 1e-9
			}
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
		for p.promo_head == p.promo_ready && !p.promo_stop {
			if p.promo_ring.retired < p.promo_ring.submitted {
				sync.mutex_unlock(&p.promo_mu)
				time.sleep(50 * time.Microsecond)
				qwen4_vk_fitq_promo_retire(p)
				sync.mutex_lock(&p.promo_mu)
				continue
			}
			sync.cond_wait(&p.promo_cond, &p.promo_mu)
		}
		if p.promo_head == p.promo_ready && p.promo_stop {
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
		chunk, start_g := item.chunk, item.start_g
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

// qwen4_vk_fitq_pool_non_resident writes up to len(out) expert IDs of `layer`
// that are not currently resident in the VRAM arena. It does not update LRU
// timestamps or epoch pins.
@(private)
qwen4_vk_fitq_pool_non_resident :: proc(
	p: ^Qwen4_Vk_Fitq_Pool,
	layer: int,
	out: []i32,
) -> int {
	if p == nil || layer < 0 || layer >= p.layer_count || len(out) == 0 {
		return 0
	}
	if p.promo_thread != nil {
		sync.mutex_lock(&p.promo_mu)
		defer sync.mutex_unlock(&p.promo_mu)
	}
	base := layer * p.expert_count
	count := 0
	for eid in 0 ..< p.expert_count {
		flat := base + eid
		if p.uploaded[flat] && !p.expert_in_flight[flat] {
			continue
		}
		out[count] = i32(eid)
		count += 1
		if count >= len(out) {
			break
		}
	}
	return count
}
