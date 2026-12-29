package model

import vk "../vk"

// The trunk KV and indexer caches grow in place. Each buffer has the address
// range of the whole context from the start, and each growth adds one block of
// memory for the next QWEN4_VK_HYBRID_KV_GROW_ALIGN_ROWS positions of all the
// layers. Strides and descriptors never change and nothing is copied: the old
// caches do not stay in VRAM beside new ones, which on a long context would
// push all the experts out at each growth.
//
// Each cache has a memory kind. The raw indexer keys are in system memory: the
// GPU writes each row once and reads it again only to make its pool key.

@(private)
QWEN4_KV_PAGED :: bit_set[Qwen4_Vk_State_Buffer]{.K, .V, .Index_Raw, .Index_Pool}

@(private)
QWEN4_KV_KINDS :: [2]vk.Buffer_Kind{.Device_Local, .Device_GTT}

// Qwen4_Kv_Page has one block of memory for each of QWEN4_KV_KINDS.
@(private)
Qwen4_Kv_Page :: struct {
	first, end: int,
	memory:     [2]vk.Buffer,
}

// qwen4_kv_cache_kinds selects the memory of each KV and indexer cache. All of
// them are in VRAM when the device cannot use system memory for them.
@(private)
qwen4_kv_cache_kinds :: proc(ctx: ^vk.Compute_Context) -> (kinds: [Qwen4_Vk_State_Buffer]vk.Buffer_Kind) {
	if vk.device_gtt_supported(ctx) {
		kinds[.Index_Raw] = .Device_GTT
	}
	return
}

// qwen4_kv_page_sizes gives the paged buffers the size and stride of the whole
// context. It reports false, and changes nothing, when they cannot be paged.
@(private)
qwen4_kv_page_sizes :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, sizes: ^[Qwen4_Vk_State_Buffer]Qwen4_Vk_State_Size) -> bool {
	if !executor.kv_paged {
		return false
	}
	full, _ := qwen4_vk_hybrid_state_sizes(
		executor.weights, executor.max_seq, max(executor.alignment, vk.SPARSE_MAX_ALIGNMENT), executor.cache_type_k, executor.cache_type_v,
	)
	for kind in QWEN4_KV_PAGED {
		if full[kind].layer_bytes > u64(executor.ctx.caps.max_storage_buffer_range) || full[kind].bytes < full[kind].stride {
			return false
		}
	}
	for kind in QWEN4_KV_PAGED {
		sizes[kind] = full[kind]
	}
	return true
}

// qwen4_kv_page_ranges lists the memory that positions `first ..< end` need and
// that positions before `first` did not bring, in the caches of memory `memory_kind`.
@(private)
qwen4_kv_page_ranges :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, first, end: int, memory_kind: vk.Buffer_Kind) -> []vk.Backed_Range {
	bind := &executor.trunk_bind
	before: [Qwen4_Vk_State_Buffer]Qwen4_Vk_State_Size
	if first > 0 {
		before, _ = qwen4_vk_hybrid_state_sizes(executor.weights, first, executor.alignment, executor.cache_type_k, executor.cache_type_v)
	}
	after, _ := qwen4_vk_hybrid_state_sizes(executor.weights, end, executor.alignment, executor.cache_type_k, executor.cache_type_v)
	buffers := [Qwen4_Vk_State_Buffer]^vk.Buffer{}
	buffers[.K], buffers[.V], buffers[.Index_Raw], buffers[.Index_Pool] = &bind.k_cache, &bind.v_cache, &bind.idx_raw, &bind.idx_pool
	strides := [Qwen4_Vk_State_Buffer]u64{}
	strides[.K], strides[.V], strides[.Index_Raw], strides[.Index_Pool] = bind.k_stride, bind.v_stride, bind.idx_raw_stride, bind.idx_pool_stride
	ranges := make([dynamic]vk.Backed_Range, context.temp_allocator)
	for kind in QWEN4_KV_PAGED {
		if buffers[kind].kind != memory_kind {
			continue
		}
		from := qwen4_vk_hybrid_align_up(before[kind].layer_bytes, vk.SPARSE_MAX_ALIGNMENT)
		to := qwen4_vk_hybrid_align_up(after[kind].layer_bytes, vk.SPARSE_MAX_ALIGNMENT)
		if to <= from {
			continue
		}
		for offset := u64(0); offset < buffers[kind].size; offset += strides[kind] {
			append(&ranges, vk.Backed_Range{buffers[kind], offset+from, to-from})
		}
	}
	return ranges[:]
}

// qwen4_kv_add_page backs the positions from the present capacity to `end`. The
// new memory reads as an empty cache.
@(private)
qwen4_kv_add_page :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, end: int) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Kv)
	bind := &executor.trunk_bind
	page := Qwen4_Kv_Page{first = bind.max_seq, end = end}
	if err := qwen4_kv_back_page(executor, &page); err != .None {
		if qwen4_kv_unback_page(executor, &page) != .None {
			// The buffers still point at the page: it lives until they do not.
			append(&bind.pages, page)
			bind.poisoned = true
		}
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	append(&bind.pages, page)
	bind.max_seq = end
	return .None
}

// qwen4_kv_back_page gives zeroed memory to `page`. After an error the page can
// hold some of its blocks.
@(private)
qwen4_kv_back_page :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, page: ^Qwen4_Kv_Page) -> vk.Vk_Error {
	for kind, at in QWEN4_KV_KINDS {
		ranges := qwen4_kv_page_ranges(executor, page.first, page.end, kind)
		if len(ranges) == 0 {
			continue
		}
		page.memory[at] = vk.back_ranges(&executor.ctx, ranges) or_return
		if kind == .Device_Local {
			executor.vram_accounted_bytes = saturating_add(executor.vram_accounted_bytes, page.memory[at].size)
		}
		for range in ranges {
			vk.zero_buffer(&executor.ctx, range.buffer, range.offset, range.size) or_return
		}
	}
	return .None
}

// qwen4_kv_unback_page frees the blocks that `page` holds.
@(private)
qwen4_kv_unback_page :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, page: ^Qwen4_Kv_Page) -> vk.Vk_Error {
	for kind, at in QWEN4_KV_KINDS {
		size := page.memory[at].size
		if size == 0 {
			continue
		}
		vk.unback_ranges(&executor.ctx, qwen4_kv_page_ranges(executor, page.first, page.end, kind), &page.memory[at]) or_return
		if kind == .Device_Local {
			executor.vram_accounted_bytes -= min(executor.vram_accounted_bytes, size)
		}
	}
	return .None
}

// qwen4_kv_plan_bytes is the VRAM that the plan keeps for the state at `capacity`
// positions, with the prefill scratch that grows with it and the drafter's caches.
@(private)
qwen4_kv_plan_bytes :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, capacity: int) -> u64 {
	_, state_bytes := qwen4_vk_hybrid_state_sizes(executor.weights, capacity, executor.alignment, executor.cache_type_k, executor.cache_type_v, executor.kv_kinds)
	tokens := qwen4_vk_hybrid_batch_rows(executor)
	initial_scores, initial_list := qwen4_vk_hybrid_batch_qsa_words(&executor.weights.cfg, executor.kv_initial_rows, tokens)
	scores, list := qwen4_vk_hybrid_batch_qsa_words(&executor.weights.cfg, capacity, tokens)
	extra_words := max(scores+list-initial_scores-initial_list, 0)
	return saturating_add(saturating_add(state_bytes, u64(extra_words)*size_of(f32)), executor.mtp_kv_growth_bytes)
}

// qwen4_kv_grow_paged makes room for `needed` positions. The experts give up only
// the memory of the new positions. The GPU must be idle and the batch workspace
// destroyed.
@(private)
qwen4_kv_grow_paged :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, needed: int) -> Qwen4_Vk_Hybrid_Error {
	manager := &executor.residency
	align := QWEN4_VK_HYBRID_KV_GROW_ALIGN_ROWS
	capacity := min(executor.max_seq, (needed+align-1)/align*align)
	previous := manager.kv_ssm_bytes
	fit := !executor.slab_limit_pinned
	if fit {
		manager.kv_ssm_bytes = max(previous, qwen4_kv_plan_bytes(executor, capacity))
		if _, err := qwen4_vk_hybrid_shrink_slab_pool(executor, executor.plan_budget_bytes); err != .None {
			manager.kv_ssm_bytes = previous
			return err
		}
	}
	err := qwen4_kv_grow_scratch(executor, capacity)
	if err == .None {
		err = qwen4_kv_add_page(executor, capacity)
	}
	if fit {
		if err != .None {
			manager.kv_ssm_bytes = previous
		}
		qwen4_vk_hybrid_regrow_slab_pool(executor)
	}
	return err
}

// qwen4_kv_grow_scratch replaces the selection scratch and the token list when
// `capacity` needs larger ones. They hold nothing between two forwards.
@(private)
qwen4_kv_grow_scratch :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, capacity: int) -> Qwen4_Vk_Hybrid_Error {
	vk.mem_use(.Kv)
	bind := &executor.trunk_bind
	sizes, _ := qwen4_vk_hybrid_state_sizes(executor.weights, capacity, executor.alignment, executor.cache_type_k, executor.cache_type_v)
	// Binding 12 of the QSA set is the scratch and 13 the token list.
	for kind, index in ([2]Qwen4_Vk_State_Buffer{.Qsa_Scratch, .Token_List}) {
		buffer := kind == .Qsa_Scratch ? &bind.qsa_scratch : &bind.token_list
		if buffer.handle == 0 || sizes[kind].bytes <= buffer.size {
			continue
		}
		grown: vk.Buffer
		qwen4_vk_hybrid_create_buffer(executor, &grown, sizes[kind].bytes, .Device_Local) or_return
		if err := vk.zero_buffer(&executor.ctx, &grown); err != .None {
			executor.vram_accounted_bytes -= min(executor.vram_accounted_bytes, grown.size)
			vk.destroy_buffer(&executor.ctx, &grown)
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		executor.vram_accounted_bytes -= min(executor.vram_accounted_bytes, buffer.size)
		vk.destroy_buffer(&executor.ctx, buffer)
		buffer^ = grown
		if kind == .Token_List {
			bind.list_stride = sizes[kind].stride
		}
		for &layer, at in executor.layers {
			if executor.weights.blocks[at].kind == .Recurrent {
				continue
			}
			range := [1]vk.Buffer_Range{{buffer = buffer}}
			if kind == .Token_List {
				range[0].offset = u64(layer.attn_slot)*bind.list_stride
				range[0].size = sizes[kind].layer_bytes
			}
			if err := vk.update_descriptor_ranges(&executor.ctx, layer.qsa_set, range[:], u32(12+index)); err != .None {
				bind.poisoned = true
				return qwen4_vk_hybrid_vk_failure(executor, err)
			}
		}
	}
	return .None
}

// qwen4_kv_release_pages gives all but the first page back to the experts, for a
// new sequence after a long one.
@(private)
qwen4_kv_release_pages :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	bind := &executor.trunk_bind
	if len(bind.pages) <= 1 {
		return .None
	}
	qwen4_vk_hybrid_drain_promotions(executor) or_return
	if executor.batch != nil {
		qwen4_vk_hybrid_batch_wait_pending(executor) or_return
		qwen4_vk_hybrid_batch_destroy(executor)
	}
	defer if !executor.slab_limit_pinned {
		executor.residency.kv_ssm_bytes = qwen4_kv_plan_bytes(executor, bind.max_seq)
		qwen4_vk_hybrid_regrow_slab_pool(executor)
	}
	for len(bind.pages) > 1 {
		page := &bind.pages[len(bind.pages)-1]
		if err := qwen4_kv_unback_page(executor, page); err != .None {
			// Some caches can be without memory: only a new sequence, which
			// tries this again, can use them.
			bind.poisoned = true
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		bind.max_seq = page.first
		pop(&bind.pages)
	}
	return .None
}

// qwen4_kv_zero_layer empties the caches of one full-attention layer.
@(private)
qwen4_kv_zero_layer :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slot, rows: int) -> Qwen4_Vk_Hybrid_Error {
	bind := &executor.trunk_bind
	sizes, _ := qwen4_vk_hybrid_state_sizes(executor.weights, rows, executor.alignment, executor.cache_type_k, executor.cache_type_v)
	caches := [4]vk.Backed_Range{
		{&bind.k_cache, bind.k_stride, sizes[.K].layer_bytes},
		{&bind.v_cache, bind.v_stride, sizes[.V].layer_bytes},
		{&bind.idx_raw, bind.idx_raw_stride, sizes[.Index_Raw].layer_bytes},
		{&bind.idx_pool, bind.idx_pool_stride, sizes[.Index_Pool].layer_bytes},
	}
	for cache in caches {
		if err := vk.zero_buffer(&executor.ctx, cache.buffer, u64(slot)*cache.offset, cache.size); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	return .None
}
