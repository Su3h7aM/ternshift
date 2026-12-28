package model

import "core:mem"
@(require) import "core:time"
import "../cpu"
import "../gguf"
import "../tensor"
import "../tracy"

LFM3_Cpu_DFlash2_State :: struct {
	target:     ^LFM3_Weights,
	state:      ^LFM3_State,
	scratch:    ^cpu.Scratch,
	pool:       ^tensor.Thread_Pool,
	weights:    DFlash2_Weights,
	drafter:    DFlash2_Cpu_Engine,
	tree_nodes: int,
	tree:       DFlash2_Tree,
	stats:      Spec_Stats,
	batch:      Batch,
	logits:     []f32,
	branches:   [][]f32,
}

lfm3_cpu_dflash2_init :: proc(
	spec: ^LFM3_Cpu_DFlash2_State, target: ^LFM3_Weights, state: ^LFM3_State,
	scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool, draft_file: ^gguf.File,
	tree_nodes: int = DFLASH2_DEFAULT_TREE_NODES,
) -> (failure: string) {
	if spec == nil || target == nil || state == nil || scratch == nil || draft_file == nil ||
	   tree_nodes < 1 || tree_nodes > DFLASH2_MAX_TREE_NODES {
		return "invalid CPU DFlash2 configuration"
	}
	spec^ = {target = target, state = state, scratch = scratch, pool = pool, tree_nodes = tree_nodes}
	defer if failure != "" {
		lfm3_cpu_dflash2_destroy(spec)
	}
	spec.weights, failure = dflash2_weights_load(draft_file, target)
	if failure != "" {
		return failure
	}
	ok: bool
	spec.drafter, ok = dflash2_cpu_init(&spec.weights, state.max_seq, pool)
	if !ok {
		return "cannot initialize CPU DFlash2 drafter"
	}
	if !lfm3_cpu_tree_init(spec) {
		return "cannot allocate CPU DFlash2 verification buffers"
	}
	return ""
}

@(private)
lfm3_cpu_tree_init :: proc(spec: ^LFM3_Cpu_DFlash2_State) -> bool {
	count := spec.tree_nodes + 1
	err: mem.Allocator_Error
	spec.batch, err = batch_make(&spec.target.cfg, count)
	if err != nil {
		return false
	}
	spec.logits, err = make([]f32, count*spec.target.cfg.vocab_size)
	if err != nil {
		return false
	}
	spec.branches, err = make([][]f32, len(spec.state.kv))
	if err != nil {
		return false
	}
	for &branch, index in spec.branches {
		width := 2*spec.state.kv[index].dim + len(spec.state.conv[index].state)
		branch, err = make([]f32, count*width)
		if err != nil {
			return false
		}
	}
	return true
}

lfm3_cpu_dflash2_destroy :: proc(spec: ^LFM3_Cpu_DFlash2_State) {
	if spec == nil {
		return
	}
	for branch in spec.branches {
		delete(branch)
	}
	delete(spec.branches)
	delete(spec.logits)
	batch_destroy(&spec.batch)
	dflash2_cpu_destroy(&spec.drafter)
	dflash2_weights_destroy(&spec.weights)
	spec^ = {}
}

lfm3_cpu_dflash2_prefill :: proc(spec: ^LFM3_Cpu_DFlash2_State, prompt: []i32) -> []f32 {
	if spec == nil || spec.state == nil || len(prompt) == 0 || len(prompt) > spec.state.max_seq {
		return nil
	}
	state := spec.state
	lfm3_state_reset(state)
	dflash2_cpu_reset(&spec.drafter)
	spec.stats = {}
	state.tap_layers, state.tap_buf = spec.weights.cfg.target_layer_ids, spec.drafter.taps
	defer state.tap_layers, state.tap_buf = nil, nil
	logits: []f32
	for start := 0; start < len(prompt); start += PREFILL_TOKEN_BLOCK {
		end := min(start + PREFILL_TOKEN_BLOCK, len(prompt))
		logits = lfm3_forward_batch(
			spec.target, state, spec.scratch, spec.pool, prompt[start:end], start, end == len(prompt),
		)
		if !dflash2_cpu_inject(&spec.drafter, state.tap_buf, start, end - start) {
			return nil
		}
	}
	return logits
}

@(private)
lfm3_cpu_tree_conv :: proc(
	spec: ^LFM3_Cpu_DFlash2_State, index: int, history, weight: []f32, rows: ^Rows,
) {
	cfg := &spec.target.cfg
	width := cfg.embedding_length
	stride := len(history)
	branch := spec.branches[index]
	for node in 0..<spec.tree.count {
		dst := branch[node*stride:][:stride]
		if node == 0 {
			copy(dst, history)
		} else {
			copy(dst, branch[int(spec.tree.parent[node])*stride:][:stride])
		}
		cpu.shortconv_step(dst, weight, rows.bcx[node*3*width:], rows.conv_out[node*width:], width, cfg.shortconv_l_cache)
	}
}

@(private)
lfm3_cpu_tree_stage :: proc(
	staging, rows: []f32, packed: []u8, slots, prefix, pos: int,
) -> ([]f32, []u8) {
	src := packed != nil ? packed : mem.slice_to_bytes(rows)
	dst := mem.slice_to_bytes(staging)
	stride := len(src)/slots
	for row in 0..<prefix {
		slot := (pos - prefix + row)%slots
		copy(dst[row*stride:], src[slot*stride:][:stride])
	}
	if packed != nil {
		return rows, dst
	}
	return staging, nil
}

@(private)
lfm3_cpu_tree_attention :: proc(
	spec: ^LFM3_Cpu_DFlash2_State, index: int, cache: ^LFM3_KV_Cache,
	query, keys, values, out: []f32, pos: int, cfg: cpu.Attention_Config, staging_k, staging_v: []f32,
) {
	tree := &spec.tree
	dim := cache.dim
	width := cfg.n_head*cfg.head_dim
	branch := spec.branches[index]
	copy(branch, keys)
	copy(branch[len(keys):], values)
	work := cache^
	prefix := pos
	if cache.ring {
		prefix = min(pos, cache.slots - 1)
		work.ring = false
		work.slots = prefix + tree.count
		work.k, work.k_data = lfm3_cpu_tree_stage(staging_k, cache.k, cache.k_data, cache.slots, prefix, pos)
		work.v, work.v_data = lfm3_cpu_tree_stage(staging_v, cache.v, cache.v_data, cache.slots, prefix, pos)
	}
	for node in 0..<tree.count {
		for ancestor := node; ancestor >= 0; ancestor = int(tree.parent[ancestor]) {
			lfm3_kv_store(
				&work, prefix + int(tree.depth[ancestor]),
				keys[ancestor*dim:][:dim], values[ancestor*dim:][:dim],
			)
		}
		last := prefix + int(tree.depth[node])
		dst := out[node*width:][:width]
		src := query[node*width:][:width]
		if work.k_data != nil || work.v_data != nil {
			cpu.gqa_attention_packed(
				dst, src, {work.k_type, work.k_data, work.k}, {work.v_type, work.v_data, work.v},
				last, 1, cfg, spec.pool,
			)
		} else {
			cpu.gqa_attention_cached_f32(dst, src, work.k, work.v, dim, last, 1, cfg, spec.pool)
		}
	}
}

@(private)
lfm3_cpu_tree_forward :: proc(spec: ^LFM3_Cpu_DFlash2_State, pos: int) -> bool {
	state := spec.state
	state.tap_layers, state.tap_buf = spec.weights.cfg.target_layer_ids, spec.drafter.taps
	defer state.tap_layers, state.tap_buf = nil, nil
	batch := &spec.batch
	batch.rows.count = spec.tree.count
	_, err := forward_pass(
		spec.target, state, spec.scratch, spec.pool, spec.tree.tokens[:spec.tree.count], pos,
		&batch.rows, .All, spec.logits, &batch.scratch, batch.swa_k, batch.swa_v, verify = spec,
	)
	return err == .None
}

@(private)
lfm3_cpu_tree_commit :: proc(spec: ^LFM3_Cpu_DFlash2_State, pos: int, path: []i32) {
	state := spec.state
	for branch, index in spec.branches {
		cache := &state.kv[index]
		dim := cache.dim
		if dim == 0 {
			history := state.conv[index].state
			copy(history, branch[int(path[len(path) - 1])*len(history):])
			continue
		}
		for node, step in path {
			offset := int(node)*dim
			value := spec.tree.count*dim + offset
			lfm3_kv_store(cache, pos + step, branch[offset:][:dim], branch[value:][:dim])
		}
	}
	state.pos = pos + len(path)
}

lfm3_cpu_dflash2_round :: proc(
	spec: ^LFM3_Cpu_DFlash2_State, anchor_token: i32, pos: int, out_tokens, stop_ids: []i32,
	sampler: ^Sampler = nil, history: []i32 = nil,
) -> (written: int, hit_stop: bool) {
	if spec == nil || spec.state == nil || pos != spec.state.pos || pos < 0 ||
	   pos >= spec.state.max_seq || len(out_tokens) == 0 {
		return 0, false
	}
	nodes := min(spec.tree_nodes, spec.state.max_seq - pos - 1)
	if len(out_tokens) < DFLASH2_MAX_BLOCK {
		nodes = min(nodes, len(out_tokens) - 1)
	}
	when tracy.ENABLED {
		round_start := time.tick_now()
	}
	if !dflash2_cpu_draft(&spec.drafter, anchor_token, pos, nodes, &spec.tree) {
		return 0, false
	}
	when tracy.ENABLED {
		drafted_at := time.tick_now()
	}
	if !lfm3_cpu_tree_forward(spec, pos) {
		return 0, false
	}
	vocab := spec.target.cfg.vocab_size
	result: DFlash2_Verify_Result
	if sampler != nil && !sampler_is_greedy(sampler.params) {
		result = dflash2_verify_tree_sampled(&spec.tree, spec.logits, vocab, history, sampler)
	} else {
		best: [DFLASH2_MAX_TREE_ROWS]i32
		for row in 0..<spec.tree.count {
			best[row] = i32(argmax(spec.logits[row*vocab:][:vocab]))
		}
		result = dflash2_verify_tree_greedy(&spec.tree, best[:spec.tree.count])
	}
	if result.bonus_token < 0 {
		return 0, false
	}
	copy(out_tokens, result.accepted_tokens[:result.accepted_count])
	out_tokens[result.accepted_count] = result.bonus_token
	written = result.accepted_count + 1
	for token, step in out_tokens[:written] {
		if dflash2_contains_i32(stop_ids, token) {
			written, hit_stop = step + 1, true
			break
		}
	}
	when tracy.ENABLED {
		verified_at := time.tick_now()
	}
	path := result.path_nodes[:written]
	taps := spec.drafter.taps
	width := spec.weights.fc.cols
	for node, step in path {
		copy(taps[step*width:], taps[int(node)*width:][:width])
	}
	if !dflash2_cpu_inject(&spec.drafter, taps, pos, written) {
		return 0, false
	}
	lfm3_cpu_tree_commit(spec, pos, path)
	spec_stats_record(&spec.stats, spec.tree.count - 1, {
		accepted_count = min(written, result.accepted_count),
		bonus_token    = result.bonus_token,
		committed_len  = written,
	})
	when tracy.ENABLED {
		if spec.tree.count > 1 {
			spec_trace_round({
				kind = "dflash2", depth = nodes, drafted = dflash2_tree_longest_path(&spec.tree), nodes = spec.tree.count - 1,
				accepted = min(written, result.accepted_count), emitted = written,
				draft_ns = u64(time.tick_diff(round_start, drafted_at)),
				verify_ns = u64(time.tick_diff(drafted_at, verified_at)),
				commit_ns = u64(time.tick_since(verified_at)),
			}, round_start)
		} else {
			spec_trace_plain("dflash2", "end" if nodes <= 0 else "no_draft", written, round_start)
		}
	}
	return written, hit_stop
}
