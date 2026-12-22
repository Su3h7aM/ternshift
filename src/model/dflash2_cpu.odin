package model

import "core:mem"
import "../cpu"
import "../tensor"

DFlash2_Cpu_Layer :: struct {
	keys, values:         []f32,
	attn_base, ffn_base:  []f32,
	attn_norm, ffn_norm:  []f32,
	q_norm, k_norm:       []f32,
}

DFlash2_Cpu_Engine :: struct {
	weights:              ^DFlash2_Weights,
	pool:                 ^tensor.Thread_Pool,
	max_seq:              int,
	scratch:              cpu.Scratch,
	layers:               []DFlash2_Cpu_Layer,
	arena:                []f32,
	hidden_norm, norm:     []f32,
	taps, mixed, hidden:  []f32,
	x, x_conv, kc:        []f32,
	q, k, v, attended:    []f32,
	gate, up, hp, logits: []f32,
}

@(private)
dflash2_cpu_decode :: proc(dst: []f32, view: Tensor_View) {
	for row in 0..<view.rows {
		cpu.embed_row(view.data, view.dtype, row, view.cols, dst[row*view.cols:][:view.cols])
	}
}

dflash2_cpu_init :: proc(
	weights: ^DFlash2_Weights,
	max_seq: int,
	pool: ^tensor.Thread_Pool = nil,
) -> (eng: DFlash2_Cpu_Engine, ok: bool) {
	if weights == nil || max_seq < 1 {
		return {}, false
	}
	cfg := &weights.cfg
	block := cfg.block_size
	emb := cfg.embedding_length
	dim := cfg.key_length
	if block < 2 || block > DFLASH2_MAX_BLOCK || cfg.conv_kernel_size != 2 ||
	   dim < 2 || dim != cfg.value_length || cfg.conv_group_size < 1 || emb <= 0 ||
	   emb%cfg.conv_group_size != 0 || cfg.block_count < 1 || cfg.block_count != len(weights.layers) ||
	   len(cfg.target_layer_ids) == 0 || weights.fc.cols != len(cfg.target_layer_ids)*emb ||
	   cfg.head_count_kv <= 0 || cfg.head_count <= 0 || cfg.vocab_size <= 0 || cfg.selector_rank <= 0 {
		return {}, false
	}
	query := cfg.head_count*dim
	kv := cfg.head_count_kv*dim
	ff := cfg.feed_forward_length
	groups := emb/cfg.conv_group_size
	tap_width := weights.fc.cols
	cache_size := (max_seq + block)*kv
	per_layer := 2*cache_size + 10*emb + 2*dim
	total := cfg.block_count*per_layer + 2*emb + PREFILL_TOKEN_BLOCK*(tap_width + emb + 2*kv) +
		block*(3*emb + 4*groups + 2*query + 2*ff) + (block - 1)*(cfg.selector_rank + cfg.vocab_size)
	eng.weights, eng.pool, eng.max_seq = weights, pool, max_seq
	defer if !ok {
		dflash2_cpu_destroy(&eng)
	}
	if cpu.scratch_init(&eng.scratch, max(tap_width, ff, query), PREFILL_TOKEN_BLOCK) != nil {
		return
	}
	err: mem.Allocator_Error
	eng.arena, err = make([]f32, total)
	if err != nil {
		return
	}
	eng.layers, err = make([]DFlash2_Cpu_Layer, cfg.block_count)
	if err != nil {
		return
	}
	offset := 0
	for &layer, index in eng.layers {
		src := &weights.layers[index]
		layer.keys = carve(eng.arena, &offset, cache_size)
		layer.values = carve(eng.arena, &offset, cache_size)
		layer.attn_base = carve(eng.arena, &offset, 4*emb)
		layer.ffn_base = carve(eng.arena, &offset, 4*emb)
		layer.attn_norm = carve(eng.arena, &offset, emb)
		layer.ffn_norm = carve(eng.arena, &offset, emb)
		layer.q_norm = carve(eng.arena, &offset, dim)
		layer.k_norm = carve(eng.arena, &offset, dim)
		dflash2_cpu_decode(layer.attn_base, src.attn_conv_base)
		dflash2_cpu_decode(layer.ffn_base, src.ffn_conv_base)
		dflash2_cpu_decode(layer.attn_norm, src.attn_norm)
		dflash2_cpu_decode(layer.ffn_norm, src.ffn_norm)
		dflash2_cpu_decode(layer.q_norm, src.attn_q_norm)
		dflash2_cpu_decode(layer.k_norm, src.attn_k_norm)
	}
	eng.hidden_norm = carve(eng.arena, &offset, emb)
	eng.norm = carve(eng.arena, &offset, emb)
	dflash2_cpu_decode(eng.hidden_norm, weights.hidden_norm)
	dflash2_cpu_decode(eng.norm, weights.norm)
	eng.taps = carve(eng.arena, &offset, PREFILL_TOKEN_BLOCK*tap_width)
	eng.mixed = carve(eng.arena, &offset, PREFILL_TOKEN_BLOCK*emb)
	eng.k = carve(eng.arena, &offset, PREFILL_TOKEN_BLOCK*kv)
	eng.v = carve(eng.arena, &offset, PREFILL_TOKEN_BLOCK*kv)
	eng.hidden = carve(eng.arena, &offset, block*emb)
	eng.x = carve(eng.arena, &offset, block*emb)
	eng.x_conv = carve(eng.arena, &offset, block*emb)
	eng.kc = carve(eng.arena, &offset, block*4*groups)
	eng.q = carve(eng.arena, &offset, block*query)
	eng.attended = carve(eng.arena, &offset, block*query)
	eng.gate = carve(eng.arena, &offset, block*ff)
	eng.up = carve(eng.arena, &offset, block*ff)
	eng.hp = carve(eng.arena, &offset, (block - 1)*cfg.selector_rank)
	eng.logits = carve(eng.arena, &offset, (block - 1)*cfg.vocab_size)
	ensure(offset == total, "DFlash2 workspace size mismatch")
	return eng, true
}

dflash2_cpu_destroy :: proc(eng: ^DFlash2_Cpu_Engine) {
	if eng == nil {
		return
	}
	cpu.scratch_destroy(&eng.scratch)
	delete(eng.layers)
	delete(eng.arena)
	eng^ = {}
}

dflash2_cpu_reset :: proc(eng: ^DFlash2_Cpu_Engine) {
	for layer in eng.layers {
		mem.zero_slice(layer.keys)
		mem.zero_slice(layer.values)
	}
}

@(private)
dflash2_cpu_store_kv :: proc(
	eng: ^DFlash2_Cpu_Engine, kernels: ^Kernels, index, pos: int, src: []f32,
) -> cpu.Matmul_Error {
	cfg := &eng.weights.cfg
	layer := &eng.layers[index]
	weights := &eng.weights.layers[index]
	dim := cfg.key_length
	heads := cfg.head_count_kv
	width := heads*dim
	count := kernels.count
	project(kernels, eng.k, src, weights.attn_k) or_return
	project(kernels, eng.v, src, weights.attn_v) or_return
	rows_head_norm(eng.pool, eng.k, layer.k_norm, heads, dim, cfg.rms_epsilon, count)
	rows_rope(eng.pool, eng.k, pos, heads, dim, dim, cfg.rope_freq_base, nil, count)
	copy(layer.keys[pos*width:], eng.k[:count*width])
	copy(layer.values[pos*width:], eng.v[:count*width])
	return .None
}

dflash2_cpu_inject :: proc(eng: ^DFlash2_Cpu_Engine, taps: []f32, pos, tokens: int) -> bool {
	if eng == nil || eng.weights == nil || pos < 0 || tokens < 0 || tokens > eng.max_seq - pos ||
	   len(taps) < tokens*eng.weights.fc.cols {
		return false
	}
	cfg := &eng.weights.cfg
	kernels := Kernels{scratch = &eng.scratch, pool = eng.pool}
	for start := 0; start < tokens; start += PREFILL_TOKEN_BLOCK {
		kernels.count = min(tokens - start, PREFILL_TOKEN_BLOCK)
		if project(&kernels, eng.mixed, taps[start*eng.weights.fc.cols:], eng.weights.fc) != .None {
			return false
		}
		rows_norm(eng.pool, eng.mixed, eng.mixed, eng.hidden_norm, cfg.rms_epsilon, kernels.count, cfg.embedding_length)
		for index in 0..<len(eng.layers) {
			if dflash2_cpu_store_kv(eng, &kernels, index, pos + start, eng.mixed) != .None {
				return false
			}
		}
	}
	return true
}

@(private)
dflash2_cpu_conv :: proc(eng: ^DFlash2_Cpu_Engine, base: []f32, side: int) {
	cfg := &eng.weights.cfg
	width := cfg.embedding_length
	size := cfg.conv_group_size
	groups := width/size
	for row in 0..<cfg.block_size {
		for group in 0..<groups {
			coeff := (4*row + 2*side)*groups + group
			for channel in group*size..<(group + 1)*size {
				tap := 2*side*width + channel
				at := row*width + channel
				value := (base[tap] + eng.kc[coeff])*eng.x[at]
				if row > 0 {
					value += (base[tap + width] + eng.kc[coeff + groups])*eng.x[at - width]
				}
				if side == 0 {
					eng.x_conv[at] = value
				} else {
					eng.hidden[at] += value
				}
			}
		}
	}
}

dflash2_cpu_draft :: proc(
	eng: ^DFlash2_Cpu_Engine, anchor_token: i32, pos, max_nodes: int, out_tree: ^DFlash2_Tree,
) -> bool {
	if eng == nil || eng.weights == nil || out_tree == nil || pos < 0 || pos > eng.max_seq {
		return false
	}
	weights := eng.weights
	cfg := &weights.cfg
	if anchor_token < 0 || int(anchor_token) >= cfg.vocab_size ||
	   cfg.mask_token_id < 0 || int(cfg.mask_token_id) >= cfg.vocab_size {
		return false
	}
	block := cfg.block_size
	pred := min(block - 1, max_nodes)
	lattice: DFlash2_Lattice
	if pred <= 0 {
		dflash2_build_tree(&lattice, anchor_token, nil, 0, out_tree)
		return true
	}
	emb := cfg.embedding_length
	dim := cfg.key_length
	heads := cfg.head_count
	width := heads*dim
	kv := cfg.head_count_kv*dim
	attn := cpu.attention_config(heads, cfg.head_count_kv, dim, 0)
	embed := weights.token_embd
	for row in 0..<block {
		token := row == 0 ? anchor_token : cfg.mask_token_id
		cpu.embed_row(embed.data, embed.dtype, int(token), emb, eng.hidden[row*emb:][:emb])
	}
	kernels := Kernels{scratch = &eng.scratch, pool = eng.pool, count = block}
	rows := Rows{x = eng.x_conv, ffn_gate = eng.gate, ffn_up = eng.up}
	for &layer, index in weights.layers {
		buf := &eng.layers[index]
		rows_norm(eng.pool, eng.x, eng.hidden, buf.attn_norm, cfg.rms_epsilon, block, emb)
		if project(&kernels, eng.kc, eng.x, layer.attn_conv_proj) != .None {
			return false
		}
		dflash2_cpu_conv(eng, buf.attn_base, 0)
		if project(&kernels, eng.q, eng.x_conv, layer.attn_q) != .None ||
		   dflash2_cpu_store_kv(eng, &kernels, index, pos, eng.x_conv) != .None {
			return false
		}
		rows_head_norm(eng.pool, eng.q, buf.q_norm, heads, dim, cfg.rms_epsilon, block)
		rows_rope(eng.pool, eng.q, pos, heads, dim, dim, cfg.rope_freq_base, nil, block)
		for row in 0..<block {
			cpu.gqa_attention_cached_f32(
				eng.attended[row*width:], eng.q[row*width:], buf.keys, buf.values,
				kv, pos + block - 1, 1, attn, eng.pool,
			)
		}
		if project(&kernels, eng.x, eng.attended, layer.attn_output) != .None {
			return false
		}
		dflash2_cpu_conv(eng, buf.attn_base, 1)
		rows_norm(eng.pool, eng.x, eng.hidden, buf.ffn_norm, cfg.rms_epsilon, block, emb)
		if project(&kernels, eng.kc, eng.x, layer.ffn_conv_proj) != .None {
			return false
		}
		dflash2_cpu_conv(eng, buf.ffn_base, 0)
		if project_pair_swiglu(&kernels, &rows, layer.ffn_gate, layer.ffn_up) != .None ||
		   project(&kernels, eng.x, eng.gate, layer.ffn_down) != .None {
			return false
		}
		dflash2_cpu_conv(eng, buf.ffn_base, 1)
	}
	rows_norm(eng.pool, eng.x, eng.hidden[emb:], eng.norm, cfg.rms_epsilon, pred, emb)
	kernels.count = pred
	logits := eng.logits[:pred*cfg.vocab_size]
	hp := eng.hp[:pred*cfg.selector_rank]
	if project(&kernels, logits, eng.x, weights.output) != .None ||
	   project(&kernels, hp, eng.x, weights.selector_hidden) != .None {
		return false
	}
	dflash2_build_lattice(
		logits, hp, weights.selector_predecessor, weights.selector_successor, nil,
		anchor_token, pred, cfg.selector_top_k, cfg.selector_rank, &lattice,
	)
	dflash2_build_tree(&lattice, anchor_token, nil, max_nodes, out_tree)
	return true
}
