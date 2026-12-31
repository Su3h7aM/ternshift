package model

import "core:fmt"
import "core:mem"
import gguf "../gguf"
import cpu "../cpu"
import tensor "../tensor"
import tracy "../tracy"

// Qwen4_Mtp_Weights borrows blk.40 and output.weight from the open GGUF map.
Qwen4_Mtp_Weights :: struct {
	cfg:               Qwen4_Config,
	file:              ^gguf.File,
	block:             Qwen4_Block_Weights,
	output:            Tensor_View,
	// lora is the active adapter borrowed by the caller, never owned here.
	lora:              ^LoRA_Adapter,
	// FITQ 2.0 MTP fields (populated when `is_fitq` is true).
	is_fitq:           bool,
	fitq_index:        ^Fitq_Index,
	fitq_owned_index:  Fitq_Index,
	fitq_owns_index:   bool,
	fitq_owned_f32:    [dynamic][]f32,
	fitq_output:       ^Fitq_Entry,
	fitq_token_embd:   ^Fitq_Entry,
	fitq_fc_embedding: ^Fitq_Entry,
	fitq_fc_hidden:    Tensor_View,
	fitq_hc_head_down: ^Fitq_Entry,
	fitq_hc_head_up:   ^Fitq_Entry,
	fitq_allocator:    mem.Allocator,
}

// qwen4_mtp_weights_load maps and validates all 30 blk.40 tensors and the
// shared output head. Tensor payloads remain zero-copy views into the GGUF map.
// For FITQ 2.0 files it loads the `mtp.*` tensors, reusing `parent_fitq` when provided.
qwen4_mtp_weights_load :: proc(
	gf: ^gguf.File,
	cfg: Qwen4_Config,
	allocator := context.allocator,
	loc := #caller_location,
	parent_fitq: ^Fitq_Index = nil,
) -> (weights: Qwen4_Mtp_Weights, err: Qwen4_Error) {
	tracy.zone("load.qwen4_mtp_weights")
	if gf == nil || cfg.embedding_length <= 0 || cfg.trunk_block_count <= 0 {
		return {}, .Invalid_Argument
	}
	if cfg.nextn_predict_layers <= 0 {
		return {}, .Missing_Tensor
	}
	built := Qwen4_Mtp_Weights{cfg = cfg, file = gf}
	if fitq_is_gguf(gf) {
		if err = qwen4_fitq_load_mtp_weights(gf, &built, parent_fitq, allocator, loc); err != .None {
			qwen4_mtp_weights_destroy(&built)
			return {}, err
		}
		return built, .None
	}
	loaded := 0
	if err = qwen4_load_block(gf, &built.cfg, &loaded, cfg.trunk_block_count, &built.block); err != .None {
		return {}, err
	}
	if loaded != 30 {
		return {}, .Unexpected_Tensor_Count
	}
	built.output, err = qwen4_mtp_view(gf, "output.weight", cfg.vocab_size, cfg.embedding_length)
	if err != .None {
		return {}, err
	}
	return built, .None
}

@(private)
qwen4_mtp_view :: proc(gf: ^gguf.File, name: string, rows, cols: int) -> (view: Tensor_View, err: Qwen4_Error) {
	view, err = qwen4_require_view(gf, name)
	if err != .None {
		return {}, err
	}
	if view.rows != rows || view.cols != cols {
		return {}, .Invalid_Tensor_Shape
	}
	if dtype_err := qwen4_expect_dtype(view, QWEN4_PROJECTION_DTYPES[:]); dtype_err != .None {
		return {}, dtype_err
	}
	return view, .None
}

// qwen4_mtp_fitq_index returns the live FITQ index pointer for `weights`.
@(private)
qwen4_mtp_fitq_index :: proc(weights: ^Qwen4_Mtp_Weights) -> ^Fitq_Index {
	if weights == nil || !weights.is_fitq {
		return nil
	}
	if weights.fitq_owns_index {
		return &weights.fitq_owned_index
	}
	return weights.fitq_index
}

// qwen4_mtp_weights_destroy clears borrowed views. The GGUF file and config
// storage remain owned by the caller.
qwen4_mtp_weights_destroy :: proc(weights: ^Qwen4_Mtp_Weights) {
	if weights != nil {
		if weights.is_fitq {
			alloc := weights.fitq_allocator
			if alloc.procedure == nil {
				alloc = context.allocator
			}
			delete(weights.block.fitq_experts, alloc)
			for buf in weights.fitq_owned_f32 {
				delete(buf, alloc)
			}
			delete(weights.fitq_owned_f32)
			if weights.fitq_owns_index {
				fitq_index_destroy(&weights.fitq_owned_index)
			}
		}
		weights^ = {}
	}
}

Qwen4_Mtp_State :: struct {
	allocator:       mem.Allocator,
	inner:           Qwen4_State,
	blocks:          []Qwen4_Block_Weights,
	recurrent:       []bool,
	compress_ratios: []i32,
	// lora and lora_user_scale record the adapter that produced the cached KV.
	// A step that sees a different adapter on a non-empty cache is rejected
	// until the caller resets, so deltas never mix with an incompatible cache.
	lora:            ^LoRA_Adapter,
	lora_user_scale: f32,
}

// qwen4_mtp_state_init creates a one-block full-attention state with an
// independent KV and QSA cache for autoregressive MTP drafting.
qwen4_mtp_state_init :: proc(
	weights: ^Qwen4_Mtp_Weights,
	max_seq: int,
	allocator := context.allocator,
	loc := #caller_location,
) -> (state: Qwen4_Mtp_State, err: Qwen4_Error) {
	if weights == nil || max_seq <= 0 {
		return {}, .Invalid_Argument
	}
	cfg := weights.cfg
	if cfg.embedding_length <= 0 || cfg.hc_count <= 0 || len(cfg.compress_ratios) == 0 {
		return {}, .Invalid_Argument
	}
	built := Qwen4_Mtp_State{allocator = allocator}
	defer if err != .None { qwen4_mtp_state_destroy(&built, loc) }
	blocks, alloc_err := make([]Qwen4_Block_Weights, 1, allocator, loc)
	if alloc_err != nil { err = .Out_Of_Memory; return {}, err }
	built.blocks = blocks
	built.blocks[0] = weights.block
	built.recurrent, alloc_err = make([]bool, 1, allocator, loc)
	if alloc_err != nil { err = .Out_Of_Memory; return {}, err }
	built.compress_ratios, alloc_err = make([]i32, 1, allocator, loc)
	if alloc_err != nil { err = .Out_Of_Memory; return {}, err }
	built.compress_ratios[0] = 2
	for ratio in cfg.compress_ratios { if ratio > 1 { built.compress_ratios[0] = ratio; break } }
	cfg.block_count = 1
	cfg.trunk_block_count = 1
	cfg.nextn_predict_layers = 0
	cfg.recurrent_layers = built.recurrent
	cfg.compress_ratios = built.compress_ratios
	cfg.ple.layers = nil
	cfg.ple.layer_multipliers = nil
	cfg.ple.head_offsets = nil
	cfg.ple.head_vocab_sizes = nil
	fake_weights := Qwen4_Weights{cfg = cfg, blocks = built.blocks}
	built.inner, err = qwen4_state_init(&fake_weights, max_seq, 0, allocator, loc)
	if err != .None { return {}, err }
	return built, .None
}

qwen4_mtp_state_reset :: proc(state: ^Qwen4_Mtp_State) {
	if state != nil {
		qwen4_state_reset(&state.inner)
		state.lora = nil
		state.lora_user_scale = 0
	}
}

qwen4_mtp_state_destroy :: proc(state: ^Qwen4_Mtp_State, loc := #caller_location) {
	if state == nil { return }
	allocator := state.allocator
	qwen4_state_destroy(&state.inner, loc)
	delete(state.blocks, allocator, loc)
	delete(state.recurrent, allocator, loc)
	delete(state.compress_ratios, allocator, loc)
	state^ = {}
}

// Qwen4_Mtp_Result returns the next trunk hidden state, draft logits and greedy
// draft token. Both slices borrow state scratch until the next step.
Qwen4_Mtp_Result :: struct {
	h_nextn:    []f32,
	logits:     []f32,
	draft_token: i32,
}

// qwen4_mtp_hc_apply_down adds an HC down+inject delta to `dst` before the
// 1/streams scaling. Fused `hc_*_down_inject.weight` pairs and split
// `hc_*_down.weight` / `hc_*_inject.weight` row targets are both supported.
@(private)
qwen4_mtp_hc_apply_down :: proc(
	adapter: ^LoRA_Adapter,
	view: Tensor_View,
	dst, src: []f32,
	low_rank, streams: int,
) {
	if adapter == nil || view.info == nil {
		return
	}
	if _, fused := adapter.pairs[view.info.name]; fused {
		lora_apply_view(adapter, dst, src, view, 1)
		return
	}
	layer, suffix_at, has_layer := lora_layer_parts(view.info.name)
	if !has_layer {
		return
	}
	prefix: string
	switch view.info.name[suffix_at:] {
	case "hc_attn_down_inject.weight":
		prefix = "hc_attn"
	case "hc_ffn_down_inject.weight":
		prefix = "hc_ffn"
	case:
		return
	}
	total := low_rank + streams
	down_buf: [64]u8
	down_name := fmt.bprintf(down_buf[:], "blk.%d.%s_down.weight", layer, prefix)
	if pair, found := adapter.pairs[down_name]; found {
		lora_apply_pair_strided(adapter, pair, dst, 0, total, src, pair.cols, 1)
	}
	inject_buf: [64]u8
	inject_name := fmt.bprintf(inject_buf[:], "blk.%d.%s_inject.weight", layer, prefix)
	if pair, found := adapter.pairs[inject_name]; found {
		lora_apply_pair_strided(adapter, pair, dst, low_rank, total, src, pair.cols, 1)
	}
}

// qwen4_mtp_hc_mix mirrors cpu.qwen4_hc_mix for one MTP block mixer or the HC
// head, applying the matching LoRA deltas at the same pre-activation points as
// llama.cpp's build_lora_mm inside build_hc_mix.
@(private)
qwen4_mtp_hc_mix :: proc(
	adapter: ^LoRA_Adapter,
	mixed, inject, residual: []f32,
	norm, down, up: Tensor_View,
	streams, width, low_rank: int,
	eps: f32,
	normed, projection, gate: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) {
	flat_width := streams*width
	identity := qwen4_f32_tensor(norm)
	cpu.qwen4_rms_norm_streams(normed[:flat_width], residual[:flat_width], identity, streams, width, eps)
	rows := down.rows
	ensure(rows == low_rank || rows == low_rank+streams, "MTP HC projection row count mismatch")
	ensure(down.cols == flat_width, "MTP HC projection input width mismatch")
	cpu.mat_vec(projection[:rows], qwen4_mat_weight(down), normed[:flat_width], scratch, pool)
	qwen4_mtp_hc_apply_down(adapter, down, projection[:rows], normed[:flat_width], low_rank, streams)
	for i in 0 ..< rows {
		projection[i] /= f32(streams)
	}
	for i in 0 ..< low_rank {
		projection[i] = cpu.silu(projection[i])
	}
	if len(inject) > 0 {
		ensure(rows == low_rank+streams, "MTP HC injection projection is missing rows")
		for stream in 0 ..< streams {
			inject[stream] = projection[low_rank+stream]
		}
	}
	ensure(up.rows == flat_width && up.cols == low_rank, "MTP HC up projection shape mismatch")
	cpu.mat_vec(gate[:flat_width], qwen4_mat_weight(up), projection[:low_rank], scratch, pool)
	lora_apply_view(adapter, gate[:flat_width], projection[:low_rank], up, 1)
	for channel in 0 ..< width {
		acc := f32(0)
		for stream in 0 ..< streams {
			index := stream*width+channel
			acc += normed[index]*cpu.sigmoid(gate[index])
		}
		mixed[channel] = acc/f32(streams)
	}
}

// qwen4_mtp_forward_step applies nextn fusion, the blk.40 QSA and MoE layers,
// the HC head mixer, and the shared vocabulary projection. It allocates nothing.
qwen4_mtp_forward_step :: proc(
	weights: ^Qwen4_Mtp_Weights,
	state: ^Qwen4_Mtp_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	h_trunk, next_embedding: []f32,
) -> (result: Qwen4_Mtp_Result, valid: bool) {
	ensure(weights != nil && state != nil && scratch != nil && pool != nil, "MTP step requires weights, state, scratch and pool")
	base := &state.inner
	block := &state.blocks[0]
	w := base.width
	lora_user_scale := f32(0)
	if weights.lora != nil {
		lora_user_scale = weights.lora.user_scale
	}
	ensure(len(h_trunk) == base.hidden && len(next_embedding) == w, "MTP input width mismatch")
	ensure(base.pos < base.max_seq, "MTP position exceeds cache capacity")
	ensure(scratch.max_cols >= base.hidden, "MTP matmul scratch is narrower than the hidden width")
	if base.pos > 0 && (state.lora != weights.lora || state.lora_user_scale != lora_user_scale) {
		return {}, false
	}

	hnorm, hnorm_ok := tensor_view_f32(block.nextn_hnorm)
	enorm, enorm_ok := tensor_view_f32(block.nextn_enorm)
	ensure(hnorm_ok && enorm_ok, "MTP nextn norms must be F32")
	cpu.rms_norm(base.res_hc, h_trunk, hnorm, base.cfg.rms_epsilon)
	cpu.rms_norm(base.scratch.embd, next_embedding, enorm, base.cfg.rms_epsilon)
	joined := base.scratch.hc_gate[:2*w]
	for stream in 0 ..< base.streams {
		copy(joined[:w], base.scratch.embd)
		copy(joined[w:], base.res_hc[stream*w:(stream+1)*w])
		stream_out := base.res_hc[stream*w:(stream+1)*w]
		cpu.mat_vec(stream_out, qwen4_mat_weight(block.nextn_eh_proj), joined, scratch, pool)
		lora_apply_view(weights.lora, stream_out, joined, block.nextn_eh_proj, 1)
	}

	fake_weights := Qwen4_Weights{cfg = base.cfg, lora = weights.lora}
	qwen4_mtp_hc_mix(
		weights.lora,
		base.scratch.mixed, base.scratch.inject, base.res_hc,
		block.hc_attn_norm, block.hc_attn_down_inject, block.hc_attn_up,
		base.streams, w, base.cfg.hc_low_rank, base.cfg.rms_epsilon,
		base.scratch.hc_normed, base.scratch.hc_projection, base.scratch.hc_gate,
		scratch, pool,
	)
	qwen4_attention_layer(&fake_weights, base, scratch, pool, block, 0, base.pos)
	cpu.qwen4_hc_inject(base.res_hc, base.scratch.layer_out, base.scratch.inject, base.streams, w)
	qwen4_mtp_hc_mix(
		weights.lora,
		base.scratch.mixed, base.scratch.inject, base.res_hc,
		block.hc_ffn_norm, block.hc_ffn_down_inject, block.hc_ffn_up,
		base.streams, w, base.cfg.hc_low_rank, base.cfg.rms_epsilon,
		base.scratch.hc_normed, base.scratch.hc_projection, base.scratch.hc_gate,
		scratch, pool,
	)
	qwen4_moe_layer(&fake_weights, base, scratch, pool, block, 0, base.pos, nil) or_return
	cpu.qwen4_hc_inject(base.res_hc, base.scratch.layer_out, base.scratch.inject, base.streams, w)

	qwen4_mtp_hc_mix(
		weights.lora,
		base.scratch.head, base.scratch.inject[:0], base.res_hc,
		block.nextn_hc_head_norm, block.nextn_hc_head_down, block.nextn_hc_head_up,
		base.streams, w, base.cfg.hc_low_rank, base.cfg.rms_epsilon,
		base.scratch.hc_normed, base.scratch.hc_projection, base.scratch.hc_gate,
		scratch, pool,
	)
	cpu.mat_vec(base.scratch.logits, qwen4_mat_weight(weights.output), base.scratch.head, scratch, pool)
	lora_apply_view(weights.lora, base.scratch.logits, base.scratch.head, weights.output, 1)
	base.pos += 1
	state.lora = weights.lora
	state.lora_user_scale = lora_user_scale
	return Qwen4_Mtp_Result{h_nextn = base.res_hc, logits = base.scratch.logits, draft_token = i32(qwen4_mtp_argmax(base.scratch.logits))}, true
}

@(private)
qwen4_mtp_argmax :: proc(values: []f32) -> int {
	if len(values) == 0 { return -1 }
	best := 0
	for value, i in values[1:] { if value > values[best] { best = i+1 } }
	return best
}
