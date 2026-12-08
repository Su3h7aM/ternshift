package model

import "core:mem"
import gguf "../gguf"
import cpu "../cpu"
import tensor "../tensor"

// Qwen4_Mtp_Weights borrows blk.40 and output.weight from the open GGUF map.
Qwen4_Mtp_Weights :: struct {
	cfg:    Qwen4_Config,
	file:   ^gguf.File,
	block:  Qwen4_Block_Weights,
	output: Tensor_View,
}

// qwen4_mtp_weights_load maps and validates all 30 blk.40 tensors and the
// shared output head. Tensor payloads remain zero-copy views into the GGUF map.
qwen4_mtp_weights_load :: proc(
	gf: ^gguf.File,
	cfg: Qwen4_Config,
	allocator := context.allocator,
	loc := #caller_location,
) -> (weights: Qwen4_Mtp_Weights, err: Qwen4_Error) {
	_ = allocator
	_ = loc
	if gf == nil || cfg.embedding_length <= 0 || cfg.trunk_block_count <= 0 {
		return {}, .Invalid_Argument
	}
	built := Qwen4_Mtp_Weights{cfg = cfg, file = gf}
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
	if dtype_err := qwen4_expect_dtype(view, QWEN4_EMBED_DTYPES[:]); dtype_err != .None {
		return {}, dtype_err
	}
	return view, .None
}

// qwen4_mtp_weights_destroy clears borrowed views. The GGUF file and config
// storage remain owned by the caller.
qwen4_mtp_weights_destroy :: proc(weights: ^Qwen4_Mtp_Weights) {
	if weights != nil {
		weights^ = {}
	}
}

Qwen4_Mtp_State :: struct {
	allocator:       mem.Allocator,
	inner:           Qwen4_State,
	blocks:          []Qwen4_Block_Weights,
	recurrent:       []bool,
	compress_ratios: []i32,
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
	if state != nil { qwen4_state_reset(&state.inner) }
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

// qwen4_mtp_forward_step applies nextn fusion, the blk.40 QSA and MoE layers,
// the HC head mixer, and the shared vocabulary projection. It allocates nothing.
qwen4_mtp_forward_step :: proc(
	weights: ^Qwen4_Mtp_Weights,
	state: ^Qwen4_Mtp_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	h_trunk, next_embedding: []f32,
) -> Qwen4_Mtp_Result {
	ensure(weights != nil && state != nil && scratch != nil && pool != nil, "MTP step requires weights, state, scratch and pool")
	base := &state.inner
	block := &state.blocks[0]
	w := base.width
	ensure(len(h_trunk) == base.hidden && len(next_embedding) == w, "MTP input width mismatch")
	ensure(base.pos < base.max_seq, "MTP position exceeds cache capacity")

	hnorm, hnorm_ok := tensor_view_f32(block.nextn_hnorm)
	enorm, enorm_ok := tensor_view_f32(block.nextn_enorm)
	ensure(hnorm_ok && enorm_ok, "MTP nextn norms must be F32")
	cpu.qwen4_rms_norm_streams(base.res_hc, h_trunk, hnorm, base.streams, w, base.cfg.rms_epsilon)
	cpu.qwen4_rms_norm_streams(base.scratch.embd, next_embedding, enorm, 1, w, base.cfg.rms_epsilon)
	joined := base.scratch.hc_gate[:2*w]
	for stream in 0 ..< base.streams {
		copy(joined[:w], base.scratch.embd)
		copy(joined[w:], base.res_hc[stream*w:(stream+1)*w])
		cpu.mat_vec(base.res_hc[stream*w:(stream+1)*w], qwen4_mat_weight(block.nextn_eh_proj), joined, scratch, pool)
	}

	fake_weights := Qwen4_Weights{cfg = base.cfg}
	qwen4_hc_mix_layer(base, scratch, block, attn = true)
	qwen4_attention_layer(&fake_weights, base, scratch, pool, block, 0, base.pos)
	cpu.qwen4_hc_inject(base.res_hc, base.scratch.layer_out, base.scratch.inject, base.streams, w)
	qwen4_hc_mix_layer(base, scratch, block, attn = false)
	qwen4_moe_layer(&fake_weights, base, scratch, pool, block, 0, base.pos, nil)
	cpu.qwen4_hc_inject(base.res_hc, base.scratch.layer_out, base.scratch.inject, base.streams, w)

	head_norm, ok := tensor_view_f32(block.nextn_hc_head_norm)
	ensure(ok, "MTP HC head norm must be F32")
	head_weights := cpu.Qwen4_HC_Weights{
		norm = head_norm,
		down = qwen4_mat_weight(block.nextn_hc_head_down),
		up = qwen4_mat_weight(block.nextn_hc_head_up),
		width = w,
		streams = base.streams,
		low_rank = base.cfg.hc_low_rank,
		eps = base.cfg.rms_epsilon,
	}
	head_work := cpu.Qwen4_HC_Scratch{normed = base.scratch.hc_normed, projection = base.scratch.hc_projection, gate = base.scratch.hc_gate}
	cpu.qwen4_hc_mix(base.scratch.head, base.scratch.inject[:0], base.res_hc, head_weights, head_work, scratch)
	cpu.mat_vec(base.scratch.logits, qwen4_mat_weight(weights.output), base.scratch.head, scratch, pool)
	base.pos += 1
	return Qwen4_Mtp_Result{h_nextn = base.res_hc, logits = base.scratch.logits, draft_token = i32(qwen4_mtp_argmax(base.scratch.logits))}
}

@(private)
qwen4_mtp_argmax :: proc(values: []f32) -> int {
	if len(values) == 0 { return -1 }
	best := 0
	for value, i in values[1:] { if value > values[best] { best = i+1 } }
	return best
}
