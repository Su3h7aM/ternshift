package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strings"
import "core:testing"
import cpu "../cpu"
import gguf "../gguf"
import tensor "../tensor"

// Deterministic CPU tests for Qwen4 MTP/draft-head LoRA. They cover the
// canonical `blk.40` linear targets, the loader's rejection of norms, state,
// convolutions and separate embedding/head tensors, the CPU delta placement
// against a weight-perturbed reference, scale zero, adapter swaps with cache
// invalidation, and trunk isolation.

@(private = "file")
Qwen4_Mtp_LoRA_Target_View :: struct {
	name: string,
	view: ^Tensor_View,
}

@(private = "file")
qwen4_mtp_lora_test_fill_pair :: proc(a, b: []f32, rank: int, seed: f32) {
	s := int(seed)
	for &value, index in a {
		value = f32(((index*7+s)%13)-6)*0.017 + 0.003
	}
	for &value, index in b {
		value = f32(((index*5+s)%11)-5)*0.019 - 0.002
	}
}

@(private = "file")
qwen4_mtp_lora_test_set_pair :: proc(
	adapter: ^LoRA_Adapter,
	name: string,
	rank, rows, cols: int,
	scale: f32,
	a, b: []f32,
) {
	if adapter.pairs == nil {
		adapter.pairs = make(map[string]LoRA_Pair)
	}
	key, _ := strings.clone(name)
	adapter.pairs[key] = LoRA_Pair {
		name  = key,
		rank  = rank,
		rows  = rows,
		cols  = cols,
		scale = scale,
		a     = slice.clone(a),
		b     = slice.clone(b),
		a_dtype = .F32,
		b_dtype = .F32,
	}
	if strings.contains(name, "hc_") {
		adapter.hc_active = true
	}
}

@(private = "file")
qwen4_mtp_lora_test_add_seeded_pair :: proc(
	adapter: ^LoRA_Adapter,
	name: string,
	rank, rows, cols: int,
	scale: f32,
	seed: f32,
) {
	a := make([]f32, rank*cols)
	b := make([]f32, rows*rank)
	defer delete(a)
	defer delete(b)
	qwen4_mtp_lora_test_fill_pair(a, b, rank, seed)
	qwen4_mtp_lora_test_set_pair(adapter, name, rank, rows, cols, scale, a, b)
}

@(private = "file")
qwen4_mtp_lora_test_add_expert_pair :: proc(
	adapter: ^LoRA_Adapter,
	name: string,
	cols, rows, experts, rank: int,
	scale: f32,
	seed: f32,
) {
	if adapter.expert_pairs == nil {
		adapter.expert_pairs = make(map[string]LoRA_Expert_Pair)
	}
	a_values := make([]f32, experts*rank*cols)
	b_values := make([]f32, experts*rows*rank)
	slices := make([]LoRA_Expert_Slice, experts)
	for expert in 0 ..< experts {
		a_base := expert*rank*cols
		b_base := expert*rows*rank
		for r in 0 ..< rank {
			for c in 0 ..< cols {
				index := (r*rank*cols + c) + expert*17 + int(seed)
				a_values[a_base+r*cols+c] = f32(((index*7)%13)-6)*0.011
			}
		}
		for row in 0 ..< rows {
			for r in 0 ..< rank {
				index := (row*rows + r) + expert*19 + int(seed)
				b_values[b_base+row*rank+r] = f32(((index*5)%11)-5)*0.013
			}
		}
		slices[expert] = LoRA_Expert_Slice {
			expert  = expert,
			rank    = rank,
			cols    = cols,
			rows    = rows,
			scale   = scale,
			a_dtype = .F32,
			b_dtype = .F32,
			a       = a_values[a_base:][:rank*cols],
			b       = b_values[b_base:][:rows*rank],
		}
	}
	map_key, _ := strings.clone(name)
	pair_name, _ := strings.clone(name)
	adapter.expert_pairs[map_key] = LoRA_Expert_Pair {
		name           = pair_name,
		experts        = experts,
		rank           = rank,
		cols           = cols,
		rows           = rows,
		scale          = scale,
		a_dtype        = .F32,
		b_dtype        = .F32,
		a_values       = a_values,
		b_values       = b_values,
		expert_slices  = slices,
	}
}

@(private = "file")
qwen4_mtp_lora_test_set_all_scales :: proc(adapter: ^LoRA_Adapter, scale: f32) {
	for _, &pair in adapter.pairs {
		pair.scale = scale
	}
	for _, &pair in adapter.expert_pairs {
		pair.scale = scale
		for &expert_slice in pair.expert_slices {
			expert_slice.scale = scale
		}
	}
}

@(private = "file")
Qwen4_Mtp_LoRA_Fixture :: struct {
	model:     Tiny_Qwen4,
	weights:   Qwen4_Mtp_Weights,
	scratch:   cpu.Scratch,
	pool:      tensor.Thread_Pool,
	infos:     [48]gguf.Tensor,
	info_n:    int,
	hidden:    []f32,
	embedding: []f32,
}

@(private = "file")
qwen4_mtp_lora_test_name_view :: proc(
	f: ^Qwen4_Mtp_LoRA_Fixture,
	view: ^Tensor_View,
	name: string,
) {
	info := &f.infos[f.info_n]
	f.info_n += 1
	info^ = gguf.Tensor{}
	info.name = name
	info.type = .F32
	info.dims[0] = u64(view.cols)
	info.dims[1] = u64(view.rows)
	info.n_dims = 2
	info.nbytes = u64(len(view.data))
	view.info = info
}

@(private = "file")
qwen4_mtp_lora_test_fixture_init :: proc(f: ^Qwen4_Mtp_LoRA_Fixture) -> bool {
	if !tiny_init(&f.model) {
		return false
	}
	block := &f.model.weights.blocks[1]
	block.kind = .Mtp
	block.nextn_hnorm = tiny_new(&f.model, 1, TINY_HIDDEN, 0.5, 1.5)
	block.nextn_enorm = tiny_new(&f.model, 1, TINY_W, 0.5, 1.5)
	block.nextn_eh_proj = tiny_new(&f.model, TINY_W, 2*TINY_W, -0.1, 0.1)
	block.nextn_hc_head_norm = tiny_new(&f.model, 1, TINY_HIDDEN, 0.5, 1.5)
	block.nextn_hc_head_down = tiny_new(&f.model, TINY_LOW_RANK, TINY_HIDDEN, -0.1, 0.1)
	block.nextn_hc_head_up = tiny_new(&f.model, TINY_HIDDEN, TINY_LOW_RANK, -0.1, 0.1)

	qwen4_mtp_lora_test_name_view(f, &block.nextn_eh_proj, "blk.40.nextn.eh_proj.weight")
	qwen4_mtp_lora_test_name_view(f, &block.nextn_hc_head_down, "blk.40.nextn.hc_head_down.weight")
	qwen4_mtp_lora_test_name_view(f, &block.nextn_hc_head_up, "blk.40.nextn.hc_head_up.weight")
	qwen4_mtp_lora_test_name_view(f, &block.attn_q, "blk.40.attn_q.weight")
	qwen4_mtp_lora_test_name_view(f, &block.attn_k, "blk.40.attn_k.weight")
	qwen4_mtp_lora_test_name_view(f, &block.attn_v, "blk.40.attn_v.weight")
	qwen4_mtp_lora_test_name_view(f, &block.attn_output, "blk.40.attn_output.weight")
	qwen4_mtp_lora_test_name_view(f, &block.indexer_q_proj, "blk.40.indexer.q_proj.weight")
	qwen4_mtp_lora_test_name_view(f, &block.indexer_k_proj, "blk.40.indexer.k_proj.weight")
	qwen4_mtp_lora_test_name_view(f, &block.ffn_gate_inp, "blk.40.ffn_gate_inp.weight")
	qwen4_mtp_lora_test_name_view(f, &block.ffn_gate_shexp, "blk.40.ffn_gate_shexp.weight")
	qwen4_mtp_lora_test_name_view(f, &block.ffn_up_shexp, "blk.40.ffn_up_shexp.weight")
	qwen4_mtp_lora_test_name_view(f, &block.ffn_down_shexp, "blk.40.ffn_down_shexp.weight")
	qwen4_mtp_lora_test_name_view(f, &block.hc_attn_down_inject, "blk.40.hc_attn_down_inject.weight")
	qwen4_mtp_lora_test_name_view(f, &block.hc_attn_up, "blk.40.hc_attn_up.weight")
	qwen4_mtp_lora_test_name_view(f, &block.hc_ffn_down_inject, "blk.40.hc_ffn_down_inject.weight")
	qwen4_mtp_lora_test_name_view(f, &block.hc_ffn_up, "blk.40.hc_ffn_up.weight")
	block.ffn_gate_exps.info.name = "blk.40.ffn_gate_exps.weight"
	block.ffn_up_exps.info.name = "blk.40.ffn_up_exps.weight"
	block.ffn_down_exps.info.name = "blk.40.ffn_down_exps.weight"

	out := f.model.weights.output
	qwen4_mtp_lora_test_name_view(f, &out, "output.weight")
	f.model.weights.output = out
	f.weights = Qwen4_Mtp_Weights {
		cfg    = f.model.cfg,
		file   = nil,
		block  = block^,
		output = out,
		lora   = nil,
	}
	if cpu.scratch_init(&f.scratch, TINY_HIDDEN) != nil {
		qwen4_mtp_lora_test_fixture_destroy(f)
		return false
	}
	if tensor.thread_pool_init(&f.pool, 1) != tensor.Pool_Error.None {
		qwen4_mtp_lora_test_fixture_destroy(f)
		return false
	}
	f.hidden = make([]f32, TINY_HIDDEN)
	f.embedding = make([]f32, TINY_W)
	for &value, index in f.hidden {
		value = f32(((index*5)%17)-8)*0.03125 + 0.007
	}
	for &value, index in f.embedding {
		value = f32(((index*3)%11)-5)*0.047 + 0.011
	}
	return true
}

@(private = "file")
qwen4_mtp_lora_test_fixture_destroy :: proc(f: ^Qwen4_Mtp_LoRA_Fixture) {
	if f == nil {
		return
	}
	qwen4_mtp_weights_destroy(&f.weights)
	cpu.scratch_destroy(&f.scratch)
	tensor.thread_pool_destroy(&f.pool)
	delete(f.hidden)
	delete(f.embedding)
	tiny_destroy(&f.model)
	f^ = {}
}

@(private = "file")
qwen4_mtp_lora_test_dense_targets :: proc(f: ^Qwen4_Mtp_LoRA_Fixture) -> [17]Qwen4_Mtp_LoRA_Target_View {
	block := &f.weights.block
	return [17]Qwen4_Mtp_LoRA_Target_View {
		{"blk.40.nextn.eh_proj.weight", &block.nextn_eh_proj},
		{"blk.40.attn_q.weight", &block.attn_q},
		{"blk.40.attn_k.weight", &block.attn_k},
		{"blk.40.attn_v.weight", &block.attn_v},
		{"blk.40.attn_output.weight", &block.attn_output},
		{"blk.40.indexer.q_proj.weight", &block.indexer_q_proj},
		{"blk.40.indexer.k_proj.weight", &block.indexer_k_proj},
		{"blk.40.ffn_gate_inp.weight", &block.ffn_gate_inp},
		{"blk.40.ffn_gate_shexp.weight", &block.ffn_gate_shexp},
		{"blk.40.ffn_up_shexp.weight", &block.ffn_up_shexp},
		{"blk.40.ffn_down_shexp.weight", &block.ffn_down_shexp},
		{"blk.40.hc_attn_down_inject.weight", &block.hc_attn_down_inject},
		{"blk.40.hc_attn_up.weight", &block.hc_attn_up},
		{"blk.40.hc_ffn_down_inject.weight", &block.hc_ffn_down_inject},
		{"blk.40.hc_ffn_up.weight", &block.hc_ffn_up},
		{"blk.40.nextn.hc_head_down.weight", &block.nextn_hc_head_down},
		{"blk.40.nextn.hc_head_up.weight", &block.nextn_hc_head_up},
	}
}

@(private = "file")
qwen4_mtp_lora_test_expert_targets :: proc(f: ^Qwen4_Mtp_LoRA_Fixture) -> [3]Qwen4_Mtp_LoRA_Target_View {
	block := &f.weights.block
	return [3]Qwen4_Mtp_LoRA_Target_View {
		{"blk.40.ffn_gate_exps.weight", &block.ffn_gate_exps},
		{"blk.40.ffn_up_exps.weight", &block.ffn_up_exps},
		{"blk.40.ffn_down_exps.weight", &block.ffn_down_exps},
	}
}

@(private = "file")
qwen4_mtp_lora_test_add_all_pairs :: proc(
	adapter: ^LoRA_Adapter,
	f: ^Qwen4_Mtp_LoRA_Fixture,
	scale: f32,
	split_hc := false,
) {
	low_rank := f.weights.cfg.hc_low_rank
	dense := qwen4_mtp_lora_test_dense_targets(f)
	for target, index in dense {
		seed := f32(index+1)
		if split_hc &&
		   (target.name == "blk.40.hc_attn_down_inject.weight" ||
		    target.name == "blk.40.hc_ffn_down_inject.weight") {
			prefix := "hc_attn" if target.name == "blk.40.hc_attn_down_inject.weight" else "hc_ffn"
			rank := 2
			a := make([]f32, rank*target.view.cols)
			b := make([]f32, target.view.rows*rank)
			defer delete(a)
			defer delete(b)
			qwen4_mtp_lora_test_fill_pair(a, b, rank, seed)
			down_name := fmt.tprintf("blk.40.%s_down.weight", prefix)
			inject_name := fmt.tprintf("blk.40.%s_inject.weight", prefix)
			qwen4_mtp_lora_test_set_pair(
				adapter, down_name, rank, low_rank, target.view.cols, scale,
				a, b[:low_rank*rank],
			)
			qwen4_mtp_lora_test_set_pair(
				adapter, inject_name, rank, target.view.rows-low_rank, target.view.cols, scale,
				a, b[low_rank*rank:],
			)
			continue
		}
		qwen4_mtp_lora_test_add_seeded_pair(
			adapter, target.name, 2, target.view.rows, target.view.cols, scale, seed,
		)
	}
	qwen4_mtp_lora_test_add_seeded_pair(
		adapter, "output.weight", 2, f.weights.output.rows, f.weights.output.cols, scale, 23,
	)
	for target, index in qwen4_mtp_lora_test_expert_targets(f) {
		dims := gguf.tensor_dims(target.view.info)
		rows := int(dims[1])
		experts := int(dims[2])
		qwen4_mtp_lora_test_add_expert_pair(
			adapter, target.name, target.view.cols, rows, experts, 2, scale, f32(31+index),
		)
	}
}

@(private = "file")
qwen4_mtp_lora_test_mutate_matrix :: proc(
	view: Tensor_View,
	pair: LoRA_Pair,
	user_scale: f32,
) {
	values, ok := tensor_view_f32(view)
	ensure(ok, "MTP reference requires F32 base weights")
	ensure(view.cols == pair.cols && pair.rows == view.rows, "MTP reference matrix shape mismatch")
	scale := pair.scale*user_scale
	if scale == 0 || math.is_nan(scale) || math.is_inf(scale) {
		return
	}
	for row in 0 ..< pair.rows {
		for r in 0 ..< pair.rank {
			coeff := scale*pair.b[row*pair.rank+r]
			for col in 0 ..< pair.cols {
				values[row*pair.cols+col] += coeff*pair.a[r*pair.cols+col]
			}
		}
	}
}

@(private = "file")
qwen4_mtp_lora_test_mutate_experts :: proc(
	view: Tensor_View,
	pair: LoRA_Expert_Pair,
	user_scale: f32,
) {
	values, ok := tensor_view_f32(view)
	ensure(ok, "MTP reference requires F32 expert weights")
	ensure(view.cols == pair.cols, "MTP reference expert width mismatch")
	for expert in 0 ..< pair.experts {
		expert_slice := &pair.expert_slices[expert]
		scale := expert_slice.scale*user_scale
		if scale == 0 || math.is_nan(scale) || math.is_inf(scale) {
			continue
		}
		base := expert*pair.rows*pair.cols
		for row in 0 ..< pair.rows {
			for r in 0 ..< pair.rank {
				coeff := scale*expert_slice.b[row*expert_slice.rank+r]
				for col in 0 ..< pair.cols {
					values[base+row*pair.cols+col] += coeff*expert_slice.a[r*pair.cols+col]
				}
			}
		}
	}
}

@(private = "file")
qwen4_mtp_lora_test_mutate_reference :: proc(f: ^Qwen4_Mtp_LoRA_Fixture, adapter: ^LoRA_Adapter) {
	for target in qwen4_mtp_lora_test_dense_targets(f) {
		pair := adapter.pairs[target.name]
		qwen4_mtp_lora_test_mutate_matrix(target.view^, pair, adapter.user_scale)
	}
	if pair, found := adapter.pairs["output.weight"]; found {
		qwen4_mtp_lora_test_mutate_matrix(f.weights.output, pair, adapter.user_scale)
	}
	for target in qwen4_mtp_lora_test_expert_targets(f) {
		if pair, found := adapter.expert_pairs[target.name]; found {
			qwen4_mtp_lora_test_mutate_experts(target.view^, pair, adapter.user_scale)
		}
	}
}

@(private = "file")
qwen4_mtp_lora_test_run_step :: proc(
	f: ^Qwen4_Mtp_LoRA_Fixture,
	state: ^Qwen4_Mtp_State,
	hidden, embedding: []f32,
) -> (
	logits: []f32,
	h_nextn: []f32,
	ok: bool,
) {
	result, valid := qwen4_mtp_forward_step(
		&f.weights, state, &f.scratch, &f.pool, hidden, embedding,
	)
	if !valid {
		return nil, nil, false
	}
	return slice.clone(result.logits, context.temp_allocator), slice.clone(result.h_nextn, context.temp_allocator), true
}

@(private = "file")
qwen4_mtp_lora_test_alt_inputs :: proc() -> (hidden, embedding: []f32) {
	hidden = make([]f32, TINY_HIDDEN)
	embedding = make([]f32, TINY_W)
	for &value, index in hidden {
		value = f32(((index*7+3)%19)-9)*0.027 + 0.013
	}
	for &value, index in embedding {
		value = f32(((index*5+1)%13)-6)*0.039 - 0.017
	}
	return hidden, embedding
}

@(private = "file")
qwen4_mtp_lora_test_state_init :: proc(
	f: ^Qwen4_Mtp_LoRA_Fixture,
) -> (
	state: Qwen4_Mtp_State,
	ok: bool,
) {
	built, err := qwen4_mtp_state_init(&f.weights, TINY_SEQ)
	if err != .None {
		return {}, false
	}
	return built, true
}

@(private = "file")
qwen4_mtp_lora_test_expect_close :: proc(
	t: ^testing.T,
	what: string,
	got, want: []f32,
	limit := f32(3.0e-4),
) {
	if !testing.expectf(t, len(got) == len(want), "%s length %d vs %d", what, len(got), len(want)) {
		return
	}
	worst := f32(0)
	for value, index in got {
		worst = max(worst, abs(value-want[index]))
	}
	testing.expectf(t, worst <= limit, "%s max abs diff %g exceeds %g", what, worst, limit)
}

@(private = "file")
qwen4_mtp_lora_test_expect_slice_equal :: proc(t: ^testing.T, what: string, a, b: []$T) {
	testing.expectf(t, slice.equal(a, b), "%s differs", what)
}

@(private)
qwen4_mtp_lora_test_max_diff :: proc(a, b: []f32) -> f32 {
	worst := f32(0)
	for value, index in a {
		worst = max(worst, abs(value-b[index]))
	}
	return worst
}

@(private)
qwen4_mtp_lora_test_finite :: proc(values: []f32) -> bool {
	for value in values {
		if math.is_nan(value) || math.is_inf(value) {
			return false
		}
	}
	return true
}

@(private = "file")
qwen4_mtp_lora_test_write_base :: proc(t: ^testing.T, dir: string) -> (path: string, ok: bool) {
	Base_Tensor :: struct {
		name:   string,
		dims:   [3]u64,
		n_dims: u32,
	}
	tensors := []Base_Tensor {
		{"blk.40.nextn.eh_proj.weight", {16, 8, 0}, 2},
		{"blk.40.nextn.hc_head_down.weight", {32, 4, 0}, 2},
		{"blk.40.nextn.hc_head_up.weight", {4, 32, 0}, 2},
		{"blk.40.attn_q.weight", {8, 16, 0}, 2},
		{"blk.40.attn_k.weight", {8, 4, 0}, 2},
		{"blk.40.attn_v.weight", {8, 4, 0}, 2},
		{"blk.40.attn_output.weight", {8, 8, 0}, 2},
		{"blk.40.indexer.q_proj.weight", {8, 16, 0}, 2},
		{"blk.40.indexer.k_proj.weight", {8, 8, 0}, 2},
		{"blk.40.ffn_gate_inp.weight", {8, 4, 0}, 2},
		{"blk.40.ffn_gate_shexp.weight", {8, 6, 0}, 2},
		{"blk.40.ffn_up_shexp.weight", {8, 6, 0}, 2},
		{"blk.40.ffn_down_shexp.weight", {6, 8, 0}, 2},
		{"blk.40.hc_attn_down_inject.weight", {32, 8, 0}, 2},
		{"blk.40.hc_attn_up.weight", {4, 32, 0}, 2},
		{"blk.40.hc_ffn_down_inject.weight", {32, 8, 0}, 2},
		{"blk.40.hc_ffn_up.weight", {4, 32, 0}, 2},
		{"blk.40.ffn_gate_exps.weight", {8, 6, 4}, 3},
		{"blk.40.ffn_up_exps.weight", {8, 6, 4}, 3},
		{"blk.40.ffn_down_exps.weight", {6, 8, 4}, 3},
		{"output.weight", {8, 64, 0}, 2},
		{"token_embd.weight", {8, 64, 0}, 2},
		{"per_layer_token_embd.weight", {8, 64, 0}, 2},
	}
	w := Lora_Test_Writer{}
	w.data = make([dynamic]u8, context.temp_allocator)
	ltw_bytes(&w, transmute([]u8)string("GGUF"))
	ltw_u32(&w, 3)
	ltw_u64(&w, u64(len(tensors)))
	ltw_u64(&w, 6)
	ltw_kv_string(&w, "general.architecture", "qwen4")
	ltw_kv_u32(&w, "qwen4.block_count", 41)
	ltw_kv_u32(&w, "qwen4.nextn_predict_layers", 1)
	ltw_kv_u32(&w, "qwen4.hyper_connection.count", 4)
	ltw_kv_u32(&w, "qwen4.hyper_connection.low_rank", 4)
	ltw_kv_u32(&w, "qwen4.embedding_length", 8)
	offsets := make([]u64, len(tensors), context.temp_allocator)
	sizes := make([]u64, len(tensors), context.temp_allocator)
	cursor: u64 = 0
	for index in 0 ..< len(tensors) {
		spec := &tensors[index]
		bytes: u64 = 4
		for dim in 0 ..< int(spec.n_dims) {
			bytes *= spec.dims[dim]
		}
		sizes[index] = bytes
		offsets[index] = cursor
		cursor = (cursor+bytes+31) & ~u64(31)
	}
	for index in 0 ..< len(tensors) {
		spec := &tensors[index]
		ltw_tensor(&w, spec.name, spec.dims[:int(spec.n_dims)], .F32, offsets[index])
	}
	ltw_pad(&w, 32)
	data_start := u64(len(w.data))
	for index in 0 ..< len(tensors) {
		target := data_start+offsets[index]
		for u64(len(w.data)) < target {
			append(&w.data, 0)
		}
		for _ in 0 ..< sizes[index] {
			append(&w.data, 0)
		}
	}
	return lora_test_write_file(t, dir, "qwen4-mtp-base.gguf", w.data[:])
}

@(private = "file")
qwen4_mtp_lora_test_f32_payload :: proc(elements: int) -> []u8 {
	values := make([]f32, elements, context.temp_allocator)
	for &value, index in values {
		value = f32(((index*7)%13)-6)*0.03125
	}
	return mem.slice_to_bytes(values)
}

@(private = "file")
qwen4_mtp_lora_test_pair_specs :: proc(
	target: string,
	cols, rows, rank, experts: int,
) -> [2]Lora_Test_Tensor {
	a_elements := cols*rank
	b_elements := rank*rows
	a_dims: []u64
	b_dims: []u64
	if experts > 0 {
		a_dims = make([]u64, 3, context.temp_allocator)
		b_dims = make([]u64, 3, context.temp_allocator)
		a_dims[0], a_dims[1], a_dims[2] = u64(cols), u64(rank), u64(experts)
		b_dims[0], b_dims[1], b_dims[2] = u64(rank), u64(rows), u64(experts)
		a_elements *= experts
		b_elements *= experts
	} else {
		a_dims = make([]u64, 2, context.temp_allocator)
		b_dims = make([]u64, 2, context.temp_allocator)
		a_dims[0], a_dims[1] = u64(cols), u64(rank)
		b_dims[0], b_dims[1] = u64(rank), u64(rows)
	}
	a_name := fmt.tprintf("%s.lora_a", target)
	b_name := fmt.tprintf("%s.lora_b", target)
	return [2]Lora_Test_Tensor {
		{
			name    = a_name,
			dims    = a_dims,
			kind    = .F32,
			payload = qwen4_mtp_lora_test_f32_payload(a_elements),
		},
		{
			name    = b_name,
			dims    = b_dims,
			kind    = .F32,
			payload = qwen4_mtp_lora_test_f32_payload(b_elements),
		},
	}
}

@(test)
test_lora_mtp_loader_targets_and_alpha_rank :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-lora-mtp-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer os.remove_all(dir)
	base_path, base_ok := qwen4_mtp_lora_test_write_base(t, dir)
	if !base_ok {
		return
	}
	base, open_err := gguf.open(base_path, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base: %v", open_err) {
		return
	}
	defer gguf.close(base)

	Dense_Case :: struct {
		name: string,
		cols: int,
		rows: int,
	}
	dense_cases := []Dense_Case {
		{"blk.40.nextn.eh_proj.weight", 16, 8},
		{"blk.40.nextn.hc_head_down.weight", 32, 4},
		{"blk.40.nextn.hc_head_up.weight", 4, 32},
		{"blk.40.attn_q.weight", 8, 16},
		{"blk.40.ffn_gate_shexp.weight", 8, 6},
		{"blk.40.hc_attn_down_inject.weight", 32, 8},
		{"blk.40.hc_attn_down.weight", 32, 4},
		{"blk.40.hc_attn_inject.weight", 32, 4},
		{"blk.40.hc_attn_up.weight", 4, 32},
		{"blk.40.hc_ffn_down_inject.weight", 32, 8},
		{"blk.40.hc_ffn_down.weight", 32, 4},
		{"blk.40.hc_ffn_inject.weight", 32, 4},
		{"blk.40.hc_ffn_up.weight", 4, 32},
		{"output.weight", 8, 64},
	}
	for test_case in dense_cases {
		specs := qwen4_mtp_lora_test_pair_specs(test_case.name, test_case.cols, test_case.rows, 2, 0)
		path, ok := lora_test_write_adapter_specs(t, dir, "qwen4", 6, specs[:])
		if !ok {
			return
		}
		adapter, failure := lora_load(path, base, context.temp_allocator)
		if !testing.expectf(
			t, adapter != nil && failure == "", "load %s: %s", test_case.name, failure,
		) {
			if failure != "" {
				delete(failure, context.temp_allocator)
			}
			if adapter != nil {
				lora_destroy(adapter)
			}
			continue
		}
		pair, found := adapter.pairs[test_case.name]
		testing.expectf(t, found, "pair %s must be present", test_case.name)
		if found {
			testing.expect_value(t, pair.rank, 2)
			testing.expect_value(t, pair.rows, test_case.rows)
			testing.expect_value(t, pair.cols, test_case.cols)
			testing.expect_value(t, pair.scale, f32(3))
			testing.expect_value(t, len(pair.a), 2*test_case.cols)
			testing.expect_value(t, len(pair.b), 2*test_case.rows)
		}
		if lora_is_qwen4_hc_target("qwen4", test_case.name) {
			testing.expect(t, adapter.hc_active, "mixer HC target must mark the adapter HC-active")
		}
		testing.expect_value(t, len(adapter.expert_pairs), 0)
		lora_destroy(adapter)
	}

	Expert_Case :: struct {
		name:    string,
		cols:    int,
		rows:    int,
		experts: int,
	}
	expert_cases := []Expert_Case {
		{"blk.40.ffn_gate_exps.weight", 8, 6, 4},
		{"blk.40.ffn_up_exps.weight", 8, 6, 4},
		{"blk.40.ffn_down_exps.weight", 6, 8, 4},
	}
	for test_case in expert_cases {
		specs := qwen4_mtp_lora_test_pair_specs(
			test_case.name, test_case.cols, test_case.rows, 2, test_case.experts,
		)
		path, ok := lora_test_write_adapter_specs(t, dir, "qwen4", 6, specs[:])
		if !ok {
			return
		}
		adapter, failure := lora_load(path, base, context.temp_allocator)
		if !testing.expectf(
			t, adapter != nil && failure == "", "load expert %s: %s", test_case.name, failure,
		) {
			if failure != "" {
				delete(failure, context.temp_allocator)
			}
			if adapter != nil {
				lora_destroy(adapter)
			}
			continue
		}
		pair, found := adapter.expert_pairs[test_case.name]
		testing.expectf(t, found, "expert pair %s must be present", test_case.name)
		if found {
			testing.expect_value(t, pair.experts, test_case.experts)
			testing.expect_value(t, pair.rank, 2)
			testing.expect_value(t, pair.cols, test_case.cols)
			testing.expect_value(t, pair.rows, test_case.rows)
			testing.expect_value(t, pair.scale, f32(3))
			testing.expect_value(t, len(pair.expert_slices), test_case.experts)
			for expert_slice in pair.expert_slices {
				testing.expect_value(t, expert_slice.scale, f32(3))
			}
		}
		testing.expect_value(t, len(adapter.pairs), 0)
		lora_destroy(adapter)
	}

	cases := []struct {
		name: string,
		want: string,
	}{
		{"token_embd.weight", "embedding lookup"},
		{"blk.40.nextn.enorm.weight", "norm parameter"},
		{"blk.40.nextn.hnorm.weight", "norm parameter"},
		{"blk.40.nextn.hc_head_norm.weight", "norm parameter"},
		{"blk.40.nextn.embed_tokens.weight", "separate MTP embedding"},
		{"blk.40.nextn.shared_head_head.weight", "separate MTP embedding"},
		{"blk.40.nextn.pre_projection.weight", "separate MTP embedding"},
		{"blk.40.ffn_gate_inp_shexp.weight", "shared-expert gate projection"},
		{"blk.40.nextn_eh_proj.weight", "not a linear MTP projection"},
		{"blk.41.attn_q.weight", "outside the model"},
		{"blk.3.nextn.eh_proj.weight", "target the Qwen4 MTP draft block"},
		{"nextn.eh_proj.weight", "canonical"},
	}
	for test_case in cases {
		specs := qwen4_mtp_lora_test_pair_specs(test_case.name, 4, 3, 2, 0)
		lora_test_expect_load_failure(t, dir, "qwen4", 6, base, specs[:], test_case.want)
	}
}

@(private = "file")
qwen4_mtp_lora_test_two_steps :: proc(
	f: ^Qwen4_Mtp_LoRA_Fixture,
	alt_hidden, alt_embedding: []f32,
) -> (logits0, residual0, logits1, residual1: []f32, ok: bool) {
	state, ready := qwen4_mtp_lora_test_state_init(f)
	if !ready {
		return
	}
	defer qwen4_mtp_state_destroy(&state)
	logits0, residual0, ok = qwen4_mtp_lora_test_run_step(f, &state, f.hidden, f.embedding)
	if ok {
		logits1, residual1, ok = qwen4_mtp_lora_test_run_step(f, &state, alt_hidden, alt_embedding)
	}
	return
}

@(test)
test_lora_mtp_cpu_forward_matches_weight_reference_and_hc_split :: proc(t: ^testing.T) {
	adapted, reference: Qwen4_Mtp_LoRA_Fixture
	if !testing.expect(t, qwen4_mtp_lora_test_fixture_init(&adapted)) {
		return
	}
	defer qwen4_mtp_lora_test_fixture_destroy(&adapted)
	if !testing.expect(t, qwen4_mtp_lora_test_fixture_init(&reference)) {
		return
	}
	defer qwen4_mtp_lora_test_fixture_destroy(&reference)

	adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&adapter)
	qwen4_mtp_lora_test_add_all_pairs(&adapter, &adapted, 1.25, false)
	split_adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&split_adapter)
	qwen4_mtp_lora_test_add_all_pairs(&split_adapter, &adapted, 1.25, true)

	// Snapshot the base tensor files to prove the forward pass never mutates
	// stored base weights.
	base_probe := slice.clone(adapted.weights.block.nextn_eh_proj.data)
	defer delete(base_probe)
	base_hc_probe := slice.clone(adapted.weights.block.hc_attn_down_inject.data)
	defer delete(base_hc_probe)
	base_output_probe := slice.clone(adapted.weights.output.data)
	defer delete(base_output_probe)

	alt_hidden, alt_embedding := qwen4_mtp_lora_test_alt_inputs()
	defer delete(alt_hidden)
	defer delete(alt_embedding)

	// Base run with no adapter.
	base_state, base_ok := qwen4_mtp_lora_test_state_init(&adapted)
	if !testing.expect(t, base_ok) {
		return
	}
	defer qwen4_mtp_state_destroy(&base_state)
	base_logits0, base_h0, valid0 := qwen4_mtp_lora_test_run_step(
		&adapted, &base_state, adapted.hidden, adapted.embedding,
	)
	if !testing.expect(t, valid0) {
		return
	}

	// Adapted run through all MTP linear targets.
	adapted.weights.lora = &adapter
	adapted_logits0, adapted_h0, adapted_logits1, adapted_h1, adapted_ok := qwen4_mtp_lora_test_two_steps(
		&adapted, alt_hidden, alt_embedding,
	)
	if !testing.expect(t, adapted_ok) {
		return
	}

	// Reference: mutate the base tensors by the exact LoRA delta and run with
	// no adapter. This checks every projection's placement and scale.
	adapted.weights.lora = nil
	qwen4_mtp_lora_test_mutate_reference(&reference, &adapter)
	ref_logits0, ref_h0, ref_logits1, ref_h1, ref_ok := qwen4_mtp_lora_test_two_steps(
		&reference, alt_hidden, alt_embedding,
	)
	if !testing.expect(t, ref_ok) {
		return
	}

	qwen4_mtp_lora_test_expect_close(t, "MTP step 0 reference logits", adapted_logits0, ref_logits0)
	qwen4_mtp_lora_test_expect_close(t, "MTP step 0 reference residual", adapted_h0, ref_h0)
	qwen4_mtp_lora_test_expect_close(t, "MTP step 1 reference logits", adapted_logits1, ref_logits1)
	qwen4_mtp_lora_test_expect_close(t, "MTP step 1 reference residual", adapted_h1, ref_h1)
	testing.expectf(
		t, qwen4_mtp_lora_test_max_diff(base_logits0, adapted_logits0) > 1e-3,
		"MTP adapter must change logits",
	)
	testing.expectf(
		t, qwen4_mtp_lora_test_max_diff(base_h0, adapted_h0) > 1e-3,
		"MTP adapter must change the nextn residual",
	)

	// Fused and split HC targets produce the same projection deltas.
	adapted.weights.lora = &split_adapter
	split_logits0, split_h0, split_logits1, split_h1, split_ok := qwen4_mtp_lora_test_two_steps(
		&adapted, alt_hidden, alt_embedding,
	)
	if !testing.expect(t, split_ok) {
		return
	}
	qwen4_mtp_lora_test_expect_close(t, "split HC step 0 logits", split_logits0, adapted_logits0)
	qwen4_mtp_lora_test_expect_close(t, "split HC step 0 residual", split_h0, adapted_h0)
	qwen4_mtp_lora_test_expect_close(t, "split HC step 1 logits", split_logits1, adapted_logits1)
	qwen4_mtp_lora_test_expect_close(t, "split HC step 1 residual", split_h1, adapted_h1)

	testing.expectf(
		t, slice.equal(base_probe, adapted.weights.block.nextn_eh_proj.data),
		"base nextn.eh_proj weight changed",
	)
	testing.expectf(
		t, slice.equal(base_hc_probe, adapted.weights.block.hc_attn_down_inject.data),
		"base hc_attn_down_inject weight changed",
	)
	testing.expectf(
		t, slice.equal(base_output_probe, adapted.weights.output.data),
		"base output weight changed",
	)

	{
	f: Qwen4_Mtp_LoRA_Fixture
	if !testing.expect(t, qwen4_mtp_lora_test_fixture_init(&f)) {
		return
	}
	defer qwen4_mtp_lora_test_fixture_destroy(&f)

	adapter_a := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&adapter_a)
	qwen4_mtp_lora_test_add_all_pairs(&adapter_a, &f, 0.9, false)
	adapter_b := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&adapter_b)
	qwen4_mtp_lora_test_add_all_pairs(&adapter_b, &f, -1.1, false)

	scale_alt_hidden, scale_alt_embedding := qwen4_mtp_lora_test_alt_inputs()
	defer delete(scale_alt_hidden)
	defer delete(scale_alt_embedding)

	// Missing adapter equals the base exactly.
	scale_base_state, scale_base_ok := qwen4_mtp_lora_test_state_init(&f)
	if !testing.expect(t, scale_base_ok) {
		return
	}
	defer qwen4_mtp_state_destroy(&scale_base_state)
	scale_base_logits, scale_base_h, scale_base_valid := qwen4_mtp_lora_test_run_step(
		&f, &scale_base_state, f.hidden, f.embedding,
	)
	if !testing.expect(t, scale_base_valid) {
		return
	}

	// user_scale zero and pair scale zero both reproduce the base exactly.
	f.weights.lora = &adapter_a
	adapter_a.user_scale = 0
	zero_user_state, zero_user_ok := qwen4_mtp_lora_test_state_init(&f)
	if !testing.expect(t, zero_user_ok) {
		return
	}
	defer qwen4_mtp_state_destroy(&zero_user_state)
	zero_user_logits, zero_user_h, zero_user_valid := qwen4_mtp_lora_test_run_step(
		&f, &zero_user_state, f.hidden, f.embedding,
	)
	if !testing.expect(t, zero_user_valid) {
		return
	}
	qwen4_mtp_lora_test_expect_slice_equal(t, "user_scale zero logits", scale_base_logits, zero_user_logits)
	qwen4_mtp_lora_test_expect_slice_equal(t, "user_scale zero residual", scale_base_h, zero_user_h)

	qwen4_mtp_lora_test_set_all_scales(&adapter_a, 0)
	adapter_a.user_scale = 1
	zero_pair_state, zero_pair_ok := qwen4_mtp_lora_test_state_init(&f)
	if !testing.expect(t, zero_pair_ok) {
		return
	}
	defer qwen4_mtp_state_destroy(&zero_pair_state)
	zero_pair_logits, zero_pair_h, zero_pair_valid := qwen4_mtp_lora_test_run_step(
		&f, &zero_pair_state, f.hidden, f.embedding,
	)
	if !testing.expect(t, zero_pair_valid) {
		return
	}
	qwen4_mtp_lora_test_expect_slice_equal(t, "pair scale zero logits", scale_base_logits, zero_pair_logits)
	qwen4_mtp_lora_test_expect_slice_equal(t, "pair scale zero residual", scale_base_h, zero_pair_h)

	// Restore adapter A's scale and run a two-position sequence.
	qwen4_mtp_lora_test_set_all_scales(&adapter_a, 0.9)
	f.weights.lora = &adapter_a
	a_state, a_ok := qwen4_mtp_lora_test_state_init(&f)
	if !testing.expect(t, a_ok) {
		return
	}
	defer qwen4_mtp_state_destroy(&a_state)
	a_logits0, a_h0, a_valid0 := qwen4_mtp_lora_test_run_step(
		&f, &a_state, f.hidden, f.embedding,
	)
	if !testing.expect(t, a_valid0) {
		return
	}
	_, a_h1, a_valid1 := qwen4_mtp_lora_test_run_step(
		&f, &a_state, scale_alt_hidden, scale_alt_embedding,
	)
	if !testing.expect(t, a_valid1) {
		return
	}
	testing.expect_value(t, a_state.inner.pos, 2)

	// Swapping adapters or changing user_scale while the MTP cache is populated
	// must fail until the caller resets the cache.
	f.weights.lora = &adapter_b
	_, _, swapped_valid := qwen4_mtp_lora_test_run_step(
		&f, &a_state, f.hidden, f.embedding,
	)
	testing.expect(t, !swapped_valid, "adapter swap with a populated MTP cache must be invalidated")
	testing.expect_value(t, a_state.inner.pos, 2)
	qwen4_mtp_state_reset(&a_state)
	b_logits0, _, b_valid0 := qwen4_mtp_lora_test_run_step(
		&f, &a_state, f.hidden, f.embedding,
	)
	if !testing.expect(t, b_valid0) {
		return
	}
	_, b_h1, b_valid1 := qwen4_mtp_lora_test_run_step(
		&f, &a_state, scale_alt_hidden, scale_alt_embedding,
	)
	if !testing.expect(t, b_valid1) {
		return
	}
	testing.expectf(
		t, qwen4_mtp_lora_test_max_diff(a_logits0, b_logits0) > 1e-3,
		"adapter B must differ from adapter A",
	)
	testing.expectf(
		t, qwen4_mtp_lora_test_max_diff(a_h1, b_h1) > 1e-3,
		"adapter B residual must differ from adapter A",
	)

	// User-scale mutation invalidates the cached deltas until reset.
	qwen4_mtp_state_reset(&a_state)
	f.weights.lora = &adapter_a
	_, _, scale_mut_valid := qwen4_mtp_lora_test_run_step(
		&f, &a_state, f.hidden, f.embedding,
	)
	if !testing.expect(t, scale_mut_valid) {
		return
	}
	adapter_a.user_scale = 0.5
	_, _, mutated_scale_valid := qwen4_mtp_lora_test_run_step(
		&f, &a_state, scale_alt_hidden, scale_alt_embedding,
	)
	testing.expect(t, !mutated_scale_valid, "user_scale change with a populated cache must be invalidated")
	adapter_a.user_scale = 1
	qwen4_mtp_state_reset(&a_state)

	// Resetting and reselecting adapter A reproduces its earlier output.
	f.weights.lora = &adapter_a
	again_logits0, again_h0, again_valid0 := qwen4_mtp_lora_test_run_step(
		&f, &a_state, f.hidden, f.embedding,
	)
	if !testing.expect(t, again_valid0) {
		return
	}
	qwen4_mtp_lora_test_expect_slice_equal(t, "adapter A repeat logits", a_logits0, again_logits0)
	qwen4_mtp_lora_test_expect_slice_equal(t, "adapter A repeat residual", a_h0, again_h0)

	// Removing the adapter with a populated cache also requires a reset, after
	// which the missing-adapter run equals the base again.
	f.weights.lora = nil
	_, _, removed_valid := qwen4_mtp_lora_test_run_step(
		&f, &a_state, scale_alt_hidden, scale_alt_embedding,
	)
	testing.expect(t, !removed_valid, "removing the adapter with a populated cache must be invalidated")
	qwen4_mtp_state_reset(&a_state)
	cleared_logits, cleared_h, cleared_valid := qwen4_mtp_lora_test_run_step(
		&f, &a_state, f.hidden, f.embedding,
	)
	if !testing.expect(t, cleared_valid) {
		return
	}
	qwen4_mtp_lora_test_expect_slice_equal(t, "missing adapter logits", scale_base_logits, cleared_logits)
	qwen4_mtp_lora_test_expect_slice_equal(t, "missing adapter residual", scale_base_h, cleared_h)
	}
}
