package model

import "core:fmt"
import "core:math"
import "../gguf"
import tracy "../tracy"

INKLING2_ARCHITECTURE :: "inkling2"
INKLING2_LOOP_ARCHITECTURE :: "inkling2_loop"

Inkling2_Config :: struct {
	context_length, width, experts, block_size, conv, window: int,
	n_vocab_padded, n_vocab_unpadded, relative, extent, floor: int,
	core_start, core_end, passes, rank: int,
	varying: bool,
	epsilon, qk_clip, rel_clip, alpha, beta, linear_beta, scale, cap: f32,
}

Inkling2_Controller :: struct {
	down, gain, forget: Tensor_View,
}

Inkling2_Layer :: struct {
	heads, kv_heads, dim, hidden, used: int,
	swa: bool,
	norm, qkv: [3]Tensor_View,
	conv: [4]Tensor_View,
	conv_proj: [2]Tensor_View,
	gate, output, sink, q_clip, rel, rel_bias, rel_clip: Tensor_View,
	attn_query, ffn_query, ffn_norm, router, bias, gate_up, down: Tensor_View,
	gate_up_scale, down_scale, msg_query: Tensor_View,
	ctrl: [4]Inkling2_Controller,
}

Inkling2_Weights :: struct {
	cfg: Inkling2_Config,
	embedding, embedding_norm, output, output_norm, output_query: Tensor_View,
	layers: []Inkling2_Layer,
}

inkling2_weights_destroy :: proc(weights: ^Inkling2_Weights) {
	delete(weights.layers)
	weights^ = {}
}

@(private)
Inkling2_Loader :: struct {
	file: ^gguf.File,
	arch, prefix, failure: string,
	count: int,
}

@(private)
inkling2_dim :: proc(loader: ^Inkling2_Loader, name: string, index := -1, fallback := -1) -> int {
	key := fmt.tprintf("%s.%s", loader.arch, name)
	if value, ok := gguf.get_u32(loader.file, key); ok {
		return int(value)
	}
	if index >= 0 {
		if values, ok := gguf.get_i32_array(loader.file, key); ok && len(values) == loader.count && values[index] > 0 {
			return int(values[index])
		}
		if values, ok := gguf.get_u32_array(loader.file, key); ok && len(values) == loader.count {
			return int(values[index])
		}
	}
	if _, found := gguf.get_kv(loader.file, key); !found && fallback >= 0 {
		return fallback
	}
	loader.failure = fmt.tprintf("missing or invalid %s", key)
	return 0
}

@(private)
inkling2_float :: proc(loader: ^Inkling2_Loader, name: string, fallback: f32 = -1) -> f32 {
	key := fmt.tprintf("%s.%s", loader.arch, name)
	value, ok := gguf.get_f32(loader.file, key)
	if !ok && fallback >= 0 {
		if _, found := gguf.get_kv(loader.file, key); !found {
			return fallback
		}
	}
	if !ok || math.is_nan(value) || math.is_inf(value) || value < 0 || (value == 0 && fallback < 0 && name != "attention.log_scale_alpha") {
		loader.failure = fmt.tprintf("invalid %s", key)
	}
	return value
}

@(private)
inkling2_tensor :: proc(loader: ^Inkling2_Loader, role: string, cols: int, rows := 1, experts := 1, suffix := "weight") -> Tensor_View {
	if loader.failure != "" {
		return {}
	}
	name := fmt.tprintf("%s%s.%s", loader.prefix, role, suffix)
	if suffix == "weight" {
		for kind in ([]string{"scale", "input_scale"}) {
			if kind == "scale" && (role == "ffn_gate_up_exps" || role == "ffn_down_exps") {
				continue
			}
			scale := fmt.tprintf("%s%s.%s", loader.prefix, role, kind)
			if _, present := gguf.find_tensor(loader.file, scale); present {
				loader.failure = fmt.tprintf("unsupported weight scaling tensor %s", scale)
				return {}
			}
		}
	}
	info, found := gguf.find_tensor(loader.file, name)
	if !found {
		if suffix == "weight" {
			loader.failure = fmt.tprintf("missing %s", name)
		}
		return {}
	}
	view, err := tensor_view_build(loader.file, info, 3)
	expected := [3]int{cols, rows, experts}
	dims := gguf.tensor_dims(info)
	if err != .None || !weight_dtype_cpu_supported(view.dtype) {
		loader.failure = fmt.tprintf("invalid or unsupported %s (%v, %v)", name, info.type, err)
		return {}
	}
	for dim, axis in expected {
		if (axis < len(dims) ? int(dims[axis]) : 1) != dim {
			loader.failure = fmt.tprintf("invalid %s shape %v, expected %v", name, dims, expected)
			return {}
		}
	}
	return view
}

inkling2_weights_load :: proc(file: ^gguf.File) -> (weights: Inkling2_Weights, failure: string) {
	zone := tracy.zone("load.inkling2_weights")
	trace_file_bytes(zone, file)
	arch, _ := gguf.get_string(file, "general.architecture")
	if arch != INKLING2_ARCHITECTURE && arch != INKLING2_LOOP_ARCHITECTURE {
		return {}, "unsupported Inkling2 architecture"
	}
	loader := Inkling2_Loader{file = file, arch = arch}
	count := inkling2_dim(&loader, "block_count")
	loader.count = count
	cfg := Inkling2_Config{
		context_length = inkling2_dim(&loader, "context_length"),
		width = inkling2_dim(&loader, "embedding_length"),
		experts = inkling2_dim(&loader, "expert_count"),
		n_vocab_padded = inkling2_dim(&loader, "vocab_size"),
		n_vocab_unpadded = inkling2_dim(&loader, "vocab_size_unpadded"),
		block_size = inkling2_dim(&loader, "attn_res.block_size"),
		conv = inkling2_dim(&loader, "shortconv.l_cache"),
		window = inkling2_dim(&loader, "attention.sliding_window"),
		relative = inkling2_dim(&loader, "attention.relative_length"),
		extent = inkling2_dim(&loader, "attention.relative_extent"),
		floor = inkling2_dim(&loader, "attention.log_scale_floor"),
		alpha = inkling2_float(&loader, "attention.log_scale_alpha"),
		epsilon = inkling2_float(&loader, "attention.layer_norm_rms_epsilon"),
		qk_clip = inkling2_float(&loader, "attention.qk_clip"),
		rel_clip = inkling2_float(&loader, "attention.relative_clip"),
		beta = inkling2_float(&loader, "activation.situ_beta"),
		linear_beta = inkling2_float(&loader, "activation.situ_linear_beta"),
		scale = inkling2_float(&loader, "expert_weights_scale", 1),
		cap = inkling2_float(&loader, "final_logit_softcapping", 0),
		passes = 1,
	}
	pattern, _ := gguf.get_bool_array(file, fmt.tprintf("%s.attention.sliding_window_pattern", arch))
	tokens, _ := gguf.get_string_array(file, "tokenizer.ggml.tokens")
	if loader.failure != "" {
		return {}, loader.failure
	}
	if count < 1 || count > 512 || len(pattern) != count || cfg.context_length == 0 || cfg.width == 0 ||
	   cfg.experts == 0 || cfg.block_size == 0 || cfg.conv < 2 || cfg.conv > 64 || cfg.relative == 0 ||
	   cfg.extent == 0 || cfg.extent > int(max(i32)) || cfg.window == 0 || cfg.window > int(max(i32)) || cfg.floor == 0 ||
	   cfg.n_vocab_unpadded == 0 || cfg.n_vocab_unpadded > cfg.n_vocab_padded || len(tokens) != cfg.n_vocab_unpadded {
		return {}, "invalid Inkling2 dimensions, vocabulary or sliding window pattern"
	}
	if arch == INKLING2_LOOP_ARCHITECTURE {
		cfg.core_start = inkling2_dim(&loader, "loop.start")
		cfg.core_end = inkling2_dim(&loader, "loop.end")
		cfg.passes = inkling2_dim(&loader, "loop.count")
		cfg.rank = inkling2_dim(&loader, "loop.gate_rank")
		key := fmt.tprintf("%s.loop.varying", arch)
		if _, found := gguf.get_kv(file, key); found {
			varying, ok := gguf.get_bool(file, key)
			if !ok {
				return {}, "invalid loop.varying"
			}
			cfg.varying = varying
		}
		if cfg.passes < (cfg.varying ? 1 : 2) || cfg.rank == 0 || cfg.core_start == 0 ||
		   cfg.core_start >= cfg.core_end || cfg.core_end > count || cfg.core_start%cfg.block_size != 0 ||
		   cfg.core_end%cfg.block_size != 0 || inkling2_dim(&loader, "nextn_predict_layers", fallback = 0) != 0 ||
		   count+(cfg.passes-1)*(cfg.core_end-cfg.core_start) > 512 {
			return {}, "invalid Inkling2 loop geometry"
		}
	}
	width := cfg.width
	weights.cfg = cfg
	weights.embedding = inkling2_tensor(&loader, "token_embd", width, cfg.n_vocab_padded)
	weights.embedding_norm = inkling2_tensor(&loader, "token_embd_norm", width)
	weights.output = inkling2_tensor(&loader, "output", width, cfg.n_vocab_padded)
	weights.output_norm = inkling2_tensor(&loader, "output_norm", width)
	weights.output_query = inkling2_tensor(&loader, "output_res_query", width)
	layers, err := make([]Inkling2_Layer, count)
	if err != nil {
		return {}, "cannot allocate Inkling2 layers"
	}
	defer if failure != "" {
		delete(layers)
	}
	weights.layers = layers
	for &layer, index in layers {
		loader.prefix = fmt.tprintf("blk.%d.", index)
		layer.swa = pattern[index]
		layer.heads = inkling2_dim(&loader, "attention.head_count", index)
		layer.kv_heads = inkling2_dim(&loader, "attention.head_count_kv", index, layer.heads)
		layer.hidden = inkling2_dim(&loader, "expert_feed_forward_length", index)
		layer.used = inkling2_dim(&loader, "expert_used_count", index)
		layer.dim = inkling2_dim(&loader, "attention.key_length", index, width/max(1, layer.heads))
		value_dim := inkling2_dim(&loader, "attention.value_length", index, layer.dim)
		if layer.swa {
			layer.dim = inkling2_dim(&loader, "attention.key_length_swa", index, layer.dim)
			value_dim = inkling2_dim(&loader, "attention.value_length_swa", index, value_dim)
		}
		if loader.failure != "" {
			return {}, loader.failure
		}
		if layer.heads == 0 || layer.kv_heads == 0 || layer.heads%layer.kv_heads != 0 ||
		   layer.dim == 0 || layer.dim != value_dim || layer.hidden == 0 || layer.used == 0 || layer.used > cfg.experts ||
		   u64(layer.dim)*u64(layer.kv_heads)+u64(width) > u64(max(u32))/(2*u64(cfg.conv-1)) {
			return {}, fmt.tprintf("invalid Inkling2 geometry at layer %d", index)
		}
		inkling2_load_layer(&loader, &cfg, &layer, index)
		if loader.failure != "" {
			return {}, loader.failure
		}
	}
	return weights, ""
}

@(private)
inkling2_load_layer :: proc(loader: ^Inkling2_Loader, cfg: ^Inkling2_Config, layer: ^Inkling2_Layer, index: int) {
	width, heads := cfg.width, layer.heads
	query, kv := layer.dim*heads, layer.dim*layer.kv_heads
	layer.qkv[0] = inkling2_tensor(loader, "attn_q", width, query)
	layer.qkv[1] = inkling2_tensor(loader, "attn_k", width, kv)
	layer.qkv[2] = inkling2_tensor(loader, "attn_v", width, kv)
	layer.gate = inkling2_tensor(loader, "attn_gate", width, query)
	layer.output = inkling2_tensor(loader, "attn_output", query, width)
	layer.q_clip = inkling2_tensor(loader, "attn_q_clip", layer.dim, heads)
	layer.sink = inkling2_tensor(loader, "attn_sink_proj", width, heads)
	layer.rel = inkling2_tensor(loader, "attn_rel", width, cfg.relative*heads)
	layer.rel_bias = inkling2_tensor(loader, "attn_rel_bias", cfg.relative, layer.swa ? cfg.window : cfg.extent)
	layer.rel_clip = inkling2_tensor(loader, "attn_rel_clip", cfg.relative, heads)
	for role, channel in ([4]string{"attn_k_conv", "attn_v_conv", "attn_post_conv", "ffn_post_conv"}) {
		layer.conv[channel] = inkling2_tensor(loader, role, cfg.conv, channel < 2 ? kv : width)
	}
	if layer.swa {
		layer.norm[0] = inkling2_tensor(loader, "attn_norm", width)
		layer.norm[1], layer.norm[2] = layer.norm[0], layer.norm[0]
	} else {
		for role, branch in ([3]string{"attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"}) {
			layer.norm[branch] = inkling2_tensor(loader, role, width)
		}
		layer.conv_proj[0] = inkling2_tensor(loader, "attn_k_conv_proj", width, cfg.conv*layer.kv_heads)
		layer.conv_proj[1] = inkling2_tensor(loader, "attn_v_conv_proj", width, cfg.conv*layer.kv_heads)
	}
	if index > 0 {
		layer.attn_query = inkling2_tensor(loader, "attn_res_query", width, layer.swa ? 1 : 3)
	}
	layer.ffn_query = inkling2_tensor(loader, "ffn_res_query", width)
	layer.ffn_norm = inkling2_tensor(loader, "ffn_norm", width)
	layer.router = inkling2_tensor(loader, "ffn_gate_inp", width, cfg.experts)
	layer.bias = inkling2_tensor(loader, "exp_probs_b", cfg.experts, suffix = "bias")
	layer.gate_up = inkling2_tensor(loader, "ffn_gate_up_exps", width, 2*layer.hidden, cfg.experts)
	layer.down = inkling2_tensor(loader, "ffn_down_exps", layer.hidden, width, cfg.experts)
	layer.gate_up_scale = inkling2_tensor(loader, "ffn_gate_up_exps", cfg.experts, suffix = "scale")
	layer.down_scale = inkling2_tensor(loader, "ffn_down_exps", cfg.experts, suffix = "scale")
	if index >= cfg.core_start && index < cfg.core_end {
		layer.msg_query = inkling2_tensor(loader, "loop_msg_query", width, 4)
		for name, branch in ([4]string{"q", "k", "v", "ffn"}) {
			ctrl := &layer.ctrl[branch]
			ctrl.down = inkling2_tensor(loader, fmt.tprintf("loop_%s_ctrl_down", name), 2*width, cfg.rank)
			ctrl.gain = inkling2_tensor(loader, fmt.tprintf("loop_%s_ctrl_gain", name), cfg.rank, width)
			ctrl.forget = inkling2_tensor(loader, fmt.tprintf("loop_%s_ctrl_forget", name), cfg.rank, width)
		}
	}
}
