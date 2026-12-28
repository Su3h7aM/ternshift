package model

import "core:fmt"
import "core:slice"
import "core:strconv"
import "core:strings"
import "../gguf"
import tracy "../tracy"

DFLASH_BLOCK :: 8

DFlash_Layer :: struct {
	swa: bool,
	mix, ctx_norm, ctx_key, ctx_value, ctx_key_norm: Tensor_View,
	norm, query, key, value, query_norm, key_norm, output: Tensor_View,
	ffn_norm, gate, up, down: Tensor_View,
}

DFlash_Weights :: struct {
	width, vocab, hidden, heads, kv_heads, dim, rank, window, context_length: int,
	epsilon, base, cap: f32,
	target_layers: []i32,
	layers: []DFlash_Layer,
	embedding, output, embedding_norm, output_norm, masks: Tensor_View,
	mix, ctx_norm, w1, w2, bias, joint, joint_bias: Tensor_View,
}

dflash_weights_destroy :: proc(weights: ^DFlash_Weights) {
	delete(weights.layers)
	weights^ = {}
}

dflash_weights_load :: proc(file: ^gguf.File, target: ^Inkling2_Weights, target_tokens: []string) -> (weights: DFlash_Weights, failure: string) {
	tracy.zone("load.dflash_weights")
	arch, _ := gguf.get_string(file, "general.architecture")
	markov, _ := gguf.get_bool(file, "dflash.has_markov_context")
	anchor, found := gguf.get_bool(file, "dflash.sample_from_anchor")
	if arch != "dflash" || !markov || !found || anchor {
		return {}, "expected an Inkling2 DFlash draft with Markov context and a bonus anchor"
	}
	loader := Inkling2_Loader{file = file, arch = arch}
	count := inkling2_dim(&loader, "block_count")
	block := inkling2_dim(&loader, "block_size")
	width := inkling2_dim(&loader, "embedding_length")
	heads := inkling2_dim(&loader, "attention.head_count")
	kv_heads := inkling2_dim(&loader, "attention.head_count_kv")
	dim := inkling2_dim(&loader, "attention.key_length")
	value_dim := inkling2_dim(&loader, "attention.value_length")
	rot := inkling2_dim(&loader, "rope.dimension_count")
	hidden := inkling2_dim(&loader, "feed_forward_length")
	pattern, _ := gguf.get_bool_array(file, "dflash.attention.sliding_window_pattern")
	taps, _ := gguf.get_i32_array(file, "dflash.target_layers")
	tokens, _ := gguf.get_string_array(file, "tokenizer.ggml.tokens")
	vocab := len(tokens)
	weights = {
		width = width, vocab = vocab, hidden = hidden, heads = heads, kv_heads = kv_heads, dim = dim,
		window = inkling2_dim(&loader, "attention.sliding_window"),
		context_length = inkling2_dim(&loader, "context_length"),
		epsilon = inkling2_float(&loader, "attention.layer_norm_rms_epsilon"),
		base = inkling2_float(&loader, "rope.freq_base"),
		cap = inkling2_float(&loader, "final_logit_softcapping", 0),
		target_layers = taps, embedding = target.embedding, output = target.output,
	}
	if loader.failure != "" {
		return {}, loader.failure
	}
	if failure = dflash_unsupported(file, count); failure != "" {
		return {}, failure
	}
	cfg := &target.cfg
	visits := len(target.layers)+(cfg.passes-1)*(cfg.core_end-cfg.core_start)
	if width != cfg.width || vocab != cfg.n_vocab_unpadded || vocab == 0 || !slice.equal(tokens, target_tokens) ||
	   len(taps) == 0 || len(taps) > visits+1 ||
	   target.embedding.cols != width || target.output.cols != width || target.embedding.rows < vocab || target.output.rows < vocab {
		return {}, "incompatible DFlash width, vocabulary or target layers"
	}
	for visit in taps {
		if visit < 0 || int(visit) > visits {
			return {}, "DFlash target layer outside Inkling2 visits"
		}
	}
	if block != DFLASH_BLOCK || count < 1 || count > 512 || len(pattern) != count || weights.window < 1 ||
	   heads < 1 || kv_heads < 1 || heads%kv_heads != 0 || dim < 2 || dim%2 != 0 || value_dim != dim ||
	   rot != dim || hidden == 0 || heads > int(max(i32))/dim || weights.context_length < block {
		return {}, "invalid DFlash block or attention dimensions"
	}
	info, present := gguf.find_tensor(file, "markov_w1.weight")
	if !present || info.n_dims != 2 || info.dims[0] == 0 || info.dims[0] > u64(max(u32)) {
		return {}, "invalid DFlash Markov rank"
	}
	rank := int(info.dims[0])
	weights.rank = rank
	weights.embedding_norm = inkling2_tensor(&loader, "token_embd_norm", width)
	weights.output_norm = inkling2_tensor(&loader, "output_norm", width)
	weights.masks = inkling2_tensor(&loader, "mask_embd", width, block-1)
	weights.mix = inkling2_tensor(&loader, "markov_ctx_mix", len(taps))
	weights.ctx_norm = inkling2_tensor(&loader, "markov_ctx_norm", width)
	weights.w1 = inkling2_tensor(&loader, "markov_w1", rank, vocab)
	weights.w2 = inkling2_tensor(&loader, "markov_w2", rank, vocab)
	weights.bias = inkling2_tensor(&loader, "markov_w2", vocab, suffix = "bias")
	weights.joint = inkling2_tensor(&loader, "joint_proj", 2*(rank+width), 3*rank)
	weights.joint_bias = inkling2_tensor(&loader, "joint_proj", 3*rank, suffix = "bias")
	if loader.failure != "" {
		return {}, loader.failure
	}
	if weights.joint_bias.rows == 0 {
		return {}, "missing joint_proj.bias"
	}
	layers, err := make([]DFlash_Layer, count)
	if err != nil {
		return {}, "cannot allocate DFlash layers"
	}
	weights.layers = layers
	query, kv := heads*dim, kv_heads*dim
	for &layer, index in layers {
		loader.prefix = fmt.tprintf("blk.%d.", index)
		layer.swa = pattern[index]
		layer.mix = inkling2_tensor(&loader, "ctx_mix", len(taps))
		layer.ctx_norm = inkling2_tensor(&loader, "ctx_norm", width)
		layer.ctx_key = inkling2_tensor(&loader, "attn_k_ctx", width, kv)
		layer.ctx_value = inkling2_tensor(&loader, "attn_v_ctx", width, kv)
		layer.ctx_key_norm = inkling2_tensor(&loader, "attn_k_ctx_norm", dim)
		layer.norm = inkling2_tensor(&loader, "attn_norm", width)
		layer.query = inkling2_tensor(&loader, "attn_q", width, query)
		layer.key = inkling2_tensor(&loader, "attn_k", width, kv)
		layer.value = inkling2_tensor(&loader, "attn_v", width, kv)
		layer.query_norm = inkling2_tensor(&loader, "attn_q_norm", dim)
		layer.key_norm = inkling2_tensor(&loader, "attn_k_norm", dim)
		layer.output = inkling2_tensor(&loader, "attn_output", query, width)
		layer.ffn_norm = inkling2_tensor(&loader, "ffn_norm", width)
		layer.gate = inkling2_tensor(&loader, "ffn_gate", width, hidden)
		layer.up = inkling2_tensor(&loader, "ffn_up", width, hidden)
		layer.down = inkling2_tensor(&loader, "ffn_down", hidden, width)
		if loader.failure != "" {
			delete(layers)
			return {}, loader.failure
		}
	}
	return weights, ""
}

// DFLASH_TENSORS lists every top-level tensor the CPU DFlash draft reads.
@(private)
DFLASH_TENSORS :: [?]string{
	"token_embd_norm.weight", "output_norm.weight", "mask_embd.weight", "markov_ctx_mix.weight",
	"markov_ctx_norm.weight", "markov_w1.weight", "markov_w2.weight", "markov_w2.bias",
	"joint_proj.weight", "joint_proj.bias",
}

// DFLASH_LAYER_TENSORS lists every `blk.N.` tensor the CPU DFlash draft reads.
@(private)
DFLASH_LAYER_TENSORS :: [?]string{
	"ctx_mix.weight", "ctx_norm.weight", "attn_k_ctx.weight", "attn_v_ctx.weight", "attn_k_ctx_norm.weight",
	"attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight",
	"attn_k_norm.weight", "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
	"ffn_down.weight",
}

// dflash_unsupported fails closed on a draft that asks for something the CPU
// DFlash path does not compute: scaled embeddings or attention, another
// activation, sectioned or scaled RoPE, a confidence head, or any tensor
// outside the known set (its own embedding or LM head, d2t, fc, biases,
// attention gates, post norms, output scales, sinks, rope_freqs, conf_proj).
// It returns "" when the file only holds what the loader reads.
@(private)
dflash_unsupported :: proc(file: ^gguf.File, count: int) -> string {
	for key in ([]string{"embedding_scale", "attention.scale", "attention.value_scale", "rope.dimension_sections"}) {
		if _, found := gguf.get_kv(file, fmt.tprintf("dflash.%s", key)); found {
			return fmt.tprintf("unsupported DFlash key dflash.%s", key)
		}
	}
	if _, found := gguf.get_kv(file, "dflash.hidden_act"); found {
		if act, ok := gguf.get_string(file, "dflash.hidden_act"); !ok || act != "silu" {
			return "unsupported DFlash key dflash.hidden_act (expected silu)"
		}
	}
	if _, found := gguf.get_kv(file, "dflash.has_confidence_head"); found {
		if head, ok := gguf.get_bool(file, "dflash.has_confidence_head"); !ok || head {
			return "unsupported DFlash confidence head"
		}
	}
	for kv in file.kvs {
		if !strings.has_prefix(kv.key, "dflash.rope.scaling.") {
			continue
		}
		if kv.key == "dflash.rope.scaling.type" {
			if kind, ok := gguf.get_string(file, kv.key); ok && kind == "none" {
				continue
			}
		} else if kv.key == "dflash.rope.scaling.factor" {
			if factor, ok := gguf.get_f32(file, kv.key); ok && factor == 1 {
				continue
			}
		}
		return fmt.tprintf("unsupported DFlash key %s", kv.key)
	}
	top := DFLASH_TENSORS
	per_layer := DFLASH_LAYER_TENSORS
	tensors: for tensor in file.tensors {
		name := tensor.name
		if slice.contains(top[:], name) {
			continue
		}
		if strings.has_prefix(name, "blk.") {
			rest := name[len("blk."):]
			dot := strings.index_byte(rest, '.')
			if index, ok := strconv.parse_int(rest[:max(dot, 0)], 10); dot > 0 && ok && index >= 0 && index < count &&
			   slice.contains(per_layer[:], rest[dot+1:]) {
				continue tensors
			}
		}
		return fmt.tprintf("unsupported DFlash tensor %s", name)
	}
	return ""
}
