package mmproj

import "core:fmt"
import "core:mem"
import gguf "../gguf"
import cpu "../cpu"
import tensor "../tensor"
import tracy "../tracy"

// open loads an `mmproj*.gguf` file: its modality flags, vision and audio
// configs, and the encoder weights of a supported vision projector. Projector
// families without an encoder here still open, so they can be inspected;
// `encode_image` then reports `.Unsupported_Encoder`.
//
// The result owns the file; release it with `close`. On failure nothing is
// left allocated.
open :: proc(path: string, allocator := context.allocator) -> (p: Projector, err: Error) {
	file, gerr := gguf.open(path, .Auto, allocator)
	if gerr != .None {
		return {}, .Open_Failed
	}
	return open_file(file, allocator)
}

// chat_inputs reads from the header of a projector file what a chat can attach
// when a model runs with it. It loads no weights. A file that also has an
// LFM3-Audio encoder takes audio only, as in `serve`.
chat_inputs :: proc(path: string, allocator := context.allocator) -> (image, audio: bool, err: Error) {
	file, gerr := gguf.open(path, .Cold_Fd, allocator)
	if gerr != .None {
		return false, false, .Open_Failed
	}
	p := Projector{file = file, allocator = allocator}
	defer close(&p)
	parse_metadata(&p) or_return
	audio = .Audio in p.modalities && p.audio.projector_name == "lfm3a"
	return .Vision in p.modalities && !audio, audio, .None
}

// open_file takes ownership of an already opened GGUF file and parses it as a
// projector. On failure the file is closed.
open_file :: proc(file: ^gguf.File, allocator := context.allocator) -> (p: Projector, err: Error) {
	tracy.zone("load.mmproj")
	p.file = file
	p.allocator = allocator
	defer if err != .None {
		close(&p)
	}
	parse_metadata(&p) or_return
	if .Vision in p.modalities && p.vision.projector_type == .Qwen3VL_Merger {
		load_qwen3vl(&p) or_return
	}
	if .Vision in p.modalities && p.vision.projector_type == .Inkling2V {
		load_inkling2v(&p) or_return
	}
	if .Vision in p.modalities && p.vision.projector_type == .LFM3VL {
		load_lfm3vl(&p) or_return
	}
	// `lfm2a` (LFM2-Audio, a conformer) shares the type but not the encoder;
	// it opens for inspection only.
	if .Audio in p.modalities && p.audio.projector_name == "lfm3a" {
		load_lfm3a(&p) or_return
	}
	if .Gen_Audio in p.modalities {
		gen_name := meta_string(p.file, "clip.gen.audio.projector_type") or_return
		if gen_name == "" {
			gen_name = meta_string(p.file, "clip.projector_type") or_return
		}
		if gen_name == "lfm3a_gen" {
			load_lfm3a_codec(&p) or_return
		}
	}
	return p, .None
}

// close releases the file and every decoded vector. Closing a zero value is a
// no-op.
close :: proc(p: ^Projector) {
	if p == nil {
		return
	}
	qwen3vl_weights_destroy(&p.qwen3vl, p.allocator)
	inkling2v_weights_destroy(&p.inkling2v, p.allocator)
	lfm3vl_weights_destroy(&p.lfm3vl, p.allocator)
	lfm3a_weights_destroy(&p.lfm3a, p.allocator)
	lfm3a_codec_weights_destroy(&p.lfm3a_codec, p.allocator)
	if p.file != nil {
		gguf.close(p.file)
	}
	p^ = {}
}

// projector_type_from_name maps a `clip.*projector_type` string onto the
// projector families this package knows.
projector_type_from_name :: proc(name: string) -> Projector_Type {
	switch name {
	case "qwen3vl_merger":
		return .Qwen3VL_Merger
	case "inkling2v":
		return .Inkling2V
	case "lfm2", "lfm3", "lfm3vl":
		return .LFM3VL
	case "lfm2a", "lfm3a":
		return .LFM3A
	}
	return .Unknown
}

@(private)
meta_int :: proc(file: ^gguf.File, key: string, fallback: int) -> (int, Error) {
	if _, found := gguf.get_value(file, key); !found {
		return fallback, .None
	}
	value, ok := gguf.get_u64(file, key)
	if !ok || value > u64(max(i32)) {
		return 0, .Bad_Metadata
	}
	return int(value), .None
}

@(private)
meta_f32 :: proc(file: ^gguf.File, key: string, fallback: f32) -> (f32, Error) {
	if _, found := gguf.get_value(file, key); !found {
		return fallback, .None
	}
	value, ok := gguf.get_f32(file, key)
	if !ok {
		return 0, .Bad_Metadata
	}
	return value, .None
}

@(private)
meta_bool :: proc(file: ^gguf.File, key: string, fallback: bool) -> (bool, Error) {
	if _, found := gguf.get_value(file, key); !found {
		return fallback, .None
	}
	value, ok := gguf.get_bool(file, key)
	if !ok {
		return false, .Bad_Metadata
	}
	return value, .None
}

@(private)
meta_rgb :: proc(file: ^gguf.File, key: string, fallback: [3]f32) -> ([3]f32, Error) {
	if _, found := gguf.get_value(file, key); !found {
		return fallback, .None
	}
	values, ok := gguf.get_f32_array(file, key)
	if !ok || len(values) != 3 {
		return {}, .Bad_Metadata
	}
	return {values[0], values[1], values[2]}, .None
}

@(private)
meta_string :: proc(file: ^gguf.File, key: string) -> (string, Error) {
	if _, found := gguf.get_value(file, key); !found {
		return "", .None
	}
	value, ok := gguf.get_string(file, key)
	if !ok {
		return "", .Bad_Metadata
	}
	return value, .None
}

// parse_metadata fills the modality flags and the vision and audio configs.
@(private)
parse_metadata :: proc(p: ^Projector) -> Error {
	file := p.file
	shared_name := meta_string(file, "clip.projector_type") or_return
	vision_name := meta_string(file, "clip.vision.projector_type") or_return
	audio_name := meta_string(file, "clip.audio.projector_type") or_return
	if vision_name == "" {
		vision_name = shared_name
	}
	if audio_name == "" {
		audio_name = shared_name
	}

	_, has_vision_keys := gguf.get_value(file, "clip.vision.embedding_length")
	_, has_audio_keys := gguf.get_value(file, "clip.audio.embedding_length")
	has_vision := meta_bool(file, "clip.has_vision_encoder", has_vision_keys) or_return
	has_audio := meta_bool(file, "clip.has_audio_encoder", has_audio_keys) or_return
	has_gen_audio := meta_bool(file, "clip.has_gen_audio_encoder", false) or_return
	if has_vision {
		p.modalities += {.Vision}
	}
	if has_audio {
		p.modalities += {.Audio}
	}
	if has_gen_audio {
		p.modalities += {.Gen_Audio}
	}
	if p.modalities == {} || (shared_name == "" && vision_name == "" && audio_name == "") {
		return .Not_A_Projector
	}

	if has_vision {
		v := &p.vision
		v.projector_name = vision_name
		v.projector_type = projector_type_from_name(vision_name)
		v.image_size = meta_int(file, "clip.vision.image_size", 0) or_return
		v.patch_size = meta_int(file, "clip.vision.patch_size", 0) or_return
		v.n_embd = meta_int(file, "clip.vision.embedding_length", 0) or_return
		v.n_ff = meta_int(file, "clip.vision.feed_forward_length", 0) or_return
		v.projection_dim = meta_int(file, "clip.vision.projection_dim", 0) or_return
		v.n_layer = meta_int(file, "clip.vision.block_count", 0) or_return
		v.n_head = meta_int(file, "clip.vision.attention.head_count", 0) or_return
		v.n_head_kv = meta_int(file, "clip.vision.attention.head_count_kv", v.n_head) or_return
		v.spatial_merge_size = meta_int(file, "clip.vision.spatial_merge_size", DEFAULT_SPATIAL_MERGE) or_return
		// llama.cpp writes `layer_norm_epsilon`; older files used `layernorm_epsilon`.
		v.eps = meta_f32(file, "clip.vision.attention.layernorm_epsilon", DEFAULT_LAYER_NORM_EPS) or_return
		v.eps = meta_f32(file, "clip.vision.attention.layer_norm_epsilon", v.eps) or_return
		v.image_mean = meta_rgb(file, "clip.vision.image_mean", DEFAULT_IMAGE_MEAN) or_return
		v.image_std = meta_rgb(file, "clip.vision.image_std", DEFAULT_IMAGE_STD) or_return
		v.min_pixels = meta_int(file, "clip.vision.image_min_pixels", DEFAULT_MIN_PIXELS) or_return
		v.max_pixels = meta_int(file, "clip.vision.image_max_pixels", DEFAULT_MAX_PIXELS) or_return
		v.input_max_pixels = meta_int(file, "clip.vision.image_input_max_pixels", 0) or_return
		v.use_gelu = meta_bool(file, "clip.use_gelu", false) or_return
		v.use_silu = meta_bool(file, "clip.use_silu", false) or_return
		if flags, found := gguf.get_bool_array(file, "clip.vision.is_deepstack_layers"); found {
			for flag in flags {
				if flag {
					v.deepstack_layers += 1
				}
			}
		}
		for c in 0..<3 {
			if v.image_std[c] == 0 {
				return .Bad_Metadata
			}
		}
		if v.min_pixels <= 0 || v.max_pixels < v.min_pixels {
			return .Bad_Metadata
		}
	}
	if has_audio {
		a := &p.audio
		a.projector_name = audio_name
		a.projector_type = projector_type_from_name(audio_name)
		a.num_mel_bins = meta_int(file, "clip.audio.num_mel_bins", 0) or_return
		a.n_embd = meta_int(file, "clip.audio.embedding_length", 0) or_return
		a.n_ff = meta_int(file, "clip.audio.feed_forward_length", 0) or_return
		a.projection_dim = meta_int(file, "clip.audio.projection_dim", 0) or_return
		a.n_layer = meta_int(file, "clip.audio.block_count", 0) or_return
		a.n_head = meta_int(file, "clip.audio.attention.head_count", 0) or_return
		a.n_head_kv = meta_int(file, "clip.audio.attention.head_count_kv", a.n_head) or_return
		a.window_size = meta_int(file, "clip.audio.window_size", 0) or_return
		a.stack_factor = meta_int(file, "clip.audio.projector.stack_factor", 0) or_return
		// llama.cpp writes `layer_norm_epsilon` for audio and `layernorm_epsilon`
		// for vision; accept either.
		a.eps = meta_f32(file, "clip.audio.attention.layernorm_epsilon", DEFAULT_LAYER_NORM_EPS) or_return
		a.eps = meta_f32(file, "clip.audio.attention.layer_norm_epsilon", a.eps) or_return
	}
	return .None
}

// dtype_from_ggml maps a stored tensor type onto the dtypes the CPU kernels
// read. Integer tensors are not weights and report false.
dtype_from_ggml :: proc(kind: gguf.GGML_Type) -> (tensor.DType, bool) {
	#partial switch kind {
	case .F32: return .F32, true
	case .F16: return .F16, true
	case .BF16: return .BF16, true
	case .Q8_0: return .Q8_0, true
	case .Q4_0: return .Q4_0, true
	case .Q4_1: return .Q4_1, true
	case .Q5_0: return .Q5_0, true
	case .Q5_1: return .Q5_1, true
	case .Q8_1: return .Q8_1, true
	case .Q2_K: return .Q2_K, true
	case .Q3_K: return .Q3_K, true
	case .Q4_K: return .Q4_K, true
	case .Q5_K: return .Q5_K, true
	case .Q6_K: return .Q6_K, true
	case .Q8_K: return .Q8_K, true
	case .IQ4_XS: return .IQ4_XS, true
	case .IQ4_NL: return .IQ4_NL, true
	case .IQ2_XXS: return .IQ2_XXS, true
	case .IQ2_XS: return .IQ2_XS, true
	case .IQ2_S: return .IQ2_S, true
	case .IQ3_XXS: return .IQ3_XXS, true
	case .IQ3_S: return .IQ3_S, true
	case .IQ1_S: return .IQ1_S, true
	case .IQ1_M: return .IQ1_M, true
	case .TQ1_0: return .TQ1_0, true
	case .TQ2_0: return .TQ2_0, true
	case .MXFP4: return .MXFP4, true
	case .NVFP4: return .NVFP4, true
	case .Q1_0: return .Q1_0, true
	case .Q2_0: return .Q2_0, true
	case .F8_E4M3: return .F8_E4M3, true
	}
	return .F32, false
}

// tensor_payload resolves `name` to its stored bytes and dtype after checking
// that the element count is `rows*cols` and that the innermost dimensions
// multiply to `cols`, so a transposed tensor is rejected.
@(private)
tensor_payload :: proc(
	file: ^gguf.File,
	name: string,
	rows, cols: int,
) -> (data: []u8, dtype: tensor.DType, err: Error) {
	info, found := gguf.find_tensor(file, name)
	if !found {
		return nil, .F32, .Missing_Tensor
	}
	count, count_ok := gguf.tensor_element_count(info)
	if !count_ok || rows <= 0 || cols <= 0 || count != u64(rows)*u64(cols) {
		return nil, .F32, .Bad_Tensor_Shape
	}
	prefix := u64(1)
	split := false
	for dim in gguf.tensor_dims(info) {
		prefix *= dim
		if prefix == u64(cols) {
			split = true
			break
		}
		if prefix > u64(cols) {
			break
		}
	}
	if !split {
		return nil, .F32, .Bad_Tensor_Shape
	}
	ok: bool
	dtype, ok = dtype_from_ggml(info.type)
	if !ok || !cpu.weight_dtype_supported(dtype) {
		return nil, .F32, .Unsupported_Dtype
	}
	if cols % tensor.dtype_block_elements(dtype) != 0 {
		return nil, .F32, .Bad_Tensor_Shape
	}
	data, ok = gguf.tensor_bytes(file, info)
	if !ok {
		return nil, .F32, .Read_Failed
	}
	if len(data) != rows*tensor.dtype_byte_size(dtype, cols) {
		return nil, .F32, .Bad_Tensor_Shape
	}
	align := tensor.dtype_block_elements(dtype) == 1 ? tensor.dtype_block_bytes(dtype) : 1
	if uintptr(raw_data(data)) % uintptr(align) != 0 {
		return nil, .F32, .Bad_Tensor_Shape
	}
	return data, dtype, .None
}

// matrix_view borrows a `[rows, cols]` weight as stored.
@(private)
matrix_view :: proc(file: ^gguf.File, name: string, rows, cols: int) -> (cpu.Mat_Weight, Error) {
	data, dtype, err := tensor_payload(file, name, rows, cols)
	if err != .None {
		return {}, err
	}
	return cpu.Mat_Weight{data = data, dtype = dtype, rows = rows, cols = cols}, .None
}

// vector_f32 decodes an `n`-element vector into a new f32 slice. The decode is
// exact; no value changes.
@(private)
vector_f32 :: proc(file: ^gguf.File, name: string, n: int, allocator: mem.Allocator) -> ([]f32, Error) {
	data, dtype, err := tensor_payload(file, name, 1, n)
	if err != .None {
		return nil, err
	}
	out, alloc_err := make([]f32, n, allocator)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	cpu.embed_row(data, dtype, 0, n, out)
	return out, .None
}

@(private)
optional_vector_f32 :: proc(file: ^gguf.File, name: string, n: int, allocator: mem.Allocator) -> ([]f32, Error) {
	if _, found := gguf.find_tensor(file, name); !found {
		return nil, .None
	}
	return vector_f32(file, name, n, allocator)
}

// load_qwen3vl validates the `qwen3vl_merger` config and builds its weight
// views.
@(private)
load_qwen3vl :: proc(p: ^Projector) -> Error {
	file := p.file
	v := &p.vision
	a := p.allocator
	w := &p.qwen3vl
	if v.patch_size <= 0 || v.image_size <= 0 || v.image_size % v.patch_size != 0 ||
	   v.n_embd <= 0 || v.n_ff <= 0 || v.n_layer <= 0 || v.n_head <= 0 ||
	   v.n_embd % v.n_head != 0 || (v.n_embd / v.n_head) % 4 != 0 || v.spatial_merge_size <= 0 {
		return .Bad_Metadata
	}
	n := v.n_embd
	patch_cols := 3*v.patch_size*v.patch_size
	w.patch_w0 = matrix_view(file, "v.patch_embd.weight", n, patch_cols) or_return
	if _, found := gguf.find_tensor(file, "v.patch_embd.weight.1"); found {
		w.patch_w1 = matrix_view(file, "v.patch_embd.weight.1", n, patch_cols) or_return
		w.has_patch_w1 = true
	}
	w.patch_b = optional_vector_f32(file, "v.patch_embd.bias", n, a) or_return
	w.pos_grid = v.image_size / v.patch_size
	w.pos_embd = matrix_view(file, "v.position_embd.weight", w.pos_grid*w.pos_grid, n) or_return

	// Each block needs a dozen tensors, so a block count beyond the tensor
	// count is a corrupt header; reject it before sizing the allocation.
	if v.n_layer > len(file.tensors) {
		return .Bad_Metadata
	}
	blocks, alloc_err := make([]Qwen3VL_Block, v.n_layer, a)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	w.blocks = blocks
	for &b, i in w.blocks {
		name :: proc(buf: []u8, layer: int, suffix: string) -> string {
			return fmt.bprintf(buf, "v.blk.%d.%s", layer, suffix)
		}
		buf: [64]u8
		b.ln1_w = vector_f32(file, name(buf[:], i, "ln1.weight"), n, a) or_return
		b.ln1_b = vector_f32(file, name(buf[:], i, "ln1.bias"), n, a) or_return
		b.ln2_w = vector_f32(file, name(buf[:], i, "ln2.weight"), n, a) or_return
		b.ln2_b = vector_f32(file, name(buf[:], i, "ln2.bias"), n, a) or_return
		b.qkv = matrix_view(file, name(buf[:], i, "attn_qkv.weight"), 3*n, n) or_return
		b.qkv_b = vector_f32(file, name(buf[:], i, "attn_qkv.bias"), 3*n, a) or_return
		b.attn_out = matrix_view(file, name(buf[:], i, "attn_out.weight"), n, n) or_return
		b.attn_out_b = vector_f32(file, name(buf[:], i, "attn_out.bias"), n, a) or_return
		b.ffn_up = matrix_view(file, name(buf[:], i, "ffn_up.weight"), v.n_ff, n) or_return
		b.ffn_up_b = vector_f32(file, name(buf[:], i, "ffn_up.bias"), v.n_ff, a) or_return
		b.ffn_down = matrix_view(file, name(buf[:], i, "ffn_down.weight"), n, v.n_ff) or_return
		b.ffn_down_b = vector_f32(file, name(buf[:], i, "ffn_down.bias"), n, a) or_return
	}
	w.post_ln_w = vector_f32(file, "v.post_ln.weight", n, a) or_return
	w.post_ln_b = vector_f32(file, "v.post_ln.bias", n, a) or_return

	merged := n*v.spatial_merge_size*v.spatial_merge_size
	mm0_info, mm0_found := gguf.find_tensor(file, "mm.0.weight")
	mm2_info, mm2_found := gguf.find_tensor(file, "mm.2.weight")
	if !mm0_found || !mm2_found {
		return .Missing_Tensor
	}
	if mm0_info.n_dims != 2 || mm2_info.n_dims != 2 {
		return .Bad_Tensor_Shape
	}
	hidden := int(mm0_info.dims[1])
	proj := int(mm2_info.dims[1])
	if v.projection_dim != 0 && proj != v.projection_dim {
		return .Bad_Tensor_Shape
	}
	w.mm0 = matrix_view(file, "mm.0.weight", hidden, merged) or_return
	w.mm0_b = vector_f32(file, "mm.0.bias", hidden, a) or_return
	w.mm2 = matrix_view(file, "mm.2.weight", proj, hidden) or_return
	w.mm2_b = vector_f32(file, "mm.2.bias", proj, a) or_return
	if v.projection_dim == 0 {
		v.projection_dim = proj
	}
	return .None
}

@(private)
qwen3vl_weights_destroy :: proc(w: ^Qwen3VL_Weights, allocator: mem.Allocator) {
	for &b in w.blocks {
		delete(b.ln1_w, allocator)
		delete(b.ln1_b, allocator)
		delete(b.ln2_w, allocator)
		delete(b.ln2_b, allocator)
		delete(b.qkv_b, allocator)
		delete(b.attn_out_b, allocator)
		delete(b.ffn_up_b, allocator)
		delete(b.ffn_down_b, allocator)
	}
	delete(w.blocks, allocator)
	delete(w.patch_b, allocator)
	delete(w.post_ln_w, allocator)
	delete(w.post_ln_b, allocator)
	delete(w.mm0_b, allocator)
	delete(w.mm2_b, allocator)
	w^ = {}
}

// load_inkling2v validates the `inkling2v` config and builds its weight
// views. Matrices stay as stored; vectors are decoded exactly to f32.
@(private)
load_inkling2v :: proc(p: ^Projector) -> Error {
	file := p.file
	v := &p.vision
	a := p.allocator
	w := &p.inkling2v
	if v.patch_size <= 0 || v.image_size <= 0 || v.image_size % v.patch_size != 0 ||
	   v.n_embd <= 0 || v.n_ff <= 0 || v.n_layer <= 0 || v.n_head <= 0 ||
	   v.n_embd % v.n_head != 0 || (v.n_embd / v.n_head) % 4 != 0 ||
	   v.spatial_merge_size <= 0 || v.patch_size > 4096 || v.spatial_merge_size > 64 {
		return .Bad_Metadata
	}
	// Match llama.cpp inkling2v: always cap default token budget at 1024 merged
	// tokens regardless of clip.vision.image_max_pixels metadata.
	align := v.patch_size*v.spatial_merge_size
	v.max_pixels = INKLING2V_DEFAULT_MAX_TOKENS*align*align
	v.min_pixels = min(v.min_pixels, v.max_pixels)
	n := v.n_embd
	w.class_embd = vector_f32(file, "v.class_embd", n, a) or_return
	w.class_pos_embd = vector_f32(file, "v.class_position_embd.weight", n, a) or_return
	w.patch_embd_w = matrix_view(file, "v.patch_embd.weight", n, 3*v.patch_size*v.patch_size) or_return
	w.patch_b = optional_vector_f32(file, "v.patch_embd.bias", n, a) or_return
	w.pos_grid = v.image_size / v.patch_size
	w.pos_embd = matrix_view(file, "v.position_embd.weight", w.pos_grid*w.pos_grid, n) or_return
	w.pre_ln_w = vector_f32(file, "v.pre_ln.weight", n, a) or_return
	w.pre_ln_b = vector_f32(file, "v.pre_ln.bias", n, a) or_return

	// Each block needs several tensors, so a block count beyond the tensor
	// count is a corrupt header; reject it before sizing the allocation.
	if v.n_layer > len(file.tensors) {
		return .Bad_Metadata
	}
	blocks, alloc_err := make([]Inkling2V_Block, v.n_layer, a)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	w.blocks = blocks
	for &b, i in w.blocks {
		name :: proc(buf: []u8, layer: int, suffix: string) -> string {
			return fmt.bprintf(buf, "v.blk.%d.%s", layer, suffix)
		}
		buf: [64]u8
		b.ln1_w = vector_f32(file, name(buf[:], i, "ln1.weight"), n, a) or_return
		b.ln1_b = vector_f32(file, name(buf[:], i, "ln1.bias"), n, a) or_return
		b.ln2_w = vector_f32(file, name(buf[:], i, "ln2.weight"), n, a) or_return
		b.ln2_b = vector_f32(file, name(buf[:], i, "ln2.bias"), n, a) or_return
		b.ls1_w = optional_vector_f32(file, name(buf[:], i, "ls1.weight"), n, a) or_return
		b.ls2_w = optional_vector_f32(file, name(buf[:], i, "ls2.weight"), n, a) or_return
		b.attn_q = matrix_view(file, name(buf[:], i, "attn_q.weight"), n, n) or_return
		b.attn_q_b = optional_vector_f32(file, name(buf[:], i, "attn_q.bias"), n, a) or_return
		b.attn_k = matrix_view(file, name(buf[:], i, "attn_k.weight"), n, n) or_return
		b.attn_k_b = optional_vector_f32(file, name(buf[:], i, "attn_k.bias"), n, a) or_return
		b.attn_v = matrix_view(file, name(buf[:], i, "attn_v.weight"), n, n) or_return
		b.attn_v_b = optional_vector_f32(file, name(buf[:], i, "attn_v.bias"), n, a) or_return
		b.attn_out = matrix_view(file, name(buf[:], i, "attn_out.weight"), n, n) or_return
		b.attn_out_b = optional_vector_f32(file, name(buf[:], i, "attn_out.bias"), n, a) or_return
		b.ffn_up = matrix_view(file, name(buf[:], i, "ffn_up.weight"), v.n_ff, n) or_return
		b.ffn_up_b = optional_vector_f32(file, name(buf[:], i, "ffn_up.bias"), v.n_ff, a) or_return
		b.ffn_down = matrix_view(file, name(buf[:], i, "ffn_down.weight"), n, v.n_ff) or_return
		b.ffn_down_b = optional_vector_f32(file, name(buf[:], i, "ffn_down.bias"), n, a) or_return
	}

	merged := n*v.spatial_merge_size*v.spatial_merge_size
	mm1_info, mm1_found := gguf.find_tensor(file, "mm.1.weight")
	mm2_info, mm2_found := gguf.find_tensor(file, "mm.2.weight")
	if !mm1_found || !mm2_found {
		return .Missing_Tensor
	}
	if mm1_info.n_dims != 2 || mm2_info.n_dims != 2 ||
	   mm1_info.dims[1] == 0 || mm1_info.dims[1] > u64(max(i32)) ||
	   mm2_info.dims[1] == 0 || mm2_info.dims[1] > u64(max(i32)) {
		return .Bad_Tensor_Shape
	}
	hidden := int(mm1_info.dims[1])
	proj := int(mm2_info.dims[1])
	if v.projection_dim != 0 && proj != v.projection_dim {
		return .Bad_Tensor_Shape
	}
	w.mm1_w = matrix_view(file, "mm.1.weight", hidden, merged) or_return
	w.mm1_b = optional_vector_f32(file, "mm.1.bias", hidden, a) or_return
	w.mm2_w = matrix_view(file, "mm.2.weight", proj, hidden) or_return
	w.mm2_b = optional_vector_f32(file, "mm.2.bias", proj, a) or_return
	if v.projection_dim == 0 {
		v.projection_dim = proj
	}
	return .None
}

@(private)
inkling2v_weights_destroy :: proc(w: ^Inkling2V_Weights, allocator: mem.Allocator) {
	for &b in w.blocks {
		delete(b.ln1_w, allocator)
		delete(b.ln1_b, allocator)
		delete(b.ln2_w, allocator)
		delete(b.ln2_b, allocator)
		delete(b.ls1_w, allocator)
		delete(b.ls2_w, allocator)
		delete(b.attn_q_b, allocator)
		delete(b.attn_k_b, allocator)
		delete(b.attn_v_b, allocator)
		delete(b.attn_out_b, allocator)
		delete(b.ffn_up_b, allocator)
		delete(b.ffn_down_b, allocator)
	}
	delete(w.blocks, allocator)
	delete(w.class_embd, allocator)
	delete(w.class_pos_embd, allocator)
	delete(w.patch_b, allocator)
	delete(w.pre_ln_w, allocator)
	delete(w.pre_ln_b, allocator)
	delete(w.mm1_b, allocator)
	delete(w.mm2_b, allocator)
	w^ = {}
}

// load_lfm3vl validates the `lfm3vl` config and builds its weight views. A
// block is a conv block when it has `conv2d_in_proj`, otherwise an attention
// block; both end in a SwiGLU MLP. The token budget is capped at
// LFM3VL_MAX_TOKENS merged tokens.
@(private)
load_lfm3vl :: proc(p: ^Projector) -> Error {
	file := p.file
	v := &p.vision
	a := p.allocator
	w := &p.lfm3vl
	if v.patch_size <= 0 || v.patch_size > 4096 || v.n_embd <= 0 || v.n_ff <= 0 ||
	   v.n_layer <= 0 || v.n_head <= 0 || v.n_head_kv <= 0 ||
	   v.n_embd % v.n_head != 0 || v.n_head % v.n_head_kv != 0 ||
	   (v.n_embd / v.n_head) % 4 != 0 || v.spatial_merge_size != 2 ||
	   v.input_max_pixels < 0 {
		return .Bad_Metadata
	}
	align := v.patch_size*v.spatial_merge_size
	v.max_pixels = min(v.max_pixels, LFM3VL_MAX_TOKENS*align*align)
	v.min_pixels = min(v.min_pixels, v.max_pixels)
	n := v.n_embd
	hd := n/v.n_head
	n_kv := v.n_head_kv*hd
	patch_cols := 3*v.patch_size*v.patch_size
	w.patch_w0 = matrix_view(file, "v.patch_embd.weight", n, patch_cols) or_return
	if _, found := gguf.find_tensor(file, "v.patch_embd.weight.1"); found {
		w.patch_w1 = matrix_view(file, "v.patch_embd.weight.1", n, patch_cols) or_return
		w.has_patch_w1 = true
	}
	w.embd_norm_w = vector_f32(file, "v.embedding_norm.weight", n, a) or_return

	if v.n_layer > len(file.tensors) {
		return .Bad_Metadata
	}
	blocks, alloc_err := make([]LFM3VL_Block, v.n_layer, a)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	w.blocks = blocks
	for &b, i in w.blocks {
		name :: proc(buf: []u8, layer: int, suffix: string) -> string {
			return fmt.bprintf(buf, "v.blk.%d.%s", layer, suffix)
		}
		buf: [64]u8
		b.ln1_w = vector_f32(file, name(buf[:], i, "ln1.weight"), n, a) or_return
		b.ln2_w = vector_f32(file, name(buf[:], i, "ln2.weight"), n, a) or_return
		if _, found := gguf.find_tensor(file, name(buf[:], i, "conv2d_in_proj.weight")); found {
			b.is_conv = true
			b.conv_in = matrix_view(file, name(buf[:], i, "conv2d_in_proj.weight"), 3*n, n) or_return
			b.conv_spatial = optional_vector_f32(file, name(buf[:], i, "conv2d_spatial.weight"), 9*n, a) or_return
			b.conv_out = matrix_view(file, name(buf[:], i, "conv2d_out_proj.weight"), n, n) or_return
		} else {
			b.attn_q = matrix_view(file, name(buf[:], i, "attn_q.weight"), n, n) or_return
			b.attn_k = matrix_view(file, name(buf[:], i, "attn_k.weight"), n_kv, n) or_return
			b.attn_v = matrix_view(file, name(buf[:], i, "attn_v.weight"), n_kv, n) or_return
			b.attn_out = matrix_view(file, name(buf[:], i, "attn_out.weight"), n, n) or_return
			b.q_norm = optional_vector_f32(file, name(buf[:], i, "attn_q_norm.weight"), hd, a) or_return
			b.k_norm = optional_vector_f32(file, name(buf[:], i, "attn_k_norm.weight"), hd, a) or_return
		}
		b.ffn_gate = matrix_view(file, name(buf[:], i, "ffn_gate.weight"), v.n_ff, n) or_return
		b.ffn_up = matrix_view(file, name(buf[:], i, "ffn_up.weight"), v.n_ff, n) or_return
		b.ffn_down = matrix_view(file, name(buf[:], i, "ffn_down.weight"), n, v.n_ff) or_return
	}
	w.mm_norm_w = vector_f32(file, "mm.input_norm.weight", n, a) or_return
	w.mm_norm_b = vector_f32(file, "mm.input_norm.bias", n, a) or_return

	merged := n*v.spatial_merge_size*v.spatial_merge_size
	mm0_info, mm0_found := gguf.find_tensor(file, "mm.0.weight")
	mm2_info, mm2_found := gguf.find_tensor(file, "mm.2.weight")
	if !mm0_found || !mm2_found {
		return .Missing_Tensor
	}
	if mm0_info.n_dims != 2 || mm2_info.n_dims != 2 ||
	   mm0_info.dims[1] == 0 || mm0_info.dims[1] > u64(max(i32)) ||
	   mm2_info.dims[1] == 0 || mm2_info.dims[1] > u64(max(i32)) {
		return .Bad_Tensor_Shape
	}
	hidden := int(mm0_info.dims[1])
	proj := int(mm2_info.dims[1])
	if v.projection_dim != 0 && proj != v.projection_dim {
		return .Bad_Tensor_Shape
	}
	w.mm0 = matrix_view(file, "mm.0.weight", hidden, merged) or_return
	w.mm0_b = optional_vector_f32(file, "mm.0.bias", hidden, a) or_return
	w.mm2 = matrix_view(file, "mm.2.weight", proj, hidden) or_return
	w.mm2_b = optional_vector_f32(file, "mm.2.bias", proj, a) or_return
	if v.projection_dim == 0 {
		v.projection_dim = proj
	}
	return .None
}

@(private)
lfm3vl_weights_destroy :: proc(w: ^LFM3VL_Weights, allocator: mem.Allocator) {
	for &b in w.blocks {
		delete(b.ln1_w, allocator)
		delete(b.ln2_w, allocator)
		delete(b.conv_spatial, allocator)
		delete(b.q_norm, allocator)
		delete(b.k_norm, allocator)
	}
	delete(w.blocks, allocator)
	delete(w.embd_norm_w, allocator)
	delete(w.mm_norm_w, allocator)
	delete(w.mm_norm_b, allocator)
	delete(w.mm0_b, allocator)
	delete(w.mm2_b, allocator)
	w^ = {}
}
