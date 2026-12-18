package mmproj

import "core:mem"
import gguf "../gguf"
import cpu "../cpu"
import tensor "../tensor"

// Error is the closed set of failures from loading a projector, decoding an
// image or running an encoder.
Error :: enum {
	None,
	Open_Failed,
	Not_A_Projector,
	No_Vision_Encoder,
	Unsupported_Projector,
	Unsupported_Encoder,
	Bad_Metadata,
	Missing_Tensor,
	Bad_Tensor_Shape,
	Unsupported_Dtype,
	Read_Failed,
	Bad_Data_URI,
	Image_Too_Large,
	Bad_Audio,
	Image_Decode_Failed,
	Bad_Image,
	Out_Of_Memory,
}

// Modality is one encoder a projector file can carry.
Modality :: enum {
	Vision,
	Audio,
	Gen_Audio,
}

Modalities :: bit_set[Modality]

// Projector_Type is the projector family named in the `clip.*projector_type`
// metadata.
Projector_Type :: enum {
	Unknown,
	Qwen3VL_Merger,
	Inkling2V,
	LFM3VL,
	LFM3A,
}

// Defaults used when the matching `clip.vision.*` key is absent.
DEFAULT_MIN_PIXELS :: 65536
DEFAULT_MAX_PIXELS :: 16777216
DEFAULT_IMAGE_MEAN :: [3]f32{0.5, 0.5, 0.5}
DEFAULT_IMAGE_STD :: [3]f32{0.5, 0.5, 0.5}
DEFAULT_LAYER_NORM_EPS :: f32(1e-6)
DEFAULT_SPATIAL_MERGE :: 2
DEFAULT_ROPE_THETA :: f32(10000.0)
// INKLING2V_DEFAULT_MAX_TOKENS caps an `inkling2v` image at 32x32 merged
// tokens when the file has no `clip.vision.image_max_pixels`, as llama.cpp
// does.
INKLING2V_DEFAULT_MAX_TOKENS :: 1024
// LFM3VL_MAX_TOKENS caps an `lfm3vl` picture at 4096 merged tokens, as
// llama.cpp does whatever `clip.vision.image_max_pixels` says.
LFM3VL_MAX_TOKENS :: 4096
// LFM3VL_ROPE_THETA is the `lfm3vl` vision RoPE base (`vision_rope_theta`).
LFM3VL_ROPE_THETA :: f32(1e6)
// LFM3VL_PROJ_NORM_EPS is the projector input LayerNorm epsilon
// (`projector_layer_norm_eps`), separate from the encoder epsilon.
LFM3VL_PROJ_NORM_EPS :: f32(1e-6)

// Vision_Config is the parsed `clip.vision.*` metadata. `projector_name`
// borrows the file.
Vision_Config :: struct {
	projector_type:     Projector_Type,
	projector_name:     string,
	image_size:         int,
	patch_size:         int,
	n_embd:             int,
	n_ff:               int,
	projection_dim:     int,
	n_layer:            int,
	n_head:             int,
	// `clip.vision.attention.head_count_kv`, `n_head` when absent.
	n_head_kv:          int,
	spatial_merge_size: int,
	eps:                f32,
	image_mean:         [3]f32,
	image_std:          [3]f32,
	min_pixels:         int,
	max_pixels:         int,
	// `clip.vision.image_input_max_pixels`: `lfm3vl` downscales larger inputs
	// to this many pixels before `smart_resize`. 0 when absent.
	input_max_pixels:   int,
	use_gelu:           bool,
	use_silu:           bool,
	// Number of layers flagged in `clip.vision.is_deepstack_layers`.
	deepstack_layers:   int,
}

// Audio_Config is the parsed `clip.audio.*` metadata. `projector_name`
// borrows the file.
Audio_Config :: struct {
	projector_type: Projector_Type,
	projector_name: string,
	num_mel_bins:   int,
	n_embd:         int,
	n_ff:           int,
	projection_dim: int,
	n_layer:        int,
	n_head:         int,
	n_head_kv:      int,
	// Sliding attention window of the encoder (`clip.audio.window_size`),
	// counting the current position; 0 when absent.
	window_size:    int,
	stack_factor:   int,
	eps:            f32,
}

// Image_RGB is an 8-bit interleaved RGB image, `width*height*3` bytes, row
// major. It owns `pixels`; release it with `image_destroy`.
Image_RGB :: struct {
	width:     int,
	height:    int,
	pixels:    []u8,
	allocator: mem.Allocator,
}

// Encoded_Image is the projected embedding sequence of one image: `n_tokens`
// rows of `n_embd` floats in merged-grid row-major order. `grid_h` and
// `grid_w` count merged tokens (patch grid divided by the merge size) and
// `n_pos` is the number of positions the image spans in the language model:
// `max(grid_h, grid_w)` for Qwen3-VL's M-RoPE, `n_tokens` for `inkling2v`.
Encoded_Image :: struct {
	embeddings: []f32,
	n_tokens:   int,
	n_embd:     int,
	grid_h:     int,
	grid_w:     int,
	n_pos:      int,
	allocator:  mem.Allocator,
}

// Qwen3VL_Block is one pre-norm ViT block. Matrices borrow the GGUF mapping;
// the norm and bias vectors are owned f32 copies.
Qwen3VL_Block :: struct {
	ln1_w, ln1_b: []f32,
	ln2_w, ln2_b: []f32,
	qkv:          cpu.Mat_Weight,
	qkv_b:        []f32,
	attn_out:     cpu.Mat_Weight,
	attn_out_b:   []f32,
	ffn_up:       cpu.Mat_Weight,
	ffn_up_b:     []f32,
	ffn_down:     cpu.Mat_Weight,
	ffn_down_b:   []f32,
}

// Qwen3VL_Weights are the `qwen3vl_merger` encoder weights.
//
// `patch_w0`/`patch_w1` are the two temporal slices of the patch convolution
// viewed as `[n_embd, 3*patch*patch]` matrices; a still image feeds both, so
// their sum is the effective kernel. `pos_embd` is the learned
// `[pos_grid*pos_grid, n_embd]` table kept in its stored dtype.
Qwen3VL_Weights :: struct {
	patch_w0:     cpu.Mat_Weight,
	patch_w1:     cpu.Mat_Weight,
	has_patch_w1: bool,
	patch_b:      []f32,
	pos_embd:     cpu.Mat_Weight,
	pos_grid:     int,
	blocks:       []Qwen3VL_Block,
	post_ln_w:    []f32,
	post_ln_b:    []f32,
	mm0:          cpu.Mat_Weight,
	mm0_b:        []f32,
	mm2:          cpu.Mat_Weight,
	mm2_b:        []f32,
}

// Inkling2V_Block is one pre-norm ViT block with LayerScale. Matrices borrow
// the GGUF mapping; norm, scale and bias vectors are owned f32 copies. Biases
// and LayerScale vectors are optional (nil when absent).
Inkling2V_Block :: struct {
	ln1_w, ln1_b: []f32,
	ln2_w, ln2_b: []f32,
	ls1_w, ls2_w: []f32,
	attn_q:       cpu.Mat_Weight,
	attn_q_b:     []f32,
	attn_k:       cpu.Mat_Weight,
	attn_k_b:     []f32,
	attn_v:       cpu.Mat_Weight,
	attn_v_b:     []f32,
	attn_out:     cpu.Mat_Weight,
	attn_out_b:   []f32,
	ffn_up:       cpu.Mat_Weight,
	ffn_up_b:     []f32,
	ffn_down:     cpu.Mat_Weight,
	ffn_down_b:   []f32,
}

// Inkling2V_Weights are the `inkling2v` encoder weights: a CLS-token ViT with
// a learned `[pos_grid*pos_grid, n_embd]` position table (stored dtype),
// axial 2D RoPE and a 2x2 patch merge feeding a two-layer GELU projector.
Inkling2V_Weights :: struct {
	class_embd:     []f32,
	class_pos_embd: []f32,
	patch_embd_w:   cpu.Mat_Weight,
	patch_b:        []f32,
	pos_embd:       cpu.Mat_Weight,
	pos_grid:       int,
	pre_ln_w:       []f32,
	pre_ln_b:       []f32,
	blocks:         []Inkling2V_Block,
	mm1_w:          cpu.Mat_Weight,
	mm1_b:          []f32,
	mm2_w:          cpu.Mat_Weight,
	mm2_b:          []f32,
}

// LFM3VL_Block is one pre-norm `lfm3vl` block: a gated 2D depthwise conv
// mixer (`conv_in` set) or a GQA attention mixer, then a SwiGLU MLP. Matrices
// borrow the GGUF mapping; vectors are owned f32 copies. `conv_spatial` is the
// `[n_embd][3*3]` depthwise kernel (nil when the block has none) and `q_norm`/
// `k_norm` are optional per-head RMSNorm weights.
LFM3VL_Block :: struct {
	is_conv:      bool,
	ln1_w, ln2_w: []f32,
	conv_in:      cpu.Mat_Weight,
	conv_spatial: []f32,
	conv_out:     cpu.Mat_Weight,
	attn_q:       cpu.Mat_Weight,
	attn_k:       cpu.Mat_Weight,
	attn_v:       cpu.Mat_Weight,
	attn_out:     cpu.Mat_Weight,
	q_norm:       []f32,
	k_norm:       []f32,
	ffn_gate:     cpu.Mat_Weight,
	ffn_up:       cpu.Mat_Weight,
	ffn_down:     cpu.Mat_Weight,
}

// LFM3VL_Weights are the `lfm3vl` encoder weights: two temporal patch kernels
// (summed for a still image), an embedding RMSNorm, the blocks and a
// LayerNorm + 2x2 merge + GELU MLP projector.
LFM3VL_Weights :: struct {
	patch_w0:     cpu.Mat_Weight,
	patch_w1:     cpu.Mat_Weight,
	has_patch_w1: bool,
	embd_norm_w:  []f32,
	blocks:       []LFM3VL_Block,
	mm_norm_w:    []f32,
	mm_norm_b:    []f32,
	mm0:          cpu.Mat_Weight,
	mm0_b:        []f32,
	mm2:          cpu.Mat_Weight,
	mm2_b:        []f32,
}

// LFM3A_Block is one pre-norm encoder block of `lfm3a`: a ShortConv or a
// sliding-window GQA mixer, then a SwiGLU FFN. Matrices borrow the GGUF
// mapping; norms and the transposed ShortConv kernel are owned f32 copies.
LFM3A_Block :: struct {
	ln1, ln2:         []f32,
	is_conv:          bool,
	conv_pw1:         cpu.Mat_Weight,
	// conv_dw is tap-major `[l_cache][n_embd]` (see `cpu.shortconv_step`).
	conv_dw:          []f32,
	conv_pw2:         cpu.Mat_Weight,
	attn_q:           cpu.Mat_Weight,
	attn_k:           cpu.Mat_Weight,
	attn_v:           cpu.Mat_Weight,
	attn_out:         cpu.Mat_Weight,
	q_norm, k_norm:   []f32,
	ffn_gate:         cpu.Mat_Weight,
	ffn_up:           cpu.Mat_Weight,
	ffn_down:         cpu.Mat_Weight,
}

// LFM3A_Weights are the `lfm3a` audio encoder weights: an 8x conv
// downsampler (`a.conv1d.{0,2,3,5,6}`, all F32, kept in GGML layout), the
// causal LFM block stack and the LayerNorm/GELU projector.
LFM3A_Weights :: struct {
	conv_w:    [7][]f32,
	// Tap-major copies of the 3x3 kernels (`conv_w_t[tap*cout + co]`) for the
	// SIMD CPU downsampler; the GPU upload uses the stored GGML layout above.
	conv_w_t:  [7][]f32,
	conv_b:    [7][]f32,
	n_ch:      int,
	l_cache:   int,
	pre_out:   cpu.Mat_Weight,
	pre_out_b: []f32,
	blocks:    []LFM3A_Block,
	post_ln:   []f32,
	mm0_w:     []f32,
	mm0_b:     []f32,
	mm1:       cpu.Mat_Weight,
	mm1_b:     []f32,
	mm3:       cpu.Mat_Weight,
	mm3_b:     []f32,
}

// LFM3A_Codec_Block is one LiquidCodec decoder block: a ShortConv or a
// sliding-window gated GQA mixer with sandwich norms, then a SwiGLU FFN.
// Matrices borrow the GGUF mapping; norms, biases and the transposed 7-tap
// ShortConv kernel are owned f32 copies.
LFM3A_Codec_Block :: struct {
	ln1, attn_post_norm: []f32,
	ln2, ffn_post_norm:  []f32,
	is_conv:             bool,
	conv_pw1:            cpu.Mat_Weight,
	conv_dw:             []f32,
	conv_pw2:            cpu.Mat_Weight,
	attn_q:              cpu.Mat_Weight,
	attn_k:              cpu.Mat_Weight,
	attn_v:              cpu.Mat_Weight,
	attn_out:            cpu.Mat_Weight,
	attn_gate:           cpu.Mat_Weight,
	q_norm, k_norm:      []f32,
	ffn_gate:            cpu.Mat_Weight,
	ffn_up:              cpu.Mat_Weight,
	ffn_down:            cpu.Mat_Weight,
}

// LFM3A_Codec_Weights are the 100 LiquidCodec speech-decoder tensors of a
// `lfm3a_gen` mmproj: the shared FSQ level table, the 48->256->512 frame
// projection, eight LFM blocks and the 512->1282 polar-STFT output head.
LFM3A_Codec_Weights :: struct {
	fsq_codebook: []f32,
	quant_out:    cpu.Mat_Weight,
	quant_out_b:  []f32,
	in_proj:      cpu.Mat_Weight,
	in_proj_b:    []f32,
	blocks:       []LFM3A_Codec_Block,
	output_norm:  []f32,
	out_proj:     cpu.Mat_Weight,
	out_proj_b:   []f32,
}

// Encoded_Audio is the projected embedding sequence of one clip: `n_tokens`
// rows of `n_embd` floats, one per 80 ms. It owns `embeddings`; release it
// with `encoded_audio_destroy`.
Encoded_Audio :: struct {
	embeddings: []f32,
	n_tokens:   int,
	n_embd:     int,
	allocator:  mem.Allocator,
}

// Projector is an opened `mmproj` file: its parsed configs and the encoder
// weights for the projector family it carries.
//
// `pool` is optional; set it to spread the encoder over a thread pool the
// caller owns. A nil pool runs on the calling thread.
Projector :: struct {
	file:       ^gguf.File,
	modalities: Modalities,
	vision:     Vision_Config,
	audio:      Audio_Config,
	qwen3vl:    Qwen3VL_Weights,
	inkling2v:  Inkling2V_Weights,
	lfm3vl:     LFM3VL_Weights,
	lfm3a:      LFM3A_Weights,
	lfm3a_codec: LFM3A_Codec_Weights,
	pool:       ^tensor.Thread_Pool,
	allocator:  mem.Allocator,
}
