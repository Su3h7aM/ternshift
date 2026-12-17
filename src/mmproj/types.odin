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
	spatial_merge_size: int,
	eps:                f32,
	image_mean:         [3]f32,
	image_std:          [3]f32,
	min_pixels:         int,
	max_pixels:         int,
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
	pool:       ^tensor.Thread_Pool,
	allocator:  mem.Allocator,
}
