package model

// Push-constant layouts shared by the LFM3-VL vision encoder and the
// LFM3-Audio encoder. Both dispatch the same `conv2d`, `elementwise`,
// `layernorm` and activation Bento kernels.

Conv2d_Vk_Params :: struct #packed {
	in_h:             u32,
	in_w:             u32,
	cin:              u32,
	cout:             u32,
	groups:           u32,
	kh:               u32,
	kw:               u32,
	stride_h:         u32,
	stride_w:         u32,
	pad_top:          u32,
	pad_left:         u32,
	out_h:            u32,
	out_w:            u32,
	has_prev:         u32,
	has_bias:         u32,
	weight_col_major: u32,
}

Elementwise_Vk_Params :: struct #packed {
	count:      u32,
	width:      u32,
	op:         u32,
	a_stride:   u32,
	b_stride:   u32,
	out_stride: u32,
	a_offset:   u32,
	b_offset:   u32,
	out_offset: u32,
}

Elementwise_Op :: enum u32 {
	Add,
	Mul,
	SwiGLU,
	GeluErf,
	GeluTanh,
	Silu,
	AddSilu,
	AddGeluErf,
}

Layernorm_Vk_Params :: struct #packed {
	n:        u32,
	has_bias: u32,
	eps:      f32,
}

#assert(size_of(Conv2d_Vk_Params) == 64)
#assert(size_of(Elementwise_Vk_Params) == 36)
#assert(size_of(Layernorm_Vk_Params) == 12)
