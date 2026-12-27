package vk

Qwen4_HC_Fused_Params :: struct #packed {
	mode:     u32,
	streams:  u32,
	width:    u32,
	low_rank: u32,
	eps:      f32,
}

#assert(size_of(Qwen4_HC_Fused_Params) == 20)
