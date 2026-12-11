package vk

Gemm_Params :: struct #packed {
	rows:          u32,
	cols:          u32,
	tokens:        u32,
	row_id_base:   u32,
	output_offset: u32,
}

#assert(size_of(Gemm_Params) == 20)
