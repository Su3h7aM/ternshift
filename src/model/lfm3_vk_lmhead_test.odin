package model

// CPU-reference parity for the final RMSNorm and Q6_K LM head on the real
// (128000, 2048) head and a ragged (1027, 2048) shape.

@(private)
Lmhead_Rms_Params :: struct #packed {
	n:              u32,
	has_residual:   u32,
	write_residual: u32,
	eps:            f32,
}

#assert(size_of(Lmhead_Rms_Params) == 16)
