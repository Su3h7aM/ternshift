package vk

// Parity tests for the batched Wave64 PLE shader
// (shaders/qwen4_ple_batch.comp): T causal tokens through
// cpu.qwen4_ple_gate_values plus cpu.qwen4_ple_finish run sequentially
// token-by-token is the reference. The batch shader must reproduce it
// within 1e-5 max_rel_err, copy the pre-window history into the snapshot
// buffer bit-exactly when snapshot_enabled is set (MTP rollback image),
// and leave the final nine-column history at the post-batch state.

Qwen4_PLE_Batch_Params :: struct #packed {
	operation:         u32,
	streams:           u32,
	width:             u32,
	kernel_size:       u32,
	dilation:          u32,
	tokens:            u32,
	snapshot_enabled:  u32,
	eps:               f32,
}

#assert(size_of(Qwen4_PLE_Batch_Params) == 32)
