package vk

Gemm_Params :: struct #packed {
	rows:          u32,
	cols:          u32,
	tokens:        u32,
	row_id_base:   u32, // `gemm_merge` reads the split count here.
	output_offset: u32,
}

#assert(size_of(Gemm_Params) == 20)

GEMM_SMALL_MAX_TOKENS :: 32
GEMM_SMALL_MAX_SPLITS :: 4
// Workgroups a small-M dispatch aims for. Below it a wide GPU has idle SIMD
// units, or a single wave on each that exposes every load latency.
GEMM_SMALL_TARGET_GROUPS :: 72
GEMM_MERGE_VALUES :: 256

// gemm_small_plan sizes a dispatch of the small-M GEMM kernels (`gemm8_*`,
// `gemm16_*` and their fused gate+up forms, `row_tile` rows per workgroup).
//
// `split_room` is how many copies of the output (`tokens * rows` floats) the
// bound output range holds. When it is above 1 and the row tiles alone leave the
// device under-filled, `z` splits the columns between workgroups; the caller
// must then add the `z` copies with `gemm_merge.spv` after a barrier.
gemm_small_plan :: proc(rows, cols, tokens: int, fused: bool, split_room := 1) -> (x, y, z: u32) {
	row_tile := fused ? 32 : 64
	token_tile := tokens <= 8 ? 8 : 16
	x = u32((rows + row_tile - 1) / row_tile)
	y = u32((tokens + token_tile - 1) / token_tile)
	limit := min(split_room, GEMM_SMALL_MAX_SPLITS, cols / 512)
	z = u32(clamp((GEMM_SMALL_TARGET_GROUPS + int(x * y) - 1) / int(x * y), 1, max(limit, 1)))
	return
}

// Splits of a dense GEMM (`gemm_*`, `gemm64_*`): the columns of a dispatch with
// few workgroups are divided until it has GEMM_SMALL_TARGET_GROUPS, because its
// time is the latency of one workgroup and not the throughput of the device.
GEMM_MAX_SPLITS :: 8
GEMM_MIN_SPLIT_COLS :: 512

// gemm_splits is the `z` of a dense dispatch of `groups` (row tiles times token
// tiles) workgroups. `split_room` is how many copies of the output the bound range
// holds. Above 1, the caller must add the copies with `gemm_merge.spv` after a
// barrier.
gemm_splits :: proc(groups, cols, split_room: int) -> u32 {
	limit := min(GEMM_MAX_SPLITS, cols/GEMM_MIN_SPLIT_COLS, split_room)
	return u32(clamp(GEMM_SMALL_TARGET_GROUPS/max(groups, 1), 1, max(limit, 1)))
}

// gemm_split_tokens is how many token rows of output a buffer must hold so that
// `gemm_splits` has room at each token count up to `max_tokens`.
gemm_split_tokens :: proc(rows, max_tokens: int) -> int {
	if max_tokens <= GEMM_SMALL_MAX_TOKENS {
		return max_tokens
	}
	row_tiles := max((rows + 127) / 128, 1)
	return max(max_tokens, min(GEMM_MAX_SPLITS*max_tokens, GEMM_SMALL_TARGET_GROUPS*64/row_tiles))
}
