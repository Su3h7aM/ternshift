package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:strings"
import "../gguf"
import "../quant"
import "../tensor"

// Routed-expert LoRA follows llama.cpp's `build_lora_mm_id` contract. For a
// base expert tensor with GGUF dims `[cols, rows_per_expert, experts]`, the
// adapter stores rank-3 A `[cols, rank, experts]` and B
// `[rank, rows_per_expert, experts]`. GGML's fastest dimension comes first, so
// expert `e` owns a contiguous A slice and a contiguous B slice.
//
// CPU consumers add the delta of one selected expert to that expert's
// projection output, then multiply by the router weight during the final
// combine. This matches vLLM's `FusedMoE` LoRA ordering (w13 before the
// activation, w2 before the routed sum) and llama.cpp's `build_lora_mm_id`
// contract, where the same selected expert ids drive the base and both LoRA
// multiplies.
//
// GGUF adapters carry one global alpha and no `lora_B_layout` metadata. Packed
// PEFT/Unsloth rank-2 layouts such as `[rank*experts, cols]` and
// `[rows, rank*experts]` cannot distinguish block-wise from rank-major/
// interleaved B columns at load time, so they are rejected instead of
// scrambling experts. Converters must unpack those layouts into the canonical
// rank-3 per-expert tensors first.

// LoRA_Expert_Slice is one expert's borrowed view into a routed-expert adapter
// tensor. `a_raw` and `b_raw` point into the adapter mapping; `a` and `b`
// borrow the decoded F32 operands owned by the enclosing pair. Both stay valid
// until the owning adapter is destroyed.
LoRA_Expert_Slice :: struct {
	expert:  int,
	rank:    int,
	cols:    int,
	rows:    int,
	scale:   f32,
	a_dtype: tensor.DType,
	b_dtype: tensor.DType,
	a_raw:   []u8,
	b_raw:   []u8,
	a:       []f32,
	b:       []f32,
}

// LoRA_Expert_Pair is one validated rank-3 routed-expert adapter pair. The raw
// operands borrow the adapter mapping and the decoded F32 operands are owned
// by the pair; no base weight is copied or rewritten.
LoRA_Expert_Pair :: struct {
	name:           string,
	experts:        int,
	rank:           int,
	cols:           int,
	rows:           int,
	scale:          f32,
	a_dtype:        tensor.DType,
	b_dtype:        tensor.DType,
	a_expert_bytes: int,
	b_expert_bytes: int,
	a_raw:          []u8,
	b_raw:          []u8,
	a_values:       []f32,
	b_values:       []f32,
	expert_slices:  []LoRA_Expert_Slice,
}

// lora_qwen4_routed_expert_target recognizes the canonical Qwen4 routed-expert
// base names. Layer canonicality is checked when the pair is resolved so names
// such as `blk.00.ffn_gate_exps.weight` fail with a precise diagnostic.
@(private)
lora_qwen4_routed_expert_target :: proc(architecture, name: string) -> (suffix: string, layer: int, ok: bool) {
	if !strings.has_prefix(architecture, QWEN4_ARCHITECTURE_PREFIX) {
		return "", 0, false
	}
	layer_index, suffix_at, has_layer := lora_layer_parts(name)
	if !has_layer {
		return "", 0, false
	}
	suffix = name[suffix_at:]
	switch suffix {
	case "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight":
		return suffix, layer_index, true
	}
	return "", 0, false
}

@(private)
lora_validate_qwen4_expert_base_metadata :: proc(
	base: ^gguf.File,
	architecture, name, suffix: string,
	cols, rows, experts: int,
	allocator: mem.Allocator,
) -> string {
	key_buf: [QWEN4_TENSOR_NAME_BYTES]u8

	embedding_key := fmt.bprintf(key_buf[:], "%s.embedding_length", architecture)
	if value, found := gguf.get_u64(base, embedding_key); found {
		expected := cols if suffix != "ffn_down_exps.weight" else rows
		if value == 0 || value > u64(max(int)) || int(value) != expected {
			return fmt.aprintf(
				"LoRA routed expert target %q has embedding dimension %d, but %s=%d",
				name, expected, embedding_key, value, allocator = allocator,
			)
		}
	}

	feed_forward_key := fmt.bprintf(key_buf[:], "%s.expert_feed_forward_length", architecture)
	if value, found := gguf.get_u64(base, feed_forward_key); found {
		expected := rows if suffix != "ffn_down_exps.weight" else cols
		if value == 0 || value > u64(max(int)) || int(value) != expected {
			return fmt.aprintf(
				"LoRA routed expert target %q has expert feed-forward dimension %d, but %s=%d",
				name, expected, feed_forward_key, value, allocator = allocator,
			)
		}
	}

	expert_count_key := fmt.bprintf(key_buf[:], "%s.expert_count", architecture)
	if value, found := gguf.get_u64(base, expert_count_key); found {
		if value == 0 || value > u64(max(int)) || int(value) != experts {
			return fmt.aprintf(
				"LoRA routed expert target %q expert count mismatch: base tensor has %d, %s reports %d",
				name, experts, expert_count_key, value, allocator = allocator,
			)
		}
	}
	return ""
}

@(private)
lora_resolve_qwen4_expert_base :: proc(
	base: ^gguf.File,
	architecture, name, suffix: string,
	layer: int,
	allocator: mem.Allocator,
) -> (
	cols, rows, experts: int,
	failure: string,
) {
	canonical_buf: [QWEN4_TENSOR_NAME_BYTES]u8
	canonical := fmt.bprintf(canonical_buf[:], "blk.%d.%s", layer, suffix)
	if canonical != name {
		return 0, 0, 0, fmt.aprintf(
			"LoRA routed expert target %q is not canonical; expected %q",
			name, canonical, allocator = allocator,
		)
	}
	info, found := gguf.find_tensor(base, name)
	if !found {
		return 0, 0, 0, fmt.aprintf("LoRA tensor %q does not exist in the base model", name, allocator = allocator)
	}
	dims := gguf.tensor_dims(info)
	if len(dims) != 3 {
		return 0, 0, 0, fmt.aprintf(
			"LoRA routed expert target %q base tensor has rank %d, expected canonical rank-3 [cols, rows_per_expert, experts]",
			name, len(dims), allocator = allocator,
		)
	}
	c, c_ok := lora_dim_to_int(dims[0])
	r, r_ok := lora_dim_to_int(dims[1])
	e, e_ok := lora_dim_to_int(dims[2])
	if !c_ok || !r_ok || !e_ok {
		return 0, 0, 0, fmt.aprintf(
			"LoRA routed expert target %q has invalid base dimensions %v", name, dims, allocator = allocator,
		)
	}
	per_expert, per_expert_ok := lora_mul_ok(r, c)
	if !per_expert_ok {
		return 0, 0, 0, fmt.aprintf("LoRA routed expert target %q base dimensions overflow", name, allocator = allocator)
	}
	if _, total_ok := lora_mul_ok(per_expert, e); !total_ok {
		return 0, 0, 0, fmt.aprintf(
			"LoRA routed expert target %q base tensor overflows its element count", name, allocator = allocator,
		)
	}
	if metadata_failure := lora_validate_qwen4_expert_base_metadata(
		base, architecture, name, suffix, c, r, e, allocator,
	); metadata_failure != "" {
		return 0, 0, 0, metadata_failure
	}
	return c, r, e, ""
}

// lora_build_qwen4_expert_pair validates and indexes one canonical rank-3
// routed-expert A/B pair. The operands stay as borrowed slices of the adapter
// mapping; no base tensor is touched.
@(private)
lora_build_qwen4_expert_pair :: proc(
	adapter_file, base: ^gguf.File,
	architecture, name, suffix: string,
	layer: int,
	entry: LoRA_Build,
	alpha: f32,
	allocator: mem.Allocator,
) -> (
	pair: LoRA_Expert_Pair,
	failure: string,
) {
	cols, rows, experts, base_failure := lora_resolve_qwen4_expert_base(
		base, architecture, name, suffix, layer, allocator,
	)
	if base_failure != "" {
		return {}, base_failure
	}

	a_dims := gguf.tensor_dims(entry.a)
	b_dims := gguf.tensor_dims(entry.b)
	if len(a_dims) != 3 || len(b_dims) != 3 {
		return {}, fmt.aprintf(
			"LoRA routed expert %q has unsupported layout: expected rank-3 per-expert A=[cols=%d, rank, experts=%d] and B=[rank, rows=%d, experts=%d], got A=%v B=%v; packed rank-2 PEFT/Unsloth layouts cannot be mapped because GGUF adapters carry no lora_B_layout metadata",
			name, cols, experts, rows, experts, a_dims, b_dims, allocator = allocator,
		)
	}

	a_cols, a_cols_ok := lora_dim_to_int(a_dims[0])
	a_rank, a_rank_ok := lora_dim_to_int(a_dims[1])
	a_experts, a_experts_ok := lora_dim_to_int(a_dims[2])
	b_rank, b_rank_ok := lora_dim_to_int(b_dims[0])
	b_rows, b_rows_ok := lora_dim_to_int(b_dims[1])
	b_experts, b_experts_ok := lora_dim_to_int(b_dims[2])
	if !a_cols_ok || !a_rank_ok || !a_experts_ok ||
	   !b_rank_ok || !b_rows_ok || !b_experts_ok {
		return {}, fmt.aprintf(
			"LoRA routed expert %q has invalid tensor dimensions A=%v B=%v",
			name, a_dims, b_dims, allocator = allocator,
		)
	}
	canonical_shape := a_cols == cols && a_rank == b_rank && b_rows == rows &&
		a_experts == experts && b_experts == experts
	if !canonical_shape {
		// An expert-major tensor ([experts, cols, rank] / [experts, rows, rank])
		// is the common wrong orientation from writing PyTorch dimensions
		// without the GGML reversal. Diagnose it before generic errors.
		if a_cols == experts && b_rank == experts &&
		   a_rank == cols && b_rows == rows && a_experts == b_experts {
			return {}, fmt.aprintf(
				"LoRA routed expert %q has unknown expert-major layout A=%v B=%v; canonical GGUF layout indexes experts last: A=[cols=%d, rank, experts=%d], B=[rank, rows=%d, experts=%d]",
				name, a_dims, b_dims, cols, experts, rows, experts, allocator = allocator,
			)
		}
	}
	if a_experts != experts || b_experts != experts {
		return {}, fmt.aprintf(
			"LoRA routed expert %q expert count mismatch: base has %d, A has %d, B has %d",
			name, experts, a_experts, b_experts, allocator = allocator,
		)
	}
	if a_cols != cols || a_rank != b_rank || b_rows != rows {
		return {}, fmt.aprintf(
			"LoRA routed expert %q has incompatible shape/layout: base has cols=%d rows=%d experts=%d, A=%v B=%v; expected A=[%d, rank, %d] and B=[rank, %d, %d]",
			name, cols, rows, experts, a_dims, b_dims, cols, experts, rows, experts, allocator = allocator,
		)
	}

	rank := a_rank
	pair_scale := alpha / f32(rank)
	if !lora_scale_is_valid(pair_scale) {
		return {}, fmt.aprintf("LoRA routed expert %q has a non-finite scale", name, allocator = allocator)
	}
	a_expert_elements, a_elements_ok := lora_mul_ok(rank, cols)
	b_expert_elements, b_elements_ok := lora_mul_ok(rows, rank)
	if !a_elements_ok || !b_elements_ok {
		return {}, fmt.aprintf("LoRA routed expert %q overflows its element count", name, allocator = allocator)
	}
	a_total_elements, a_total_ok := lora_mul_ok(a_expert_elements, experts)
	b_total_elements, b_total_ok := lora_mul_ok(b_expert_elements, experts)
	if !a_total_ok || !b_total_ok {
		return {}, fmt.aprintf("LoRA routed expert %q overflows its element count", name, allocator = allocator)
	}

	a_valid, a_failure := lora_validate_tensor_bytes(adapter_file, entry.a, allocator)
	if a_failure != "" {
		formatted := fmt.aprintf("LoRA tensor %q: %s", entry.a.name, a_failure, allocator = allocator)
		delete(a_failure, allocator)
		return {}, formatted
	}
	b_valid, b_failure := lora_validate_tensor_bytes(adapter_file, entry.b, allocator)
	if b_failure != "" {
		formatted := fmt.aprintf("LoRA tensor %q: %s", entry.b.name, b_failure, allocator = allocator)
		delete(b_failure, allocator)
		return {}, formatted
	}
	if a_valid.elements != a_total_elements || b_valid.elements != b_total_elements {
		return {}, fmt.aprintf(
			"LoRA routed expert %q has inconsistent element counts", name, allocator = allocator,
		)
	}

	a_row_bytes := tensor.dtype_byte_size(a_valid.dtype, cols)
	b_row_bytes := tensor.dtype_byte_size(b_valid.dtype, rank)
	a_expert_bytes, a_bytes_ok := lora_mul_ok(rank, a_row_bytes)
	b_expert_bytes, b_bytes_ok := lora_mul_ok(rows, b_row_bytes)
	if !a_bytes_ok || !b_bytes_ok {
		return {}, fmt.aprintf("LoRA routed expert %q overflows its byte size", name, allocator = allocator)
	}
	a_total_bytes, a_total_bytes_ok := lora_mul_ok(a_expert_bytes, experts)
	b_total_bytes, b_total_bytes_ok := lora_mul_ok(b_expert_bytes, experts)
	if !a_total_bytes_ok || !b_total_bytes_ok ||
	   len(a_valid.bytes) != a_total_bytes || len(b_valid.bytes) != b_total_bytes {
		return {}, fmt.aprintf(
			"LoRA routed expert %q has inconsistent per-expert byte sizes", name, allocator = allocator,
		)
	}

	a_values, a_values_err := make([]f32, a_total_elements, allocator)
	if a_values_err != nil {
		return {}, strings.clone("out of memory", allocator)
	}
	a_values_owned := true
	defer if a_values_owned {
		delete(a_values, allocator)
	}
	b_values, b_values_err := make([]f32, b_total_elements, allocator)
	if b_values_err != nil {
		return {}, strings.clone("out of memory", allocator)
	}
	b_values_owned := true
	defer if b_values_owned {
		delete(b_values, allocator)
	}
	if !lora_decode_dense_f32(a_valid.dtype, a_valid.bytes, a_values) ||
	   !lora_decode_dense_f32(b_valid.dtype, b_valid.bytes, b_values) {
		return {}, fmt.aprintf(
			"LoRA routed expert %q has an unsupported operand dtype", name, allocator = allocator,
		)
	}

	slices, slices_err := make([]LoRA_Expert_Slice, experts, allocator)
	if slices_err != nil {
		return {}, strings.clone("out of memory", allocator)
	}
	pair = LoRA_Expert_Pair {
		experts        = experts,
		rank           = rank,
		cols           = cols,
		rows           = rows,
		scale          = pair_scale,
		a_dtype        = a_valid.dtype,
		b_dtype        = b_valid.dtype,
		a_expert_bytes = a_expert_bytes,
		b_expert_bytes = b_expert_bytes,
		a_raw          = a_valid.bytes,
		b_raw          = b_valid.bytes,
		a_values       = a_values,
		b_values       = b_values,
		expert_slices  = slices,
	}
	for expert in 0 ..< experts {
		a_start := expert * a_expert_bytes
		b_start := expert * b_expert_bytes
		a_value_start := expert * a_expert_elements
		b_value_start := expert * b_expert_elements
		pair.expert_slices[expert] = LoRA_Expert_Slice {
			expert  = expert,
			rank    = rank,
			cols    = cols,
			rows    = rows,
			scale   = pair_scale,
			a_dtype = a_valid.dtype,
			b_dtype = b_valid.dtype,
			a_raw   = a_valid.bytes[a_start:a_start + a_expert_bytes],
			b_raw   = b_valid.bytes[b_start:b_start + b_expert_bytes],
			a       = a_values[a_value_start:][:a_expert_elements],
			b       = b_values[b_value_start:][:b_expert_elements],
		}
	}
	a_values_owned = false
	b_values_owned = false
	return pair, ""
}

@(private)
lora_expert_pair_destroy :: proc(pair: ^LoRA_Expert_Pair, allocator: mem.Allocator) {
	if pair == nil {
		return
	}
	delete(pair.name, allocator)
	delete(pair.a_values, allocator)
	delete(pair.b_values, allocator)
	delete(pair.expert_slices, allocator)
	pair^ = {}
}

// lora_expert_pair_slice returns the borrowed slice for one routed expert.
lora_expert_pair_slice :: proc(pair: ^LoRA_Expert_Pair, expert: int) -> (slice: ^LoRA_Expert_Slice, ok: bool) {
	if pair == nil || expert < 0 || expert >= len(pair.expert_slices) {
		return nil, false
	}
	return &pair.expert_slices[expert], true
}

// lora_expert_pair_matches_view reports whether a loaded routed-expert pair
// addresses the canonical rank-3 base tensor `view` and has dense decoded
// operands for every expert. A mismatch is an incompatible layout or a
// corrupted adapter and must be rejected rather than read out of bounds.
lora_expert_pair_matches_view :: proc(pair: ^LoRA_Expert_Pair, view: Tensor_View) -> bool {
	if !lora_expert_pair_matches_view_meta(pair, view) {
		return false
	}
	for expert in 0 ..< pair.experts {
		slice := &pair.expert_slices[expert]
		if slice.expert != expert || slice.rank != pair.rank || slice.cols != pair.cols ||
		   slice.rows != pair.rows || slice.a_dtype != pair.a_dtype || slice.b_dtype != pair.b_dtype {
			return false
		}
		if len(slice.a) < pair.rank*pair.cols || len(slice.b) < pair.rows*pair.rank {
			return false
		}
	}
	return true
}

// lora_expert_pair_matches_view_meta validates the pair-level geometry shared
// by every expert without scanning all slices, which keeps the hot apply path
// O(1) after the once-per-run validation in the bucket runner.
@(private)
lora_expert_pair_matches_view_meta :: proc(pair: ^LoRA_Expert_Pair, view: Tensor_View) -> bool {
	if pair == nil || view.info == nil || pair.rank <= 0 || pair.cols <= 0 || pair.rows <= 0 ||
	   pair.experts <= 0 || len(pair.expert_slices) != pair.experts {
		return false
	}
	if view.cols != pair.cols || expert_slice_count(view) != pair.experts {
		return false
	}
	dims := gguf.tensor_dims(view.info)
	if len(dims) != 3 || dims[1] == 0 || dims[1] > u64(max(int)) || int(dims[1]) != pair.rows {
		return false
	}
	a_expert_total, a_expert_ok := lora_mul_ok(pair.rank, pair.cols)
	b_expert_total, b_expert_ok := lora_mul_ok(pair.rows, pair.rank)
	if !a_expert_ok || !b_expert_ok {
		return false
	}
	a_total, a_total_ok := lora_mul_ok(a_expert_total, pair.experts)
	b_total, b_total_ok := lora_mul_ok(b_expert_total, pair.experts)
	if !a_total_ok || !b_total_ok || len(pair.a_values) < a_total || len(pair.b_values) < b_total {
		return false
	}
	return true
}

// lora_apply_expert_view adds the delta of one selected routed expert to
// `dst`, where `dst` and `src` hold `count` token-major rows for that expert's
// projection. It returns true when no pair targets `view` or when the delta was
// applied, and false when a targeting pair has an incompatible layout.
lora_apply_expert_view :: proc(
	adapter: ^LoRA_Adapter,
	dst, src: []f32,
	view: Tensor_View,
	expert, count: int,
) -> bool {
	if adapter == nil || view.info == nil || count <= 0 {
		return true
	}
	pair, found := adapter.expert_pairs[view.info.name]
	if !found {
		return true
	}
	if !lora_expert_pair_matches_view_meta(&pair, view) {
		return false
	}
	expert_slice, slice_ok := lora_expert_pair_slice(&pair, expert)
	if !slice_ok {
		return false
	}
	if expert_slice.expert != expert || expert_slice.rank != pair.rank ||
	   expert_slice.cols != pair.cols || expert_slice.rows != pair.rows ||
	   expert_slice.a_dtype != pair.a_dtype || expert_slice.b_dtype != pair.b_dtype {
		return false
	}
	return lora_apply_expert_slice(adapter, expert_slice, dst, src, count)
}

// lora_apply_expert_slice adds `user_scale * scale * B * (A * x)` for one
// routed expert's projection over `count` token-major rows.
lora_apply_expert_slice :: proc(
	adapter: ^LoRA_Adapter,
	slice: ^LoRA_Expert_Slice,
	dst, src: []f32,
	count: int,
) -> bool {
	if adapter == nil || slice == nil || count <= 0 {
		return true
	}
	if slice.rank <= 0 || slice.rows <= 0 || slice.cols <= 0 {
		return false
	}
	a_count, a_ok := lora_mul_ok(slice.rank, slice.cols)
	b_count, b_ok := lora_mul_ok(slice.rows, slice.rank)
	if !a_ok || !b_ok || len(slice.a) < a_count || len(slice.b) < b_count {
		return false
	}
	if count > max(int)/slice.rows || count > max(int)/slice.cols ||
	   len(dst) < count*slice.rows || len(src) < count*slice.cols {
		return false
	}
	scale := slice.scale*adapter.user_scale
	if scale == 0 || math.is_nan(scale) || math.is_inf(scale) {
		return true
	}
	stack: [512]f32
	tmp: []f32
	if slice.rank <= len(stack) {
		tmp = stack[:slice.rank]
	} else {
		allocated, alloc_err := make([]f32, slice.rank)
		if alloc_err != nil {
			return false
		}
		defer delete(allocated)
		tmp = allocated
	}
	for token in 0 ..< count {
		x := src[token*slice.cols:][:slice.cols]
		y := dst[token*slice.rows:][:slice.rows]
		for r in 0 ..< slice.rank {
			row := slice.a[r*slice.cols:][:slice.cols]
			tmp[r] = quant.vec_dot_f32(row, x)
		}
		for row_index in 0 ..< slice.rows {
			row := slice.b[row_index*slice.rank:][:slice.rank]
			y[row_index] += scale*quant.vec_dot_f32(row, tmp)
		}
	}
	return true
}
