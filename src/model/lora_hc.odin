package model

import "core:fmt"
import "core:mem"
import "core:strings"
import "../gguf"
import "../cpu"

// Qwen4 Hyper-Connection LoRA support.
//
// HC mixers are real pre-activation linear projections:
//   normed = per-stream RMSNorm(residual)
//   [down | inject] = down_inject * normed      (scaled by 1/streams after the delta)
//   low_rank = SiLU(down / streams)
//   inject = inject / streams                  (sigmoid applied by hc_inject)
//   gate = up * low_rank                       (sigmoid applied when mixing)
//   mixed = mean_s(normed * sigmoid(gate))
// The output HC head has down and up and no inject.
//
// GGUF files store the fused `hc_*_down_inject.weight` matrix, while llama.cpp
// and vLLM also describe the down and inject operands as separate modules.
// Adapters may therefore target either the fused matrix or the separate
// `hc_*_down.weight` / `hc_*_inject.weight` row slices of that fused matrix.
// The delta is added after the base projection and before the 1/streams scale
// and SiLU/sigmoid, matching llama.cpp's `build_lora_mm` order in `build_hc_mix`
// and vLLM's LoRA-wrapped merged down+inject Linear module. HC norms, state
// parameters and convolutions are rejected during adapter validation.

Qwen4_HC_Mixer :: enum u8 {
	Attn,
	Ffn,
}

@(private)
qwen4_hc_mixer_prefix :: proc(mixer: Qwen4_HC_Mixer) -> string {
	switch mixer {
	case .Attn:
		return "hc_attn"
	case .Ffn:
		return "hc_ffn"
	}
	return ""
}

@(private)
lora_is_qwen4_hc_target :: proc(architecture, name: string) -> bool {
	if !strings.has_prefix(architecture, QWEN4_ARCHITECTURE_PREFIX) {
		return false
	}
	if name == "output_hc_down.weight" || name == "output_hc_up.weight" {
		return true
	}
	suffix, has_layer := lora_layer_suffix(name)
	if !has_layer {
		return false
	}
	switch suffix {
	case "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", "hc_attn_up.weight",
	     "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", "hc_ffn_up.weight":
		return true
	}
	return false
}

@(private)
lora_qwen4_hc_metadata :: proc(
	base: ^gguf.File,
	architecture: string,
) -> (
	low_rank: int,
	streams: int,
	stream_width: int,
	ok: bool,
) {
	count_key_buf: [128]u8
	rank_key_buf: [128]u8
	embed_key_buf: [128]u8
	count_key := fmt.bprintf(count_key_buf[:], "%s.hyper_connection.count", architecture)
	rank_key := fmt.bprintf(rank_key_buf[:], "%s.hyper_connection.low_rank", architecture)
	embed_key := fmt.bprintf(embed_key_buf[:], "%s.embedding_length", architecture)
	count_value, count_ok := gguf.get_u64(base, count_key)
	rank_value, rank_ok := gguf.get_u64(base, rank_key)
	embed_value, embed_ok := gguf.get_u64(base, embed_key)
	if !count_ok || !rank_ok || !embed_ok {
		return 0, 0, 0, false
	}
	count, count_int_ok := lora_dim_to_int(count_value)
	rank, rank_int_ok := lora_dim_to_int(rank_value)
	embed, embed_int_ok := lora_dim_to_int(embed_value)
	if !count_int_ok || !rank_int_ok || !embed_int_ok || count <= 1 || rank <= 0 || embed <= 0 {
		return 0, 0, 0, false
	}
	width, width_ok := lora_mul_ok(count, embed)
	if !width_ok {
		return 0, 0, 0, false
	}
	return rank, count, width, true
}

@(private)
lora_hc_target_error :: proc(
	target, base_name: string,
	rows, cols, want_rows, want_cols: int,
	allocator: mem.Allocator,
) -> string {
	if rows == want_rows && cols == want_cols {
		return ""
	}
	return fmt.aprintf(
		"LoRA HC target %q base tensor %q has shape %dx%d, expected %dx%d",
		target, base_name, rows, cols, want_rows, want_cols, allocator = allocator,
	)
}

@(private)
lora_hc_exact_matrix :: proc(
	base: ^gguf.File,
	name: string,
	allocator: mem.Allocator,
) -> (
	rows, cols: int,
	found: bool,
	failure: string,
) {
	if _, exists := gguf.find_tensor(base, name); !exists {
		return 0, 0, false, ""
	}
	rows, cols, failure = lora_resolve_matrix_base(base, name, allocator)
	return rows, cols, true, failure
}

// lora_qwen4_hc_infer_split resolves the down/inject row split when a base
// GGUF stores the fused down+inject matrix without hyper-connection metadata.
// The hc_*_up base tensor (rows=stream_width, cols=low_rank) is authoritative;
// the output HC head provides the same low_rank and stream_width fallback.
@(private)
lora_qwen4_hc_infer_split :: proc(
	base: ^gguf.File,
	target: string,
	layer: int,
	prefix: string,
	fused_rows: int,
	allocator: mem.Allocator,
) -> (
	low_rank: int,
	streams: int,
	stream_width: int,
	failure: string,
) {
	up_buf: [64]u8
	up_name := fmt.bprintf(up_buf[:], "blk.%d.%s_up.weight", layer, prefix)
	if up_rows, up_cols, found, up_failure := lora_hc_exact_matrix(base, up_name, allocator); found {
		if up_failure != "" {
			return 0, 0, 0, up_failure
		}
		low_rank = up_cols
		stream_width = up_rows
	} else if head_down_rows, _, head_down_found, head_down_failure := lora_hc_exact_matrix(base, "output_hc_down.weight", allocator); head_down_found {
		if head_down_failure != "" {
			return 0, 0, 0, head_down_failure
		}
		low_rank = head_down_rows
		if head_up_rows, head_up_cols, head_up_found, head_up_failure := lora_hc_exact_matrix(base, "output_hc_up.weight", allocator); head_up_found {
			if head_up_failure != "" {
				return 0, 0, 0, head_up_failure
			}
			if head_up_cols != low_rank {
				return 0, 0, 0, fmt.aprintf(
					"LoRA HC target %q cannot resolve the base HC low rank: output_hc_down has %d rows but output_hc_up has %d columns",
					target, low_rank, head_up_cols, allocator = allocator,
				)
			}
			stream_width = head_up_rows
		}
	}
	if low_rank <= 0 || stream_width <= 0 || fused_rows <= low_rank {
		return 0, 0, 0, fmt.aprintf(
			"LoRA HC target %q maps to a fused down+inject base tensor, but the base has no hyper_connection metadata and no HC up or output HC shape to resolve the down/inject row slices",
			target, allocator = allocator,
		)
	}
	streams = fused_rows - low_rank
	return low_rank, streams, stream_width, ""
}

// lora_resolve_qwen4_hc_base validates one HC linear target against the base
// GGUF. Separate down and inject adapters resolve to their row slices inside a
// fused `hc_*_down_inject.weight` base when that is how the model is stored.
@(private)
lora_resolve_qwen4_hc_base :: proc(
	base: ^gguf.File,
	architecture, name: string,
	allocator: mem.Allocator,
) -> (
	rows, cols: int,
	failure: string,
) {
	low_rank, streams, stream_width, meta_ok := lora_qwen4_hc_metadata(base, architecture)
	if name == "output_hc_down.weight" || name == "output_hc_up.weight" {
		rows, cols, failure = lora_resolve_matrix_base(base, name, allocator)
		if failure != "" {
			return 0, 0, failure
		}
		if !meta_ok {
			other_name := "output_hc_up.weight" if name == "output_hc_down.weight" else "output_hc_down.weight"
			if other_rows, other_cols, found, other_failure := lora_hc_exact_matrix(base, other_name, allocator); found {
				if other_failure != "" {
					return 0, 0, other_failure
				}
				if name == "output_hc_down.weight" {
					low_rank = rows
					stream_width = other_rows
					if other_cols != low_rank {
						return 0, 0, fmt.aprintf(
							"LoRA HC target %q has incompatible output HC head shapes: down is %dx%d, up is %dx%d",
							name, rows, cols, other_rows, other_cols, allocator = allocator,
						)
					}
				} else {
					low_rank = cols
					stream_width = rows
					if other_rows != low_rank || other_cols != stream_width {
						return 0, 0, fmt.aprintf(
							"LoRA HC target %q has incompatible output HC head shapes: down is %dx%d, up is %dx%d",
							name, other_rows, other_cols, rows, cols, allocator = allocator,
						)
					}
				}
				meta_ok = true
			}
		}
		if meta_ok {
			want_rows := low_rank if name == "output_hc_down.weight" else stream_width
			want_cols := stream_width if name == "output_hc_down.weight" else low_rank
			if shape_failure := lora_hc_target_error(
				name, name, rows, cols, want_rows, want_cols, allocator,
			); shape_failure != "" {
				return 0, 0, shape_failure
			}
		}
		return rows, cols, ""
	}

	layer, suffix_at, has_layer := lora_layer_parts(name)
	if !has_layer {
		return 0, 0, fmt.aprintf("LoRA HC target %q is not a layer-scoped HC projection", name, allocator = allocator)
	}
	suffix := name[suffix_at:]
	canonical_buf: [64]u8
	canonical := fmt.bprintf(canonical_buf[:], "blk.%d.%s", layer, suffix)
	if canonical != name {
		return 0, 0, fmt.aprintf("LoRA HC target %q is not canonical; expected %q", name, canonical, allocator = allocator)
	}

	prefix: string
	kind: string
	switch suffix {
	case "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", "hc_attn_up.weight":
		prefix = "hc_attn"
	case "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", "hc_ffn_up.weight":
		prefix = "hc_ffn"
	case:
		return 0, 0, fmt.aprintf("LoRA HC target %q has an unsupported HC projection suffix", name, allocator = allocator)
	}
	switch suffix {
	case "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight":
		kind = "down_inject"
	case "hc_attn_down.weight", "hc_ffn_down.weight":
		kind = "down"
	case "hc_attn_inject.weight", "hc_ffn_inject.weight":
		kind = "inject"
	case "hc_attn_up.weight", "hc_ffn_up.weight":
		kind = "up"
	}

	fused_buf: [64]u8
	fused_name := fmt.bprintf(fused_buf[:], "blk.%d.%s_down_inject.weight", layer, prefix)

	if kind == "up" {
		rows, cols, failure = lora_resolve_matrix_base(base, name, allocator)
		if failure != "" {
			return 0, 0, failure
		}
		if !meta_ok {
			low_rank = cols
			stream_width = rows
			meta_ok = true
		}
		if shape_failure := lora_hc_target_error(
			name, name, rows, cols, stream_width, low_rank, allocator,
		); shape_failure != "" {
			return 0, 0, shape_failure
		}
		return rows, cols, ""
	}

	if kind == "down_inject" {
		rows, cols, failure = lora_resolve_matrix_base(base, name, allocator)
		if failure != "" {
			return 0, 0, failure
		}
		if meta_ok {
			if shape_failure := lora_hc_target_error(
				name, name, rows, cols, low_rank+streams, stream_width, allocator,
			); shape_failure != "" {
				return 0, 0, shape_failure
			}
		}
		return rows, cols, ""
	}

	// Separate down or inject target: prefer the exact stored tensor, otherwise
	// take the corresponding row slice of the fused down+inject base matrix.
	if exact_rows, exact_cols, found, exact_failure := lora_hc_exact_matrix(base, name, allocator); found {
		if exact_failure != "" {
			return 0, 0, exact_failure
		}
		if meta_ok {
			want_rows := low_rank if kind == "down" else streams
			if shape_failure := lora_hc_target_error(
				name, name, exact_rows, exact_cols, want_rows, stream_width, allocator,
			); shape_failure != "" {
				return 0, 0, shape_failure
			}
		}
		return exact_rows, exact_cols, ""
	}
	fused_rows, fused_cols, fused_found, fused_failure := lora_hc_exact_matrix(base, fused_name, allocator)
	if !fused_found {
		if fused_failure != "" {
			return 0, 0, fused_failure
		}
		return 0, 0, fmt.aprintf(
			"LoRA HC target %q does not exist in the base model and has no fused base %q to slice",
			name, fused_name, allocator = allocator,
		)
	}
	if fused_failure != "" {
		return 0, 0, fused_failure
	}
	if !meta_ok {
		inferred_rank, inferred_streams, inferred_width, infer_failure := lora_qwen4_hc_infer_split(
			base, name, layer, prefix, fused_rows, allocator,
		)
		if infer_failure != "" {
			return 0, 0, infer_failure
		}
		low_rank, streams, stream_width, meta_ok = inferred_rank, inferred_streams, inferred_width, true
	}
	if shape_failure := lora_hc_target_error(
		name, fused_name, fused_rows, fused_cols, low_rank+streams, stream_width, allocator,
	); shape_failure != "" {
		return 0, 0, shape_failure
	}
	return low_rank if kind == "down" else streams, fused_cols, ""
}

@(private)
lora_validate_qwen4_hc_conflicts :: proc(
	pairs: map[string]LoRA_Pair,
	allocator: mem.Allocator,
) -> string {
	for key in pairs {
		layer, suffix_at, has_layer := lora_layer_parts(key)
		if !has_layer {
			continue
		}
		suffix := key[suffix_at:]
		prefix: string
		switch suffix {
		case "hc_attn_down_inject.weight":
			prefix = "hc_attn"
		case "hc_ffn_down_inject.weight":
			prefix = "hc_ffn"
		case:
			continue
		}
		down_buf: [64]u8
		inject_buf: [64]u8
		down_name := fmt.bprintf(down_buf[:], "blk.%d.%s_down.weight", layer, prefix)
		inject_name := fmt.bprintf(inject_buf[:], "blk.%d.%s_inject.weight", layer, prefix)
		_, down_found := pairs[down_name]
		_, inject_found := pairs[inject_name]
		if down_found || inject_found {
			conflict := down_name if down_found else inject_name
			return fmt.aprintf(
				"LoRA adapter targets both fused HC projection %q and split projection %q; choose one layout",
				key, conflict, allocator = allocator,
			)
		}
	}
	return ""
}

@(private)
lora_hc_apply_part :: proc(
	adapter: ^LoRA_Adapter,
	layer: int,
	prefix, part: string,
	dst, src: []f32,
	count, row_offset, dst_stride: int,
) -> bool {
	if adapter == nil || !adapter.hc_active {
		return false
	}
	name_buf: [64]u8
	name := fmt.bprintf(name_buf[:], "blk.%d.%s_%s.weight", layer, prefix, part)
	pair, found := adapter.pairs[name]
	if !found {
		return false
	}
	lora_apply_pair_strided(adapter, pair, dst, row_offset, dst_stride, src, pair.cols, count)
	return true
}

@(private)
lora_hc_apply_output_part :: proc(
	adapter: ^LoRA_Adapter,
	part: string,
	dst, src: []f32,
	count, dst_stride: int,
) -> bool {
	if adapter == nil || !adapter.hc_active {
		return false
	}
	name_buf: [64]u8
	name := fmt.bprintf(name_buf[:], "output_hc_%s.weight", part)
	pair, found := adapter.pairs[name]
	if !found {
		return false
	}
	lora_apply_pair_strided(adapter, pair, dst, 0, dst_stride, src, pair.cols, count)
	return true
}

// lora_hc_apply_down_inject adds the fused or split down+inject delta to a
// [count, low_rank+streams] projection buffer before its 1/streams scaling.
@(private)
lora_hc_apply_down_inject :: proc(
	adapter: ^LoRA_Adapter,
	layer: int,
	prefix: string,
	dst, src: []f32,
	count, low_rank, streams: int,
) -> bool {
	total := low_rank + streams
	if lora_hc_apply_part(adapter, layer, prefix, "down_inject", dst, src, count, 0, total) {
		return true
	}
	applied := false
	if lora_hc_apply_part(adapter, layer, prefix, "down", dst, src, count, 0, total) {
		applied = true
	}
	if lora_hc_apply_part(adapter, layer, prefix, "inject", dst, src, count, low_rank, total) {
		applied = true
	}
	return applied
}

@(private)
Qwen4_HC_LoRA_Context :: struct {
	adapter:  ^LoRA_Adapter,
	layer:    int,
	mixer:    Qwen4_HC_Mixer,
	low_rank: int,
	streams:  int,
	head:     bool,
}

@(private)
qwen4_hc_lora_delta :: proc(
	ctx_raw: rawptr,
	stage: cpu.Qwen4_HC_Delta_Stage,
	dst, src: []f32,
) {
	ctx := cast(^Qwen4_HC_LoRA_Context)ctx_raw
	if ctx == nil || ctx.adapter == nil || !ctx.adapter.hc_active {
		return
	}
	switch stage {
	case .Down_Inject:
		if !ctx.head {
			lora_hc_apply_down_inject(
				ctx.adapter, ctx.layer, qwen4_hc_mixer_prefix(ctx.mixer),
				dst, src, 1, ctx.low_rank, ctx.streams,
			)
		}
	case .Down:
		if ctx.head {
			lora_hc_apply_output_part(ctx.adapter, "down", dst, src, 1, len(dst))
		} else {
			lora_hc_apply_part(
				ctx.adapter, ctx.layer, qwen4_hc_mixer_prefix(ctx.mixer),
				"down", dst, src, 1, 0, len(dst),
			)
		}
	case .Inject:
		if !ctx.head {
			lora_hc_apply_part(
				ctx.adapter, ctx.layer, qwen4_hc_mixer_prefix(ctx.mixer),
				"inject", dst, src, 1, 0, len(dst),
			)
		}
	case .Up:
		if ctx.head {
			lora_hc_apply_output_part(ctx.adapter, "up", dst, src, 1, len(dst))
		} else {
			lora_hc_apply_part(
				ctx.adapter, ctx.layer, qwen4_hc_mixer_prefix(ctx.mixer),
				"up", dst, src, 1, 0, len(dst),
			)
		}
	}
}

// qwen4_hc_lora_down_inject and qwen4_hc_lora_up apply the same deltas to the
// batched CPU prefill buffers at the same pre-activation points.
@(private)
qwen4_hc_lora_down_inject :: proc(
	adapter: ^LoRA_Adapter,
	layer: int,
	mixer: Qwen4_HC_Mixer,
	dst, src: []f32,
	count, low_rank, streams: int,
) {
	if adapter == nil || !adapter.hc_active {
		return
	}
	lora_hc_apply_down_inject(adapter, layer, qwen4_hc_mixer_prefix(mixer), dst, src, count, low_rank, streams)
}

@(private)
qwen4_hc_lora_up :: proc(
	adapter: ^LoRA_Adapter,
	layer: int,
	mixer: Qwen4_HC_Mixer,
	dst, src: []f32,
	count, hidden: int,
) {
	if adapter == nil || !adapter.hc_active {
		return
	}
	lora_hc_apply_part(
		adapter, layer, qwen4_hc_mixer_prefix(mixer),
		"up", dst, src, count, 0, hidden,
	)
}
