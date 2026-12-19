package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"
import "../gguf"
import "../quant"
import "../tensor"

// LoRA adapters are GGUF files in the llama.cpp adapter layout:
// `general.type = "adapter"`, `adapter.type = "lora"`, `adapter.lora.alpha`,
// and one `<base>.lora_a` / `<base>.lora_b` tensor pair per adapted base
// tensor. For a base matrix with logical shape `rows x cols` (GGUF dimensions
// `[cols, rows]`), GGUF stores the adapter operands with the inner dimension
// first: A is `[cols, rank]` and B is `[rank, rows]`. The delta is
// `scale * B * (A * x)` with `scale = alpha / rank`.
//
// Qwen4 routed-expert adapters use the same pairing contract with an explicit
// expert dimension: for a base tensor `[cols, rows, experts]`, A is
// `[cols, rank, experts]` and B is `[rank, rows, experts]`. They are validated
// and indexed into `expert_pairs` as borrowed per-expert slices; CPU and
// Vulkan Qwen4 apply them only to selected experts.
//
// The same adapter serves the CPU forward paths and the LFM3/Qwen4 Vulkan
// executors: the CPU paths add the decoded F32 delta directly, while the GPU
// runtimes upload the stored operands and dispatch the generic LoRA delta
// kernels. The adapter owns its mapping and dense decoded F32 operands. Base
// weights are never modified; a forward pass adds the delta to the output of
// each matching projection. Release an adapter with `lora_destroy`.

// LoRA_Adapter is one loaded LoRA GGUF. `pairs` and the dense tensor values are
// owned; `expert_pairs` owns its per-expert index while the operand slices
// borrow the adapter mapping. The adapter never borrows or modifies the base
// model's tensors.
LoRA_Adapter :: struct {
	allocator:    mem.Allocator,
	file:         ^gguf.File,
	path:         string,
	architecture: string,
	alpha:        f32,
	// user_scale multiplies the stored alpha/rank factor, for runtime APIs.
	user_scale:   f32,
	// hc_active is true when at least one Qwen4 HC linear projection is
	// targeted, so the CPU forward can skip HC name lookups for other adapters.
	hc_active:    bool,
	pairs:        map[string]LoRA_Pair,
	expert_pairs: map[string]LoRA_Expert_Pair,
}

// LoRA_Pair is the decoded pair for one base tensor. The decoded F32 operands
// serve the CPU path; `a_dtype`/`b_dtype` and the borrowed `a_raw`/`b_raw`
// slices preserve the adapter's stored GGUF dtype and bytes for GPU upload.
LoRA_Pair :: struct {
	name:     string,
	rank:     int,
	cols:     int,
	rows:     int,
	scale:    f32,
	a:        []f32,
	b:        []f32,
	a_dtype:  tensor.DType,
	b_dtype:  tensor.DType,
	a_raw:    []u8,
	b_raw:    []u8,
}

@(private)
LoRA_Build :: struct {
	a: ^gguf.Tensor,
	b: ^gguf.Tensor,
}

// lora_scale_is_valid reports whether an adapter alpha or runtime scale is a
// finite positive multiplier.
lora_scale_is_valid :: proc(scale: f32) -> bool {
	return scale > 0 && !math.is_nan(scale) && !math.is_inf(scale)
}

@(private)
lora_dim_to_int :: proc(dim: u64) -> (value: int, ok: bool) {
	if dim == 0 || dim > u64(max(int)) {
		return 0, false
	}
	return int(dim), true
}

@(private)
lora_mul_ok :: proc(a, b: int) -> (product: int, ok: bool) {
	if a <= 0 || b <= 0 || a > max(int) / b {
		return 0, false
	}
	return a * b, true
}

@(private)
lora_builds_destroy :: proc(builds: map[string]LoRA_Build, allocator: mem.Allocator) {
	for key in builds {
		delete(key, allocator)
	}
	delete(builds)
}

// lora_collect_builds groups adapter tensors by their base tensor name and
// rejects every tensor outside the `lora_a`/`lora_b` contract, missing components
// and duplicate components.
@(private)
lora_collect_builds :: proc(
	file: ^gguf.File,
	allocator: mem.Allocator,
) -> (
	builds: map[string]LoRA_Build,
	failure: string,
) {
	builds = make(map[string]LoRA_Build, allocator)
	for tensor_index in 0 ..< len(file.tensors) {
		info := &file.tensors[tensor_index]
		name := info.name
		base_name: string
		is_a: bool
		if strings.has_suffix(name, ".lora_a") {
			base_name = name[:len(name) - len(".lora_a")]
			is_a = true
		} else if strings.has_suffix(name, ".lora_b") {
			base_name = name[:len(name) - len(".lora_b")]
		} else {
			lora_builds_destroy(builds, allocator)
			return nil, fmt.aprintf("LoRA tensor %q has an unsupported suffix", name, allocator = allocator)
		}
		if existing, found := builds[base_name]; found {
			if (is_a && existing.a != nil) || (!is_a && existing.b != nil) {
				lora_builds_destroy(builds, allocator)
				return nil, fmt.aprintf("LoRA tensor pair for %q has a duplicate component", base_name, allocator = allocator)
			}
			if is_a {
				existing.a = info
			} else {
				existing.b = info
			}
			builds[base_name] = existing
		} else {
			key, _ := strings.clone(base_name, allocator)
			if is_a {
				builds[key] = LoRA_Build{a = info}
			} else {
				builds[key] = LoRA_Build{b = info}
			}
		}
	}
	if len(builds) == 0 {
		lora_builds_destroy(builds, allocator)
		return nil, strings.clone("LoRA adapter contains no tensor pairs", allocator)
	}
	for key, entry in builds {
		if entry.a == nil || entry.b == nil {
			lora_builds_destroy(builds, allocator)
			return nil, fmt.aprintf("LoRA tensor pair for %q is missing one component", key, allocator = allocator)
		}
	}
	return builds, ""
}

// lora_load opens, validates and decodes a GGUF LoRA adapter against `base`.
// The returned failure string is allocated with `allocator` when non-empty and
// owns its bytes; the caller frees it after reporting.
lora_load :: proc(
	path: string,
	base: ^gguf.File,
	allocator := context.allocator,
) -> (
	adapter: ^LoRA_Adapter,
	failure: string,
) {
	if path == "" {
		return nil, strings.clone("empty LoRA adapter path", allocator)
	}
	if base == nil {
		return nil, strings.clone("LoRA load needs an open base model", allocator)
	}
	file, open_err := gguf.open(path, .Mmap, allocator)
	if open_err != .None {
		return nil, fmt.aprintf("cannot open LoRA adapter %q: %v", path, open_err, allocator = allocator)
	}
	built := new(LoRA_Adapter, allocator)
	built.allocator = allocator
	built.file = file
	built.path, _ = strings.clone(path, allocator)
	built.user_scale = 1
	defer if failure != "" {
		lora_destroy(built)
	}

	general_type, general_ok := gguf.get_string(file, "general.type")
	if !general_ok || general_type != "adapter" {
		return nil, fmt.aprintf("LoRA file %q has general.type %q, want \"adapter\"", path, general_type, allocator = allocator)
	}
	adapter_type, adapter_ok := gguf.get_string(file, "adapter.type")
	if !adapter_ok || adapter_type != "lora" {
		return nil, fmt.aprintf("adapter %q has adapter.type %q, want \"lora\"", path, adapter_type, allocator = allocator)
	}
	architecture, arch_ok := gguf.get_string(file, "general.architecture")
	if !arch_ok {
		return nil, strings.clone("LoRA adapter has no general.architecture", allocator)
	}
	base_arch, base_arch_ok := gguf.get_string(base, "general.architecture")
	if !base_arch_ok || architecture != base_arch {
		return nil, fmt.aprintf(
			"LoRA adapter architecture %q does not match base model architecture %q",
			architecture, base_arch, allocator = allocator,
		)
	}
	alpha, alpha_ok := gguf.get_f32(file, "adapter.lora.alpha")
	if !alpha_ok || !lora_scale_is_valid(alpha) {
		return nil, strings.clone("LoRA adapter adapter.lora.alpha must be finite and positive", allocator)
	}
	built.architecture, _ = strings.clone(architecture, allocator)
	built.alpha = alpha
	built.pairs = make(map[string]LoRA_Pair, allocator)
	built.expert_pairs = make(map[string]LoRA_Expert_Pair, allocator)

	builds, pair_failure := lora_collect_builds(file, allocator)
	if pair_failure != "" {
		return nil, pair_failure
	}
	defer lora_builds_destroy(builds, allocator)

	lfm3_cfg: LFM3_Config
	lfm3_cfg_ready := false
	defer if lfm3_cfg_ready {
		lfm3_config_destroy(&lfm3_cfg, allocator)
	}
	if architecture == LFM3_ARCHITECTURE {
		cfg, cfg_err := lfm3_config_from_file(base, allocator)
		#partial switch cfg_err {
		case .None:
			lfm3_cfg = cfg
			lfm3_cfg_ready = true
		case .Out_Of_Memory:
			return nil, strings.clone("out of memory parsing LFM3 base metadata", allocator)
		case:
		}
	}

	for key, entry in builds {
		is_qwen4 := strings.has_prefix(architecture, QWEN4_ARCHITECTURE_PREFIX)
		if is_qwen4 {
			if suffix, expert_layer, is_expert := lora_qwen4_routed_expert_target(architecture, key); is_expert {
				if _, scope_failure := lora_qwen4_layer_scope(base, architecture, expert_layer, allocator); scope_failure != "" {
					return nil, scope_failure
				}
				expert_pair, expert_failure := lora_build_qwen4_expert_pair(
					file, base, architecture, key, suffix, expert_layer, entry, alpha, allocator,
				)
				if expert_failure != "" {
					return nil, expert_failure
				}
				expert_pair.name, _ = strings.clone(key, allocator)
				map_key, _ := strings.clone(key, allocator)
				built.expert_pairs[map_key] = expert_pair
				continue
			}
			allowed, target_failure := lora_qwen4_dense_target_allowed(base, architecture, key, allocator)
			if target_failure != "" {
				return nil, target_failure
			}
			if !allowed {
				if reason, known := lora_qwen4_target_rejection_reason(key); known {
					return nil, fmt.aprintf(
						"LoRA target %q is not supported for Qwen4: %s", key, reason, allocator = allocator,
					)
				}
				return nil, fmt.aprintf(
					"LoRA target %q is not supported for architecture %q", key, architecture, allocator = allocator,
				)
			}
		} else if !lora_target_supported(architecture, key) {
			return nil, fmt.aprintf(
				"LoRA target %q is not supported for architecture %q", key, architecture, allocator = allocator,
			)
		}
		rows, cols: int
		base_failure: string
		if architecture == LFM3_ARCHITECTURE {
			cfg_ptr: ^LFM3_Config
			if lfm3_cfg_ready {
				cfg_ptr = &lfm3_cfg
			}
			rows, cols, base_failure = lora_resolve_lfm3_base(base, key, cfg_ptr, allocator)
			} else if lora_is_qwen4_hc_target(architecture, key) {
				rows, cols, base_failure = lora_resolve_qwen4_hc_base(base, architecture, key, allocator)
		} else {
			rows, cols, base_failure = lora_resolve_matrix_base(base, key, allocator)
		}
		if base_failure != "" {
			return nil, base_failure
		}
		a_dims := gguf.tensor_dims(entry.a)
		b_dims := gguf.tensor_dims(entry.b)
		router_target := lora_is_qwen4_router_target(architecture, key)
		hc_target := lora_is_qwen4_hc_target(architecture, key)
		if len(a_dims) != 2 || len(b_dims) != 2 {
			if router_target {
				return nil, fmt.aprintf(
					"LoRA router target %q must use rank-2 [cols, rank] and [rank, rows] matrices; got A=%v B=%v",
					key, a_dims, b_dims, allocator = allocator,
				)
			}
			if hc_target {
				return nil, fmt.aprintf(
					"LoRA HC target %q must use rank-2 [cols, rank] and [rank, rows] matrices; got A=%v B=%v",
					key, a_dims, b_dims, allocator = allocator,
				)
			}
			return nil, fmt.aprintf("LoRA tensors for %q must be rank-2 matrices", key, allocator = allocator)
		}
		if router_target && (a_dims[1] == 0 || b_dims[0] == 0) {
			return nil, fmt.aprintf("LoRA router target %q has zero rank; rank must be positive", key, allocator = allocator)
		}
		if hc_target && (a_dims[1] == 0 || b_dims[0] == 0) {
			return nil, fmt.aprintf("LoRA HC target %q has zero rank; rank must be positive", key, allocator = allocator)
		}
		a_cols, a_cols_ok := lora_dim_to_int(a_dims[0])
		a_rank, a_rank_ok := lora_dim_to_int(a_dims[1])
		b_rank, b_rank_ok := lora_dim_to_int(b_dims[0])
		b_rows, b_rows_ok := lora_dim_to_int(b_dims[1])
		if !a_cols_ok || !a_rank_ok || !b_rank_ok || !b_rows_ok ||
		   a_cols != cols || a_rank != b_rank || b_rows != rows {
			if router_target {
				if a_cols_ok && a_rank_ok && b_rank_ok && b_rows_ok {
					if a_cols == b_rows && a_rank == cols && b_rank == rows {
						return nil, fmt.aprintf(
							"LoRA router target %q has a transposed A/B layout (A=%v B=%v); expected A=[%d, rank] and B=[rank, %d]",
							key, a_dims, b_dims, cols, rows, allocator = allocator,
						)
					}
					if a_cols == b_rows && a_rank == rows && b_rank == cols {
						return nil, fmt.aprintf(
							"LoRA router target %q swaps the A/B operands (A=%v B=%v); expected A=[%d, rank] and B=[rank, %d]",
							key, a_dims, b_dims, cols, rows, allocator = allocator,
						)
					}
				}
				return nil, fmt.aprintf(
					"LoRA router target %q has incompatible layout A=%v B=%v; expected A=[%d, rank] and B=[rank, %d]",
					key, a_dims, b_dims, cols, rows, allocator = allocator,
				)
			}
			return nil, fmt.aprintf(
				"LoRA tensors for %q have shapes A=%v B=%v, expected base %dx%d",
				key, a_dims, b_dims, rows, cols, allocator = allocator,
			)
		}
		rank := a_rank
		a_count, a_count_ok := lora_mul_ok(rank, cols)
		b_count, b_count_ok := lora_mul_ok(rows, rank)
		if !a_count_ok || !b_count_ok {
			return nil, fmt.aprintf("LoRA tensors for %q overflow their element count", key, allocator = allocator)
		}
		pair_scale := alpha / f32(rank)
		if !lora_scale_is_valid(pair_scale) {
			return nil, fmt.aprintf("LoRA tensor %q has a non-finite scale", key, allocator = allocator)
		}
		a_values, a_failure := lora_decode_tensor(file, entry.a, allocator)
		if a_failure != "" {
			formatted := fmt.aprintf("LoRA tensor %q: %s", entry.a.name, a_failure, allocator = allocator)
			delete(a_failure, allocator)
			return nil, formatted
		}
		b_values, b_failure := lora_decode_tensor(file, entry.b, allocator)
		if b_failure != "" {
			formatted := fmt.aprintf("LoRA tensor %q: %s", entry.b.name, b_failure, allocator = allocator)
			delete(a_values, allocator)
			delete(b_failure, allocator)
			return nil, formatted
		}
		if len(a_values) != a_count || len(b_values) != b_count {
			delete(a_values, allocator)
			delete(b_values, allocator)
			return nil, fmt.aprintf("LoRA tensors for %q have inconsistent element counts", key, allocator = allocator)
		}
		a_dtype, _ := dtype_from_ggml(entry.a.type)
		b_dtype, _ := dtype_from_ggml(entry.b.type)
		a_raw, _ := gguf.tensor_bytes(file, entry.a)
		b_raw, _ := gguf.tensor_bytes(file, entry.b)
		pair_name, _ := strings.clone(key, allocator)
		built.pairs[pair_name] = LoRA_Pair{
			name    = pair_name,
			rank    = rank,
			cols    = cols,
			rows    = rows,
			scale   = pair_scale,
			a       = a_values,
			b       = b_values,
			a_dtype = a_dtype,
			b_dtype = b_dtype,
			a_raw   = a_raw,
			b_raw   = b_raw,
		}
			if lora_is_qwen4_hc_target(architecture, key) {
				built.hc_active = true
			}
	}
	if strings.has_prefix(architecture, QWEN4_ARCHITECTURE_PREFIX) {
		conflict_failure := lora_validate_qwen4_hc_conflicts(built.pairs, allocator)
		if conflict_failure != "" {
			return nil, conflict_failure
		}
	}
	return built, ""
}

// lora_destroy releases the adapter mapping, tensor buffers and metadata. A
// nil adapter is a no-op; the caller must not reuse a destroyed adapter.
lora_destroy :: proc(adapter: ^LoRA_Adapter) {
	if adapter == nil {
		return
	}
	allocator := adapter.allocator
	for key, pair in adapter.pairs {
		delete(key, allocator)
		delete(pair.a, allocator)
		delete(pair.b, allocator)
	}
	delete(adapter.pairs)
	for key, pair in adapter.expert_pairs {
		delete(key, allocator)
		pair_copy := pair
		lora_expert_pair_destroy(&pair_copy, allocator)
	}
	delete(adapter.expert_pairs)
	delete(adapter.path, allocator)
	delete(adapter.architecture, allocator)
	gguf.close(adapter.file)
	free(adapter, allocator)
}

@(private)
lora_layer_parts :: proc(name: string) -> (layer: int, suffix_at: int, ok: bool) {
	if !strings.has_prefix(name, "blk.") {
		return 0, 0, false
	}
	index := 4
	for index < len(name) && name[index] >= '0' && name[index] <= '9' {
		if layer > (max(int)-9)/10 {
			return 0, 0, false
		}
		layer = layer*10 + int(name[index]-'0')
		index += 1
	}
	if index == 4 || index >= len(name) || name[index] != '.' {
		return 0, 0, false
	}
	return layer, index+1, true
}

@(private)
lora_layer_index :: proc(name: string) -> (layer: int, ok: bool) {
	index, _, found := lora_layer_parts(name)
	return index, found
}

@(private)
lora_layer_suffix :: proc(name: string) -> (suffix: string, ok: bool) {
	_, suffix_at, found := lora_layer_parts(name)
	if !found {
		return "", false
	}
	return name[suffix_at:], true
}

@(private)
lora_is_qwen4_router_target :: proc(architecture, name: string) -> bool {
	if !strings.has_prefix(architecture, QWEN4_ARCHITECTURE_PREFIX) {
		return false
	}
	suffix, has_layer := lora_layer_suffix(name)
	return has_layer && suffix == "ffn_gate_inp.weight"
}

@(private)
lora_target_supported :: proc(architecture, name: string) -> bool {
	switch architecture {
	case LFM3_ARCHITECTURE:
		// Only projections that lfm3_forward actually wraps with lora_apply_view
		// (or routes through project) are accepted. token_embd has reversed A/B
		// orientation in the converter and the ShortConv kernel is not a linear
		// projection, so both are rejected.
		if name == "output.weight" {
			return true
		}
		suffix, ok := lora_layer_suffix(name)
		if !ok {
			return false
		}
		switch suffix {
		case "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
		     "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
		     "shortconv.in_proj.weight", "shortconv.out_proj.weight":
			return true
		}
		return false
	case:
	}
	if !strings.has_prefix(architecture, QWEN4_ARCHITECTURE_PREFIX) {
		return false
	}
	if name == "output.weight" {
		return true
	}
	if name == "output_hc_down.weight" || name == "output_hc_up.weight" {
		return true
	}
	suffix, ok := lora_layer_suffix(name)
	if !ok {
		return false
	}
	switch suffix {
	case "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
	     "indexer.q_proj.weight", "indexer.k_proj.weight",
	     "attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight",
	     "ffn_gate_inp.weight",
	     "ple_key.weight", "ple_value.weight",
	     "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
	     "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", "hc_attn_up.weight",
	     "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", "hc_ffn_up.weight":
		return true
	}
	return false
}

@(private)
lora_resolve_matrix_base :: proc(
	base: ^gguf.File,
	name: string,
	allocator: mem.Allocator,
) -> (
	rows, cols: int,
	failure: string,
) {
	info, found := gguf.find_tensor(base, name)
	if !found {
		return 0, 0, fmt.aprintf("LoRA tensor %q does not exist in the base model", name, allocator = allocator)
	}
	dims := gguf.tensor_dims(info)
	if len(dims) != 2 {
		return 0, 0, fmt.aprintf("LoRA target %q is not a matrix", name, allocator = allocator)
	}
	c, c_ok := lora_dim_to_int(dims[0])
	r, r_ok := lora_dim_to_int(dims[1])
	if !c_ok || !r_ok {
		return 0, 0, fmt.aprintf("LoRA target %q has invalid dimensions", name, allocator = allocator)
	}
	return r, c, ""
}

// lora_resolve_lfm3_base resolves one supported LFM3 dense target to its base
// geometry. A canonical `attn_q`, `attn_k` or `attn_v` target uses its row
// slice of a fused `blk.N.attn_qkv.weight` when that tensor is stored, and the
// separate projection otherwise. With valid LFM3 config metadata, a target in
// the wrong layer kind or outside the block count is rejected instead of
// loading a pair the forward pass would never apply.
@(private)
lora_resolve_lfm3_base :: proc(
	base: ^gguf.File,
	name: string,
	cfg: ^LFM3_Config,
	allocator: mem.Allocator,
) -> (
	rows, cols: int,
	failure: string,
) {
	if name == "output.weight" {
		if _, found := gguf.find_tensor(base, name); !found && cfg != nil {
			return 0, 0, fmt.aprintf(
				"LoRA target %q requires an explicit base output.weight; a tied LFM3 output is not mappable",
				name, allocator = allocator,
			)
		}
		return lora_resolve_matrix_base(base, name, allocator)
	}
	layer, suffix_at, has_layer := lora_layer_parts(name)
	if !has_layer {
		return 0, 0, fmt.aprintf("LoRA target %q is not a supported LFM3 target", name, allocator = allocator)
	}
	suffix := name[suffix_at:]
	if cfg != nil {
		if layer < 0 || layer >= cfg.block_count {
			return 0, 0, fmt.aprintf("LoRA target %q names layer %d outside the model", name, layer, allocator = allocator)
		}
		kind := lfm3_layer_kind(cfg, layer)
		switch suffix {
		case "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight":
			if kind == .ShortConv {
				return 0, 0, fmt.aprintf("LoRA target %q does not match an attention layer", name, allocator = allocator)
			}
		case "shortconv.in_proj.weight", "shortconv.out_proj.weight":
			if kind != .ShortConv {
				return 0, 0, fmt.aprintf("LoRA target %q does not match a ShortConv layer", name, allocator = allocator)
			}
		}
	}
	switch suffix {
	case "attn_q.weight", "attn_k.weight", "attn_v.weight":
		fused_buf: [LFM3_TENSOR_NAME_BYTES]u8
		fused_name := fmt.bprintf(fused_buf[:], "blk.%d.attn_qkv.weight", layer)
		if fused_info, fused_found := gguf.find_tensor(base, fused_name); fused_found {
			if cfg == nil {
				return 0, 0, fmt.aprintf(
					"LoRA target %q cannot resolve fused base %q without valid LFM3 metadata",
					name, fused_name, allocator = allocator,
				)
			}
			plan, plan_ok := lfm3_fused_qkv_plan(cfg, layer)
			if !plan_ok {
				return 0, 0, fmt.aprintf("LoRA target %q has invalid fused LFM3 QKV geometry", name, allocator = allocator)
			}
			view, view_err := tensor_view_of(base, fused_info)
			if view_err != .None {
				return 0, 0, fmt.aprintf(
					"LoRA target %q fused base %q is invalid: %s",
					name, fused_name, lfm3_error_string(view_err), allocator = allocator,
				)
			}
			total_rows := plan.q_rows + 2*plan.kv_rows
			if view.rows != total_rows || view.cols != plan.cols {
				return 0, 0, fmt.aprintf(
					"LoRA target %q fused base %q has %dx%d shape, expected %dx%d",
					name, fused_name, view.rows, view.cols, total_rows, plan.cols, allocator = allocator,
				)
			}
			slice_rows := plan.q_rows if suffix == "attn_q.weight" else plan.kv_rows
			return slice_rows, plan.cols, ""
		}
	}
	return lora_resolve_matrix_base(base, name, allocator)
}

// lora_qwen4_target_rejection_reason names the concrete limit for Qwen4
// tensors outside lora_target_supported. Canonical routed-expert targets use
// `expert_pairs` instead of the dense pair contract.
@(private)
lora_qwen4_target_rejection_reason :: proc(name: string) -> (reason: string, known: bool) {
	if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
		return "an embedding lookup, not a pre-activation linear projection", true
	}
	switch name {
	case "output_hc_norm.weight":
		return "an output hyper-connection norm parameter, not a linear projection", true
	}
	suffix, has_layer := lora_layer_suffix(name)
	if !has_layer {
		return "", false
	}
	switch suffix {
	case "ffn_gate_up_exps.weight":
		return "a fused gate/up routed-expert tensor; GGUF adapters must split it into canonical ffn_gate_exps.weight and ffn_up_exps.weight pairs", true
	case "ffn_gate_inp_shexp.weight":
		return "a one-row shared-expert gate projection; shared-gate LoRA is not implemented", true
	case "ple_conv1d.weight":
		return "the PLE depthwise convolution, not a linear projection", true
	case "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight":
		return "a PLE norm parameter, not a linear projection", true
	case "ssm_conv1d.weight":
		return "the recurrent depthwise convolution, not a linear projection", true
	case "ssm_a", "ssm_dt.bias":
		return "a recurrent state parameter, not a pre-activation linear projection", true
	case "hc_attn_norm.weight", "hc_ffn_norm.weight":
		return "a hyper-connection norm parameter, not a linear projection", true
	case "ssm_norm.weight":
		return "a recurrent state norm parameter, not a linear projection", true
	case "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight":
		return "a norm parameter, not a linear projection", true
	}
	if strings.has_prefix(suffix, "hc_") {
		if strings.contains(suffix, "norm") {
			return "a hyper-connection norm parameter, not a linear projection", true
		}
		if strings.contains(suffix, "state") {
			return "a hyper-connection state parameter, not a linear projection", true
		}
		if strings.contains(suffix, "conv") {
			return "a hyper-connection convolution, not a linear projection", true
		}
		return "a hyper-connection parameter; only HC down, inject, up, down_inject and output HC linear projections are supported", true
	}
	if strings.has_prefix(suffix, "nextn.") {
		return "part of the Qwen4 MTP draft block; target its supported linear projections", true
	}
	return "", false
}

@(private)
LoRA_Tensor_Bytes :: struct {
	dtype:    tensor.DType,
	elements: int,
	bytes:    []u8,
}

@(private)
lora_validate_tensor_bytes :: proc(
	file: ^gguf.File,
	info: ^gguf.Tensor,
	allocator: mem.Allocator,
) -> (
	validated: LoRA_Tensor_Bytes,
	failure: string,
) {
	dtype, supported := dtype_from_ggml(info.type)
	if !supported {
		return {}, fmt.aprintf("unsupported tensor type %v", info.type, allocator = allocator)
	}
	if !lora_dtype_has_exact_decoder(dtype) {
		return {}, fmt.aprintf("unsupported LoRA tensor dtype %v: no exact dense F32 decoder", dtype, allocator = allocator)
	}
	dims := gguf.tensor_dims(info)
	if len(dims) == 0 {
		return {}, strings.clone("tensor has no dimensions", allocator)
	}
	elements := 1
	for dim in dims {
		extent, extent_ok := lora_dim_to_int(dim)
		if !extent_ok {
			return {}, strings.clone("invalid tensor dimension", allocator)
		}
		next, mul_ok := lora_mul_ok(elements, extent)
		if !mul_ok {
			return {}, strings.clone("tensor element count overflows", allocator)
		}
		elements = next
	}
	block_elements := tensor.dtype_block_elements(dtype)
	block_bytes := tensor.dtype_block_bytes(dtype)
	if block_elements <= 0 || block_bytes <= 0 || u64(block_elements) > dims[0] ||
	   dims[0] % u64(block_elements) != 0 {
		return {}, strings.clone("tensor row is not a whole number of blocks", allocator)
	}
	if elements % block_elements != 0 {
		return {}, strings.clone("tensor element count is not a whole number of blocks", allocator)
	}
	expected_bytes, bytes_ok := lora_mul_ok(elements / block_elements, block_bytes)
	if !bytes_ok {
		return {}, strings.clone("tensor byte size overflows", allocator)
	}
	bytes, mapped := gguf.tensor_bytes(file, info)
	if !mapped {
		return {}, strings.clone("tensor is not memory mapped", allocator)
	}
	if elements <= 0 || len(bytes) != expected_bytes {
		return {}, strings.clone("tensor byte size does not match its shape", allocator)
	}
	return LoRA_Tensor_Bytes{dtype = dtype, elements = elements, bytes = bytes}, ""
}

@(private)
lora_decode_tensor :: proc(
	file: ^gguf.File,
	info: ^gguf.Tensor,
	allocator: mem.Allocator,
) -> (
	values: []f32,
	failure: string,
) {
	validated, validate_failure := lora_validate_tensor_bytes(file, info, allocator)
	if validate_failure != "" {
		return nil, validate_failure
	}
	allocated, alloc_err := make([]f32, validated.elements, allocator)
	if alloc_err != nil {
		return nil, strings.clone("out of memory", allocator)
	}
	if !lora_decode_dense_f32(validated.dtype, validated.bytes, allocated) {
		delete(allocated, allocator)
		return nil, fmt.aprintf("unsupported LoRA tensor dtype %v: no exact dense F32 decoder", validated.dtype, allocator = allocator)
	}
	return allocated, ""
}

@(private)
lora_dtype_has_exact_decoder :: proc(dtype: tensor.DType) -> bool {
	switch dtype {
	case .F32, .F16, .BF16, .Q8_0, .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q8_1, .Q2_K, .Q3_K,
	     .Q4_K, .Q5_K, .Q6_K, .Q8_K, .IQ4_XS, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S,
	     .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M, .TQ1_0, .TQ2_0, .MXFP4, .NVFP4, .Q1_0,
	     .Q2_0, .F8_E4M3:
		return true
	case .I32, .U32:
		return false
	}
	return false
}

// lora_decode_dense_f32 decodes one stored adapter operand into a dense F32
// buffer. Every supported dtype goes through its existing exact GGML decoder;
// dtypes without one, including integer storage, are rejected instead of being
// approximated.
@(private)
lora_decode_dense_f32 :: proc(dtype: tensor.DType, src: []u8, dst: []f32) -> bool {
	if int(dtype) >= len(tensor.DTYPE_BLOCKS) || !lora_dtype_has_exact_decoder(dtype) {
		return false
	}
	block_elements := tensor.dtype_block_elements(dtype)
	block_bytes := tensor.dtype_block_bytes(dtype)
	if block_elements <= 0 || block_bytes <= 0 || len(dst) % block_elements != 0 {
		return false
	}
	block_count := len(dst) / block_elements
	if block_count > max(int) / block_bytes || len(src) != block_count * block_bytes {
		return false
	}
	switch dtype {
	case .I32, .U32:
		return false
	case .F32:
		quant.dequantize_row_f32(slice.reinterpret([]f32, src), dst)
	case .F16:
		quant.dequantize_row_f16(slice.reinterpret([]u16, src), dst)
	case .BF16:
		quant.dequantize_row_bf16(slice.reinterpret([]u16, src), dst)
	case .Q8_0:
		quant.dequantize_row_q8_0(slice.reinterpret([]quant.Block_Q8_0, src), dst)
	case .Q4_0:
		for block, index in slice.reinterpret([]quant.Block_Q4_0, src) {
			values := quant.dequantize_q4_0(block)
			copy(dst[index*quant.QK8_0:], values[:])
		}
	case .Q4_1:
		for block, index in slice.reinterpret([]quant.Block_Q4_1, src) {
			values := quant.dequantize_q4_1(block)
			copy(dst[index*quant.QK8_0:], values[:])
		}
	case .Q5_0:
		for block, index in slice.reinterpret([]quant.Block_Q5_0, src) {
			values := quant.dequantize_q5_0(block)
			copy(dst[index*quant.QK8_0:], values[:])
		}
	case .Q5_1:
		for block, index in slice.reinterpret([]quant.Block_Q5_1, src) {
			values := quant.dequantize_q5_1(block)
			copy(dst[index*quant.QK8_0:], values[:])
		}
	case .Q8_1:
		for block, index in slice.reinterpret([]quant.Block_Q8_1, src) {
			values := quant.dequantize_q8_1(block)
			copy(dst[index*quant.QK8_0:], values[:])
		}
	case .Q2_K:
		for block, index in slice.reinterpret([]quant.Block_Q2_K, src) {
			values := quant.dequantize_q2_k(block)
			copy(dst[index*quant.QK_K:], values[:])
		}
	case .Q3_K:
		for block, index in slice.reinterpret([]quant.Block_Q3_K, src) {
			values := quant.dequantize_q3_k(block)
			copy(dst[index*quant.QK_K:], values[:])
		}
	case .Q4_K:
		quant.dequantize_row_q4_k(slice.reinterpret([]quant.Block_Q4_K, src), dst)
	case .Q5_K:
		quant.dequantize_row_q5_k(slice.reinterpret([]quant.Block_Q5_K, src), dst)
	case .Q6_K:
		quant.dequantize_row_q6_k(slice.reinterpret([]quant.Block_Q6_K, src), dst)
	case .Q8_K:
		quant.dequantize_row_q8_k(slice.reinterpret([]quant.Block_Q8_K, src), dst)
	case .IQ4_XS:
		quant.dequantize_row_iq4_xs(slice.reinterpret([]quant.Block_IQ4_XS, src), dst)
	case .IQ4_NL:
		quant.dequantize_row_iq4_nl(slice.reinterpret([]quant.Block_IQ4_NL, src), dst)
	case .IQ2_XXS:
		quant.dequantize_row_iq2_xxs(slice.reinterpret([]quant.Block_IQ2_XXS, src), dst)
	case .IQ2_XS:
		quant.dequantize_row_iq2_xs(slice.reinterpret([]quant.Block_IQ2_XS, src), dst)
	case .IQ2_S:
		quant.dequantize_row_iq2_s(slice.reinterpret([]quant.Block_IQ2_S, src), dst)
	case .IQ3_XXS:
		quant.dequantize_row_iq3_xxs(slice.reinterpret([]quant.Block_IQ3_XXS, src), dst)
	case .IQ3_S:
		quant.dequantize_row_iq3_s(slice.reinterpret([]quant.Block_IQ3_S, src), dst)
	case .IQ1_S:
		quant.dequantize_row_iq1_s(slice.reinterpret([]quant.Block_IQ1_S, src), dst)
	case .IQ1_M:
		quant.dequantize_row_iq1_m(slice.reinterpret([]quant.Block_IQ1_M, src), dst)
	case .TQ1_0:
		for block, index in slice.reinterpret([]quant.Block_TQ1_0, src) {
			values := quant.dequantize_tq1_0(block)
			copy(dst[index*quant.QK_K:], values[:])
		}
	case .TQ2_0:
		for block, index in slice.reinterpret([]quant.Block_TQ2_0, src) {
			values := quant.dequantize_tq2_0(block)
			copy(dst[index*quant.QK_K:], values[:])
		}
	case .MXFP4:
		for block, index in slice.reinterpret([]quant.Block_MXFP4, src) {
			values := quant.dequantize_mxfp4(block)
			copy(dst[index*32:], values[:])
		}
	case .NVFP4:
		for block, index in slice.reinterpret([]quant.Block_NVFP4, src) {
			values := quant.dequantize_nvfp4(block)
			copy(dst[index*64:], values[:])
		}
	case .Q1_0:
		for block, index in slice.reinterpret([]quant.Block_Q1_0, src) {
			values := quant.dequantize_q1_0(block)
			copy(dst[index*128:], values[:])
		}
	case .Q2_0:
		for block, index in slice.reinterpret([]quant.Block_Q2_0, src) {
			values := quant.dequantize_q2_0(block)
			copy(dst[index*64:], values[:])
		}
	case .F8_E4M3:
		for byte, index in src {
			dst[index] = quant.f8_e4m3_to_f32(byte)
		}
	case:
		return false
	}
	return true
}

// lora_apply_view adds the adapter delta for `view` to `dst`, where `dst` and
// `src` hold `count` token-major rows. A missing adapter or a tensor the
// adapter does not target is a no-op.
lora_apply_view :: proc(
	adapter: ^LoRA_Adapter,
	dst, src: []f32,
	view: Tensor_View,
	count: int,
) {
	if adapter == nil || view.info == nil || count <= 0 {
		return
	}
	pair, found := adapter.pairs[view.info.name]
	if !found {
		return
	}
	lora_apply_pair(adapter, pair, dst, src, count)
}

// lora_apply_pair adds `user_scale * scale * B * (A * x)` for each token row.
lora_apply_pair :: proc(
	adapter: ^LoRA_Adapter,
	pair: LoRA_Pair,
	dst, src: []f32,
	count: int,
) {
	lora_apply_pair_strided(adapter, pair, dst, 0, pair.rows, src, pair.cols, count)
}

// lora_apply_pair_strided adds `user_scale * scale * B * (A * x)` for each
// token row into a row slice of `dst`. `dst_row_offset` is the first output
// row within each `dst_row_stride`-wide token row, and `src_row_stride` is the
// source token stride. This supports split HC target deltas mapped onto a
// fused down+inject base matrix.
lora_apply_pair_strided :: proc(
	adapter: ^LoRA_Adapter,
	pair: LoRA_Pair,
	dst: []f32,
	dst_row_offset, dst_row_stride: int,
	src: []f32,
	src_row_stride: int,
	count: int,
) {
	if adapter == nil || count <= 0 || pair.rank <= 0 || pair.rows <= 0 || pair.cols <= 0 {
		return
	}
	ensure(pair.rank <= max(int)/pair.cols, "LoRA A dimensions overflow")
	ensure(pair.rows <= max(int)/pair.rank, "LoRA B dimensions overflow")
	a_count := pair.rank*pair.cols
	b_count := pair.rows*pair.rank
	ensure(len(pair.a) >= a_count, "LoRA A operand is too short")
	ensure(len(pair.b) >= b_count, "LoRA B operand is too short")
	ensure(
		dst_row_stride >= pair.rows && dst_row_offset >= 0 && dst_row_offset <= dst_row_stride-pair.rows,
		"LoRA destination slice is outside its row stride",
	)
	ensure(src_row_stride >= pair.cols, "LoRA source row stride is too small")
	ensure(count <= max(int)/dst_row_stride && count <= max(int)/src_row_stride, "LoRA token count overflows")
	last_dst := (count-1)*dst_row_stride + dst_row_offset + pair.rows
	last_src := (count-1)*src_row_stride + pair.cols
	ensure(len(dst) >= last_dst, "LoRA destination is too small")
	ensure(len(src) >= last_src, "LoRA source is too short")
	scale := pair.scale * adapter.user_scale
	if scale == 0 || math.is_nan(scale) || math.is_inf(scale) {
		return
	}
	stack: [512]f32
	tmp: []f32
	if pair.rank <= len(stack) {
		tmp = stack[:pair.rank]
	} else {
		allocated, alloc_err := make([]f32, pair.rank)
		if alloc_err != nil {
			return
		}
		defer delete(allocated)
		tmp = allocated
	}
	for token in 0 ..< count {
		x := src[token*src_row_stride:][:pair.cols]
		y := dst[token*dst_row_stride+dst_row_offset:][:pair.rows]
		for r in 0 ..< pair.rank {
			row := pair.a[r*pair.cols:][:pair.cols]
			tmp[r] = quant.vec_dot_f32(row, x)
		}
		for row_index in 0 ..< pair.rows {
			row := pair.b[row_index*pair.rank:][:pair.rank]
			y[row_index] += scale * quant.vec_dot_f32(row, tmp)
		}
	}
}
