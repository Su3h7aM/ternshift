package model

import "core:fmt"
import cpu "../cpu"
import "../quant"
import tensor "../tensor"
import "../vk"

// Backend_Request is the backend a caller asks for. `Auto` takes Vulkan when
// every weight has a Vulkan kernel and falls back to the CPU otherwise; `Vulkan`
// and `Cpu` never fall back.
Backend_Request :: enum u8 {
	Auto,
	Vulkan,
	Cpu,
}

// Backend is the backend a selection settled on. `None` means the request cannot
// be met and `Backend_Decision.gap` says why.
Backend :: enum u8 {
	None,
	Vulkan,
	Cpu,
}

// Weight_Gap_Reason names why a tensor blocks a backend.
Weight_Gap_Reason :: enum u8 {
	None,
	// No_Kernel means the backend has no kernel for the tensor's dtype.
	No_Kernel,
}

// Weight_Gap is the first tensor that blocks a backend. `layer` is -1 for a
// tensor that belongs to the whole model. `role` is a GGUF role name, never an
// allocation, so a gap is plain data.
Weight_Gap :: struct {
	reason: Weight_Gap_Reason,
	layer:  int,
	role:   string,
	dtype:  tensor.DType,
}

// Backend_Check is the result of scanning a model's weights for one backend.
// `count` is the number of blocking tensors and `first` the first of them in
// file order. A zero `count` means every weight is legal on that backend.
Backend_Check :: struct {
	count: int,
	first: Weight_Gap,
}

// Backend_Decision is what `lfm3_backend_select` returns. `fallback` is true when
// `Auto` wanted Vulkan but chose the CPU; `vulkan` then holds the Vulkan gaps
// that caused it. When `backend` is `None`, the check of the backend that
// rejected the request holds a nonzero `count`.
Backend_Decision :: struct {
	backend:  Backend,
	fallback: bool,
	vulkan:   Backend_Check,
	cpu:      Backend_Check,
}

weight_dtype_cpu_supported :: cpu.weight_dtype_supported

inkling2_vk_cache_type :: proc(dtype: quant.KV_Cache_Type) -> quant.KV_Cache_Type {
	#partial switch dtype {
	case .Auto: return .F16
	case .F16, .F32, .Q8_0, .Q4_0: return dtype
	}
	return .Auto
}

inkling2_backend_select :: proc(request: Backend_Request, weights: ^Inkling2_Weights = nil, caps: ^vk.Device_Caps = nil,
	cache_type_k: quant.KV_Cache_Type = .Auto, cache_type_v: quant.KV_Cache_Type = .Auto) -> Backend_Decision {
	gap := Backend_Check{count = 1, first = {reason = .No_Kernel, layer = -1, role = "Inkling2 geometry"}}
	cpu_gap: Backend_Check
	for dtype in ([2]quant.KV_Cache_Type{cache_type_k, cache_type_v}) {
		if dtype != .Auto && dtype != .F32 {
			cpu_gap = {count = 1, first = {reason = .No_Kernel, layer = -1, role = "Inkling2 CPU cache requires f32"}}
		}
	}
	if weights != nil {
		cfg := &weights.cfg
		valid := len(weights.layers) > 0 && cfg.block_size > 0 && (len(weights.layers)+cfg.block_size-1)/cfg.block_size < 128 &&
		         cfg.conv >= 2 && cfg.conv <= 8 && cfg.experts > 0 && cfg.experts <= 256 && cfg.width > 0 &&
		         cfg.width%4 == 0 && cfg.rank%4 == 0 && cfg.relative > 0 && cfg.relative <= 256 && cfg.relative%4 == 0
		max_rows := max(cfg.n_vocab_unpadded, cfg.width, cfg.rank)
		max_slots, max_routes := 0, 0
		for &layer in weights.layers {
			valid = valid && layer.heads > 0 && layer.kv_heads > 0 && layer.heads%layer.kv_heads == 0 &&
			        layer.used > 0 && layer.used <= min(64, cfg.experts) && layer.dim > 0 &&
			        layer.dim <= 128 && layer.dim%4 == 0 && layer.hidden > 0 && layer.hidden%4 == 0 &&
			        quant.kv_device_row_bytes(inkling2_vk_cache_type(cache_type_k), layer.dim) > 0 &&
			        quant.kv_device_row_bytes(inkling2_vk_cache_type(cache_type_v), layer.dim) > 0
			max_rows = max(max_rows, 2*layer.hidden, layer.heads*max(layer.dim, cfg.relative), layer.kv_heads*cfg.conv)
			max_slots = max(max_slots, 2*layer.heads+layer.kv_heads)
			max_routes = max(max_routes, layer.used)
			if caps != nil {
				valid = valid && 2*ink_vk_tile_stride(&layer, cfg) <= int(caps.max_compute_workgroup_count[0])
			}
		}
		if caps != nil {
			valid = valid && caps.timeline_semaphore && caps.max_push_constants_size >= 72 &&
			        min(caps.max_compute_workgroup_invocations, caps.max_compute_workgroup_size[0]) >= 512 &&
			        caps.max_compute_shared_memory_size >= 49152 &&
			        max((max_rows+3)/4, INKLING2_VK_PREFILL_CHUNK*max_slots) <= int(caps.max_compute_workgroup_count[0]) &&
			        INKLING2_VK_PREFILL_CHUNK*max_routes <= int(caps.max_compute_workgroup_count[1]) &&
			        vk.inference_device_issue(caps, u64(len(weights.output.data))+16) == ""
		}
		if valid {
			gap = {}
		}
	}
	return backend_select_from_checks(request, gap, cpu_gap)
}

@(private = "file")
Lfm3_Matrix_Visitor :: proc(user: rawptr, layer: int, name: string, view: Tensor_View)

// lfm3_visit_matrices calls `visit` once per LFM3 matrix a backend multiplies, in
// file order. Norms, the ShortConv kernel and the RoPE factors are F32 vectors
// every backend reads directly, so they are not matrices here.
@(private)
lfm3_visit_matrices :: proc(weights: ^LFM3_Weights, user: rawptr, visit: Lfm3_Matrix_Visitor) {
	visit(user, -1, "token_embd", weights.token_embd)
	for &layer, index in weights.layers {
		visit(user, index, "ffn_gate", layer.ffn_gate)
		visit(user, index, "ffn_up", layer.ffn_up)
		visit(user, index, "ffn_down", layer.ffn_down)
		switch layer.kind {
		case .ShortConv:
			visit(user, index, "shortconv_in_proj", layer.shortconv_in_proj)
			visit(user, index, "shortconv_out_proj", layer.shortconv_out_proj)
		case .Full_Attn, .SWA_Attn:
			visit(user, index, "attn_q", layer.attn_q)
			visit(user, index, "attn_k", layer.attn_k)
			visit(user, index, "attn_v", layer.attn_v)
			visit(user, index, "attn_gate", layer.attn_gate)
			visit(user, index, "attn_output", layer.attn_output)
		}
	}
	// A tied output is the token embedding, already visited above.
	if !weights.output_tied {
		visit(user, -1, "output", weights.output)
	}
}

@(private = "file")
Lfm3_Check_State :: struct {
	check:     ^Backend_Check,
	supported: proc(dtype: tensor.DType) -> bool,
}

@(private = "file")
lfm3_check_visit :: proc(user: rawptr, layer: int, name: string, view: Tensor_View) {
	state := (^Lfm3_Check_State)(user)
	if view.info == nil {
		return
	}
	if state.supported(view.dtype) {
		return
	}
	if state.check.count == 0 {
		state.check.first = {reason = .No_Kernel, layer = layer, role = name, dtype = view.dtype}
	}
	state.check.count += 1
}

@(private)
lfm3_vk_dtype_supported :: proc(dtype: tensor.DType) -> bool {
	_, supported := lfm3_vk_kernel(dtype)
	return supported
}

lfm3_vk_weights_check :: proc(weights: ^LFM3_Weights) -> (check: Backend_Check) {
	ensure(weights != nil, "weights must not be nil")
	state := Lfm3_Check_State{check = &check, supported = lfm3_vk_dtype_supported}
	lfm3_visit_matrices(weights, &state, lfm3_check_visit)
	return
}

// lfm3_cpu_weights_check scans an LFM3 model for tensors the CPU backend cannot
// run.
lfm3_cpu_weights_check :: proc(weights: ^LFM3_Weights) -> (check: Backend_Check) {
	ensure(weights != nil, "weights must not be nil")
	state := Lfm3_Check_State{check = &check, supported = weight_dtype_cpu_supported}
	lfm3_visit_matrices(weights, &state, lfm3_check_visit)
	return
}

// lfm3_backend_select picks the backend for an LFM3 model. The weights are used
// exactly as stored: a model with a dtype the Vulkan executor has no kernel for
// runs on the CPU unchanged, never converted to a type the GPU does handle.
lfm3_backend_select :: proc(weights: ^LFM3_Weights, request: Backend_Request) -> (decision: Backend_Decision) {
	return backend_select_from_checks(request, lfm3_vk_weights_check(weights), lfm3_cpu_weights_check(weights))
}

// backend_select_from_checks is the selection rule, separate from the weight scan
// so it applies to every model family and tests it with synthetic checks.
backend_select_from_checks :: proc(request: Backend_Request, vulkan, cpu: Backend_Check) -> (decision: Backend_Decision) {
	decision = {vulkan = vulkan, cpu = cpu}
	switch request {
	case .Vulkan:
		decision.backend = vulkan.count == 0 ? .Vulkan : .None
	case .Cpu:
		decision.backend = cpu.count == 0 ? .Cpu : .None
	case .Auto:
		if vulkan.count == 0 {
			decision.backend = .Vulkan
		} else if cpu.count == 0 {
			decision.backend = .Cpu
			decision.fallback = true
		}
	}
	return
}

// weight_gap_string describes one blocking tensor. It allocates from
// `context.temp_allocator`.
weight_gap_string :: proc(gap: Weight_Gap) -> string {
	where_ := "the model"
	if gap.layer >= 0 {
		where_ = fmt.tprintf("layer %d", gap.layer)
	}
	switch gap.reason {
	case .None:
		return "no blocking tensor"
	case .No_Kernel:
		return fmt.tprintf("%s %s is stored as %s", where_, gap.role, tensor.dtype_name(gap.dtype))
	}
	return "unknown blocking tensor"
}

// backend_check_string names the first blocking tensor and how many more there
// are. It allocates from `context.temp_allocator`.
backend_check_string :: proc(check: Backend_Check) -> string {
	if check.count == 0 {
		return "no blocking tensor"
	}
	if check.count == 1 {
		return weight_gap_string(check.first)
	}
	return fmt.tprintf("%s, and %d more", weight_gap_string(check.first), check.count - 1)
}

// backend_vulkan_blocked_string is the diagnostic for a model the Vulkan backend
// cannot run: the blocking tensors, then the way out. It allocates from
// `context.temp_allocator`.
backend_vulkan_blocked_string :: proc(check: Backend_Check) -> string {
	return fmt.tprintf("no Vulkan kernel for the stored weights (%s)", backend_check_string(check))
}

// backend_decision_string is the one-line explanation a caller prints when it
// falls back or fails. It returns "" for a plain selection that needs no
// explanation. It allocates from `context.temp_allocator`.
backend_decision_string :: proc(decision: Backend_Decision, request: Backend_Request) -> string {
	switch {
	case decision.fallback:
		return fmt.tprintf(
			"%s; running on the CPU with the weights as stored",
			backend_vulkan_blocked_string(decision.vulkan),
		)
	case decision.backend == .None && request == .Vulkan:
		return backend_vulkan_blocked_string(decision.vulkan)
	case decision.backend == .None && request == .Cpu:
		return fmt.tprintf("no CPU kernel for the stored weights (%s)", backend_check_string(decision.cpu))
	case decision.backend == .None:
		return fmt.tprintf(
			"neither backend can run the stored weights (Vulkan: %s; CPU: %s)",
			backend_check_string(decision.vulkan),
			backend_check_string(decision.cpu),
		)
	}
	return ""
}

// qwen4_vk_expert_check scans the routed-expert matrices of a Qwen4 model for a
// dtype the hybrid Vulkan executor has no kernel for. It explains an
// `Unsupported_Weights` failure; it does not cover geometry limits, which
// `qwen4_vk_hybrid_weights_supported` still decides.
qwen4_vk_expert_check :: proc(weights: ^Qwen4_Weights) -> (check: Backend_Check) {
	ensure(weights != nil, "weights must not be nil")
	for &block, index in weights.blocks {
		entries := [3]struct {
			name: string,
			view: Tensor_View,
		}{{"ffn_gate_exps", block.ffn_gate_exps}, {"ffn_up_exps", block.ffn_up_exps}, {"ffn_down_exps", block.ffn_down_exps}}
		for entry in entries {
			if entry.view.info == nil {
				continue
			}
			_, supported := qwen4_vk_hybrid_dtype_kernel(entry.view.dtype)
			if supported {
				continue
			}
			if check.count == 0 {
				check.first = {reason = .No_Kernel, layer = index, role = entry.name, dtype = entry.view.dtype}
			}
			check.count += 1
		}
	}
	return
}
