package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:strings"
import cpu "../cpu"
import "../tensor"
import "../vk"

// Qwen4 Vulkan LoRA slice.
//
// The GPU slice covers the dense per-block projections listed by
// `Qwen4_LoRA_Target`, the rank-3 routed-expert projections listed by
// `Qwen4_LoRA_Expert_Target`, the linear MoE router and the global
// `output.weight` head. Targets are mapped by `[layer][target]` at activation
// time, so dispatch never parses tensor names and cannot silently apply a delta
// to an unsupported projection. Qwen4 HC linear projections (including the
// fused down+inject matrices, their split views and the output HC head) are
// supported; HC/PLE norms, recurrent states, convolutions, norms, token
// embeddings and the MTP block's non-linear parameters are rejected before any
// device state changes. The three MTP head projections (`nextn.eh_proj`,
// `nextn.hc_head_down` and `nextn.hc_head_up`) run from the same runtime.
// The router delta is applied to the F32 logits before softmax/top-k on the GPU,
// and the same decoded operands are kept on the host for the exact host-route
// fallback.
//
// Adapter operands stay in their stored F32/F16/BF16/Q4_K/Q8_0 dtype. A/B bytes are kept
// together in one immutable device storage buffer beside a rank scratch buffer;
// each delta runs through the generic `lora_delta_dispatch` helper, which
// supplies the two compute barriers and the whole-buffer push descriptors.
// Routed-expert adapters keep one dedicated immutable device buffer per expert
// (A followed by aligned B) so selecting one expert never binds or reads
// another expert's operand tile.

QWEN4_LORA_TARGET_COUNT :: len(QWEN4_LORA_SUFFIXES)
QWEN4_LORA_EXPERT_TARGET_COUNT :: len(QWEN4_LORA_EXPERT_SUFFIXES)

Qwen4_LoRA_Expert_Target :: enum u8 {
	Gate,
	Up,
	Down,
}

@(private = "file", rodata)
QWEN4_LORA_EXPERT_SUFFIXES := [Qwen4_LoRA_Expert_Target]string {
	.Gate = "ffn_gate_exps.weight",
	.Up   = "ffn_up_exps.weight",
	.Down = "ffn_down_exps.weight",
}

qwen4_lora_expert_target_suffix :: proc(target: Qwen4_LoRA_Expert_Target) -> string {
	if int(target) >= QWEN4_LORA_EXPERT_TARGET_COUNT {
		return ""
	}
	return QWEN4_LORA_EXPERT_SUFFIXES[target]
}

qwen4_lora_expert_target_from_suffix :: proc(suffix: string) -> (target: Qwen4_LoRA_Expert_Target, ok: bool) {
	for name, candidate in QWEN4_LORA_EXPERT_SUFFIXES {
		if name == suffix {
			return candidate, true
		}
	}
	return {}, false
}

Qwen4_LoRA_Target :: enum u8 {
	Attn_Qkv_Gate,
	Ssm_Beta_Alpha,
	Ssm_Out,
	Attn_Q,
	Attn_K,
	Attn_V,
	Attn_Output,
	Indexer_Q,
	Indexer_K,
	Ple_Key,
	Ple_Value,
	Ffn_Gate_Shexp,
	Ffn_Up_Shexp,
	Ffn_Down_Shexp,
	Ffn_Gate_Inp,
	Hc_Attn_Down,
	Hc_Attn_Inject,
	Hc_Attn_Down_Inject,
	Hc_Attn_Up,
	Hc_Ffn_Down,
	Hc_Ffn_Inject,
	Hc_Ffn_Down_Inject,
	Hc_Ffn_Up,
}

@(private = "file", rodata)
QWEN4_LORA_SUFFIXES := [Qwen4_LoRA_Target]string {
	.Attn_Qkv_Gate       = "attn_qkv_gate.weight",
	.Ssm_Beta_Alpha      = "ssm_beta_alpha.weight",
	.Ssm_Out             = "ssm_out.weight",
	.Attn_Q              = "attn_q.weight",
	.Attn_K              = "attn_k.weight",
	.Attn_V              = "attn_v.weight",
	.Attn_Output         = "attn_output.weight",
	.Indexer_Q           = "indexer.q_proj.weight",
	.Indexer_K           = "indexer.k_proj.weight",
	.Ple_Key             = "ple_key.weight",
	.Ple_Value           = "ple_value.weight",
	.Ffn_Gate_Shexp      = "ffn_gate_shexp.weight",
	.Ffn_Up_Shexp        = "ffn_up_shexp.weight",
	.Ffn_Down_Shexp      = "ffn_down_shexp.weight",
	.Ffn_Gate_Inp        = "ffn_gate_inp.weight",
	.Hc_Attn_Down        = "hc_attn_down.weight",
	.Hc_Attn_Inject      = "hc_attn_inject.weight",
	.Hc_Attn_Down_Inject = "hc_attn_down_inject.weight",
	.Hc_Attn_Up          = "hc_attn_up.weight",
	.Hc_Ffn_Down         = "hc_ffn_down.weight",
	.Hc_Ffn_Inject       = "hc_ffn_inject.weight",
	.Hc_Ffn_Down_Inject  = "hc_ffn_down_inject.weight",
	.Hc_Ffn_Up           = "hc_ffn_up.weight",
}

qwen4_lora_target_suffix :: proc(target: Qwen4_LoRA_Target) -> string {
	if int(target) >= QWEN4_LORA_TARGET_COUNT {
		return ""
	}
	return QWEN4_LORA_SUFFIXES[target]
}

qwen4_lora_target_from_suffix :: proc(suffix: string) -> (target: Qwen4_LoRA_Target, ok: bool) {
	for name, candidate in QWEN4_LORA_SUFFIXES {
		if name == suffix {
			return candidate, true
		}
	}
	return {}, false
}

qwen4_lora_target_supported_for_kind :: proc(kind: Qwen4_Block_Kind, target: Qwen4_LoRA_Target) -> bool {
	switch target {
	case .Attn_Qkv_Gate, .Ssm_Beta_Alpha, .Ssm_Out:
		return kind == .Recurrent
	case .Attn_Q, .Attn_K, .Attn_V, .Attn_Output, .Indexer_Q, .Indexer_K:
		return kind == .Full_Attention
	case .Ple_Key, .Ple_Value, .Ffn_Gate_Shexp, .Ffn_Up_Shexp, .Ffn_Down_Shexp, .Ffn_Gate_Inp,
	     .Hc_Attn_Down, .Hc_Attn_Inject, .Hc_Attn_Down_Inject, .Hc_Attn_Up,
	     .Hc_Ffn_Down, .Hc_Ffn_Inject, .Hc_Ffn_Down_Inject, .Hc_Ffn_Up:
		return kind == .Recurrent || kind == .Full_Attention
	}
	return false
}

@(private)
qwen4_lora_split_layer_name :: proc(name: string) -> (layer: int, suffix: string, ok: bool) {
	if !strings.has_prefix(name, "blk.") {
		return 0, "", false
	}
	index := 4
	digits := 0
	for index < len(name) && name[index] >= '0' && name[index] <= '9' {
		if layer > (max(int)-9)/10 {
			return 0, "", false
		}
		layer = layer*10+int(name[index]-'0')
		index += 1
		digits += 1
	}
	if digits == 0 || index >= len(name) || name[index] != '.' {
		return 0, "", false
	}
	return layer, name[index+1:], true
}

qwen4_lora_parse_target_name :: proc(name: string) -> (layer: int, target: Qwen4_LoRA_Target, ok: bool) {
	parsed_layer, suffix, split_ok := qwen4_lora_split_layer_name(name)
	if !split_ok {
		return 0, {}, false
	}
	parsed, target_ok := qwen4_lora_target_from_suffix(suffix)
	if !target_ok {
		return 0, {}, false
	}
	return parsed_layer, parsed, true
}

@(private)
qwen4_lora_hc_split_view :: proc(base: Tensor_View, low_rank: int, inject: bool) -> Tensor_View {
	if base.rows <= 0 || base.cols <= 0 || low_rank <= 0 || low_rank >= base.rows {
		return {}
	}
	view := base
	if inject {
		view.rows = base.rows-low_rank
	} else {
		view.rows = low_rank
	}
	return view
}

@(private)
qwen4_lora_target_view :: proc(block: ^Qwen4_Block_Weights, target: Qwen4_LoRA_Target) -> Tensor_View {
	switch target {
	case .Attn_Qkv_Gate:
		return block.attn_qkv_gate
	case .Ssm_Beta_Alpha:
		return block.ssm_beta_alpha
	case .Ssm_Out:
		return block.ssm_out
	case .Attn_Q:
		return block.attn_q
	case .Attn_K:
		return block.attn_k
	case .Attn_V:
		return block.attn_v
	case .Attn_Output:
		return block.attn_output
	case .Indexer_Q:
		return block.indexer_q_proj
	case .Indexer_K:
		return block.indexer_k_proj
	case .Ple_Key:
		return block.ple_key
	case .Ple_Value:
		return block.ple_value
	case .Ffn_Gate_Shexp:
		return block.ffn_gate_shexp
	case .Ffn_Up_Shexp:
		return block.ffn_up_shexp
	case .Ffn_Down_Shexp:
		return block.ffn_down_shexp
	case .Ffn_Gate_Inp:
		return block.ffn_gate_inp
	case .Hc_Attn_Down:
		return qwen4_lora_hc_split_view(block.hc_attn_down_inject, block.hc_attn_up.cols, false)
	case .Hc_Attn_Inject:
		return qwen4_lora_hc_split_view(block.hc_attn_down_inject, block.hc_attn_up.cols, true)
	case .Hc_Attn_Down_Inject:
		return block.hc_attn_down_inject
	case .Hc_Attn_Up:
		return block.hc_attn_up
	case .Hc_Ffn_Down:
		return qwen4_lora_hc_split_view(block.hc_ffn_down_inject, block.hc_ffn_up.cols, false)
	case .Hc_Ffn_Inject:
		return qwen4_lora_hc_split_view(block.hc_ffn_down_inject, block.hc_ffn_up.cols, true)
	case .Hc_Ffn_Down_Inject:
		return block.hc_ffn_down_inject
	case .Hc_Ffn_Up:
		return block.hc_ffn_up
	}
	return {}
}

@(private)
qwen4_lora_dtype_format :: proc(dtype: tensor.DType) -> (format: vk.LoRA_Delta_Format, ok: bool) {
	return lora_operand_format(dtype)
}

@(private)
qwen4_lora_format_index :: proc(format: vk.LoRA_Delta_Format) -> int {
	return int(format)
}

@(private)
Qwen4_Vk_LoRA_Entry :: struct {
	active:   bool,
	rank:     int,
	rows:     int,
	cols:     int,
	scale:    f32,
	a_offset: u32,
	b_offset: u32,
	a_format: vk.LoRA_Delta_Format,
	b_format: vk.LoRA_Delta_Format,
}

@(private)
Qwen4_Vk_LoRA_Expert_Entry :: struct {
	active:        bool,
	rank:          int,
	rows:          int,
	cols:          int,
	scale:         f32,
	a_offset:      u32,
	b_offset:      u32,
	a_format:      vk.LoRA_Delta_Format,
	b_format:      vk.LoRA_Delta_Format,
	storage:       vk.Buffer,
}

@(private)
Qwen4_Vk_LoRA_Expert_Table :: struct {
	entries: []Qwen4_Vk_LoRA_Expert_Entry,
}

@(private)
Qwen4_Vk_LoRA_Layer :: struct {
	targets: [QWEN4_LORA_TARGET_COUNT]Qwen4_Vk_LoRA_Entry,
	experts: [QWEN4_LORA_EXPERT_TARGET_COUNT]Qwen4_Vk_LoRA_Expert_Table,
}

@(private)
Qwen4_Vk_LoRA_Host_Router :: struct {
	active: bool,
	rank:   int,
	rows:   int,
	cols:   int,
	scale:  f32,
	a:      []f32,
	b:      []f32,
}

Qwen4_Vk_LoRA_Runtime :: struct {
	ctx:              ^vk.Compute_Context,
	allocator:        mem.Allocator,
	pipeline_a:       [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	pipeline_b:       [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	pipeline_b_indexed: [vk.LORA_DELTA_FORMAT_COUNT]vk.Compute_Pipeline,
	pipelines_loaded: bool,
	// generation changes on every successful adapter swap or clear so caches
	// built from these operands (the MTP KV cache) can reject stale reuse.
	generation:       u64,
	storage:          vk.Buffer,
	tmp:              vk.Buffer,
	tmp_tokens:       int,
	tmp_rank:         int,
	user_scale:       f32,
	layers:           []Qwen4_Vk_LoRA_Layer,
	host_routers:     []Qwen4_Vk_LoRA_Host_Router,
	output:           Qwen4_Vk_LoRA_Entry,
	output_hc_down:   Qwen4_Vk_LoRA_Entry,
	output_hc_up:     Qwen4_Vk_LoRA_Entry,
	mtp:              Qwen4_Vk_LoRA_Mtp,
	pair_count:       int,
	host_gate:        []f32,
	host_up:          []f32,
	host_swiglu:      []f32,
	host_down:        []f32,
	host_adapter:     LoRA_Adapter,
}

qwen4_vk_lora_active :: proc(rt: ^Qwen4_Vk_LoRA_Runtime) -> bool {
	return rt != nil && rt.pair_count > 0 && len(rt.layers) > 0
}

// qwen4_vk_lora_trunk_active reports whether any active target changes the
// trunk forward (dense block, routed expert, router or output head). An
// adapter that only targets the MTP head leaves the trunk graphs intact.
qwen4_vk_lora_trunk_active :: proc(rt: ^Qwen4_Vk_LoRA_Runtime) -> bool {
	if !qwen4_vk_lora_active(rt) {
		return false
	}
	if rt.output.active || rt.output_hc_down.active || rt.output_hc_up.active {
		return true
	}
	for &layer in rt.layers {
		for &entry in layer.targets {
			if entry.active {
				return true
			}
		}
		for &table in layer.experts {
			if table.entries == nil {
				continue
			}
			for &entry in table.entries {
				if entry.active {
					return true
				}
			}
		}
	}
	for &router in rt.host_routers {
		if router.active {
			return true
		}
	}
	return false
}

qwen4_vk_lora_entry :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	layer: int,
	target: Qwen4_LoRA_Target,
) -> ^Qwen4_Vk_LoRA_Entry {
	if rt == nil || layer < 0 || layer >= len(rt.layers) {
		return nil
	}
	return &rt.layers[layer].targets[int(target)]
}

qwen4_vk_lora_target_active :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	layer: int,
	target: Qwen4_LoRA_Target,
) -> bool {
	if !qwen4_vk_lora_active(rt) {
		return false
	}
	entry := qwen4_vk_lora_entry(rt, layer, target)
	return entry != nil && entry.active
}

qwen4_vk_lora_output_active :: proc(rt: ^Qwen4_Vk_LoRA_Runtime) -> bool {
	return qwen4_vk_lora_active(rt) && rt.output.active
}

qwen4_vk_lora_output_hc_down_active :: proc(rt: ^Qwen4_Vk_LoRA_Runtime) -> bool {
	return qwen4_vk_lora_active(rt) && rt.output_hc_down.active
}

qwen4_vk_lora_output_hc_up_active :: proc(rt: ^Qwen4_Vk_LoRA_Runtime) -> bool {
	return qwen4_vk_lora_active(rt) && rt.output_hc_up.active
}

Qwen4_Vk_LoRA_Output_HC :: enum u8 {
	Down,
	Up,
}

qwen4_vk_lora_output_hc_active :: proc(rt: ^Qwen4_Vk_LoRA_Runtime, which: Qwen4_Vk_LoRA_Output_HC) -> bool {
	#partial switch which {
	case .Down:
		return qwen4_vk_lora_output_hc_down_active(rt)
	case .Up:
		return qwen4_vk_lora_output_hc_up_active(rt)
	}
	return false
}

qwen4_vk_lora_expert_entry :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	layer: int,
	target: Qwen4_LoRA_Expert_Target,
	expert: int,
) -> ^Qwen4_Vk_LoRA_Expert_Entry {
	if rt == nil || layer < 0 || layer >= len(rt.layers) || int(target) >= QWEN4_LORA_EXPERT_TARGET_COUNT {
		return nil
	}
	table := &rt.layers[layer].experts[int(target)]
	if table.entries == nil || expert < 0 || expert >= len(table.entries) {
		return nil
	}
	return &table.entries[expert]
}

qwen4_vk_lora_expert_active :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	layer: int,
	target: Qwen4_LoRA_Expert_Target,
) -> bool {
	if !qwen4_vk_lora_active(rt) || layer < 0 || layer >= len(rt.layers) {
		return false
	}
	table := &rt.layers[layer].experts[int(target)]
	if table.entries == nil {
		return false
	}
	for &entry in table.entries {
		if entry.active {
			return true
		}
	}
	return false
}

qwen4_vk_lora_layer_expert_active :: proc(rt: ^Qwen4_Vk_LoRA_Runtime, layer: int) -> bool {
	if !qwen4_vk_lora_active(rt) || layer < 0 || layer >= len(rt.layers) {
		return false
	}
	for target in Qwen4_LoRA_Expert_Target {
		table := &rt.layers[layer].experts[int(target)]
		if table.entries != nil {
			for &entry in table.entries {
				if entry.active {
					return true
				}
			}
		}
	}
	return false
}

// qwen4_vk_lora_router_active reports whether `layer` has an active router
// delta and a matching host mirror for the exact host-route fallback.
qwen4_vk_lora_router_active :: proc(rt: ^Qwen4_Vk_LoRA_Runtime, layer: int) -> bool {
	if !qwen4_vk_lora_active(rt) || layer < 0 || layer >= len(rt.host_routers) {
		return false
	}
	return rt.host_routers[layer].active
}

// qwen4_vk_lora_adapter_has_router_target reports whether `adapter` contains a
// Qwen4 linear-router pair. The executor uses it to disable incompatible fast
// router modes before draining queued work.
qwen4_vk_lora_adapter_has_router_target :: proc(adapter: ^LoRA_Adapter) -> bool {
	if adapter == nil {
		return false
	}
	for key in adapter.pairs {
		_, target, ok := qwen4_lora_parse_target_name(key)
		if ok && target == .Ffn_Gate_Inp {
			return true
		}
	}
	return false
}

@(private)
qwen4_vk_lora_pipelines_destroy :: proc(rt: ^Qwen4_Vk_LoRA_Runtime) {
	if rt == nil || rt.ctx == nil || rt.ctx.device == nil || vk.submission_wait_failed(rt.ctx) {
		return
	}
	for &pipeline in rt.pipeline_a {
		vk.destroy_compute_pipeline(rt.ctx, &pipeline)
	}
	for &pipeline in rt.pipeline_b {
		vk.destroy_compute_pipeline(rt.ctx, &pipeline)
	}
	for &pipeline in rt.pipeline_b_indexed {
		vk.destroy_compute_pipeline(rt.ctx, &pipeline)
	}
	rt.pipelines_loaded = false
}

@(private)
qwen4_vk_lora_load_pipeline :: proc(
	ctx: ^vk.Compute_Context,
	allocator: mem.Allocator,
	name: string,
	bindings: int,
) -> (pipeline: vk.Compute_Pipeline, failure: string) {
	shader, shader_err := vk.load_shader(name, allocator, ctx)
	if shader_err != .None {
		return {}, fmt.aprintf(
			"cannot load %s: %s", name, vk.vk_error_string(shader_err), allocator = allocator,
		)
	}
	defer vk.destroy_shader(&shader, allocator)
	created, create_err := vk.create_compute_pipeline(
		ctx, shader, bindings, u32(size_of(vk.LoRA_Delta_Params)), true,
	)
	if create_err != .None {
		return {}, fmt.aprintf(
			"cannot create %s pipeline: %s", name, vk.vk_error_string(create_err),
			allocator = allocator,
		)
	}
	if !created.push_descriptors {
		vk.destroy_compute_pipeline(ctx, &created)
		return {}, strings.clone(
			"Vulkan device lacks push descriptors required for Qwen4 LoRA", allocator,
		)
	}
	return created, ""
}

@(private)
Qwen4_Vk_LoRA_Pipeline_Needs :: struct {
	a:       [vk.LORA_DELTA_FORMAT_COUNT]bool,
	b:       [vk.LORA_DELTA_FORMAT_COUNT]bool,
	indexed: [vk.LORA_DELTA_FORMAT_COUNT]bool,
}

@(private)
qwen4_vk_lora_pipeline_needs :: proc(
	adapter: ^LoRA_Adapter,
	include_base_formats: bool,
) -> (needs: Qwen4_Vk_LoRA_Pipeline_Needs) {
	if include_base_formats {
		needs.a[int(vk.LoRA_Delta_Format.F32)] = true
		needs.a[int(vk.LoRA_Delta_Format.F16)] = true
		needs.a[int(vk.LoRA_Delta_Format.BF16)] = true
		needs.b[int(vk.LoRA_Delta_Format.F32)] = true
		needs.b[int(vk.LoRA_Delta_Format.F16)] = true
		needs.b[int(vk.LoRA_Delta_Format.BF16)] = true
		needs.indexed[int(vk.LoRA_Delta_Format.F32)] = true
		needs.indexed[int(vk.LoRA_Delta_Format.F16)] = true
		needs.indexed[int(vk.LoRA_Delta_Format.BF16)] = true
	}
	if adapter == nil {
		return needs
	}
	for key, pair in adapter.pairs {
		if a_format, ok := qwen4_lora_dtype_format(pair.a_dtype); ok {
			needs.a[int(a_format)] = true
		}
		if b_format, ok := qwen4_lora_dtype_format(pair.b_dtype); ok {
			needs.b[int(b_format)] = true
			if key == "output.weight" || key == "output_hc_down.weight" ||
			   key == "output_hc_up.weight" {
				needs.indexed[int(b_format)] = true
			}
		}
	}
	for _, pair in adapter.expert_pairs {
		if a_format, ok := qwen4_lora_dtype_format(pair.a_dtype); ok {
			needs.a[int(a_format)] = true
		}
		if b_format, ok := qwen4_lora_dtype_format(pair.b_dtype); ok {
			needs.b[int(b_format)] = true
		}
	}
	return needs
}

@(private)
qwen4_vk_lora_pipelines_ensure :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	needs: Qwen4_Vk_LoRA_Pipeline_Needs,
	allocator: mem.Allocator,
) -> (failure: string) {
	next_a := rt.pipeline_a
	next_b := rt.pipeline_b
	next_indexed := rt.pipeline_b_indexed
	created_a, created_b, created_indexed: [vk.LORA_DELTA_FORMAT_COUNT]bool
	defer if failure != "" {
		for index in 0 ..< vk.LORA_DELTA_FORMAT_COUNT {
			if created_a[index] {
				vk.destroy_compute_pipeline(ctx, &next_a[index])
			}
			if created_b[index] {
				vk.destroy_compute_pipeline(ctx, &next_b[index])
			}
			if created_indexed[index] {
				vk.destroy_compute_pipeline(ctx, &next_indexed[index])
			}
		}
	}
	for format in vk.LoRA_Delta_Format {
		index := int(format)
		lower := vk.lora_delta_format_name(format)
		if needs.a[index] && next_a[index].pipeline == 0 {
			name_buf: [64]u8
			name := fmt.bprintf(name_buf[:], "lora_delta_a_%s.spv", lower)
			loaded, load_failure := qwen4_vk_lora_load_pipeline(ctx, allocator, name, 5)
			if load_failure != "" {
				return load_failure
			}
			next_a[index] = loaded
			created_a[index] = true
		}
		if needs.b[index] && next_b[index].pipeline == 0 {
			name_buf: [64]u8
			name := fmt.bprintf(name_buf[:], "lora_delta_b_%s.spv", lower)
			loaded, load_failure := qwen4_vk_lora_load_pipeline(ctx, allocator, name, 5)
			if load_failure != "" {
				return load_failure
			}
			next_b[index] = loaded
			created_b[index] = true
		}
		if needs.indexed[index] && next_indexed[index].pipeline == 0 {
			name_buf: [64]u8
			name := fmt.bprintf(name_buf[:], "lora_delta_b_indexed_%s.spv", lower)
			loaded, load_failure := qwen4_vk_lora_load_pipeline(ctx, allocator, name, 6)
			if load_failure != "" {
				return load_failure
			}
			next_indexed[index] = loaded
			created_indexed[index] = true
		}
	}
	rt.pipeline_a = next_a
	rt.pipeline_b = next_b
	rt.pipeline_b_indexed = next_indexed
	rt.pipelines_loaded = true
	return ""
}

// qwen4_vk_lora_runtime_prepare validates the device capabilities and loads
// the generic delta pipelines without touching device queues. The executor
// calls it before draining queued work so a missing shader or unsupported
// device fails while the previous runtime and in-flight work stay untouched.
qwen4_vk_lora_runtime_prepare :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	allocator: mem.Allocator,
	adapter: ^LoRA_Adapter = nil,
) -> (failure: string) {
	if ctx == nil || rt == nil {
		return strings.clone("Qwen4 LoRA runtime needs a Vulkan context", allocator)
	}
	if !ctx.caps.push_descriptor {
		return strings.clone("Vulkan device lacks push descriptors required for Qwen4 LoRA", allocator)
	}
	needs := qwen4_vk_lora_pipeline_needs(adapter, true)
	if failure = qwen4_vk_lora_pipelines_ensure(ctx, rt, needs, allocator); failure != "" {
		return failure
	}
	if rt.ctx == nil {
		rt.ctx = ctx
		rt.allocator = allocator
	}
	return ""
}

@(private)
qwen4_vk_lora_host_routers_destroy :: proc(
	routers: []Qwen4_Vk_LoRA_Host_Router,
	allocator: mem.Allocator,
) {
	for &router in routers {
		if router.a != nil {
			delete(router.a, allocator)
		}
		if router.b != nil {
			delete(router.b, allocator)
		}
	}
	delete(routers, allocator)
}

@(private)
qwen4_vk_lora_layers_destroy :: proc(
	ctx: ^vk.Compute_Context,
	layers: []Qwen4_Vk_LoRA_Layer,
	allocator: mem.Allocator,
) {
	for &layer in layers {
		for &table in layer.experts {
			for &entry in table.entries {
				if entry.storage.handle != 0 && ctx != nil && ctx.device != nil {
					vk.destroy_buffer(ctx, &entry.storage)
				}
			}
			if table.entries != nil {
				delete(table.entries, allocator)
			}
		}
	}
	if layers != nil {
		delete(layers, allocator)
	}
}

@(private)
qwen4_vk_lora_host_adapter_destroy :: proc(adapter: ^LoRA_Adapter, allocator: mem.Allocator) {
	if adapter == nil {
		return
	}
	for key, pair in adapter.expert_pairs {
		delete(key, allocator)
		if pair.a_values != nil {
			delete(pair.a_values, allocator)
		}
		if pair.b_values != nil {
			delete(pair.b_values, allocator)
		}
		if pair.expert_slices != nil {
			delete(pair.expert_slices, allocator)
		}
	}
	if adapter.expert_pairs != nil {
		delete(adapter.expert_pairs)
	}
	adapter^ = {}
}

@(private)
qwen4_vk_lora_clear_data :: proc(rt: ^Qwen4_Vk_LoRA_Runtime) {
	if rt == nil {
		return
	}
	if rt.ctx != nil && rt.ctx.device != nil {
		vk.destroy_buffer(rt.ctx, &rt.storage)
		vk.destroy_buffer(rt.ctx, &rt.tmp)
	}
	if rt.layers != nil {
		qwen4_vk_lora_layers_destroy(rt.ctx, rt.layers, rt.allocator)
		rt.layers = nil
	}
	if rt.host_routers != nil {
		qwen4_vk_lora_host_routers_destroy(rt.host_routers, rt.allocator)
		rt.host_routers = nil
	}
	qwen4_vk_lora_host_adapter_destroy(&rt.host_adapter, rt.allocator)
	if rt.host_gate != nil {
		delete(rt.host_gate, rt.allocator)
	}
	if rt.host_up != nil {
		delete(rt.host_up, rt.allocator)
	}
	if rt.host_swiglu != nil {
		delete(rt.host_swiglu, rt.allocator)
	}
	if rt.host_down != nil {
		delete(rt.host_down, rt.allocator)
	}
	rt.host_gate = nil
	rt.host_up = nil
	rt.host_swiglu = nil
	rt.host_down = nil
	rt.tmp_tokens = 0
	rt.tmp_rank = 0
	rt.user_scale = 0
	rt.output = {}
	rt.output_hc_down = {}
	rt.output_hc_up = {}
	rt.mtp = {}
	rt.pair_count = 0
}

// qwen4_vk_lora_runtime_destroy releases the pipelines, device buffers and
// target table. It is safe on a zero runtime and leaves it zeroed.
qwen4_vk_lora_runtime_destroy :: proc(rt: ^Qwen4_Vk_LoRA_Runtime) {
	if rt == nil {
		return
	}
	qwen4_vk_lora_clear_data(rt)
	qwen4_vk_lora_pipelines_destroy(rt)
	rt^ = {}
}

@(private)
qwen4_vk_lora_append_aligned :: proc(bytes: ^[dynamic]u8, alignment: int) {
	for len(bytes^) % alignment != 0 {
		append(bytes, 0)
	}
}

@(private)
qwen4_vk_lora_operand_valid :: proc(
	values: []f32,
	raw: []u8,
	dtype: tensor.DType,
	elements: int,
) -> bool {
	format, format_ok := qwen4_lora_dtype_format(dtype)
	if !format_ok {
		return false
	}
	return vk.lora_delta_operand_valid(format, elements, len(raw), len(values))
}

@(private)
qwen4_vk_lora_append_operand :: proc(
	dst: ^[dynamic]u8,
	values: []f32,
	raw: []u8,
	dtype: tensor.DType,
	elements: int,
) -> bool {
	format, format_ok := qwen4_lora_dtype_format(dtype)
	if !format_ok || !qwen4_vk_lora_operand_valid(values, raw, dtype, elements) {
		return false
	}
	device_bytes, ok := vk.lora_delta_operand_device_bytes(format, elements)
	if !ok {
		return false
	}
	old_len := len(dst^)
	resize(dst, old_len+device_bytes)
	if !vk.lora_delta_prepare_operand(format, raw, values, elements, dst^[old_len:]) {
		resize(dst, old_len)
		return false
	}
	return true
}

@(private)
qwen4_vk_lora_upload_storage :: proc(
	ctx: ^vk.Compute_Context,
	dst: ^vk.Buffer,
	bytes: []u8,
	dst_offset: u64 = 0,
) -> vk.Vk_Error {
	if len(bytes) == 0 {
		return .None
	}
	chunk := min(u64(len(bytes)), u64(16 << 20))
	staging, staging_err := vk.create_buffer(ctx, chunk, .Staging, {.TRANSFER_SRC})
	if staging_err != .None {
		return staging_err
	}
	defer vk.destroy_buffer(ctx, &staging)
	for offset := 0; offset < len(bytes); {
		count := min(int(chunk), len(bytes)-offset)
		mem.copy(staging.mapped, raw_data(bytes[offset:]), count)
		if err := vk.copy_buffer(ctx, dst, &staging, u64(count), dst_offset+u64(offset), 0); err != .None {
			return err
		}
		offset += count
	}
	return .None
}

// qwen4_vk_lora_validate_adapter checks every adapter pair against the loaded
// trunk weights without touching device objects, runtime fields or the target
// plan. Callers run it before draining queues or creating pipelines so a bad
// adapter leaves the executor and the previous runtime untouched.
@(private)
qwen4_vk_lora_unsupported_target_failure :: proc(
	key: string,
	weights: ^Qwen4_Weights,
	allocator: mem.Allocator,
) -> string {
	layer, suffix, has_layer := qwen4_lora_split_layer_name(key)
	if has_layer && layer >= weights.cfg.trunk_block_count {
		mtp_ready := qwen4_mtp_lora_model_ready(&weights.cfg)
		if mtp_ready && layer == weights.cfg.trunk_block_count {
			switch suffix {
			case "nextn.eh_proj.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight":
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q is an MTP head projection the loaded base geometry does not support",
					key, allocator = allocator,
				)
			case "nextn.hnorm.weight", "nextn.enorm.weight", "nextn.hc_head_norm.weight",
			     "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight",
			     "indexer.k_norm.weight", "hc_attn_norm.weight", "hc_ffn_norm.weight",
			     "ssm_norm.weight":
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q is an MTP norm parameter, not a linear projection",
					key, allocator = allocator,
				)
			case "ssm_conv1d.weight", "ple_conv1d.weight":
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q is an MTP convolution, not a linear projection",
					key, allocator = allocator,
				)
			case "ssm_a", "ssm_dt.bias":
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q is an MTP recurrent-state parameter, not a linear projection",
					key, allocator = allocator,
				)
			case "ple_key.weight", "ple_value.weight":
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q is a PLE projection, not part of the Qwen4 MTP draft block",
					key, allocator = allocator,
				)
			case "attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight":
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q is a recurrent-block projection, not part of the Qwen4 MTP draft block",
					key, allocator = allocator,
				)
			case "nextn.embed_tokens.weight", "nextn.shared_head_head.weight",
			     "nextn.shared_head_norm.weight", "nextn.pre_projection.weight",
			     "nextn.post_projection.weight":
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q is a separate MTP embedding or output-head parameter; Qwen4 MTP shares the model token embedding and output head",
					key, allocator = allocator,
				)
			}
			if strings.has_prefix(suffix, "nextn.") {
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q is not one of the supported Qwen4 MTP linear projections (nextn.eh_proj, nextn.hc_head_down, nextn.hc_head_up)",
					key, allocator = allocator,
				)
			}
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q belongs to the Qwen4 MTP draft block; only nextn.eh_proj, nextn.hc_head_down and nextn.hc_head_up are supported",
				key, allocator = allocator,
			)
		}
		if mtp_ready && layer >= weights.cfg.trunk_block_count && layer < weights.cfg.block_count {
			if strings.has_prefix(suffix, "nextn.") {
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q is an MTP head projection; the canonical Qwen4 MTP draft block is blk.%d",
					key, weights.cfg.trunk_block_count, allocator = allocator,
				)
			}
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q names Qwen4 MTP layer %d; the canonical Qwen4 MTP draft block is blk.%d",
				key, layer, weights.cfg.trunk_block_count, allocator = allocator,
			)
		}
		if strings.has_prefix(suffix, "nextn.") {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q is an MTP head projection, but the loaded base declares no MTP draft block",
				key, allocator = allocator,
			)
		}
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q names Qwen4 layer %d outside the trunk (trunk has %d blocks); the MTP draft block only supports nextn head linear projections",
			key, layer, weights.cfg.trunk_block_count, allocator = allocator,
		)
	}
	if strings.has_suffix(key, "token_embd.weight") &&
	   (key == "token_embd.weight" || key == "per_layer_token_embd.weight") {
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is an embedding lookup, not a pre-activation linear projection",
			key, allocator = allocator,
		)
	}
	if key == "output_hc_norm.weight" {
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is an output hyper-connection norm parameter, not a linear projection",
			key, allocator = allocator,
		)
	}
	if !has_layer {
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is not a supported pre-activation linear projection",
			key, allocator = allocator,
		)
	}
	switch suffix {
	case "ffn_gate_inp_shexp.weight":
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is a one-row shared-expert gate projection; shared-gate LoRA is not implemented",
			key, allocator = allocator,
		)
	case "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight":
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is a rank-3 routed MoE tensor; the rank-2 adapter contract has no per-expert LoRA mapping",
			key, allocator = allocator,
		)
	case "ple_conv1d.weight":
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is the PLE convolution, not a pre-activation linear projection",
			key, allocator = allocator,
		)
	case "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight":
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is a PLE norm parameter, not a linear projection",
			key, allocator = allocator,
		)
	case "ssm_conv1d.weight":
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is the recurrent depthwise convolution, not a linear projection",
			key, allocator = allocator,
		)
	case "ssm_a", "ssm_dt.bias":
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is a recurrent state parameter, not a pre-activation linear projection",
			key, allocator = allocator,
		)
	case "ssm_norm.weight", "hc_attn_norm.weight", "hc_ffn_norm.weight",
	     "nextn.hnorm.weight", "nextn.enorm.weight", "nextn.hc_head_norm.weight":
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is a norm parameter, not a linear projection",
			key, allocator = allocator,
		)
	case "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight":
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is a norm parameter, not a linear projection",
			key, allocator = allocator,
		)
	}
	if strings.has_prefix(suffix, "hc_") {
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is a hyper-connection parameter; only linear HC down, inject, down_inject and up projections are supported",
			key, allocator = allocator,
		)
	}
	if strings.has_prefix(suffix, "nextn.") {
		return fmt.aprintf(
			"Qwen4 Vulkan LoRA target %q is an MTP head projection; target the Qwen4 MTP draft block blk.%d",
			key, weights.cfg.trunk_block_count, allocator = allocator,
		)
	}
	return fmt.aprintf(
		"Qwen4 Vulkan LoRA target %q is not a supported pre-activation linear projection",
		key, allocator = allocator,
	)
}

@(private)
qwen4_vk_lora_expert_base_geometry :: proc(
	view: Tensor_View,
	allocator: mem.Allocator,
) -> (
	cols, rows, experts: int,
	failure: string,
) {
	if view.info == nil || view.data == nil {
		return 0, 0, 0, strings.clone("Qwen4 routed-expert base tensor is missing", allocator)
	}
	experts = expert_slice_count(view)
	row_bytes := tensor_view_row_bytes(view)
	slice_bytes := expert_slice_bytes(view)
	if experts <= 0 || row_bytes <= 0 || slice_bytes <= 0 || slice_bytes%row_bytes != 0 ||
	   view.rows != experts*(slice_bytes/row_bytes) {
		return 0, 0, 0, strings.clone("Qwen4 routed-expert base tensor is not canonical rank-3", allocator)
	}
	cols = view.cols
	rows = slice_bytes/row_bytes
	if cols <= 0 || rows <= 0 {
		return 0, 0, 0, strings.clone("Qwen4 routed-expert base tensor has invalid dimensions", allocator)
	}
	return cols, rows, experts, ""
}

@(private)
qwen4_lora_target_is_hc :: proc(target: Qwen4_LoRA_Target) -> bool {
	#partial switch target {
	case .Hc_Attn_Down, .Hc_Attn_Inject, .Hc_Attn_Down_Inject, .Hc_Attn_Up,
	     .Hc_Ffn_Down, .Hc_Ffn_Inject, .Hc_Ffn_Down_Inject, .Hc_Ffn_Up:
		return true
	}
	return false
}

@(private)
qwen4_vk_lora_validate_adapter :: proc(
	weights: ^Qwen4_Weights,
	adapter: ^LoRA_Adapter,
	max_tokens: int,
	allocator: mem.Allocator,
	max_buffer_bytes: u64 = 0,
) -> (failure: string) {
	if weights == nil || len(weights.blocks) != weights.cfg.trunk_block_count ||
	   weights.cfg.trunk_block_count <= 0 {
		return strings.clone("Qwen4 LoRA runtime needs the loaded trunk weights", allocator)
	}
	if max_tokens <= 0 {
		return strings.clone("Qwen4 LoRA runtime needs a positive token capacity", allocator)
	}
	if !lora_scale_is_valid(adapter.user_scale) {
		return strings.clone("Qwen4 LoRA user scale must be finite and positive", allocator)
	}
	block_count := weights.cfg.trunk_block_count
	if block_count > max(int)/QWEN4_LORA_TARGET_COUNT ||
	   block_count > max(int)/(QWEN4_LORA_TARGET_COUNT+QWEN4_LORA_EXPERT_TARGET_COUNT) {
		return strings.clone("Qwen4 LoRA block count overflows the target table", allocator)
	}
	seen_count := block_count*(QWEN4_LORA_TARGET_COUNT+QWEN4_LORA_EXPERT_TARGET_COUNT)+3+QWEN4_MTP_LORA_TARGET_COUNT
	seen := make([]u8, seen_count, allocator)
	defer delete(seen, allocator)
	output_slot := block_count*QWEN4_LORA_TARGET_COUNT
	output_hc_down_slot := output_slot+1
	output_hc_up_slot := output_slot+2
	mtp_seen_base := output_slot+3
	expert_seen_base := mtp_seen_base+QWEN4_MTP_LORA_TARGET_COUNT

	packed_bytes := 0
	max_rank := 0
	pair_count := 0
	has_experts := false
	max_expert_cols := 0
	max_expert_rows := 0
	for key, pair in adapter.pairs {
		is_output := key == "output.weight"
		is_output_hc_down := key == "output_hc_down.weight"
		is_output_hc_up := key == "output_hc_up.weight"
		slot := output_slot
		view: Tensor_View
		if is_output {
			view = weights.output
		} else if is_output_hc_down {
			slot = output_hc_down_slot
			view = weights.output_hc_down
			if view.rows <= 0 || view.cols <= 0 {
				return strings.clone("Qwen4 output hyper-connection down base tensor is missing", allocator)
			}
		} else if is_output_hc_up {
			slot = output_hc_up_slot
			view = weights.output_hc_up
			if view.rows <= 0 || view.cols <= 0 {
				return strings.clone("Qwen4 output hyper-connection up base tensor is missing", allocator)
			}
		} else if mtp_layer, mtp_target, is_mtp := qwen4_mtp_lora_parse_target_name(key); is_mtp {
			if !qwen4_mtp_lora_model_ready(&weights.cfg) ||
			   mtp_layer != weights.cfg.trunk_block_count {
				return qwen4_vk_lora_unsupported_target_failure(key, weights, allocator)
			}
			rows, cols, geometry_ok := qwen4_mtp_lora_target_geometry(&weights.cfg, mtp_target)
			if !geometry_ok {
				return qwen4_vk_lora_unsupported_target_failure(key, weights, allocator)
			}
			slot = mtp_seen_base+int(mtp_target)
			view = Tensor_View{rows = rows, cols = cols, dtype = .F32}
		} else {
			layer, target, parsed := qwen4_lora_parse_target_name(key)
			if !parsed {
				return qwen4_vk_lora_unsupported_target_failure(key, weights, allocator)
			}
			if layer < 0 || layer >= block_count {
				return qwen4_vk_lora_unsupported_target_failure(key, weights, allocator)
			}
			block := &weights.blocks[layer]
			if block.kind == .Mtp {
				return qwen4_vk_lora_unsupported_target_failure(key, weights, allocator)
			}
			if !qwen4_lora_target_supported_for_kind(block.kind, target) {
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q does not match block %d kind %v",
					key, layer, block.kind, allocator = allocator,
				)
			}
			if (target == .Ple_Key || target == .Ple_Value) && !block.has_ple {
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q requires per-layer embedding projections on block %d",
					key, layer, allocator = allocator,
				)
			}
			if qwen4_lora_target_is_hc(target) {
				base := layer*QWEN4_LORA_TARGET_COUNT
				conflict := false
				#partial switch target {
				case .Hc_Attn_Down_Inject:
					conflict = seen[base+int(Qwen4_LoRA_Target.Hc_Attn_Down)] != 0 ||
						seen[base+int(Qwen4_LoRA_Target.Hc_Attn_Inject)] != 0
				case .Hc_Attn_Down, .Hc_Attn_Inject:
					conflict = seen[base+int(Qwen4_LoRA_Target.Hc_Attn_Down_Inject)] != 0
				case .Hc_Ffn_Down_Inject:
					conflict = seen[base+int(Qwen4_LoRA_Target.Hc_Ffn_Down)] != 0 ||
						seen[base+int(Qwen4_LoRA_Target.Hc_Ffn_Inject)] != 0
				case .Hc_Ffn_Down, .Hc_Ffn_Inject:
					conflict = seen[base+int(Qwen4_LoRA_Target.Hc_Ffn_Down_Inject)] != 0
				case .Hc_Attn_Up, .Hc_Ffn_Up:
				}
				if conflict {
					return fmt.aprintf(
						"Qwen4 Vulkan LoRA target %q conflicts with a merged/split hyper-connection target on block %d",
						key, layer, allocator = allocator,
					)
				}
			}
			slot = layer*QWEN4_LORA_TARGET_COUNT+int(target)
			view = qwen4_lora_target_view(block, target)
			if qwen4_lora_target_is_hc(target) && (view.rows <= 0 || view.cols <= 0) {
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q has no usable hyper-connection base geometry on block %d",
					key, layer, allocator = allocator,
				)
			}
		}
		if seen[slot] != 0 {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q is duplicated", key, allocator = allocator,
			)
		}
		seen[slot] = 1
		if pair.rank <= 0 || pair.rows <= 0 || pair.cols <= 0 ||
		   view.rows != pair.rows || view.cols != pair.cols {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q shape %dx%d rank %d does not match base %dx%d",
				key, pair.rows, pair.cols, pair.rank, view.rows, view.cols, allocator = allocator,
			)
		}
		if !lora_scale_is_valid(pair.scale) {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q has an invalid scale", key, allocator = allocator,
			)
		}
		scale := pair.scale*adapter.user_scale
		if !lora_scale_is_valid(scale) {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q has an invalid scale", key, allocator = allocator,
			)
		}
		a_format, a_format_ok := qwen4_lora_dtype_format(pair.a_dtype)
		b_format, b_format_ok := qwen4_lora_dtype_format(pair.b_dtype)
		if !a_format_ok || !b_format_ok {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q uses unsupported dtype A=%v B=%v (use F32, F16, BF16, Q4_K or Q8_0)",
				key, pair.a_dtype, pair.b_dtype, allocator = allocator,
			)
		}
		a_row_bytes, a_row_ok := lora_operand_row_bytes(a_format, pair.cols)
		b_row_bytes, b_row_ok := lora_operand_row_bytes(b_format, pair.rank)
		if !a_row_ok || !b_row_ok {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q has an operand row that is not a whole number of blocks",
				key, allocator = allocator,
			)
		}
		if pair.rank > max(int)/pair.cols || pair.rank > max(int)/pair.rows {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q dimensions overflow", key, allocator = allocator,
			)
		}
		a_count := pair.rank*pair.cols
		b_count := pair.rows*pair.rank
		if a_count <= 0 || b_count <= 0 {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q dimensions overflow", key, allocator = allocator,
			)
		}
		if !qwen4_vk_lora_operand_valid(pair.a, pair.a_raw, pair.a_dtype, a_count) {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q has malformed or undersized A operand",
				key, allocator = allocator,
			)
		}
		if !qwen4_vk_lora_operand_valid(pair.b, pair.b_raw, pair.b_dtype, b_count) {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q has malformed or undersized B operand",
				key, allocator = allocator,
			)
		}
		if pair.rank > max(int)/a_row_bytes || pair.rows > max(int)/b_row_bytes {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q dimensions overflow", key, allocator = allocator,
			)
		}
		a_bytes := pair.rank*a_row_bytes
		b_bytes := pair.rows*b_row_bytes
		packed_bytes = ((packed_bytes+15)/16)*16
		a_offset := packed_bytes
		if a_offset > int(max(u32)) || a_bytes > int(max(u32))-a_offset {
			return strings.clone("Qwen4 LoRA adapter exceeds the GPU byte offset range", allocator)
		}
		packed_bytes = a_offset+a_bytes
		packed_bytes = ((packed_bytes+15)/16)*16
		b_offset := packed_bytes
		if b_offset > int(max(u32)) || b_bytes > int(max(u32))-b_offset {
			return strings.clone("Qwen4 LoRA adapter exceeds the GPU byte offset range", allocator)
		}
		packed_bytes = b_offset+b_bytes
		if packed_bytes > int(max(u32)) {
			return strings.clone("Qwen4 LoRA adapter exceeds the GPU byte offset range", allocator)
		}
		if max_buffer_bytes > 0 && u64(packed_bytes) > max_buffer_bytes {
			return strings.clone("Qwen4 LoRA adapter exceeds the device storage buffer range", allocator)
		}
		max_rank = max(max_rank, pair.rank)
		pair_count += 1
	}
	for key, pair in adapter.expert_pairs {
		layer, suffix, has_layer := qwen4_lora_split_layer_name(key)
		target, target_ok := qwen4_lora_expert_target_from_suffix(suffix)
		if !has_layer || !target_ok {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q is not a supported rank-3 routed-expert tensor",
				key, allocator = allocator,
			)
		}
		if layer < 0 || layer >= block_count {
			return qwen4_vk_lora_unsupported_target_failure(key, weights, allocator)
		}
		canonical := fmt.tprintf("blk.%d.%s", layer, qwen4_lora_expert_target_suffix(target))
		if canonical != key {
			return fmt.aprintf(
				"LoRA routed expert target %q is not canonical; expected %q",
				key, canonical, allocator = allocator,
			)
		}
		block := &weights.blocks[layer]
		if block.kind == .Mtp {
			return qwen4_vk_lora_unsupported_target_failure(key, weights, allocator)
		}
		base_view: Tensor_View
		switch target {
		case .Gate:
			base_view = block.ffn_gate_exps
		case .Up:
			base_view = block.ffn_up_exps
		case .Down:
			base_view = block.ffn_down_exps
		}
		base_cols, base_rows, base_experts, base_failure := qwen4_vk_lora_expert_base_geometry(
			base_view, allocator,
		)
		if base_failure != "" {
			return base_failure
		}
		slot := expert_seen_base+layer*QWEN4_LORA_EXPERT_TARGET_COUNT+int(target)
		if seen[slot] != 0 {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q is duplicated", key, allocator = allocator,
			)
		}
		seen[slot] = 1
		if pair.experts <= 0 || pair.experts != base_experts ||
		   pair.cols != base_cols || pair.rows != base_rows || pair.rank <= 0 {
			return fmt.aprintf(
				"LoRA routed expert target %q shape rank=%d %dx%d experts=%d does not match base %dx%d experts=%d",
				key, pair.rank, pair.rows, pair.cols, pair.experts,
				base_rows, base_cols, base_experts, allocator = allocator,
			)
		}
		if pair.rank > max(int)/pair.cols || pair.rank > max(int)/pair.rows {
			return fmt.aprintf(
				"LoRA routed expert target %q dimensions overflow", key, allocator = allocator,
			)
		}
		if !lora_scale_is_valid(pair.scale) {
			return fmt.aprintf(
				"LoRA routed expert target %q has an invalid scale", key, allocator = allocator,
			)
		}
		scale := pair.scale*adapter.user_scale
		if !lora_scale_is_valid(scale) {
			return fmt.aprintf(
				"LoRA routed expert target %q has an invalid scale", key, allocator = allocator,
			)
		}
		a_format, a_format_ok := qwen4_lora_dtype_format(pair.a_dtype)
		b_format, b_format_ok := qwen4_lora_dtype_format(pair.b_dtype)
		if !a_format_ok || !b_format_ok {
			return fmt.aprintf(
				"LoRA routed expert target %q uses unsupported dtype A=%v B=%v (use F32, F16, BF16, Q4_K or Q8_0)",
				key, pair.a_dtype, pair.b_dtype, allocator = allocator,
			)
		}
		a_row_u32, a_row_ok := lora_operand_row_bytes(a_format, pair.cols)
		b_row_u32, b_row_ok := lora_operand_row_bytes(b_format, pair.rank)
		if !a_row_ok || !b_row_ok {
			return fmt.aprintf(
				"LoRA routed expert target %q has an operand row that is not a whole number of blocks",
				key, allocator = allocator,
			)
		}
		a_elements := pair.rank*pair.cols
		b_elements := pair.rows*pair.rank
		if a_elements <= 0 || b_elements <= 0 ||
		   pair.rank > max(int)/a_row_u32 || pair.rows > max(int)/b_row_u32 {
			return fmt.aprintf(
				"LoRA routed expert target %q dimensions overflow", key, allocator = allocator,
			)
		}
		a_host_row, _ := vk.lora_delta_operand_host_bytes(a_format, pair.cols)
		b_host_row, _ := vk.lora_delta_operand_host_bytes(b_format, pair.rank)
		a_expert_bytes := pair.rank*a_host_row
		b_expert_bytes := pair.rows*b_host_row
		a_device_bytes := pair.rank*a_row_u32
		b_device_bytes := pair.rows*b_row_u32
		if a_expert_bytes <= 0 || b_expert_bytes <= 0 ||
		   a_device_bytes <= 0 || b_device_bytes <= 0 ||
		   pair.experts > max(int)/a_expert_bytes || pair.experts > max(int)/b_expert_bytes {
			return fmt.aprintf(
				"LoRA routed expert target %q dimensions overflow", key, allocator = allocator,
			)
		}
		expected_a_bytes := a_expert_bytes*pair.experts
		expected_b_bytes := b_expert_bytes*pair.experts
		if pair.a_expert_bytes != a_expert_bytes || pair.b_expert_bytes != b_expert_bytes ||
		   len(pair.a_raw) != expected_a_bytes || len(pair.b_raw) != expected_b_bytes ||
		   len(pair.expert_slices) != pair.experts {
			return fmt.aprintf(
				"LoRA routed expert target %q has malformed or undersized per-expert operands",
				key, allocator = allocator,
			)
		}
		for &expert_slice, expert in pair.expert_slices {
			if expert_slice.expert != expert || expert_slice.rank != pair.rank ||
			   expert_slice.rows != pair.rows || expert_slice.cols != pair.cols ||
			   expert_slice.scale != pair.scale ||
			   expert_slice.a_dtype != pair.a_dtype || expert_slice.b_dtype != pair.b_dtype ||
			   len(expert_slice.a_raw) != a_expert_bytes ||
			   len(expert_slice.b_raw) != b_expert_bytes {
				return fmt.aprintf(
					"LoRA routed expert target %q expert %d has malformed or undersized operands",
					key, expert, allocator = allocator,
				)
			}
		}
		a_expert_aligned := (u64(a_device_bytes)+15)&~u64(15)
		expert_buffer_bytes := a_expert_aligned+u64(b_device_bytes)
		if expert_buffer_bytes > u64(max(u32)) ||
		   (max_buffer_bytes > 0 && expert_buffer_bytes > max_buffer_bytes) {
			return fmt.aprintf(
				"LoRA routed expert target %q exceeds the GPU byte offset or storage buffer range",
				key, allocator = allocator,
			)
		}
		max_expert_cols = max(max_expert_cols, pair.cols)
		max_expert_rows = max(max_expert_rows, pair.rows)
		max_rank = max(max_rank, pair.rank)
		has_experts = true
		pair_count += 1
	}
	if pair_count == 0 || max_rank <= 0 {
		return strings.clone("Qwen4 LoRA adapter has no usable target pairs", allocator)
	}
	if has_experts {
		if max_expert_cols <= 0 || max_expert_rows <= 0 ||
		   max_rank > max(int)/max_expert_cols || max_rank > max(int)/max_expert_rows ||
		   max_rank*max_expert_cols > max(int)/size_of(f32) ||
		   max_rank*max_expert_rows > max(int)/size_of(f32) {
			return strings.clone("Qwen4 LoRA expert host scratch capacity overflows", allocator)
		}
	}
	if max_tokens > int(max(u32)) || max_tokens > max(int)/max_rank ||
	   max_tokens*max_rank > max(int)/size_of(f32) {
		return strings.clone("Qwen4 LoRA rank scratch capacity overflows", allocator)
	}
	return ""
}

// qwen4_vk_lora_runtime_set validates `adapter` against `weights`, uploads its
// stored-dtype operands into new device buffers and swaps the complete runtime
// in. `adapter == nil` or an empty adapter clears the active runtime while
// keeping pipelines loaded. Failure leaves the previous runtime untouched.
@(private)
Qwen4_Vk_LoRA_Expert_Pair_Build :: struct {
	entries:   []Qwen4_Vk_LoRA_Expert_Entry,
	host_pair: LoRA_Expert_Pair,
	map_key:   string,
}

@(private)
qwen4_vk_lora_build_expert_pair :: proc(
	ctx: ^vk.Compute_Context,
	table: ^Qwen4_Vk_LoRA_Expert_Table,
	key: string,
	pair: LoRA_Expert_Pair,
	user_scale: f32,
	max_buffer_bytes: u64,
	allocator: mem.Allocator,
	scratch: ^[dynamic]u8,
) -> (result: Qwen4_Vk_LoRA_Expert_Pair_Build, failure: string) {
	if ctx == nil || ctx.device == nil || table == nil || scratch == nil {
		return {}, strings.clone("Qwen4 routed-expert LoRA runtime is not initialized", allocator)
	}
	if table.entries != nil {
		return {}, fmt.aprintf("Qwen4 Vulkan LoRA target %q is duplicated", key, allocator = allocator)
	}
	a_format, a_format_ok := qwen4_lora_dtype_format(pair.a_dtype)
	b_format, b_format_ok := qwen4_lora_dtype_format(pair.b_dtype)
	if pair.experts <= 0 || pair.rank <= 0 || pair.cols <= 0 || pair.rows <= 0 ||
	   !a_format_ok || !b_format_ok {
		return {}, fmt.aprintf(
			"Qwen4 routed-expert target %q failed validation", key, allocator = allocator,
		)
	}
	a_count := pair.rank*pair.cols
	b_count := pair.rows*pair.rank
	a_row_bytes, a_row_ok := lora_operand_row_bytes(a_format, pair.cols)
	b_row_bytes, b_row_ok := lora_operand_row_bytes(b_format, pair.rank)
	a_host_row, a_host_ok := vk.lora_delta_operand_host_bytes(a_format, pair.cols)
	b_host_row, b_host_ok := vk.lora_delta_operand_host_bytes(b_format, pair.rank)
	if !a_row_ok || !b_row_ok || !a_host_ok || !b_host_ok {
		return {}, fmt.aprintf(
			"Qwen4 routed-expert target %q has an operand row that is not a whole number of blocks",
			key, allocator = allocator,
		)
	}
	a_expert_bytes := pair.rank*a_host_row
	b_expert_bytes := pair.rows*b_host_row
	a_device_bytes := pair.rank*a_row_bytes
	b_device_bytes := pair.rows*b_row_bytes
	b_offset := ((a_device_bytes+15)/16)*16
	expert_buffer_bytes := b_offset+b_device_bytes
	if a_expert_bytes <= 0 || b_expert_bytes <= 0 ||
	   a_device_bytes <= 0 || b_device_bytes <= 0 || expert_buffer_bytes <= 0 ||
	   (max_buffer_bytes > 0 && u64(expert_buffer_bytes) > max_buffer_bytes) {
		return {}, fmt.aprintf(
			"LoRA routed expert target %q exceeds the device storage buffer range",
			key, allocator = allocator,
		)
	}
	entries, entries_err := make([]Qwen4_Vk_LoRA_Expert_Entry, pair.experts, allocator)
	if entries_err != nil {
		return {}, strings.clone("out of memory allocating the Qwen4 routed-expert table", allocator)
	}
	table.entries = entries
	host_slices, slices_err := make([]LoRA_Expert_Slice, pair.experts, allocator)
	if slices_err != nil {
		return {}, strings.clone("out of memory allocating the Qwen4 routed-expert host table", allocator)
	}
	if pair.experts > max(int)/a_count || pair.experts > max(int)/b_count {
		delete(host_slices, allocator)
		return {}, fmt.aprintf(
			"LoRA routed expert target %q dimensions overflow", key, allocator = allocator,
		)
	}
	host_a_values, a_values_err := make([]f32, a_count*pair.experts, allocator)
	if a_values_err != nil {
		delete(host_slices, allocator)
		return {}, strings.clone("out of memory decoding the Qwen4 routed-expert LoRA A operand", allocator)
	}
	host_b_values, b_values_err := make([]f32, b_count*pair.experts, allocator)
	if b_values_err != nil {
		delete(host_slices, allocator)
		delete(host_a_values, allocator)
		return {}, strings.clone("out of memory decoding the Qwen4 routed-expert LoRA B operand", allocator)
	}
	map_key, key_err := strings.clone(key, allocator)
	if key_err != nil {
		delete(host_slices, allocator)
		delete(host_a_values, allocator)
		delete(host_b_values, allocator)
		return {}, strings.clone("out of memory cloning the Qwen4 routed-expert target name", allocator)
	}
	committed := false
	defer if !committed {
		delete(host_slices, allocator)
		delete(map_key, allocator)
		delete(host_a_values, allocator)
		delete(host_b_values, allocator)
	}
	scale := pair.scale*user_scale
	for expert in 0 ..< pair.experts {
		a_start := expert*a_expert_bytes
		b_start := expert*b_expert_bytes
		a_raw := pair.a_raw[a_start:a_start+a_expert_bytes]
		b_raw := pair.b_raw[b_start:b_start+b_expert_bytes]
		entry := &entries[expert]
		buffer, buffer_err := vk.create_buffer(
			ctx, u64(expert_buffer_bytes), .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST},
		)
		if buffer_err != .None {
			return {}, fmt.aprintf(
				"cannot allocate Qwen4 routed-expert %q expert %d device weights: %s",
				key, expert, vk.vk_error_string(buffer_err), allocator = allocator,
			)
		}
		entry.storage = buffer
		clear(scratch)
		resize(scratch, expert_buffer_bytes)
		mem.zero(raw_data(scratch^), len(scratch^))
		a_values: []f32
		b_values: []f32
		if expert < len(pair.expert_slices) {
			a_values = pair.expert_slices[expert].a
			b_values = pair.expert_slices[expert].b
		}
		if !vk.lora_delta_prepare_operand(
			a_format, a_raw, a_values, a_count, scratch^[:a_device_bytes],
		) || !vk.lora_delta_prepare_operand(
			b_format, b_raw, b_values, b_count, scratch^[b_offset:b_offset+b_device_bytes],
		) {
			return {}, fmt.aprintf(
				"Qwen4 routed-expert %q expert %d failed operand layout preparation",
				key, expert, allocator = allocator,
			)
		}
		if upload_err := qwen4_vk_lora_upload_storage(ctx, &entry.storage, scratch[:]); upload_err != .None {
			return {}, fmt.aprintf(
				"cannot upload Qwen4 routed-expert %q expert %d weights: %s",
				key, expert, vk.vk_error_string(upload_err), allocator = allocator,
			)
		}
		host_a := host_a_values[expert*a_count:][:a_count]
		if !lora_decode_dense_f32(pair.a_dtype, a_raw, host_a) {
			return {}, fmt.aprintf(
				"Qwen4 routed-expert %q expert %d has a malformed A operand", key, expert, allocator = allocator,
			)
		}
		host_b := host_b_values[expert*b_count:][:b_count]
		if !lora_decode_dense_f32(pair.b_dtype, b_raw, host_b) {
			return {}, fmt.aprintf(
				"Qwen4 routed-expert %q expert %d has a malformed B operand", key, expert, allocator = allocator,
			)
		}
		entry^ = {
			active   = true,
			rank     = pair.rank,
			rows     = pair.rows,
			cols     = pair.cols,
			scale    = scale,
			a_offset = 0,
			b_offset = u32(b_offset),
			a_format = a_format,
			b_format = b_format,
			storage  = buffer,
		}
		host_slices[expert] = LoRA_Expert_Slice{
			expert  = expert,
			rank    = pair.rank,
			cols    = pair.cols,
			rows    = pair.rows,
			scale   = scale,
			a_dtype = .F32,
			b_dtype = .F32,
			a       = host_a,
			b       = host_b,
		}
	}
	result = {
		entries = entries,
		map_key = map_key,
		host_pair = LoRA_Expert_Pair{
			experts       = pair.experts,
			rank          = pair.rank,
			cols          = pair.cols,
			rows          = pair.rows,
			scale         = scale,
			a_dtype       = .F32,
			b_dtype       = .F32,
			a_values      = host_a_values,
			b_values      = host_b_values,
			expert_slices = host_slices,
		},
	}
	committed = true
	return result, ""
}

// qwen4_vk_lora_runtime_set validates `adapter` against `weights`, uploads its
// stored-dtype operands into new device buffers and swaps the complete runtime
// in. `adapter == nil` or an empty adapter clears the active runtime while
// keeping pipelines loaded. Failure leaves the previous runtime untouched.
qwen4_vk_lora_runtime_set :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	weights: ^Qwen4_Weights,
	adapter: ^LoRA_Adapter,
	max_tokens: int,
	allocator: mem.Allocator,
) -> (failure: string) {
	if ctx == nil || rt == nil {
		return strings.clone("Qwen4 LoRA runtime needs a Vulkan context", allocator)
	}
	if adapter == nil || (len(adapter.pairs) == 0 && len(adapter.expert_pairs) == 0) {
		if rt.ctx == nil {
			rt.ctx = ctx
			rt.allocator = allocator
		}
		was_active := rt.pair_count > 0
		qwen4_vk_lora_clear_data(rt)
		if was_active {
			rt.generation += 1
		}
		return ""
	}
	max_buffer_bytes := u64(ctx.caps.max_storage_buffer_range)
	if validation := qwen4_vk_lora_validate_adapter(
		weights, adapter, max_tokens, allocator, max_buffer_bytes,
	); validation != "" {
		return validation
	}
	if !ctx.caps.push_descriptor {
		return strings.clone("Vulkan device lacks push descriptors required for Qwen4 LoRA", allocator)
	}
	ensure_allocator := rt.allocator
	if rt.ctx == nil {
		ensure_allocator = allocator
	}
	needs := qwen4_vk_lora_pipeline_needs(adapter, true)
	if pipeline_failure := qwen4_vk_lora_pipelines_ensure(ctx, rt, needs, ensure_allocator); pipeline_failure != "" {
		return pipeline_failure
	}
	if rt.ctx == nil {
		rt.ctx = ctx
		rt.allocator = allocator
	}

	new_layers := make([]Qwen4_Vk_LoRA_Layer, weights.cfg.trunk_block_count, rt.allocator)
	new_host_routers := make([]Qwen4_Vk_LoRA_Host_Router, weights.cfg.trunk_block_count, rt.allocator)
	new_host_adapter := LoRA_Adapter{user_scale = 1}
	packed := make([dynamic]u8, rt.allocator)
	expert_packed := make([dynamic]u8, rt.allocator)
	committed := false
	new_storage: vk.Buffer
	new_tmp: vk.Buffer
	new_output: Qwen4_Vk_LoRA_Entry
	new_output_hc_down: Qwen4_Vk_LoRA_Entry
	new_output_hc_up: Qwen4_Vk_LoRA_Entry
	new_mtp: Qwen4_Vk_LoRA_Mtp
	new_host_gate: []f32
	new_host_up: []f32
	new_host_swiglu: []f32
	new_host_down: []f32
	defer if !committed {
		if new_storage.handle != 0 {
			vk.destroy_buffer(ctx, &new_storage)
		}
		if new_tmp.handle != 0 {
			vk.destroy_buffer(ctx, &new_tmp)
		}
		qwen4_vk_lora_layers_destroy(ctx, new_layers, rt.allocator)
		qwen4_vk_lora_host_routers_destroy(new_host_routers, rt.allocator)
		qwen4_vk_lora_host_adapter_destroy(&new_host_adapter, rt.allocator)
		if new_host_gate != nil {
			delete(new_host_gate, rt.allocator)
		}
		if new_host_up != nil {
			delete(new_host_up, rt.allocator)
		}
		if new_host_swiglu != nil {
			delete(new_host_swiglu, rt.allocator)
		}
		if new_host_down != nil {
			delete(new_host_down, rt.allocator)
		}
	}
	defer delete(packed)
	defer delete(expert_packed)

	max_rank := 0
	pair_count := 0
	for key, pair in adapter.pairs {
		entry: ^Qwen4_Vk_LoRA_Entry
		router_layer := -1
		if key == "output.weight" {
			entry = &new_output
		} else if key == "output_hc_down.weight" {
			entry = &new_output_hc_down
		} else if key == "output_hc_up.weight" {
			entry = &new_output_hc_up
		} else if mtp_layer, mtp_target, is_mtp := qwen4_mtp_lora_parse_target_name(key); is_mtp {
			if !qwen4_mtp_lora_model_ready(&weights.cfg) ||
			   mtp_layer != weights.cfg.trunk_block_count {
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q failed validation", key, allocator = rt.allocator,
				)
			}
			entry = &new_mtp.entries[int(mtp_target)]
			new_mtp.active = true
		} else {
			layer, target, parsed := qwen4_lora_parse_target_name(key)
			if !parsed || layer < 0 || layer >= len(new_layers) {
				return fmt.aprintf(
					"Qwen4 Vulkan LoRA target %q failed validation", key, allocator = rt.allocator,
				)
			}
			entry = &new_layers[layer].targets[int(target)]
			if target == .Ffn_Gate_Inp {
				router_layer = layer
			}
		}
		scale := pair.scale*adapter.user_scale
		a_format, a_format_ok := qwen4_lora_dtype_format(pair.a_dtype)
		b_format, b_format_ok := qwen4_lora_dtype_format(pair.b_dtype)
		if !a_format_ok || !b_format_ok || entry.active {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q failed validation", key, allocator = rt.allocator,
			)
		}
		a_count := pair.rank*pair.cols
		b_count := pair.rows*pair.rank
		qwen4_vk_lora_append_aligned(&packed, 16)
		a_offset := len(packed)
		if !qwen4_vk_lora_append_operand(&packed, pair.a, pair.a_raw, pair.a_dtype, a_count) {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q has malformed or undersized A operand",
				key, allocator = rt.allocator,
			)
		}
		qwen4_vk_lora_append_aligned(&packed, 16)
		b_offset := len(packed)
		if !qwen4_vk_lora_append_operand(&packed, pair.b, pair.b_raw, pair.b_dtype, b_count) {
			return fmt.aprintf(
				"Qwen4 Vulkan LoRA target %q has malformed or undersized B operand",
				key, allocator = rt.allocator,
			)
		}
		entry^ = {
			active   = true,
			rank     = pair.rank,
			rows     = pair.rows,
			cols     = pair.cols,
			scale    = scale,
			a_offset = u32(a_offset),
			b_offset = u32(b_offset),
			a_format = a_format,
			b_format = b_format,
		}
		if router_layer >= 0 {
			host_a, host_a_err := make([]f32, a_count, rt.allocator)
			if host_a_err != nil {
				return strings.clone("out of memory mirroring the Qwen4 router LoRA A operand", rt.allocator)
			}
			copy(host_a, pair.a[:a_count])
			host_b, host_b_err := make([]f32, b_count, rt.allocator)
			if host_b_err != nil {
				delete(host_a, rt.allocator)
				return strings.clone("out of memory mirroring the Qwen4 router LoRA B operand", rt.allocator)
			}
			copy(host_b, pair.b[:b_count])
			new_host_routers[router_layer] = {
				active = true,
				rank   = pair.rank,
				rows   = pair.rows,
				cols   = pair.cols,
				scale  = scale,
				a      = host_a,
				b      = host_b,
			}
		}
		max_rank = max(max_rank, pair.rank)
		pair_count += 1
	}
	for key, pair in adapter.expert_pairs {
		layer, suffix, has_layer := qwen4_lora_split_layer_name(key)
		target, target_ok := qwen4_lora_expert_target_from_suffix(suffix)
		if !has_layer || !target_ok || layer < 0 || layer >= len(new_layers) {
			return fmt.aprintf(
				"Qwen4 Vulkan routed-expert LoRA target %q failed validation", key, allocator = rt.allocator,
			)
		}
		table := &new_layers[layer].experts[int(target)]
		built, build_failure := qwen4_vk_lora_build_expert_pair(
			ctx, table, key, pair, adapter.user_scale, max_buffer_bytes,
			rt.allocator, &expert_packed,
		)
		if build_failure != "" {
			return build_failure
		}
		if new_host_adapter.expert_pairs == nil {
			new_host_adapter.expert_pairs = make(map[string]LoRA_Expert_Pair, rt.allocator)
		}
		new_host_adapter.expert_pairs[built.map_key] = built.host_pair
		max_rank = max(max_rank, pair.rank)
		pair_count += 1
	}
	if pair_count == 0 || max_rank <= 0 {
		return strings.clone("Qwen4 LoRA adapter failed validation", rt.allocator)
	}

	if len(packed) > 0 {
		storage, storage_err := vk.create_buffer(
			ctx, u64(len(packed)), .Device_Local, {.STORAGE_BUFFER, .TRANSFER_DST},
		)
		if storage_err != .None {
			return fmt.aprintf(
				"cannot allocate Qwen4 LoRA device weights: %s",
				vk.vk_error_string(storage_err), allocator = rt.allocator,
			)
		}
		new_storage = storage
	}
	if len(new_host_adapter.expert_pairs) > 0 {
		scratch_len := max(weights.cfg.embedding_length, weights.cfg.expert_ff_len)
		for _, pair in new_host_adapter.expert_pairs {
			scratch_len = max(scratch_len, max(pair.rows, pair.cols))
		}
		if scratch_len <= 0 {
			return strings.clone("Qwen4 routed-expert LoRA host scratch has invalid geometry", rt.allocator)
		}
		gate, gate_err := make([]f32, scratch_len, rt.allocator)
		if gate_err != nil {
			return strings.clone("out of memory allocating Qwen4 routed-expert LoRA host scratch", rt.allocator)
		}
		new_host_gate = gate
		up, up_err := make([]f32, scratch_len, rt.allocator)
		if up_err != nil {
			return strings.clone("out of memory allocating Qwen4 routed-expert LoRA host scratch", rt.allocator)
		}
		new_host_up = up
		swiglu, swiglu_err := make([]f32, scratch_len, rt.allocator)
		if swiglu_err != nil {
			return strings.clone("out of memory allocating Qwen4 routed-expert LoRA host scratch", rt.allocator)
		}
		new_host_swiglu = swiglu
		down, down_err := make([]f32, scratch_len, rt.allocator)
		if down_err != nil {
			return strings.clone("out of memory allocating Qwen4 routed-expert LoRA host scratch", rt.allocator)
		}
		new_host_down = down
	}
	tmp_bytes := u64(max_tokens)*u64(max_rank)*size_of(f32)
	tmp, tmp_err := vk.create_buffer(
		ctx, tmp_bytes, .Device_Local, {.STORAGE_BUFFER},
	)
	if tmp_err != .None {
		return fmt.aprintf(
			"cannot allocate Qwen4 LoRA rank scratch: %s",
			vk.vk_error_string(tmp_err), allocator = rt.allocator,
		)
	}
	new_tmp = tmp
	if len(packed) > 0 {
		if upload_err := qwen4_vk_lora_upload_storage(ctx, &new_storage, packed[:]); upload_err != .None {
			return fmt.aprintf(
				"cannot upload Qwen4 LoRA weights: %s",
				vk.vk_error_string(upload_err), allocator = rt.allocator,
			)
		}
	}

	old_storage := rt.storage
	old_tmp := rt.tmp
	old_layers := rt.layers
	old_host_routers := rt.host_routers
	old_host_adapter := rt.host_adapter
	old_host_gate := rt.host_gate
	old_host_up := rt.host_up
	old_host_swiglu := rt.host_swiglu
	old_host_down := rt.host_down
	rt.storage = new_storage
	rt.tmp = new_tmp
	rt.layers = new_layers
	rt.host_routers = new_host_routers
	rt.host_adapter = new_host_adapter
	rt.host_gate = new_host_gate
	rt.host_up = new_host_up
	rt.host_swiglu = new_host_swiglu
	rt.host_down = new_host_down
	rt.output = new_output
	rt.output_hc_down = new_output_hc_down
	rt.output_hc_up = new_output_hc_up
	rt.mtp = new_mtp
	rt.tmp_tokens = max_tokens
	rt.tmp_rank = max_rank
	rt.user_scale = adapter.user_scale
	rt.pair_count = pair_count
	rt.generation += 1
	committed = true
	if old_storage.handle != 0 {
		vk.destroy_buffer(ctx, &old_storage)
	}
	if old_tmp.handle != 0 {
		vk.destroy_buffer(ctx, &old_tmp)
	}
	if old_layers != nil {
		qwen4_vk_lora_layers_destroy(ctx, old_layers, rt.allocator)
	}
	if old_host_routers != nil {
		qwen4_vk_lora_host_routers_destroy(old_host_routers, rt.allocator)
	}
	qwen4_vk_lora_host_adapter_destroy(&old_host_adapter, rt.allocator)
	if old_host_gate != nil {
		delete(old_host_gate, rt.allocator)
	}
	if old_host_up != nil {
		delete(old_host_up, rt.allocator)
	}
	if old_host_swiglu != nil {
		delete(old_host_swiglu, rt.allocator)
	}
	if old_host_down != nil {
		delete(old_host_down, rt.allocator)
	}
	return ""
}

@(private)
qwen4_vk_lora_apply_entry :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	entry: ^Qwen4_Vk_LoRA_Entry,
	storage: ^vk.Buffer,
	command: ^vk.Command,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if rt == nil || entry == nil || storage == nil || command == nil ||
	   src_buffer == nil || dst_buffer == nil ||
	   storage.handle == 0 || src_buffer.handle == 0 || dst_buffer.handle == 0 ||
	   rt.tmp.handle == 0 || tokens <= 0 ||
	   rt.tmp_tokens <= 0 || rt.tmp_rank <= 0 || !rt.pipelines_loaded ||
	   tokens > rt.tmp_tokens || entry.rank <= 0 || entry.rows <= 0 || entry.cols <= 0 ||
	   entry.rank > rt.tmp_rank || entry.rows > int(max(u32)) || entry.cols > int(max(u32)) ||
	   src_offset_bytes % size_of(f32) != 0 || dst_offset_bytes % size_of(f32) != 0 ||
	   src_row_stride < entry.cols || dst_row_stride < entry.rows {
		return .Invalid_Buffer_Size
	}
	src_stride_bytes := u64(src_row_stride)*size_of(f32)
	dst_stride_bytes := u64(dst_row_stride)*size_of(f32)
	if src_offset_bytes > u64(max(u32)) || dst_offset_bytes > u64(max(u32)) ||
	   src_stride_bytes > u64(max(u32)) || dst_stride_bytes > u64(max(u32)) {
		return .Invalid_Buffer_Size
	}
	src_last := u128(tokens-1)*u128(src_stride_bytes)+u128(entry.cols)*size_of(f32)
	dst_last := u128(tokens-1)*u128(dst_stride_bytes)+u128(entry.rows)*size_of(f32)
	if src_offset_bytes > src_buffer.size || dst_offset_bytes > dst_buffer.size ||
	   src_last > u128(src_buffer.size-src_offset_bytes) ||
	   dst_last > u128(dst_buffer.size-dst_offset_bytes) {
		return .Invalid_Buffer_Size
	}
	a_row_bytes, a_row_ok := lora_operand_row_bytes(entry.a_format, entry.cols)
	b_row_bytes, b_row_ok := lora_operand_row_bytes(entry.b_format, entry.rank)
	if !a_row_ok || !b_row_ok {
		return .Invalid_Buffer_Size
	}
	a_span := u128(entry.a_offset)+u128(entry.rank)*u128(a_row_bytes)
	b_span := u128(entry.b_offset)+u128(entry.rows)*u128(b_row_bytes)
	if a_span > u128(storage.size) || b_span > u128(storage.size) {
		return .Invalid_Buffer_Size
	}
	if entry.scale == 0 {
		return .None
	}
	params := vk.LoRA_Delta_Params{
		tokens     = u32(tokens),
		rows       = u32(entry.rows),
		cols       = u32(entry.cols),
		rank       = u32(entry.rank),
		a_offset   = entry.a_offset,
		b_offset   = entry.b_offset,
		src_offset = u32(src_offset_bytes),
		dst_offset = u32(dst_offset_bytes),
		tmp_offset = 0,
		a_stride   = u32(a_row_bytes),
		b_stride   = u32(b_row_bytes),
		src_stride = u32(src_stride_bytes),
		dst_stride = u32(dst_stride_bytes),
		tmp_stride = u32(entry.rank*size_of(f32)),
		scale      = entry.scale,
	}
	bindings := [5]vk.Buffer_Range{
		{buffer = storage},
		{buffer = storage},
		{buffer = src_buffer},
		{buffer = dst_buffer},
		{buffer = &rt.tmp},
	}
	a_index := qwen4_lora_format_index(entry.a_format)
	b_index := qwen4_lora_format_index(entry.b_format)
	return vk.lora_delta_dispatch(
		command, &rt.pipeline_a[a_index], &rt.pipeline_b[b_index], bindings[:], params,
	)
}

// qwen4_vk_lora_apply_entry_indexed_b records one delta whose B rows are
// gathered by `indices_buffer`: destination slot `i` receives the delta of
// vocabulary row `indices_buffer[i]`. It exists for the MTP shortlist LM head,
// where logits hold only the selected vocabulary rows.
@(private)
qwen4_vk_lora_apply_entry_indexed_b :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	entry: ^Qwen4_Vk_LoRA_Entry,
	storage: ^vk.Buffer,
	command: ^vk.Command,
	indices_buffer: ^vk.Buffer,
	indices_count: int,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if rt == nil || entry == nil || storage == nil || command == nil ||
	   indices_buffer == nil || src_buffer == nil || dst_buffer == nil ||
	   indices_buffer.handle == 0 || storage.handle == 0 ||
	   src_buffer.handle == 0 || dst_buffer.handle == 0 ||
	   rt.tmp.handle == 0 || !rt.pipelines_loaded ||
	   tokens <= 0 || rt.tmp_tokens <= 0 || rt.tmp_rank <= 0 ||
	   tokens > rt.tmp_tokens || indices_count <= 0 || indices_count > int(max(u32)) ||
	   entry.rank <= 0 || entry.rows <= 0 || entry.cols <= 0 ||
	   entry.rank > rt.tmp_rank || entry.rows > int(max(u32)) || entry.cols > int(max(u32)) ||
	   indices_count > entry.rows ||
	   src_offset_bytes % size_of(f32) != 0 || dst_offset_bytes % size_of(f32) != 0 ||
	   src_row_stride < entry.cols || dst_row_stride < indices_count {
		return .Invalid_Buffer_Size
	}
	if u128(indices_count)*size_of(u32) > u128(indices_buffer.size) {
		return .Invalid_Buffer_Size
	}
	src_stride_bytes := u64(src_row_stride)*size_of(f32)
	dst_stride_bytes := u64(dst_row_stride)*size_of(f32)
	if src_offset_bytes > u64(max(u32)) || dst_offset_bytes > u64(max(u32)) ||
	   src_stride_bytes > u64(max(u32)) || dst_stride_bytes > u64(max(u32)) {
		return .Invalid_Buffer_Size
	}
	src_last := u128(tokens-1)*u128(src_stride_bytes)+u128(entry.cols)*size_of(f32)
	dst_last := u128(tokens-1)*u128(dst_stride_bytes)+u128(indices_count)*size_of(f32)
	if src_offset_bytes > src_buffer.size || dst_offset_bytes > dst_buffer.size ||
	   src_last > u128(src_buffer.size-src_offset_bytes) ||
	   dst_last > u128(dst_buffer.size-dst_offset_bytes) {
		return .Invalid_Buffer_Size
	}
	a_row_bytes, a_row_ok := lora_operand_row_bytes(entry.a_format, entry.cols)
	b_row_bytes, b_row_ok := lora_operand_row_bytes(entry.b_format, entry.rank)
	if !a_row_ok || !b_row_ok {
		return .Invalid_Buffer_Size
	}
	a_span := u128(entry.a_offset)+u128(entry.rank)*u128(a_row_bytes)
	b_span := u128(entry.b_offset)+u128(entry.rows)*u128(b_row_bytes)
	if a_span > u128(storage.size) || b_span > u128(storage.size) {
		return .Invalid_Buffer_Size
	}
	if entry.scale == 0 {
		return .None
	}
	params := vk.LoRA_Delta_Params{
		tokens     = u32(tokens),
		rows       = u32(indices_count),
		cols       = u32(entry.cols),
		rank       = u32(entry.rank),
		a_offset   = entry.a_offset,
		b_offset   = entry.b_offset,
		src_offset = u32(src_offset_bytes),
		dst_offset = u32(dst_offset_bytes),
		tmp_offset = 0,
		a_stride   = u32(a_row_bytes),
		b_stride   = u32(b_row_bytes),
		src_stride = u32(src_stride_bytes),
		dst_stride = u32(dst_stride_bytes),
		tmp_stride = u32(entry.rank*size_of(f32)),
		scale      = entry.scale,
	}
	bindings := [6]vk.Buffer_Range{
		{buffer = storage},
		{buffer = storage},
		{buffer = src_buffer},
		{buffer = dst_buffer},
		{buffer = &rt.tmp},
		{buffer = indices_buffer},
	}
	a_index := qwen4_lora_format_index(entry.a_format)
	b_index := qwen4_lora_format_index(entry.b_format)
	return vk.lora_delta_dispatch_indexed_b(
		command, &rt.pipeline_a[a_index], &rt.pipeline_b_indexed[b_index],
		bindings[:], params,
	)
}

// qwen4_vk_lora_apply_output_indexed records the global output-head delta for
// the vocabulary rows named by `indices_buffer`. Destination slots are
// contiguous in shortlist order.
qwen4_vk_lora_apply_output_indexed :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	command: ^vk.Command,
	indices_buffer: ^vk.Buffer,
	indices_count: int,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if !qwen4_vk_lora_active(rt) || !rt.output.active {
		return .None
	}
	return qwen4_vk_lora_apply_entry_indexed_b(
		rt, &rt.output, &rt.storage, command,
		indices_buffer, indices_count,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
}

// qwen4_vk_lora_apply records one target's delta after its base projection.
// Source and destination are F32 activation windows addressed by byte offsets
// and element row strides. A target absent from the active adapter is a no-op.
qwen4_vk_lora_apply :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	command: ^vk.Command,
	layer: int,
	target: Qwen4_LoRA_Target,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if !qwen4_vk_lora_active(rt) {
		return .None
	}
	entry := qwen4_vk_lora_entry(rt, layer, target)
	if entry == nil {
		return .Invalid_Buffer_Size
	}
	if !entry.active {
		return .None
	}
	return qwen4_vk_lora_apply_entry(
		rt, entry, &rt.storage, command,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
}

// qwen4_vk_lora_apply_expert records one selected routed expert's delta after
// its base projection. Only `expert` is addressed; an expert or layer absent
// from the adapter is a no-op.
qwen4_vk_lora_apply_expert :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	command: ^vk.Command,
	layer: int,
	target: Qwen4_LoRA_Expert_Target,
	expert: int,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if !qwen4_vk_lora_active(rt) {
		return .None
	}
	if layer < 0 || layer >= len(rt.layers) || int(target) >= QWEN4_LORA_EXPERT_TARGET_COUNT ||
	   expert < 0 {
		return .Invalid_Buffer_Size
	}
	table := &rt.layers[layer].experts[int(target)]
	if table.entries == nil {
		return .None
	}
	if expert >= len(table.entries) {
		return .Invalid_Buffer_Size
	}
	entry := &table.entries[expert]
	if !entry.active {
		return .None
	}
	apply_entry := Qwen4_Vk_LoRA_Entry{
		active   = entry.active,
		rank     = entry.rank,
		rows     = entry.rows,
		cols     = entry.cols,
		scale    = entry.scale,
		a_offset = entry.a_offset,
		b_offset = entry.b_offset,
		a_format = entry.a_format,
		b_format = entry.b_format,
	}
	return qwen4_vk_lora_apply_entry(
		rt, &apply_entry, &entry.storage, command,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
}

// qwen4_vk_lora_apply_output records the global output-head delta after the
// base logits projection. Source is the normalized head activation and
// destination is the token-major logits window.
qwen4_vk_lora_apply_output :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	command: ^vk.Command,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if !qwen4_vk_lora_active(rt) || !rt.output.active {
		return .None
	}
	return qwen4_vk_lora_apply_entry(
		rt, &rt.output, &rt.storage, command,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
}

// qwen4_vk_lora_apply_entry_rows applies only B rows
// `[row_offset, row_offset+row_count)` of one entry to `dst`. It exists for
// the merged HC down+inject projection, whose base GEMMs in the token-parallel
// path write the low-rank and injection row groups into separate token-major
// buffers.
@(private)
qwen4_vk_lora_apply_entry_rows :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	entry: ^Qwen4_Vk_LoRA_Entry,
	storage: ^vk.Buffer,
	command: ^vk.Command,
	row_offset, row_count: int,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if rt == nil || entry == nil || storage == nil || command == nil ||
	   entry.rows <= 0 || entry.rank <= 0 || entry.cols <= 0 {
		return .Invalid_Buffer_Size
	}
	if row_offset < 0 || row_count <= 0 || row_offset > entry.rows ||
	   row_count > entry.rows-row_offset {
		return .Invalid_Buffer_Size
	}
	row_bytes, row_ok := lora_operand_row_bytes(entry.b_format, entry.rank)
	if !row_ok || row_bytes <= 0 || row_offset > int(max(u32))/row_bytes {
		return .Invalid_Buffer_Size
	}
	b_offset := u64(entry.b_offset)+u64(row_offset)*u64(row_bytes)
	if b_offset > u64(max(u32)) {
		return .Invalid_Buffer_Size
	}
	sliced := entry^
	sliced.rows = row_count
	sliced.b_offset = u32(b_offset)
	return qwen4_vk_lora_apply_entry(
		rt, &sliced, storage, command,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
}

// qwen4_vk_lora_apply_rows records a contiguous output-row slice of one
// per-layer target. A missing target is a no-op; an inactive target is a
// no-op; an out-of-range row slice fails without dispatching.
qwen4_vk_lora_apply_rows :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	command: ^vk.Command,
	layer: int,
	target: Qwen4_LoRA_Target,
	row_offset, row_count: int,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if !qwen4_vk_lora_active(rt) {
		return .None
	}
	entry := qwen4_vk_lora_entry(rt, layer, target)
	if entry == nil {
		return .Invalid_Buffer_Size
	}
	if !entry.active {
		return .None
	}
	return qwen4_vk_lora_apply_entry_rows(
		rt, entry, &rt.storage, command, row_offset, row_count,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
}

@(private)
qwen4_vk_lora_output_hc_entry :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	which: Qwen4_Vk_LoRA_Output_HC,
) -> ^Qwen4_Vk_LoRA_Entry {
	if rt == nil {
		return nil
	}
	#partial switch which {
	case .Down:
		return &rt.output_hc_down
	case .Up:
		return &rt.output_hc_up
	}
	return nil
}

// qwen4_vk_lora_apply_output_hc records the output head hyper-connection
// down (before SiLU) or up (before the stream mix) delta.
qwen4_vk_lora_apply_output_hc :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	command: ^vk.Command,
	which: Qwen4_Vk_LoRA_Output_HC,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if !qwen4_vk_lora_active(rt) {
		return .None
	}
	entry := qwen4_vk_lora_output_hc_entry(rt, which)
	if entry == nil {
		return .Invalid_Buffer_Size
	}
	if !entry.active {
		return .None
	}
	return qwen4_vk_lora_apply_entry(
		rt, entry, &rt.storage, command,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
}

qwen4_vk_lora_apply_output_hc_rows :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	command: ^vk.Command,
	which: Qwen4_Vk_LoRA_Output_HC,
	row_offset, row_count: int,
	src_buffer: ^vk.Buffer,
	src_offset_bytes: u64,
	src_row_stride: int,
	dst_buffer: ^vk.Buffer,
	dst_offset_bytes: u64,
	dst_row_stride: int,
	tokens: int,
) -> vk.Vk_Error {
	if !qwen4_vk_lora_active(rt) {
		return .None
	}
	entry := qwen4_vk_lora_output_hc_entry(rt, which)
	if entry == nil {
		return .Invalid_Buffer_Size
	}
	if !entry.active {
		return .None
	}
	return qwen4_vk_lora_apply_entry_rows(
		rt, entry, &rt.storage, command, row_offset, row_count,
		src_buffer, src_offset_bytes, src_row_stride,
		dst_buffer, dst_offset_bytes, dst_row_stride, tokens,
	)
}

// qwen4_vk_lora_apply_host_router adds the router delta to `dst` on the host
// for routes that cannot run the GPU router (for example a multi-token batch
// whose router geometry has no GPU path). It uses the same decoded operands and
// scale as the GPU entry through `lora_apply_pair`, so the exact F32 fallback
// has the same semantics as the CPU router. No router target is a no-op.
qwen4_vk_lora_apply_host_router :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	layer: int,
	dst, src: []f32,
	tokens: int,
) -> bool {
	if rt == nil || len(rt.host_routers) == 0 {
		return true
	}
	if layer < 0 || layer >= len(rt.host_routers) {
		return false
	}
	host := &rt.host_routers[layer]
	if !host.active {
		return true
	}
	if tokens < 0 || host.rank <= 0 || host.rows <= 0 || host.cols <= 0 ||
	   tokens > max(int)/host.rows || tokens > max(int)/host.cols ||
	   len(dst) < tokens*host.rows || len(src) < tokens*host.cols ||
	   len(host.a) < host.rank*host.cols || len(host.b) < host.rows*host.rank {
		return false
	}
	if math.is_nan(host.scale) || math.is_inf(host.scale) || host.scale < 0 {
		return false
	}
	if host.scale == 0 {
		return true
	}
	adapter := LoRA_Adapter{user_scale = 1}
	pair := LoRA_Pair{
		rank  = host.rank,
		rows  = host.rows,
		cols  = host.cols,
		scale = host.scale,
		a     = host.a,
		b     = host.b,
	}
	lora_apply_pair(&adapter, pair, dst, src, tokens)
	return true
}

// qwen4_vk_lora_host_experts_decode computes the weighted routed-expert output
// for one token's CPU-fallback experts with the runtime's decoded host
// operands. Gate and up deltas precede SwiGLU, the down delta precedes the
// router-weighted accumulation, and `out` is accumulated into rather than
// cleared, matching the CPU MoE order.
qwen4_vk_lora_host_experts_decode :: proc(
	rt: ^Qwen4_Vk_LoRA_Runtime,
	block: ^Qwen4_Block_Weights,
	x: []f32,
	refs: []Qwen4_Moe_Cpu_Expert_Ref,
	out: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) -> bool {
	if rt == nil || block == nil || len(refs) == 0 {
		return true
	}
	width := len(x)
	gate_view := block.ffn_gate_exps
	up_view := block.ffn_up_exps
	down_view := block.ffn_down_exps
	gate_row_bytes := tensor_view_row_bytes(gate_view)
	if scratch == nil || width <= 0 || len(out) < width || gate_row_bytes <= 0 ||
	   gate_view.cols != width || up_view.cols != width || len(rt.host_gate) == 0 ||
	   len(rt.host_up) == 0 || len(rt.host_swiglu) == 0 || len(rt.host_down) < width {
		return false
	}
	ff := expert_slice_bytes(gate_view)/gate_row_bytes
	if ff <= 0 || ff > len(rt.host_gate) || ff > len(rt.host_up) || ff > len(rt.host_swiglu) ||
	   down_view.cols != ff {
		return false
	}
	gate := rt.host_gate[:ff]
	up := rt.host_up[:ff]
	swiglu := rt.host_swiglu[:ff]
	down := rt.host_down[:width]
	gate_count := expert_slice_count(gate_view)
	up_count := expert_slice_count(up_view)
	down_count := expert_slice_count(down_view)
	for &ref in refs {
		expert := ref.expert_id
		if expert < 0 || expert >= gate_count || expert >= up_count || expert >= down_count {
			return false
		}
		gate_weight := qwen4_expert_weight(gate_view, expert, ff)
		up_weight := qwen4_expert_weight(up_view, expert, ff)
		down_weight := qwen4_expert_weight(down_view, expert, width)
		if gate_weight.data == nil || up_weight.data == nil || down_weight.data == nil {
			return false
		}
		cpu.mat_vec(gate, gate_weight, x[:width], scratch, pool)
		cpu.mat_vec(up, up_weight, x[:width], scratch, pool)
		if !lora_apply_expert_view(&rt.host_adapter, gate, x[:width], gate_view, expert, 1) ||
		   !lora_apply_expert_view(&rt.host_adapter, up, x[:width], up_view, expert, 1) {
			return false
		}
		cpu.swiglu(swiglu, gate, up)
		cpu.mat_vec(down, down_weight, swiglu, scratch, pool)
		if !lora_apply_expert_view(&rt.host_adapter, down, swiglu, down_view, expert, 1) {
			return false
		}
		for value, channel in down {
			out[channel] += ref.weight*value
		}
	}
	return true
}
