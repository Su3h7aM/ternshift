package model

import "core:fmt"
import "core:mem"
import "core:strings"
import "../gguf"

// Qwen4 MTP/draft-head LoRA on the CPU.
//
// Block 40 is a full-attention QSA + MoE block fed by the nextn fusion
// (`blk.40.nextn.eh_proj.weight`) and read through its HC head mixer
// (`blk.40.nextn.hc_head_down.weight` and `blk.40.nextn.hc_head_up.weight`).
// Its dense attention, QSA indexer, router, shared-expert and HC projections
// are linear and accept the same rank-2 A/B contract as trunk projections.
// Routed experts use the existing canonical rank-3 expert contract. The MTP
// block shares the model's token embedding and output head; it does not have
// its own embedding or vocabulary projection. Norms, recurrent state,
// convolutions and embedding lookups are rejected.

@(private)
Qwen4_LoRA_Scope :: enum {
	Trunk,
	Mtp,
}

@(private)
lora_qwen4_layer_scope :: proc(
	base: ^gguf.File,
	architecture: string,
	layer: int,
	allocator: mem.Allocator,
) -> (
	scope: Qwen4_LoRA_Scope,
	failure: string,
) {
	blocks_key_buf: [128]u8
	nextn_key_buf: [128]u8
	blocks_key := fmt.bprintf(blocks_key_buf[:], "%s.block_count", architecture)
	nextn_key := fmt.bprintf(nextn_key_buf[:], "%s.nextn_predict_layers", architecture)
	blocks_value, blocks_ok := gguf.get_u64(base, blocks_key)
	if !blocks_ok {
		// Without block metadata the base tensor lookup still guards the
		// resolution; keep the historical trunk classification.
		return .Trunk, ""
	}
	if blocks_value == 0 || blocks_value > u64(max(int)) {
		return .Trunk, fmt.aprintf(
			"Qwen4 base has invalid block_count %d", blocks_value, allocator = allocator,
		)
	}
	blocks := int(blocks_value)
	if layer < 0 || layer >= blocks {
		return .Trunk, fmt.aprintf(
			"LoRA target names Qwen4 layer %d outside the model (block_count %d)",
			layer, blocks, allocator = allocator,
		)
	}
	nextn := 0
	if nextn_value, nextn_ok := gguf.get_u64(base, nextn_key); nextn_ok {
		if nextn_value > blocks_value || nextn_value > u64(max(int)) {
			return .Trunk, fmt.aprintf(
				"Qwen4 base has invalid nextn_predict_layers %d for block_count %d",
				nextn_value, blocks_value, allocator = allocator,
			)
		}
		nextn = int(nextn_value)
	}
	if nextn == 0 {
		return .Trunk, ""
	}
	trunk := blocks - nextn
	if layer < trunk {
		return .Trunk, ""
	}
	if layer == trunk {
		return .Mtp, ""
	}
	return .Trunk, fmt.aprintf(
		"LoRA target names Qwen4 MTP layer %d, but the canonical MTP draft block is blk.%d",
		layer, trunk, allocator = allocator,
	)
}

@(private)
lora_qwen4_mtp_dense_suffix :: proc(suffix: string) -> bool {
	switch suffix {
	case "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
	     "indexer.q_proj.weight", "indexer.k_proj.weight",
	     "ffn_gate_inp.weight",
	     "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
	     "nextn.eh_proj.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight":
		return true
	}
	return false
}

@(private)
lora_qwen4_mtp_rejection_reason :: proc(name: string) -> (reason: string, known: bool) {
	suffix, has_layer := lora_layer_suffix(name)
	if !has_layer {
		return "", false
	}
	switch suffix {
	case "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.hc_head_norm.weight",
	     "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight",
	     "hc_attn_norm.weight", "hc_ffn_norm.weight", "ssm_norm.weight":
		return "a norm parameter, not a linear projection", true
	case "ssm_a", "ssm_dt.bias":
		return "a recurrent-state parameter, not a linear projection", true
	case "ssm_conv1d.weight", "ple_conv1d.weight":
		return "a convolution, not a linear projection", true
	case "ple_key.weight", "ple_value.weight":
		return "a PLE projection, not part of the Qwen4 MTP draft block", true
	case "attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight":
		return "a recurrent-block projection, not part of the Qwen4 MTP draft block", true
	case "nextn.embed_tokens.weight", "nextn.shared_head_head.weight", "nextn.shared_head_norm.weight",
	     "nextn.pre_projection.weight", "nextn.post_projection.weight":
		return "a separate MTP embedding or output-head parameter; Qwen4 MTP shares the model token embedding and output head", true
	case "nextn.eh_proj.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight":
		return "an MTP head projection; target the Qwen4 MTP draft block", true
	}
	if strings.has_prefix(suffix, "nextn.") {
		return "part of the Qwen4 MTP head; not a supported linear projection", true
	}
	return lora_qwen4_target_rejection_reason(name)
}

// lora_qwen4_dense_target_allowed validates one non-expert Qwen4 dense target
// against the base model's layer layout. It returns a concrete failure message
// for known non-linear or non-canonical targets and an empty failure when the
// name simply falls outside the supported Qwen4 set.
@(private)
lora_qwen4_dense_target_allowed :: proc(
	base: ^gguf.File,
	architecture, name: string,
	allocator: mem.Allocator,
) -> (
	allowed: bool,
	failure: string,
) {
	if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
		reason, _ := lora_qwen4_target_rejection_reason(name)
		return false, fmt.aprintf("LoRA target %q is not supported for Qwen4: %s", name, reason, allocator = allocator)
	}
	if name == "output.weight" || name == "output_hc_down.weight" || name == "output_hc_up.weight" {
		return true, ""
	}
	if name == "output_hc_norm.weight" {
		reason, _ := lora_qwen4_target_rejection_reason(name)
		return false, fmt.aprintf("LoRA target %q is not supported for Qwen4: %s", name, reason, allocator = allocator)
	}
	if strings.has_prefix(name, "nextn.") {
		reason, known := lora_qwen4_mtp_rejection_reason(name)
		if known {
			return false, fmt.aprintf("LoRA target %q is not supported for Qwen4: %s", name, reason, allocator = allocator)
		}
		return false, fmt.aprintf(
			"LoRA target %q is not canonical; Qwen4 MTP tensors use the blk.<mtp-layer>.nextn.* layout",
			name, allocator = allocator,
		)
	}
	layer, suffix_at, has_layer := lora_layer_parts(name)
	if !has_layer {
		if lora_target_supported(architecture, name) {
			return true, ""
		}
		if reason, known := lora_qwen4_target_rejection_reason(name); known {
			return false, fmt.aprintf("LoRA target %q is not supported for Qwen4: %s", name, reason, allocator = allocator)
		}
		return false, ""
	}
	scope, scope_failure := lora_qwen4_layer_scope(base, architecture, layer, allocator)
	if scope_failure != "" {
		return false, scope_failure
	}
	suffix := name[suffix_at:]
	if scope == .Mtp {
		if lora_qwen4_mtp_dense_suffix(suffix) || lora_is_qwen4_hc_target(architecture, name) {
			return true, ""
		}
		if reason, known := lora_qwen4_mtp_rejection_reason(name); known {
			return false, fmt.aprintf(
				"LoRA target %q is not supported for Qwen4 MTP: %s", name, reason, allocator = allocator,
			)
		}
		return false, fmt.aprintf(
			"LoRA target %q is not supported for Qwen4 MTP: suffix %q is not a linear MTP projection",
			name, suffix, allocator = allocator,
		)
	}
	if strings.has_prefix(suffix, "nextn.") {
		if reason, known := lora_qwen4_mtp_rejection_reason(name); known {
			return false, fmt.aprintf(
				"LoRA target %q is not supported for Qwen4 trunk: %s", name, reason, allocator = allocator,
			)
		}
		return false, fmt.aprintf(
			"LoRA target %q is an MTP head projection; target the Qwen4 MTP draft block",
			name, allocator = allocator,
		)
	}
	if lora_target_supported(architecture, name) {
		return true, ""
	}
	if reason, known := lora_qwen4_target_rejection_reason(name); known {
		return false, fmt.aprintf("LoRA target %q is not supported for Qwen4: %s", name, reason, allocator = allocator)
	}
	return false, fmt.aprintf(
		"LoRA target %q is not supported for Qwen4: not a supported linear projection",
		name, allocator = allocator,
	)
}
