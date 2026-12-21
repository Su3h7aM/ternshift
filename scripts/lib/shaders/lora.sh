#!/usr/bin/env bash

compile_lib lora_ops

compile_kernel lora
link_spv "lora_a.spv" --entry=a "$SBC_DIR/lora.sbc"
link_spv "lora_b.spv" --entry=b "$SBC_DIR/lora.sbc"

# Coalesced LFM3 delta kernels: A reduces one row across 64 lanes per
# workgroup; B reduces eight lanes per row over up to eight tokens. Quantized
# variants decode stored adapter rows through quant_decode.
for format in F32 F16 BF16 Q4_K Q8_0; do
  lower="${format,,}"
  compile_quant_kernel lfm3_lora "$format"
  for entry in a b a_multi b_multi; do
    link_spv_variants "lfm3_lora_${entry}_${lower}" --entry="$entry" \
      "$SBC_DIR/lfm3_lora_${lower}.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
  done
done

for format in F32 F16 BF16 Q4_K Q8_0; do
  lower="${format,,}"
  compile_quant_kernel lfm3_gate_up_lora "$format"
  link_spv_variants "lfm3_gate_up_lora_${lower}" --entry=main \
    "$SBC_DIR/lfm3_gate_up_lora_${lower}.sbc" "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" \
    "$SBC_DIR/subgroups.sbc" "$SBC_DIR/lora_ops.sbc"
done

for format in F32 F16 BF16 Q4_K Q8_0; do
  lower="${format,,}"
  compile_quant_kernel lfm3_in_proj_conv_lora "$format"
  link_spv_variants "lfm3_in_proj_conv_lora_${lower}" --entry=main \
    "$SBC_DIR/lfm3_in_proj_conv_lora_${lower}.sbc" "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" \
    "$SBC_DIR/subgroups.sbc" "$SBC_DIR/lora_ops.sbc"
done

# Generic LoRA delta in the adapter's stored operand dtype. Each stage links its
# own format variant so A and B may differ, including quantized operands.
for format in F32 F16 BF16 Q4_K Q8_0; do
  lower="${format,,}"
  compile_quant_kernel lora_delta "$format"
  for entry in a b; do
    link_spv "lora_delta_${entry}_${lower}.spv" --entry="$entry" \
      "$SBC_DIR/lora_delta_${lower}.sbc" "$QUANT_SBC"
  done
  link_spv "lora_delta_b_indexed_${lower}.spv" --entry=b_indexed \
    "$SBC_DIR/lora_delta_${lower}.sbc" "$QUANT_SBC"
done
