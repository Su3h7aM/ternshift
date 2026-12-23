#!/usr/bin/env bash

compile_lib gemm_core
for format in "${QUANT_FORMATS[@]}"; do
  compile_quant_kernel gemm "$format"
done

link_gemm() {
  local name="$1" format="$2" mode="$3" header="$4"
  link_spv "$name.spv" --feature="GemmSpec.Mode=$mode" \
    --feature="gemm_core::GemmStage.Header=$header" \
    --feature="subgroups::SubgroupSpec.Mode=Portable" \
    "$SBC_DIR/gemm_${format,,}.sbc" "$SBC_DIR/gemm_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
}

for format in "${QUANT_FORMATS[@]}"; do
  lower="${format,,}"
  link_gemm "gemm_${lower}" "$format" Dense Slice
  link_gemm "gemm64_${lower}" "$format" Dense64 Slice
  link_gemm "gemm_indexed_${lower}" "$format" Indexed Slice
  link_gemm "gemm_grouped_${lower}" "$format" Grouped Slice
  case "$format" in
    Q4_K|Q5_K)
      link_gemm "gemm_${lower}_reuse_header" "$format" Dense Block
      link_gemm "gemm64_${lower}_reuse_header" "$format" Dense64 Block
      ;;
  esac
  link_spv_variants "gemm16_${lower}" --entry=main_small16 \
    --feature="GemmSpec.Mode=Dense" --feature="gemm_core::GemmStage.Header=Block" \
    "$SBC_DIR/gemm_${lower}.sbc" "$SBC_DIR/gemm_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
  link_spv_variants "gemm8_${lower}" --entry=main_small8 \
    --feature="GemmSpec.Mode=Dense" --feature="gemm_core::GemmStage.Header=Block" \
    "$SBC_DIR/gemm_${lower}.sbc" "$SBC_DIR/gemm_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
  header_stage=Slice
  case "$format" in
    Q4_K|Q5_K|Q6_K|Q4_0|Q8_0) header_stage=Block ;;
  esac
  link_spv_variants "gemm_gate_up_${lower}" --entry=main_gate_up \
    --feature="GemmSpec.Mode=Dense" --feature="gemm_core::GemmStage.Header=$header_stage" \
    "$SBC_DIR/gemm_${lower}.sbc" "$SBC_DIR/gemm_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
  link_spv_variants "gemm16_gate_up_${lower}" --entry=main_small16_gate_up \
    --feature="GemmSpec.Mode=Dense" --feature="gemm_core::GemmStage.Header=Block" \
    "$SBC_DIR/gemm_${lower}.sbc" "$SBC_DIR/gemm_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
  link_spv_variants "gemm8_gate_up_${lower}" --entry=main_small8_gate_up \
    --feature="GemmSpec.Mode=Dense" --feature="gemm_core::GemmStage.Header=Block" \
    "$SBC_DIR/gemm_${lower}.sbc" "$SBC_DIR/gemm_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
done
