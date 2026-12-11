#!/usr/bin/env bash

compile_lib reduce
compile_lib norm_core
NORM_LIBS=("$SBC_DIR/reduce.sbc" "$SBC_DIR/norm_core.sbc" "$SBC_DIR/subgroups.sbc")

compile_kernel norm
link_spv_variants norm_rms --feature=NormSpec.FusedResidual=false "$SBC_DIR/norm.sbc" "${NORM_LIBS[@]}"
link_spv_variants norm_residual --feature=NormSpec.FusedResidual=true "$SBC_DIR/norm.sbc" "${NORM_LIBS[@]}"

compile_kernel norm_scalar
for pair in Add:vec_add SwiGLU:swiglu Conv:shortconv; do
  COMPACT_PUSH_BLOCK=1 SPV_ENTRY_NAME=elementwise link_spv "${pair##*:}.spv" --entry=elementwise --feature="ScalarSpec.Mode=${pair%%:*}" \
    --feature=subgroups::SubgroupSpec.Mode=Portable "$SBC_DIR/norm_scalar.sbc" "$QUANT_SBC" "${NORM_LIBS[@]}"
done
link_spv_variants norm_dual_embedding --entry=main \
  "$SBC_DIR/norm_scalar.sbc" "$QUANT_SBC" "${NORM_LIBS[@]}"

compile_kernel hc
SPV_ENTRY_NAME=stage link_spv_variants hc --entry=stage "$SBC_DIR/hc.sbc" "${NORM_LIBS[@]}"
link_spv_variants hc_fused --entry=main "$SBC_DIR/hc.sbc" "${NORM_LIBS[@]}"

compile_kernel hc_rows
link_spv_variants hc_rows "$SBC_DIR/hc_rows.sbc" "${NORM_LIBS[@]}"
