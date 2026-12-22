#!/usr/bin/env bash

compile_lib reduce
compile_lib norm_core
NORM_LIBS=("$SBC_DIR/reduce.sbc" "$SBC_DIR/norm_core.sbc" "$SBC_DIR/subgroups.sbc")

compile_kernel norm
link_spv_variants norm_rms --feature="NormSpec.FusedResidual=false" "$SBC_DIR/norm.sbc" "${NORM_LIBS[@]}"
link_spv_variants norm_residual --feature="NormSpec.FusedResidual=true" "$SBC_DIR/norm.sbc" "${NORM_LIBS[@]}"

compile_kernel norm_scalar
for pair in Add:vec_add SwiGLU:swiglu Conv:shortconv; do
  link_spv "${pair##*:}.spv" --entry=elementwise --feature="ScalarSpec.Mode=${pair%%:*}" \
    --feature=subgroups::SubgroupSpec.Mode=Portable "$SBC_DIR/norm_scalar.sbc" "$QUANT_SBC" "${NORM_LIBS[@]}"
done
link_spv_variants norm_dual_embedding --entry=main \
  "$SBC_DIR/norm_scalar.sbc" "$QUANT_SBC" "${NORM_LIBS[@]}"
for entry in shortconv_tree shortconv_commit hadamard_block; do
  link_spv "${entry}.spv" --entry="$entry" --feature=subgroups::SubgroupSpec.Mode=Portable \
    "$SBC_DIR/norm_scalar.sbc" "$QUANT_SBC" "${NORM_LIBS[@]}"
done

compile_kernel hc
link_spv_variants hc --entry=stage "$SBC_DIR/hc.sbc" "${NORM_LIBS[@]}"
link_spv_variants hc_fused --entry=main "$SBC_DIR/hc.sbc" "${NORM_LIBS[@]}"

compile_kernel hc_rows
link_spv_variants hc_rows "$SBC_DIR/hc_rows.sbc" "${NORM_LIBS[@]}"

compile_kernel hc_premix_prep
link_spv_variants hc_premix_prep "$SBC_DIR/hc_premix_prep.sbc" "${NORM_LIBS[@]}"

for format in F32 BF16 Q8_0; do
  lower="${format,,}"
  compile_quant_kernel hc_premix_down "$format"
  compile_quant_kernel hc_premix_up "$format"
  link_spv_variants "hc_premix_down_${lower}" "$SBC_DIR/hc_premix_down_${lower}.sbc" \
    "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc" "$SBC_DIR/norm_core.sbc"
  link_spv_variants "hc_premix_up_${lower}" "$SBC_DIR/hc_premix_up_${lower}.sbc" \
    "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc" "$SBC_DIR/norm_core.sbc"
done
