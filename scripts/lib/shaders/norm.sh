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

for format in F32 BF16 Q8_0; do
  lower="${format,,}"
  bytes="${format}_BLOCK_BYTES"
  [[ $format == F32 || $format == BF16 ]] && bytes="${format}_SLICE_BYTES"
  for m in 1 2 3 4; do
    suffix=""
    [[ $m -gt 1 ]] && suffix="_m${m}"
    for pass in down up; do
      base="$SBC_DIR/hc_premix_${pass}_${lower}${suffix}"
      {
        cat "shaders/kernels/hc_premix_${pass}.bento"
        printf 'const FORMAT: quant_decode::Format = .%s;\n' "$format"
        printf 'const FORMAT_BYTES: u32 = quant_decode::%s;\n' "$bytes"
        printf 'const FORMAT_GRID: u32 = 1;\n'
        printf 'const TOKENS: u32 = %s;\n' "$m"
      } > "$base.bento"
      "$BENTO" --compile-sbc -I "$SBC_DIR" -o "$base.sbc" "$base.bento"
    done
    link_spv_variants "hc_premix_down_${lower}${suffix}" \
      "$SBC_DIR/hc_premix_down_${lower}${suffix}.sbc" \
      "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" "${NORM_LIBS[@]}"
    link_spv_variants "hc_premix_up_${lower}${suffix}" \
      "$SBC_DIR/hc_premix_up_${lower}${suffix}.sbc" \
      "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc" "$SBC_DIR/norm_core.sbc"
  done
done
