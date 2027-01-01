#!/usr/bin/env bash
# FITQ 2.0 3-layer modular Bento shaders:
#   Layer 1: fitq_decode (shared stdlib)
#   Layer 2: fitq_<code> (workload-agnostic base tile decode/dot library)
#   Layer 3: fitq_gemv_<code> / fitq_gemm_<code> (decode/prefill kernels)

compile_lib fitq_decode
compile_lib fitq_dense_common
compile_lib fitq_plain8

for code in fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq1p75 fq2 fq2p5 fq3 fq3p5 fq4 fq4p5 fq5 fq5p5 fq6; do
  compile_lib "fitq_${code}"
done

compile_kernel fitq_gemv

fitq_gemv_sbcs=(
  "$SBC_DIR/fitq_gemv.sbc" "$SBC_DIR/fitq_decode.sbc"
  "$SBC_DIR/fitq_fq0p5.sbc" "$SBC_DIR/fitq_fq0p75.sbc" "$SBC_DIR/fitq_fq1.sbc"
  "$SBC_DIR/fitq_fq1p25.sbc" "$SBC_DIR/fitq_fq1p5.sbc"
  "$SBC_DIR/fitq_fq3p5.sbc" "$SBC_DIR/fitq_fq4.sbc" "$SBC_DIR/fitq_fq4p5.sbc"
  "$SBC_DIR/fitq_fq5p5.sbc" "$SBC_DIR/fitq_fq6.sbc"
  "$SBC_DIR/subgroups.sbc"
)
for code in fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq3p5 fq4 fq4p5; do
  enum_code=${code^^}
  link_spv "fitq_gemv_${code}.spv" --entry=main \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_gemv_sbcs[@]}"
  link_spv "fitq_gemv_${code}_planned.spv" --entry=planned \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_gemv_sbcs[@]}"
done
for entry in main planned; do
  suffix=${entry#main}
  link_spv "fitq_gemv_fq5p5${suffix:+_$suffix}.spv" --entry="${entry}_wg512" \
    --feature="FitqMultiSpec.Code=FQ5P5" "${fitq_gemv_sbcs[@]}"
  link_spv "fitq_gemv_fq6${suffix:+_$suffix}.spv" --entry="${entry}_wg1024" \
    --feature="FitqMultiSpec.Code=FQ6" "${fitq_gemv_sbcs[@]}"
done

for code in fq1p75 fq2 fq2p5 fq3 fq5; do
  compile_kernel "fitq_gemv_${code}"
  for entry in main planned; do
    suffix=${entry#main}
    link_spv "fitq_gemv_${code}${suffix:+_$suffix}.spv" --entry="$entry" \
      "$SBC_DIR/fitq_gemv_${code}.sbc" "$SBC_DIR/fitq_${code}.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/subgroups.sbc"
  done
done
for code in fq3p5 fq4 fq4p5; do
  enum_code=${code^^}
  link_spv "fitq_gemv_shortlist_${code}.spv" --entry=shortlist_mid \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_gemv_sbcs[@]}"
done
link_spv "fitq_gemv_shortlist_fq5.spv" --entry=shortlist \
  "$SBC_DIR/fitq_gemv_fq5.sbc" "$SBC_DIR/fitq_fq5.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/subgroups.sbc"
for code in fq2 fq2p5 fq3 fq5; do
  link_spv "fitq_gemv_${code}_batch.spv" --entry=batch \
    "$SBC_DIR/fitq_gemv_${code}.sbc" "$SBC_DIR/fitq_${code}.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/subgroups.sbc"
done

compile_kernel fitq_quantize_a8
link_spv "fitq_quantize_a8.spv" --entry=main \
  "$SBC_DIR/fitq_quantize_a8.sbc"
compile_kernel fitq_quantize_a8_generic
link_spv "fitq_quantize_a8_generic.spv" --entry=main \
  "$SBC_DIR/fitq_quantize_a8_generic.sbc"
link_spv "fitq_dequantize_a8.spv" --entry=dequantize_a8 \
  "$SBC_DIR/fitq_quantize_a8_generic.sbc"

compile_kernel fitq_gemv_row_i8
link_spv "fitq_gemv_row_i8.spv" --entry=main \
  "$SBC_DIR/fitq_gemv_row_i8.sbc" "$SBC_DIR/fitq_decode.sbc"

compile_kernel fitq_rotate_quantize_a8
link_spv "fitq_rotate_quantize_a8.spv" --entry=main \
  "$SBC_DIR/fitq_rotate_quantize_a8.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/fitq_dense_common.sbc"

compile_kernel fitq_gemm

fitq_multi_sbcs=(
  "$SBC_DIR/fitq_gemm.sbc" "$SBC_DIR/fitq_decode.sbc"
  "$SBC_DIR/fitq_fq0p5.sbc" "$SBC_DIR/fitq_fq0p75.sbc" "$SBC_DIR/fitq_fq1.sbc"
  "$SBC_DIR/fitq_fq1p25.sbc" "$SBC_DIR/fitq_fq1p5.sbc" "$SBC_DIR/fitq_fq1p75.sbc"
  "$SBC_DIR/fitq_fq2.sbc" "$SBC_DIR/fitq_fq2p5.sbc" "$SBC_DIR/fitq_fq3.sbc"
  "$SBC_DIR/fitq_fq3p5.sbc" "$SBC_DIR/fitq_fq4.sbc" "$SBC_DIR/fitq_fq4p5.sbc"
  "$SBC_DIR/fitq_fq5.sbc" "$SBC_DIR/fitq_fq5p5.sbc" "$SBC_DIR/fitq_fq6.sbc"
  "$SBC_DIR/subgroups.sbc"
)
for code in fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq1p75 fq2 fq2p5 fq3 fq3p5 fq4 fq4p5 fq5 fq5p5 fq6; do
  enum_code=${code^^}
  link_spv "fitq_gemm_${code}.spv" --entry=main \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_multi_sbcs[@]}"
  link_spv "fitq_gemv_m_${code}.spv" --entry=small \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_multi_sbcs[@]}"
done
for code in fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq1p75 fq2 fq2p5 fq3 fq3p5 fq4 fq4p5 fq5 fq5p5 fq6; do
  enum_code=${code^^}
  link_spv "fitq_gemm_m16_${code}.spv" --entry=small16 \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_multi_sbcs[@]}"
  link_spv "fitq_gemm_a16_${code}.spv" --entry=a16 \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_multi_sbcs[@]}"
done

compile_kernel fitq_swiglu_a8
link_spv "fitq_swiglu_a8.spv" --entry=main --feature=PlannedSpec.Planned=false \
  "$SBC_DIR/fitq_swiglu_a8.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/fitq_dense_common.sbc"
link_spv "fitq_swiglu_a8_planned.spv" --entry=main --feature=PlannedSpec.Planned=true \
  "$SBC_DIR/fitq_swiglu_a8.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/fitq_dense_common.sbc"

compile_kernel fitq_moe_combine
link_spv "fitq_moe_combine.spv" --entry=main --feature=PlannedSpec.Planned=false \
  "$SBC_DIR/fitq_moe_combine.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/fitq_dense_common.sbc"
link_spv "fitq_moe_combine_planned.spv" --entry=main --feature=PlannedSpec.Planned=true \
  "$SBC_DIR/fitq_moe_combine.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/fitq_dense_common.sbc"

compile_kernel fitq_gemv_plain8
link_spv "fitq_gemv_plain8.spv" --entry=main "$SBC_DIR/fitq_gemv_plain8.sbc" "$SBC_DIR/fitq_plain8.sbc" "$SBC_DIR/fitq_dense_common.sbc"
compile_kernel fitq_gemv_plain8_small
link_spv "fitq_gemv_plain8_small.spv" --entry=main "$SBC_DIR/fitq_gemv_plain8_small.sbc" "$SBC_DIR/fitq_plain8.sbc" "$SBC_DIR/fitq_dense_common.sbc"
compile_kernel fitq_gemm_plain8
link_spv "fitq_gemm_plain8.spv" --entry=main "$SBC_DIR/fitq_gemm_plain8.sbc" "$SBC_DIR/fitq_plain8.sbc" "$SBC_DIR/fitq_dense_common.sbc" "$SBC_DIR/subgroups.sbc"
link_spv "fitq_gemm_plain8_small.spv" --entry=small "$SBC_DIR/fitq_gemm_plain8.sbc" "$SBC_DIR/fitq_plain8.sbc" "$SBC_DIR/fitq_dense_common.sbc" "$SBC_DIR/subgroups.sbc"
compile_kernel fitq_gather_rows
link_spv "fitq_gather_rows.spv" --entry=main "$SBC_DIR/fitq_gather_rows.sbc"
for kernel in fitq_dense_input fitq_dense_rotate fitq_dense_unrotate; do
  compile_kernel "$kernel"
  link_spv "${kernel}.spv" --entry=main "$SBC_DIR/${kernel}.sbc" "$SBC_DIR/fitq_plain8.sbc" "$SBC_DIR/fitq_dense_common.sbc"
done
link_spv "fitq_dense_unrotate_grouped.spv" --entry=grouped "$SBC_DIR/fitq_dense_unrotate.sbc" "$SBC_DIR/fitq_plain8.sbc" "$SBC_DIR/fitq_dense_common.sbc"
# The largest window is FITQ_DENSE_MAX_WINDOW in src/vk/fitq_dense.odin.
for kernel in fitq_hc_down fitq_hc_up; do
  for m in 1 2 3 4 5; do
    name=$kernel
    [[ $m -gt 1 ]] && name="${kernel}_m${m}"
    { cat "shaders/kernels/${kernel}.bento"; printf 'const TOKENS: u32 = %s;\n' "$m"; } > "$SBC_DIR/${name}.bento"
    "$BENTO" --compile-sbc -I "$SBC_DIR" -o "$SBC_DIR/${name}.sbc" "$SBC_DIR/${name}.bento"
    link_spv "${name}.spv" --entry=main "$SBC_DIR/${name}.sbc" "$SBC_DIR/fitq_plain8.sbc" "$SBC_DIR/fitq_dense_common.sbc"
  done
done
for code in fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq1p75 fq2 fq2p5 fq3 fq3p5 fq4 fq4p5 fq5 fq5p5 fq6; do
  enum_code=${code^^}
  link_spv "fitq_gemm_m8_${code}.spv" --entry=small8 \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_multi_sbcs[@]}"
  link_spv "fitq_gemm_r4_${code}.spv" --entry=small_row \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_multi_sbcs[@]}"
  link_spv "fitq_gemm_r8_${code}.spv" --entry=small8_row \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_multi_sbcs[@]}"
  link_spv "fitq_gemm_r16_${code}.spv" --entry=small16_row \
    --feature="FitqMultiSpec.Code=${enum_code}" "${fitq_multi_sbcs[@]}"
done
