#!/usr/bin/env bash

compile_lib gemm_core
for shape in dense expert; do
  dir="$SBC_DIR/gemm_$shape"
  mkdir -p "$dir"
  "$BENTO" --compile-sbc -I "$SBC_DIR" -o "$dir/gemm_shape.sbc" "shaders/lib/gemm_$shape.bento"
  "$BENTO" --compile-sbc -I "$dir" -I "$SBC_DIR" -o "$dir/gemm.sbc" shaders/kernels/gemm.bento
done

link_gemm() {
  local name="$1" format="$2" mode="$3" header="$4"
  local dir="$SBC_DIR/gemm_expert"
  if [ "$mode" = Dense ]; then dir="$SBC_DIR/gemm_dense"; fi
  link_spv "$name.spv" --feature="GemmSpec.Format=$format" --feature="GemmSpec.Mode=$mode" \
    --feature="gemm_core::GemmStage.Header=$header" \
    "$dir/gemm.sbc" "$dir/gemm_shape.sbc" "$SBC_DIR/gemm_core.sbc" "$QUANT_SBC"
}

for format in Q4_K Q5_K Q6_K Q8_0 BF16 IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M; do
  lower="${format,,}"
  link_gemm "gemm_${lower}" "$format" Dense Slice
  case "$format" in
    Q4_K|Q5_K)
      link_gemm "gemm_${lower}_reuse_header" "$format" Dense Block
      ;;
    IQ*)
      link_gemm "gemm_indexed_${lower}" "$format" Indexed Slice
      link_gemm "gemm_grouped_${lower}" "$format" Grouped Slice
      ;;
  esac
done
