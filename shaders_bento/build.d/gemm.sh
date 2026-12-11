#!/usr/bin/env bash

compile_lib gemm_core
compile_kernel gemm

link_gemm() {
  local name="$1" format="$2" mode="$3" header="$4"
  local shape=Expert
  if [ "$mode" = Dense ]; then shape=Dense; fi
  link_spv "$name.spv" --feature="GemmSpec.Format=$format" --feature="GemmSpec.Mode=$mode" \
    --feature="gemm_core::GemmStage.Header=$header" --feature="gemm_core::GemmStage.Shape=$shape" \
    "$SBC_DIR/gemm.sbc" "$SBC_DIR/gemm_core.sbc" "$QUANT_SBC"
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
