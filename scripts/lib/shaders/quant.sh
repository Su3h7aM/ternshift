#!/usr/bin/env bash
# Work unit U1: shared quantized weight decode library.
# Sourced by scripts/shaders before kernel compilation/linking.

compile_lib quant_decode
QUANT_SBC="$SBC_DIR/quant_decode.sbc"
QUANT_FORMATS=(
  Q4_K Q5_K Q6_K Q8_0 BF16 F32 IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M
  Q4_0 Q4_1 Q5_0 Q5_1 Q8_1 Q2_K Q3_K TQ1_0 TQ2_0 NVFP4 MXFP4 Q1_0 Q2_0 F8_E4M3 F16 IQ4_NL Q8_K
  PTQ1_0 PTQ1_S
)

compile_quant_kernel() {
  local kernel="$1" format="$2" dir="${3:-$SBC_DIR}"
  local bytes="${format}_BLOCK_BYTES" grid_len=1
  case "$format" in
    Q4_K|Q5_K|Q6_K) bytes="${format/_/}_BLOCK_BYTES" ;;
    BF16|F32) bytes="${format}_SLICE_BYTES" ;;
    IQ4_XS) grid_len=16 ;;
    IQ3_XXS) grid_len=256 ;;
    IQ3_S|IQ2_XXS) grid_len=512 ;;
    IQ2_XS|IQ1_S|IQ1_M) grid_len=1024 ;;
    IQ2_S) grid_len=2048 ;;
  esac
  local base="$dir/${kernel}_${format,,}"
  {
    cat "shaders/kernels/$kernel.bento"
    printf 'const FORMAT: quant_decode::Format = .%s;\n' "$format"
    if [[ $kernel == gather ]]; then
      local values=256
      case "$format" in
        Q4_0|Q4_1|Q5_0|Q5_1|Q8_0|Q8_1|BF16|F32|IQ4_NL|F16|MXFP4|F8_E4M3) values=32 ;;
        NVFP4|Q2_0) values=64 ;;
        Q1_0|PTQ1_0|PTQ1_S) values=128 ;;
      esac
      printf 'const BLOCK_BYTES: u32 = quant_decode::%s;\n' "$bytes"
      printf 'const BLOCK_VALUES: u32 = %s;\n' "$values"
      printf 'const GRID_LEN: u32 = %s;\n' "$grid_len"
    else
      printf 'const FORMAT_BYTES: u32 = quant_decode::%s;\n' "$bytes"
      printf 'const FORMAT_GRID: u32 = %s;\n' "$grid_len"
    fi
  } > "$base.bento"
  "$BENTO" --compile-sbc -I "$dir" -I "$SBC_DIR" -o "$base.sbc" "$base.bento"
}
