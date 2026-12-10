#!/usr/bin/env bash
set -euo pipefail

BENTO="./build/bento-compile"
SBC_DIR="build/shaders/sbc"
OUT_DIR="build/shaders"

mkdir -p "$SBC_DIR" "$OUT_DIR"

compile_lib() {
  local name="$1"
  "$BENTO" --compile-sbc -I "$SBC_DIR" -o "$SBC_DIR/${name}.sbc" "shaders_bento/lib/${name}.bento"
}

compile_kernel() {
  local name="$1"
  "$BENTO" --compile-sbc -I "$SBC_DIR" -o "$SBC_DIR/${name}.sbc" "shaders_bento/kernels/${name}.bento"
}

link_spv() {
  local out="$1"
  shift
  "$BENTO" --link-spirv --env=vulkan1.2 -o "$OUT_DIR/${out}" "$@"
  spirv-val --target-env vulkan1.2 "$OUT_DIR/${out}"
}

# 1. Shared libraries
compile_lib quant_k
compile_lib subgroups
compile_lib iq_tables
compile_lib quant_iq

# 2. Family A1: Unified K-quant / Q8_0 / BF16 Prefill GEMM (replaces 5 GLSL .comp)
compile_kernel gemm_k
link_spv gemm_q4_k.spv       --feature=GemmSpec.Format=Q4_K "$SBC_DIR/gemm_k.sbc" "$SBC_DIR/quant_k.sbc"
link_spv gemm_q5_k.spv       --feature=GemmSpec.Format=Q5_K "$SBC_DIR/gemm_k.sbc" "$SBC_DIR/quant_k.sbc"
link_spv gemm_q6_k.spv       --feature=GemmSpec.Format=Q6_K "$SBC_DIR/gemm_k.sbc" "$SBC_DIR/quant_k.sbc"
link_spv qwen4_gemm_q8_0.spv --feature=GemmSpec.Format=Q8_0 "$SBC_DIR/gemm_k.sbc" "$SBC_DIR/quant_k.sbc"
link_spv qwen4_gemm_bf16.spv --feature=GemmSpec.Format=BF16 "$SBC_DIR/gemm_k.sbc" "$SBC_DIR/quant_k.sbc"

# 3. Family A2: Unified IQ Prefill GEMM (replaces 8 GLSL .comp; upgrades IQ3_S & IQ2_S to 128x64 tiled!)
compile_kernel gemm_iq
for fmt in IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M; do
  lower=$(echo "$fmt" | tr '[:upper:]' '[:lower:]')
  link_spv "qwen4_gemm_${lower}.spv" --feature="IqGemmSpec.Format=${fmt}" \
    "$SBC_DIR/gemm_iq.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/quant_k.sbc"
done
