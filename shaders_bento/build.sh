#!/usr/bin/env bash
set -euo pipefail

BENTO="./build/bento-compile"
SBC_DIR="build/shaders/sbc"
OUT_DIR="build/shaders"

mkdir -p "$SBC_DIR" "$OUT_DIR"/{vulkan1.3,vulkan1.4}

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
  link_spv_env vulkan1.2 "$OUT_DIR/$out" "$@"
  link_spv_env vulkan1.3 "$OUT_DIR/vulkan1.3/$out" "$@"
  link_spv_env vulkan1.4 "$OUT_DIR/vulkan1.4/$out" \
    --vk-subgroup-rotate --vk-signed-zero-inf-nan-preserve "$@"
}

link_spv_env() {
  local env="$1" path="$2"
  shift 2
  "$BENTO" --link-spirv --env="$env" -o "$path" "$@"
  if [[ ${SPV_ENTRY_NAME:-main} != main ]]; then
    spirv-dis --raw-id "$path" \
      | sed "/OpEntryPoint GLCompute/s/\"$SPV_ENTRY_NAME\"/\"main\"/" \
      | spirv-as --preserve-numeric-ids --target-env "$env" -o "$path"
  fi
  if [[ ${COMPACT_PUSH_BLOCK:-0} == 1 ]]; then
    spirv-opt --target-env="$env" --preserve-bindings --eliminate-dead-members "$path" -o "$path"
  fi
  spirv-val --target-env "$env" "$path"
}

link_spv_variants() {
  local base="$1"
  shift
  link_spv "${base}.spv"          --feature=subgroups::SubgroupSpec.Mode=Native   "$@"
  link_spv "${base}_portable.spv" --feature=subgroups::SubgroupSpec.Mode=Portable "$@"
  link_spv "${base}_subgroup.spv" --feature=subgroups::SubgroupSpec.Mode=Subgroup "$@"
}

# 1. Shared libraries (quant_decode compiled by build.d/quant.sh before kernels)
compile_lib subgroups
compile_lib topk
if [ -f "shaders_bento/build.d/quant.sh" ]; then
  # shellcheck source=shaders_bento/build.d/quant.sh
  source "shaders_bento/build.d/quant.sh"
fi

# 2. Shared dense and expert GEMM
# shellcheck source=shaders_bento/build.d/gemm.sh
source shaders_bento/build.d/gemm.sh

# 4. Family B1: Unified Dense / K-quant GEMV (replaces 6 GLSL .comp + gemv_q4_k.glsl)
compile_kernel gemv_dense
for pair in "Q4_K:gemv_q4_k" "Q5_K:gemv_q5_k" "Q6_K:gemv_q6_k" "Q8_0:gemv_q8_0" "BF16:gemv_bf16" "F32:qwen4_gemv_f32"; do
  fmt="${pair%%:*}"
  out="${pair##*:}"
  link_spv_variants "$out" --feature="DenseGemvSpec.Format=${fmt}" \
    "$SBC_DIR/gemv_dense.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
done

# 5. Family B2: Unified IQ GEMV (replaces 8 GLSL .comp)
compile_kernel gemv_iq
for fmt in IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M; do
  lower=$(echo "$fmt" | tr '[:upper:]' '[:lower:]')
  link_spv_variants "gemv_${lower}" --feature="IqGemvSpec.Format=${fmt}" \
    "$SBC_DIR/gemv_iq.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
done

# 6. Family B3: Unified K-split GEMV (replaces 3 GLSL .comp)
compile_kernel gemv_split_k
for fmt in Q4_K Q5_K Q6_K; do
  lower=$(echo "$fmt" | tr '[:upper:]' '[:lower:]')
  link_spv_variants "lfm3_gemv_split_${lower}" --feature="SplitGemvSpec.Format=${fmt}" \
    "$SBC_DIR/gemv_split_k.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
done

# 7. Family C1: Unified MoE Batched K/IQ4_XS (replaces 3 GLSL .comp)
compile_kernel moe_batched_k
link_spv_variants qwen4_moe_batched_gate_up_swiglu --feature=MoeKSpec.Op=GateUpSwiGLU \
  "$SBC_DIR/moe_batched_k.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_moe_batched_down --feature=MoeKSpec.Op=DownQ5K \
  "$SBC_DIR/moe_batched_k.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_mtp_experts_q4_k --feature=MoeKSpec.Op=DownQ4K \
  "$SBC_DIR/moe_batched_k.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"

# 8. Family C2: Unified MoE Batched IQ (replaces 14 GLSL .comp)
compile_kernel moe_batched_iq
for fmt in IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M; do
  lower=$(echo "$fmt" | tr '[:upper:]' '[:lower:]')
  link_spv_variants "qwen4_moe_batched_${lower}_gate_up" --feature="MoeIqSpec.Format=${fmt}" --feature=MoeIqSpec.Op=GateUp \
    "$SBC_DIR/moe_batched_iq.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
  link_spv_variants "qwen4_moe_batched_${lower}_down" --feature="MoeIqSpec.Format=${fmt}" --feature=MoeIqSpec.Op=Down \
    "$SBC_DIR/moe_batched_iq.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
done

# 12. Family B4: Unified Multi-Vector GEMV-M (replaces 12 GLSL .comp + 2 .glsl)
compile_kernel gemv_m
link_gemv_m() {
  local name="$1" format="$2" layout="${3:-Generic}" width="${4:-Dynamic}"
  link_spv_variants "$name" --feature="GemvMSpec.Format=$format" \
    --feature="GemvMSpec.Layout=$layout" --feature="GemvMSpec.Width=$width" \
    "$SBC_DIR/gemv_m.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
}
link_gemv_m lfm3_gemv_m_q4_k Q4_K
for width in 2 5; do
  link_gemv_m "lfm3_gemv_m_q4_k_m${width}" Q4_K Generic "M${width}"
done
link_gemv_m lfm3_gemv_m_q5_k Q5_K
link_gemv_m lfm3_gemv_m_q6_k Q6_K
link_gemv_m qwen4_gemv_m_f32 F32
link_gemv_m qwen4_gemv_m_bf16 BF16
link_gemv_m qwen4_gemv_m_q8_0 Q8_0
link_gemv_m qwen4_gemv_m_q6_k Q6_K
link_gemv_m qwen4_gemv_m_iq4_xs IQ4_XS
link_gemv_m qwen4_gemv_m_q8_0_small Q8_0 Rows1
link_gemv_m qwen4_gemv_m_q8_0_lds Q8_0 Rows4
link_gemv_m qwen4_gemv_m_bf16_lds BF16 Rows16
link_gemv_m qwen4_gemv_m_q6_k_lds Q6_K Rows16

# 13. Family E: Remaining LFM3 & LM-head kernels (replaces 10 GLSL .comp)
compile_kernel lfm3_fused_gate_up_swiglu_q4_k
link_spv_variants lfm3_fused_gate_up_swiglu_q4_k "$SBC_DIR/lfm3_fused_gate_up_swiglu_q4_k.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_fused_in_proj_conv_q4_k
link_spv_variants lfm3_fused_in_proj_conv_q4_k "$SBC_DIR/lfm3_fused_in_proj_conv_q4_k.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_lmhead_shortlist_q6_k
link_spv_variants qwen4_lmhead_shortlist_q6_k "$SBC_DIR/qwen4_lmhead_shortlist_q6_k.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"

# 16. Per-unit build fragments (quant.sh ran first with base shared libs).
for unit_script in shaders_bento/build.d/*.sh; do
  [ -f "$unit_script" ] || continue
  [ "$(basename "$unit_script")" = "quant.sh" ] && continue
  # shellcheck disable=SC1090
  source "$unit_script"
done
