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

link_spv_variants() {
  local base="$1"
  shift
  link_spv "${base}.spv"          --feature=subgroups::SubgroupSpec.Mode=Native   "$@"
  link_spv "${base}_portable.spv" --feature=subgroups::SubgroupSpec.Mode=Portable "$@"
  link_spv "${base}_subgroup.spv" --feature=subgroups::SubgroupSpec.Mode=Subgroup "$@"
}

# 1. Shared libraries
compile_lib quant_k
compile_lib subgroups
compile_lib iq_tables
compile_lib quant_iq

# 2. Family A1: Unified K-quant / Q8_0 / BF16 Prefill GEMM (5 GLSL .comp deleted)
compile_kernel gemm_k
for pair in "Q4_K:gemm_q4_k" "Q5_K:gemm_q5_k" "Q6_K:gemm_q6_k" "Q8_0:qwen4_gemm_q8_0" "BF16:qwen4_gemm_bf16"; do
  fmt="${pair%%:*}"
  out="${pair##*:}"
  link_spv "$out.spv" --feature="GemmSpec.Format=$fmt" --feature=GemmSpec.Header=Slice \
    "$SBC_DIR/gemm_k.sbc" "$SBC_DIR/quant_k.sbc"
done
for pair in "Q4_K:q4_k" "Q5_K:q5_k"; do
  fmt="${pair%%:*}"
  out="${pair##*:}"
  link_spv "lfm3_gemm_${out}_reuse_header.spv" --feature="GemmSpec.Format=$fmt" --feature=GemmSpec.Header=Block \
    "$SBC_DIR/gemm_k.sbc" "$SBC_DIR/quant_k.sbc"
done

# 3. Family A2: Unified IQ Prefill GEMM (8 GLSL .comp deleted; IQ3_S/IQ2_S tiled 128x64)
compile_lib gemm_iq_core
compile_kernel gemm_iq
for fmt in IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M; do
  lower=$(echo "$fmt" | tr '[:upper:]' '[:lower:]')
  link_spv "qwen4_gemm_${lower}.spv" --feature="IqGemmSpec.Format=${fmt}" \
    "$SBC_DIR/gemm_iq.sbc" "$SBC_DIR/gemm_iq_core.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/quant_k.sbc"
done
compile_kernel gemm_iq_grouped
for fmt in IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M; do
  lower=$(echo "$fmt" | tr '[:upper:]' '[:lower:]')
  link_spv "qwen4_gemm_grouped_${lower}.spv" --feature="IqGemmSpec.Format=${fmt}" \
    "$SBC_DIR/gemm_iq_grouped.sbc" "$SBC_DIR/gemm_iq_core.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/quant_k.sbc"
done

# 4. Family B1: Unified Dense / K-quant GEMV (replaces 6 GLSL .comp + gemv_q4_k.glsl)
compile_kernel gemv_dense
for pair in "Q4_K:gemv_q4_k" "Q5_K:gemv_q5_k" "Q6_K:gemv_q6_k" "Q8_0:gemv_q8_0" "BF16:gemv_bf16" "F32:qwen4_gemv_f32"; do
  fmt="${pair%%:*}"
  out="${pair##*:}"
  link_spv_variants "$out" --feature="DenseGemvSpec.Format=${fmt}" \
    "$SBC_DIR/gemv_dense.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/subgroups.sbc"
done

# 5. Family B2: Unified IQ GEMV (replaces 8 GLSL .comp)
compile_kernel gemv_iq
for fmt in IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M; do
  lower=$(echo "$fmt" | tr '[:upper:]' '[:lower:]')
  link_spv_variants "gemv_${lower}" --feature="IqGemvSpec.Format=${fmt}" \
    "$SBC_DIR/gemv_iq.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/subgroups.sbc"
done

# 6. Family B3: Unified K-split GEMV (replaces 3 GLSL .comp)
compile_kernel gemv_split_k
for fmt in Q4_K Q5_K Q6_K; do
  lower=$(echo "$fmt" | tr '[:upper:]' '[:lower:]')
  link_spv_variants "lfm3_gemv_split_${lower}" --feature="SplitGemvSpec.Format=${fmt}" \
    "$SBC_DIR/gemv_split_k.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/subgroups.sbc"
done

# 7. Family C1: Unified MoE Batched K/IQ4_XS (replaces 3 GLSL .comp)
compile_kernel moe_batched_k
link_spv_variants qwen4_moe_batched_gate_up_swiglu --feature=MoeKSpec.Op=GateUpSwiGLU \
  "$SBC_DIR/moe_batched_k.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_moe_batched_down --feature=MoeKSpec.Op=DownQ5K \
  "$SBC_DIR/moe_batched_k.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_mtp_experts_q4_k --feature=MoeKSpec.Op=DownQ4K \
  "$SBC_DIR/moe_batched_k.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"

# 8. Family C2: Unified MoE Batched IQ (replaces 14 GLSL .comp)
compile_kernel moe_batched_iq
for fmt in IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M; do
  lower=$(echo "$fmt" | tr '[:upper:]' '[:lower:]')
  link_spv_variants "qwen4_moe_batched_${lower}_gate_up" --feature="MoeIqSpec.Format=${fmt}" --feature=MoeIqSpec.Op=GateUp \
    "$SBC_DIR/moe_batched_iq.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/subgroups.sbc"
  link_spv_variants "qwen4_moe_batched_${lower}_down" --feature="MoeIqSpec.Format=${fmt}" --feature=MoeIqSpec.Op=Down \
    "$SBC_DIR/moe_batched_iq.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/subgroups.sbc"
done

# 9. Family D1: LFM3 Elementwise / Norm / ShortConv / Q6_K Embed (replaces 5 GLSL .comp)
compile_kernel lfm3_elementwise
link_spv lfm3_vec_add.spv --feature=BinOpSpec.Op=Add    "$SBC_DIR/lfm3_elementwise.sbc"
link_spv lfm3_swiglu.spv  --feature=BinOpSpec.Op=SwiGLU "$SBC_DIR/lfm3_elementwise.sbc"

compile_kernel lfm3_rms_norm
link_spv_variants lfm3_rms_norm "$SBC_DIR/lfm3_rms_norm.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_shortconv
link_spv lfm3_shortconv.spv "$SBC_DIR/lfm3_shortconv.sbc"

compile_kernel lfm3_embed_q6_k
link_spv lfm3_embed_q6_k.spv "$SBC_DIR/lfm3_embed_q6_k.sbc" "$SBC_DIR/quant_iq.sbc" "$SBC_DIR/quant_k.sbc"

# 10. Family D2: Qwen4 MoE Control Plane (replaces 4 GLSL .comp + 1 variant)
compile_kernel qwen4_moe_control
link_spv_variants qwen4_moe_route       --feature=RouteSpec.Batch=false "$SBC_DIR/qwen4_moe_control.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_moe_route_batch --feature=RouteSpec.Batch=true  "$SBC_DIR/qwen4_moe_control.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_moe_combine
link_spv qwen4_moe_combine.spv "$SBC_DIR/qwen4_moe_combine.sbc"

compile_kernel qwen4_moe_combine_batch
link_spv qwen4_moe_combine_batch.spv "$SBC_DIR/qwen4_moe_combine_batch.sbc"

# 11. Family D3: Qwen4 Hyper-Connections (replaces 2 GLSL .comp)
compile_kernel qwen4_hc
link_spv_variants qwen4_hc "$SBC_DIR/qwen4_hc.sbc" "$SBC_DIR/subgroups.sbc"
compile_kernel qwen4_hc_norm
link_spv_variants qwen4_hc_norm "$SBC_DIR/qwen4_hc_norm.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_hc_fused
link_spv_variants qwen4_hc_fused "$SBC_DIR/qwen4_hc_fused.sbc" "$SBC_DIR/subgroups.sbc"

# 12. Family B4: Unified Multi-Vector GEMV-M (replaces 12 GLSL .comp + 2 .glsl)
compile_kernel gemv_m
link_spv_variants lfm3_gemv_m_q4_k        --feature=GemvMSpec.Format=Q4_K   --feature=GemvMSpec.Layout=Generic "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants lfm3_gemv_m_q5_k        --feature=GemvMSpec.Format=Q5_K   --feature=GemvMSpec.Layout=Generic "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants lfm3_gemv_m_q6_k        --feature=GemvMSpec.Format=Q6_K   --feature=GemvMSpec.Layout=Generic "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_gemv_m_f32        --feature=GemvMSpec.Format=F32    --feature=GemvMSpec.Layout=Generic "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_gemv_m_bf16       --feature=GemvMSpec.Format=BF16   --feature=GemvMSpec.Layout=Generic "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_gemv_m_q8_0       --feature=GemvMSpec.Format=Q8_0   --feature=GemvMSpec.Layout=Generic "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_gemv_m_q6_k       --feature=GemvMSpec.Format=Q6_K   --feature=GemvMSpec.Layout=Generic "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_gemv_m_iq4_xs     --feature=GemvMSpec.Format=IQ4_XS --feature=GemvMSpec.Layout=Generic "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_gemv_m_q8_0_small --feature=GemvMSpec.Format=Q8_0   --feature=GemvMSpec.Layout=Rows1   "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_gemv_m_q8_0_lds   --feature=GemvMSpec.Format=Q8_0   --feature=GemvMSpec.Layout=Rows4   "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_gemv_m_bf16_lds   --feature=GemvMSpec.Format=BF16   --feature=GemvMSpec.Layout=Rows16  "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants qwen4_gemv_m_q6_k_lds   --feature=GemvMSpec.Format=Q6_K   --feature=GemvMSpec.Layout=Rows16  "$SBC_DIR/gemv_m.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"

# 13. Family E: Remaining LFM3 & LM-head kernels (replaces 10 GLSL .comp)
compile_kernel lfm3_argmax
link_spv_variants lfm3_argmax "$SBC_DIR/lfm3_argmax.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_embed_indirect_q6_k
link_spv lfm3_embed_indirect_q6_k.spv "$SBC_DIR/lfm3_embed_indirect_q6_k.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_fused_res_norm
link_spv_variants lfm3_fused_res_norm "$SBC_DIR/lfm3_fused_res_norm.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_qk_norm_rope_kv
link_spv_variants lfm3_qk_norm_rope_kv "$SBC_DIR/lfm3_qk_norm_rope_kv.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_fused_gate_up_swiglu_q4_k
link_spv_variants lfm3_fused_gate_up_swiglu_q4_k "$SBC_DIR/lfm3_fused_gate_up_swiglu_q4_k.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_fused_in_proj_conv_q4_k
link_spv_variants lfm3_fused_in_proj_conv_q4_k "$SBC_DIR/lfm3_fused_in_proj_conv_q4_k.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_lmhead_q6_k
link_spv_variants lfm3_lmhead_q6_k "$SBC_DIR/lfm3_lmhead_q6_k.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_lmhead_shortlist_q6_k
link_spv_variants qwen4_lmhead_shortlist_q6_k "$SBC_DIR/qwen4_lmhead_shortlist_q6_k.sbc" "$SBC_DIR/quant_k.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_flash_attn_prefill
link_spv_variants lfm3_flash_attn_prefill --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime "$SBC_DIR/lfm3_flash_attn_prefill.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants lfm3_flash_attn_prefill_values --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Runtime "$SBC_DIR/lfm3_flash_attn_prefill.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants lfm3_flash_attn_prefill_dim128 --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Dim128 "$SBC_DIR/lfm3_flash_attn_prefill.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel lfm3_gqa_attn
link_spv_variants lfm3_gqa_attn "$SBC_DIR/lfm3_gqa_attn.sbc" "$SBC_DIR/subgroups.sbc"
compile_kernel lfm3_gqa_split
link_spv_variants lfm3_gqa_split --feature=SplitGqa.Stage=Partition "$SBC_DIR/lfm3_gqa_split.sbc" "$SBC_DIR/subgroups.sbc"
link_spv lfm3_gqa_merge.spv --feature=SplitGqa.Stage=Merge --feature=subgroups::SubgroupSpec.Mode=Portable \
  "$SBC_DIR/lfm3_gqa_split.sbc" "$SBC_DIR/subgroups.sbc"

# 14. Family F: Qwen4 MoE Plan, MTP, and PLE (replaces 7 GLSL .comp)
compile_kernel qwen4_moe_plan
link_spv qwen4_moe_plan.spv "$SBC_DIR/qwen4_moe_plan.sbc"

compile_kernel qwen4_moe_plan_batch
link_spv qwen4_moe_plan_batch.spv "$SBC_DIR/qwen4_moe_plan_batch.sbc"

compile_kernel qwen4_mtp_argmax_finish
link_spv qwen4_mtp_argmax_finish.spv "$SBC_DIR/qwen4_mtp_argmax_finish.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_mtp_input
link_spv qwen4_mtp_input.spv "$SBC_DIR/qwen4_mtp_input.sbc" "$SBC_DIR/iq_tables.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_mtp_route
link_spv qwen4_mtp_route.spv "$SBC_DIR/qwen4_mtp_route.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_ple_conv
link_spv_variants qwen4_ple_conv "$SBC_DIR/qwen4_ple_conv.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_ple_batch
link_spv_variants qwen4_ple_batch "$SBC_DIR/qwen4_ple_batch.sbc" "$SBC_DIR/subgroups.sbc"

# 15. Family G: Qwen4 Gated DeltaNet (replaces 4 GLSL .comp)
compile_kernel qwen4_gdn
link_spv_variants qwen4_gdn "$SBC_DIR/qwen4_gdn.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_gdn_decode
link_spv_variants qwen4_gdn_decode "$SBC_DIR/qwen4_gdn_decode.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_gdn_trunk
link_spv_variants qwen4_gdn_trunk "$SBC_DIR/qwen4_gdn_trunk.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_gdn_prefill
link_spv_variants qwen4_gdn_prefill "$SBC_DIR/qwen4_gdn_prefill.sbc" "$SBC_DIR/subgroups.sbc"

# 16. Family H: Qwen4 QSA Sparse Attention (replaces 2 GLSL .comp)
compile_kernel qwen4_qsa_attn
link_spv_variants qwen4_qsa_attn "$SBC_DIR/qwen4_qsa_attn.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel qwen4_qsa_batch
link_spv_variants qwen4_qsa_batch "$SBC_DIR/qwen4_qsa_batch.sbc" "$SBC_DIR/subgroups.sbc"
