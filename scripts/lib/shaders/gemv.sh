compile_lib matvec_core
compile_kernel gemv_split

link_gemv() {
  local name="$1" format="$2" op="$3" columns="${4:-M1}" geometry="${5:-Row4}"
  local entry=main
  if [[ $columns == M1 && $format =~ ^Q[45]_K$ && $op =~ ^(Dense|ExpertDown|ExpertRows|ExpertGateUp)$ ]]; then
    entry=aligned_k
  elif [[ $columns == M1 && $format =~ ^Q[45]_K$ && $op == GateUp ]]; then
    entry=aligned_k_gate_up
  fi
  link_spv_variants "$name" --entry="$entry" \
    --feature="GemvSpec.Op=$op" --feature="GemvSpec.Columns=$columns" \
    --feature="GemvSpec.Geometry=$geometry" \
    "$SBC_DIR/gemv_${format,,}.sbc" "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
}

for format in "${QUANT_FORMATS[@]}"; do
  compile_quant_kernel gemv "$format"
  name="gemv_${format,,}"
  link_gemv "$name" "$format" Dense
  link_gemv "gemv_expert_${format,,}_gate_up" "$format" ExpertGateUp
  link_gemv "gemv_expert_${format,,}_down" "$format" ExpertDown
  link_gemv "gemv_expert_${format,,}_rows" "$format" ExpertRows
  link_gemv "gemv_indexed_${format,,}" "$format" Indexed
done

for format in Q4_K Q5_K Q6_K Q8_0 BF16 F32 IQ4_XS IQ3_XXS IQ2_S; do
  split_entry=main
  [[ $format =~ ^Q[45]_K$ ]] && split_entry=aligned_k
  link_spv_variants "gemv_split_${format,,}" --entry="$split_entry" --feature="SplitGemvSpec.Format=$format" --feature="SplitGemvSpec.Rows=R6" \
    "$SBC_DIR/gemv_split.sbc" "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
  link_spv_variants "gemv_split_${format,,}_r1" --entry="$split_entry" --feature="SplitGemvSpec.Format=$format" --feature="SplitGemvSpec.Rows=R1" \
    "$SBC_DIR/gemv_split.sbc" "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
  link_spv_variants "gemv_split_${format,,}_r2" --entry="$split_entry" --feature="SplitGemvSpec.Format=$format" --feature="SplitGemvSpec.Rows=R2" \
    "$SBC_DIR/gemv_split.sbc" "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"
done
link_spv_variants "gemv_split_f32_m" --entry=f32_multi --feature="SplitGemvSpec.Format=F32" --feature="SplitGemvSpec.Rows=R1" \
  "$SBC_DIR/gemv_split.sbc" "$SBC_DIR/matvec_core.sbc" "$QUANT_SBC" "$SBC_DIR/subgroups.sbc"

link_gemv gemv_gate_up_q4_k Q4_K GateUp
link_gemv gemv_shared_gate_up_q8_0 Q8_0 GateUp
link_gemv gemv_conv_q4_k Q4_K Conv

multi_formats=(F32 BF16 Q8_0 IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M
               Q4_0 Q4_1 Q5_0 Q5_1 Q2_K Q3_K IQ4_NL F16 Q2_0)
for format in Q4_K Q5_K Q6_K "${multi_formats[@]}"; do
  link_gemv "gemv_m_${format,,}" "$format" Dense Dynamic
done
for format in IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M Q4_0 Q4_1 Q5_0 Q5_1 Q2_K Q3_K IQ4_NL F16 Q2_0; do
  for columns in 2 3 4; do
    link_gemv "gemv_expert_${format,,}_g${columns}" "$format" ExpertRows "M${columns}"
  done
done
link_gemv gemv_m_q8_0_small Q8_0 Dense Dynamic Rows1
link_gemv gemv_m_q8_0_lds Q8_0 Dense Dynamic Rows4
link_gemv gemv_m_bf16_lds BF16 Dense Dynamic Rows16
link_gemv gemv_m_q6_k_lds Q6_K Dense Dynamic Rows16

for columns in 2 3 4 5; do
  for format in Q4_K Q5_K Q6_K "${multi_formats[@]}"; do
    link_gemv "gemv_${format,,}_m${columns}" "$format" Dense "M${columns}"
  done
  # LDS-staged activations (Rows16, K a multiple of 256).
  # Only formats registered in VK_GEMV_M_LDS.
  for format in Q4_K Q5_K Q6_K Q8_0 IQ4_XS IQ3_XXS Q2_0; do
    link_gemv "gemv_${format,,}_lds_m${columns}" "$format" Dense "M${columns}" Rows16
  done
  link_gemv "gemv_gate_up_q4_k_m${columns}" Q4_K GateUp "M${columns}"
  link_gemv "gemv_gate_up_q4_k_lds_m${columns}" Q4_K GateUp "M${columns}" Rows16
  link_gemv "gemv_conv_q4_k_m${columns}" Q4_K Conv "M${columns}"
done
