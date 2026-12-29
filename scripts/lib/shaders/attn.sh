compile_lib attn_core
compile_lib qsa_core
compile_lib rope
compile_kernel attn_gqa
compile_kernel attn_qsa
compile_kernel attn_qsa_prefill
compile_kernel attn_qsa_split
compile_kernel qsa_score
compile_kernel qsa_select
compile_kernel qk_norm_rope
compile_kernel attn_rel

attn_libs=("$SBC_DIR/attn_core.sbc" "$SBC_DIR/qsa_core.sbc" "$SBC_DIR/rope.sbc" "$SBC_DIR/subgroups.sbc" "$QUANT_SBC")

link_attn() {
  local out="$1" entry="$2" mode="$3"
  shift 3
  link_spv "$out.spv" --entry="$entry" \
    --feature="subgroups::SubgroupSpec.Mode=$mode" "$@" "${attn_libs[@]}"
}

link_attn_variants() {
  local out="$1" entry="$2"
  shift 2
  link_attn "$out"          "$entry" Native   "$@"
  link_attn "${out}_portable" "$entry" Portable "$@"
  link_attn "${out}_subgroup" "$entry" Subgroup "$@"
}

gqa_sbc="$SBC_DIR/attn_gqa.sbc"
# kv FORMAT [VALUE_FORMAT]: the attn_core::KvSpec features for K and V (V defaults to K).
kv() {
  printf '%s\n' "--feature=attn_core::KvSpec.Key=$1" "--feature=attn_core::KvSpec.Value=${2:-$1}"
}
mapfile -t kv_f16 < <(kv F16)
mapfile -t kv_f32 < <(kv F32)
mapfile -t kv_runtime < <(kv Runtime)
mapfile -t kv_q8_0 < <(kv Q8_0)
# ext BIAS SINK GATE: the attn_core::AttnExt hooks. LFM3 and Qwen4 link
# ext_none; Inkling2 links ext_rel (relative-bias table, sink logit, per-element gate).
ext() {
  printf '%s\n' "--feature=attn_core::AttnExt.Bias=$1" "--feature=attn_core::AttnExt.Sink=$2" "--feature=attn_core::AttnExt.Gate=$3"
}
mapfile -t ext_none < <(ext None None Head)
mapfile -t ext_rel < <(ext Table Logit Element)
split4=(--feature=SplitGqa.Stage=Partition --feature=SplitGqa.Heads=Four)
link_attn_variants attn_gqa_prefill prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Causal "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_prefill_values prefill "$gqa_sbc" --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Causal "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_prefill_dim128 prefill "$gqa_sbc" --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Dim128 --feature=PrefillSpec.Mask=Causal "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_decode decode "$gqa_sbc" "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_split split_decode "$gqa_sbc" "${split4[@]}" "${kv_f16[@]}" "${ext_none[@]}"
# Other KV cache formats (--cache-type-k/-v): one variant per kernel reads every
# format through attn_core's runtime format dispatch. Linking with another
# KvSpec specializes a kernel to one K/V format pair with no dispatch.
link_attn_variants attn_gqa_prefill_typed prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Causal "${kv_runtime[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_decode_typed decode "$gqa_sbc" "${kv_runtime[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_split_typed split_decode "$gqa_sbc" "${split4[@]}" "${kv_runtime[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_split_q8_0 split_decode "$gqa_sbc" "${split4[@]}" "${kv_q8_0[@]}" "${ext_none[@]}"
link_attn attn_gqa_merge split_decode Portable "$gqa_sbc" --feature=SplitGqa.Stage=Merge --feature=SplitGqa.Heads=Four "${ext_none[@]}"
# Inkling2: relative-bias table, sink and per-element gate on the shared kernels.
# Split decode needs 128-wide heads and 3 query heads per KV head.
link_attn_variants attn_gqa_prefill_rel prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Causal "${kv_f16[@]}" "${ext_rel[@]}"
link_attn_variants attn_gqa_prefill_rel_dim128 prefill "$gqa_sbc" --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Dim128 --feature=PrefillSpec.Mask=Causal "${kv_f16[@]}" "${ext_rel[@]}"
# DFlash block diffusion: bidirectional attention of the block over the causal context.
link_attn_variants attn_gqa_prefill_block prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Block "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_prefill_block_dim128 prefill "$gqa_sbc" --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Dim128 --feature=PrefillSpec.Mask=Block "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_prefill_block_f32 prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Block "${kv_f32[@]}" "${ext_none[@]}"
# Packed bidirectional sets with attention scopes (LFM3 d1 decision models).
link_attn_variants attn_gqa_prefill_scope prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Scope "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_prefill_scope_dim128 prefill "$gqa_sbc" --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Dim128 --feature=PrefillSpec.Mask=Scope "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_prefill_scope_typed prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Scope "${kv_runtime[@]}" "${ext_none[@]}"
# Tree-masked speculative verification (LFM3-DFlash2).
link_attn_variants attn_gqa_prefill_tree prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Tree "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_prefill_tree_dim128 prefill "$gqa_sbc" --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Dim128 --feature=PrefillSpec.Mask=Tree "${kv_f16[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_prefill_tree_typed prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Tree "${kv_runtime[@]}" "${ext_none[@]}"
link_attn_variants attn_gqa_prefill_rel_typed prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime --feature=PrefillSpec.Mask=Causal "${kv_runtime[@]}" "${ext_rel[@]}"
split3=(--feature=SplitGqa.Stage=Partition --feature=SplitGqa.Heads=Three)
link_attn_variants attn_gqa_split_rel_gqa3 split_decode "$gqa_sbc" "${split3[@]}" "${kv_f16[@]}" "${ext_rel[@]}"
link_attn_variants attn_gqa_split_rel_gqa3_typed split_decode "$gqa_sbc" "${split3[@]}" "${kv_runtime[@]}" "${ext_rel[@]}"
link_attn attn_gqa_merge_rel split_decode Portable "$gqa_sbc" --feature=SplitGqa.Stage=Merge --feature=SplitGqa.Heads=Three "${ext_rel[@]}"
link_attn_variants attn_qsa main "$SBC_DIR/attn_qsa.sbc" "${kv_f16[@]}"
link_attn_variants attn_qsa_prefill main "$SBC_DIR/attn_qsa_prefill.sbc" "${kv_f16[@]}"
link_attn attn_qsa_split main Portable "$SBC_DIR/attn_qsa_split.sbc" "${kv_f16[@]}"
link_attn_variants attn_qsa_mask mask_attention "$SBC_DIR/attn_qsa.sbc" "${kv_f16[@]}"
link_attn_variants qk_norm_rope main "$SBC_DIR/qk_norm_rope.sbc" "${kv_f16[@]}"
link_attn_variants qk_norm_rope_typed main "$SBC_DIR/qk_norm_rope.sbc" "${kv_runtime[@]}"
link_attn_variants qk_norm_rope_tree tree "$SBC_DIR/qk_norm_rope.sbc" "${kv_f16[@]}"
link_attn_variants qk_norm_rope_tree_typed tree "$SBC_DIR/qk_norm_rope.sbc" "${kv_runtime[@]}"
# Relative-bias GQA with sinks and clipped queries (Inkling2): prep clips Q and R
# and stores K/V for the attn_gqa *_rel variants.
link_attn_variants attn_rel_prep prep "$SBC_DIR/attn_rel.sbc" "${kv_f16[@]}"
link_attn_variants attn_rel_prep_typed prep "$SBC_DIR/attn_rel.sbc" "${kv_runtime[@]}"
link_spv attn_rel_bias16.spv --entry=bias16 "$SBC_DIR/attn_rel.sbc" "$SBC_DIR/attn_core.sbc" "$SBC_DIR/subgroups.sbc" "$QUANT_SBC"
link_spv qsa_score.spv --entry=main "$SBC_DIR/qsa_score.sbc" "$SBC_DIR/qsa_core.sbc" "$SBC_DIR/subgroups.sbc"
link_spv qsa_score_prefill.spv --entry=prefill "$SBC_DIR/qsa_score.sbc" "$SBC_DIR/qsa_core.sbc" "$SBC_DIR/subgroups.sbc"
link_spv qsa_score_drafter.spv --entry=drafter "$SBC_DIR/qsa_score.sbc" "$SBC_DIR/qsa_core.sbc" "$SBC_DIR/subgroups.sbc"
link_spv qsa_select.spv --entry=main "$SBC_DIR/qsa_select.sbc" --feature=subgroups::SubgroupSpec.Mode=Portable "$SBC_DIR/qsa_core.sbc" "$SBC_DIR/subgroups.sbc"
