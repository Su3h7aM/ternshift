compile_lib attn_core
compile_lib rope
compile_kernel attn_gqa
compile_kernel attn_qsa
compile_kernel qk_norm_rope

attn_libs=("$SBC_DIR/attn_core.sbc" "$SBC_DIR/rope.sbc" "$SBC_DIR/subgroups.sbc")

# Bento exports the selected function's name. Each Vulkan module has one
# entry, named main to match the compute pipeline loader.
link_attn() {
  local out="$1" entry="$2" mode="$3"
  shift 3
  SPV_ENTRY_NAME="$entry" link_spv "$out.spv" --entry="$entry" \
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
link_attn_variants attn_gqa_prefill prefill "$gqa_sbc" --feature=PrefillSpec.Values=AfterScore --feature=PrefillSpec.Width=Runtime
link_attn_variants attn_gqa_prefill_values prefill "$gqa_sbc" --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Runtime
link_attn_variants attn_gqa_prefill_dim128 prefill "$gqa_sbc" --feature=PrefillSpec.Values=BeforeScore --feature=PrefillSpec.Width=Dim128
link_attn_variants attn_gqa_decode decode "$gqa_sbc"
link_attn_variants attn_gqa_split split_decode "$gqa_sbc" --feature=SplitGqa.Stage=Partition
link_attn attn_gqa_merge split_decode Portable "$gqa_sbc" --feature=SplitGqa.Stage=Merge
link_attn_variants attn_qsa main "$SBC_DIR/attn_qsa.sbc"
link_attn_variants attn_qsa_mask mask_attention "$SBC_DIR/attn_qsa.sbc"
link_attn_variants qk_norm_rope main "$SBC_DIR/qk_norm_rope.sbc"
