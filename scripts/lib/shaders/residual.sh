#!/usr/bin/env bash
# Block attention residuals, loop controller, causal conv and activations
# (Inkling2 and other looped-depth models). Sourced after norm.sh, which
# compiles the reduce and norm_core libraries these kernels use.

compile_kernel block_mix
link_spv_variants block_mix --feature="MixSpec.Pair=false" "$SBC_DIR/block_mix.sbc" "${NORM_LIBS[@]}"
link_spv_variants block_mix_pair --feature="MixSpec.Pair=true" "$SBC_DIR/block_mix.sbc" "${NORM_LIBS[@]}"

compile_kernel loop_ctrl
link_spv_variants loop_ctrl_concat --entry=concat "$SBC_DIR/loop_ctrl.sbc" "${NORM_LIBS[@]}"
link_spv_variants loop_ctrl_apply --entry=apply "$SBC_DIR/loop_ctrl.sbc" "${NORM_LIBS[@]}"

compile_kernel conv_causal
link_spv conv_causal.spv "$SBC_DIR/conv_causal.sbc"

compile_kernel activation
link_spv situ.spv --entry=situ "$SBC_DIR/activation.sbc" "$SBC_DIR/norm_core.sbc"
link_spv softcap.spv --entry=softcap "$SBC_DIR/activation.sbc" "$SBC_DIR/norm_core.sbc"
link_spv act_quant.spv --entry=quantize_q8_0 "$SBC_DIR/activation.sbc" "$SBC_DIR/norm_core.sbc"

# DFlash draft head: tap mix, Markov gate and draft logits.
compile_kernel dflash
DFLASH_LIBS=("${NORM_LIBS[@]}" "$SBC_DIR/topk.sbc")
link_spv_variants dflash_tap_mix --entry=tap_mix "$SBC_DIR/dflash.sbc" "${DFLASH_LIBS[@]}"
for entry in markov_gate logit_mix; do
  link_spv "dflash_${entry}.spv" --entry="$entry" --feature=subgroups::SubgroupSpec.Mode=Portable \
    "$SBC_DIR/dflash.sbc" "${DFLASH_LIBS[@]}"
done
link_spv dflash2_dyn_conv.spv --entry=dyn_conv --feature=subgroups::SubgroupSpec.Mode=Portable \
  "$SBC_DIR/dflash.sbc" "${DFLASH_LIBS[@]}"
link_spv_variants dflash2_top16_lse_partial --entry=top16_lse_partial "$SBC_DIR/dflash.sbc" "${DFLASH_LIBS[@]}"
