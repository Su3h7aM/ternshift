#!/usr/bin/env bash
# Block attention residuals, loop controller, causal conv and activations
# (Inkling2 and other looped-depth models). Sourced after norm.sh, which
# compiles the reduce and norm_core libraries these kernels use.

compile_kernel block_mix
link_spv_variants block_mix "$SBC_DIR/block_mix.sbc" "${NORM_LIBS[@]}"

compile_kernel loop_ctrl
link_spv_variants loop_ctrl_concat --entry=concat "$SBC_DIR/loop_ctrl.sbc" "${NORM_LIBS[@]}"
link_spv_variants loop_ctrl_apply --entry=apply "$SBC_DIR/loop_ctrl.sbc" "${NORM_LIBS[@]}"

compile_kernel conv_causal
link_spv conv_causal.spv "$SBC_DIR/conv_causal.sbc"

compile_kernel activation
link_spv situ.spv --entry=situ "$SBC_DIR/activation.sbc" "$SBC_DIR/norm_core.sbc"
link_spv softcap.spv --entry=softcap "$SBC_DIR/activation.sbc" "$SBC_DIR/norm_core.sbc"
