#!/usr/bin/env bash
# Shared vision encoder ops (ViT): LayerNorm, depthwise 2D conv, axial 2D
# RoPE, elementwise activations/gating and spatial merge. Sourced after norm.sh
# (NORM_LIBS) and attn.sh/gemm.sh/gemv.sh.

compile_kernel layernorm
link_spv_variants layernorm "$SBC_DIR/layernorm.sbc" "${NORM_LIBS[@]}"

compile_lib conv2d_core
compile_kernel conv2d
link_spv conv2d.spv "$SBC_DIR/conv2d.sbc" "$SBC_DIR/conv2d_core.sbc"

compile_kernel rope2d
link_spv_variants rope2d "$SBC_DIR/rope2d.sbc" "${NORM_LIBS[@]}"

compile_kernel elementwise
link_spv elementwise.spv "$SBC_DIR/elementwise.sbc" "$SBC_DIR/norm_core.sbc"

compile_kernel spatial_merge
link_spv spatial_merge.spv "$SBC_DIR/spatial_merge.sbc"

compile_kernel transpose2d
link_spv transpose2d.spv "$SBC_DIR/transpose2d.sbc"
