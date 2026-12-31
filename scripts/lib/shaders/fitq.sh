#!/usr/bin/env bash
# FITQ 2.0 modular trellis decode and GEMV shaders.

compile_lib fitq_decode
compile_kernel fitq_gemv_fq2p5
compile_kernel fitq_gemv_fq3

link_spv fitq_gemv_fq2p5.spv --entry=main \
  "$SBC_DIR/fitq_gemv_fq2p5.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/subgroups.sbc"
link_spv fitq_gemv_fq3.spv --entry=main \
  "$SBC_DIR/fitq_gemv_fq3.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/subgroups.sbc"
