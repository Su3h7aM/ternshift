#!/usr/bin/env bash
# FITQ 2.0 3-layer modular Bento shaders:
#   Layer 1: fitq_decode (shared stdlib)
#   Layer 2: fitq_<code> (workload-agnostic base tile decode/dot library)
#   Layer 3: fitq_gemv_<code> / fitq_gemm_<code> (decode/prefill kernels)

compile_lib fitq_decode
compile_lib fitq_fq2p5
compile_lib fitq_fq3

compile_kernel fitq_gemv_fq2p5
compile_kernel fitq_gemv_fq3

link_spv fitq_gemv_fq2p5.spv --entry=main \
  "$SBC_DIR/fitq_gemv_fq2p5.sbc" "$SBC_DIR/fitq_fq2p5.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/subgroups.sbc"
link_spv fitq_gemv_fq3.spv --entry=main \
  "$SBC_DIR/fitq_gemv_fq3.sbc" "$SBC_DIR/fitq_fq3.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/subgroups.sbc"
