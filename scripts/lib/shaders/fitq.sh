#!/usr/bin/env bash
# FITQ 2.0 3-layer modular Bento shaders:
#   Layer 1: fitq_decode (shared stdlib)
#   Layer 2: fitq_<code> (workload-agnostic base tile decode/dot library)
#   Layer 3: fitq_gemv_<code> / fitq_gemm_<code> (decode/prefill kernels)

compile_lib fitq_decode

for code in fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq1p75 fq2 fq2p5 fq3 fq3p5 fq4 fq4p5 fq5 fq5p5 fq6; do
  compile_lib "fitq_${code}"
done

for code in fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq1p75 fq2 fq2p5 fq3 fq3p5 fq4 fq4p5 fq5 fq5p5 fq6; do
  compile_kernel "fitq_gemv_${code}"
done

for code in fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq1p75 fq2 fq2p5 fq3 fq3p5 fq4 fq4p5 fq5 fq5p5 fq6; do
  link_spv "fitq_gemv_${code}.spv" --entry=main \
    "$SBC_DIR/fitq_gemv_${code}.sbc" "$SBC_DIR/fitq_${code}.sbc" "$SBC_DIR/fitq_decode.sbc" "$SBC_DIR/subgroups.sbc"
done
