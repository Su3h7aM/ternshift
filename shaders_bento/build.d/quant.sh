#!/usr/bin/env bash
# Work unit U1: shared quantized weight decode library.
# Sourced by shaders_bento/build.sh before kernel compilation/linking.

compile_lib quant_decode
QUANT_SBC="$SBC_DIR/quant_decode.sbc"
