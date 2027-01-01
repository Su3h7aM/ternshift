#!/usr/bin/env bash

compile_lib gdn_core
GDN_LIBS=("$SBC_DIR/gdn_core.sbc" "${NORM_LIBS[@]}")

compile_kernel gdn
link_spv_variants gdn_decode --feature=GdnSpec.Phase=Decode "$SBC_DIR/gdn.sbc" "${GDN_LIBS[@]}"
link_spv_variants gdn_prefill --feature=GdnSpec.Phase=Prefill "$SBC_DIR/gdn.sbc" "${GDN_LIBS[@]}"
link_spv_variants gdn_prefill_wg256 --entry=main_256 --feature=GdnSpec.Phase=Prefill "$SBC_DIR/gdn.sbc" "${GDN_LIBS[@]}"

# Subgroups of 64 only: other devices walk the state with gdn_prefill operation 1.
compile_kernel gdn_walk
link_spv gdn_walk.spv --entry=main --feature=subgroups::SubgroupSpec.Mode=Native "$SBC_DIR/gdn_walk.sbc" "${GDN_LIBS[@]}"

compile_kernel gdn_verify
link_spv_variants gdn_verify --feature=VerifySpec.ConvolvedGate=false "$SBC_DIR/gdn_verify.sbc" "${GDN_LIBS[@]}"
link_spv_variants gdn_reference --feature=VerifySpec.ConvolvedGate=true "$SBC_DIR/gdn_verify.sbc" "${GDN_LIBS[@]}"

compile_kernel ple
link_spv_variants ple "$SBC_DIR/ple.sbc" "${NORM_LIBS[@]}"
