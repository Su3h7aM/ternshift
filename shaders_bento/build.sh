#!/usr/bin/env bash
set -euo pipefail

BENTO="./build/bento-compile"
SBC_DIR="build/shaders/sbc"
OUT_DIR="build/shaders"

mkdir -p "$SBC_DIR" "$OUT_DIR"/{vulkan1.3,vulkan1.4}

compile_lib() {
  local name="$1"
  "$BENTO" --compile-sbc -I "$SBC_DIR" -o "$SBC_DIR/${name}.sbc" "shaders_bento/lib/${name}.bento"
}

compile_kernel() {
  local name="$1"
  "$BENTO" --compile-sbc -I "$SBC_DIR" -o "$SBC_DIR/${name}.sbc" "shaders_bento/kernels/${name}.bento"
}

link_spv() {
  local out="$1"
  shift
  link_spv_env vulkan1.2 "$OUT_DIR/$out" "$@"
  link_spv_env vulkan1.3 "$OUT_DIR/vulkan1.3/$out" "$@"
  link_spv_env vulkan1.4 "$OUT_DIR/vulkan1.4/$out" \
    --vk-subgroup-rotate --vk-signed-zero-inf-nan-preserve "$@"
}

link_spv_env() {
  local env="$1" path="$2"
  shift 2
  "$BENTO" --link-spirv --env="$env" -o "$path" "$@"
  if [[ ${SPV_ENTRY_NAME:-main} != main ]]; then
    spirv-dis --raw-id "$path" \
      | sed "/OpEntryPoint GLCompute/s/\"$SPV_ENTRY_NAME\"/\"main\"/" \
      | spirv-as --preserve-numeric-ids --target-env "$env" -o "$path"
  fi
  if [[ ${COMPACT_PUSH_BLOCK:-0} == 1 ]]; then
    spirv-opt --target-env="$env" --preserve-bindings --eliminate-dead-members "$path" -o "$path"
  fi
  spirv-val --target-env "$env" "$path"
}

link_spv_variants() {
  local base="$1"
  shift
  link_spv "${base}.spv"          --feature=subgroups::SubgroupSpec.Mode=Native   "$@"
  link_spv "${base}_portable.spv" --feature=subgroups::SubgroupSpec.Mode=Portable "$@"
  link_spv "${base}_subgroup.spv" --feature=subgroups::SubgroupSpec.Mode=Subgroup "$@"
}

# 1. Shared libraries (quant_decode compiled by build.d/quant.sh before kernels)
compile_lib subgroups
compile_lib topk
if [ -f "shaders_bento/build.d/quant.sh" ]; then
  # shellcheck source=shaders_bento/build.d/quant.sh
  source "shaders_bento/build.d/quant.sh"
fi

# 2. Per-unit build fragments (quant.sh ran first with base shared libs).
for unit_script in shaders_bento/build.d/*.sh; do
  [ -f "$unit_script" ] || continue
  [ "$(basename "$unit_script")" = "quant.sh" ] && continue
  # shellcheck disable=SC1090
  source "$unit_script"
done
