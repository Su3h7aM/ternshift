#!/usr/bin/env bash

for format in "${QUANT_FORMATS[@]}"; do
  compile_quant_kernel gather "$format"
  lower="${format,,}"
  COMPACT_PUSH_BLOCK=1 link_spv "gather_${lower}.spv" \
    --feature=GatherSpec.Indirect=false \
    --feature=subgroups::SubgroupSpec.Mode=Portable \
    "$SBC_DIR/gather_${lower}.sbc" "$QUANT_SBC" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
  link_spv "gather_${lower}_indirect.spv" \
    --feature=GatherSpec.Indirect=true \
    --feature=subgroups::SubgroupSpec.Mode=Portable \
    "$SBC_DIR/gather_${lower}.sbc" "$QUANT_SBC" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
done
