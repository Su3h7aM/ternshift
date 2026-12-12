#!/usr/bin/env bash

compile_kernel gather
COMPACT_PUSH_BLOCK=1 link_spv gather_q6_k.spv --feature=GatherSpec.Indirect=false --feature=subgroups::SubgroupSpec.Mode=Portable \
  "$SBC_DIR/gather.sbc" "$QUANT_SBC" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
link_spv gather_q6_k_indirect.spv --feature=GatherSpec.Indirect=true --feature=subgroups::SubgroupSpec.Mode=Portable \
  "$SBC_DIR/gather.sbc" "$QUANT_SBC" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
