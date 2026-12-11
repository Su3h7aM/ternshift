#!/usr/bin/env bash

compile_kernel moe_route
for mode in Single Batch Resident; do
  name="moe_route_${mode,,}"
  COMPACT_PUSH_BLOCK=1 link_spv_variants "$name" --feature="RouteSpec.Mode=$mode" \
    "$SBC_DIR/moe_route.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
done

compile_kernel moe_plan
COMPACT_PUSH_BLOCK=1 link_spv moe_plan.spv --feature=PlanSpec.Batch=false "$SBC_DIR/moe_plan.sbc"
link_spv moe_plan_batch.spv --feature=PlanSpec.Batch=true "$SBC_DIR/moe_plan.sbc"

compile_kernel moe_combine
COMPACT_PUSH_BLOCK=1 link_spv moe_combine.spv --feature=CombineSpec.Batch=false "$SBC_DIR/moe_combine.sbc"
link_spv moe_combine_batch.spv --feature=CombineSpec.Batch=true "$SBC_DIR/moe_combine.sbc"

compile_kernel argmax
link_spv_variants argmax_partial --feature=ArgmaxSpec.Finish=false \
  "$SBC_DIR/argmax.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
COMPACT_PUSH_BLOCK=1 link_spv_variants argmax_finish --feature=ArgmaxSpec.Finish=true \
  "$SBC_DIR/argmax.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
