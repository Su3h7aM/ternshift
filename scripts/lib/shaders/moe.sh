#!/usr/bin/env bash

compile_lib route_plan
compile_kernel moe_route
for mode in Single Batch Resident; do
  name="moe_route_${mode,,}"
  link_spv_variants "$name" --feature="RouteSpec.Mode=$mode" --feature="RouteSpec.Fused=false" --feature="RouteSpec.Coded=false" \
    --feature=RouteSpec.Gating=Softmax "$SBC_DIR/moe_route.sbc" "$SBC_DIR/route_plan.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
done
link_spv_variants "moe_route_fused" --feature="RouteSpec.Mode=Single" --feature="RouteSpec.Fused=true" --feature="RouteSpec.Coded=false" \
  --feature=RouteSpec.Gating=Softmax "$SBC_DIR/moe_route.sbc" "$SBC_DIR/route_plan.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants "moe_route_fused_coded" --feature="RouteSpec.Mode=Single" --feature="RouteSpec.Fused=true" --feature="RouteSpec.Coded=true" \
  --feature=RouteSpec.Gating=Softmax "$SBC_DIR/moe_route.sbc" "$SBC_DIR/route_plan.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
# Sigmoid gating with selection bias (Inkling2); the weight scale goes in floor_bits.
link_spv_variants "moe_route_sigmoid_batch" --feature="RouteSpec.Mode=Batch" --feature="RouteSpec.Fused=false" --feature="RouteSpec.Coded=false" \
  --feature=RouteSpec.Gating=Sigmoid "$SBC_DIR/moe_route.sbc" "$SBC_DIR/route_plan.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants "moe_route_sigmoid_fused" --feature="RouteSpec.Mode=Single" --feature="RouteSpec.Fused=true" --feature="RouteSpec.Coded=false" \
  --feature=RouteSpec.Gating=Sigmoid "$SBC_DIR/moe_route.sbc" "$SBC_DIR/route_plan.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel moe_plan
link_spv moe_plan.spv --feature=PlanSpec.Batch=false --feature=PlanSpec.Coded=false "$SBC_DIR/moe_plan.sbc" "$SBC_DIR/route_plan.sbc"
link_spv moe_plan_batch.spv --feature=PlanSpec.Batch=true --feature=PlanSpec.Coded=false "$SBC_DIR/moe_plan.sbc" "$SBC_DIR/route_plan.sbc"
link_spv moe_plan_batch_coded.spv --feature=PlanSpec.Batch=true --feature=PlanSpec.Coded=true "$SBC_DIR/moe_plan.sbc" "$SBC_DIR/route_plan.sbc"
link_spv moe_plan_batch_coded_wide.spv --entry=wide --feature=PlanSpec.Batch=true --feature=PlanSpec.Coded=true "$SBC_DIR/moe_plan.sbc" "$SBC_DIR/route_plan.sbc"

# Prefill expert buckets and gemm_grouped tiles, planned on the GPU.
compile_kernel moe_bucket
link_spv moe_bucket.spv --feature=subgroups::SubgroupSpec.Mode=Portable "$SBC_DIR/moe_bucket.sbc" "$SBC_DIR/route_plan.sbc" "$SBC_DIR/subgroups.sbc"

compile_kernel moe_combine
link_spv moe_combine.spv --feature=CombineSpec.Batch=false --feature=CombineSpec.Shared=true "$SBC_DIR/moe_combine.sbc"
link_spv moe_combine_batch.spv --feature=CombineSpec.Batch=true --feature=CombineSpec.Shared=true "$SBC_DIR/moe_combine.sbc"
link_spv moe_combine_no_shared.spv --feature=CombineSpec.Batch=false --feature=CombineSpec.Shared=false "$SBC_DIR/moe_combine.sbc"
link_spv moe_combine_batch_no_shared.spv --feature=CombineSpec.Batch=true --feature=CombineSpec.Shared=false "$SBC_DIR/moe_combine.sbc"

compile_lib reduce
compile_kernel argmax
link_spv_variants argmax_partial --feature=ArgmaxSpec.Finish=false \
  "$SBC_DIR/argmax.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/reduce.sbc" "$SBC_DIR/subgroups.sbc"
link_spv_variants argmax_finish --feature=ArgmaxSpec.Finish=true \
  "$SBC_DIR/argmax.sbc" "$SBC_DIR/topk.sbc" "$SBC_DIR/reduce.sbc" "$SBC_DIR/subgroups.sbc"
