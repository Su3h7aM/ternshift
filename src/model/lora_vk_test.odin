package model

import "core:fmt"
import "core:slice"
import "core:testing"
import "../vk"

@(private)
lora_vk_test_adapter :: proc(rank, rows, cols: int, scale: f32, seed: f32) -> LoRA_Adapter {
	adapter := LoRA_Adapter{user_scale = scale}
	adapter.pairs = make(map[string]LoRA_Pair)
	a := make([]f32, rank*cols)
	b := make([]f32, rows*rank)
	for index in 0 ..< len(a) {
		a[index] = (f32(index%13) - 6.0 + seed) * 0.03
	}
	for index in 0 ..< len(b) {
		b[index] = (f32(index%11) - 5.0 - seed) * 0.02
	}
	name := "blk.0.attn_q.weight"
	adapter.pairs[name] = LoRA_Pair{
		name  = name,
		rank  = rank,
		rows  = rows,
		cols  = cols,
		scale = 1.25,
		a     = a,
		b     = b,
	}
	return adapter
}

@(private)
lora_vk_test_adapter_destroy :: proc(adapter: ^LoRA_Adapter) {
	for _, pair in adapter.pairs {
		delete(pair.a)
		delete(pair.b)
	}
	delete(adapter.pairs)
	adapter^ = {}
}

@(private)
lora_vk_test_run_apply :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rt: ^LoRA_Vk_Runtime,
	src_data: []f32,
	tokens, rows, cols: int,
) -> (got: []f32, ok: bool) {
	src, src_err := vk.create_buffer(ctx, u64(len(src_data))*size_of(f32), .Device_Local)
	if !testing.expectf(t, src_err == .None, "create source buffer: %s", vk.vk_error_string(src_err)) {
		return nil, false
	}
	defer vk.destroy_buffer(ctx, &src)
	dst, dst_err := vk.create_buffer(ctx, u64(tokens*rows)*size_of(f32), .Device_Local)
	if !testing.expectf(t, dst_err == .None, "create destination buffer: %s", vk.vk_error_string(dst_err)) {
		return nil, false
	}
	defer vk.destroy_buffer(ctx, &dst)
	if err := vk.upload_bytes(ctx, &src, slice.to_bytes(src_data)); err != .None {
		testing.expectf(t, false, "upload source: %s", vk.vk_error_string(err))
		return nil, false
	}
	zeros := make([]f32, tokens*rows, context.temp_allocator)
	if err := vk.upload_bytes(ctx, &dst, slice.to_bytes(zeros)); err != .None {
		testing.expectf(t, false, "zero destination: %s", vk.vk_error_string(err))
		return nil, false
	}
	command, cmd_err := vk.cmd_begin(ctx)
	if !testing.expectf(t, cmd_err == .None, "begin command: %s", vk.vk_error_string(cmd_err)) {
		return nil, false
	}
	src_view := LoRA_Vk_View{buffer = &src, offset_bytes = 0, row_stride = cols}
	dst_view := LoRA_Vk_View{buffer = &dst, offset_bytes = 0, row_stride = rows}
	if err := lora_vk_apply(rt, &command, "blk.0.attn_q.weight", src_view, dst_view, tokens); err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "apply LoRA: %s", vk.vk_error_string(err))
		return nil, false
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "submit LoRA: %s", vk.vk_error_string(err))
		return nil, false
	}
	result := make([]f32, tokens*rows)
	if err := vk.download_bytes(ctx, &dst, slice.to_bytes(result)); err != .None {
		testing.expectf(t, false, "download LoRA result: %s", vk.vk_error_string(err))
		delete(result)
		return nil, false
	}
	return result, true
}

@(test)
test_lora_vk_numeric_and_runtime_replacement :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU LoRA test: %s", vk.vk_error_string(err))
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping GPU LoRA test: device has no push descriptors")
		return
	}
	rank, rows, cols, tokens := 3, 5, 7, 2
	src_data := make([]f32, tokens*cols)
	defer delete(src_data)
	for index in 0 ..< len(src_data) {
		src_data[index] = f32(index%7-3)*0.25 + f32(index%5)*0.1
	}
	adapter := lora_vk_test_adapter(rank, rows, cols, 0.75, 0.4)
	defer lora_vk_test_adapter_destroy(&adapter)
	rt: LoRA_Vk_Runtime
	if failure := lora_vk_runtime_set(&ctx, &rt, &adapter, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "runtime set: %s", failure)
		delete(failure)
		return
	}
	defer lora_vk_runtime_destroy(&rt)
	got, ok := lora_vk_test_run_apply(t, &ctx, &rt, src_data, tokens, rows, cols)
	if !ok {
		return
	}
	defer delete(got)
	pair := adapter.pairs["blk.0.attn_q.weight"]
	want := make([]f32, tokens*rows)
	defer delete(want)
	lora_apply_pair(&adapter, pair, want, src_data, tokens)
	expect_slices_close(t, "GPU LoRA matches CPU", got, want, 1e-4)

	// Replacing the adapter swaps the complete GPU pair set and scale.
	replacement := lora_vk_test_adapter(rank, rows, cols, 1.0, -0.7)
	defer lora_vk_test_adapter_destroy(&replacement)
	if failure := lora_vk_runtime_set(&ctx, &rt, &replacement, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "replace runtime: %s", failure)
		delete(failure)
		return
	}
	got2, ok2 := lora_vk_test_run_apply(t, &ctx, &rt, src_data, tokens, rows, cols)
	if !ok2 {
		return
	}
	defer delete(got2)
	pair2 := replacement.pairs["blk.0.attn_q.weight"]
	want2 := make([]f32, tokens*rows)
	defer delete(want2)
	lora_apply_pair(&replacement, pair2, want2, src_data, tokens)
	expect_slices_close(t, "replacement GPU LoRA matches CPU", got2, want2, 1e-4)

	// A malformed replacement fails before the old runtime is detached.
	bad := replacement
	bad_pairs := make(map[string]LoRA_Pair)
	bad_pair := pair2
	bad_pair.a = bad_pair.a[:len(bad_pair.a)-1]
	bad_pairs["blk.0.attn_q.weight"] = bad_pair
	bad.pairs = bad_pairs
	defer delete(bad_pairs)
	if failure := lora_vk_runtime_set(&ctx, &rt, &bad, 8, context.allocator); failure == "" {
		testing.expect(t, false, "malformed adapter replacement must fail")
	} else {
		delete(failure)
	}
	got3, ok3 := lora_vk_test_run_apply(t, &ctx, &rt, src_data, tokens, rows, cols)
	if !ok3 {
		return
	}
	defer delete(got3)
	expect_slices_close(t, "failed replacement keeps the old GPU LoRA", got3, want2, 1e-4)

	if failure := lora_vk_runtime_set(&ctx, &rt, nil, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "unload runtime: %s", failure)
		delete(failure)
	} else {
		testing.expect(t, !lora_vk_active(&rt), "unload must clear the active GPU adapter")
	}
}
