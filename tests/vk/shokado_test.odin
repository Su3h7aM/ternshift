package vk

import "core:slice"
import "core:testing"

@(test)
shokado_integer_limits :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {return}
	defer vk_destroy(&ctx)
	compiler := embedded_bento()
	std, diagnostics, err := bento_compile_sbc(&compiler, "std.bento", #load("../../src/shokado/std.bento", string))
	defer delete(std)
	defer delete(diagnostics)
	if !testing.expect(t, err == .None, diagnostics) {return}
	entry, source_diag, source_err := bento_compile_sbc(&compiler, "limits.bento", `
import std;
struct Bindings { [[storage(0)]] data: [array; _]u32 }
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (d: std::Dispatch) {
	let index = d.thread.id.x;
	let left = cs.data[index / 8];
	let right = cs.data[index % 8];
	let base = 8 + index * 10;
	cs.data[base] = std::add_sat(left, right);
	cs.data[base + 1] = std::sub_sat(left, right);
	cs.data[base + 2] = std::abs_diff(left, right);
	cs.data[base + 3] = std::hadd(left, right);
	cs.data[base + 4] = std::rhadd(left, right);
	let first = left as i32;
	let second = right as i32;
	cs.data[base + 5] = std::add_sat(first, second) as u32;
	cs.data[base + 6] = std::sub_sat(first, second) as u32;
	cs.data[base + 7] = std::abs_diff(first, second);
	cs.data[base + 8] = std::hadd(first, second) as u32;
	cs.data[base + 9] = std::rhadd(first, second) as u32;
}`, {std})
	defer delete(entry)
	defer delete(source_diag)
	if !testing.expect(t, source_err == .None, source_diag) {return}
	bytes, link_diag, link_err := bento_link_spirv(&compiler, {std, entry}, {entry = "main", environment = "vulkan1.2", flags = {.Opt}})
	defer delete(bytes)
	defer delete(link_diag)
	if !testing.expect(t, link_err == .None, link_diag) {return}
	pipeline, pipeline_err := create_compute_pipeline(&ctx, slice.reinterpret([]u32, bytes), 1)
	if !testing.expect_value(t, pipeline_err, Vk_Error.None) {return}
	defer destroy_compute_pipeline(&ctx, &pipeline)
	set, set_err := allocate_descriptor_set(&ctx, &pipeline)
	if !testing.expect_value(t, set_err, Vk_Error.None) {return}
	input := [8]u32{0, 1, 2, 0x7fff_fffe, 0x7fff_ffff, 0x8000_0000, 0xffff_fffe, 0xffff_ffff}
	data: [8 + 64 * 10]u32
	copy(data[:], input[:])
	buffer, buffer_err := create_buffer(&ctx, size_of(data), .Device_Local)
	if !testing.expect_value(t, buffer_err, Vk_Error.None) {return}
	defer destroy_buffer(&ctx, &buffer)
	if !testing.expect_value(t, upload_bytes(&ctx, &buffer, slice.to_bytes(data[:])), Vk_Error.None) {return}
	command, begin_err := cmd_begin(&ctx)
	if !testing.expect_value(t, begin_err, Vk_Error.None) {return}
	cmd_bind_pipeline(&command, &pipeline)
	if !testing.expect_value(t, cmd_bind_buffers(&command, set, {&buffer}), Vk_Error.None) {
		cmd_cancel(&command)
		return
	}
	cmd_dispatch(&command, 1)
	if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {return}
	if !testing.expect_value(t, download_bytes(&ctx, &buffer, slice.to_bytes(data[:])), Vk_Error.None) {return}
	for index in 0 ..< 64 {
		for signed in 0 ..< 2 {
			left, right := i64(input[index / 8]), i64(input[index % 8])
			low, high := i64(0), i64(max(u32))
			if signed != 0 {
				left, right = i64(i32(left)), i64(i32(right))
				low, high = i64(min(i32)), i64(max(i32))
			}
			want := [5]i64{clamp(left + right, low, high), clamp(left - right, low, high),
				abs(left - right), (left + right) >> 1, (left + right + 1) >> 1}
			for value, op in want {
				got := data[8 + index * 10 + signed * 5 + op]
				testing.expectf(t, got == u32(value), "op %d (%d, %d): got %x, want %x", op, left, right, got, u32(value))
			}
		}
	}
}
