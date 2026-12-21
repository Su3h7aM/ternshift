package main

import "base:runtime"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:net"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:sync"
import "core:testing"
import "core:thread"
import chat "./chat"
import client "./http/client"
import http "./http"
import gguf "./gguf"
import model "./model"
import quant "./quant"
import tensor "./tensor"
import vk "./vk"

// ---------------------------------------------------------------------------
// Synthetic GGUF fixtures
// ---------------------------------------------------------------------------

@(private = "file")
lf_bytes :: proc(dst: ^[dynamic]u8, bytes: []u8) {
	append(dst, ..bytes)
}

@(private = "file")
lf_u8 :: proc(dst: ^[dynamic]u8, value: u8) {
	append(dst, value)
}

@(private = "file")
lf_u16 :: proc(dst: ^[dynamic]u8, value: u16) {
	append(dst, u8(value), u8(value >> 8))
}

@(private = "file")
lf_u32 :: proc(dst: ^[dynamic]u8, value: u32) {
	for shift in 0 ..< 4 {
		append(dst, u8(value >> u32(shift * 8)))
	}
}

@(private = "file")
lf_u64 :: proc(dst: ^[dynamic]u8, value: u64) {
	for shift in 0 ..< 8 {
		append(dst, u8(value >> u32(shift * 8)))
	}
}

@(private = "file")
lf_f32 :: proc(dst: ^[dynamic]u8, value: f32) {
	lf_u32(dst, transmute(u32)value)
}

@(private = "file")
lf_text :: proc(dst: ^[dynamic]u8, value: string) {
	lf_u64(dst, u64(len(value)))
	for index in 0 ..< len(value) {
		append(dst, value[index])
	}
}

@(private = "file")
Lora_Fixture_Tensor :: struct {
	name:    string,
	dims:    [2]u64,
	n_dims:  int,
	kind:    gguf.GGML_Type,
	payload: []u8,
}

@(private = "file")
Lora_Fixture :: struct {
	metadata:   [dynamic]u8,
	meta_count: int,
	tensors:    [dynamic]Lora_Fixture_Tensor,
	allocator:  runtime.Allocator,
}

@(private = "file")
lora_fixture_init :: proc(allocator := context.temp_allocator) -> Lora_Fixture {
	return Lora_Fixture {
		metadata  = make([dynamic]u8, 0, 1024, allocator),
		tensors   = make([dynamic]Lora_Fixture_Tensor, 0, 32, allocator),
		allocator = allocator,
	}
}

@(private = "file")
lora_fixture_meta_string :: proc(f: ^Lora_Fixture, key, value: string) {
	lf_text(&f.metadata, key)
	lf_u32(&f.metadata, u32(gguf.Value_Type.String))
	lf_text(&f.metadata, value)
	f.meta_count += 1
}

@(private = "file")
lora_fixture_meta_f32 :: proc(f: ^Lora_Fixture, key: string, value: f32) {
	lf_text(&f.metadata, key)
	lf_u32(&f.metadata, u32(gguf.Value_Type.F32))
	lf_f32(&f.metadata, value)
	f.meta_count += 1
}

@(private = "file")
lora_fixture_meta_i32 :: proc(f: ^Lora_Fixture, key: string, value: i32) {
	lf_text(&f.metadata, key)
	lf_u32(&f.metadata, u32(gguf.Value_Type.I32))
	lf_u32(&f.metadata, u32(value))
	f.meta_count += 1
}

@(private = "file")
lora_fixture_meta_bool :: proc(f: ^Lora_Fixture, key: string, value: bool) {
	lf_text(&f.metadata, key)
	lf_u32(&f.metadata, u32(gguf.Value_Type.Bool))
	lf_u8(&f.metadata, value ? 1 : 0)
	f.meta_count += 1
}

@(private = "file")
lora_fixture_meta_array_header :: proc(f: ^Lora_Fixture, key: string, element: gguf.Value_Type, count: int) {
	lf_text(&f.metadata, key)
	lf_u32(&f.metadata, u32(gguf.Value_Type.Array))
	lf_u32(&f.metadata, u32(element))
	lf_u64(&f.metadata, u64(count))
	f.meta_count += 1
}

@(private = "file")
lora_fixture_meta_i32_array :: proc(f: ^Lora_Fixture, key: string, values: []i32) {
	lora_fixture_meta_array_header(f, key, .I32, len(values))
	for value in values {
		lf_u32(&f.metadata, u32(value))
	}
}

@(private = "file")
lora_fixture_meta_bool_array :: proc(f: ^Lora_Fixture, key: string, values: []bool) {
	lora_fixture_meta_array_header(f, key, .Bool, len(values))
	for value in values {
		lf_u8(&f.metadata, value ? 1 : 0)
	}
}

@(private = "file")
lora_fixture_meta_string_array :: proc(f: ^Lora_Fixture, key: string, values: []string) {
	lora_fixture_meta_array_header(f, key, .String, len(values))
	for value in values {
		lf_text(&f.metadata, value)
	}
}

@(private = "file")
lora_fixture_add_tensor :: proc(
	f: ^Lora_Fixture,
	name: string,
	dims: [2]u64,
	n_dims: int,
	kind: gguf.GGML_Type,
	payload: []u8,
) {
	append(&f.tensors, Lora_Fixture_Tensor{
		name = name, dims = dims, n_dims = n_dims, kind = kind, payload = payload,
	})
}

@(private = "file")
lora_fixture_dim_product :: proc(dims: [2]u64, n_dims: int) -> int {
	count := 1
	for index in 0 ..< n_dims {
		count *= int(dims[index])
	}
	return count
}

@(private = "file")
lora_fixture_add_f32 :: proc(f: ^Lora_Fixture, name: string, dims: [2]u64, n_dims: int) {
	count := lora_fixture_dim_product(dims, n_dims)
	payload := make([dynamic]u8, 0, count*size_of(f32), f.allocator)
	for index in 0 ..< count {
		lf_f32(&payload, f32((index%7)-3)*0.01)
	}
	lora_fixture_add_tensor(f, name, dims, n_dims, .F32, payload[:])
}

@(private = "file")
lora_fixture_add_vector :: proc(f: ^Lora_Fixture, name: string, cols: int) {
	payload := make([dynamic]u8, 0, cols*size_of(f32), f.allocator)
	for _ in 0 ..< cols {
		lf_f32(&payload, 1.0)
	}
	lora_fixture_add_tensor(f, name, {u64(cols), 0}, 1, .F32, payload[:])
}

@(private = "file")
lora_fixture_add_matrix :: proc(f: ^Lora_Fixture, name: string, cols, rows: int) {
	lora_fixture_add_f32(f, name, {u64(cols), u64(rows)}, 2)
}

@(private = "file")
lf_align_up :: proc(value: u64, alignment: u64) -> u64 {
	rem := value % alignment
	return rem == 0 ? value : value+(alignment-rem)
}

@(private = "file")
lora_fixture_write_file :: proc(t: ^testing.T, f: ^Lora_Fixture, dir, name: string) -> string {
	data := make([dynamic]u8, 0, 4096, f.allocator)
	lf_bytes(&data, []u8{'G', 'G', 'U', 'F'})
	lf_u32(&data, 3)
	lf_u64(&data, u64(len(f.tensors)))
	lf_u64(&data, u64(f.meta_count))
	lf_bytes(&data, f.metadata[:])

	offsets := make([]u64, len(f.tensors), f.allocator)
	cursor := u64(0)
	for tensor, index in f.tensors {
		cursor = lf_align_up(cursor, 32)
		offsets[index] = cursor
		lf_text(&data, tensor.name)
		lf_u32(&data, u32(tensor.n_dims))
		for dim_index in 0 ..< tensor.n_dims {
			lf_u64(&data, tensor.dims[dim_index])
		}
		lf_u32(&data, u32(tensor.kind))
		lf_u64(&data, cursor)
		cursor += u64(len(tensor.payload))
	}
	data_offset := lf_align_up(u64(len(data)), 32)
	for u64(len(data)) < data_offset {
		append(&data, 0)
	}
	for tensor, index in f.tensors {
		target := data_offset+offsets[index]
		for u64(len(data)) < target {
			append(&data, 0)
		}
		lf_bytes(&data, tensor.payload)
	}
	path, join_err := filepath.join([]string{dir, name}, f.allocator)
	if !testing.expectf(t, join_err == nil, "join %s: %v", name, join_err) {
		return ""
	}
	if !testing.expectf(t, os.write_entire_file(path, data[:]) == nil, "write %s", path) {
		return ""
	}
	return path
}

@(private = "file")
write_lfm3_fixture_base_named :: proc(
	t: ^testing.T,
	dir, name: string,
	continuous_generation: bool,
) -> string {
	f := lora_fixture_init()
	lora_fixture_meta_string(&f, "general.architecture", "lfm3")
	lora_fixture_meta_i32(&f, "lfm3.block_count", 2)
	lora_fixture_meta_i32(&f, "lfm3.context_length", 128)
	lora_fixture_meta_i32(&f, "lfm3.embedding_length", 256)
	lora_fixture_meta_i32(&f, "lfm3.feed_forward_length", 512)
	lora_fixture_meta_i32(&f, "lfm3.attention.head_count", 4)
	lora_fixture_meta_i32(&f, "lfm3.attention.key_length", 64)
	lora_fixture_meta_i32(&f, "lfm3.attention.value_length", 64)
	lora_fixture_meta_i32(&f, "lfm3.rope.dimension_count", 64)
	lora_fixture_meta_i32(&f, "lfm3.attention.sliding_window", 8)
	lora_fixture_meta_i32(&f, "lfm3.shortconv.l_cache", 4)
	lora_fixture_meta_f32(&f, "lfm3.rope.freq_base", 10000)
	lora_fixture_meta_f32(&f, "lfm3.rope.freq_base_swa", 10000)
	lora_fixture_meta_f32(&f, "lfm3.attention.layer_norm_rms_epsilon", 1e-5)
	lora_fixture_meta_i32_array(&f, "lfm3.attention.head_count_kv", []i32{0, 2})
	lora_fixture_meta_bool_array(&f, "lfm3.attention.sliding_window_pattern", []bool{false, false})

	tokens := make([]string, 320, f.allocator)
	tokens[0] = "<|startoftext|>"
	tokens[1] = "<|im_end|>"
	tokens[2] = "a"
	tokens[3] = "b"
	for index in 4 ..< len(tokens) {
		tokens[index] = fmt.aprintf("t%d", index, allocator = f.allocator)
	}
	types := make([]i32, len(tokens), f.allocator)
	for index in 0 ..< len(types) {
		types[index] = index < 2 ? 3 : 1
	}
	if continuous_generation {
		types[1] = 1
	}
	lora_fixture_meta_string(&f, "tokenizer.ggml.model", "gpt2")
	lora_fixture_meta_string(&f, "tokenizer.ggml.pre", "lfm2")
	lora_fixture_meta_string_array(&f, "tokenizer.ggml.tokens", tokens)
	lora_fixture_meta_string_array(&f, "tokenizer.ggml.merges", []string{"a b"})
	lora_fixture_meta_i32_array(&f, "tokenizer.ggml.token_type", types)
	lora_fixture_meta_i32(&f, "tokenizer.ggml.bos_token_id", 0)
	lora_fixture_meta_i32(&f, "tokenizer.ggml.eos_token_id", continuous_generation ? -1 : 1)
	lora_fixture_meta_bool(&f, "tokenizer.ggml.add_bos_token", false)
	lora_fixture_meta_bool(&f, "tokenizer.ggml.add_eos_token", false)

	lora_fixture_add_matrix(&f, "token_embd.weight", 256, 320)
	lora_fixture_add_vector(&f, "output_norm.weight", 256)

	lora_fixture_add_vector(&f, "blk.0.attn_norm.weight", 256)
	lora_fixture_add_vector(&f, "blk.0.ffn_norm.weight", 256)
	lora_fixture_add_matrix(&f, "blk.0.ffn_gate.weight", 256, 512)
	lora_fixture_add_matrix(&f, "blk.0.ffn_up.weight", 256, 512)
	lora_fixture_add_matrix(&f, "blk.0.ffn_down.weight", 512, 256)
	lora_fixture_add_matrix(&f, "blk.0.shortconv.conv.weight", 4, 256)
	lora_fixture_add_matrix(&f, "blk.0.shortconv.in_proj.weight", 256, 768)
	lora_fixture_add_matrix(&f, "blk.0.shortconv.out_proj.weight", 256, 256)

	lora_fixture_add_vector(&f, "blk.1.attn_norm.weight", 256)
	lora_fixture_add_vector(&f, "blk.1.ffn_norm.weight", 256)
	lora_fixture_add_matrix(&f, "blk.1.ffn_gate.weight", 256, 512)
	lora_fixture_add_matrix(&f, "blk.1.ffn_up.weight", 256, 512)
	lora_fixture_add_matrix(&f, "blk.1.ffn_down.weight", 512, 256)
	lora_fixture_add_matrix(&f, "blk.1.attn_q.weight", 256, 256)
	lora_fixture_add_matrix(&f, "blk.1.attn_k.weight", 256, 128)
	lora_fixture_add_matrix(&f, "blk.1.attn_v.weight", 256, 128)
	lora_fixture_add_vector(&f, "blk.1.attn_q_norm.weight", 64)
	lora_fixture_add_vector(&f, "blk.1.attn_k_norm.weight", 64)
	lora_fixture_add_matrix(&f, "blk.1.attn_gate.weight", 256, 4)
	lora_fixture_add_matrix(&f, "blk.1.attn_output.weight", 256, 256)

	return lora_fixture_write_file(t, &f, dir, name)
}

@(private = "file")
write_lfm3_fixture_base :: proc(t: ^testing.T, dir: string) -> string {
	return write_lfm3_fixture_base_named(t, dir, "synthetic-lfm3.gguf", false)
}

@(private = "file")
write_lfm3_fixture_base_continuous :: proc(t: ^testing.T, dir: string) -> string {
	return write_lfm3_fixture_base_named(t, dir, "synthetic-lfm3-continuous.gguf", true)
}

@(private = "file")
lora_fixture_value :: proc(index, salt: int) -> f32 {
	return (f32((index*11 + salt*7) % 23) - 11.0) * 0.025
}

@(private = "file")
lora_fixture_adapter_payload :: proc(
	count: int,
	dtype: gguf.GGML_Type,
	salt: int,
	allocator: runtime.Allocator,
) -> []u8 {
	#partial switch dtype {
	case .F32:
		payload := make([]f32, count, allocator)
		for index in 0 ..< count {
			payload[index] = lora_fixture_value(index, salt)
		}
		return mem.slice_to_bytes(payload)
	case .F16:
		payload := make([dynamic]u8, 0, count*2, allocator)
		for index in 0 ..< count {
			lf_u16(&payload, quant.f32_to_f16(lora_fixture_value(index, salt)))
		}
		return payload[:]
	case .BF16:
		payload := make([dynamic]u8, 0, count*2, allocator)
		for index in 0 ..< count {
			lf_u16(&payload, quant.f32_to_bf16(lora_fixture_value(index, salt)))
		}
		return payload[:]
	case .Q8_0:
		ensure(count % quant.QK8_0 == 0, "Q8_0 adapter fixture needs whole blocks")
		source := make([]f32, count, allocator)
		for index in 0 ..< count {
			source[index] = lora_fixture_value(index, salt)
		}
		blocks := make([]quant.Block_Q8_0, count/quant.QK8_0, allocator)
		quant.quantize_row_q8_0(source, blocks)
		return mem.slice_to_bytes(blocks)
	case .Q4_0:
		ensure(count % quant.QK8_0 == 0, "Q4_0 adapter fixture needs whole blocks")
		blocks := make([]quant.Block_Q4_0, count/quant.QK8_0, allocator)
		for &block, block_index in blocks {
			block.d = quant.f32_to_f16(0.05)
			for &packed, index in block.qs {
				packed = u8((index*17 + block_index*29 + 3) & 0xff)
			}
		}
		return mem.slice_to_bytes(blocks)
	}
	return nil
}

@(private = "file")
write_lora_fixture_adapter_mixed :: proc(
	t: ^testing.T,
	dir, name, target: string,
	rows, cols, rank: int,
	alpha: f32,
	a_dtype, b_dtype: gguf.GGML_Type,
	a_salt, b_salt: int,
) -> string {
	f := lora_fixture_init()
	lora_fixture_meta_string(&f, "general.architecture", "lfm3")
	lora_fixture_meta_string(&f, "general.type", "adapter")
	lora_fixture_meta_string(&f, "adapter.type", "lora")
	lora_fixture_meta_f32(&f, "adapter.lora.alpha", alpha)
	a_name := fmt.aprintf("%s.lora_a", target, allocator = f.allocator)
	b_name := fmt.aprintf("%s.lora_b", target, allocator = f.allocator)
	a_dims := [2]u64{u64(cols), u64(rank)}
	b_dims := [2]u64{u64(rank), u64(rows)}
	a_payload := lora_fixture_adapter_payload(rank*cols, a_dtype, a_salt, f.allocator)
	b_payload := lora_fixture_adapter_payload(rows*rank, b_dtype, b_salt, f.allocator)
	lora_fixture_add_tensor(&f, a_name, a_dims, 2, a_dtype, a_payload)
	lora_fixture_add_tensor(&f, b_name, b_dims, 2, b_dtype, b_payload)
	return lora_fixture_write_file(t, &f, dir, name)
}

@(private = "file")
write_lora_fixture_adapter :: proc(
	t: ^testing.T,
	dir, name, target: string,
	rows, cols, rank: int,
	alpha: f32,
	dtype: gguf.GGML_Type,
) -> string {
	return write_lora_fixture_adapter_mixed(
		t, dir, name, target, rows, cols, rank, alpha, dtype, dtype, 1, 2,
	)
}

@(private = "file")
Lora_Fixture_Dir :: struct {
	path:   string,
	base:   string,
	first:  string,
	second: string,
	q8:     string,
	unsupported: string,
	bad:    string,
}

@(private = "file")
make_lora_fixture_with_generation :: proc(
	t: ^testing.T,
	continuous_generation: bool,
) -> (
	fixture: Lora_Fixture_Dir,
	ok: bool,
) {
	dir, dir_err := os.make_directory_temp("", "ternshift-cli-lora-*", context.temp_allocator)
	if !testing.expectf(t, dir_err == nil, "make fixture dir: %v", dir_err) {
		return {}, false
	}
	fixture.path = dir
	if continuous_generation {
		fixture.base = write_lfm3_fixture_base_continuous(t, dir)
	} else {
		fixture.base = write_lfm3_fixture_base(t, dir)
	}
	fixture.first = write_lora_fixture_adapter(
		t, dir, "adapter-first.gguf", "blk.0.ffn_gate.weight", 512, 256, 4, 2.0, .F16,
	)
	fixture.second = write_lora_fixture_adapter(
		t, dir, "adapter-second.gguf", "blk.0.ffn_gate.weight", 512, 256, 4, 4.0, .F16,
	)
	fixture.q8 = write_lora_fixture_adapter_mixed(
		t, dir, "adapter-q8.gguf", "blk.0.ffn_gate.weight", 512, 256, 3, 6.0,
		.Q8_0, .F16, 17, 29,
	)
	fixture.unsupported = write_lora_fixture_adapter_mixed(
		t, dir, "adapter-unsupported.gguf", "blk.0.ffn_gate.weight", 512, 256, 4, 2.0,
		.Q4_0, .F16, 1, 2,
	)
	fixture.bad = write_lora_fixture_adapter(
		t, dir, "adapter-bad.gguf", "token_embd.weight", 320, 256, 4, 2.0, .F16,
	)
	ok = fixture.base != "" && fixture.first != "" && fixture.second != "" &&
		fixture.q8 != "" && fixture.unsupported != "" && fixture.bad != ""
	return fixture, ok
}

@(private = "file")
make_lora_fixture :: proc(t: ^testing.T) -> (fixture: Lora_Fixture_Dir, ok: bool) {
	return make_lora_fixture_with_generation(t, false)
}

@(private = "file")
has_vulkan_for_lora :: proc(t: ^testing.T) -> bool {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping Vulkan LoRA CLI test: %s", vk.vk_error_string(err))
		return false
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.println("skipping Vulkan LoRA CLI test: device has no push descriptors")
		return false
	}
	return true
}

@(private = "file")
lora_expect_slices_close :: proc(t: ^testing.T, label: string, got, want: []f32, tolerance: f32) {
	if !testing.expectf(t, len(got) == len(want), "%s length %d, want %d", label, len(got), len(want)) {
		return
	}
	if len(got) == 0 {
		return
	}
	worst: f32
	worst_index := -1
	for value, index in got {
		diff := math.abs(value-want[index])
		if diff > worst {
			worst = diff
			worst_index = index
		}
	}
	testing.expectf(
		t, worst <= tolerance,
		"%s worst error %v at index %d (got %v want %v)",
		label, worst, worst_index,
		got[max(worst_index, 0)], want[max(worst_index, 0)],
	)
}

// ---------------------------------------------------------------------------
// Existing parser and server-info tests
// ---------------------------------------------------------------------------

@(test)
serve_lora_prepare_validates_path_and_scale :: proc(t: ^testing.T) {
	previous := context.allocator
	context.allocator = context.temp_allocator
	defer {
		context.allocator = previous
		free_all(context.temp_allocator)
	}
	state := Serve_State{}
	invalid_bodies := []string{
		`not json`,
		`[]`,
		`{"path":1}`,
		`{"path":"a.gguf","scale":"fast"}`,
		`{"path":"a.gguf","scale":0}`,
		`{"path":"a.gguf","scale":-1}`,
		`{"path":"a.gguf","scale":1e999}`,
		`{"path":"","scale":0}`,
	}
	for body in invalid_bodies {
		job: Serve_Job
		job.allocator = context.temp_allocator
		failure := serve_prepare_lora(&state, &job, body)
		testing.expectf(t, failure != "", "body %s must be rejected", body)
	}
	job: Serve_Job
	job.allocator = context.temp_allocator
	failure := serve_prepare_lora(&state, &job, `{"path":"a.gguf","scale":0.5}`)
	testing.expect_value(t, failure, "")
	testing.expect_value(t, job.lora_path, "a.gguf")
	testing.expect_value(t, job.lora_scale, f32(0.5))

	unload: Serve_Job
	unload.allocator = context.temp_allocator
	failure = serve_prepare_lora(&state, &unload, `{}`)
	testing.expect_value(t, failure, "")
	testing.expect_value(t, unload.lora_path, "")
	testing.expect_value(t, unload.lora_scale, f32(1))
}

@(test)
serve_lora_adapters_info_tracks_active_adapter :: proc(t: ^testing.T) {
	previous := context.allocator
	context.allocator = context.temp_allocator
	defer {
		context.allocator = previous
		free_all(context.temp_allocator)
	}
	state := Serve_State{}
	defer if state.lora_path != "" {
		delete(state.lora_path, runtime.heap_allocator())
	}
	testing.expect_value(t, serve_lora_adapters_json(&state, context.temp_allocator), "[]")
	serve_lora_update_info(&state, "adapter.gguf", 0.5)
	json := serve_lora_adapters_json(&state, context.temp_allocator)
	testing.expect(t, strings.contains(json, `"path":"adapter.gguf"`), json)
	testing.expect(t, strings.contains(json, `"scale":0.5`), json)
	serve_lora_update_info(&state, "", 1)
	testing.expect_value(t, serve_lora_adapters_json(&state, context.temp_allocator), "[]")
}

@(test)
lora_session_rejects_bad_scale_and_keeps_old_adapter :: proc(t: ^testing.T) {
	file := new(gguf.File)
	defer free(file)
	old := new(model.LoRA_Adapter)
	defer free(old)
	session := Session{file = file, arch = .Lfm3, lora = old}
	session.weights.lora = old

	for scale in ([]f32{0, -1, math.QNAN_F32, math.INF_F32, -math.INF_F32}) {
		failure := session_lora_load(&session, "ignored.gguf", scale)
		testing.expectf(t, strings.contains(failure, "scale"), "failure %q", failure)
		delete(failure, runtime.heap_allocator())
		testing.expect(t, session.lora == old, "failed replacement must keep the old adapter")
		testing.expect(t, session.weights.lora == old, "failed replacement must keep the old attachment")
	}
	// A missing file fails before any session mutation as well.
	failure := session_lora_load(&session, "missing-adapter.gguf", 1)
	testing.expect(t, failure != "")
	delete(failure, runtime.heap_allocator())
	testing.expect(t, session.lora == old)
	testing.expect(t, session.weights.lora == old)

	unload_old := new(model.LoRA_Adapter)
	unload_old.allocator = context.allocator
	unload_session := Session{arch = .Qwen4, lora = unload_old}
	unload_session.qwen4.lora = unload_old
	unload_failure := session_lora_unload(&unload_session)
	testing.expect_value(t, unload_failure, "")
	testing.expect(t, unload_session.lora == nil)
	testing.expect(t, unload_session.qwen4.lora == nil)
}

// ---------------------------------------------------------------------------
// Session lifecycle and backend tests
// ---------------------------------------------------------------------------

@(test)
lora_session_cpu_lifecycle_and_rollback :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	fixture, fixture_ok := make_lora_fixture(t)
	if !fixture_ok {
		if fixture.path != "" {
			os.remove_all(fixture.path)
		}
		return
	}
	defer os.remove_all(fixture.path)
	session, opened := open_session(
		fixture.base, 128, 4, .Cpu, .Performance, false,
		options = {lora_path = fixture.first},
	)
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	cpu_engine, on_cpu := session.engine.(^Lfm3_Cpu_Engine)
	if !testing.expect(t, on_cpu, "CPU session must keep the CPU backend") {
		return
	}
	testing.expect(t, session.lora != nil && session.lora.path == fixture.first)
	testing.expect(t, session.weights.lora == session.lora)

	failure := session_lora_load(session, fixture.bad, 1)
	testing.expect(t, failure != "", "invalid adapter target must fail")
	if failure != "" {
		testing.expect(t, strings.contains(failure, "not supported"), failure)
		delete(failure, runtime.heap_allocator())
	}
	testing.expect(t, session.lora != nil && session.lora.path == fixture.first)
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, session.engine.(^Lfm3_Cpu_Engine) == cpu_engine)

	failure = session_lora_load(session, fixture.second, 0.5)
	testing.expect_value(t, failure, "")
	testing.expect(t, session.lora != nil && session.lora.path == fixture.second)
	testing.expect_value(t, session.lora.user_scale, f32(0.5))
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, session.engine.(^Lfm3_Cpu_Engine) == cpu_engine)
	testing.expect(t, !session_on_gpu(session))

	failure = session_lora_unload(session)
	testing.expect_value(t, failure, "")
	testing.expect(t, session.lora == nil)
	testing.expect(t, session.weights.lora == nil)
	testing.expect(t, session.engine.(^Lfm3_Cpu_Engine) == cpu_engine)

	// Q8_0 adapter operands remain supported on the CPU.
	q8_session, q8_opened := open_session(
		fixture.base, 128, 4, .Cpu, .Performance, false,
		options = {lora_path = fixture.q8},
	)
	if testing.expect(t, q8_opened) {
		testing.expect(t, q8_session.lora != nil && q8_session.arch == .Lfm3)
		destroy_session(q8_session)
	}

	// A failed --lora startup releases the session and returns false.
	bad_session, bad_opened := open_session(
		fixture.base, 128, 4, .Cpu, .Performance, false,
		options = {lora_path = fixture.bad},
	)
	testing.expect(t, !bad_opened)
	testing.expect(t, bad_session == nil)
}

@(test)
lora_session_vk_preserves_backend_and_rolls_back :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	if !has_vulkan_for_lora(t) {
		return
	}
	fixture, fixture_ok := make_lora_fixture(t)
	if !fixture_ok {
		if fixture.path != "" {
			os.remove_all(fixture.path)
		}
		return
	}
	defer os.remove_all(fixture.path)
	session, opened := open_session(
		fixture.base, 128, 4, .Auto, .Performance, false,
		options = {lora_path = fixture.first},
	)
	if !testing.expect(t, opened, "Auto with --lora must open the synthetic model") {
		return
	}
	defer destroy_session(session)
	engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
	if !testing.expect(t, on_gpu, "--lora must not force the Vulkan auto session onto the CPU") {
		return
	}
	testing.expect(t, len(engine.exec.lora.pairs) > 0)
	testing.expect(t, session.lora != nil && session.lora.path == fixture.first)
	testing.expect(t, session.weights.lora == session.lora)

	// An adapter operand dtype the Vulkan kernels cannot upload fails without
	// touching the old adapter, its pre-recorded step or migrating to the CPU.
	engine.exec.recorded_slot = 0
	engine.exec.recorded_verify_width = 3
	failure := session_lora_load(session, fixture.unsupported, 1)
	testing.expect(t, failure != "", "Q4_0 adapter must fail on Vulkan")
	if failure != "" {
		testing.expect(t, strings.contains(failure, "Vulkan"), failure)
		delete(failure, runtime.heap_allocator())
	}
	testing.expect(t, session.lora != nil && session.lora.path == fixture.first)
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, session.engine.(^Lfm3_Vk_Engine) == engine)
	testing.expect(t, len(engine.exec.lora.pairs) > 0)
	testing.expect(t, session_on_gpu(session))
	testing.expect_value(t, engine.exec.recorded_slot, 0)
	testing.expect_value(t, engine.exec.recorded_verify_width, 3)

	// Q8_0 adapter operands now swap on Vulkan without changing the selected
	// backend.
	failure = session_lora_load(session, fixture.q8, 1)
	testing.expect_value(t, failure, "")
	testing.expect(t, session.lora != nil && session.lora.path == fixture.q8)
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, session.engine.(^Lfm3_Vk_Engine) == engine)
	testing.expect(t, session_on_gpu(session))
	testing.expect(t, len(engine.exec.lora.pairs) > 0)
	testing.expect_value(t, engine.exec.recorded_slot, -1)
	testing.expect_value(t, engine.exec.recorded_verify_width, 0)

	failure = session_lora_load(session, fixture.second, 0.75)
	testing.expect_value(t, failure, "")
	testing.expect(t, session.lora != nil && session.lora.path == fixture.second)
	testing.expect_value(t, session.lora.user_scale, f32(0.75))
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, session.engine.(^Lfm3_Vk_Engine) == engine)
	testing.expect(t, session_on_gpu(session))
	testing.expect(t, len(engine.exec.lora.pairs) > 0)
	testing.expect_value(t, engine.exec.recorded_slot, -1)
	testing.expect_value(t, engine.exec.recorded_verify_width, 0)

	failure = session_lora_unload(session)
	testing.expect_value(t, failure, "")
	testing.expect(t, session.lora == nil)
	testing.expect(t, session.weights.lora == nil)
	testing.expect(t, session.engine.(^Lfm3_Vk_Engine) == engine)
	testing.expect(t, session_on_gpu(session))
	testing.expect_value(t, len(engine.exec.lora.pairs), 0)

	// Explicit --device vk with an unsupported adapter fails instead of falling
	// back to a CPU session.
	bad_session, bad_opened := open_session(
		fixture.base, 128, 4, .Vk, .Performance, false,
		options = {lora_path = fixture.unsupported},
	)
	testing.expect(t, !bad_opened)
	testing.expect(t, bad_session == nil)

	q8_vk, q8_opened := open_session(
		fixture.base, 128, 4, .Vk, .Performance, false,
		options = {lora_path = fixture.q8},
	)
	if testing.expect(t, q8_opened, "Q8_0 adapter must open on Vulkan") {
		_, q8_on_gpu := q8_vk.engine.(^Lfm3_Vk_Engine)
		testing.expect(t, q8_on_gpu)
		testing.expect(t, len(q8_vk.weights.lora.pairs) > 0)
		destroy_session(q8_vk)
	}
}

@(test)
lora_cpu_q8_0_mixed_adapter_matches_reference :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	fixture, fixture_ok := make_lora_fixture(t)
	if !fixture_ok {
		if fixture.path != "" {
			os.remove_all(fixture.path)
		}
		return
	}
	defer os.remove_all(fixture.path)

	base_file, open_err := gguf.open(fixture.base, .Mmap, context.temp_allocator)
	if !testing.expectf(t, open_err == .None, "open base fixture: %v", open_err) {
		return
	}
	defer gguf.close(base_file)
	adapter, failure := model.lora_load(fixture.q8, base_file, context.temp_allocator)
	if !testing.expectf(t, failure == "", "load mixed Q8_0 adapter: %s", failure) {
		if failure != "" {
			delete(failure, context.temp_allocator)
		}
		return
	}
	defer model.lora_destroy(adapter)

	const_target :: "blk.0.ffn_gate.weight"
	pair, found := adapter.pairs[const_target]
	if !testing.expect(t, found, "Q8_0 adapter pair must load") {
		return
	}
	testing.expect_value(t, pair.rank, 3)
	testing.expect_value(t, pair.rows, 512)
	testing.expect_value(t, pair.cols, 256)
	testing.expect_value(t, pair.scale, f32(2))
	testing.expect_value(t, pair.a_dtype, tensor.DType.Q8_0)
	testing.expect_value(t, pair.b_dtype, tensor.DType.F16)

	// Rebuild the expected decoded operands independently from the synthetic
	// fixture values. The rank (3) is not a Q8_0 block multiple: A is Q8_0 and
	// B is F16, so the loader must decode each operand by its own dtype/shape.
	a_source := make([]f32, pair.rank*pair.cols, context.temp_allocator)
	for index in 0 ..< len(a_source) {
		a_source[index] = lora_fixture_value(index, 17)
	}
	a_blocks := make([]quant.Block_Q8_0, len(a_source)/quant.QK8_0, context.temp_allocator)
	quant.quantize_row_q8_0(a_source, a_blocks)
	a_want := make([]f32, len(a_source), context.temp_allocator)
	quant.dequantize_row_q8_0(a_blocks, a_want)
	b_want := make([]f32, pair.rows*pair.rank, context.temp_allocator)
	for index in 0 ..< len(b_want) {
		b_want[index] = quant.f16_to_f32(quant.f32_to_f16(lora_fixture_value(index, 29)))
	}
	lora_expect_slices_close(t, "decoded Q8_0 A", pair.a, a_want, 0)
	lora_expect_slices_close(t, "decoded F16 B", pair.b, b_want, 0)

	token_count := 2
	source := make([]f32, token_count*pair.cols, context.temp_allocator)
	destination := make([]f32, token_count*pair.rows, context.temp_allocator)
	want := make([]f32, len(destination), context.temp_allocator)
	for index in 0 ..< len(source) {
		source[index] = f32(index%13-6)*0.25
	}
	for index in 0 ..< len(destination) {
		destination[index] = f32(index%7-3)*0.5
		want[index] = destination[index]
	}
	adapter.user_scale = 0.5
	for token in 0 ..< token_count {
		x := source[token*pair.cols:][:pair.cols]
		tmp: [3]f32
		for r in 0 ..< pair.rank {
			a_row := a_want[r*pair.cols:][:pair.cols]
			sum: f32
			for value, col in a_row {
				sum += value*x[col]
			}
			tmp[r] = sum
		}
		y := want[token*pair.rows:][:pair.rows]
		for row_index in 0 ..< pair.rows {
			b_row := b_want[row_index*pair.rank:][:pair.rank]
			sum: f32
			for value, r in b_row {
				sum += value*tmp[r]
			}
			y[row_index] += pair.scale*adapter.user_scale*sum
		}
	}
	model.lora_apply_pair(adapter, pair, destination, source, token_count)
	lora_expect_slices_close(t, "mixed Q8_0/F16 CPU adapter delta", destination, want, 1e-4)

	// The real CPU session keeps the mixed adapter attached and completes a
	// forward pass with finite logits.
	q8_session, q8_opened := open_session(
		fixture.base, 128, 4, .Cpu, .Performance, false,
		options = {lora_path = fixture.q8},
	)
	if !testing.expect(t, q8_opened, "CPU session must accept the mixed Q8_0 adapter") {
		return
	}
	defer destroy_session(q8_session)
	q8_pair, q8_found := q8_session.lora.pairs[const_target]
	testing.expect(t, q8_found && q8_pair.a_dtype == .Q8_0 && q8_pair.b_dtype == .F16)
	logits := prefill_tokens(q8_session, []i32{2}, 0)
	if !testing.expect(t, len(logits) > 0, "CPU forward must produce logits") {
		return
	}
	for value in logits {
		if math.is_nan(value) || math.is_inf(value) {
			testing.expectf(t, false, "CPU Q8_0 adapter produced non-finite logit %v", value)
			break
		}
	}
}

// ---------------------------------------------------------------------------
// Server runtime control tests
// ---------------------------------------------------------------------------

@(private = "file")
Lora_Http_Response :: struct {
	status: int,
	body:   [dynamic]u8,
}

@(private = "file")
lora_http_request :: proc(
	t: ^testing.T,
	port: int,
	method, path, body: string,
	out: ^Lora_Http_Response,
) {
	out^ = {}
	handler := client.Handler {
		user_data = out,
		head = proc(user_data: rawptr, status: int, _: []client.Header) -> bool {
			(^Lora_Http_Response)(user_data).status = status
			return true
		},
		body = proc(user_data: rawptr, chunk: []u8) -> bool {
			append(&(^Lora_Http_Response)(user_data).body, ..chunk)
			return true
		},
	}
	headers: []client.Header
	body_bytes: []u8
	if body != "" {
		headers = []client.Header{{"Content-Type", "application/json"}}
		body_bytes = transmute([]u8)body
	}
	err := client.request({net.IP4_Loopback, port}, method, path, headers, body_bytes, handler)
	testing.expect_value(t, err, client.Error.None)
}

@(private = "file")
lora_completion_json_text :: proc(t: ^testing.T, body: []u8) -> string {
	root, ok := chat.json_parse(string(body), context.temp_allocator)
	if !testing.expectf(t, ok, "completion response is not JSON: %s", string(body)) {
		return ""
	}
	choices_value, _ := chat.json_get(root, "choices")
	choices, choices_ok := choices_value.(chat.Array)
	if !testing.expect(t, choices_ok && len(choices) > 0, "completion response has no choices") {
		return ""
	}
	text, _ := chat.json_get_string(choices[0], "text")
	return text
}

@(private = "file")
lora_stream_completion_text :: proc(t: ^testing.T, body: []u8) -> string {
	builder := strings.builder_make(context.temp_allocator)
	saw_done := false
	for line in strings.split_lines(string(body), context.temp_allocator) {
		if !strings.has_prefix(line, "data: ") {
			continue
		}
		payload := strings.trim_space(line[len("data: "):])
		if payload == "[DONE]" {
			saw_done = true
			continue
		}
		root, ok := chat.json_parse(payload, context.temp_allocator)
		if !testing.expectf(t, ok, "stream event is not JSON: %s", payload) {
			continue
		}
		choices_value, _ := chat.json_get(root, "choices")
		choices, choices_ok := choices_value.(chat.Array)
		if !testing.expectf(t, choices_ok && len(choices) > 0, "stream event has no choices: %s", payload) {
			continue
		}
		text, _ := chat.json_get_string(choices[0], "text")
		strings.write_string(&builder, text)
	}
	testing.expect(t, saw_done, "stream response must end with [DONE]")
	return strings.to_string(builder)
}

@(private = "file")
lora_adapter_entry :: proc(
	t: ^testing.T,
	body: []u8,
) -> (
	path: string,
	scale: f64,
	ok: bool,
) {
	root, parsed := chat.json_parse(string(body), context.temp_allocator)
	if !testing.expectf(t, parsed, "adapter response is not JSON: %s", string(body)) {
		return
	}
	entries, entries_ok := root.(chat.Array)
	if !testing.expectf(t, entries_ok && len(entries) == 1, "adapter response must hold one entry: %s", string(body)) {
		return
	}
	parsed_path, path_ok := chat.json_get_string(entries[0], "path")
	scale_value, _ := chat.json_get(entries[0], "scale")
	parsed_scale, scale_ok := chat.json_number_f64(scale_value)
	return parsed_path, parsed_scale, path_ok && scale_ok
}

@(private = "file")
Lora_Concurrent_Request :: struct {
	t:            ^testing.T,
	port:         int,
	state:        ^Serve_State,
	control_body: string,
	stream_out:   Lora_Http_Response,
	before_out:   Lora_Http_Response,
	control_out:  Lora_Http_Response,
	first_chunk:  bool,
	chunks:       int,
}

@(private = "file")
lora_concurrent_stream_body :: proc(user_data: rawptr, chunk: []u8) -> bool {
	req := (^Lora_Concurrent_Request)(user_data)
	append(&req.stream_out.body, ..chunk)
	req.chunks += 1
	if req.first_chunk {
		return true
	}
	req.first_chunk = true
	// The first streamed token means prefill finished and generation is active.
	// The worker does not touch these checkpoint fields again until this job
	// finishes, so seed them now to verify the queued control invalidates them.
	req.state.checkpoint.valid = true
	clear(&req.state.checkpoint.tokens)
	append(&req.state.checkpoint.tokens, 41, 42)
	lora_http_request(req.t, req.port, "GET", "/lora-adapters", "", &req.before_out)
	lora_http_request(req.t, req.port, "POST", "/lora-adapters", req.control_body, &req.control_out)
	return true
}

@(test)
serve_lora_endpoints_swap_rollback_unload_and_invalidate :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	fixture, fixture_ok := make_lora_fixture(t)
	if !fixture_ok {
		if fixture.path != "" {
			os.remove_all(fixture.path)
		}
		return
	}
	defer os.remove_all(fixture.path)
	session, opened := open_session(
		fixture.base, 128, 4, .Cpu, .Performance, false,
		options = {lora_path = fixture.first},
	)
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	engine := session.engine.(^Lfm3_Cpu_Engine)
	state := new(Serve_State)
	defer free(state)
	state.config.defaults = {temp = 0.8, top_k = 40, top_p = 0.95, repeat_penalty = 1, repeat_last_n = 64}
	if !testing.expect(t, serve_state_setup(state, session, "lfm3", fixture.base)) {
		return
	}
	defer serve_state_teardown(state)
	worker := thread.create_and_start_with_poly_data(state, serve_worker)
	defer {
		if sync.mutex_guard(&state.mutex) {
			state.stopping = true
		}
		sync.cond_broadcast(&state.cond)
		thread.join(worker)
		thread.destroy(worker)
	}
	ts := new(Test_Server)
	defer free(ts)
	ts.state = state
	server_thread := thread.create_and_start_with_poly_data(ts, test_server_run)
	defer {
		http.server_shutdown(&ts.server)
		thread.join(server_thread)
		thread.destroy(server_thread)
	}
	sync.sema_wait(&ts.ready)
	if !testing.expect(t, !ts.failed, "cannot listen") {
		return
	}

	out: Lora_Http_Response
	lora_http_request(t, ts.port, "GET", "/lora-adapters", "", &out)
	testing.expect_value(t, out.status, 200)
	testing.expect(t, strings.contains(string(out.body[:]), fixture.first), string(out.body[:]))
	delete(out.body)

	// Seed engine KV, prefix cache and checkpoint state before a successful swap.
	engine.state.pos = 7
	append(&state.cached, 11, 12)
	append(&state.checkpoint.tokens, 11, 12)
	state.checkpoint.valid = true
	serial_before := state.session_serial
	body := fmt.tprintf(`{{"path":"%s","scale":0.5}}`, fixture.second)
	lora_http_request(t, ts.port, "POST", "/lora-adapters", body, &out)
	testing.expect_value(t, out.status, 200)
	testing.expect(t, strings.contains(string(out.body[:]), fixture.second), string(out.body[:]))
	delete(out.body)
	testing.expect(t, session.lora != nil && session.lora.path == fixture.second)
	testing.expect_value(t, session.lora.user_scale, f32(0.5))
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, session_on_gpu(session) == false)
	testing.expect_value(t, engine.state.pos, 0)
	testing.expect_value(t, len(state.cached), 0)
	testing.expect(t, !state.checkpoint.valid)
	testing.expect(t, state.session_serial > serial_before)

	// A failed replacement preserves the old adapter and cached state.
	append(&state.cached, 21, 22)
	append(&state.checkpoint.tokens, 21, 22)
	state.checkpoint.valid = true
	engine.state.pos = 4
	serial_before = state.session_serial
	active := session.lora
	body = fmt.tprintf(`{{"path":"%s","scale":1.0}}`, fixture.bad)
	lora_http_request(t, ts.port, "POST", "/v1/lora-adapters", body, &out)
	testing.expect_value(t, out.status, 400)
	delete(out.body)
	testing.expect(t, session.lora == active)
	testing.expect(t, session.weights.lora == active)
	testing.expect(t, state.lora_path == fixture.second)
	testing.expect_value(t, state.lora_scale, f32(0.5))
	testing.expect_value(t, engine.state.pos, 4)
	testing.expect_value(t, len(state.cached), 2)
	testing.expect(t, state.checkpoint.valid)
	testing.expect_value(t, state.session_serial, serial_before)

	// DELETE unloads through an alias and invalidates the caches too.
	serial_before = state.session_serial
	lora_http_request(t, ts.port, "DELETE", "/v1/lora", "", &out)
	testing.expect_value(t, out.status, 200)
	testing.expect_value(t, string(out.body[:]), "[]")
	delete(out.body)
	testing.expect(t, session.lora == nil)
	testing.expect(t, session.weights.lora == nil)
	testing.expect_value(t, len(state.cached), 0)
	testing.expect(t, !state.checkpoint.valid)
	testing.expect(t, state.session_serial > serial_before)
	testing.expect(t, state.lora_path == "")

	lora_http_request(t, ts.port, "GET", "/lora", "", &out)
	testing.expect_value(t, out.status, 200)
	testing.expect_value(t, string(out.body[:]), "[]")
	delete(out.body)
}

@(test)
serve_lora_control_serializes_with_generation_and_invalidates :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	fixture, fixture_ok := make_lora_fixture_with_generation(t, true)
	if !fixture_ok {
		if fixture.path != "" {
			os.remove_all(fixture.path)
		}
		return
	}
	defer os.remove_all(fixture.path)
	session, opened := open_session(
		fixture.base, 128, 4, .Cpu, .Performance, false,
		options = {lora_path = fixture.first},
	)
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	engine := session.engine.(^Lfm3_Cpu_Engine)
	state := new(Serve_State)
	defer free(state)
	state.config.defaults = {temp = 0.8, top_k = 40, top_p = 0.95, repeat_penalty = 1, repeat_last_n = 64}
	if !testing.expect(t, serve_state_setup(state, session, "lfm3", fixture.base)) {
		return
	}
	defer serve_state_teardown(state)
	worker := thread.create_and_start_with_poly_data(state, serve_worker)
	defer {
		if sync.mutex_guard(&state.mutex) {
			state.stopping = true
		}
		sync.cond_broadcast(&state.cond)
		thread.join(worker)
		thread.destroy(worker)
	}
	ts := new(Test_Server)
	defer free(ts)
	ts.state = state
	server_thread := thread.create_and_start_with_poly_data(ts, test_server_run)
	defer {
		http.server_shutdown(&ts.server)
		thread.join(server_thread)
		thread.destroy(server_thread)
	}
	sync.sema_wait(&ts.ready)
	if !testing.expect(t, !ts.failed, "cannot listen") {
		return
	}

	baseline_out: Lora_Http_Response
	baseline_body := `{"model":"lfm3","prompt":"a","max_tokens":96,"temperature":0,"seed":7,"stream":false}`
	lora_http_request(t, ts.port, "POST", "/v1/completions", baseline_body, &baseline_out)
	testing.expect_value(t, baseline_out.status, 200)
	baseline_text := lora_completion_json_text(t, baseline_out.body[:])
	delete(baseline_out.body)
	if !testing.expect(t, baseline_text != "", "baseline generation produced no text") {
		return
	}

	stream_body := `{"model":"lfm3","prompt":"a","max_tokens":96,"temperature":0,"seed":7,"stream":true}`
	control_body := fmt.tprintf(`{{"path":"%s","scale":100.0}}`, fixture.second)
	request := Lora_Concurrent_Request {
		t            = t,
		port         = ts.port,
		state        = state,
		control_body = control_body,
	}
	stream_headers := []client.Header{{"Content-Type", "application/json"}}
	stream_err := client.request(
		{net.IP4_Loopback, ts.port}, "POST", "/v1/completions",
		stream_headers, transmute([]u8)stream_body,
		client.Handler {
			user_data = &request,
			head = proc(user_data: rawptr, status: int, _: []client.Header) -> bool {
				(^Lora_Concurrent_Request)(user_data).stream_out.status = status
				return true
			},
			body = lora_concurrent_stream_body,
		},
	)
	testing.expect_value(t, stream_err, client.Error.None)
	testing.expect(t, request.first_chunk, "generation stream must produce a chunk")
	testing.expect(t, request.chunks > 1, "control must arrive before the stream finishes")
	testing.expect_value(t, request.stream_out.status, 200)
	testing.expect_value(t, request.before_out.status, 200)
	testing.expect_value(t, request.control_out.status, 200)

	// The GET issued while generation was active and the generation output
	// itself both stayed on the old adapter and scale.
	before_path, before_scale, before_ok := lora_adapter_entry(t, request.before_out.body[:])
	testing.expect(t, before_ok)
	testing.expect_value(t, before_path, fixture.first)
	testing.expect_value(t, before_scale, f64(1))
	streamed_text := lora_stream_completion_text(t, request.stream_out.body[:])
	testing.expectf(t, streamed_text == baseline_text, "generation changed while LoRA control was queued")

	control_path, control_scale, control_ok := lora_adapter_entry(t, request.control_out.body[:])
	testing.expect(t, control_ok)
	testing.expect_value(t, control_path, fixture.second)
	testing.expect_value(t, control_scale, f64(100))
	delete(request.before_out.body)
	delete(request.control_out.body)
	delete(request.stream_out.body)

	// The control ran after generation and invalidated every cached state.
	testing.expect(t, session.lora != nil && session.lora.path == fixture.second)
	testing.expect_value(t, session.lora.user_scale, f32(100))
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, state.lora_path == fixture.second)
	testing.expect_value(t, state.lora_scale, f32(100))
	testing.expect_value(t, engine.state.pos, 0)
	testing.expect_value(t, len(state.cached), 0)
	testing.expect(t, !state.checkpoint.valid)

	// The new adapter is live for the next request and changes the output, so
	// the no-leak assertion above is sensitive to the swap.
	after_out: Lora_Http_Response
	lora_http_request(t, ts.port, "POST", "/v1/completions", baseline_body, &after_out)
	testing.expect_value(t, after_out.status, 200)
	after_text := lora_completion_json_text(t, after_out.body[:])
	delete(after_out.body)
	testing.expectf(t, after_text != baseline_text, "the replacement adapter did not affect generation")
}

@(test)
serve_lora_vk_swap_keeps_backend_and_rolls_back_gpu_failure :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	if !has_vulkan_for_lora(t) {
		return
	}
	fixture, fixture_ok := make_lora_fixture(t)
	if !fixture_ok {
		if fixture.path != "" {
			os.remove_all(fixture.path)
		}
		return
	}
	defer os.remove_all(fixture.path)
	session, opened := open_session(
		fixture.base, 128, 4, .Vk, .Performance, false,
		options = {lora_path = fixture.first},
	)
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	engine := session.engine.(^Lfm3_Vk_Engine)
	state := new(Serve_State)
	defer free(state)
	if !testing.expect(t, serve_state_setup(state, session, "lfm3", fixture.base)) {
		return
	}
	defer serve_state_teardown(state)

	append(&state.cached, 31, 32)
	append(&state.checkpoint.tokens, 31, 32)
	state.checkpoint.valid = true
	serial_before := state.session_serial
	engine.exec.recorded_slot = 0
	engine.exec.recorded_verify_width = 3
	failure := serve_lora_apply(state, fixture.unsupported, 1)
	testing.expect(t, failure != "", "Q4_0 adapter must fail the Vulkan swap")
	if failure != "" {
		testing.expect(t, strings.contains(failure, "Vulkan"), failure)
		delete(failure, runtime.heap_allocator())
	}
	testing.expect(t, session.lora != nil && session.lora.path == fixture.first)
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, session.engine.(^Lfm3_Vk_Engine) == engine)
	testing.expect(t, session_on_gpu(session))
	testing.expect(t, len(engine.exec.lora.pairs) > 0)
	testing.expect(t, state.lora_path == fixture.first)
	testing.expect_value(t, state.lora_scale, f32(1))
	testing.expect_value(t, len(state.cached), 2)
	testing.expect(t, state.checkpoint.valid)
	testing.expect_value(t, state.session_serial, serial_before)
	testing.expect_value(t, engine.exec.recorded_slot, 0)
	testing.expect_value(t, engine.exec.recorded_verify_width, 3)

	failure = serve_lora_apply(state, fixture.q8, 1)
	testing.expect_value(t, failure, "")
	testing.expect(t, session.lora != nil && session.lora.path == fixture.q8)
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, session.engine.(^Lfm3_Vk_Engine) == engine)
	testing.expect(t, session_on_gpu(session))
	testing.expect(t, len(engine.exec.lora.pairs) > 0)
	testing.expect(t, state.lora_path == fixture.q8)
	testing.expect_value(t, state.lora_scale, f32(1))
	testing.expect_value(t, len(state.cached), 0)
	testing.expect(t, !state.checkpoint.valid)
	testing.expect(t, state.session_serial > serial_before)
	testing.expect_value(t, engine.exec.recorded_slot, -1)
	testing.expect_value(t, engine.exec.recorded_verify_width, 0)

	failure = serve_lora_apply(state, fixture.second, 0.75)
	testing.expect_value(t, failure, "")
	testing.expect(t, session.lora != nil && session.lora.path == fixture.second)
	testing.expect_value(t, session.lora.user_scale, f32(0.75))
	testing.expect(t, session.weights.lora == session.lora)
	testing.expect(t, session.engine.(^Lfm3_Vk_Engine) == engine)
	testing.expect(t, session_on_gpu(session))
	testing.expect(t, len(engine.exec.lora.pairs) > 0)
	testing.expect(t, state.lora_path == fixture.second)
	testing.expect_value(t, state.lora_scale, f32(0.75))
	testing.expect_value(t, len(state.cached), 0)
	testing.expect(t, !state.checkpoint.valid)
	testing.expect(t, state.session_serial > serial_before)
	testing.expect_value(t, engine.exec.recorded_slot, -1)
	testing.expect_value(t, engine.exec.recorded_verify_width, 0)

	failure = serve_lora_apply(state, "", 1)
	testing.expect_value(t, failure, "")
	testing.expect(t, session.lora == nil)
	testing.expect(t, session.weights.lora == nil)
	testing.expect(t, session.engine.(^Lfm3_Vk_Engine) == engine)
	testing.expect(t, session_on_gpu(session))
	testing.expect_value(t, len(engine.exec.lora.pairs), 0)
	testing.expect(t, state.lora_path == "")
}
