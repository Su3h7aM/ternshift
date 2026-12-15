package vk

import "core:math"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:testing"
import "../quant"

@(private)
Quant_Decode_Format_Spec :: struct {
	name:        string,
	block_bytes: u32,
	grid_len:    u32,
	gemv_shader: string,
	gemm_shader: string, // empty for F32 (GEMV-only)
}

@(private)
QUANT_DECODE_FORMATS :: [14]Quant_Decode_Format_Spec{
	{"Q4_K",    144,    1, "gemv_q4_k.spv",     "gemm_q4_k.spv"},
	{"Q6_K",    210,    1, "gemv_q6_k.spv",     "gemm_q6_k.spv"},
	{"IQ3_S",   110,  512, "gemv_iq3_s.spv",    "gemm_iq3_s.spv"},
	{"Q8_0",     36,    1, "gemv_q8_0.spv",     "gemm_q8_0.spv"},
	{"Q5_K",    176,    1, "gemv_q5_k.spv",     "gemm_q5_k.spv"},
	{"IQ2_S",    82, 2048, "gemv_iq2_s.spv",    "gemm_iq2_s.spv"},
	{"IQ3_XXS",  98,  256, "gemv_iq3_xxs.spv",  "gemm_iq3_xxs.spv"},
	{"IQ2_XXS",  66,  512, "gemv_iq2_xxs.spv",  "gemm_iq2_xxs.spv"},
	{"IQ2_XS",   74, 1024, "gemv_iq2_xs.spv",   "gemm_iq2_xs.spv"},
	{"IQ4_XS",  136,   16, "gemv_iq4_xs.spv",   "gemm_iq4_xs.spv"},
	{"BF16",     64,    1, "gemv_bf16.spv",     "gemm_bf16.spv"},
	{"F32",     128,    1, "qwen4_gemv_f32.spv", ""},
	{"IQ1_M",    56, 1024, "gemv_iq1_m.spv",    "gemm_iq1_m.spv"},
	{"IQ1_S",    50, 1024, "gemv_iq1_s.spv",    "gemm_iq1_s.spv"},
}

@(private)
Quant_Decode_Dot32_Params :: struct #packed {
	rows:      u32,
	cols:      u32,
	row_bytes: u32,
}

@(private)
Quant_Decode_Stage_Params :: struct #packed {
	cols:      u32,
	row_bytes: u32,
}

@(private)
Quant_Decode_RowQ6_Params :: struct #packed {
	blocks: u32,
}

@(private)
Quant_Decode_Gemv_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	reserved:           [2]u32,
}

@(private)
QUANT_DECODE_DOT32_HARNESS :: `
import std;
import quant_decode;

feature TestSpec {
	Format: quant_decode::Format,
}

[[layout(.Std430)]]
struct Params {
	rows:      u32,
	cols:      u32,
	row_bytes: u32,
}

struct Bindings {
	[[immediate(0)]] pc:          Params,
	[[storage(0)]]   weights:     [array; _]u32,
	[[storage(1)]]   activations: [array; _]f32x4,
	[[storage(2)]]   output_data: [array; _]f32,
}

fn run_dot(
	pc: Params,
	weights: &storage [array; _]u32,
	activations: &storage [array; _]f32x4,
	output_data: &storage [array; _]f32,
	grid: &workgroup [array; const N]u32,
	const FMT: quant_decode::Format,
	const BLOCK_BYTES: u32,
) with (wg: std::WorkGroup) {
	let tid = wg.thread.id.x;
	quant_decode::load_grid(grid, tid, 64, FMT);
	std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY);
	if tid >= pc.rows {
		return;
	}
	let units = pc.cols >> 5;
	let row_base = tid * pc.row_bytes;
	let acc: f32 = 0.0;
	for let u: u32 = 0; u < units; u += 1 {
		let x = quant_decode::load_x32(activations, 0, u, FMT);
		acc = quant_decode::dot32(weights, row_base, u, x, acc, grid, FMT, BLOCK_BYTES);
	}
	output_data[tid] = acc;
}

[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	const if TestSpec.Format == .Q4_K {
		let g: workgroup [array; 1]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .Q4_K, quant_decode::Q4K_BLOCK_BYTES);
	} else const if TestSpec.Format == .Q6_K {
		let g: workgroup [array; 1]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .Q6_K, quant_decode::Q6K_BLOCK_BYTES);
	} else const if TestSpec.Format == .IQ3_S {
		let g: workgroup [array; 512]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .IQ3_S, quant_decode::IQ3_S_BLOCK_BYTES);
	} else const if TestSpec.Format == .Q8_0 {
		let g: workgroup [array; 1]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .Q8_0, quant_decode::Q8_0_BLOCK_BYTES);
	} else const if TestSpec.Format == .Q5_K {
		let g: workgroup [array; 1]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .Q5_K, quant_decode::Q5K_BLOCK_BYTES);
	} else const if TestSpec.Format == .IQ2_S {
		let g: workgroup [array; 2048]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .IQ2_S, quant_decode::IQ2_S_BLOCK_BYTES);
	} else const if TestSpec.Format == .IQ3_XXS {
		let g: workgroup [array; 256]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .IQ3_XXS, quant_decode::IQ3_XXS_BLOCK_BYTES);
	} else const if TestSpec.Format == .IQ2_XXS {
		let g: workgroup [array; 512]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .IQ2_XXS, quant_decode::IQ2_XXS_BLOCK_BYTES);
	} else const if TestSpec.Format == .IQ2_XS {
		let g: workgroup [array; 1024]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .IQ2_XS, quant_decode::IQ2_XS_BLOCK_BYTES);
	} else const if TestSpec.Format == .IQ4_XS {
		let g: workgroup [array; 16]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .IQ4_XS, quant_decode::IQ4_XS_BLOCK_BYTES);
	} else const if TestSpec.Format == .BF16 {
		let g: workgroup [array; 1]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .BF16, quant_decode::BF16_SLICE_BYTES);
	} else const if TestSpec.Format == .F32 {
		let g: workgroup [array; 1]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .F32, quant_decode::F32_SLICE_BYTES);
	} else const if TestSpec.Format == .IQ1_M {
		let g: workgroup [array; 1024]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .IQ1_M, quant_decode::IQ1_M_BLOCK_BYTES);
	} else {
		let g: workgroup [array; 1024]u32;
		run_dot(cs.pc, &cs.weights, &cs.activations, &cs.output_data, &g, .IQ1_S, quant_decode::IQ1_S_BLOCK_BYTES);
	}
}
`

@(private)
QUANT_DECODE_STAGE_HARNESS :: `
import std;
import quant_decode;

feature TestSpec {
	Format: quant_decode::Format,
	Header: quant_decode::HeaderLoad,
}

[[layout(.Std430)]]
struct Params {
	cols:      u32,
	row_bytes: u32,
}

struct Bindings {
	[[immediate(0)]] pc:          Params,
	[[storage(0)]]   weights:     [array; _]u32,
	[[storage(1)]]   output_data: [array; _]f32,
}

fn run_stage(
	pc: Params,
	weights: &storage [array; _]u32,
	output_data: &storage [array; _]f32,
	grid: &workgroup [array; const N]u32,
	const FMT: quant_decode::Format,
	const BLOCK_BYTES: u32,
	const HEADER: quant_decode::HeaderLoad,
) with (wg: std::WorkGroup) {
	let tile: workgroup [array; 2176]f32x2;
	let tid = wg.thread.id.x;
	quant_decode::load_grid(grid, tid, 64, FMT);
	std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY);
	if tid != 0 {
		return;
	}
	let units = pc.cols >> 5;
	for let slice: u32 = 0; slice < units; slice += 1 {
		quant_decode::stage_slice(&tile, 0, weights, 0, slice, 0, 4, grid, FMT, BLOCK_BYTES, HEADER);
		const if FMT == .Q4_K || FMT == .Q5_K {
			let base = quant_decode::slice_xbase_q45(slice) * 4;
			for let i: u32 = 0; i < 8; i += 1 {
				let lo = tile[i];
				let hi = tile[8 + i];
				output_data[base + i * 2] = lo.x;
				output_data[base + i * 2 + 1] = lo.y;
				output_data[base + 32 + i * 2] = hi.x;
				output_data[base + 32 + i * 2 + 1] = hi.y;
			}
		} else const if FMT == .Q6_K {
			let base = quant_decode::slice_xbase_q6(slice) * 4;
			for let i: u32 = 0; i < 8; i += 1 {
				let lo = tile[i];
				let hi = tile[8 + i];
				output_data[base + i * 2] = lo.x;
				output_data[base + i * 2 + 1] = lo.y;
				output_data[base + 64 + i * 2] = hi.x;
				output_data[base + 64 + i * 2 + 1] = hi.y;
			}
		} else {
			let base = slice * 32;
			for let i: u32 = 0; i < 16; i += 1 {
				let pair = tile[i];
				output_data[base + i * 2] = pair.x;
				output_data[base + i * 2 + 1] = pair.y;
			}
		}
	}
}

[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	const if TestSpec.Header == .Slice {
		const if TestSpec.Format == .Q4_K {
			let g: workgroup [array; 1]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .Q4_K, quant_decode::Q4K_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .Q6_K {
			let g: workgroup [array; 1]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .Q6_K, quant_decode::Q6K_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .IQ3_S {
			let g: workgroup [array; 512]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .IQ3_S, quant_decode::IQ3_S_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .Q8_0 {
			let g: workgroup [array; 1]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .Q8_0, quant_decode::Q8_0_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .Q5_K {
			let g: workgroup [array; 1]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .Q5_K, quant_decode::Q5K_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .IQ2_S {
			let g: workgroup [array; 2048]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .IQ2_S, quant_decode::IQ2_S_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .IQ3_XXS {
			let g: workgroup [array; 256]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .IQ3_XXS, quant_decode::IQ3_XXS_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .IQ2_XXS {
			let g: workgroup [array; 512]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .IQ2_XXS, quant_decode::IQ2_XXS_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .IQ2_XS {
			let g: workgroup [array; 1024]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .IQ2_XS, quant_decode::IQ2_XS_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .IQ4_XS {
			let g: workgroup [array; 16]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .IQ4_XS, quant_decode::IQ4_XS_BLOCK_BYTES, .Slice);
		} else const if TestSpec.Format == .BF16 {
			let g: workgroup [array; 1]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .BF16, quant_decode::BF16_SLICE_BYTES, .Slice);
		} else const if TestSpec.Format == .F32 {
			let g: workgroup [array; 1]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .F32, quant_decode::F32_SLICE_BYTES, .Slice);
		} else const if TestSpec.Format == .IQ1_M {
			let g: workgroup [array; 1024]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .IQ1_M, quant_decode::IQ1_M_BLOCK_BYTES, .Slice);
		} else {
			let g: workgroup [array; 1024]u32;
			run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .IQ1_S, quant_decode::IQ1_S_BLOCK_BYTES, .Slice);
		}
	} else {
		let g: workgroup [array; 1]u32;
		run_stage(cs.pc, &cs.weights, &cs.output_data, &g, .Q4_K, quant_decode::Q4K_BLOCK_BYTES, .Block);
	}
}
`

@(private)
QUANT_DECODE_ROW_Q6_HARNESS :: `
import std;
import quant_decode;

[[layout(.Std430)]]
struct Params {
	blocks: u32,
}

struct Bindings {
	[[immediate(0)]] pc:          Params,
	[[storage(0)]]   weights:     [array; _]u32,
	[[storage(1)]]   output_data: [array; _]f32,
}

[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let block = wg.id.x;
	if block >= cs.pc.blocks {
		return;
	}
	let lane = wg.thread.id.x;
	let l = lane & 31;
	let half_block = lane >> 5;
	let vals = quant_decode::row_q6(&cs.weights, block * quant_decode::Q6K_BLOCK_BYTES, lane);
	let out_base = block * 256 + half_block * 128;
	cs.output_data[out_base + l] = vals.x;
	cs.output_data[out_base + l + 32] = vals.y;
	cs.output_data[out_base + l + 64] = vals.z;
	cs.output_data[out_base + l + 96] = vals.w;
}
`

@(private)
quant_decode_compile_libs :: proc(
	t: ^testing.T,
	compiler: ^Bento_Compiler,
) -> (std_sbc, qd_sbc: []u8, ok: bool) {
	source_root := filepath.dir(filepath.dir(filepath.dir(#directory)))
	std_path, _ := filepath.join({source_root, "third_party", "shokado", "std.bento"}, context.temp_allocator)
	std_src, std_read_err := os.read_entire_file(std_path, context.temp_allocator)
	if !testing.expect(t, std_read_err == nil, "vendored std.bento must exist") {
		return nil, nil, false
	}
	std_diag: string
	std_err: Bento_Error
	std_sbc, std_diag, std_err = bento_compile_sbc(compiler, "std.bento", string(std_src))
	defer delete(std_diag)
	if !testing.expectf(t, std_err == .None, "std.bento compile failed: %s", std_diag) {
		delete(std_sbc)
		return nil, nil, false
	}

	qd_path, _ := filepath.join({source_root, "shaders", "lib", "quant_decode.bento"}, context.temp_allocator)
	qd_src, qd_read_err := os.read_entire_file(qd_path, context.temp_allocator)
	if !testing.expect(t, qd_read_err == nil, "shaders/lib/quant_decode.bento must exist") {
		delete(std_sbc)
		return nil, nil, false
	}
	qd_diag: string
	qd_err: Bento_Error
	qd_sbc, qd_diag, qd_err = bento_compile_sbc(compiler, "quant_decode.bento", string(qd_src), [][]u8{std_sbc})
	defer delete(qd_diag)
	if !testing.expectf(t, qd_err == .None, "quant_decode.bento compile failed: %s", qd_diag) {
		delete(std_sbc)
		delete(qd_sbc)
		return nil, nil, false
	}
	return std_sbc, qd_sbc, true
}

@(private)
quant_decode_build_weights :: proc(
	name: string,
	rows, cols: int,
) -> (raw: []u8, decoded: []f32, row_bytes: u32) {
	decoded = make([]f32, rows * cols)
	switch name {
	case "Q4_K":
		blocks := make([]quant.Block_Q4_K, rows * (cols / quant.QK_K))
		for &blk, bi in blocks {
			blk.d = quant.f32_to_f16(0.015625 + 0.001953125 * f32(bi % 5))
			blk.dmin = quant.f32_to_f16(0.0078125 + 0.0009765625 * f32(bi % 3))
			for &s, i in blk.scales { s = u8((bi * 17 + i * 29 + 5) & 0xff) }
			for &q, i in blk.qs { q = u8((bi * 31 + i * 37 + 11) & 0xff) }
		}
		quant.dequantize_row_q4_k(blocks, decoded)
		raw = slice.clone(slice.to_bytes(blocks))
		delete(blocks)
		row_bytes = u32((cols / quant.QK_K) * size_of(quant.Block_Q4_K))
	case "Q5_K":
		blocks := make([]quant.Block_Q5_K, rows * (cols / quant.QK_K))
		for &blk, bi in blocks {
			blk.d = quant.f32_to_f16(0.015625 + 0.001953125 * f32(bi % 5))
			blk.dmin = quant.f32_to_f16(0.0078125 + 0.0009765625 * f32(bi % 3))
			for &s, i in blk.scales { s = u8((bi * 19 + i * 23 + 7) & 0xff) }
			for &h, i in blk.qh { h = u8((bi * 41 + i * 13 + 3) & 0xff) }
			for &q, i in blk.qs { q = u8((bi * 29 + i * 43 + 17) & 0xff) }
		}
		quant.dequantize_row_q5_k(blocks, decoded)
		raw = slice.clone(slice.to_bytes(blocks))
		delete(blocks)
		row_bytes = u32((cols / quant.QK_K) * size_of(quant.Block_Q5_K))
	case "Q6_K":
		blocks := make([]quant.Block_Q6_K, rows * (cols / quant.QK_K))
		for &blk, bi in blocks {
			for &q, i in blk.ql { q = u8((bi * 31 + i * 37 + 13) & 0xff) }
			for &h, i in blk.qh { h = u8((bi * 17 + i * 53 + 9) & 0xff) }
			for &s, i in blk.scales { s = i8(i32((bi * 11 + i * 7) % 31) - 15) }
			blk.d = quant.f32_to_f16(0.0078125 + 0.001953125 * f32(bi % 5))
		}
		quant.dequantize_row_q6_k(blocks, decoded)
		raw = slice.clone(slice.to_bytes(blocks))
		delete(blocks)
		row_bytes = u32((cols / quant.QK_K) * size_of(quant.Block_Q6_K))
	case "Q8_0":
		blocks := make([]quant.Block_Q8_0, rows * (cols / quant.QK8_0))
		for &blk, bi in blocks {
			blk.d = quant.f32_to_f16(0.0078125 + 0.0009765625 * f32(bi % 7))
			for &q, i in blk.qs { q = i8(i32((bi * 23 + i * 19) % 127) - 63) }
		}
		quant.dequantize_row_q8_0(blocks, decoded)
		// The GPU kernels read the 36-byte block layout; CPU dequant above
		// stays on the raw 34-byte blocks, so both decodings are checked
		// against the same values.
		repacked_ok: bool
		raw, repacked_ok = quant.repack_q8_0_blocks_for_gpu(blocks)
		ensure(repacked_ok, "Q8_0 test weights must repack")
		delete(blocks)
		row_bytes = u32((cols / quant.QK8_0) * quant.Q8_0_GPU_BLOCK_BYTES)
	case "BF16":
		vals := make([]u16, rows * cols)
		for &v, i in vals {
			v = quant.f32_to_bf16(f32(((i * 37) % 101) - 50) * 0.015625)
		}
		quant.dequantize_row_bf16(vals, decoded)
		raw = slice.clone(slice.to_bytes(vals))
		delete(vals)
		row_bytes = u32(cols * size_of(u16))
	case "F32":
		vals := make([]f32, rows * cols)
		for &v, i in vals {
			v = f32(((i * 41) % 97) - 48) * 0.015625
		}
		quant.dequantize_row_f32(vals, decoded)
		raw = slice.clone(slice.to_bytes(vals))
		delete(vals)
		row_bytes = u32(cols * size_of(f32))
	case "IQ4_XS":
		blocks := make([]quant.Block_IQ4_XS, rows * (cols / quant.QK_K))
		qwen4_gemm_iq4_xs_fill_weights(blocks)
		quant.dequantize_row_iq4_xs(blocks, decoded)
		raw = slice.clone(slice.to_bytes(blocks))
		delete(blocks)
		row_bytes = u32((cols / quant.QK_K) * size_of(quant.Block_IQ4_XS))
	case "IQ3_S":
		blocks := make([]quant.Block_IQ3_S, rows * (cols / quant.QK_K))
		for &blk, bi in blocks {
			blk.d = quant.f32_to_f16(0.015625 + 0.001953125 * f32(bi % 5))
			for &v, i in blk.qs { v = u8((bi * 31 + i * 37) & 0xff) }
			for &v, i in blk.qh { v = u8((bi * 17 + i * 73) & 0xff) }
			for &v, i in blk.signs { v = u8((bi * 43 + i * 41) & 0xff) }
			for &v, i in blk.scales { v = u8((bi * 19 + i * 59) & 0xff) }
		}
		quant.dequantize_row_iq3_s(blocks, decoded)
		raw = slice.clone(slice.to_bytes(blocks))
		delete(blocks)
		row_bytes = u32((cols / quant.QK_K) * size_of(quant.Block_IQ3_S))
	case "IQ2_S":
		blocks := make([]quant.Block_IQ2_S, rows * (cols / quant.QK_K))
		for &blk, bi in blocks {
			blk.d = quant.f32_to_f16(0.015625 + 0.001953125 * f32(bi % 5))
			for &v, i in blk.qs { v = u8((bi * 31 + i * 37) & 0xff) }
			for &v, i in blk.qh { v = u8((bi * 17 + i * 73) & 0xff) }
			for &v, i in blk.scales { v = u8((bi * 19 + i * 59) & 0xff) }
		}
		quant.dequantize_row_iq2_s(blocks, decoded)
		raw = slice.clone(slice.to_bytes(blocks))
		delete(blocks)
		row_bytes = u32((cols / quant.QK_K) * size_of(quant.Block_IQ2_S))
	case "IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ1_S":
		block_bytes := size_of(quant.Block_IQ3_XXS)
		switch name {
		case "IQ2_XXS": block_bytes = size_of(quant.Block_IQ2_XXS)
		case "IQ2_XS":  block_bytes = size_of(quant.Block_IQ2_XS)
		case "IQ1_S":   block_bytes = size_of(quant.Block_IQ1_S)
		}
		total_blocks := rows * (cols / quant.QK_K)
		raw = make([]u8, total_blocks * block_bytes)
		for bi in 0 ..< total_blocks {
			base := bi * block_bytes
			d := quant.f32_to_f16(0.015625 + 0.00390625 * f32(bi % 5))
			raw[base + 0] = u8(d & 0xff)
			raw[base + 1] = u8(d >> 8)
			for j in 2 ..< block_bytes {
				raw[base + j] = u8((bi * 41 + j * 37 + 19) & 0xff)
			}
		}
		switch name {
		case "IQ3_XXS": quant.dequantize_row_iq3_xxs(slice.reinterpret([]quant.Block_IQ3_XXS, raw), decoded)
		case "IQ2_XXS": quant.dequantize_row_iq2_xxs(slice.reinterpret([]quant.Block_IQ2_XXS, raw), decoded)
		case "IQ2_XS":  quant.dequantize_row_iq2_xs(slice.reinterpret([]quant.Block_IQ2_XS, raw), decoded)
		case "IQ1_S":   quant.dequantize_row_iq1_s(slice.reinterpret([]quant.Block_IQ1_S, raw), decoded)
		}
		row_bytes = u32((cols / quant.QK_K) * block_bytes)
	case "IQ1_M":
		block_bytes := size_of(quant.Block_IQ1_M)
		total_blocks := rows * (cols / quant.QK_K)
		raw = make([]u8, total_blocks * block_bytes)
		for bi in 0 ..< total_blocks {
			base := bi * block_bytes
			for j in 0 ..< 32 { raw[base + j] = u8((bi * 31 + j * 37 + 13) & 0xff) }
			for j in 0 ..< 16 { raw[base + 32 + j] = u8((bi * 19 + j * 53 + 7) & 0xff) }
			sc := [4]u16{
				u16((bi * 17 + 0x0123) & 0x0fff),
				u16((bi * 23 + 0x0456) & 0x0fff),
				u16(0x8000 | ((bi * 29 + 0x0789) & 0x0fff)),
				u16(0x2000 | ((bi * 31 + 0x0abc) & 0x0fff)),
			}
			for s_idx in 0 ..< 4 {
				raw[base + 48 + 2 * s_idx + 0] = u8(sc[s_idx] & 0xff)
				raw[base + 48 + 2 * s_idx + 1] = u8(sc[s_idx] >> 8)
			}
		}
		quant.dequantize_row_iq1_m(slice.reinterpret([]quant.Block_IQ1_M, raw), decoded)
		row_bytes = u32((cols / quant.QK_K) * block_bytes)
	}
	return raw, decoded, row_bytes
}

@(private)
quant_decode_pipeline_from_spv :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	spv_bytes: []u8,
	bindings: int,
	push_size: u32,
) -> (result: Qwen4_Test_Pipeline, ok: bool) {
	shader := Shader_Bytecode{
		bytes = spv_bytes,
		words = slice.reinterpret([]u32, spv_bytes),
	}
	pipeline, pipeline_err := create_compute_pipeline(ctx, shader, bindings, push_size)
	if pipeline_err != .None {
		testing.expectf(t, false, "create_compute_pipeline: %s", vk_error_string(pipeline_err))
		return {}, false
	}
	set, set_err := allocate_descriptor_set(ctx, &pipeline)
	if set_err != .None {
		testing.expectf(t, false, "allocate_descriptor_set: %s", vk_error_string(set_err))
		destroy_compute_pipeline(ctx, &pipeline)
		return {}, false
	}
	return Qwen4_Test_Pipeline{pipeline = pipeline, set = set}, true
}

// Offline Bento compilation and linking test covering all 14 GEMV / 13 GEMM formats
// (including IQ1_S) through quant_decode::dot32, stage_slice, and row_q6, plus
// verification that all compiled production .spv outputs exist and are valid SPIR-V.
@(test)
test_quant_decode_bento_compile_all_formats :: proc(t: ^testing.T) {
	compiler := embedded_bento()

	std_sbc, qd_sbc, libs_ok := quant_decode_compile_libs(t, &compiler)
	if !libs_ok {
		return
	}
	defer delete(std_sbc)
	defer delete(qd_sbc)

	dot_sbc, dot_diag, dot_err := bento_compile_sbc(&compiler, "test_dot32.bento", QUANT_DECODE_DOT32_HARNESS, [][]u8{std_sbc, qd_sbc})
	defer delete(dot_sbc)
	defer delete(dot_diag)
	if !testing.expectf(t, dot_err == .None, "dot32 harness compile failed: %s", dot_diag) {
		return
	}

	stage_sbc, stage_diag, stage_err := bento_compile_sbc(&compiler, "test_stage.bento", QUANT_DECODE_STAGE_HARNESS, [][]u8{std_sbc, qd_sbc})
	defer delete(stage_sbc)
	defer delete(stage_diag)
	if !testing.expectf(t, stage_err == .None, "stage_slice harness compile failed: %s", stage_diag) {
		return
	}

	rowq6_sbc, rowq6_diag, rowq6_err := bento_compile_sbc(&compiler, "test_row_q6.bento", QUANT_DECODE_ROW_Q6_HARNESS, [][]u8{std_sbc, qd_sbc})
	defer delete(rowq6_sbc)
	defer delete(rowq6_diag)
	if !testing.expectf(t, rowq6_err == .None, "row_q6 harness compile failed: %s", rowq6_diag) {
		return
	}

	rowq6_spv, rowq6_ldiag, rowq6_lerr := bento_link_spirv(
		&compiler,
		[][]u8{rowq6_sbc, qd_sbc},
		{entry = "main", environment = "vulkan1.2", flags = {.Opt, .Math_Contract}},
	)
	defer delete(rowq6_spv)
	defer delete(rowq6_ldiag)
	testing.expectf(t, rowq6_lerr == .None, "row_q6 link failed: %s", rowq6_ldiag)
	if rowq6_lerr == .None {
		words := slice.reinterpret([]u32, rowq6_spv)
		testing.expect_value(t, words[0], u32(0x07230203))
		testing.expect_value(t, shader_properties(words).workgroup_x, u32(64))
	}

	for spec in QUANT_DECODE_FORMATS {
		dot_spv, d_diag, d_err := bento_link_spirv(
			&compiler,
			[][]u8{dot_sbc, qd_sbc},
			{
				entry = "main",
				environment = "vulkan1.2",
				flags = {.Opt, .Math_Contract},
				features = {{feature = "TestSpec", field = "Format", value = spec.name}},
			},
		)
		testing.expectf(t, d_err == .None, "dot32 link %s failed: %s", spec.name, d_diag)
		if d_err == .None {
			words := slice.reinterpret([]u32, dot_spv)
			testing.expect_value(t, words[0], u32(0x07230203))
			testing.expect_value(t, shader_properties(words).workgroup_x, u32(64))
		}
		delete(dot_spv)
		delete(d_diag)

		stage_spv, s_diag, s_err := bento_link_spirv(
			&compiler,
			[][]u8{stage_sbc, qd_sbc},
			{
				entry = "main",
				environment = "vulkan1.2",
				flags = {.Opt, .Math_Contract},
				features = {
					{feature = "TestSpec", field = "Format", value = spec.name},
					{feature = "TestSpec", field = "Header", value = "Slice"},
				},
			},
		)
		testing.expectf(t, s_err == .None, "stage_slice link %s failed: %s", spec.name, s_diag)
		if s_err == .None {
			words := slice.reinterpret([]u32, stage_spv)
			testing.expect_value(t, words[0], u32(0x07230203))
		}
		delete(stage_spv)
		delete(s_diag)

		// Verify compiled production GEMV and GEMM .spv outputs exist on disk.
		gemv_spv, gemv_err := load_shader(spec.gemv_shader)
		testing.expectf(t, gemv_err == .None, "missing production GEMV shader %s (%v)", spec.gemv_shader, gemv_err)
		if gemv_err == .None {
			testing.expect_value(t, gemv_spv.words[0], u32(0x07230203))
			destroy_shader(&gemv_spv)
		}
		if spec.gemm_shader != "" {
			gemm_spv, gemm_err := load_shader(spec.gemm_shader)
			testing.expectf(t, gemm_err == .None, "missing production GEMM shader %s (%v)", spec.gemm_shader, gemm_err)
			if gemm_err == .None {
				testing.expect_value(t, gemm_spv.words[0], u32(0x07230203))
				destroy_shader(&gemm_spv)
			}
		}
	}

	// Also verify Header=Block link path compiles cleanly.
	block_spv, b_diag, b_err := bento_link_spirv(
		&compiler,
		[][]u8{stage_sbc, qd_sbc},
		{
			entry = "main",
			environment = "vulkan1.2",
			flags = {.Opt, .Math_Contract},
			features = {
				{feature = "TestSpec", field = "Format", value = "Q4_K"},
				{feature = "TestSpec", field = "Header", value = "Block"},
			},
		},
	)
	defer delete(block_spv)
	defer delete(b_diag)
	testing.expectf(t, b_err == .None, "stage_slice Header=Block link failed: %s", b_diag)
}

// GPU per-format decode accuracy and smoke dispatch for all 14 GEMV / 13 GEMM formats
// (including IQ1_S): tests quant_decode::dot32, quant_decode::stage_slice,
// quant_decode::row_q6, and every production GEMV/GEMM .spv against CPU dequantization.
@(test)
test_quant_decode_all_formats_gpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	compiler := embedded_bento()

	std_sbc, qd_sbc, libs_ok := quant_decode_compile_libs(t, &compiler)
	if !libs_ok {
		return
	}
	defer delete(std_sbc)
	defer delete(qd_sbc)

	dot_sbc, dot_diag, dot_err := bento_compile_sbc(&compiler, "test_dot32.bento", QUANT_DECODE_DOT32_HARNESS, [][]u8{std_sbc, qd_sbc})
	defer delete(dot_sbc)
	defer delete(dot_diag)
	if !testing.expectf(t, dot_err == .None, "dot32 harness compile failed: %s", dot_diag) {
		return
	}

	stage_sbc, stage_diag, stage_err := bento_compile_sbc(&compiler, "test_stage.bento", QUANT_DECODE_STAGE_HARNESS, [][]u8{std_sbc, qd_sbc})
	defer delete(stage_sbc)
	defer delete(stage_diag)
	if !testing.expectf(t, stage_err == .None, "stage_slice harness compile failed: %s", stage_diag) {
		return
	}

	rowq6_sbc, rowq6_diag, rowq6_err := bento_compile_sbc(&compiler, "test_row_q6.bento", QUANT_DECODE_ROW_Q6_HARNESS, [][]u8{std_sbc, qd_sbc})
	defer delete(rowq6_sbc)
	defer delete(rowq6_diag)
	if !testing.expectf(t, rowq6_err == .None, "row_q6 harness compile failed: %s", rowq6_diag) {
		return
	}

	rows :: 4
	cols :: 512
	tokens :: 3

	x1 := make([]f32, cols)
	defer delete(x1)
	qwen4_fill_activations(x1)
	x1_buf, x1_ok := qwen4_upload_f32(t, &ctx, x1)
	if !x1_ok {
		return
	}
	defer destroy_buffer(&ctx, &x1_buf)

	xm := make([]f32, tokens * cols)
	defer delete(xm)
	qwen4_fill_activations(xm)
	xm_buf, xm_ok := qwen4_upload_f32(t, &ctx, xm)
	if !xm_ok {
		return
	}
	defer destroy_buffer(&ctx, &xm_buf)

	for spec in QUANT_DECODE_FORMATS {
		raw, decoded, row_bytes := quant_decode_build_weights(spec.name, rows, cols)
		defer delete(raw)
		defer delete(decoded)

		w_buf, w_ok := qwen4_upload_raw(t, &ctx, raw, GEMV_WEIGHT_TAIL_BYTES)
		if !w_ok {
			continue
		}
		defer destroy_buffer(&ctx, &w_buf)

		want1: [rows]f32
		for r in 0 ..< rows {
			sum: f32
			for c in 0 ..< cols {
				sum += decoded[r * cols + c] * x1[c]
			}
			want1[r] = sum
		}

		// 1. Direct quant_decode::dot32 parity.
		{
			spv, diag, lerr := bento_link_spirv(
				&compiler,
				[][]u8{dot_sbc, qd_sbc},
				{
					entry = "main",
					environment = "vulkan1.2",
					flags = {.Opt, .Math_Contract},
					features = {{feature = "TestSpec", field = "Format", value = spec.name}},
				},
			)
			defer delete(spv)
			defer delete(diag)
			if testing.expectf(t, lerr == .None, "dot32 link %s: %s", spec.name, diag) {
				pipe, p_ok := quant_decode_pipeline_from_spv(t, &ctx, spv, 3, u32(size_of(Quant_Decode_Dot32_Params)))
				if p_ok {
					defer qwen4_pipeline_destroy(&ctx, &pipe)
					y_buf, y_ok := qwen4_buffer_create(t, &ctx, u64(rows * size_of(f32)), .Device_Local)
					if y_ok {
						defer destroy_buffer(&ctx, &y_buf)
						params := Quant_Decode_Dot32_Params{u32(rows), u32(cols), row_bytes}
						if qwen4_dispatch_single(t, &ctx, &pipe, []^Buffer{&w_buf, &x1_buf, &y_buf}, &params, u32(size_of(params)), 1) {
							got, g_ok := qwen4_download_f32(t, &ctx, &y_buf, rows)
							if g_ok {
								defer delete(got)
								for r in 0 ..< rows {
									testing.expectf(
										t,
										math.abs(got[r] - want1[r]) <= 1e-4 * max(1.0, math.abs(want1[r])),
										"dot32 %s row=%d got=%v want=%v",
										spec.name, r, got[r], want1[r],
									)
								}
							}
						}
					}
				}
			}
		}

		// 2. Direct quant_decode::stage_slice element-by-element parity on row 0.
		{
			spv, diag, lerr := bento_link_spirv(
				&compiler,
				[][]u8{stage_sbc, qd_sbc},
				{
					entry = "main",
					environment = "vulkan1.2",
					flags = {.Opt, .Math_Contract},
					features = {
						{feature = "TestSpec", field = "Format", value = spec.name},
						{feature = "TestSpec", field = "Header", value = "Slice"},
					},
				},
			)
			defer delete(spv)
			defer delete(diag)
			if testing.expectf(t, lerr == .None, "stage_slice link %s: %s", spec.name, diag) {
				pipe, p_ok := quant_decode_pipeline_from_spv(t, &ctx, spv, 2, u32(size_of(Quant_Decode_Stage_Params)))
				if p_ok {
					defer qwen4_pipeline_destroy(&ctx, &pipe)
					out_buf, out_ok := qwen4_buffer_create(t, &ctx, u64(cols * size_of(f32)), .Device_Local)
					if out_ok {
						defer destroy_buffer(&ctx, &out_buf)
						params := Quant_Decode_Stage_Params{u32(cols), row_bytes}
						if qwen4_dispatch_single(t, &ctx, &pipe, []^Buffer{&w_buf, &out_buf}, &params, u32(size_of(params)), 1) {
							got, g_ok := qwen4_download_f32(t, &ctx, &out_buf, cols)
							if g_ok {
								defer delete(got)
								for c in 0 ..< cols {
									testing.expectf(
										t,
										math.abs(got[c] - decoded[c]) <= 1e-5 * max(1.0, math.abs(decoded[c])),
										"stage_slice %s col=%d got=%v want=%v",
										spec.name, c, got[c], decoded[c],
									)
								}
							}
						}
					}
				}
			}
		}

		// 3. Direct quant_decode::row_q6 parity on row 0 of Q6_K.
		if spec.name == "Q6_K" {
			spv, diag, lerr := bento_link_spirv(
				&compiler,
				[][]u8{rowq6_sbc, qd_sbc},
				{entry = "main", environment = "vulkan1.2", flags = {.Opt, .Math_Contract}},
			)
			defer delete(spv)
			defer delete(diag)
			if testing.expectf(t, lerr == .None, "row_q6 link: %s", diag) {
				pipe, p_ok := quant_decode_pipeline_from_spv(t, &ctx, spv, 2, u32(size_of(Quant_Decode_RowQ6_Params)))
				if p_ok {
					defer qwen4_pipeline_destroy(&ctx, &pipe)
					out_buf, out_ok := qwen4_buffer_create(t, &ctx, u64(cols * size_of(f32)), .Device_Local)
					if out_ok {
						defer destroy_buffer(&ctx, &out_buf)
						blocks := u32(cols / quant.QK_K)
						params := Quant_Decode_RowQ6_Params{blocks}
						if qwen4_dispatch_single(t, &ctx, &pipe, []^Buffer{&w_buf, &out_buf}, &params, u32(size_of(params)), blocks) {
							got, g_ok := qwen4_download_f32(t, &ctx, &out_buf, cols)
							if g_ok {
								defer delete(got)
								for c in 0 ..< cols {
									testing.expectf(
										t,
										math.abs(got[c] - decoded[c]) <= 1e-5 * max(1.0, math.abs(decoded[c])),
										"row_q6 col=%d got=%v want=%v",
										c, got[c], decoded[c],
									)
								}
							}
						}
					}
				}
			}
		}

		// 4. Production GEMV smoke dispatch (all 14 formats, including IQ1_S).
		{
			pipe, p_ok := qwen4_pipeline_create(t, &ctx, spec.gemv_shader, 3, u32(size_of(Quant_Decode_Gemv_Params)))
			if p_ok {
				defer qwen4_pipeline_destroy(&ctx, &pipe)
				y_buf, y_ok := qwen4_buffer_create(t, &ctx, u64(rows * size_of(f32)), .Device_Local)
				if y_ok {
					defer destroy_buffer(&ctx, &y_buf)
					log2 := u32(6)
					if spec.name == "F32" {
						log2 = 0 // silu_rows = 0 for F32 GEMV
					}
					params := Quant_Decode_Gemv_Params{n = u32(rows), k = u32(cols), lanes_per_row_log2 = log2}
					if qwen4_dispatch_single(t, &ctx, &pipe, []^Buffer{&w_buf, &x1_buf, &y_buf}, &params, u32(size_of(params)), u32((rows + 3) / 4)) {
						got, g_ok := qwen4_download_f32(t, &ctx, &y_buf, rows)
						if g_ok {
							defer delete(got)
							for r in 0 ..< rows {
								testing.expectf(
									t,
									math.abs(got[r] - want1[r]) <= 1e-4 * max(1.0, math.abs(want1[r])),
									"GEMV %s row=%d got=%v want=%v",
									spec.gemv_shader, r, got[r], want1[r],
								)
							}
						}
					}
				}
			}
		}

		// 5. Production GEMM smoke dispatch (all 13 formats, including IQ1_S).
		// A nonzero output_offset must shift the dense GEMM's token rows and
		// leave the sentinel rows before and after the write window intact.
		if spec.gemm_shader != "" {
			pipe, p_ok := qwen4_pipeline_create(t, &ctx, spec.gemm_shader, 3, u32(size_of(Gemm_Params)))
			if p_ok {
				defer qwen4_pipeline_destroy(&ctx, &pipe)
				GEMM_OFFSET :: 2
				before := GEMM_OFFSET * rows
				after := (GEMM_OFFSET + tokens) * rows
				output_values := make([]f32, after + rows)
				defer delete(output_values)
				for &value in output_values {
					value = -7.25
				}
				y_buf, y_ok := qwen4_upload_f32(t, &ctx, output_values)
				if y_ok {
					defer destroy_buffer(&ctx, &y_buf)
					command, cmd_err := cmd_begin(&ctx)
					if testing.expectf(t, cmd_err == .None, "GEMM %s cmd_begin: %s", spec.gemm_shader, vk_error_string(cmd_err)) {
						cmd_bind_pipeline(&command, &pipe.pipeline)
						if cmd_bind_buffers(&command, pipe.set, []^Buffer{&w_buf, &xm_buf, &y_buf}) == .None {
							params := Gemm_Params{
								rows          = u32(rows),
								cols          = u32(cols),
								tokens        = u32(tokens),
								output_offset = u32(GEMM_OFFSET),
							}
							cmd_push_constants(&command, &pipe.pipeline, &params, u32(size_of(params)))
							cmd_dispatch(&command, u32((rows + 127) / 128), u32((tokens + 63) / 64))
							if testing.expectf(t, cmd_end_and_submit(&command) == .None, "GEMM %s submit failed", spec.gemm_shader) {
								got, g_ok := qwen4_download_f32(t, &ctx, &y_buf, len(output_values))
								if g_ok {
									defer delete(got)
									for tok in 0 ..< tokens {
										for r in 0 ..< rows {
											want: f32
											for c in 0 ..< cols {
												want += decoded[r * cols + c] * xm[tok * cols + c]
											}
											actual := got[(GEMM_OFFSET + tok) * rows + r]
											testing.expectf(
												t,
												math.abs(actual - want) <= 1e-4 * max(1.0, math.abs(want)),
												"GEMM %s tok=%d row=%d got=%v want=%v",
												spec.gemm_shader, tok, r, actual, want,
											)
										}
									}
									guards_ok := true
									for index in 0 ..< before {
										guards_ok = guards_ok && got[index] == -7.25
									}
									for index in after ..< len(got) {
										guards_ok = guards_ok && got[index] == -7.25
									}
									testing.expectf(t, guards_ok, "GEMM %s wrote outside the shifted output window", spec.gemm_shader)
								}
							}
						} else {
							cmd_cancel(&command)
							testing.expectf(t, false, "GEMM %s bind failed", spec.gemm_shader)
						}
					}
				}
			}
		}
	}
}
