// `ternshift bench --quants`: measures how fast every weight format the engine
// supports runs on this machine's Vulkan GPU and CPU, without a model file.
//
// Every weight matrix is synthesized deterministically in memory,
// benchmarked as an M=1 GEMV and a batched GEMM,
// and freed again; nothing touches disk. The command prints a hardware summary
// (CPU cores and ISA, Linux RAM, GPU name, subgroup size and VRAM), a
// side-by-side bandwidth/throughput table per device with the path that ran
// and the reason for any format that a device cannot run, and a recommendation
// for this machine. The recommendation says that it measures speed and size,
// not quality.
//
// The measurements reuse the package backends directly: `cpu.mat_vec` /
// `cpu.mat_mul` on the host and the Wave64 GEMV/GEMM compute shaders through
// `vk` on the GPU, with the exact push-constant and binding ABIs the model
// executors use. Run it with `ternshift bench --quants`.
package main

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"
import "vendor:vulkan"
import cpu "./cpu"
import model "./model"
import quant "./quant"
import tensor "./tensor"
import vk "./vk"

// Options the quant comparison accepts on top of the model bench options.
// `--quants` and `--json` are bare flags handled separately.
QUANT_BENCH_OPTIONS := []string{"quants", "formats", "iters", "shape-rows", "shape-cols", "expert-rows"}

// GPU dispatch geometry, mirroring the GEMV/GEMM shaders and the planners in
// src/model/lfm3_vk.odin and src/vk.
QUANT_BENCH_GEMV_WORKGROUP :: 64
QUANT_BENCH_GEMV_ROWS_PER_LANE :: 4
QUANT_BENCH_GEMV_WARMUP :: 400
QUANT_BENCH_GEMM_WARMUP :: 8
QUANT_BENCH_PASSES :: 3
QUANT_BENCH_GEMM_TOKENS_GPU :: 128
QUANT_BENCH_GEMM_TOKENS_CPU :: 64
QUANT_BENCH_SHAPE_COUNT :: 2

// Slack zeroed after every weight upload: the Q6_K and Q8_0 shaders funnel-shift
// the last bytes of a row, which can read a few bytes past the tensor end.
QUANT_BENCH_WEIGHT_TAIL :: 16

QUANT_BENCH_MAX_FLAGS :: 64
QUANT_BENCH_MAX_NOTES :: 4

// ---------------------------------------------------------------------------
// Formats, configuration and result rows
// ---------------------------------------------------------------------------

// Quant_Bench_Format is one weight format the benchmark measures.
Quant_Bench_Format :: tensor.DType

@(rodata)
quant_bench_formats := [?]Quant_Bench_Format{
	.Q4_K, .Q5_K, .Q6_K, .Q2_K, .Q3_K, .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q8_0, .Q8_1, .Q8_K,
	.IQ4_XS, .IQ4_NL, .IQ3_XXS, .IQ3_S, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ1_S, .IQ1_M,
	.TQ1_0, .TQ2_0, .Q1_0, .Q2_0, .PTQ1_0, .PTQ1_S, .NVFP4, .MXFP4, .F8_E4M3, .F16, .BF16, .F32,
	.FQ0P5, .FQ0P75, .FQ1, .FQ1P25, .FQ1P5, .FQ1P75, .FQ2, .FQ2P5, .FQ3, .FQ3P5,
	.FQ4, .FQ4P5, .FQ5, .FQ5P5, .FQ6,
}

// quant_bench_selected_formats returns the formats named by `--formats`, or
// every supported weight format when the option is absent.
quant_bench_selected_formats :: proc(cfg: Quant_Bench_Config) -> []Quant_Bench_Format {
	if len(cfg.formats) > 0 {
		return cfg.formats
	}
	return quant_bench_formats[:]
}

quant_bench_format_name :: tensor.dtype_name
quant_bench_format_dtype :: proc(format: Quant_Bench_Format) -> tensor.DType {
	return format
}

// quant_bench_format_bpw reports the stored bits per weight of a format.
quant_bench_format_bpw :: proc(format: Quant_Bench_Format) -> f64 {
	dtype := quant_bench_format_dtype(format)
	block := tensor.dtype_block(dtype)
	return f64(8*block.bytes)/f64(block.elements)
}

// quant_bench_formats_complete reports the engine weight formats that the
// comparison does not cover. The test fails when this list is not empty.
quant_bench_formats_missing :: proc() -> []Quant_Bench_Format {
	missing := make([dynamic]Quant_Bench_Format, context.temp_allocator)
	for dtype in tensor.DType {
		if dtype == .I32 || dtype == .U32 {
			continue
		}
		if !slice.contains(quant_bench_formats[:], dtype) {
			append(&missing, dtype)
		}
	}
	return missing[:]
}

// Quant_Bench_Device is the backend a measured row belongs to.
Quant_Bench_Device :: enum u8 {
	Gpu,
	Cpu,
}

// Quant_Bench_Shape_Kind separates the dense-trunk matrix from the MoE routed
// expert matrix, which the recommendation weighs differently.
Quant_Bench_Shape_Kind :: enum u8 {
	Dense,
	Expert,
}

// quant_bench_shape_name is the table label of a shape kind.
quant_bench_shape_name :: proc(shape: Quant_Bench_Shape_Kind) -> string {
	switch shape {
	case .Dense:
		return "dense trunk"
	case .Expert:
		return "moe expert"
	}
	return "?"
}

// Quant_Bench_Config is everything the benchmark runners need to know.
Quant_Bench_Config :: struct {
	formats:     []Quant_Bench_Format,
	threads:     int,
	iters:       int,
	dense_rows:  int,
	cols:        int,
	expert_rows: int,
}

// Quant_Bench_Row is one measured format/shape/device combination. A zero
// `gemv_us` or `gemm_m` means that measurement did not run (or timed nothing).
Quant_Bench_Row :: struct {
	device:       Quant_Bench_Device,
	shape:        Quant_Bench_Shape_Kind,
	format:       Quant_Bench_Format,
	// False when the device cannot run this format; `unavailable` then gives
	// the user-facing reason.
	available:    bool,
	// Accelerated path of this machine, or the generic/portable path.
	accelerated:  bool,
	path:         string,
	unavailable:  string,
	rows:         int,
	cols:         int,
	bpw:          f64,
	weight_bytes: u64,
	gemv_us:      f64,
	gemv_gb_s:    f64,
	gemv_mwps:    f64,
	gemm_m:       int,
	gemm_ms:      f64,
	gemm_flops:   f64,
}

// ---------------------------------------------------------------------------
// Deterministic synthetic weights (no GGUF file, no disk)
// ---------------------------------------------------------------------------

// quant_bench_fill_weights builds a `rows x cols` row-major weight payload for
// `dtype` with fixed pseudo-random block patterns. The values are only meant to
// exercise the decode paths of the kernels, so the scale fields stay small and
// every byte pattern is a pure function of the block index.
quant_bench_fill_weights :: proc(dtype: tensor.DType, rows, cols: int, allocator := context.allocator) -> []u8 {
	if tensor.dtype_is_fitq(dtype) {
		return quant_bench_fill_fitq_weights(dtype, rows, cols, allocator)
	}
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	data := make([]u8, rows*row_bytes, allocator)
	#partial switch dtype {
	case .Q4_K:
		blocks := slice.reinterpret([]quant.Block_Q4_K, data)
		for &block, i in blocks {
			block.d = quant.f32_to_f16(0.05)
			block.dmin = quant.f32_to_f16(0.01)
			for j in 0 ..< quant.K_SCALE_SIZE {
				block.scales[j] = u8((i*37 + j*13)%256)
			}
			for j in 0 ..< quant.QK_K/2 {
				block.qs[j] = u8((i*53 + j*29)%256)
			}
		}
	case .Q5_K:
		blocks := slice.reinterpret([]quant.Block_Q5_K, data)
		for &block, i in blocks {
			block.d = quant.f32_to_f16(0.04)
			block.dmin = quant.f32_to_f16(0.008)
			for j in 0 ..< quant.K_SCALE_SIZE {
				block.scales[j] = u8((i*41 + j*19)%256)
			}
			for j in 0 ..< quant.QK_K/8 {
				block.qh[j] = u8((i*61 + j*7)%256)
			}
			for j in 0 ..< quant.QK_K/2 {
				block.qs[j] = u8((i*59 + j*23)%256)
			}
		}
	case .Q6_K:
		blocks := slice.reinterpret([]quant.Block_Q6_K, data)
		for &block, i in blocks {
			block.d = quant.f32_to_f16(0.03)
			for j in 0 ..< quant.QK_K/2 {
				block.ql[j] = u8((i*67 + j*31)%256)
			}
			for j in 0 ..< quant.QK_K/4 {
				block.qh[j] = u8((i*71 + j*37)%256)
			}
			for j in 0 ..< quant.QK_K/16 {
				block.scales[j] = i8(i32((i*7 + j*11)%41) - 20)
			}
		}
	case .IQ4_XS:
		blocks := slice.reinterpret([]quant.Block_IQ4_XS, data)
		for &block, i in blocks {
			block.d = quant.f32_to_f16(0.0009765625)
			for sub_block in 0 ..< 8 {
				scale := u8(33 + (sub_block + i)%8)
				block.scales_l[sub_block/2] |= (scale & 0x0f) << u8((sub_block & 1)*4)
				block.scales_h |= u16((scale >> 4) & 0x03) << u16(sub_block*2)
			}
			for &value, j in block.qs {
				low := u8(8 + (j + i)%8)
				high := u8(8 + (j*3 + i)%8)
				value = low | (high << 4)
			}
		}
	case .Q8_0:
		blocks := slice.reinterpret([]quant.Block_Q8_0, data)
		for &block, i in blocks {
			block.d = quant.f32_to_f16(0.02)
			for j in 0 ..< quant.QK8_0 {
				block.qs[j] = i8(i32((i*31 + j*17)%255) - 127)
			}
		}
	case .BF16:
		values := slice.reinterpret([]u16, data)
		for &value, i in values {
			value = quant.f32_to_bf16(0.05 + f32(i%13)*0.001953125)
		}
	case .F32:
		values := slice.reinterpret([]f32, data)
		for &value, i in values {
			value = 0.05 + f32(i%13)*0.001953125
		}
	case .F16:
		for &value, i in slice.reinterpret([]u16, data) {
			value = quant.f32_to_f16(0.05 + f32(i%13)*0.001953125)
		}
	case .F8_E4M3:
		for &value, i in data {
			value = u8(24 + i%40)
		}
	case .I32, .U32:
		panic("bench --quants: no weight builder for this dtype")
	case:
		stride := tensor.dtype_block_bytes(dtype)
		state := u32(0x713ba049)
		for offset := 0; offset < len(data); offset += stride {
			block := data[offset:offset+stride]
			for &value in block {
				state = state*1664525 + 1013904223
				value = u8(state >> 24)
			}
			scale := f32(1 + block[0]%7)/1024
			bits := quant.f32_to_f16(scale)
			#partial switch dtype {
			case .MXFP4:
				block[0] = 121 + block[0]%6
			case .NVFP4:
				for &value in block[:4] {
					value = 24 + value%32
				}
			case .Q8_K:
				weight := &slice.reinterpret([]quant.Block_Q8_K, block)[0]
				weight.d = scale
				weight.bsums = {}
				for value, index in weight.qs {
					weight.bsums[index/16] += i16(value)
				}
			case .IQ1_M:
				for part in 0..<4 {
					index := 49 + 2*part
					block[index] = (block[index] & 15) | u8(bits >> u32(4*part)) << 4
				}
			case .Q2_K:
				header := slice.reinterpret([]u16, block[stride-4:])
				header[0] = bits
				header[1] = quant.f32_to_f16(scale*2)
			case .Q3_K, .TQ1_0, .TQ2_0, .PTQ1_0:
				slice.reinterpret([]u16, block[stride-2:])[0] = bits
			case .PTQ1_S:
				slice.reinterpret([]u16, block[26:28])[0] = bits
			case .Q4_1, .Q5_1:
				header := slice.reinterpret([]u16, block[:4])
				header[0] = bits
				header[1] = quant.f32_to_f16(scale*2)
			case .Q8_1:
				sum := 0
				for value in block[4:] {
					sum += int(i8(value))
				}
				header := slice.reinterpret([]u16, block[:4])
				header[0] = bits
				header[1] = quant.f32_to_f16(scale*f32(sum))
			case:
				slice.reinterpret([]u16, block[:2])[0] = bits
			}
		}
	}
	return data
}

// quant_bench_fill_fitq_weights builds a valid packed FITQ 2.0 tile stream with
// fixed pseudo-random words and row scales. The values only exercise decode.
quant_bench_fill_fitq_weights :: proc(
	dtype: tensor.DType,
	rows, cols: int,
	allocator := context.allocator,
) -> []u8 {
	code, is_fitq := tensor.dtype_fitq_code(dtype)
	ensure(is_fitq, "FITQ weight builder needs a FITQ dtype")
	spec := quant.FITQ_SPECS[code]
	n_tiles := rows/quant.FITQ_TILE_SIDE
	k_tiles := cols/quant.FITQ_TILE_SIDE
	words := k_tiles*n_tiles*spec.words_per_tile
	s_row := rows
	total := words*size_of(u32) + s_row*size_of(f32)
	data := make([]u8, total, allocator)
	streams := slice.reinterpret([]u32, data[:words*size_of(u32)])
	state := u32(0x9E3779B9)
	for &word in streams {
		state = state*1664525 + 1013904223
		word = state
	}
	scales := slice.reinterpret([]f32, data[words*size_of(u32):])
	for &scale, row in scales {
		scale = 0.05 + f32(row%17)*0.01
	}
	return data
}

// quant_bench_fill_activations fills an activation buffer deterministically.
quant_bench_fill_activations :: proc(x: []f32) {
	for &value, i in x {
		value = 0.2 + f32(i%11)*0.00390625
	}
}

// ---------------------------------------------------------------------------
// Dispatch plans (mirrors of the shader geometry)
// ---------------------------------------------------------------------------

// quant_bench_gemv_dispatch_plan mirrors the GEMV planner in src/vk: pick how
// many lanes of one Wave64 workgroup share a weight row (the most lanes that
// keep the idle-lane fraction at or below 1/8) and how many workgroups cover
// `n` rows. The F32 GEMV shader assigns one or four rows per workgroup and
// ignores the lane plan.
quant_bench_gemv_dispatch_plan :: proc(n, k: int, format: Quant_Bench_Format) -> (groups: u32, lanes_log2: u32) {
	params, plan, ok := vk.gemv_plan_for_dtype(format, n, k, 0)
	if !ok {
		return 0, 0
	}
	return plan.groups[0], params.lanes_per_row_log2
}

// ---------------------------------------------------------------------------
// Recommendation
// ---------------------------------------------------------------------------

// Quant_Bench_Flag marks a format that decodes materially slower per weight
// than `better`, a smaller (or equal-bitwidth) format, on the measured device.
Quant_Bench_Flag :: struct {
	format: Quant_Bench_Format,
	better: Quant_Bench_Format,
	// decoded weights per second of `format` as a fraction of `better`'s.
	ratio: f64,
}

// Quant_Bench_Recommendation is the outcome of ranking the measured rows.
// Every string points at static data, so the value needs no cleanup.
Quant_Bench_Recommendation :: struct {
	dense:      Quant_Bench_Format,
	moe:        Quant_Bench_Format,
	norms:      Quant_Bench_Format,
	lm_head:    Quant_Bench_Format,
	flags:      [QUANT_BENCH_MAX_FLAGS]Quant_Bench_Flag,
	flag_count: int,
	notes:      [QUANT_BENCH_MAX_NOTES]string,
	note_count: int,
}

// quant_bench_recommend ranks measured rows into the standard ternshift quants
// recipe: a dense-trunk format that balances GEMM prefill throughput and GEMV
// decode efficiency, the best decode-per-bit format for the MoE routed experts,
// the smallest high-bandwidth format for hyper-connections and norms, and the
// best accuracy/speed trade for the LM head. It also flags any format that is
// materially slower per weight than a smaller format on the same device.
//
// Pure: reads `results` only and allocates nothing.
quant_bench_recommend :: proc(results: []Quant_Bench_Row) -> (rec: Quant_Bench_Recommendation) {
	rec = {dense = .Q4_K, moe = .Q4_K, norms = .Q4_K, lm_head = .Q4_K}
	if len(results) == 0 {
		rec.notes[rec.note_count] = "no measurements; defaults apply"
		rec.note_count += 1
		return
	}

	// Prefer GPU rows when the device produced any; CPU-only runs rank on CPU rows.
	use_gpu := false
	for r in results {
		if r.device == .Gpu && r.gemv_us > 0 {
			use_gpu = true
			break
		}
	}

	// Dense trunk: decode efficiency per weight, scaled by prefill throughput
	// when a GEMM was measured for the format.
	best_score: f64
	for &r in results {
		if r.shape != .Dense || !quant_bench_rec_usable(r, use_gpu) {
			continue
		}
		score := r.gemv_mwps
		if r.gemm_m > 0 && r.gemm_ms > 0 {
			score *= r.gemm_flops/1e12
		}
		if score > best_score {
			best_score = score
			rec.dense = r.format
		}
	}
	if best_score == 0 {
		rec.notes[rec.note_count] = "no usable dense measurements; defaults apply"
		rec.note_count += 1
	}

	// MoE routed experts: highest decoded weights per stored bit; expert-shaped
	// rows win over dense ones when the device produced both.
	rec.moe = rec.dense
	have_expert := false
	for r in results {
		if r.shape == .Expert && quant_bench_rec_usable(r, use_gpu) {
			have_expert = true
			break
		}
	}
	best_ratio: f64
	for &r in results {
		if r.shape != (have_expert ? .Expert : .Dense) || !quant_bench_rec_usable(r, use_gpu) {
			continue
		}
		if r.bpw <= 0 {
			continue
		}
		ratio := r.gemv_mwps/r.bpw
		if ratio > best_ratio {
			best_ratio = ratio
			rec.moe = r.format
		}
	}

	// Hyper-connections / norms: the smallest of Q8_0/BF16/F32 that still keeps
	// at least 60% of the set's best decode rate - VRAM savings at bandwidth.
	rec.norms = rec.dense
	norm_best: f64
	for &r in results {
		if r.shape != .Dense || !quant_bench_rec_usable(r, use_gpu) {
			continue
		}
		if r.format != .Q8_0 && r.format != .BF16 && r.format != .F32 {
			continue
		}
		norm_best = max(norm_best, r.gemv_mwps)
	}
	if norm_best > 0 {
		norm_set := [3]Quant_Bench_Format{.Q8_0, .BF16, .F32}
		for format in norm_set {
			picked := false
			if row, found := quant_bench_rec_find(results, use_gpu, format, .Dense); found {
				if row.gemv_mwps >= 0.6*norm_best {
					rec.norms = format
					picked = true
				}
			}
			if picked {
				break
			}
		}
	}

	// LM head: Q6_K unless Q8_0 decodes so much faster that the accuracy is not
	// worth the VRAM cost.
	rec.lm_head = rec.dense
	q6_row, q6_found := quant_bench_rec_find(results, use_gpu, .Q6_K, .Dense)
	q8_row, q8_found := quant_bench_rec_find(results, use_gpu, .Q8_0, .Dense)
	if q6_found {
		rec.lm_head = .Q6_K
		if q8_found && q6_row.gemv_mwps < 0.75*q8_row.gemv_mwps {
			rec.lm_head = .Q8_0
		}
	} else if q8_found {
		rec.lm_head = .Q8_0
	}

	// Flags: any format a smaller one beats by more than 15% per weight.
	for &r in results {
		if rec.flag_count >= QUANT_BENCH_MAX_FLAGS {
			break
		}
		if r.shape != .Dense || !quant_bench_rec_usable(r, use_gpu) {
			continue
		}
		better: Quant_Bench_Row
		found := false
		for &o in results {
			if o.shape != .Dense || !quant_bench_rec_usable(o, use_gpu) {
				continue
			}
			if o.format == r.format {
				continue
			}
			if o.bpw > r.bpw - 0.25 {
				continue
			}
			if r.gemv_mwps >= 0.85*o.gemv_mwps {
				continue
			}
			if !found || o.gemv_mwps > better.gemv_mwps {
				better = o
				found = true
			}
		}
		if found {
			rec.flags[rec.flag_count] = Quant_Bench_Flag{
				format = r.format,
				better = better.format,
				ratio  = r.gemv_mwps/better.gemv_mwps,
			}
			rec.flag_count += 1
		}
	}

	return
}

// quant_bench_rec_usable reports whether `r` belongs to the preferred device
// set and carries a real GEMV measurement.
@(private)
quant_bench_rec_usable :: proc(r: Quant_Bench_Row, use_gpu: bool) -> bool {
	if r.gemv_us <= 0 {
		return false
	}
	return (r.device == .Gpu) == use_gpu
}

// quant_bench_rec_find looks up a measured row for `format`/`shape` in the
// preferred device set.
@(private)
quant_bench_rec_find :: proc(
	results: []Quant_Bench_Row,
	use_gpu: bool,
	format: Quant_Bench_Format,
	shape: Quant_Bench_Shape_Kind,
) -> (row: Quant_Bench_Row, ok: bool) {
	for r in results {
		if r.format != format || r.shape != shape {
			continue
		}
		if r.gemv_us <= 0 || (r.device == .Gpu) != use_gpu {
			continue
		}
		return r, true
	}
	return row, false
}

// quant_bench_find_row returns the first measured row of a format and shape,
// whatever device it ran on. Table and JSON printers use it for detail lines.
quant_bench_find_row :: proc(
	rows: []Quant_Bench_Row,
	format: Quant_Bench_Format,
	shape: Quant_Bench_Shape_Kind,
) -> (row: Quant_Bench_Row, ok: bool) {
	for r in rows {
		if r.format == format && r.shape == shape && r.available && r.gemv_us > 0 {
			return r, true
		}
	}
	return row, false
}

// quant_bench_rec_flagged reports whether the recommendation flags a format.
quant_bench_rec_flagged :: proc(rec: Quant_Bench_Recommendation, format: Quant_Bench_Format) -> bool {
	for i in 0 ..< rec.flag_count {
		if rec.flags[i].format == format {
			return true
		}
	}
	return false
}

// quant_bench_rows_measured reports whether any row carries a GEMV timing.
quant_bench_rows_measured :: proc(rows: []Quant_Bench_Row) -> bool {
	for r in rows {
		if r.gemv_us > 0 {
			return true
		}
	}
	return false
}

// ---------------------------------------------------------------------------
// Hardware summary
// ---------------------------------------------------------------------------

// Quant_Bench_Gpu_Info is what the GPU runner reports for the hardware header.
// The name is copied out because the Vulkan context dies with the runner.
Quant_Bench_Gpu_Info :: struct {
	name:          [256]u8,
	name_len:      int,
	subgroup_size: u32,
	vram_total:    u64,
	vram_free:     u64,
}

// Quant_Bench_Hw_Info is the host half of the hardware summary.
Quant_Bench_Hw_Info :: struct {
	cpu_model:         [96]u8,
	cpu_model_len:     int,
	cpu_isa:           string,
	cpu_cores:         int,
	threads:           int,
	ram_total_mib:     u64,
	ram_available_mib: u64,
}

// quant_bench_hw_info gathers the host summary from /proc and the runtime.
quant_bench_hw_info :: proc(threads: int) -> (info: Quant_Bench_Hw_Info) {
	info.threads = threads
	info.cpu_cores = os.get_processor_core_count()
	info.cpu_isa = quant_bench_cpu_isa()
	info.cpu_model_len = quant_bench_read_cpu_model(info.cpu_model[:])
	if total, available, ok := quant_bench_meminfo_mib(); ok {
		info.ram_total_mib = total
		info.ram_available_mib = available
	}
	return
}

// quant_bench_read_cpu_model copies the first "model name" of /proc/cpuinfo
// into `buffer` and returns how many bytes were written.
@(private)
quant_bench_read_cpu_model :: proc(buffer: []u8) -> int {
	data, read_err := os.read_entire_file("/proc/cpuinfo", context.allocator)
	if read_err != nil {
		return 0
	}
	defer delete(data, context.allocator)

	text := string(data)
	label_index := strings.index(text, "model name")
	if label_index < 0 {
		return 0
	}
	rest := text[label_index:]
	colon := strings.index(rest, ":")
	if colon < 0 {
		return 0
	}
	value := rest[colon+1:]
	if end := strings.index(value, "\n"); end >= 0 {
		value = value[:end]
	}
	value = strings.trim_space(value)
	length := min(len(value), len(buffer))
	copy(buffer[:length], value)
	return length
}

// quant_bench_cpu_isa names the vector ISA the CPU kernels use, from the
// /proc/cpuinfo flags line.
@(private)
quant_bench_cpu_isa :: proc() -> string {
	data, read_err := os.read_entire_file("/proc/cpuinfo", context.allocator)
	if read_err != nil {
		return "unknown"
	}
	defer delete(data, context.allocator)

	text := string(data)
	flags_index := strings.index(text, "flags")
	if flags_index < 0 {
		return "unknown"
	}
	line := text[flags_index:]
	if end := strings.index(line, "\n"); end >= 0 {
		line = line[:end]
	}
	// A trailing sentinel space makes the last flag matchable too.
	flags := strings.concatenate({line, " "})
	defer delete(flags, context.allocator)

	avx2 := strings.contains(flags, " avx2 ")
	fma := strings.contains(flags, " fma ")
	f16c := strings.contains(flags, " f16c ")
	switch {
	case avx2 && fma && f16c:
		return "AVX2+FMA+F16C"
	case avx2 && fma:
		return "AVX2+FMA"
	case avx2 && f16c:
		return "AVX2+F16C"
	case avx2:
		return "AVX2"
	case fma && f16c:
		return "FMA+F16C"
	case fma:
		return "FMA"
	case f16c:
		return "F16C"
	}
	return "scalar"
}

// quant_bench_meminfo_mib reads MemTotal/MemAvailable from /proc/meminfo.
@(private)
quant_bench_meminfo_mib :: proc() -> (total, available: u64, ok: bool) {
	data, read_err := os.read_entire_file("/proc/meminfo", context.allocator)
	if read_err != nil {
		return 0, 0, false
	}
	defer delete(data, context.allocator)

	text := string(data)
	total = quant_bench_meminfo_kib(text, "MemTotal:")/1024
	available = quant_bench_meminfo_kib(text, "MemAvailable:")/1024
	return total, available, total > 0
}

// quant_bench_meminfo_kib extracts the integer that follows `label` on a
// /proc/meminfo line.
@(private)
quant_bench_meminfo_kib :: proc(text: string, label: string) -> u64 {
	index := strings.index(text, label)
	if index < 0 {
		return 0
	}
	rest := text[index+len(label):]
	first, last := -1, -1
	for byte, position in rest {
		digit := byte >= '0' && byte <= '9'
		if digit && first < 0 {
			first = position
		}
		if !digit && first >= 0 {
			last = position
			break
		}
	}
	if first < 0 {
		return 0
	}
	if last < 0 {
		last = len(rest)
	}
	value, ok := strconv.parse_u64(rest[first:last])
	if !ok {
		return 0
	}
	return value
}

// quant_bench_read_sysfs_u64 parses a one-integer sysfs counter.
@(private)
quant_bench_read_sysfs_u64 :: proc(path: string) -> (value: u64, ok: bool) {
	data, read_err := os.read_entire_file(path, context.allocator)
	if read_err != nil {
		return 0, false
	}
	defer delete(data, context.allocator)
	return strconv.parse_u64(strings.trim_space(string(data)))
}

// quant_bench_vram_sysfs reads the dedicated VRAM size from the first DRM card
// that exposes the amdgpu counters. The fallback for GPUs without the
// VK_EXT_memory_budget extension.
@(private)
quant_bench_vram_sysfs :: proc() -> (total, used: u64, ok: bool) {
	for card in 0 ..< 16 {
		total_path := fmt.tprintf("/sys/class/drm/card%d/device/mem_info_vram_total", card)
		used_path := fmt.tprintf("/sys/class/drm/card%d/device/mem_info_vram_used", card)
		if total_value, found := quant_bench_read_sysfs_u64(total_path); found {
			if used_value, found_used := quant_bench_read_sysfs_u64(used_path); found_used {
				return total_value, used_value, true
			}
		}
	}
	return 0, 0, false
}

// ---------------------------------------------------------------------------
// CPU benchmark
// ---------------------------------------------------------------------------

// quant_bench_cpu_run measures every format on the host with `cpu.mat_vec` /
// `cpu.mat_mul`, filling `rows` (one row per format and shape) and returning
// false only when the worker pool or the kernel workspace cannot start.
quant_bench_cpu_run :: proc(cfg: Quant_Bench_Config, rows: []Quant_Bench_Row) -> bool {
	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, cfg.threads); pool_err != .None {
		fmt.eprintfln("bench --quants: cannot start %d CPU threads: %v", cfg.threads, pool_err)
		return false
	}
	defer tensor.thread_pool_destroy(&pool)

	scratch: cpu.Scratch
	scratch_cols := max(cfg.cols, max(cfg.dense_rows, cfg.expert_rows))
	if scratch_err := cpu.scratch_init(&scratch, scratch_cols, QUANT_BENCH_GEMM_TOKENS_CPU); scratch_err != .None {
		fmt.eprintfln("bench --quants: cannot allocate the CPU kernel workspace: %v", scratch_err)
		return false
	}
	defer cpu.scratch_destroy(&scratch)

	x1 := make([]f32, cfg.cols)
	defer delete(x1)
	quant_bench_fill_activations(x1)
	xm := make([]f32, QUANT_BENCH_GEMM_TOKENS_CPU*cfg.cols)
	defer delete(xm)
	quant_bench_fill_activations(xm)
	fitq_signs := make([]u32, (cfg.cols + 31)/32)
	defer delete(fitq_signs)

	shape_rows := [QUANT_BENCH_SHAPE_COUNT]int{cfg.dense_rows, cfg.expert_rows}
	shape_kinds := [QUANT_BENCH_SHAPE_COUNT]Quant_Bench_Shape_Kind{.Dense, .Expert}

	for format, format_index in quant_bench_selected_formats(cfg) {
		for shape_index in 0 ..< QUANT_BENCH_SHAPE_COUNT {
			n := shape_rows[shape_index]
			row := &rows[format_index*QUANT_BENCH_SHAPE_COUNT + shape_index]
			row.device = .Cpu
			row.shape = shape_kinds[shape_index]
			row.format = format
			row.rows = n
			row.cols = cfg.cols
			row.bpw = quant_bench_format_bpw(format)
			if !quant_bench_cpu_supports(format, cfg.cols) {
				row.unavailable = "the CPU kernels do not support this format"
				continue
			}
			weights := quant_bench_fill_weights(format, n, cfg.cols)
			defer delete(weights)

			fitq_mat: quant.Fitq_Matrix
			fitq_ptr: ^quant.Fitq_Matrix
			if tensor.dtype_is_fitq(format) {
				if !quant_bench_cpu_fitq_matrix(format, weights, n, cfg.cols, fitq_signs, &fitq_mat) {
					row.unavailable = "the CPU FITQ weight layout is invalid"
					continue
				}
				fitq_ptr = &fitq_mat
			}
			weight := quant_bench_cpu_weight(format, weights, n, cfg.cols, fitq_ptr)
			accelerated, _ := cpu.weight_dtype_path(format)
			row.available = true
			row.accelerated = accelerated
			row.path = "AVX2" if accelerated else "generic"
			row.weight_bytes = u64(len(weights))

			us := quant_bench_cpu_gemv_us(weight, x1, &scratch, &pool, cfg.iters)
			row.gemv_us = us
			row.gemv_gb_s = f64(len(weights))/us/1000
			row.gemv_mwps = f64(n*cfg.cols)/us

			ms := quant_bench_cpu_gemm_ms(weight, xm, QUANT_BENCH_GEMM_TOKENS_CPU, &scratch, &pool, cfg.iters)
			row.gemm_m = QUANT_BENCH_GEMM_TOKENS_CPU
			row.gemm_ms = ms
			row.gemm_flops = 2*f64(n*cfg.cols*QUANT_BENCH_GEMM_TOKENS_CPU)*1000/ms
		}
	}
	return true
}

// quant_bench_cpu_supports reports whether the shared CPU dispatch accepts
// `format` at `cols` columns.
quant_bench_cpu_supports :: proc(format: Quant_Bench_Format, cols: int) -> bool {
	if !cpu.weight_dtype_supported(format) {
		return false
	}
	return cols % tensor.dtype_block_elements(format) == 0
}

// quant_bench_cpu_weight builds the shared CPU weight view. A FITQ matrix
// carries its packed tile stream and row scales through the `fitq` pointer.
quant_bench_cpu_weight :: proc(
	format: Quant_Bench_Format,
	data: []u8,
	rows, cols: int,
	fitq: ^quant.Fitq_Matrix = nil,
) -> cpu.Mat_Weight {
	return cpu.Mat_Weight{data = data, dtype = format, rows = rows, cols = cols, fitq = fitq}
}

// quant_bench_cpu_fitq_matrix views `quant_bench_fill_fitq_weights` output as a
// shared FITQ matrix with the default A8 block size and no rotations.
quant_bench_cpu_fitq_matrix :: proc(
	format: Quant_Bench_Format,
	data: []u8,
	rows, cols: int,
	signs: []u32,
	fitq_mat: ^quant.Fitq_Matrix,
) -> bool {
	code, is_fitq := tensor.dtype_fitq_code(format)
	if !is_fitq {
		return false
	}
	spec := quant.FITQ_SPECS[code]
	n_tiles := rows/quant.FITQ_TILE_SIDE
	k_tiles := cols/quant.FITQ_TILE_SIDE
	words := k_tiles*n_tiles*spec.words_per_tile
	if len(data) != words*size_of(u32) + rows*size_of(f32) {
		return false
	}
	fitq_mat^ = quant.Fitq_Matrix {
		code          = code,
		n             = rows,
		k             = cols,
		unit          = spec.default_unit,
		rot_in        = 128,
		rot_out       = 1,
		a8_block_size = quant.FITQ_A8_DEFAULT_BLOCK_SIZE,
		streams       = slice.reinterpret([]u32, data[:words*size_of(u32)]),
		s_row         = slice.reinterpret([]f32, data[words*size_of(u32):]),
		sign_in       = signs[:cols/32],
	}
	return quant.fitq_valid_matrix(fitq_mat)
}

// quant_bench_cpu_gemv_us times `iters` M=1 `cpu.mat_vec` calls and returns the
// microseconds one call takes.
@(private)
quant_bench_cpu_gemv_us :: proc(
	weight: cpu.Mat_Weight,
	x: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	iters: int,
) -> f64 {
	dst := make([]f32, weight.rows)
	defer delete(dst)
	for _ in 0 ..< 2 {
		cpu.mat_vec(dst, weight, x, scratch, pool)
	}
	started := time.tick_now()
	for _ in 0 ..< iters {
		cpu.mat_vec(dst, weight, x, scratch, pool)
	}
	seconds := time.duration_seconds(time.tick_since(started))
	return seconds/f64(iters)*1e6
}

// quant_bench_cpu_gemm_ms times `iters` batched `cpu.mat_mul` calls of `tokens`
// activation rows and returns the milliseconds one call takes.
@(private)
quant_bench_cpu_gemm_ms :: proc(
	weight: cpu.Mat_Weight,
	x: []f32,
	tokens: int,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	iters: int,
) -> f64 {
	dst := make([]f32, tokens*weight.rows)
	defer delete(dst)
	cpu.mat_mul(dst, weight, x, tokens, scratch, pool)
	started := time.tick_now()
	for _ in 0 ..< iters {
		cpu.mat_mul(dst, weight, x, tokens, scratch, pool)
	}
	seconds := time.duration_seconds(time.tick_since(started))
	return seconds/f64(iters)*1000
}

// ---------------------------------------------------------------------------
// GPU benchmark
// ---------------------------------------------------------------------------

// quant_bench_gpu_run measures every format on the Vulkan device through the
// Wave64 GEMV/GEMM shaders with GPU timestamps, filling `rows` (one row per
// format and shape) and reporting the device summary in `info`. Returns false
// when Vulkan is unavailable, the device is not Wave64, or a shader or buffer
// cannot be created; the Vulkan context never outlives this procedure.
quant_bench_gpu_run :: proc(cfg: Quant_Bench_Config, rows: []Quant_Bench_Row, info: ^Quant_Bench_Gpu_Info) -> bool {
	ctx: vk.Compute_Context
	if init_err := vk.vk_init(&ctx); init_err != .None {
		fmt.eprintfln("bench --quants: Vulkan unavailable: %s", vk.vk_error_string(init_err))
		return false
	}
	defer vk.vk_destroy(&ctx)

	if issue := vk.inference_device_issue(&ctx.caps); issue != "" {
		fmt.eprintfln("bench --quants: %s: %s", vk.device_name(&ctx), issue)
		return false
	}
	if !ctx.caps.timestamp_supported {
		fmt.eprintfln("bench --quants: the compute queue does not support timestamps")
		return false
	}

	// Device summary for the hardware header; the name must be copied before
	// the context is destroyed.
	name := vk.device_name(&ctx)
	info.name_len = min(len(name), len(info.name))
	copy(info.name[:info.name_len], name)
	info.subgroup_size = ctx.caps.subgroup_size
	budget := vk.query_memory_budget(&ctx)
	info.vram_total = budget.device_local_size_bytes
	if budget.device_local_budget_bytes > budget.device_local_usage_bytes {
		info.vram_free = budget.device_local_budget_bytes - budget.device_local_usage_bytes
	}
	if info.vram_total == 0 {
		if sysfs_total, sysfs_used, sysfs_ok := quant_bench_vram_sysfs(); sysfs_ok {
			info.vram_total = sysfs_total
			info.vram_free = sysfs_total - min(sysfs_total, sysfs_used)
		}
	}

	x1 := make([]f32, cfg.cols)
	defer delete(x1)
	quant_bench_fill_activations(x1)
	xm := make([]f32, QUANT_BENCH_GEMM_TOKENS_GPU*cfg.cols)
	defer delete(xm)
	quant_bench_fill_activations(xm)

	x1_buffer, x1_err := vk.create_buffer(&ctx, u64(len(x1)*size_of(f32)), .Host_Visible)
	if x1_err != .None {
		fmt.eprintfln("bench --quants: cannot allocate the GEMV activation buffer: %s", vk.vk_error_string(x1_err))
		return false
	}
	defer vk.destroy_buffer(&ctx, &x1_buffer)
	if x1_upload := vk.upload_bytes(&ctx, &x1_buffer, slice.to_bytes(x1)); x1_upload != .None {
		fmt.eprintfln("bench --quants: cannot upload the GEMV activations: %s", vk.vk_error_string(x1_upload))
		return false
	}

	xm_buffer, xm_err := vk.create_buffer(&ctx, u64(len(xm)*size_of(f32)), .Host_Visible)
	if xm_err != .None {
		fmt.eprintfln("bench --quants: cannot allocate the GEMM activation buffer: %s", vk.vk_error_string(xm_err))
		return false
	}
	defer vk.destroy_buffer(&ctx, &xm_buffer)
	if xm_upload := vk.upload_bytes(&ctx, &xm_buffer, slice.to_bytes(xm)); xm_upload != .None {
		fmt.eprintfln("bench --quants: cannot upload the GEMM activations: %s", vk.vk_error_string(xm_upload))
		return false
	}

	shape_rows := [QUANT_BENCH_SHAPE_COUNT]int{cfg.dense_rows, cfg.expert_rows}
	shape_kinds := [QUANT_BENCH_SHAPE_COUNT]Quant_Bench_Shape_Kind{.Dense, .Expert}

	for format, format_index in quant_bench_selected_formats(cfg) {
		for shape_index in 0 ..< QUANT_BENCH_SHAPE_COUNT {
			row := &rows[format_index*QUANT_BENCH_SHAPE_COUNT + shape_index]
			row.device = .Gpu
			row.shape = shape_kinds[shape_index]
			row.format = format
			row.rows = shape_rows[shape_index]
			row.cols = cfg.cols
			row.bpw = quant_bench_format_bpw(format)
		}
		if tensor.dtype_is_fitq(format) {
			quant_bench_gpu_run_fitq(&ctx, cfg, rows, format, format_index)
			continue
		}
		if !quant_bench_gpu_format_usable(&ctx, format, cfg.cols, rows, format_index) {
			continue
		}

		gemv_name := vk.gemv_shader_name(format)
		gemv_shader, gemv_load_err := vk.load_shader(gemv_name, ctx = &ctx)
		if gemv_load_err != .None {
			quant_bench_gpu_mark_unavailable(
				rows,
				format_index,
				fmt.tprintf("cannot load %s: %s", gemv_name, vk.vk_error_string(gemv_load_err)),
			)
			continue
		}
		defer vk.destroy_shader(&gemv_shader)
		gemv_pipeline, gemv_pipeline_err := vk.create_compute_pipeline(&ctx, gemv_shader, 3, size_of(vk.Gemv_Dispatch_Params))
		if gemv_pipeline_err != .None {
			quant_bench_gpu_mark_unavailable(
				rows,
				format_index,
				fmt.tprintf(
					"cannot build the %s GEMV pipeline: %s",
					quant_bench_format_name(format),
					vk.vk_error_string(gemv_pipeline_err),
				),
			)
			continue
		}
		defer vk.destroy_compute_pipeline(&ctx, &gemv_pipeline)
		gemv_set, gemv_set_err := vk.allocate_descriptor_set(&ctx, &gemv_pipeline)
		if gemv_set_err != .None {
			quant_bench_gpu_mark_unavailable(
				rows,
				format_index,
				fmt.tprintf(
					"cannot allocate the %s GEMV descriptor set: %s",
					quant_bench_format_name(format),
					vk.vk_error_string(gemv_set_err),
				),
			)
			continue
		}

		gemm_name := vk.gemm_shader_name(format)
		gemm_shader: vk.Shader_Bytecode
		gemm_pipeline: vk.Compute_Pipeline
		gemm_set: vulkan.DescriptorSet
		gemm_ready := false
		gemm_err: vk.Vk_Error
		gemm_shader, gemm_err = vk.load_shader(gemm_name, ctx = &ctx)
		if gemm_err == .None {
			gemm_pipeline, gemm_err = vk.create_compute_pipeline(&ctx, gemm_shader, 3, size_of(vk.Gemm_Params))
			if gemm_err != .None {
				vk.destroy_shader(&gemm_shader)
			}
		}
		if gemm_err == .None {
			gemm_set, gemm_err = vk.allocate_descriptor_set(&ctx, &gemm_pipeline)
		}
		if gemm_err == .None {
			gemm_ready = true
		} else if gemm_pipeline.pipeline != 0 {
			vk.destroy_compute_pipeline(&ctx, &gemm_pipeline)
			vk.destroy_shader(&gemm_shader)
		}
		defer if gemm_ready {
			vk.destroy_shader(&gemm_shader)
			vk.destroy_compute_pipeline(&ctx, &gemm_pipeline)
		}

		accelerated := !gemv_shader.portable
		gemv_path := "generic (portable subgroup)" if gemv_shader.portable else "Vulkan GEMV"
		gemm_path := gemv_path
		if gemm_ready {
			if gemm_shader.portable {
				accelerated = false
				gemm_path = "generic (portable subgroup)"
			} else {
				gemm_path = "Vulkan GEMM"
			}
		}

		for shape_index in 0 ..< QUANT_BENCH_SHAPE_COUNT {
			n := shape_rows[shape_index]

			weights := quant_bench_fill_weights(format, n, cfg.cols)
			weight_bytes := len(weights)
			if format == .Q8_0 {
				repacked, ok := quant.repack_q8_0_for_gpu(weights)
				delete(weights)
				if !ok {
					quant_bench_gpu_mark_unavailable(rows, format_index, "cannot repack Q8_0 weights for Vulkan")
					weights = nil
					break
				}
				weights = repacked
			}
			// The zeroed tail covers the shaders' speculative reads past the
			// last weight bytes of the last row.
			padded := make([]u8, len(weights) + QUANT_BENCH_WEIGHT_TAIL)
			copy(padded, weights)
			delete(weights)

			weight_buffer, weight_err := vk.create_buffer(&ctx, u64(len(padded)), .Device_Local)
			if weight_err != .None {
				quant_bench_gpu_mark_unavailable(
					rows,
					format_index,
					fmt.tprintf(
						"cannot allocate the %s weight buffer: %s",
						quant_bench_format_name(format),
						vk.vk_error_string(weight_err),
					),
				)
				delete(padded)
				break
			}
			if upload_err := vk.upload_bytes(&ctx, &weight_buffer, padded); upload_err != .None {
				quant_bench_gpu_mark_unavailable(
					rows,
					format_index,
					fmt.tprintf(
						"cannot upload the %s weights: %s",
						quant_bench_format_name(format),
						vk.vk_error_string(upload_err),
					),
				)
				vk.destroy_buffer(&ctx, &weight_buffer)
				delete(padded)
				break
			}
			delete(padded)
			defer vk.destroy_buffer(&ctx, &weight_buffer)

			row := &rows[format_index*QUANT_BENCH_SHAPE_COUNT + shape_index]
			row.available = true
			row.accelerated = accelerated
			row.path = gemv_path
			row.weight_bytes = u64(weight_bytes)

			if us, ok := quant_bench_gpu_bench_gemv(
				&ctx,
				&gemv_pipeline,
				gemv_set,
				&weight_buffer,
				&x1_buffer,
				n,
				cfg.cols,
				format,
				cfg.iters,
			); ok {
				row.gemv_us = us
				row.gemv_gb_s = f64(weight_bytes)/us/1000
				row.gemv_mwps = f64(n*cfg.cols)/us
			} else {
				row.unavailable = "the GEMV dispatch did not complete"
			}

			if gemm_ready {
				if ms, ok := quant_bench_gpu_bench_gemm(
					&ctx,
					&gemm_pipeline,
					gemm_set,
					&weight_buffer,
					&xm_buffer,
					n,
					cfg.cols,
					QUANT_BENCH_GEMM_TOKENS_GPU,
					cfg.iters,
				); ok {
					row.gemm_m = QUANT_BENCH_GEMM_TOKENS_GPU
					row.gemm_ms = ms
					row.gemm_flops = 2*f64(n*cfg.cols*QUANT_BENCH_GEMM_TOKENS_GPU)*1000/ms
				}
				if gemm_shader.portable {
					row.path = fmt.tprintf("%s + %s", gemv_path, gemm_path)
				}
			}
		}
	}
	return true
}

// quant_bench_gpu_mark_unavailable records why the device cannot run `format`.
quant_bench_gpu_mark_unavailable :: proc(
	rows: []Quant_Bench_Row,
	format_index: int,
	reason: string,
) {
	for shape_index in 0 ..< QUANT_BENCH_SHAPE_COUNT {
		row := &rows[format_index*QUANT_BENCH_SHAPE_COUNT + shape_index]
		row.available = false
		row.unavailable = reason
		row.gemv_us = 0
		row.gemv_gb_s = 0
		row.gemv_mwps = 0
		row.gemm_m = 0
		row.gemm_ms = 0
		row.gemm_flops = 0
	}
}

// quant_bench_gpu_format_usable checks the dense shader geometry for `format`
// before it builds pipelines.
quant_bench_gpu_format_usable :: proc(
	ctx: ^vk.Compute_Context,
	format: Quant_Bench_Format,
	cols: int,
	rows: []Quant_Bench_Row,
	format_index: int,
) -> bool {
	params, plan, ok := vk.gemv_plan_for_dtype(
		format,
		1,
		cols,
		0,
		ctx.caps.max_compute_workgroup_count,
		subgroup_size = ctx.caps.subgroup_size,
	)
	_ = params
	if !ok || plan.groups[0] == 0 {
		quant_bench_gpu_mark_unavailable(
			rows,
			format_index,
			"the format has no dense GEMV dispatch for this shape",
		)
		return false
	}
	return true
}

// quant_bench_gpu_run_fitq measures one FITQ 2.0 code on Vulkan through the
// shared FITQ GEMV and multi-column pipelines.
quant_bench_gpu_run_fitq :: proc(
	ctx: ^vk.Compute_Context,
	cfg: Quant_Bench_Config,
	rows: []Quant_Bench_Row,
	format: Quant_Bench_Format,
	format_index: int,
) {
	code, is_fitq := tensor.dtype_fitq_code(format)
	if !is_fitq {
		quant_bench_gpu_mark_unavailable(rows, format_index, "unknown FITQ 2.0 code")
		return
	}
	spec := quant.FITQ_SPECS[code]
	shape_rows := [QUANT_BENCH_SHAPE_COUNT]int{cfg.dense_rows, cfg.expert_rows}

	rt: vk.Fitq_Runtime
	vk.fitq_runtime_init(&rt, ctx)
	defer vk.fitq_runtime_destroy(&rt, ctx)

	gemm_pipeline, gemm_err := vk.create_fitq_multi_pipeline(ctx, code)
	if gemm_err != .None {
		quant_bench_gpu_mark_unavailable(
			rows,
			format_index,
			fmt.tprintf("cannot build the %s GEMM pipeline: %s", spec.name, vk.vk_error_string(gemm_err)),
		)
		return
	}
	defer vk.destroy_compute_pipeline(ctx, &gemm_pipeline)

	block_size := quant.fitq_a8_effective_block_size(cfg.cols, quant.FITQ_A8_DEFAULT_BLOCK_SIZE)
	n_blocks := cfg.cols/block_size
	a_q := make([]i8, cfg.cols)
	defer delete(a_q)
	a_scales := make([]f32, n_blocks)
	defer delete(a_scales)
	a_sums := make([]i32, n_blocks)
	defer delete(a_sums)
	quant_bench_fill_activations_quantized(a_q, a_scales, a_sums, block_size)

	a_q_buffer, a_q_err := vk.create_buffer(ctx, u64(len(a_q)), .Host_Visible)
	if a_q_err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot allocate the FITQ activation buffer")
		return
	}
	defer vk.destroy_buffer(ctx, &a_q_buffer)
	if err := vk.upload_bytes(ctx, &a_q_buffer, slice.to_bytes(a_q)); err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot upload the FITQ activations")
		return
	}
	a_scales_buffer, a_scales_err := vk.create_buffer(ctx, u64(len(a_scales)*size_of(f32)), .Host_Visible)
	if a_scales_err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot allocate the FITQ scale buffer")
		return
	}
	defer vk.destroy_buffer(ctx, &a_scales_buffer)
	if err := vk.upload_bytes(ctx, &a_scales_buffer, slice.to_bytes(a_scales)); err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot upload the FITQ scales")
		return
	}
	a_sums_buffer, a_sums_err := vk.create_buffer(ctx, u64(len(a_sums)*size_of(i32)), .Host_Visible)
	if a_sums_err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot allocate the FITQ sum buffer")
		return
	}
	defer vk.destroy_buffer(ctx, &a_sums_buffer)
	if err := vk.upload_bytes(ctx, &a_sums_buffer, slice.to_bytes(a_sums)); err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot upload the FITQ sums")
		return
	}

	a_q_multi := make([]i8, QUANT_BENCH_GEMM_TOKENS_GPU*cfg.cols)
	defer delete(a_q_multi)
	a_scales_multi := make([]f32, QUANT_BENCH_GEMM_TOKENS_GPU*n_blocks)
	defer delete(a_scales_multi)
	a_sums_multi := make([]i32, QUANT_BENCH_GEMM_TOKENS_GPU*n_blocks)
	defer delete(a_sums_multi)
	for token in 0 ..< QUANT_BENCH_GEMM_TOKENS_GPU {
		quant_bench_fill_activations_quantized(
			a_q_multi[token*cfg.cols:(token+1)*cfg.cols],
			a_scales_multi[token*n_blocks:(token+1)*n_blocks],
			a_sums_multi[token*n_blocks:(token+1)*n_blocks],
			block_size,
			salt = token,
		)
	}
	a_q_multi_buffer, a_q_multi_err := vk.create_buffer(ctx, u64(len(a_q_multi)), .Host_Visible)
	if a_q_multi_err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot allocate the FITQ multi-activation buffer")
		return
	}
	defer vk.destroy_buffer(ctx, &a_q_multi_buffer)
	if err := vk.upload_bytes(ctx, &a_q_multi_buffer, slice.to_bytes(a_q_multi)); err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot upload the FITQ multi-activations")
		return
	}
	a_scales_multi_buffer, a_scales_multi_err := vk.create_buffer(
		ctx,
		u64(len(a_scales_multi)*size_of(f32)),
		.Host_Visible,
	)
	if a_scales_multi_err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot allocate the FITQ multi-scale buffer")
		return
	}
	defer vk.destroy_buffer(ctx, &a_scales_multi_buffer)
	if err := vk.upload_bytes(ctx, &a_scales_multi_buffer, slice.to_bytes(a_scales_multi)); err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot upload the FITQ multi-scales")
		return
	}
	a_sums_multi_buffer, a_sums_multi_err := vk.create_buffer(
		ctx,
		u64(len(a_sums_multi)*size_of(i32)),
		.Host_Visible,
	)
	if a_sums_multi_err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot allocate the FITQ multi-sum buffer")
		return
	}
	defer vk.destroy_buffer(ctx, &a_sums_multi_buffer)
	if err := vk.upload_bytes(ctx, &a_sums_multi_buffer, slice.to_bytes(a_sums_multi)); err != .None {
		quant_bench_gpu_mark_unavailable(rows, format_index, "cannot upload the FITQ multi-sums")
		return
	}

	for shape_index in 0 ..< QUANT_BENCH_SHAPE_COUNT {
		n := shape_rows[shape_index]
		row := &rows[format_index*QUANT_BENCH_SHAPE_COUNT + shape_index]
		weights := quant_bench_fill_weights(format, n, cfg.cols)
		weight_bytes := len(weights)
		padded := make([]u8, len(weights) + QUANT_BENCH_WEIGHT_TAIL)
		copy(padded, weights)
		delete(weights)
		weight_buffer, weight_err := vk.create_buffer(ctx, u64(len(padded)), .Device_Local)
		if weight_err != .None {
			delete(padded)
			quant_bench_gpu_mark_unavailable(rows, format_index, "cannot allocate the FITQ weight buffer")
			return
		}
		if err := vk.upload_bytes(ctx, &weight_buffer, padded); err != .None {
			delete(padded)
			vk.destroy_buffer(ctx, &weight_buffer)
			quant_bench_gpu_mark_unavailable(rows, format_index, "cannot upload the FITQ weights")
			return
		}
		delete(padded)
		defer vk.destroy_buffer(ctx, &weight_buffer)

		stream_words := (cfg.cols/quant.FITQ_TILE_SIDE)*(n/quant.FITQ_TILE_SIDE)*spec.words_per_tile
		s_row_offset := u64(stream_words*size_of(u32))
		streams_range := vk.Buffer_Range{buffer = &weight_buffer, size = s_row_offset}
		s_row_range := vk.Buffer_Range{
			buffer = &weight_buffer,
			offset = s_row_offset,
			size   = u64(n*size_of(f32)),
		}
		if us, ok := quant_bench_gpu_bench_fitq_gemv(
			ctx,
			&rt,
			streams_range,
			s_row_range,
			&a_q_buffer,
			&a_scales_buffer,
			&a_sums_buffer,
			n,
			cfg.cols,
			block_size,
			code,
			cfg.iters,
		); ok {
			row.available = true
			row.accelerated = true
			row.path = "Vulkan FITQ"
			row.weight_bytes = u64(weight_bytes)
			row.gemv_us = us
			row.gemv_gb_s = f64(weight_bytes)/us/1000
			row.gemv_mwps = f64(n*cfg.cols)/us
		} else {
			row.unavailable = "the FITQ GEMV dispatch did not complete"
		}

		if ms, ok := quant_bench_gpu_bench_fitq_gemm(
			ctx,
			&gemm_pipeline,
			streams_range,
			s_row_range,
			&a_q_multi_buffer,
			&a_scales_multi_buffer,
			&a_sums_multi_buffer,
			n,
			cfg.cols,
			block_size,
			code,
			QUANT_BENCH_GEMM_TOKENS_GPU,
			cfg.iters,
		); ok {
			row.gemm_m = QUANT_BENCH_GEMM_TOKENS_GPU
			row.gemm_ms = ms
			row.gemm_flops = 2*f64(n*cfg.cols*QUANT_BENCH_GEMM_TOKENS_GPU)*1000/ms
		}
	}
}

// quant_bench_fill_activations_quantized fills an A8 activation buffer with a
// deterministic pattern and its block scales and sums.
quant_bench_fill_activations_quantized :: proc(
	a_q: []i8,
	a_scales: []f32,
	a_sums: []i32,
	block_size: int,
	tokens := 1,
	salt := 0,
) {
	for token in 0 ..< tokens {
		row := a_q[token*(len(a_q)/tokens):]
		for &value, index in row {
			value = i8((int(index)*37 + token*11 + salt*3)%255 - 127)
		}
		for block in 0 ..< len(a_scales)/tokens {
			scale := 0.01 + f32((block + token + salt)%7)*0.003
			a_scales[token*(len(a_scales)/tokens) + block] = scale
			sum := 0
			base := block*block_size
			for index in base ..< min(base + block_size, len(row)) {
				sum += int(row[index])
			}
			a_sums[token*(len(a_sums)/tokens) + block] = i32(sum)
		}
	}
}

// quant_bench_gpu_bench_fitq_gemv times one FITQ 2.0 GEMV pipeline with GPU
// timestamps and its shared dispatch helper.
quant_bench_gpu_bench_fitq_gemv :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Runtime,
	streams, s_row: vk.Buffer_Range,
	a_q, a_scales, a_sums: ^vk.Buffer,
	n, k, block_size: int,
	code: quant.Fitq_Code,
	iters: int,
) -> (us: f64, ok: bool) {
	spec := quant.FITQ_SPECS[code]
	y_count := n*(QUANT_BENCH_GEMV_WARMUP + QUANT_BENCH_PASSES*iters)
	y, y_err := vk.create_buffer(ctx, u64(y_count*size_of(f32)), .Device_Local)
	if y_err != .None {
		return 0, false
	}
	defer vk.destroy_buffer(ctx, &y)
	queries, query_err := vk.create_timestamp_queries(ctx, u32(2*QUANT_BENCH_PASSES))
	if query_err != .None || !queries.valid {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	command, command_err := vk.cmd_begin(ctx)
	if command_err != .None {
		return 0, false
	}
	vk.cmd_reset_timestamps(&command, &queries)
	out_range := vk.Buffer_Range{buffer = &y}
	for index in 0 ..< QUANT_BENCH_GEMV_WARMUP {
		if err := vk.cmd_fitq_gemv_a8(
			&command, rt, code, streams, s_row,
			{buffer = a_q}, {buffer = a_scales}, {buffer = a_sums}, out_range,
			n, k, block_size, index*n, spec.default_unit, spec.centre,
		); err != .None {
			vk.cmd_cancel(&command)
			return 0, false
		}
	}
	for pass in 0 ..< QUANT_BENCH_PASSES {
		vk.cmd_write_timestamp(&command, &queries, u32(2*pass))
		for index in 0 ..< iters {
			if err := vk.cmd_fitq_gemv_a8(
				&command, rt, code, streams, s_row,
				{buffer = a_q}, {buffer = a_scales}, {buffer = a_sums}, out_range,
				n, k, block_size, (QUANT_BENCH_GEMV_WARMUP + pass*iters + index)*n,
				spec.default_unit, spec.centre,
			); err != .None {
				vk.cmd_cancel(&command)
				return 0, false
			}
		}
		vk.cmd_write_timestamp(&command, &queries, u32(2*pass + 1))
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		return 0, false
	}
	best := u64(0)
	for pass in 0 ..< QUANT_BENCH_PASSES {
		elapsed, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass + 1))
		if elapsed_err != .None {
			return 0, false
		}
		if elapsed > 0 && (best == 0 || elapsed < best) {
			best = elapsed
		}
	}
	if best == 0 {
		return 0, false
	}
	return f64(best)/f64(iters)/1000.0, true
}

// quant_bench_gpu_bench_fitq_gemm times one FITQ 2.0 multi-column GEMM
// pipeline with GPU timestamps.
quant_bench_gpu_bench_fitq_gemm :: proc(
	ctx: ^vk.Compute_Context,
	pipeline: ^vk.Compute_Pipeline,
	streams, s_row: vk.Buffer_Range,
	a_q, a_scales, a_sums: ^vk.Buffer,
	n, k, block_size: int,
	code: quant.Fitq_Code,
	tokens, iters: int,
) -> (ms: f64, ok: bool) {
	spec := quant.FITQ_SPECS[code]
	params, plan := vk.fitq_multi_params(n, k, block_size, tokens, 0, 0, spec.default_unit, spec.centre)
	y_count := tokens*n
	y, y_err := vk.create_buffer(ctx, u64(y_count*size_of(f32)), .Device_Local)
	if y_err != .None {
		return 0, false
	}
	defer vk.destroy_buffer(ctx, &y)
	queries, query_err := vk.create_timestamp_queries(ctx, u32(2*QUANT_BENCH_PASSES))
	if query_err != .None || !queries.valid {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	command, command_err := vk.cmd_begin(ctx)
	if command_err != .None {
		return 0, false
	}
	vk.cmd_reset_timestamps(&command, &queries)
	ranges := [vk.FITQ_MULTI_BINDING_COUNT]vk.Buffer_Range{
		streams,
		s_row,
		{buffer = a_q},
		{buffer = a_scales},
		{buffer = a_sums},
		{buffer = &y},
	}
	for _ in 0 ..< QUANT_BENCH_GEMM_WARMUP {
		if err := vk.cmd_fitq_multi(&command, pipeline, code, ranges[:], params, plan); err != .None {
			vk.cmd_cancel(&command)
			return 0, false
		}
	}
	for pass in 0 ..< QUANT_BENCH_PASSES {
		vk.cmd_write_timestamp(&command, &queries, u32(2*pass))
		for _ in 0 ..< iters {
			if err := vk.cmd_fitq_multi(&command, pipeline, code, ranges[:], params, plan); err != .None {
				vk.cmd_cancel(&command)
				return 0, false
			}
		}
		vk.cmd_write_timestamp(&command, &queries, u32(2*pass + 1))
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		return 0, false
	}
	best := u64(0)
	for pass in 0 ..< QUANT_BENCH_PASSES {
		elapsed, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass + 1))
		if elapsed_err != .None {
			return 0, false
		}
		if elapsed > 0 && (best == 0 || elapsed < best) {
			best = elapsed
		}
	}
	if best == 0 {
		return 0, false
	}
	return f64(best)/f64(iters)/1e6, true
}

// quant_bench_gpu_bench_gemv times GEMV dispatches of one pipeline with GPU
// timestamps: warm-up dispatches inside the same submission ramp the GPU out of
// its idle clock state, then `QUANT_BENCH_PASSES` timed passes of `iters`
// dispatches each, writing to disjoint output offsets. Returns the microseconds
// one dispatch takes at the fastest pass.
@(private)
quant_bench_gpu_bench_gemv :: proc(
	ctx: ^vk.Compute_Context,
	pipeline: ^vk.Compute_Pipeline,
	set: vulkan.DescriptorSet,
	weights: ^vk.Buffer,
	x: ^vk.Buffer,
	n, k: int,
	format: Quant_Bench_Format,
	iters: int,
) -> (us: f64, ok: bool) {
	params, plan, plan_ok := vk.gemv_plan_for_dtype(
		format,
		n,
		k,
		0,
		ctx.caps.max_compute_workgroup_count,
		subgroup_size = ctx.caps.subgroup_size,
	)
	if !plan_ok {
		return 0, false
	}
	groups := plan.groups[0]

	y_count := n*(QUANT_BENCH_GEMV_WARMUP + QUANT_BENCH_PASSES*iters)
	y, y_err := vk.create_buffer(ctx, u64(y_count*size_of(f32)), .Device_Local)
	if y_err != .None {
		return 0, false
	}
	defer vk.destroy_buffer(ctx, &y)

	queries, query_err := vk.create_timestamp_queries(ctx, u32(2*QUANT_BENCH_PASSES))
	if query_err != .None {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	if !queries.valid {
		return 0, false
	}

	command, command_err := vk.cmd_begin(ctx)
	if command_err != .None {
		return 0, false
	}

	vk.cmd_reset_timestamps(&command, &queries)
	vk.cmd_bind_pipeline(&command, pipeline)
	if bind_err := vk.cmd_bind_buffers(&command, set, []^vk.Buffer{weights, x, &y}); bind_err != .None {
		vk.cmd_cancel(&command)
		return 0, false
	}

	for index := 0; index < QUANT_BENCH_GEMV_WARMUP; index += 1 {
		params.output_offset = u32(index*n)
		vk.cmd_push_constants(&command, pipeline, &params, size_of(vk.Gemv_Dispatch_Params))
		vk.cmd_dispatch(&command, groups)
	}
	for pass := 0; pass < QUANT_BENCH_PASSES; pass += 1 {
		vk.cmd_write_timestamp(&command, &queries, u32(2*pass))
		for index := 0; index < iters; index += 1 {
			params.output_offset = u32((QUANT_BENCH_GEMV_WARMUP + pass*iters + index)*n)
			vk.cmd_push_constants(&command, pipeline, &params, size_of(vk.Gemv_Dispatch_Params))
			vk.cmd_dispatch(&command, groups)
		}
		vk.cmd_write_timestamp(&command, &queries, u32(2*pass + 1))
	}
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		return 0, false
	}

	best := u64(0)
	for pass := 0; pass < QUANT_BENCH_PASSES; pass += 1 {
		elapsed, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass + 1))
		if elapsed_err != .None {
			return 0, false
		}
		if elapsed > 0 && (best == 0 || elapsed < best) {
			best = elapsed
		}
	}
	if best == 0 {
		return 0, false
	}
	return f64(best)/f64(iters)/1000.0, true
}

// quant_bench_gpu_bench_gemm times batched GEMM dispatches of one pipeline with
// GPU timestamps, same warm-up and pass structure as the GEMV bench. Each
// dispatch rewrites the whole tokens x rows output, so no output offset is
// needed. Returns the milliseconds one dispatch takes at the fastest pass.
@(private)
quant_bench_gpu_bench_gemm :: proc(
	ctx: ^vk.Compute_Context,
	pipeline: ^vk.Compute_Pipeline,
	set: vulkan.DescriptorSet,
	weights: ^vk.Buffer,
	x: ^vk.Buffer,
	rows, cols, tokens: int,
	iters: int,
) -> (ms: f64, ok: bool) {
	groups_x, groups_y := vk.gemm_dense_plan(rows, tokens)

	y, y_err := vk.create_buffer(ctx, u64(tokens*rows*size_of(f32)), .Device_Local)
	if y_err != .None {
		return 0, false
	}
	defer vk.destroy_buffer(ctx, &y)

	queries, query_err := vk.create_timestamp_queries(ctx, u32(2*QUANT_BENCH_PASSES))
	if query_err != .None {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	if !queries.valid {
		return 0, false
	}

	command, command_err := vk.cmd_begin(ctx)
	if command_err != .None {
		return 0, false
	}

	vk.cmd_reset_timestamps(&command, &queries)
	vk.cmd_bind_pipeline(&command, pipeline)
	if bind_err := vk.cmd_bind_buffers(&command, set, []^vk.Buffer{weights, x, &y}); bind_err != .None {
		vk.cmd_cancel(&command)
		return 0, false
	}

	params := vk.Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
	for index := 0; index < QUANT_BENCH_GEMM_WARMUP; index += 1 {
		vk.cmd_push_constants(&command, pipeline, &params, size_of(params))
		vk.cmd_dispatch(&command, groups_x, groups_y)
	}
	for pass := 0; pass < QUANT_BENCH_PASSES; pass += 1 {
		vk.cmd_write_timestamp(&command, &queries, u32(2*pass))
		for index := 0; index < iters; index += 1 {
			vk.cmd_push_constants(&command, pipeline, &params, size_of(params))
			vk.cmd_dispatch(&command, groups_x, groups_y)
		}
		vk.cmd_write_timestamp(&command, &queries, u32(2*pass + 1))
	}
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		return 0, false
	}

	best := u64(0)
	for pass := 0; pass < QUANT_BENCH_PASSES; pass += 1 {
		elapsed, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass + 1))
		if elapsed_err != .None {
			return 0, false
		}
		if elapsed > 0 && (best == 0 || elapsed < best) {
			best = elapsed
		}
	}
	if best == 0 {
		return 0, false
	}
	return f64(best)/f64(iters)/1e6, true
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

// quant_bench_print_report writes the hardware header, the per-device tables
// and the recommendation in aligned ASCII.
@(private)
quant_bench_print_report :: proc(
	cfg: Quant_Bench_Config,
	hw: ^Quant_Bench_Hw_Info,
	gpu_ok: bool,
	gpu_info: ^Quant_Bench_Gpu_Info,
	gpu_rows: []Quant_Bench_Row,
	cpu_ok: bool,
	cpu_rows: []Quant_Bench_Row,
	rec: Quant_Bench_Recommendation,
	rec_rows: []Quant_Bench_Row,
) {
	fmt.printfln("ternshift bench --quants (hardware)")
	model := string(hw.cpu_model[:hw.cpu_model_len])
	if model == "" {
		model = "unknown model"
	}
	fmt.printfln(
		"  cpu: %s, %d cores, %d threads, ISA %s, RAM %d MiB total / %d MiB available",
		model,
		hw.cpu_cores,
		hw.threads,
		hw.cpu_isa,
		hw.ram_total_mib,
		hw.ram_available_mib,
	)
	if gpu_ok {
		gpu_name := string(gpu_info.name[:gpu_info.name_len])
		fmt.printfln(
			"  gpu: %s, subgroup %d, VRAM %d MiB total / %d MiB free",
			gpu_name,
			gpu_info.subgroup_size,
			gpu_info.vram_total >> 20,
			gpu_info.vram_free >> 20,
		)
	} else {
		fmt.printfln("  gpu: none (CPU only)")
	}

	shape_rows := [QUANT_BENCH_SHAPE_COUNT]int{cfg.dense_rows, cfg.expert_rows}
	shape_kinds := [QUANT_BENCH_SHAPE_COUNT]Quant_Bench_Shape_Kind{.Dense, .Expert}
	if gpu_ok {
		for shape_index in 0 ..< QUANT_BENCH_SHAPE_COUNT {
			title := fmt.tprintf(
				"%s %dx%d - Vulkan (M=1 GEMV | M=%d GEMM)",
				quant_bench_shape_name(shape_kinds[shape_index]),
				shape_rows[shape_index],
				cfg.cols,
				QUANT_BENCH_GEMM_TOKENS_GPU,
			)
			quant_bench_print_section(title, gpu_rows, shape_kinds[shape_index], 1e12, "TFLOP/s")
		}
	} else {
		fmt.printfln("")
		fmt.printfln("Vulkan: not measured")
		for &r in gpu_rows {
			if r.shape != .Dense {
				continue
			}
			reason := r.unavailable if r.unavailable != "" else "no working Vulkan compute device"
			fmt.printfln("  %-7s %6.2f bpw  unavailable: %s", quant_bench_format_name(r.format), r.bpw, reason)
		}
	}
	if cpu_ok {
		for shape_index in 0 ..< QUANT_BENCH_SHAPE_COUNT {
			title := fmt.tprintf(
				"%s %dx%d - CPU (M=1 GEMV | M=%d GEMM)",
				quant_bench_shape_name(shape_kinds[shape_index]),
				shape_rows[shape_index],
				cfg.cols,
				QUANT_BENCH_GEMM_TOKENS_CPU,
			)
			quant_bench_print_section(title, cpu_rows, shape_kinds[shape_index], 1e9, "GFLOP/s")
		}
	}
	quant_bench_print_recommendation(rec, rec_rows)
}

// quant_bench_print_section writes one aligned table for the rows of one
// device and shape. `gemm_divisor` turns the raw FLOP/s into the unit named by
// `gemm_header` (1e12 -> TFLOP/s on the GPU, 1e9 -> GFLOP/s on the CPU).
@(private)
quant_bench_print_section :: proc(
	title: string,
	rows: []Quant_Bench_Row,
	shape: Quant_Bench_Shape_Kind,
	gemm_divisor: f64,
	gemm_header: string,
) {
	fmt.printfln("")
	fmt.printfln("%s", title)
	fmt.fprintf(
		os.stdout,
		"  %-7s %6s %9s %8s %8s %10s %10s %10s  %s\n",
		"format",
		"bpw",
		"bytes",
		"gemv us",
		"GB/s",
		"Mw/s",
		"gemm ms",
		gemm_header,
		"path",
	)
	printed := false
	for &r in rows {
		if r.shape != shape {
			continue
		}
		printed = true
		size_label := fmt.tprintf("%.1f MiB", f64(r.weight_bytes)/(1 << 20))
		if !r.available || r.gemv_us <= 0 {
			reason := r.unavailable if r.unavailable != "" else "no measurement"
			fmt.fprintf(
				os.stdout,
				"  %-7s %6.2f %9s  unavailable: %s\n",
				quant_bench_format_name(r.format),
				r.bpw,
				size_label,
				reason,
			)
			continue
		}
		path := r.path if r.path != "" else ("accelerated" if r.accelerated else "generic")
		if r.gemm_m > 0 {
			fmt.fprintf(
				os.stdout,
				"  %-7s %6.2f %9s %8.1f %8.1f %10.0f %10.3f %10.2f  %s\n",
				quant_bench_format_name(r.format),
				r.bpw,
				size_label,
				r.gemv_us,
				r.gemv_gb_s,
				r.gemv_mwps,
				r.gemm_ms,
				r.gemm_flops/gemm_divisor,
				path,
			)
		} else {
			fmt.fprintf(
				os.stdout,
				"  %-7s %6.2f %9s %8.1f %8.1f %10.0f %10s %10s  %s\n",
				quant_bench_format_name(r.format),
				r.bpw,
				size_label,
				r.gemv_us,
				r.gemv_gb_s,
				r.gemv_mwps,
				"n/a",
				"n/a",
				path,
			)
		}
	}
	if !printed {
		fmt.printfln("  (no measurements)")
	}
}

// quant_bench_print_recommendation writes the per-role format picks with their
// supporting numbers and every flagged format.
@(private)
quant_bench_print_recommendation :: proc(rec: Quant_Bench_Recommendation, rows: []Quant_Bench_Row) {
	fmt.printfln("")
	fmt.printfln("recommendation:")

	if dense, ok := quant_bench_find_row(rows, rec.dense, .Dense); ok {
		fmt.printfln(
			"  dense trunk (VRAM)          %s - %.0f Mweights/s GEMV, %.2f TFLOP/s GEMM",
			quant_bench_format_name(rec.dense),
			dense.gemv_mwps,
			dense.gemm_flops/1e12,
		)
	} else {
		fmt.printfln("  dense trunk (VRAM)          %s", quant_bench_format_name(rec.dense))
	}

	if moe, ok := quant_bench_find_row(rows, rec.moe, .Expert); ok {
		fmt.printfln(
			"  moe routed experts (L1+L2)  %s - %.0f Mweights/s GEMV, %.0f Mweights/s per stored bit",
			quant_bench_format_name(rec.moe),
			moe.gemv_mwps,
			moe.gemv_mwps/moe.bpw,
		)
	} else {
		fmt.printfln("  moe routed experts (L1+L2)  %s", quant_bench_format_name(rec.moe))
	}

	if norms, ok := quant_bench_find_row(rows, rec.norms, .Dense); ok {
		fmt.printfln(
			"  hyper-connections / norms   %s - %.2f bpw, %.0f Mweights/s GEMV",
			quant_bench_format_name(rec.norms),
			norms.bpw,
			norms.gemv_mwps,
		)
	} else {
		fmt.printfln("  hyper-connections / norms   %s", quant_bench_format_name(rec.norms))
	}

	if lm_head, ok := quant_bench_find_row(rows, rec.lm_head, .Dense); ok {
		fmt.printfln(
			"  lm head (output.weight)     %s - %.2f bpw, %.0f Mweights/s GEMV",
			quant_bench_format_name(rec.lm_head),
			lm_head.bpw,
			lm_head.gemv_mwps,
		)
	} else {
		fmt.printfln("  lm head (output.weight)     %s", quant_bench_format_name(rec.lm_head))
	}

	for i in 0 ..< rec.flag_count {
		flag := rec.flags[i]
		slower, slower_ok := quant_bench_find_row(rows, flag.format, .Dense)
		faster, faster_ok := quant_bench_find_row(rows, flag.better, .Dense)
		if slower_ok && faster_ok {
			fmt.printfln(
				"  ! %s decodes at %.0f Mweights/s, materially below %s (%.2f bpw) at %.0f - deprioritize it on this device",
				quant_bench_format_name(flag.format),
				slower.gemv_mwps,
				quant_bench_format_name(flag.better),
				quant_bench_format_bpw(flag.better),
				faster.gemv_mwps,
			)
		} else {
			fmt.printfln(
				"  ! %s is materially slower per weight than %s (%.2f bpw) - deprioritize it on this device",
				quant_bench_format_name(flag.format),
				quant_bench_format_name(flag.better),
				quant_bench_format_bpw(flag.better),
			)
		}
	}
	for i in 0 ..< rec.note_count {
		fmt.printfln("  ! %s", rec.notes[i])
	}
	fmt.printfln("")
	fmt.printfln("  This comparison measures speed and size only. It does not measure quality.")
}

// quant_bench_json_string writes `value` as a JSON string literal.
@(private)
quant_bench_json_string :: proc(value: string) {
	fmt.printf("\"")
	for byte in value {
		switch byte {
		case '"', '\\':
			fmt.printf("\\%c", byte)
		case:
			fmt.printf("%c", byte)
		}
	}
	fmt.printf("\"")
}

// quant_bench_print_json writes the hardware summary, every measured row and
// the recommendation as one clean JSON document on stdout.
@(private)
quant_bench_print_json :: proc(
	cfg: Quant_Bench_Config,
	hw: ^Quant_Bench_Hw_Info,
	gpu_ok: bool,
	gpu_info: ^Quant_Bench_Gpu_Info,
	gpu_rows: []Quant_Bench_Row,
	cpu_rows: []Quant_Bench_Row,
	rec: Quant_Bench_Recommendation,
) {
	model := string(hw.cpu_model[:hw.cpu_model_len])
	fmt.printfln("{{")
	fmt.printf("\t\"hardware\": {{\"cpu_model\": ")
	quant_bench_json_string(model)
	fmt.printf(", \"cpu_cores\": %d, \"cpu_isa\": ", hw.cpu_cores)
	quant_bench_json_string(hw.cpu_isa)
	fmt.printf(
		", \"threads\": %d, \"ram_total_mib\": %d, \"ram_available_mib\": %d",
		hw.threads,
		hw.ram_total_mib,
		hw.ram_available_mib,
	)
	if gpu_ok {
		fmt.printf(", \"gpu_name\": ")
		quant_bench_json_string(string(gpu_info.name[:gpu_info.name_len]))
		fmt.printf(
			", \"gpu_subgroup\": %d, \"vram_total_mib\": %d, \"vram_free_mib\": %d",
			gpu_info.subgroup_size,
			gpu_info.vram_total >> 20,
			gpu_info.vram_free >> 20,
		)
	}
	fmt.printfln("}},")
	fmt.printf("\t\"threads\": %d, \"iters\": %d, \"results\": [", cfg.threads, cfg.iters)
	first := true
	for &r in gpu_rows {
		quant_bench_json_row(&r, &first)
	}
	for &r in cpu_rows {
		quant_bench_json_row(&r, &first)
	}
	fmt.printfln("\n\t],")
	fmt.printf(
		"\t\"recommendation\": {{\"dense\": \"%s\", \"moe\": \"%s\", \"norms\": \"%s\", \"lm_head\": \"%s\", \"flags\": [",
		quant_bench_format_name(rec.dense),
		quant_bench_format_name(rec.moe),
		quant_bench_format_name(rec.norms),
		quant_bench_format_name(rec.lm_head),
	)
	for i in 0 ..< rec.flag_count {
		if i > 0 {
			fmt.printf(", ")
		}
		fmt.printf(
			"{{\"format\": \"%s\", \"slower_than\": \"%s\", \"ratio\": %v}}",
			quant_bench_format_name(rec.flags[i].format),
			quant_bench_format_name(rec.flags[i].better),
			rec.flags[i].ratio,
		)
	}
	fmt.printf("], \"notes\": [")
	for i in 0 ..< rec.note_count {
		if i > 0 {
			fmt.printf(", ")
		}
		quant_bench_json_string(rec.notes[i])
	}
	fmt.printfln("]}}")
	fmt.printfln("}}")
}

// quant_bench_json_row appends one result row as a JSON object.
@(private)
quant_bench_json_row :: proc(r: ^Quant_Bench_Row, first: ^bool) {
	if !first^ {
		fmt.printf(",")
	}
	first^ = false
	fmt.printf(
		"\n\t\t{{\"device\": \"%s\", \"shape\": \"%s\", \"format\": \"%s\", \"available\": %s, \"accelerated\": %s, \"path\": ",
		r.device == .Gpu ? "gpu" : "cpu",
		r.shape == .Dense ? "dense" : "expert",
		quant_bench_format_name(r.format),
		r.available ? "true" : "false",
		r.accelerated ? "true" : "false",
	)
	quant_bench_json_string(r.path)
	if r.unavailable != "" {
		fmt.printf(", \"reason\": ")
		quant_bench_json_string(r.unavailable)
	}
	fmt.printf(
		", \"rows\": %d, \"cols\": %d, \"bpw\": %v, \"weight_bytes\": %d, \"gemv_us\": %v, \"gemv_gb_s\": %v, \"gemv_mwps\": %v",
		r.rows,
		r.cols,
		r.bpw,
		r.weight_bytes,
		r.gemv_us,
		r.gemv_gb_s,
		r.gemv_mwps,
	)
	if r.gemm_m > 0 {
		fmt.printf(
			", \"gemm_m\": %d, \"gemm_ms\": %v, \"gemm_flops\": %v",
			r.gemm_m,
			r.gemm_ms,
			r.gemm_flops,
		)
	}
	fmt.printf("}}")
}

// ---------------------------------------------------------------------------
// Command
// ---------------------------------------------------------------------------

// quant_bench_command runs the format comparison from parsed `bench --quants`
// options. Returns 0 on success and 1 when the requested device is unusable
// or nothing was measured.
quant_bench_command :: proc(options: ^Options) -> int {
	device := option_device(options)
	prio := option_prio(options)
	threads := option_int(options, "threads", 0)
	iters := option_int(options, "iters", 20)
	dense_rows := option_int(options, "shape-rows", 4096)
	cols := option_int(options, "shape-cols", 2048)
	expert_rows := option_int(options, "expert-rows", 512)

	if threads < 0 {
		fail("--threads must not be negative")
	}
	if threads == 0 {
		budget := model.os_resource_compute_budget(prio, model.linux_resource_snapshot_probe())
		threads = budget.threads
	}
	_ = model.os_resource_apply_scheduling(prio)
	if iters < 1 {
		fail("--iters must be at least 1")
	}
	if dense_rows < 1 || expert_rows < 1 {
		fail("--shape-rows and --expert-rows must be positive")
	}
	if cols < 256 || cols%256 != 0 {
		fail("--shape-cols must be a positive multiple of 256 (one Q4_K superblock)")
	}

	selected, formats_ok := quant_bench_parse_formats(option_string(options, "formats", ""))
	defer delete(selected)
	if !formats_ok {
		return 1
	}
	cfg := Quant_Bench_Config{
		formats     = selected,
		threads     = threads,
		iters       = iters,
		dense_rows  = dense_rows,
		cols        = cols,
		expert_rows = expert_rows,
	}
	hw := quant_bench_hw_info(threads)

	row_count := len(quant_bench_selected_formats(cfg))*QUANT_BENCH_SHAPE_COUNT
	gpu_rows := make([]Quant_Bench_Row, row_count)
	defer delete(gpu_rows)
	cpu_rows := make([]Quant_Bench_Row, row_count)
	defer delete(cpu_rows)

	gpu_ok := false
	gpu_info: Quant_Bench_Gpu_Info
	if device != .Cpu {
		gpu_ok = quant_bench_gpu_run(cfg, gpu_rows, &gpu_info)
		if !gpu_ok && device == .Vk {
			fmt.eprintfln("bench --quants: --device vk needs a working Vulkan compute device")
			return 1
		}
	}

	cpu_ok := false
	if device != .Vk {
		cpu_ok = quant_bench_cpu_run(cfg, cpu_rows)
		if !cpu_ok && device == .Cpu {
			return 1
		}
	}

	rec_rows: []Quant_Bench_Row
	if gpu_ok && quant_bench_rows_measured(gpu_rows) {
		rec_rows = gpu_rows
	} else if cpu_ok && quant_bench_rows_measured(cpu_rows) {
		rec_rows = cpu_rows
	} else {
		fmt.eprintfln("bench --quants: no measurements completed")
		return 1
	}
	rec := quant_bench_recommend(rec_rows)

	if option_flag(options, "json") {
		quant_bench_print_json(
			cfg, &hw, gpu_ok, &gpu_info,
			gpu_rows,
			cpu_rows,
			rec,
		)
	} else {
		quant_bench_print_report(cfg, &hw, gpu_ok, &gpu_info, gpu_rows, cpu_ok, cpu_rows, rec, rec_rows)
	}
	return 0
}

// quant_bench_parse_formats parses a comma-separated list of format names.
// Returns a nil slice and true when the list is empty (all formats).
quant_bench_parse_formats :: proc(text: string) -> (formats: []Quant_Bench_Format, ok: bool) {
	if strings.trim_space(text) == "" {
		return nil, true
	}
	parts := strings.split(text, ",", context.temp_allocator)
	selected := make([dynamic]Quant_Bench_Format, context.allocator)
	for part in parts {
		name := strings.trim_space(part)
		if name == "" {
			continue
		}
		found := false
		for format in quant_bench_formats {
			if strings.equal_fold(name, quant_bench_format_name(format)) {
				if !slice.contains(selected[:], format) {
					append(&selected, format)
				}
				found = true
				break
			}
		}
		if !found {
			fmt.eprintfln(
				"bench --quants: unknown format %q; formats: %s",
				name,
				quant_bench_format_list(),
			)
			delete(selected)
			return nil, false
		}
	}
	return selected[:], true
}

// quant_bench_format_list builds the comma-separated list of format names.
quant_bench_format_list :: proc() -> string {
	builder := strings.builder_make(context.temp_allocator)
	for format, index in quant_bench_formats {
		if index > 0 {
			strings.write_string(&builder, ", ")
		}
		strings.write_string(&builder, quant_bench_format_name(format))
	}
	return strings.to_string(builder)
}
