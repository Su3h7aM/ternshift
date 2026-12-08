package cpu

import "core:c"
import "core:mem"
import "core:os"
import "core:slice"
import "core:sys/posix"
import "../quant"
import "../tensor"

// Q4_K weights interleaved in groups of eight rows.
//
// The GGML layout stores each row's 256-value blocks back to back, so a kernel
// that works on eight rows at once gathers them from eight places. This layout
// puts all eight rows of one 256-column block into one record: the nibbles are
// stored per 64-value chunk and row, so one 32-byte load feeds one row's
// sub-block, and the 6-bit scales and minimums are unpacked once here instead of
// in the inner loop. A record is a pure function of the GGML bytes, so it can be
// written to a sidecar file and mapped back read-only without a copy.

REPACK_Q4_K_ROWS :: 8
REPACK_Q4_K_CHUNKS :: quant.QK_K/64
REPACK_Q4_K_SUBS :: quant.QK_K/32

// One 256-column block for eight consecutive rows.
//
// `qs[j][r]` holds row r's bytes `32j .. 32j+31` of the GGML `qs`: the low
// nibbles are sub-block 2j and the high nibbles are sub-block 2j+1.
Repacked_Q4_K_Block :: struct #packed {
	d:      [REPACK_Q4_K_ROWS]u16,
	dmin:   [REPACK_Q4_K_ROWS]u16,
	scales: [REPACK_Q4_K_ROWS][REPACK_Q4_K_SUBS]i16,
	mins:   [REPACK_Q4_K_ROWS][REPACK_Q4_K_SUBS]i16,
	qs:     [REPACK_Q4_K_CHUNKS][REPACK_Q4_K_ROWS][32]u8,
}

#assert(size_of(Repacked_Q4_K_Block) == 2*16 + 2*128 + 1024)

// A Q4_K matrix in the interleaved layout. `blocks` holds `rows/8` groups of
// `cols/256` records, group-major. When `mapping` is set the records alias a
// read-only sidecar mapping and nothing is owned; otherwise `allocator` owns
// `blocks`.
Repacked_Q4_K :: struct {
	blocks:    []Repacked_Q4_K_Block,
	rows:      int,
	cols:      int,
	allocator: mem.Allocator,
	mapping:   []u8,
}

Repack_Error :: enum u8 {
	None,
	Invalid_Shape,
	Bad_Source_Size,
	Out_Of_Memory,
	Io,
	Bad_Sidecar,
	Unsupported,
}

// Builds the interleaved layout from GGML Q4_K bytes of a `rows x cols` matrix.
// Requires rows % 8 == 0 and cols % 256 == 0. Allocates `blocks` from `allocator`.
repack_q4_k_from_raw :: proc(
	src: []u8,
	rows, cols: int,
	allocator := context.allocator,
) -> (
	weight: Repacked_Q4_K,
	err: Repack_Error,
) {
	if rows <= 0 || rows%REPACK_Q4_K_ROWS != 0 || cols <= 0 || cols%quant.QK_K != 0 {
		return {}, .Invalid_Shape
	}
	blocks_per_row := cols/quant.QK_K
	if len(src) != rows*blocks_per_row*size_of(quant.Block_Q4_K) {
		return {}, .Bad_Source_Size
	}
	groups := rows/REPACK_Q4_K_ROWS
	blocks, alloc_err := make([]Repacked_Q4_K_Block, groups*blocks_per_row, allocator)
	if alloc_err != nil {
		return {}, .Out_Of_Memory
	}
	source := slice.reinterpret([]quant.Block_Q4_K, src)
	for group in 0..<groups {
		for bi in 0..<blocks_per_row {
			dst := &blocks[group*blocks_per_row+bi]
			for r in 0..<REPACK_Q4_K_ROWS {
				sb := &source[(group*REPACK_Q4_K_ROWS+r)*blocks_per_row+bi]
				dst.d[r] = sb.d
				dst.dmin[r] = sb.dmin
				for s in 0..<REPACK_Q4_K_SUBS {
					scale, min := quant.get_scale_min_k4(s, sb.scales)
					dst.scales[r][s] = i16(scale)
					dst.mins[r][s] = i16(min)
				}
				for j in 0..<REPACK_Q4_K_CHUNKS {
					copy(dst.qs[j][r][:], sb.qs[32*j:32*j+32])
				}
			}
		}
	}
	return Repacked_Q4_K{blocks = blocks, rows = rows, cols = cols, allocator = allocator}, .None
}

// Releases the records. Unmaps them when they alias a sidecar mapping.
repacked_q4_k_destroy :: proc(weight: ^Repacked_Q4_K) {
	if weight == nil {
		return
	}
	if weight.mapping != nil {
		repack_unmap(weight.mapping)
	} else if len(weight.blocks) > 0 {
		delete(weight.blocks, weight.allocator)
	}
	weight^ = {}
}

// Token tiles: groups of four tokens first, then single tokens for the rest, so
// a decode pass never runs the four-token kernel on padding.
@(private)
repack_token_tiles :: proc(tokens: int) -> int {
	return tokens/4 + tokens%4
}

@(private)
repack_token_span :: proc(tokens, tile: int) -> (start, count: int) {
	full := tokens/4
	if tile < full {
		return 4*tile, 4
	}
	return 4*full + (tile-full), 1
}

// Portable reference for one tile: `res[r][t]` is the dot product of row r of
// the group against activation block-run `ys[t]`. The AVX2 kernel reproduces
// these integer sums exactly; only the float fold order differs.
@(private)
repack_tile_portable :: proc(
	ys: [$NT][^]quant.Block_Q8_K,
	blocks: [^]Repacked_Q4_K_Block,
	nb: int,
	res: ^[REPACK_Q4_K_ROWS][NT]f32,
) {
	for r in 0..<REPACK_Q4_K_ROWS {
		for t in 0..<NT {
			sum := f32(0)
			for bi in 0..<nb {
				wb := &blocks[bi]
				yb := &ys[t][bi]
				d := quant.f16_to_f32(wb.d[r])*yb.d
				dmin := quant.f16_to_f32(wb.dmin[r])*yb.d
				acc: i32
				sumi: i32
				for j in 0..<REPACK_Q4_K_CHUNKS {
					lo, hi: i32
					for k in 0..<32 {
						q := wb.qs[j][r][k]
						lo += i32(q&0x0f)*i32(yb.qs[64*j+k])
						hi += i32(q>>4)*i32(yb.qs[64*j+32+k])
					}
					acc += i32(wb.scales[r][2*j])*lo + i32(wb.scales[r][2*j+1])*hi
					sub0 := i32(yb.bsums[4*j+0]) + i32(yb.bsums[4*j+1])
					sub1 := i32(yb.bsums[4*j+2]) + i32(yb.bsums[4*j+3])
					sumi += i32(wb.mins[r][2*j])*sub0 + i32(wb.mins[r][2*j+1])*sub1
				}
				sum += d*f32(acc) - dmin*f32(sumi)
			}
			res[r][t] = sum
		}
	}
}

@(private)
repack_tile_dispatch :: proc(
	portable: bool,
	ys: [$NT][^]quant.Block_Q8_K,
	blocks: [^]Repacked_Q4_K_Block,
	nb: int,
	res: ^[REPACK_Q4_K_ROWS][NT]f32,
) {
	when AVX2_KERNELS {
		if !portable {
			repack_tile_avx2(ys, blocks, nb, res)
			return
		}
	}
	repack_tile_portable(ys, blocks, nb, res)
}

@(private = "file")
Repack_Mat_Job :: struct {
	dst:         []f32,
	x:           []quant.Block_Q8_K,
	blocks:      []Repacked_Q4_K_Block,
	rows:        int,
	nb:          int,
	tokens:      int,
	token_tiles: int,
	portable:    bool,
}

@(private = "file")
repack_mat_mul_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Repack_Mat_Job)(user_data)
	for tile in start..<end {
		group := tile/job.token_tiles
		t0, count := repack_token_span(job.tokens, tile%job.token_tiles)
		blocks := raw_data(job.blocks[group*job.nb:])
		if count == 4 {
			ys := [4][^]quant.Block_Q8_K {
				raw_data(job.x[(t0+0)*job.nb:]),
				raw_data(job.x[(t0+1)*job.nb:]),
				raw_data(job.x[(t0+2)*job.nb:]),
				raw_data(job.x[(t0+3)*job.nb:]),
			}
			res: [REPACK_Q4_K_ROWS][4]f32
			repack_tile_dispatch(job.portable, ys, blocks, job.nb, &res)
			for r in 0..<REPACK_Q4_K_ROWS {
				for lane in 0..<4 {
					job.dst[(t0+lane)*job.rows+group*REPACK_Q4_K_ROWS+r] = res[r][lane]
				}
			}
		} else {
			ys := [1][^]quant.Block_Q8_K{raw_data(job.x[t0*job.nb:])}
			res: [REPACK_Q4_K_ROWS][1]f32
			repack_tile_dispatch(job.portable, ys, blocks, job.nb, &res)
			for r in 0..<REPACK_Q4_K_ROWS {
				job.dst[t0*job.rows+group*REPACK_Q4_K_ROWS+r] = res[r][0]
			}
		}
	}
}

@(private)
repack_mat_mul :: proc(
	dst: []f32,
	weight: Repacked_Q4_K,
	x_q8k: []quant.Block_Q8_K,
	tokens: int,
	pool: ^tensor.Thread_Pool,
	portable: bool,
) {
	assert(weight.rows > 0 && weight.rows%REPACK_Q4_K_ROWS == 0, "repacked rows must be a positive multiple of 8")
	assert(weight.cols > 0 && weight.cols%quant.QK_K == 0, "repacked cols must be a positive multiple of 256")
	assert(tokens >= 0, "tokens must be non-negative")
	if tokens == 0 {
		return
	}
	nb := weight.cols/quant.QK_K
	groups := weight.rows/REPACK_Q4_K_ROWS
	assert(len(weight.blocks) == groups*nb, "repacked weight has the wrong number of records")
	assert(len(x_q8k) >= tokens*nb, "x_q8k is too small")
	assert(len(dst) >= tokens*weight.rows, "dst is too small")

	token_tiles := repack_token_tiles(tokens)
	job := Repack_Mat_Job {
		dst         = dst,
		x           = x_q8k,
		blocks      = weight.blocks,
		rows        = weight.rows,
		nb          = nb,
		tokens      = tokens,
		token_tiles = token_tiles,
		portable    = portable,
	}
	tiles := groups*token_tiles
	streamed := len(weight.blocks)*size_of(Repacked_Q4_K_Block)*token_tiles
	if pool_can_parallelize(pool, tiles, streamed) {
		tensor.parallel_for(pool, tiles, rawptr(&job), repack_mat_mul_body)
	} else {
		repack_mat_mul_body(0, tiles, 0, rawptr(&job))
	}
}

// Multiplies the interleaved Q4_K weight by `tokens` activation rows that were
// quantized to Q8_K (`x_q8k[t*nb + bi]`, nb = cols/256) and writes
// `dst[t*rows + n]`. Uses the AVX2 kernel when the build targets AVX2 and the
// portable kernel otherwise. Every output element is an independent sum over
// whole blocks, so the result does not depend on the thread count. Allocates
// nothing.
mat_mul_q4_k_repacked :: proc(
	dst: []f32,
	weight: Repacked_Q4_K,
	x_q8k: []quant.Block_Q8_K,
	tokens: int,
	pool: ^tensor.Thread_Pool = nil,
) {
	repack_mat_mul(dst, weight, x_q8k, tokens, pool, false)
}

// Same result as mat_mul_q4_k_repacked, always through the portable kernel.
mat_mul_q4_k_repacked_portable :: proc(
	dst: []f32,
	weight: Repacked_Q4_K,
	x_q8k: []quant.Block_Q8_K,
	tokens: int,
	pool: ^tensor.Thread_Pool = nil,
) {
	repack_mat_mul(dst, weight, x_q8k, tokens, pool, true)
}

@(private = "file")
Repack_Quantize_Job :: struct {
	x:              []f32,
	dst:            []quant.Block_Q8_K,
	cols:           int,
	blocks_per_row: int,
}

@(private = "file")
repack_quantize_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Repack_Quantize_Job)(user_data)
	for row in start..<end {
		quantize_row_q8_k_fast(
			job.x[row*job.cols:(row+1)*job.cols],
			job.dst[row*job.blocks_per_row:(row+1)*job.blocks_per_row],
		)
	}
}

// Quantizes `tokens` activation rows of `cols` values into Q8_K blocks with the
// same quantizer mat_mul uses. `dst` must hold `tokens * cols/256` blocks.
repack_quantize_rows :: proc(
	x: []f32,
	tokens, cols: int,
	dst: []quant.Block_Q8_K,
	pool: ^tensor.Thread_Pool = nil,
) {
	assert(cols > 0 && cols%quant.QK_K == 0, "cols must be a positive multiple of 256")
	assert(len(x) >= tokens*cols, "x is too small")
	blocks_per_row := cols/quant.QK_K
	assert(len(dst) >= tokens*blocks_per_row, "dst is too small")
	job := Repack_Quantize_Job {
		x              = x,
		dst            = dst,
		cols           = cols,
		blocks_per_row = blocks_per_row,
	}
	if pool_can_parallelize(pool, tokens, tokens*cols*size_of(f32)) {
		tensor.parallel_for(pool, tokens, rawptr(&job), repack_quantize_body)
	} else {
		repack_quantize_body(0, tokens, 0, rawptr(&job))
	}
}

// -----------------------------------------------------------------------
// Sidecar file
// -----------------------------------------------------------------------

REPACK_SIDECAR_MAGIC :: [8]u8{'T', 'S', 'R', 'E', 'P', 'Q', '4', 'K'}
REPACK_SIDECAR_VERSION :: 1

// Written at the start of a `.tsrepack` file. The source size and modification
// time identify the GGUF file the records were built from, so a stale sidecar is
// rejected instead of silently used.
Repack_Sidecar_Header :: struct #packed {
	magic:           [8]u8,
	version:         u32,
	header_size:     u32,
	rows:            u64,
	cols:            u64,
	source_size:     u64,
	source_mtime_ns: i64,
	record_bytes:    u64,
	body_bytes:      u64,
}

#assert(size_of(Repack_Sidecar_Header) == 64)

// Writes the header and the records to `path`, replacing any existing file.
repack_sidecar_write :: proc(
	path: string,
	weight: Repacked_Q4_K,
	source_size: u64,
	source_mtime_ns: i64,
) -> Repack_Error {
	body_bytes := len(weight.blocks)*size_of(Repacked_Q4_K_Block)
	header := Repack_Sidecar_Header {
		magic           = REPACK_SIDECAR_MAGIC,
		version         = REPACK_SIDECAR_VERSION,
		header_size     = size_of(Repack_Sidecar_Header),
		rows            = u64(weight.rows),
		cols            = u64(weight.cols),
		source_size     = source_size,
		source_mtime_ns = source_mtime_ns,
		record_bytes    = size_of(Repacked_Q4_K_Block),
		body_bytes      = u64(body_bytes),
	}
	file, open_err := os.open(path, {.Write, .Create, .Trunc})
	if open_err != nil {
		return .Io
	}
	defer os.close(file)
	if _, err := os.write_ptr(file, &header, size_of(header)); err != nil {
		return .Io
	}
	if body_bytes > 0 {
		if _, err := os.write_ptr(file, raw_data(weight.blocks), body_bytes); err != nil {
			return .Io
		}
	}
	return .None
}

// Maps a sidecar written by repack_sidecar_write read-only and returns records
// that alias the mapping. Fails with .Bad_Sidecar when the header does not match
// the source size and modification time, or when the layout version differs.
repack_sidecar_mmap_open :: proc(
	path: string,
	source_size: u64,
	source_mtime_ns: i64,
) -> (
	weight: Repacked_Q4_K,
	err: Repack_Error,
) {
	file, open_err := os.open(path, {.Read})
	if open_err != nil {
		return {}, .Io
	}
	defer os.close(file)
	file_size, size_err := os.file_size(file)
	if size_err != nil || file_size < i64(size_of(Repack_Sidecar_Header)) {
		return {}, .Bad_Sidecar
	}
	mapping := repack_map_read_only(file, u64(file_size))
	if mapping == nil {
		return {}, .Io
	}

	header := (cast(^Repack_Sidecar_Header)raw_data(mapping))^
	valid :: proc(h: Repack_Sidecar_Header, file_bytes: int, source_size: u64, source_mtime_ns: i64) -> bool {
		if h.magic != REPACK_SIDECAR_MAGIC || h.version != REPACK_SIDECAR_VERSION {
			return false
		}
		if h.header_size != size_of(Repack_Sidecar_Header) || h.record_bytes != size_of(Repacked_Q4_K_Block) {
			return false
		}
		if h.source_size != source_size || h.source_mtime_ns != source_mtime_ns {
			return false
		}
		if h.rows == 0 || h.rows%REPACK_Q4_K_ROWS != 0 || h.cols == 0 || h.cols%quant.QK_K != 0 {
			return false
		}
		if h.rows > u64(max(int)) || h.cols > u64(max(int)) {
			return false
		}
		groups := int(h.rows/REPACK_Q4_K_ROWS)
		nb := int(h.cols/quant.QK_K)
		body := groups*nb*size_of(Repacked_Q4_K_Block)
		return h.body_bytes == u64(body) && file_bytes == int(h.header_size)+body
	}
	if !valid(header, len(mapping), source_size, source_mtime_ns) {
		repack_unmap(mapping)
		return {}, .Bad_Sidecar
	}
	weight = Repacked_Q4_K {
		blocks  = slice.reinterpret([]Repacked_Q4_K_Block, mapping[size_of(Repack_Sidecar_Header):]),
		rows    = int(header.rows),
		cols    = int(header.cols),
		mapping = mapping,
	}
	return weight, .None
}

@(private)
repack_map_read_only :: proc(file: ^os.File, size: u64) -> []u8 {
	if size == 0 || size > u64(max(int)) {
		return nil
	}
	length := c.size_t(size)
	addr := posix.mmap(nil, length, {.READ}, {.PRIVATE}, posix.FD(os.fd(file)), 0)
	if addr == nil || addr == posix.MAP_FAILED {
		return nil
	}
	return (cast([^]u8)addr)[:int(size)]
}

@(private)
repack_unmap :: proc(mapped: []u8) {
	if len(mapped) == 0 {
		return
	}
	posix.munmap(raw_data(mapped), c.size_t(len(mapped)))
}
