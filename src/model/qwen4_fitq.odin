package model

import "core:fmt"
import "core:math"
import "core:mem"
import cpu "../cpu"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"

// Fitq_Expert_Pair holds the borrowed FITQ entries for one routed expert.
Fitq_Expert_Pair :: struct {
	gate_up: ^Fitq_Entry,
	down:    ^Fitq_Entry,
}

// QWEN4_FITQ_CPU_EXPERTS is the largest number of routed experts of one token
// that the AVX2 path computes together.
@(private)
QWEN4_FITQ_CPU_EXPERTS :: 8

// Qwen4_Fitq_Scratch holds caller-owned activation rotation, A8 quantization,
// and temporary output buffers for CPU FITQ 2.0 forward passes.
Qwen4_Fitq_Scratch :: struct {
	x_rot:           []f32,
	a_q:             []i8,
	a_blocks:        []quant.Fitq_A8_Block,
	// The down inputs of up to QWEN4_FITQ_CPU_EXPERTS routed experts.
	expert_a_q:      []i8,
	expert_a_blocks: []quant.Fitq_A8_Block,
	y_tmp:           []f32,
	sign_scratch:    []f32,
	last_sign_id:    int,
	last_k:          int,
	last_block_size: int,
}

@(private)
qwen4_fitq_scratch_init :: proc(
	state: ^Qwen4_State,
	weights: ^Qwen4_Weights,
	loc := #caller_location,
) -> Qwen4_Error {
	cfg := &weights.cfg
	emb := cfg.embedding_length
	streams := cfg.hc_count * emb
	v_dim := cfg.ssm_time_step_rank * cfg.ssm_state_size
	qk_dim := 2 * cfg.head_count * cfg.ssm_state_size
	idx_q := cfg.indexer_head_count * cfg.indexer_key_length
	idx_k := cfg.indexer_key_length

	max_k := max(streams, max(emb, max(v_dim, max(cfg.expert_ff_len, cfg.shared_ff_len))))
	max_y := max(cfg.vocab_size, max(qk_dim + v_dim, max(QWEN4_FITQ_CPU_EXPERTS * 2 * cfg.expert_ff_len, max(streams, max(emb, idx_q + idx_k)))))
	max_sign := max(max_k, max_y)

	alloc := state.allocator
	s := &state.fitq
	var_err: mem.Allocator_Error
	s.x_rot, var_err = make([]f32, max_k, alloc, loc)
	if var_err != nil {
		return .Out_Of_Memory
	}
	s.a_q, var_err = make([]i8, max_k, alloc, loc)
	if var_err != nil {
		return .Out_Of_Memory
	}
	s.a_blocks, var_err = make([]quant.Fitq_A8_Block, max_k / 16 + 1, alloc, loc)
	if var_err != nil {
		return .Out_Of_Memory
	}
	expert_k := QWEN4_FITQ_CPU_EXPERTS * cfg.expert_ff_len
	s.expert_a_q, var_err = make([]i8, expert_k, alloc, loc)
	if var_err != nil {
		return .Out_Of_Memory
	}
	s.expert_a_blocks, var_err = make([]quant.Fitq_A8_Block, expert_k / quant.FITQ_TILE_SIDE, alloc, loc)
	if var_err != nil {
		return .Out_Of_Memory
	}
	s.y_tmp, var_err = make([]f32, max_y, alloc, loc)
	if var_err != nil {
		return .Out_Of_Memory
	}
	s.sign_scratch, var_err = make([]f32, max_sign, alloc, loc)
	if var_err != nil {
		return .Out_Of_Memory
	}
	s.last_sign_id = -2
	return .None
}

@(private)
qwen4_fitq_scratch_destroy :: proc(
	s: ^Qwen4_Fitq_Scratch,
	allocator: mem.Allocator,
	loc := #caller_location,
) {
	if s == nil {
		return
	}
	delete(s.x_rot, allocator, loc)
	delete(s.a_q, allocator, loc)
	delete(s.a_blocks, allocator, loc)
	delete(s.expert_a_q, allocator, loc)
	delete(s.expert_a_blocks, allocator, loc)
	delete(s.y_tmp, allocator, loc)
	delete(s.sign_scratch, allocator, loc)
	s^ = {}
}

@(private)
fitq_bytes_as_u32 :: #force_inline proc "contextless" (b: []u8) -> []u32 {
	if len(b) == 0 {
		return nil
	}
	return (cast([^]u32)raw_data(b))[:len(b) / 4]
}

@(private)
fitq_bytes_as_f32 :: #force_inline proc "contextless" (b: []u8) -> []f32 {
	if len(b) == 0 {
		return nil
	}
	return (cast([^]f32)raw_data(b))[:len(b) / 4]
}

@(private)
fitq_bytes_as_u16 :: #force_inline proc "contextless" (b: []u8) -> []u16 {
	if len(b) == 0 {
		return nil
	}
	return (cast([^]u16)raw_data(b))[:len(b) / 2]
}

// qwen4_fitq_embed_row dequantizes one row of an `int8row` embedding table:
// `w = fp32(scale[row]) * fp32(u8[row, c] - 128)`.
@(private)
qwen4_fitq_embed_row :: proc(entry: ^Fitq_Entry, row, width: int, dst: []f32) {
	ensure(entry != nil && entry.kind == .Int8row, "FITQ embedding must be int8row")
	ensure(row >= 0 && row < entry.n && width <= entry.k && len(dst) >= width, "FITQ embedding index out of range")
	scale_u16 := fitq_bytes_as_u16(entry.scale)
	sc := quant.f16_to_f32(scale_u16[row])
	base := row * entry.k
	for c in 0 ..< width {
		dst[c] = sc * f32(int(entry.u8_data[base + c]) - 128)
	}
}

@(private)
Fitq_Tile_Job :: struct {
	packed:     ^quant.Fitq_Matrix,
	plain:      ^cpu.Fitq_Plain8,
	is_plain8:  bool,
	a_q:        []i8,
	a_blocks:   []quant.Fitq_A8_Block,
	block_size: int,
	y:          []f32,
}

@(private)
qwen4_fitq_tile_worker :: proc(start, end, thread_idx: int, user_data: rawptr) {
	_ = thread_idx
	job := (^Fitq_Tile_Job)(user_data)
	row_start := start * quant.FITQ_TILE_SIDE
	row_end := end * quant.FITQ_TILE_SIDE
	if job.is_plain8 {
		cpu.fitq_avx2_plain8_gemv_tiles(job.plain, job.a_q, job.a_blocks, 1, job.block_size, row_start, row_end, job.y)
	} else {
		cpu.fitq_avx2_gemv_tiles(job.packed, job.a_q, job.a_blocks, 1, job.block_size, row_start, row_end, job.y)
	}
}

// qwen4_fitq_project_vec runs one FITQ 2.0 `packed` or `plain8` matrix-vector
// projection using the AVX2 split API and the thread pool. When `reuse_prep`
// is true and `entry.sign_in_id` matches the last prepared rotation, the
// cached rotated + A8-quantized activation is reused directly.
@(private)
qwen4_fitq_project_vec :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	dst: []f32,
	entry: ^Fitq_Entry,
	src: []f32,
	pool: ^tensor.Thread_Pool,
	reuse_prep := false,
) {
	ensure(entry != nil && (entry.kind == .Packed || entry.kind == .Plain8), "FITQ projection requires packed or plain8 entry")
	ensure(len(src) >= entry.k && len(dst) >= entry.n, "FITQ projection buffer is too short")
	fs := &state.fitq
	block_size := quant.fitq_a8_effective_block_size(entry.k, weights.fitq.a8_block_size)
	n_blocks := entry.k / block_size

	sign_in: []u32
	if entry.rot_in > 1 {
		ensure(entry.sign_in_id >= 0 && entry.sign_in_id < len(weights.fitq.entries), "FITQ sign_in_id out of range")
		sign_in = fitq_bytes_as_u32(weights.fitq.entries[entry.sign_in_id].bits)
	}
	out_signs: []u32
	if entry.rot_out > 1 {
		out_signs = fitq_bytes_as_u32(entry.out_signs)
	}
	s_row := fitq_bytes_as_f32(entry.s_row)

	when ODIN_ARCH == .amd64 {
		// Unrotated packed matrices (`rot_in == 1`) execute in A16 below, not in the AVX2 A8 path.
		if cpu.fitq_avx2_available() && !(entry.kind == .Packed && entry.rot_in <= 1) {
			can_reuse := reuse_prep &&
				entry.sign_in_id >= 0 &&
				fs.last_sign_id == entry.sign_in_id &&
				fs.last_k == entry.k &&
				fs.last_block_size == block_size
			if !can_reuse {
				ok := cpu.fitq_avx2_prepare(
					src[:entry.k], 1, entry.k, block_size, entry.rot_in,
					sign_in, fs.x_rot[:entry.k], fs.a_q[:entry.k], fs.a_blocks[:n_blocks],
				)
				ensure(ok, "FITQ AVX2 prepare failed")
				fs.last_sign_id = entry.sign_in_id
				fs.last_k = entry.k
				fs.last_block_size = block_size
			}

			n_tiles := entry.n / quant.FITQ_TILE_SIDE
			if entry.kind == .Packed {
				mat := quant.Fitq_Matrix{
					code          = entry.code,
					n             = entry.n,
					k             = entry.k,
					unit          = entry.unit,
					rot_in        = entry.rot_in,
					rot_out       = entry.rot_out,
					a8_block_size = block_size,
					streams       = fitq_bytes_as_u32(entry.streams),
					s_row         = s_row,
					sign_in       = sign_in,
					out_signs     = out_signs,
				}
				job := Fitq_Tile_Job{
					packed     = &mat,
					is_plain8  = false,
					a_q        = fs.a_q[:entry.k],
					a_blocks   = fs.a_blocks[:n_blocks],
					block_size = block_size,
					y          = dst[:entry.n],
				}
				if pool != nil && n_tiles >= 4 {
					tensor.parallel_for(pool, n_tiles, rawptr(&job), qwen4_fitq_tile_worker)
				} else {
					cpu.fitq_avx2_gemv_tiles(&mat, job.a_q, job.a_blocks, 1, block_size, 0, entry.n, dst[:entry.n])
				}
			} else {
				plain := cpu.Fitq_Plain8{
					n         = entry.n,
					k         = entry.k,
					s_row     = s_row,
					rot_in    = entry.rot_in,
					rot_out   = entry.rot_out,
					sign_in   = sign_in,
					out_signs = out_signs,
					q         = entry.u8_data,
				}
				job := Fitq_Tile_Job{
					plain      = &plain,
					is_plain8  = true,
					a_q        = fs.a_q[:entry.k],
					a_blocks   = fs.a_blocks[:n_blocks],
					block_size = block_size,
					y          = dst[:entry.n],
				}
				if pool != nil && n_tiles >= 4 {
					tensor.parallel_for(pool, n_tiles, rawptr(&job), qwen4_fitq_tile_worker)
				} else {
					cpu.fitq_avx2_plain8_gemv_tiles(&plain, job.a_q, job.a_blocks, 1, block_size, 0, entry.n, dst[:entry.n])
				}
			}
			if entry.rot_out > 1 {
				cpu.fitq_avx2_finish(dst[:entry.n], 1, entry.n, entry.rot_out, out_signs)
			}
			return
		}
	}

	// Scalar fallback.
	if entry.kind == .Packed {
		mat := quant.Fitq_Matrix{
			code          = entry.code,
			n             = entry.n,
			k             = entry.k,
			unit          = entry.unit,
			rot_in        = entry.rot_in,
			rot_out       = entry.rot_out,
			a8_block_size = block_size,
			streams       = fitq_bytes_as_u32(entry.streams),
			s_row         = s_row,
			sign_in       = sign_in,
			out_signs     = out_signs,
		}
		cpu.fitq_gemv(&mat, src[:entry.k], dst[:entry.n], fs.x_rot[:entry.k], fs.a_q[:entry.k], fs.a_blocks[:n_blocks], fs.y_tmp[:entry.n], fs.sign_scratch)
	} else {
		rotated := src[:entry.k]
		if entry.rot_in > 1 {
			cpu.fitq_rotate_in(fs.x_rot[:entry.k], src[:entry.k], entry.k, entry.rot_in, sign_in, fs.sign_scratch)
			rotated = fs.x_rot[:entry.k]
		}
		quant.fitq_quantize_a8(rotated, fs.a_q[:entry.k], fs.a_blocks[:n_blocks], block_size)
		out_buf := dst[:entry.n]
		if entry.rot_out > 1 {
			out_buf = fs.y_tmp[:entry.n]
		}
		weighted_sum_a: f32
		for b in 0 ..< n_blocks {
			weighted_sum_a += fs.a_blocks[b].scale * f32(fs.a_blocks[b].sum)
		}
		centre_term := f32(128.0) * weighted_sum_a
		for r in 0 ..< entry.n {
			row_off := r * entry.k
			weighted_dot: f32
			for b in 0 ..< n_blocks {
				base := b * block_size
				acc: i32
				for c in 0 ..< block_size {
					acc += i32(entry.u8_data[row_off + base + c]) * i32(fs.a_q[base + c])
				}
				weighted_dot += fs.a_blocks[b].scale * f32(acc)
			}
			out_buf[r] = s_row[r] * (weighted_dot - centre_term)
		}
		if entry.rot_out > 1 {
			cpu.fitq_unrotate_out(dst[:entry.n], out_buf, entry.n, entry.rot_out, out_signs, fs.sign_scratch)
		}
	}
}

// qwen4_fitq_reorder_v_heads reorders V-head slices from original grouped order
// `[k_head, v_per_k, elem_stride]` to the tiled order `[v_per_k, k_head, elem_stride]`
// used by standard GGUF checkpoints and Ternshift's GDN kernels.
qwen4_fitq_reorder_v_heads :: proc "contextless" (dst, src: []f32, nk, nv, elem_stride: int) {
	r := nv / nk
	out_idx := 0
	for j in 0 ..< r {
		for i in 0 ..< nk {
			src_idx := (i * r + j) * elem_stride
			copy(dst[out_idx : out_idx + elem_stride], src[src_idx : src_idx + elem_stride])
			out_idx += elem_stride
		}
	}
}

// qwen4_fitq_unreorder_v_heads is the inverse permutation of qwen4_fitq_reorder_v_heads:
// tiled order `[v_per_k, k_head, elem_stride]` back to grouped order `[k_head, v_per_k, elem_stride]`.
qwen4_fitq_unreorder_v_heads :: proc "contextless" (dst, src: []f32, nk, nv, elem_stride: int) {
	r := nv / nk
	src_idx := 0
	for j in 0 ..< r {
		for i in 0 ..< nk {
			dst_idx := (i * r + j) * elem_stride
			copy(dst[dst_idx : dst_idx + elem_stride], src[src_idx : src_idx + elem_stride])
			src_idx += elem_stride
		}
	}
}

@(private)
qwen4_weights_load_fitq :: proc(
	file: ^gguf.File,
	built: ^Qwen4_Weights,
	options: Qwen4_Load_Options,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	_ = options
	built.is_fitq = true
	built.fitq_owned_f32 = make([dynamic][]f32, 0, 512, allocator, loc)

	idx, idx_err := fitq_index_build(file, allocator, loc)
	if idx_err != .None {
		return .Invalid_Metadata
	}
	built.fitq = idx

	cfg := &built.cfg
	emb := cfg.embedding_length
	streams := cfg.hc_count * emb
	low_rank := cfg.hc_low_rank

	built.fitq_token_embd = qwen4_fitq_require_entry(&built.fitq, "token_embd.weight", .Int8row) or_return
	if built.fitq_token_embd.n != cfg.vocab_size || built.fitq_token_embd.k != emb {
		return .Invalid_Tensor_Shape
	}
	built.fitq_output = qwen4_fitq_require_entry(&built.fitq, "output.weight", .Packed) or_return
	if built.fitq_output.n != cfg.vocab_size || built.fitq_output.k != emb {
		return .Invalid_Tensor_Shape
	}
	built.output_hc_norm = qwen4_fitq_widen_f32(built, "output_hc.hc_norm.weight", 1, streams, 1.0, allocator, loc) or_return
	built.output_hc_down = qwen4_fitq_exact_view(&built.fitq, "output_hc.input_mix_weight_down.weight", low_rank, streams) or_return
	built.output_hc_up = qwen4_fitq_exact_view(&built.fitq, "output_hc.input_mix_weight_up.weight", streams, low_rank) or_return

	blocks, blocks_err := make([]Qwen4_Block_Weights, cfg.trunk_block_count, allocator, loc)
	if blocks_err != nil {
		return .Out_Of_Memory
	}
	built.blocks = blocks

	for layer in 0 ..< cfg.trunk_block_count {
		qwen4_fitq_load_block(built, layer, &built.blocks[layer], allocator, loc) or_return
	}

	loaded_ple := 0
	ple_table, ple_err := qwen4_cold_ref(file, QWEN4_PLE_TABLE_NAME, cfg.ple.embedding_length, 0, &loaded_ple)
	if ple_err != .None {
		return ple_err
	}
	if ple_table.cols != cfg.ple.embedding_length ||
	   ple_table.row_bytes != tensor.dtype_byte_size(ple_table.dtype, cfg.ple.embedding_length) {
		return .Invalid_Cold_Tensor
	}
	built.ple_table = ple_table
	built.tensor_count = gguf.tensor_count(file)
	return .None
}

@(private)
qwen4_fitq_load_block :: proc(
	built: ^Qwen4_Weights,
	layer: int,
	out: ^Qwen4_Block_Weights,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	cfg := &built.cfg
	emb := cfg.embedding_length
	streams := cfg.hc_count * emb
	low_rank := cfg.hc_low_rank
	exp := cfg.expert_count
	ff := cfg.expert_ff_len
	sh_ff := cfg.shared_ff_len

	out.kind = qwen4_block_kind(cfg, layer)

	buf: [QWEN4_TENSOR_NAME_BYTES]u8
	name := proc(b: []u8, l: int, suffix: string) -> string {
		return fmt.bprintf(b, "blk.%d.%s", l, suffix)
	}

	out.ffn_gate_inp = qwen4_fitq_widen_f32(built, name(buf[:], layer, "mlp.gate.weight"), exp, emb, 0.0, allocator, loc) or_return
	out.ffn_gate_inp_shexp = qwen4_fitq_widen_f32(built, name(buf[:], layer, "mlp.shared_expert_gate.weight"), 1, emb, 0.0, allocator, loc) or_return

	experts, exp_err := make([]Fitq_Expert_Pair, exp, allocator, loc)
	if exp_err != nil {
		return .Out_Of_Memory
	}
	out.fitq_experts = experts
	for e in 0 ..< exp {
		gu_name := fmt.bprintf(buf[:], "blk.%d.mlp.experts.%d.gate_up", layer, e)
		gu := qwen4_fitq_require_quant(&built.fitq, gu_name, 2 * ff, emb) or_return
		dn_name := fmt.bprintf(buf[:], "blk.%d.mlp.experts.%d.down", layer, e)
		dn := qwen4_fitq_require_quant(&built.fitq, dn_name, emb, ff) or_return
		out.fitq_experts[e] = {gate_up = gu, down = dn}
	}

	out.fitq_ffn_gate_shexp = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp.shared_expert.gate_proj.weight"), sh_ff, emb) or_return
	out.fitq_ffn_up_shexp = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp.shared_expert.up_proj.weight"), sh_ff, emb) or_return
	out.fitq_ffn_down_shexp = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp.shared_expert.down_proj.weight"), emb, sh_ff) or_return

	out.hc_attn_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "attn_hyper_connection.hc_norm.weight"), 1, streams, 1.0, allocator, loc) or_return
	out.hc_attn_inject = qwen4_fitq_exact_view(&built.fitq, name(buf[:], layer, "attn_hyper_connection.block_inject_weight.weight"), cfg.hc_count, streams) or_return
	out.fitq_hc_attn_down = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "attn_hyper_connection.input_mix_weight_down.weight"), low_rank, streams) or_return
	out.fitq_hc_attn_up = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "attn_hyper_connection.input_mix_weight_up.weight"), streams, low_rank) or_return

	out.hc_ffn_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "mlp_hyper_connection.hc_norm.weight"), 1, streams, 1.0, allocator, loc) or_return
	out.hc_ffn_inject = qwen4_fitq_exact_view(&built.fitq, name(buf[:], layer, "mlp_hyper_connection.block_inject_weight.weight"), cfg.hc_count, streams) or_return
	out.fitq_hc_ffn_down = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp_hyper_connection.input_mix_weight_down.weight"), low_rank, streams) or_return
	out.fitq_hc_ffn_up = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "mlp_hyper_connection.input_mix_weight_up.weight"), streams, low_rank) or_return

	switch out.kind {
	case .Recurrent:
		qwen4_fitq_load_recurrent(built, layer, out, allocator, loc) or_return
	case .Full_Attention, .Mtp:
		qwen4_fitq_load_full(built, layer, out, allocator, loc) or_return
	}

	for ple_layer in cfg.ple.layers {
		if int(ple_layer) == layer {
			out.fitq_ple_key = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "ple.key_proj.weight"), streams, emb) or_return
			out.fitq_ple_value = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "ple.value_proj.weight"), emb, emb) or_return
			out.ple_conv1d = qwen4_fitq_exact_view(&built.fitq, name(buf[:], layer, "ple.conv1d.weight"), streams, cfg.ple.conv_kernel) or_return
			out.ple_norm_key = qwen4_fitq_widen_f32(built, name(buf[:], layer, "ple.norm_key.weight"), 1, streams, 1.0, allocator, loc) or_return
			out.ple_norm_query = qwen4_fitq_widen_f32(built, name(buf[:], layer, "ple.norm_query.weight"), 1, streams, 1.0, allocator, loc) or_return
			out.ple_norm_conv = qwen4_fitq_widen_f32(built, name(buf[:], layer, "ple.norm_conv.weight"), 1, streams, 1.0, allocator, loc) or_return
			out.has_ple = true
		}
	}
	return .None
}

@(private)
qwen4_fitq_load_recurrent :: proc(
	built: ^Qwen4_Weights,
	layer: int,
	out: ^Qwen4_Block_Weights,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	cfg := &built.cfg
	emb := cfg.embedding_length
	nk := cfg.head_count
	nv := cfg.ssm_time_step_rank
	sd := cfg.ssm_state_size
	qk_dim := 2 * nk * sd
	v_dim := nv * sd
	conv_ch := qk_dim + v_dim
	ks := cfg.ssm_conv_kernel

	buf: [QWEN4_TENSOR_NAME_BYTES]u8
	name := proc(b: []u8, l: int, suffix: string) -> string {
		return fmt.bprintf(b, "blk.%d.%s", l, suffix)
	}

	out.fitq_attn_qkv = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "linear_attn.in_proj_qkv.weight"), qk_dim + v_dim, emb) or_return
	out.fitq_attn_z = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "linear_attn.in_proj_z.weight"), v_dim, emb) or_return
	out.fitq_ssm_out = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "linear_attn.out_proj.weight"), emb, v_dim) or_return

	// linear_attn.norm.weight has NO +1 offset in Qwen4 checkpoints.
	out.ssm_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "linear_attn.norm.weight"), 1, sd, 0.0, allocator, loc) or_return

	// ssm_a = reorder_v(-exp(A_log))
	a_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.A_log"), nv, 0.0, allocator, loc) or_return
	a_dst, a_err := qwen4_fitq_alloc_f32(built, nv, allocator, loc)
	if a_err != .None {
		return a_err
	}
	for i in 0 ..< nv {
		a_raw[i] = -math.exp_f32(a_raw[i])
	}
	qwen4_fitq_reorder_v_heads(a_dst, a_raw, nk, nv, 1)
	out.ssm_a = qwen4_fitq_f32_view(a_dst, 1, nv)

	// ssm_dt.bias = reorder_v(dt_bias)
	dt_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.dt_bias"), nv, 0.0, allocator, loc) or_return
	dt_dst, dt_err := qwen4_fitq_alloc_f32(built, nv, allocator, loc)
	if dt_err != .None {
		return dt_err
	}
	qwen4_fitq_reorder_v_heads(dt_dst, dt_raw, nk, nv, 1)
	out.ssm_dt_bias = qwen4_fitq_f32_view(dt_dst, 1, nv)

	// ssm_conv1d: keep Q/K channels, reorder V channels.
	conv_n := conv_ch * ks
	conv_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.conv1d.weight"), conv_n, 0.0, allocator, loc) or_return
	conv_dst, conv_err := qwen4_fitq_alloc_f32(built, conv_n, allocator, loc)
	if conv_err != .None {
		return conv_err
	}
	qk_elems := qk_dim * ks
	copy(conv_dst[:qk_elems], conv_raw[:qk_elems])
	qwen4_fitq_reorder_v_heads(conv_dst[qk_elems:], conv_raw[qk_elems:], nk, nv, sd * ks)
	out.ssm_conv1d = qwen4_fitq_f32_view(conv_dst, conv_ch, ks)

	// ssm_beta_alpha = [reorder_v(in_proj_b); reorder_v(in_proj_a)]
	ba_n := 2 * nv * emb
	ba_dst, ba_err := qwen4_fitq_alloc_f32(built, ba_n, allocator, loc)
	if ba_err != .None {
		return ba_err
	}
	b_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.in_proj_b.weight"), nv * emb, 0.0, allocator, loc) or_return
	a_proj_raw := qwen4_fitq_widen_f32_slice(built, name(buf[:], layer, "linear_attn.in_proj_a.weight"), nv * emb, 0.0, allocator, loc) or_return
	qwen4_fitq_reorder_v_heads(ba_dst[:nv * emb], b_raw, nk, nv, emb)
	qwen4_fitq_reorder_v_heads(ba_dst[nv * emb:], a_proj_raw, nk, nv, emb)
	out.ssm_beta_alpha = qwen4_fitq_f32_view(ba_dst, 2 * nv, emb)
	return .None
}

@(private)
qwen4_fitq_load_full :: proc(
	built: ^Qwen4_Weights,
	layer: int,
	out: ^Qwen4_Block_Weights,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	cfg := &built.cfg
	emb := cfg.embedding_length
	kd := cfg.key_length
	kv_dim := cfg.head_count_kv * kd
	q_dim := 2 * cfg.head_count * kd
	o_dim := cfg.head_count * kd
	idx_q := cfg.indexer_head_count * cfg.indexer_key_length
	idx_k := cfg.indexer_key_length

	buf: [QWEN4_TENSOR_NAME_BYTES]u8
	name := proc(b: []u8, l: int, suffix: string) -> string {
		return fmt.bprintf(b, "blk.%d.%s", l, suffix)
	}

	out.fitq_attn_q = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.q_proj.weight"), q_dim, emb) or_return
	out.fitq_attn_k = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.k_proj.weight"), kv_dim, emb) or_return
	out.fitq_attn_v = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.v_proj.weight"), kv_dim, emb) or_return
	out.fitq_attn_output = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.o_proj.weight"), emb, o_dim) or_return
	out.fitq_indexer_qk = qwen4_fitq_require_quant(&built.fitq, name(buf[:], layer, "self_attn.indexer.index_qk_proj.weight"), idx_q + idx_k, emb) or_return

	out.attn_q_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "self_attn.q_norm.weight"), 1, kd, 1.0, allocator, loc) or_return
	out.attn_k_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "self_attn.k_norm.weight"), 1, kd, 1.0, allocator, loc) or_return
	out.indexer_q_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "self_attn.indexer.q_layernorm.weight"), 1, idx_k, 1.0, allocator, loc) or_return
	out.indexer_k_norm = qwen4_fitq_widen_f32(built, name(buf[:], layer, "self_attn.indexer.k_layernorm.weight"), 1, idx_k, 1.0, allocator, loc) or_return
	return .None
}

@(private)
qwen4_fitq_require_entry :: proc(idx: ^Fitq_Index, name: string, kind: Fitq_Entry_Kind) -> (^Fitq_Entry, Qwen4_Error) {
	entry, _, ok := fitq_index_lookup(idx, name)
	if !ok {
		return nil, .Missing_Tensor
	}
	if entry.kind != kind {
		return nil, .Invalid_Tensor_Type
	}
	return entry, .None
}

@(private)
qwen4_fitq_require_quant :: proc(idx: ^Fitq_Index, name: string, rows, cols: int) -> (^Fitq_Entry, Qwen4_Error) {
	entry, _, ok := fitq_index_lookup(idx, name)
	if !ok {
		return nil, .Missing_Tensor
	}
	if entry.kind != .Packed && entry.kind != .Plain8 {
		return nil, .Invalid_Tensor_Type
	}
	if entry.n != rows || entry.k != cols {
		return nil, .Invalid_Tensor_Shape
	}
	return entry, .None
}

@(private)
qwen4_fitq_exact_view :: proc(idx: ^Fitq_Index, name: string, rows, cols: int) -> (Tensor_View, Qwen4_Error) {
	entry, err := qwen4_fitq_require_entry(idx, name, .Exact)
	if err != .None {
		return {}, err
	}
	if len(entry.data) == 0 || entry.info == nil {
		return {}, .Missing_Tensor
	}
	if entry.n != rows || entry.k != cols {
		return {}, .Invalid_Tensor_Shape
	}
	return Tensor_View{
		info  = entry.info,
		data  = entry.data,
		dtype = entry.dtype,
		rows  = rows,
		cols  = cols,
	}, .None
}

@(private)
qwen4_fitq_alloc_f32 :: proc(
	built: ^Qwen4_Weights,
	count: int,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> ([]f32, Qwen4_Error) {
	buf, alloc_err := make([]f32, count, allocator, loc)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	append(&built.fitq_owned_f32, buf)
	return buf, .None
}

@(private)
qwen4_fitq_f32_view :: proc(vals: []f32, rows, cols: int) -> Tensor_View {
	raw := (cast([^]u8)raw_data(vals))[:len(vals) * size_of(f32)]
	return Tensor_View{
		info  = nil,
		data  = raw,
		dtype = .F32,
		rows  = rows,
		cols  = cols,
	}
}

@(private)
qwen4_fitq_widen_f32_slice :: proc(
	built: ^Qwen4_Weights,
	name: string,
	count: int,
	offset: f32,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> ([]f32, Qwen4_Error) {
	entry, err := qwen4_fitq_require_entry(&built.fitq, name, .Exact)
	if err != .None {
		return nil, err
	}
	dst, alloc_err := qwen4_fitq_alloc_f32(built, count, allocator, loc)
	if alloc_err != .None {
		return nil, alloc_err
	}
	#partial switch entry.dtype {
	case .F32:
		if len(entry.data) < count * 4 {
			return nil, .Invalid_Tensor_Shape
		}
		src := (cast([^]f32)raw_data(entry.data))[:count]
		for i in 0 ..< count {
			dst[i] = src[i] + offset
		}
	case .BF16:
		if len(entry.data) < count * 2 {
			return nil, .Invalid_Tensor_Shape
		}
		src := (cast([^]u16)raw_data(entry.data))[:count]
		for i in 0 ..< count {
			bits := u32(src[i]) << 16
			dst[i] = transmute(f32)bits + offset
		}
	case .F16:
		if len(entry.data) < count * 2 {
			return nil, .Invalid_Tensor_Shape
		}
		src := (cast([^]u16)raw_data(entry.data))[:count]
		for i in 0 ..< count {
			dst[i] = quant.f16_to_f32(src[i]) + offset
		}
	case:
		return nil, .Invalid_Tensor_Type
	}
	return dst, .None
}

@(private)
qwen4_fitq_widen_f32 :: proc(
	built: ^Qwen4_Weights,
	name: string,
	rows, cols: int,
	offset: f32,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (Tensor_View, Qwen4_Error) {
	vals, err := qwen4_fitq_widen_f32_slice(built, name, rows * cols, offset, allocator, loc)
	if err != .None {
		return {}, err
	}
	return qwen4_fitq_f32_view(vals, rows, cols), .None
}

@(private)
qwen4_fitq_widen_f32_idx :: proc(
	idx: ^Fitq_Index,
	owned: ^[dynamic][]f32,
	name: string,
	rows, cols: int,
	offset: f32,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (Tensor_View, Qwen4_Error) {
	entry, err := qwen4_fitq_require_entry(idx, name, .Exact)
	if err != .None {
		return {}, err
	}
	count := rows * cols
	dst, alloc_err := make([]f32, count, allocator, loc)
	if alloc_err != nil {
		return {}, .Out_Of_Memory
	}
	append(owned, dst)
	#partial switch entry.dtype {
	case .F32:
		if len(entry.data) < count * 4 {
			return {}, .Invalid_Tensor_Shape
		}
		src := (cast([^]f32)raw_data(entry.data))[:count]
		for i in 0 ..< count {
			dst[i] = src[i] + offset
		}
	case .BF16:
		if len(entry.data) < count * 2 {
			return {}, .Invalid_Tensor_Shape
		}
		src := (cast([^]u16)raw_data(entry.data))[:count]
		for i in 0 ..< count {
			bits := u32(src[i]) << 16
			dst[i] = transmute(f32)bits + offset
		}
	case .F16:
		if len(entry.data) < count * 2 {
			return {}, .Invalid_Tensor_Shape
		}
		src := (cast([^]u16)raw_data(entry.data))[:count]
		for i in 0 ..< count {
			dst[i] = quant.f16_to_f32(src[i]) + offset
		}
	case:
		return {}, .Invalid_Tensor_Type
	}
	return qwen4_fitq_f32_view(dst, rows, cols), .None
}

// qwen4_fitq_load_mtp_weights loads the FITQ 2.0 `mtp.*` tensors into `built`.
@(private)
qwen4_fitq_load_mtp_weights :: proc(
	file: ^gguf.File,
	built: ^Qwen4_Mtp_Weights,
	parent_fitq: ^Fitq_Index,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> Qwen4_Error {
	built.is_fitq = true
	built.fitq_allocator = allocator
	built.fitq_owned_f32 = make([dynamic][]f32, 0, 32, allocator, loc)
	if parent_fitq != nil {
		built.fitq_index = parent_fitq
	} else {
		idx, idx_err := fitq_index_build(file, allocator, loc)
		if idx_err != .None {
			return .Invalid_Metadata
		}
		built.fitq_owned_index = idx
		built.fitq_owns_index = true
	}
	idx := qwen4_mtp_fitq_index(built)
	cfg := &built.cfg
	emb := cfg.embedding_length
	streams := cfg.hc_count * emb
	low_rank := cfg.hc_low_rank
	exp := cfg.expert_count
	ff := cfg.expert_ff_len
	sh_ff := cfg.shared_ff_len
	kd := cfg.key_length
	kv_dim := cfg.head_count_kv * kd
	q_dim := 2 * cfg.head_count * kd
	o_dim := cfg.head_count * kd
	idx_q := cfg.indexer_head_count * cfg.indexer_key_length
	idx_k := cfg.indexer_key_length

	built.fitq_token_embd = qwen4_fitq_require_entry(idx, "token_embd.weight", .Int8row) or_return
	if built.fitq_token_embd.n != cfg.vocab_size || built.fitq_token_embd.k != emb {
		return .Invalid_Tensor_Shape
	}
	built.fitq_output = qwen4_fitq_require_entry(idx, "output.weight", .Packed) or_return
	if built.fitq_output.n != cfg.vocab_size || built.fitq_output.k != emb {
		return .Invalid_Tensor_Shape
	}

	built.fitq_fc_embedding = qwen4_fitq_require_quant(idx, "mtp.fc_embedding.weight", emb, emb) or_return
	built.fitq_fc_hidden = qwen4_fitq_exact_view(idx, "mtp.fc_hidden.weight", emb, emb) or_return
	built.fitq_hc_head_down = qwen4_fitq_require_quant(idx, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", low_rank, streams) or_return
	built.fitq_hc_head_up = qwen4_fitq_require_quant(idx, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", streams, low_rank) or_return

	out := &built.block
	out.kind = .Mtp
	out.has_mtp = true
	owned := &built.fitq_owned_f32
	out.nextn_enorm = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.pre_fc_norm_embedding.weight", 1, emb, 1.0, allocator, loc) or_return
	out.nextn_hnorm = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.pre_fc_norm_hidden.weight", 1, streams, 1.0, allocator, loc) or_return
	out.nextn_hc_head_norm = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.hyper_connection_mixer.hc_norm.weight", 1, streams, 1.0, allocator, loc) or_return

	out.hc_attn_norm = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", 1, streams, 1.0, allocator, loc) or_return
	out.hc_attn_inject = qwen4_fitq_exact_view(idx, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", cfg.hc_count, streams) or_return
	out.fitq_hc_attn_down = qwen4_fitq_require_quant(idx, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", low_rank, streams) or_return
	out.fitq_hc_attn_up = qwen4_fitq_require_quant(idx, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", streams, low_rank) or_return

	out.hc_ffn_norm = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", 1, streams, 1.0, allocator, loc) or_return
	out.hc_ffn_inject = qwen4_fitq_exact_view(idx, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", cfg.hc_count, streams) or_return
	out.fitq_hc_ffn_down = qwen4_fitq_require_quant(idx, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", low_rank, streams) or_return
	out.fitq_hc_ffn_up = qwen4_fitq_require_quant(idx, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", streams, low_rank) or_return

	out.fitq_attn_q = qwen4_fitq_require_quant(idx, "mtp.layers.0.self_attn.q_proj.weight", q_dim, emb) or_return
	out.fitq_attn_k = qwen4_fitq_require_quant(idx, "mtp.layers.0.self_attn.k_proj.weight", kv_dim, emb) or_return
	out.fitq_attn_v = qwen4_fitq_require_quant(idx, "mtp.layers.0.self_attn.v_proj.weight", kv_dim, emb) or_return
	out.fitq_attn_output = qwen4_fitq_require_quant(idx, "mtp.layers.0.self_attn.o_proj.weight", emb, o_dim) or_return
	out.fitq_indexer_qk = qwen4_fitq_require_quant(idx, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", idx_q + idx_k, emb) or_return

	out.attn_q_norm = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.layers.0.self_attn.q_norm.weight", 1, kd, 1.0, allocator, loc) or_return
	out.attn_k_norm = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.layers.0.self_attn.k_norm.weight", 1, kd, 1.0, allocator, loc) or_return
	out.indexer_q_norm = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", 1, idx_k, 1.0, allocator, loc) or_return
	out.indexer_k_norm = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", 1, idx_k, 1.0, allocator, loc) or_return

	out.ffn_gate_inp = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.layers.0.mlp.gate.weight", exp, emb, 0.0, allocator, loc) or_return
	out.ffn_gate_inp_shexp = qwen4_fitq_widen_f32_idx(idx, owned, "mtp.layers.0.mlp.shared_expert_gate.weight", 1, emb, 0.0, allocator, loc) or_return

	experts, exp_err := make([]Fitq_Expert_Pair, exp, allocator, loc)
	if exp_err != nil {
		return .Out_Of_Memory
	}
	out.fitq_experts = experts
	buf: [QWEN4_TENSOR_NAME_BYTES]u8
	for e in 0 ..< exp {
		gu_name := fmt.bprintf(buf[:], "mtp.layers.0.mlp.experts.%d.gate_up", e)
		gu := qwen4_fitq_require_quant(idx, gu_name, 2 * ff, emb) or_return
		dn_name := fmt.bprintf(buf[:], "mtp.layers.0.mlp.experts.%d.down", e)
		dn := qwen4_fitq_require_quant(idx, dn_name, emb, ff) or_return
		out.fitq_experts[e] = {gate_up = gu, down = dn}
	}

	out.fitq_ffn_gate_shexp = qwen4_fitq_require_quant(idx, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", sh_ff, emb) or_return
	out.fitq_ffn_up_shexp = qwen4_fitq_require_quant(idx, "mtp.layers.0.mlp.shared_expert.up_proj.weight", sh_ff, emb) or_return
	out.fitq_ffn_down_shexp = qwen4_fitq_require_quant(idx, "mtp.layers.0.mlp.shared_expert.down_proj.weight", emb, sh_ff) or_return
	return .None
}
