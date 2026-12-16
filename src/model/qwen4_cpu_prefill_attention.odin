package model

import "core:math"
import cpu "../cpu"
import tensor "../tensor"

// Bound the widened prefix by the prefill chunk size. The final row sees the
// most complete pools, and the incomplete tail does not spend the pool budget.
@(private)
qwen4_cpu_prefill_attention_dense_eligible :: proc(cfg: ^Qwen4_Config, cells: int) -> bool {
	kpool := qwen4_state_compress_ratio(cfg)
	return cells <= QWEN4_CPU_PREFILL_ROWS && kpool > 1 && cells/kpool <= cfg.indexer_top_k/kpool
}

@(private)
Qwen4_Cpu_Prefill_Attention_Job :: struct {
	state:                                ^Qwen4_State,
	cfg:                                  ^Qwen4_Config,
	start_pos, rows, kpool:                int,
	out, query_gate, keys, values:         []f32,
	index_query, index_query_norm, pooled: []f32,
	packed_keys:                          []Qwen4_Attention_Key_Lanes,
}

@(private)
QWEN4_ATTENTION_SIMD_MIN_ROWS :: 32

@(private)
qwen4_attention_pack_keys :: proc(dst: []Qwen4_Attention_Key_Lanes, keys: []f32, kv_heads, head_dim: int) {
	stride := kv_heads*head_dim
	for tile in 0 ..< len(dst)/stride {
		base := tile*4*stride
		for offset in 0 ..< stride {
			dst[tile*stride+offset] = {
				keys[base+offset],
				keys[base+stride+offset],
				keys[base+2*stride+offset],
				keys[base+3*stride+offset],
			}
		}
	}
}

@(private)
qwen4_cpu_prefill_attention_dense :: proc(
	state: ^Qwen4_State,
	batch: ^Qwen4_Cpu_Prefill,
	block: ^Qwen4_Block_Weights,
	layer, start_pos: int,
	projected: Qwen4_Attention_Projected,
	out: []f32,
) -> bool {
	cfg := &state.cfg
	s := &state.scratch
	attention := &state.attention[layer]
	kv_width := qwen4_state_kv_dim(cfg)
	idx_width := qwen4_state_indexer_key_dim(cfg)
	out_width := len(s.attn_out)
	kpool := qwen4_state_compress_ratio(cfg)
	kv_count := (start_pos+batch.rows)*kv_width
	keys, values := projected.k, projected.v
	widened: []f32
	defer delete(widened, state.allocator)
	if start_pos > 0 {
		if kv_count > max(int)/size_of(f32)/2 {
			return false
		}
		buffer, alloc_err := make([]f32, 2*kv_count, state.allocator)
		if alloc_err != nil {
			return false
		}
		widened = buffer
		keys, values = widened[:kv_count], widened[kv_count:]
	}

	for row in 0 ..< batch.rows {
		pos := start_pos+row
		packed := qwen4_cpu_prefill_row(projected.q_packed, row, 2*out_width)
		key := qwen4_cpu_prefill_row(projected.k, row, kv_width)
		value := qwen4_cpu_prefill_row(projected.v, row, kv_width)
		qwen4_attention_prepare_qk(cfg, block, qwen4_rope_coords(state, pos), s.attn_q, s.attn_gate, packed, key)
		copy(packed[:out_width], s.attn_q)
		copy(packed[out_width:], s.attn_gate)
		qwen4_store_f16(attention.k[pos*kv_width:][:kv_width], key)
		qwen4_store_f16(attention.v[pos*kv_width:][:kv_width], value)
		qwen4_attention_store_index_key(
			state, block, attention, pos, kpool, qwen4_cpu_prefill_row(projected.idx_k, row, idx_width), true,
		)
	}
	qwen4_load_f16(keys, attention.k[:kv_count])
	qwen4_load_f16(values, attention.v[:kv_count])

	packed_keys: []Qwen4_Attention_Key_Lanes
	if batch.rows >= QWEN4_ATTENTION_SIMD_MIN_ROWS {
		packed, err := make([]Qwen4_Attention_Key_Lanes, (start_pos+batch.rows)/4*kv_width, state.allocator)
		if err == nil {
			packed_keys = packed
			qwen4_attention_pack_keys(packed_keys, keys, cfg.head_count_kv, cfg.key_length)
		}
	}
	defer delete(packed_keys, state.allocator)
	job := Qwen4_Cpu_Prefill_Attention_Job{
		state            = state,
		cfg              = cfg,
		start_pos        = start_pos,
		rows             = batch.rows,
		kpool            = kpool,
		out              = out,
		query_gate       = projected.q_packed,
		keys             = keys,
		values           = values,
		index_query      = projected.idx_q,
		index_query_norm = qwen4_f32_tensor(block.indexer_q_norm),
		pooled           = s.idx_pooled_f32,
		packed_keys      = packed_keys,
	}
	tensor.parallel_for(batch.pool, batch.rows, rawptr(&job), qwen4_cpu_prefill_attention_rows)
	return true
}

// Pair early and late rows so each contiguous worker range gets a mix of
// short and long contexts. The pool budget removes the need to rank scores.
// Still score complete pools to preserve QSA's exclusion of NaN and -Inf.
@(private)
qwen4_cpu_prefill_attention_rows :: proc(start, end, _: int, data: rawptr) {
	job := cast(^Qwen4_Cpu_Prefill_Attention_Job)data
	cfg := job.cfg
	out_width := cfg.head_count*cfg.key_length
	idx_query_width := qwen4_state_indexer_query_dim(cfg)
	scores: [QWEN4_CPU_PREFILL_ROWS]f32
	mask_buffer: [QWEN4_CPU_PREFILL_ROWS]bool
	for item in start ..< end {
		row := item/2 if item%2 == 0 else job.rows-1-item/2
		pos := job.start_pos+row
		cells := pos+1
		pools := cells/job.kpool
		mask: []bool
		if pools > 0 {
			query := qwen4_cpu_prefill_row(job.index_query, row, idx_query_width)
			qwen4_attention_prepare_index_query(cfg, job.index_query_norm, qwen4_rope_coords(job.state, pos), query)
			cpu.qwen4_qsa_scores(
				scores[:pools], query, job.pooled, nil, pools, cfg.indexer_head_count, cfg.indexer_key_length,
			)
			mask = qwen4_cpu_prefill_attention_mask(mask_buffer[:cells], scores[:pools], job.kpool)
		}
		packed := qwen4_cpu_prefill_row(job.query_gate, row, 2*out_width)
		out := qwen4_cpu_prefill_row(job.out, row, out_width)
		qwen4_attention_cells(
			out, packed[:out_width], scores[:cells], job.keys, job.values, mask, cells,
			cfg.head_count, cfg.head_count_kv, cfg.key_length, job.packed_keys,
		)
		cpu.qwen4_full_attention_apply_gate(out, packed[out_width:], cfg.head_count, cfg.key_length)
	}
}

@(private)
qwen4_cpu_prefill_attention_mask :: proc(mask: []bool, scores: []f32, kpool: int) -> []bool {
	for score in scores {
		if !(score > -math.INF_F32) {
			for &visible, cell in mask {
				pool := cell/kpool
				visible = pool == len(scores) || scores[pool] > -math.INF_F32
			}
			return mask
		}
	}
	return nil
}
