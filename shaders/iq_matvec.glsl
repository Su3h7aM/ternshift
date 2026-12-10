vec4 reduce_iq(vec4 totals, uint lanes_per_row) {
	[[unroll]] for (uint mask = 1u; mask < 64u; mask <<= 1u) {
		if (mask < lanes_per_row) totals += subgroupShuffleXor(totals, mask);
	}
	return totals;
}

void main() {
	uint lane = gl_SubgroupInvocationID;
	for (uint i = lane; i < iq_grid.length(); i += 64u) {
		iq_grid[i] = IQ_GRID[i];
	}
	barrier();

	uint lanes_per_row = 1u << params.lanes_per_row_log2;
	uint rows_per_wave = (64u >> params.lanes_per_row_log2) * ROWS_PER_LANE;
	uint wave_row = gl_WorkGroupID.x * rows_per_wave;
	uint row_base = wave_row + (lane >> params.lanes_per_row_log2) * ROWS_PER_LANE;
	uint units_per_row = params.k >> 5u;
	uint blocks_per_row = params.k >> 8u;
	uint lane_unit = lane & (lanes_per_row - 1u);

	uint weight_base = 0u;
	uint act_base = 0u;
#ifdef IQ_BATCHED_GATE_UP
	const Expert entry = table.entries[params.table_base + gl_WorkGroupID.y];
	weight_base = entry.gate * 16u;
	const uint up_base = entry.up * 16u;
	act_base = (entry.input_row * params.k) >> 2u;
	const uint out_base = entry.slot * params.out_stride;
	vec4 up_accumulators = vec4(0.0);
#elif defined(IQ_BATCHED_DOWN)
	const Expert entry = table.entries[params.table_base + gl_WorkGroupID.y];
	weight_base = entry.down * 16u;
	act_base = (entry.slot * params.act_stride) >> 2u;
	const uint out_base = entry.slot * params.out_stride;
#else
	const uint out_base = params.output_offset;
#endif

	uint rows[ROWS_PER_LANE];
	vec4 accumulators = vec4(0.0);
	[[unroll]] for (uint r = 0u; r < ROWS_PER_LANE; ++r) {
		rows[r] = min(row_base + r, params.n - 1u) * blocks_per_row;
	}

	for (uint unit = lane_unit; unit < units_per_row; unit += lanes_per_row) {
		uint block = unit >> 3u;
		uint ib32 = unit & 7u;
		uint x_base = act_base + unit * 8u;
		vec4 x[8];
		[[unroll]] for (uint chunk = 0u; chunk < 8u; ++chunk) {
			x[chunk] = activations.values[x_base + chunk];
		}

		[[unroll]] for (uint r = 0u; r < ROWS_PER_LANE; ++r) {
			const uint block_byte = (rows[r] + block) * IQ_BLOCK_BYTES;
			accumulators[r] = iq_dot(weight_base + block_byte, ib32, x, accumulators[r]);
#ifdef IQ_BATCHED_GATE_UP
			up_accumulators[r] = iq_dot(up_base + block_byte, ib32, x, up_accumulators[r]);
#endif
		}
	}

	vec4 totals = reduce_iq(vec4(0.0) + accumulators, lanes_per_row);
#ifdef IQ_BATCHED_GATE_UP
	vec4 up = reduce_iq(vec4(0.0) + up_accumulators, lanes_per_row);
	totals = (totals / (1.0 + exp(-totals))) * up;
#endif

	if (lane_unit == 0u) {
		[[unroll]] for (uint r = 0u; r < ROWS_PER_LANE; ++r) {
			const uint out_row = row_base + r;
			if (out_row < params.n) {
				output_data.values[out_base + out_row] = totals[r];
			}
		}
	}
}
