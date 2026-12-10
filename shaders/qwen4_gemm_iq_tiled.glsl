#define IQ_PREFILL_TILED
#define IQ_PREFILL_GEMM
#include "iq_matvec_bindings.glsl"

#define TILE_ROWS 128u
#define TILE_TOKENS 64u
#define ROW_SLOTS 17u
#define SLOTS_PER_GROUP 16u

shared vec2 tile_w[TILE_ROWS * ROW_SLOTS];
shared vec2 tile_x[TILE_TOKENS * ROW_SLOTS];

void iq_stage_pair(uint slot, float scale, vec4 low, vec4 high) {
	tile_w[slot] = scale * low.xy;
	tile_w[slot + 1u] = scale * low.zw;
	tile_w[slot + 2u] = scale * high.xy;
	tile_w[slot + 3u] = scale * high.zw;
}

void iq_stage_signed8(uint slot, float scale, uint g0, uint g1, uint signs) {
	vec4 low, high;
	unpack_signed8(g0, g1, signs, low, high);
	iq_stage_pair(slot, scale, low, high);
}

#if defined(IQ_TILED_IQ2_XXS)
#include "iq2_xxs_decode.glsl"
#elif defined(IQ_TILED_IQ2_XS)
#include "iq2_xs_decode.glsl"
#elif defined(IQ_TILED_IQ3_XXS)
#include "iq3_xxs_decode.glsl"
#elif defined(IQ_TILED_IQ1_S)
#include "iq1_s_decode.glsl"
#elif defined(IQ_TILED_IQ1_M)
#include "iq1_m_decode.glsl"
#endif

void main() {
	const uint tid = gl_LocalInvocationID.x;
	const uint row_group = tid & 15u;
	const uint token_group = tid >> 4u;
	const uint row_base = gl_WorkGroupID.x * TILE_ROWS;
	const uint token_base = gl_WorkGroupID.y * TILE_TOKENS;
	const uint group_count = params.cols >> 5u;
	const uint stage_row = row_base + tid;
	const uint stage_token = token_base + (tid >> 2u);
	const uint stage_quarter = tid & 3u;
	const uint x_base = stage_token * (params.cols >> 2u) + stage_quarter * 2u;
	const uint x_slot = (tid >> 2u) * ROW_SLOTS + stage_quarter * 4u;

	for (uint i = tid; i < iq_grid.length(); i += 256u) {
		iq_grid[i] = IQ_GRID[i];
	}

	float acc[8][4];
	[[unroll]] for (int i = 0; i < 8; ++i) {
		[[unroll]] for (int j = 0; j < 4; ++j) {
			acc[i][j] = 0.0;
		}
	}

	for (uint group = 0u; group < group_count; ++group) {
		barrier();
		if (tid < TILE_ROWS) {
			uint slot = tid * ROW_SLOTS;
			if (stage_row < params.rows) {
				uint block = stage_row * (params.cols >> 8u) + (group >> 3u);
				iq_stage(block * IQ_BLOCK_BYTES, group & 7u, slot);
			} else {
				[[unroll]] for (uint kstep = 0u; kstep < SLOTS_PER_GROUP; ++kstep) {
					tile_w[slot + kstep] = vec2(0.0);
				}
			}
		}

		vec4 x_a = vec4(0.0);
		vec4 x_b = vec4(0.0);
		if (stage_token < params.tokens) {
			uint index = x_base + group * 8u;
			x_a = activations.values[index];
			x_b = activations.values[index + 1u];
		}
		tile_x[x_slot] = x_a.xy;
		tile_x[x_slot + 1u] = x_a.zw;
		tile_x[x_slot + 2u] = x_b.xy;
		tile_x[x_slot + 3u] = x_b.zw;
		barrier();

#include "qwen4_gemm_accumulate_128x64.glsl"
	}

	[[unroll]] for (int i = 0; i < 8; ++i) {
		const uint out_row = row_base + row_group + uint(i) * 16u;
		if (out_row >= params.rows) continue;
		[[unroll]] for (int j = 0; j < 4; ++j) {
			const uint out_token = token_base + token_group + uint(j) * 16u;
			if (out_token < params.tokens) {
				output_data.values[out_token * params.rows + out_row] = acc[i][j];
			}
		}
	}
}
