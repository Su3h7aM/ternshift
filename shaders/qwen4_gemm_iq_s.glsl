#define IQ_PREFILL_GEMM
#include "iq_matvec_bindings.glsl"
#ifdef QWEN4_IQ2_S_BATCH
#include "iq2_s_decode.glsl"
#else
#include "iq3_s_decode.glsl"
#endif

shared vec4 partials[64];

void main() {
	uint lane = gl_LocalInvocationID.x;
	for (uint i = lane; i < iq_grid.length(); i += 64u) {
		iq_grid[i] = IQ_GRID[i];
	}
	barrier();
	uint row = gl_WorkGroupID.x;
	uint first_token = gl_WorkGroupID.y * 4u;
	uint blocks_per_row = params.cols >> 8u;
	vec4 totals = vec4(0.0);
	for (uint unit = lane; unit < params.cols / 32u; unit += 64u) {
		uint block = unit >> 3u;
		uint group = unit & 7u;
		uint base = (row * blocks_per_row + block) * IQ_BLOCK_BYTES;
#ifdef QWEN4_IQ2_S_BATCH
		float d = unpackHalf2x16(read_u16(base)).x;
		uint q0 = read_u32(base + 2u + group * 4u);
		uint signs4 = read_u32(base + 34u + group * 4u);
		uint qh = read_u8(base + 66u + group);
		uint scale_byte = read_u8(base + 74u + group);
		vec4 sums0 = vec4(0.0);
		vec4 sums1 = vec4(0.0);
#else
		float d = unpackHalf2x16(read_u16(base)).x;
		uint q0 = read_u32(base + 2u + group * 8u);
		uint q1 = read_u32(base + 6u + group * 8u);
		uint qh = read_u8(base + 66u + group);
		uint signs4 = read_u32(base + 74u + group * 4u);
		uint scale_byte = read_u8(base + 106u + (group >> 1u));
		uint scale = (scale_byte >> (4u * (group & 1u))) & 15u;
		vec4 sums = vec4(0.0);
#endif
		for (uint part = 0u; part < 4u; ++part) {
#ifdef QWEN4_IQ2_S_BATCH
			uint idx = ((q0 >> (8u * part)) & 255u) | ((qh << (8u - 2u * part)) & 768u);
			uint g0 = iq_grid[2u * idx];
			uint g1 = iq_grid[2u * idx + 1u];
#else
			uint qw = part < 2u ? q0 : q1;
			uint shift = (part & 1u) * 16u;
			uint idx0 = ((qw >> shift) & 255u) | ((qh << (8u - 2u * part)) & 256u);
			uint idx1 = ((qw >> (shift + 8u)) & 255u) | ((qh << (7u - 2u * part)) & 256u);
			uint g0 = iq_grid[idx0];
			uint g1 = iq_grid[idx1];
#endif
			uint signs = (signs4 >> (8u * part)) & 255u;
			for (uint token = 0u; token < 4u; ++token) {
				if (first_token + token < params.tokens) {
					uint xbase = (first_token + token) * (params.cols / 4u) + unit * 8u + part * 2u;
					float product = dot_signed8(g0, g1, signs, activations.values[xbase], activations.values[xbase + 1u]);
#ifdef QWEN4_IQ2_S_BATCH
					if (part < 2u) sums0[token] += product; else sums1[token] += product;
#else
					sums[token] += product;
#endif
				}
			}
		}
#ifdef QWEN4_IQ2_S_BATCH
		totals = fma(vec4(d * (0.5 + float(scale_byte & 15u)) * 0.25), sums0, totals);
		totals = fma(vec4(d * (0.5 + float(scale_byte >> 4u)) * 0.25), sums1, totals);
#else
		totals = fma(vec4(d * float(1u + 2u * scale)), sums, totals);
#endif
	}
	partials[lane] = totals;
	barrier();
	for (uint step = 32u; step > 0u; step >>= 1u) {
		if (lane < step) partials[lane] += partials[lane + step];
		barrier();
	}
	if (lane == 0u) {
		for (uint token = 0u; token < 4u && first_token + token < params.tokens; ++token) {
			output_data.values[(first_token + token) * params.rows + row] = partials[0][token];
		}
	}
}
