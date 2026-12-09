layout(local_size_x = 64) in;
#ifdef TERNSHIFT_PORTABLE
#include "workgroup_subgroups.glsl"
#endif

layout(std430, binding = 1) readonly buffer Activations {
	vec4 values[];
} activations;

layout(std430, binding = 2) writeonly buffer Output {
	float values[];
} output_data;

layout(push_constant) uniform Params {
	uint n;
	uint k;
	uint output_offset;
	uint lanes_per_row_log2;
	uint m;
	uint x_offset;
} params;

#define ROWS_PER_LANE 4u

#if defined(QWEN4_GEMV_M_Q8_0)
#define UNIT_VECTORS 8u
layout(std430, binding = 0) readonly buffer Weights {
	uint words[];
} weight_data;

vec4 unpack_i8x4(uint packed) {
	return vec4(
		float(int(packed << 24u) >> 24),
		float(int(packed << 16u) >> 24),
		float(int(packed << 8u) >> 24),
		float(int(packed) >> 24));
}

float decode_unit(uint row, uint unit, uint units_per_row, out vec4 weights[UNIT_VECTORS]) {
	uint block_byte = (row * units_per_row + unit) * 34u;
	uint word_base = block_byte >> 2u;
	uint scale_shift = (block_byte & 2u) * 8u;
	uint payload_shift = 16u - scale_shift;
	uint carry_mask = 0xffffu >> scale_shift;
	uint prev = weight_data.words[word_base];
	float scale = unpackHalf2x16(prev >> scale_shift).x;
	[[unroll]] for (uint chunk = 0u; chunk < UNIT_VECTORS; ++chunk) {
		uint next = weight_data.words[word_base + chunk + 1u];
		weights[chunk] = unpack_i8x4(((prev >> 16u) & carry_mask) | (next << payload_shift));
		prev = next;
	}
	return scale;
}

float fold_unit(vec4 weights[UNIT_VECTORS], float scale, uint x_base, float acc) {
	float block_dot = 0.0;
	[[unroll]] for (uint chunk = 0u; chunk < UNIT_VECTORS; ++chunk) {
		block_dot += dot(weights[chunk], activations.values[x_base + chunk]);
	}
	return fma(scale, block_dot, acc);
}
#elif defined(QWEN4_GEMV_M_BF16)
#define UNIT_VECTORS 2u
layout(std430, binding = 0) readonly buffer Weights {
	uvec4 vectors[];
} weight_data;

float decode_unit(uint row, uint unit, uint units_per_row, out vec4 weights[UNIT_VECTORS]) {
	uvec4 packed = weight_data.vectors[row * units_per_row + unit];
	weights[0] = uintBitsToFloat(uvec4(packed.x << 16u, packed.x & 0xffff0000u,
		packed.y << 16u, packed.y & 0xffff0000u));
	weights[1] = uintBitsToFloat(uvec4(packed.z << 16u, packed.z & 0xffff0000u,
		packed.w << 16u, packed.w & 0xffff0000u));
	return 1.0;
}

float fold_unit(vec4 weights[UNIT_VECTORS], float scale, uint x_base, float acc) {
	float block_dot = 0.0;
	[[unroll]] for (uint chunk = 0u; chunk < UNIT_VECTORS; ++chunk) {
		vec4 x = activations.values[x_base + chunk];
		block_dot = fma(weights[chunk].x, x.x, block_dot);
		block_dot = fma(weights[chunk].y, x.y, block_dot);
		block_dot = fma(weights[chunk].z, x.z, block_dot);
		block_dot = fma(weights[chunk].w, x.w, block_dot);
	}
	return acc + block_dot;
}
#elif defined(QWEN4_GEMV_M_IQ4_XS)
#define UNIT_VECTORS 8u
layout(std430, binding = 0) readonly buffer Weights {
	uvec2 vectors[];
} weight_data;

const float IQ4_VALUES[16] = float[16](
	-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
	1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
shared float iq4_lookup_table[16];

vec4 lookup_iq4(uint packed) {
	return vec4(
		iq4_lookup_table[packed & 0xfu],
		iq4_lookup_table[(packed >> 8u) & 0xfu],
		iq4_lookup_table[(packed >> 16u) & 0xfu],
		iq4_lookup_table[(packed >> 24u) & 0xfu]);
}

float decode_unit(uint row, uint unit, uint units_per_row, out vec4 weights[UNIT_VECTORS]) {
	uint group = unit & 7u;
	uint block_base = ((row * units_per_row + unit) >> 3u) * 17u;
	uvec2 header = weight_data.vectors[block_base];
	float d = unpackHalf2x16(header.x).x;
	uint scale_l = (header.y >> (group * 4u)) & 0xfu;
	uint scale_h = (header.x >> (16u + group * 2u)) & 3u;
	uvec2 q0 = weight_data.vectors[block_base + 1u + group * 2u];
	uvec2 q1 = weight_data.vectors[block_base + 2u + group * 2u];
	uvec4 packed = uvec4(q0, q1);
	[[unroll]] for (uint chunk = 0u; chunk < 4u; ++chunk) {
		weights[chunk] = lookup_iq4(packed[chunk]);
		weights[chunk + 4u] = lookup_iq4(packed[chunk] >> 4u);
	}
	return d * float(int(scale_l | (scale_h << 4u)) - 32);
}

float fold_unit(vec4 weights[UNIT_VECTORS], float scale, uint x_base, float acc) {
	[[unroll]] for (uint chunk = 0u; chunk < 4u; ++chunk) {
		float pair_dot = dot(weights[chunk], activations.values[x_base + chunk])
			+ dot(weights[chunk + 4u], activations.values[x_base + chunk + 4u]);
		acc = fma(scale, pair_dot, acc);
	}
	return acc;
}
#endif

void store_token(vec4 total, uint token, uint row_base, uint lane_unit, uint lanes_per_row) {
	total = vec4(0.0) + total;
	if (lanes_per_row > 1u) total += subgroupShuffleXor(total, 1u);
	if (lanes_per_row > 2u) total += subgroupShuffleXor(total, 2u);
	if (lanes_per_row > 4u) total += subgroupShuffleXor(total, 4u);
	if (lanes_per_row > 8u) total += subgroupShuffleXor(total, 8u);
	if (lanes_per_row > 16u) total += subgroupShuffleXor(total, 16u);
	if (lanes_per_row > 32u) total += subgroupShuffleXor(total, 32u);
	if (lane_unit == 0u) {
		[[unroll]] for (uint row = 0u; row < ROWS_PER_LANE; ++row) {
			if (row_base + row < params.n) {
				output_data.values[params.output_offset + token * params.n + row_base + row] = total[row];
			}
		}
	}
}

#define FOR_EACH_TOKEN(OP, ROW) \
	OP(0, ROW) OP(1, ROW) OP(2, ROW) OP(3, ROW) \
	OP(4, ROW) OP(5, ROW) OP(6, ROW) OP(7, ROW)
#define INIT_TOKEN(TOKEN, ROW) vec4 acc##TOKEN = vec4(0.0);
#define FOLD_TOKEN(TOKEN, ROW) \
	if (uint(TOKEN) < params.m) { \
		acc##TOKEN[ROW] = fold_unit(weights, scale, x_base + uint(TOKEN) * x_stride, acc##TOKEN[ROW]); \
	}
#define FOLD_ROW(ROW) \
	if (row_base + uint(ROW) < params.n) { \
		vec4 weights[UNIT_VECTORS]; \
		float scale = decode_unit(row_base + uint(ROW), unit, units_per_row, weights); \
		FOR_EACH_TOKEN(FOLD_TOKEN, ROW) \
	}
#define STORE_TOKEN(TOKEN, ROW) \
	if (uint(TOKEN) < params.m) { \
		store_token(acc##TOKEN, uint(TOKEN), row_base, lane_unit, lanes_per_row); \
	}

void main() {
	uint lane = gl_SubgroupInvocationID;
#ifdef QWEN4_GEMV_M_IQ4_XS
	if (lane < 16u) {
		iq4_lookup_table[lane] = IQ4_VALUES[lane];
	}
	barrier();
#endif
	uint lanes_per_row = 1u << params.lanes_per_row_log2;
	uint rows_per_group = (64u >> params.lanes_per_row_log2) * ROWS_PER_LANE;
	uint row_base = gl_WorkGroupID.x * rows_per_group + (lane >> params.lanes_per_row_log2) * ROWS_PER_LANE;
	uint lane_unit = lane & (lanes_per_row - 1u);
	uint x_stride = params.k >> 2u;
	uint units_per_row = x_stride / UNIT_VECTORS;

	FOR_EACH_TOKEN(INIT_TOKEN, 0)
	for (uint unit = lane_unit; unit < units_per_row; unit += lanes_per_row) {
		uint x_base = params.x_offset + unit * UNIT_VECTORS;
		FOLD_ROW(0)
		FOLD_ROW(1)
		FOLD_ROW(2)
		FOLD_ROW(3)
	}
	FOR_EACH_TOKEN(STORE_TOKEN, 0)
}
