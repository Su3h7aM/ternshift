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

// Four rows per lane match the single-vector GEMV dispatch geometry.
// Top-level specialization over tm in {1, 2, 3, 4, 5} eliminates every
// per-token branch inside the K loop so the compiler batches weight and
// activation loads into wide VMEM clauses with high Wave64 occupancy.
#define ROWS_PER_LANE 4u

void store_pair(vec2 total, uint token, uint r0, uint lane_unit, uint lanes_per_row) {
	if (lanes_per_row > 1u) total += subgroupShuffleXor(total, 1u);
	if (lanes_per_row > 2u) total += subgroupShuffleXor(total, 2u);
	if (lanes_per_row > 4u) total += subgroupShuffleXor(total, 4u);
	if (lanes_per_row > 8u) total += subgroupShuffleXor(total, 8u);
	if (lanes_per_row > 16u) total += subgroupShuffleXor(total, 16u);
	if (lanes_per_row > 32u) total += subgroupShuffleXor(total, 32u);
	if (lane_unit == 0u) {
		uint base = params.output_offset + token * params.n + r0;
		if (r0 < params.n) {
			output_data.values[base] = total.x;
		}
		if (r0 + 1u < params.n) {
			output_data.values[base + 1u] = total.y;
		}
	}
}

#define DECL_ACC_1 float a00 = 0.0; float a10 = 0.0;
#define DECL_ACC_2 DECL_ACC_1 float a01 = 0.0; float a11 = 0.0;
#define DECL_ACC_3 DECL_ACC_2 float a02 = 0.0; float a12 = 0.0;
#define DECL_ACC_4 DECL_ACC_3 float a03 = 0.0; float a13 = 0.0;
#define DECL_ACC_5 DECL_ACC_4 float a04 = 0.0; float a14 = 0.0;

#define FOLD_1(W0, W1, XB, XS) \
	{ \
		vec4 x0 = activations.values[(XB)]; \
		a00 += dot((W0), x0); a10 += dot((W1), x0); \
	}
#define FOLD_2(W0, W1, XB, XS) \
	{ \
		vec4 x0 = activations.values[(XB)]; \
		vec4 x1 = activations.values[(XB) + (XS)]; \
		a00 += dot((W0), x0); a10 += dot((W1), x0); \
		a01 += dot((W0), x1); a11 += dot((W1), x1); \
	}
#define FOLD_3(W0, W1, XB, XS) \
	{ \
		vec4 x0 = activations.values[(XB)]; \
		vec4 x1 = activations.values[(XB) + (XS)]; \
		vec4 x2 = activations.values[(XB) + 2u * (XS)]; \
		a00 += dot((W0), x0); a10 += dot((W1), x0); \
		a01 += dot((W0), x1); a11 += dot((W1), x1); \
		a02 += dot((W0), x2); a12 += dot((W1), x2); \
	}
#define FOLD_4(W0, W1, XB, XS) \
	{ \
		vec4 x0 = activations.values[(XB)]; \
		vec4 x1 = activations.values[(XB) + (XS)]; \
		vec4 x2 = activations.values[(XB) + 2u * (XS)]; \
		vec4 x3 = activations.values[(XB) + 3u * (XS)]; \
		a00 += dot((W0), x0); a10 += dot((W1), x0); \
		a01 += dot((W0), x1); a11 += dot((W1), x1); \
		a02 += dot((W0), x2); a12 += dot((W1), x2); \
		a03 += dot((W0), x3); a13 += dot((W1), x3); \
	}
#define FOLD_5(W0, W1, XB, XS) \
	{ \
		vec4 x0 = activations.values[(XB)]; \
		vec4 x1 = activations.values[(XB) + (XS)]; \
		vec4 x2 = activations.values[(XB) + 2u * (XS)]; \
		vec4 x3 = activations.values[(XB) + 3u * (XS)]; \
		vec4 x4 = activations.values[(XB) + 4u * (XS)]; \
		a00 += dot((W0), x0); a10 += dot((W1), x0); \
		a01 += dot((W0), x1); a11 += dot((W1), x1); \
		a02 += dot((W0), x2); a12 += dot((W1), x2); \
		a03 += dot((W0), x3); a13 += dot((W1), x3); \
		a04 += dot((W0), x4); a14 += dot((W1), x4); \
	}

#define STORE_1(TB, R0, LU, LPR) store_pair(vec2(a00, a10), (TB), (R0), (LU), (LPR));
#define STORE_2(TB, R0, LU, LPR) STORE_1(TB, R0, LU, LPR) store_pair(vec2(a01, a11), (TB) + 1u, (R0), (LU), (LPR));
#define STORE_3(TB, R0, LU, LPR) STORE_2(TB, R0, LU, LPR) store_pair(vec2(a02, a12), (TB) + 2u, (R0), (LU), (LPR));
#define STORE_4(TB, R0, LU, LPR) STORE_3(TB, R0, LU, LPR) store_pair(vec2(a03, a13), (TB) + 3u, (R0), (LU), (LPR));
#define STORE_5(TB, R0, LU, LPR) STORE_4(TB, R0, LU, LPR) store_pair(vec2(a04, a14), (TB) + 4u, (R0), (LU), (LPR));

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

#define DEFINE_RUN_PAIR(M) \
void run_pair_##M(uint r0, uint lane_unit, uint lanes_per_row, uint x_stride, uint units_per_row, uint t_base) { \
	uint row0 = min(r0, params.n - 1u) * units_per_row; \
	uint row1 = min(r0 + 1u, params.n - 1u) * units_per_row; \
	DECL_ACC_##M \
	uint x_tile_base = params.x_offset + t_base * x_stride; \
	for (uint unit = lane_unit; unit < units_per_row; unit += lanes_per_row) { \
		uint bb0 = (row0 + unit) * 34u; \
		uint wb0 = bb0 >> 2u; \
		uint ss0 = (bb0 & 2u) * 8u; \
		uint ps0 = 16u - ss0; \
		uint cm0 = 0xffffu >> ss0; \
		uint bb1 = (row1 + unit) * 34u; \
		uint wb1 = bb1 >> 2u; \
		uint ss1 = (bb1 & 2u) * 8u; \
		uint ps1 = 16u - ss1; \
		uint cm1 = 0xffffu >> ss1; \
		uint rw0[9]; \
		uint rw1[9]; \
		[[unroll]] for (uint i = 0u; i < 9u; ++i) { \
			rw0[i] = weight_data.words[wb0 + i]; \
		} \
		[[unroll]] for (uint i = 0u; i < 9u; ++i) { \
			rw1[i] = weight_data.words[wb1 + i]; \
		} \
		float s0 = unpackHalf2x16(rw0[0] >> ss0).x; \
		float s1 = unpackHalf2x16(rw1[0] >> ss1).x; \
		uint x_base = x_tile_base + unit * UNIT_VECTORS; \
		[[unroll]] for (uint chunk = 0u; chunk < UNIT_VECTORS; ++chunk) { \
			uint p0 = ((rw0[chunk] >> 16u) & cm0) | (rw0[chunk + 1u] << ps0); \
			uint p1 = ((rw1[chunk] >> 16u) & cm1) | (rw1[chunk + 1u] << ps1); \
			vec4 w0 = unpack_i8x4(p0) * s0; \
			vec4 w1 = unpack_i8x4(p1) * s1; \
			FOLD_##M(w0, w1, x_base + chunk, x_stride) \
		} \
	} \
	STORE_##M(t_base, r0, lane_unit, lanes_per_row) \
}

#elif defined(QWEN4_GEMV_M_BF16)
#define UNIT_VECTORS 2u
layout(std430, binding = 0) readonly buffer Weights {
	uvec4 vectors[];
} weight_data;

vec4 unpack_bf16x4(uvec2 packed) {
	return uintBitsToFloat(uvec4(
		packed.x << 16u, packed.x & 0xffff0000u,
		packed.y << 16u, packed.y & 0xffff0000u));
}

#define DEFINE_RUN_PAIR(M) \
void run_pair_##M(uint r0, uint lane_unit, uint lanes_per_row, uint x_stride, uint units_per_row, uint t_base) { \
	uint row0 = min(r0, params.n - 1u) * units_per_row; \
	uint row1 = min(r0 + 1u, params.n - 1u) * units_per_row; \
	DECL_ACC_##M \
	uint x_tile_base = params.x_offset + t_base * x_stride; \
	for (uint unit = lane_unit; unit < units_per_row; unit += lanes_per_row) { \
		uvec4 p0 = weight_data.vectors[row0 + unit]; \
		uvec4 p1 = weight_data.vectors[row1 + unit]; \
		uint x_base = x_tile_base + unit * UNIT_VECTORS; \
		{ \
			vec4 w0 = unpack_bf16x4(p0.xy); \
			vec4 w1 = unpack_bf16x4(p1.xy); \
			FOLD_##M(w0, w1, x_base, x_stride) \
		} \
		{ \
			vec4 w0 = unpack_bf16x4(p0.zw); \
			vec4 w1 = unpack_bf16x4(p1.zw); \
			FOLD_##M(w0, w1, x_base + 1u, x_stride) \
		} \
	} \
	STORE_##M(t_base, r0, lane_unit, lanes_per_row) \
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

float iq4_scale(uvec2 header, uint group) {
	float d = unpackHalf2x16(header.x).x;
	uint scale_l = (header.y >> (group * 4u)) & 0xfu;
	uint scale_h = (header.x >> (16u + group * 2u)) & 3u;
	return d * float(int(scale_l | (scale_h << 4u)) - 32);
}

#define DEFINE_RUN_PAIR(M) \
void run_pair_##M(uint r0, uint lane_unit, uint lanes_per_row, uint x_stride, uint units_per_row, uint t_base) { \
	uint blocks_per_row = units_per_row >> 3u; \
	uint row0 = min(r0, params.n - 1u) * blocks_per_row; \
	uint row1 = min(r0 + 1u, params.n - 1u) * blocks_per_row; \
	DECL_ACC_##M \
	uint x_tile_base = params.x_offset + t_base * x_stride; \
	for (uint unit = lane_unit; unit < units_per_row; unit += lanes_per_row) { \
		uint block = unit >> 3u; \
		uint group = unit & 7u; \
		uint b0 = (row0 + block) * 17u; \
		uint b1 = (row1 + block) * 17u; \
		uvec2 h0 = weight_data.vectors[b0]; \
		uvec2 q0a = weight_data.vectors[b0 + 1u + group * 2u]; \
		uvec2 q0b = weight_data.vectors[b0 + 2u + group * 2u]; \
		uvec2 h1 = weight_data.vectors[b1]; \
		uvec2 q1a = weight_data.vectors[b1 + 1u + group * 2u]; \
		uvec2 q1b = weight_data.vectors[b1 + 2u + group * 2u]; \
		float s0 = iq4_scale(h0, group); \
		float s1 = iq4_scale(h1, group); \
		uint x_base = x_tile_base + unit * UNIT_VECTORS; \
		{ \
			vec4 w0 = lookup_iq4(q0a.x) * s0; vec4 w1 = lookup_iq4(q1a.x) * s1; \
			FOLD_##M(w0, w1, x_base + 0u, x_stride) \
			w0 = lookup_iq4(q0a.x >> 4u) * s0; w1 = lookup_iq4(q1a.x >> 4u) * s1; \
			FOLD_##M(w0, w1, x_base + 4u, x_stride) \
		} \
		{ \
			vec4 w0 = lookup_iq4(q0a.y) * s0; vec4 w1 = lookup_iq4(q1a.y) * s1; \
			FOLD_##M(w0, w1, x_base + 1u, x_stride) \
			w0 = lookup_iq4(q0a.y >> 4u) * s0; w1 = lookup_iq4(q1a.y >> 4u) * s1; \
			FOLD_##M(w0, w1, x_base + 5u, x_stride) \
		} \
		{ \
			vec4 w0 = lookup_iq4(q0b.x) * s0; vec4 w1 = lookup_iq4(q1b.x) * s1; \
			FOLD_##M(w0, w1, x_base + 2u, x_stride) \
			w0 = lookup_iq4(q0b.x >> 4u) * s0; w1 = lookup_iq4(q1b.x >> 4u) * s1; \
			FOLD_##M(w0, w1, x_base + 6u, x_stride) \
		} \
		{ \
			vec4 w0 = lookup_iq4(q0b.y) * s0; vec4 w1 = lookup_iq4(q1b.y) * s1; \
			FOLD_##M(w0, w1, x_base + 3u, x_stride) \
			w0 = lookup_iq4(q0b.y >> 4u) * s0; w1 = lookup_iq4(q1b.y >> 4u) * s1; \
			FOLD_##M(w0, w1, x_base + 7u, x_stride) \
		} \
	} \
	STORE_##M(t_base, r0, lane_unit, lanes_per_row) \
}
#endif

DEFINE_RUN_PAIR(1)
DEFINE_RUN_PAIR(2)
DEFINE_RUN_PAIR(3)
DEFINE_RUN_PAIR(4)
DEFINE_RUN_PAIR(5)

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

	for (uint t_base = 0u; t_base < params.m; t_base += 5u) {
		uint tm = min(params.m - t_base, 5u);
		if (tm == 5u) {
			run_pair_5(row_base, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
			run_pair_5(row_base + 2u, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
		} else if (tm == 3u) {
			run_pair_3(row_base, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
			run_pair_3(row_base + 2u, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
		} else if (tm == 4u) {
			run_pair_4(row_base, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
			run_pair_4(row_base + 2u, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
		} else if (tm == 2u) {
			run_pair_2(row_base, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
			run_pair_2(row_base + 2u, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
		} else {
			run_pair_1(row_base, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
			run_pair_1(row_base + 2u, lane_unit, lanes_per_row, x_stride, units_per_row, t_base);
		}
	}
}
