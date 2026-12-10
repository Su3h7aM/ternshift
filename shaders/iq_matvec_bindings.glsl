#if defined(IQ_WAVE64) && !defined(IQ_PREFILL_GEMM)
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#elif defined(TERNSHIFT_NATIVE_SUBGROUP) && !defined(IQ_PREFILL_GEMM)
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#endif
#extension GL_EXT_control_flow_attributes : enable

#ifdef IQ_PREFILL_TILED
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
#else
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
#endif
#if defined(TERNSHIFT_PORTABLE) && !defined(IQ_PREFILL_GEMM)
#include "workgroup_subgroups.glsl"
#endif

layout(std430, binding = 0) readonly buffer Weights {
	uint words[];
} weight_data;

layout(std430, binding = 1) readonly buffer Activations {
	vec4 values[];
} activations;

#if defined(IQ_BATCHED_GATE_UP) || defined(IQ_BATCHED_DOWN)
struct Expert {
	uint gate;
	uint up;
	uint down;
	uint slot;
	uint input_row;
};

layout(std430, binding = 2) readonly buffer Table {
	Expert entries[];
} table;

layout(std430, binding = 3) writeonly buffer Output {
	float values[];
} output_data;
#else
layout(std430, binding = 2) writeonly buffer Output {
	float values[];
} output_data;
#endif

layout(push_constant) uniform Params {
#ifdef IQ_PREFILL_GEMM
	uint rows;
	uint cols;
	uint tokens;
#else
	uint n;
	uint k;
#ifdef IQ_BATCHED_GATE_UP
	uint table_base;
	uint out_stride;
	uint lanes_per_row_log2;
	uint format;
#elif defined(IQ_BATCHED_DOWN)
	uint table_base;
	uint act_stride;
	uint lanes_per_row_log2;
	uint out_stride;
#else
	uint output_offset;
	uint lanes_per_row_log2;
#endif
#endif
} params;

#define ROWS_PER_LANE 4

uint read_u32(uint byte_off) {
	uint w = byte_off >> 2u;
	uint s = (byte_off & 3u) * 8u;
	uint lo = weight_data.words[w];
	if (s == 0u) return lo;
	uint hi = weight_data.words[w + 1u];
	return (lo >> s) | (hi << (32u - s));
}

uint read_u16(uint byte_off) {
	uint w = byte_off >> 2u;
	uint s = (byte_off & 3u) * 8u;
	uint lo = weight_data.words[w];
	if (s <= 16u) return (lo >> s) & 0xffffu;
	uint hi = weight_data.words[w + 1u];
	return ((lo >> 24u) | (hi << 8u)) & 0xffffu;
}

uint read_u8(uint byte_off) {
	uint w = byte_off >> 2u;
	uint s = (byte_off & 3u) * 8u;
	return (weight_data.words[w] >> s) & 0xffu;
}

vec4 unpack_u8x4(uint word) {
	return vec4(
		float(word & 0xffu),
		float((word >> 8u) & 0xffu),
		float((word >> 16u) & 0xffu),
		float(word >> 24u));
}

#ifdef IQ_PREFILL_TILED
void unpack_signed8(uint g0, uint g1, uint signs, out vec4 v0, out vec4 v1) {
	v0 = unpack_u8x4(g0);
	v1 = unpack_u8x4(g1);
#else
float dot_signed8(uint g0, uint g1, uint signs, vec4 x0, vec4 x1) {
	vec4 v0 = unpack_u8x4(g0);
	vec4 v1 = unpack_u8x4(g1);
#endif
	v0.x = ((signs & 1u) != 0u) ? -v0.x : v0.x;
	v0.y = ((signs & 2u) != 0u) ? -v0.y : v0.y;
	v0.z = ((signs & 4u) != 0u) ? -v0.z : v0.z;
	v0.w = ((signs & 8u) != 0u) ? -v0.w : v0.w;
	v1.x = ((signs & 16u) != 0u) ? -v1.x : v1.x;
	v1.y = ((signs & 32u) != 0u) ? -v1.y : v1.y;
	v1.z = ((signs & 64u) != 0u) ? -v1.z : v1.z;
	v1.w = ((signs & 128u) != 0u) ? -v1.w : v1.w;
#ifndef IQ_PREFILL_TILED
	return dot(v0, x0) + dot(v1, x1);
#endif
}

uint ksigns_from_7bit(uint s7) {
	return s7 | ((uint(bitCount(s7)) & 1u) << 7u);
}
