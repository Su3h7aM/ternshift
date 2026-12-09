layout(local_size_x = 64) in;
#ifdef TERNSHIFT_PORTABLE
#include "workgroup_subgroups.glsl"
#endif

layout(constant_id = 1) const uint SPEC_M = 5u;

layout(std430, binding = 0) readonly buffer Weights {
	uint words[];
} weight_data;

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

vec4 unpack_weights(uint lo, uint hi, uint shift) {
	uint packed = ((lo >> 16u) & (0xffffu >> shift)) | (hi << (16u - shift));
	return vec4(
		float(int(packed << 24u) >> 24),
		float(int(packed << 16u) >> 24),
		float(int(packed << 8u) >> 24),
		float(int(packed) >> 24));
}
