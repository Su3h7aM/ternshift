// Q4_K GEMV for Wave64 GCN (Polaris10).
//
// The activation vector is 7x the size of one Q4_K row (4 bytes per element vs
// 0.5625), so re-reading it per row is what limits GEMV, not the weight stream.
// Each lane therefore keeps one 32-element slice of the activation vector in
// registers and walks ROWS_PER_LANE rows over it, which cuts activation traffic
// by that factor. A lane owns exactly one 16-byte qs vector (32 elements) per
// pass, so adjacent lanes load adjacent vectors and a wave reads a whole
// contiguous run of the weight row per instruction.
//
// A superblock is 144 bytes = 9 vectors: d/dmin, 12 scale bytes, 128 qs bytes.
// For qs vector `vec_in_block` the low nibbles are group 2*(vec>>1) of the
// superblock and the high nibbles group 2*(vec>>1)+1.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
#ifdef TERNSHIFT_PORTABLE
#include "workgroup_subgroups.glsl"
#endif

layout(std430, binding = 0) readonly buffer Weights {
	uvec4 vectors[];
} weight_data;

layout(std430, binding = 1) readonly buffer Activations {
	vec4 values[];
} activations;

#ifdef QWEN4_MTP_EXPERTS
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

layout(push_constant) uniform Params {
	uint n;
	uint k;
	uint table_base;
	uint act_stride;
	uint lanes_per_row_log2;
	uint out_stride;
} params;
#else
layout(std430, binding = 2) writeonly buffer Output {
	float values[];
} output_data;

layout(push_constant) uniform Params {
	uint n;
	uint k;
	uint output_offset;
	uint lanes_per_row_log2;
} params;
#endif

#define Q4K_BLOCK_VECTORS 9u
#define ROWS_PER_LANE 4

// Two neighbouring 6-bit fields of the 12 packed scale bytes as one u16.
uint scale_pair(uvec3 scales, uint index) {
	uint word = (index < 4u) ? scales.x : ((index < 8u) ? scales.y : scales.z);
	return (word >> ((index & 3u) * 8u)) & 0xffffu;
}

// Folds four elements from each nibble plane of `bits` into `accumulator`.
// The fold is scalar (one FMA per element, low plane then high plane) so
// this kernel is bitwise identical to lfm3_gemv_m_q4_k.comp at M=1: decode
// and speculative verification must produce the same bytes.
#define Q4K_DOT(bits, xlow, xhigh, accumulator)                             \
	{                                                                       \
		const uint packed = (bits);                                         \
		const uint low = packed & 0x0f0f0f0fu;                              \
		const uint high = (packed >> 4u) & 0x0f0f0f0fu;                     \
		const vec4 w_low = fma(vec4(scale_low),                             \
			vec4(float(low & 0xffu), float((low >> 8u) & 0xffu),            \
				float((low >> 16u) & 0xffu), float(low >> 24u)),             \
			vec4(nbias_low));                                               \
		const vec4 w_high = fma(vec4(scale_high),                           \
			vec4(float(high & 0xffu), float((high >> 8u) & 0xffu),           \
				float((high >> 16u) & 0xffu), float(high >> 24u)),            \
			vec4(nbias_high));                                              \
		(accumulator) = fma(w_low.x, (xlow).x, (accumulator));               \
		(accumulator) = fma(w_low.y, (xlow).y, (accumulator));               \
		(accumulator) = fma(w_low.z, (xlow).z, (accumulator));               \
		(accumulator) = fma(w_low.w, (xlow).w, (accumulator));               \
		(accumulator) = fma(w_high.x, (xhigh).x, (accumulator));             \
		(accumulator) = fma(w_high.y, (xhigh).y, (accumulator));             \
		(accumulator) = fma(w_high.z, (xhigh).z, (accumulator));             \
		(accumulator) = fma(w_high.w, (xhigh).w, (accumulator));             \
	}

void main() {
#ifdef QWEN4_MTP_EXPERTS
	const Expert entry = table.entries[params.table_base + gl_WorkGroupID.y];
	const uint weight_base = entry.down;
	const uint act_base = (entry.slot * params.act_stride) >> 2u;
	const uint out_base = entry.slot * params.out_stride;
#else
	const uint weight_base = 0u;
	const uint act_base = 0u;
	const uint out_base = params.output_offset;
#endif
	const uint lane = gl_SubgroupInvocationID;
	const uint lanes_per_row = 1u << params.lanes_per_row_log2;
	const uint rows_per_wave = (64u >> params.lanes_per_row_log2) * ROWS_PER_LANE;
	const uint wave_row = gl_WorkGroupID.x * rows_per_wave;
	const uint row_base = wave_row + (lane >> params.lanes_per_row_log2) * ROWS_PER_LANE;
	const uint lane_unit = lane & (lanes_per_row - 1u);

	const uint units_per_row = params.k >> 5u;
	const uint blocks_per_row = params.k >> 8u;

	uint row[ROWS_PER_LANE];
	float acc[ROWS_PER_LANE];
	[[unroll]] for (int r = 0; r < ROWS_PER_LANE; ++r) {
		row[r] = min(row_base + uint(r), params.n - 1u) * blocks_per_row;
		acc[r] = 0.0;
	}

	for (uint unit = lane_unit; unit < units_per_row; unit += lanes_per_row) {
		const uint block = unit >> 3u;
		const uint vec_in_block = unit & 7u;
		const uint chunk = vec_in_block >> 1u;
		const uint group = chunk * 2u;
		// elements of this unit start at block * 256 + chunk * 64 + 16 * sub
		const uint xbase = act_base + block * 64u + chunk * 16u + (vec_in_block & 1u) * 4u;

		vec4 x_low[4];
		vec4 x_high[4];
		[[unroll]] for (int d = 0; d < 4; ++d) {
			x_low[d] = activations.values[xbase + uint(d)];
			x_high[d] = activations.values[xbase + 8u + uint(d)];
		}

		[[unroll]] for (int r = 0; r < ROWS_PER_LANE; ++r) {
			const uint base_vector = weight_base + (row[r] + block) * Q4K_BLOCK_VECTORS;
			const uvec4 header = weight_data.vectors[base_vector];
			const uvec4 qs = weight_data.vectors[base_vector + 1u + vec_in_block];
			const vec2 dm = unpackHalf2x16(header.x);

			const uint base = group;
			const uint low_pair = scale_pair(header.yzw, (chunk < 2u) ? base : base + 4u);
			const uint min_pair = scale_pair(header.yzw, base + 4u);
			uint sc_low;
			uint sc_high;
			uint mn_low;
			uint mn_high;
			if (chunk < 2u) {
				sc_low = low_pair & 0x3fu;
				sc_high = (low_pair >> 8u) & 0x3fu;
				mn_low = min_pair & 0x3fu;
				mn_high = (min_pair >> 8u) & 0x3fu;
			} else {
				const uint scale_top = scale_pair(header.yzw, base - 4u);
				const uint min_top = scale_pair(header.yzw, base);
				sc_low = (low_pair & 0x0fu) | ((scale_top & 0xc0u) >> 2u);
				sc_high = ((low_pair >> 8u) & 0x0fu) | (((scale_top >> 8u) & 0xc0u) >> 2u);
				mn_low = ((min_pair >> 4u) & 0x0fu) | ((min_top & 0xc0u) >> 2u);
				mn_high = (((min_pair >> 8u) >> 4u) & 0x0fu) | (((min_top >> 8u) & 0xc0u) >> 2u);
			}

			const float scale_low = dm.x * float(sc_low);
			const float scale_high = dm.x * float(sc_high);
			const float nbias_low = -(dm.y * float(mn_low));
			const float nbias_high = -(dm.y * float(mn_high));

			Q4K_DOT(qs.x, x_low[0], x_high[0], acc[r])
			Q4K_DOT(qs.y, x_low[1], x_high[1], acc[r])
			Q4K_DOT(qs.z, x_low[2], x_high[2], acc[r])
			Q4K_DOT(qs.w, x_low[3], x_high[3], acc[r])
		}
	}

	vec4 totals = vec4(0.0) + vec4(acc[0], acc[1], acc[2], acc[3]);
	if (lanes_per_row > 1u) totals += subgroupShuffleXor(totals, 1u);
	if (lanes_per_row > 2u) totals += subgroupShuffleXor(totals, 2u);
	if (lanes_per_row > 4u) totals += subgroupShuffleXor(totals, 4u);
	if (lanes_per_row > 8u) totals += subgroupShuffleXor(totals, 8u);
	if (lanes_per_row > 16u) totals += subgroupShuffleXor(totals, 16u);
	if (lanes_per_row > 32u) totals += subgroupShuffleXor(totals, 32u);

	if (lane_unit == 0u) {
		[[unroll]] for (uint r = 0u; r < ROWS_PER_LANE; ++r) {
			const uint out_row = row_base + r;
			if (out_row < params.n) {
				output_data.values[out_base + out_row] = totals[r];
			}
		}
	}
}
