#ifdef TERNSHIFT_NATIVE_SUBGROUP
uint ternshift_native_width() {
	return gl_SubgroupSize;
}

uint ternshift_native_lane() {
	return gl_SubgroupInvocationID;
}

uint ternshift_local_invocation_index() {
	return gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
}

#define gl_LocalInvocationIndex ternshift_local_invocation_index()
#define gl_LocalInvocationID uvec3(ternshift_local_invocation_index(), 0u, 0u)

#define TERN_SHIFT_NATIVE_SHUFFLE(TYPE) \
TYPE ternshift_native_shuffle_xor(TYPE value, uint mask) { \
	return subgroupShuffleXor(value, mask); \
}
TERN_SHIFT_NATIVE_SHUFFLE(float)
TERN_SHIFT_NATIVE_SHUFFLE(vec2)
TERN_SHIFT_NATIVE_SHUFFLE(vec3)
TERN_SHIFT_NATIVE_SHUFFLE(vec4)

float ternshift_native_add(float value) {
	for (uint mask = 1u; mask < ternshift_native_width(); mask <<= 1u) {
		value += subgroupShuffleXor(value, mask);
	}
	return value;
}
vec4 ternshift_native_add(vec4 value) { return subgroupAdd(value); }
uint ternshift_native_add(uint value) { return subgroupAdd(value); }
float ternshift_native_max(float value) { return subgroupMax(value); }
uint ternshift_native_max(uint value) { return subgroupMax(value); }
uint ternshift_native_min(uint value) { return subgroupMin(value); }
uint ternshift_native_exclusive_add(uint value) { return subgroupExclusiveAdd(value); }
#define TERN_SHIFT_FAST_SHUFFLE(VALUE, MASK) \
	if (MASK < ternshift_native_width()) { \
		return ternshift_native_shuffle_xor(VALUE, MASK); \
	}
#else
#define TERN_SHIFT_FAST_SHUFFLE(VALUE, MASK)
#endif

#define gl_SubgroupInvocationID (gl_LocalInvocationIndex & 63u)
#define gl_SubgroupID (gl_LocalInvocationIndex >> 6u)
#define gl_SubgroupSize 64u
#define gl_NumSubgroups (gl_WorkGroupSize.x >> 6u)
#define subgroupBarrier() barrier()
#define subgroupAdd ternshift_subgroup_add
#define subgroupMin ternshift_subgroup_min
#define subgroupMax ternshift_subgroup_max
#define subgroupExclusiveAdd ternshift_subgroup_exclusive_add
#define subgroupShuffleXor ternshift_subgroup_shuffle_xor
#define subgroupBroadcast ternshift_subgroup_broadcast

shared uvec4 ternshift_subgroup_values[gl_WorkGroupSize.x];

#define TERN_SHIFT_SHUFFLE(TYPE, PACK, UNPACK) \
TYPE subgroupShuffleXor(TYPE value, uint mask) { \
	TERN_SHIFT_FAST_SHUFFLE(value, mask) \
	uint index = gl_LocalInvocationIndex; \
	ternshift_subgroup_values[index] = PACK; \
	barrier(); \
	TYPE result = UNPACK(ternshift_subgroup_values[index ^ mask]); \
	barrier(); \
	return result; \
}

#define TERN_SHIFT_READ_FLOAT(VALUE) uintBitsToFloat(VALUE.x)
#define TERN_SHIFT_READ_VEC2(VALUE) uintBitsToFloat(VALUE.xy)
#define TERN_SHIFT_READ_VEC3(VALUE) uintBitsToFloat(VALUE.xyz)
#define TERN_SHIFT_READ_UINT(VALUE) VALUE.x

TERN_SHIFT_SHUFFLE(float, uvec4(floatBitsToUint(value), 0u, 0u, 0u), TERN_SHIFT_READ_FLOAT)
TERN_SHIFT_SHUFFLE(vec2, uvec4(floatBitsToUint(value), 0u, 0u), TERN_SHIFT_READ_VEC2)
TERN_SHIFT_SHUFFLE(vec3, uvec4(floatBitsToUint(value), 0u), TERN_SHIFT_READ_VEC3)
TERN_SHIFT_SHUFFLE(vec4, floatBitsToUint(value), uintBitsToFloat)

#define TERN_SHIFT_BROADCAST(TYPE, PACK, UNPACK) \
TYPE subgroupBroadcast(TYPE value, uint lane) { \
	uint index = gl_LocalInvocationIndex; \
	ternshift_subgroup_values[index] = PACK; \
	barrier(); \
	TYPE result = UNPACK(ternshift_subgroup_values[(index & ~63u) + lane]); \
	barrier(); \
	return result; \
}

TERN_SHIFT_BROADCAST(float, uvec4(floatBitsToUint(value), 0u, 0u, 0u), TERN_SHIFT_READ_FLOAT)
TERN_SHIFT_BROADCAST(uint, uvec4(value, 0u, 0u, 0u), TERN_SHIFT_READ_UINT)

#ifdef TERNSHIFT_NATIVE_SUBGROUP
#define TERN_SHIFT_REDUCE(NAME, NATIVE, TYPE, PACK, UNPACK, COMBINE) \
TYPE NAME(TYPE value) { \
	uint index = gl_LocalInvocationIndex; \
	value = NATIVE(value); \
	if (ternshift_native_lane() == 0u) { \
		ternshift_subgroup_values[index] = PACK; \
	} \
	barrier(); \
	uint base = index & ~63u; \
	TYPE result = UNPACK(ternshift_subgroup_values[base]); \
	for (uint peer = ternshift_native_width(); peer < 64u; peer += ternshift_native_width()) { \
		result = COMBINE(result, UNPACK(ternshift_subgroup_values[base + peer])); \
	} \
	barrier(); \
	return result; \
}
#else
#define TERN_SHIFT_REDUCE(NAME, NATIVE, TYPE, PACK, UNPACK, COMBINE) \
TYPE NAME(TYPE value) { \
	uint index = gl_LocalInvocationIndex; \
	uint lane = gl_SubgroupInvocationID; \
	ternshift_subgroup_values[index] = PACK; \
	barrier(); \
	for (uint step = 1u; step < 64u; step <<= 1u) { \
		if ((lane & (2u * step - 1u)) == 0u) { \
			TYPE peer = UNPACK(ternshift_subgroup_values[index + step]); \
			value = COMBINE(value, peer); \
			ternshift_subgroup_values[index] = PACK; \
		} \
		barrier(); \
	} \
	TYPE result = UNPACK(ternshift_subgroup_values[index & ~63u]); \
	barrier(); \
	return result; \
}
#endif

#define TERN_SHIFT_PLUS(LEFT, RIGHT) ((LEFT) + (RIGHT))

TERN_SHIFT_REDUCE(subgroupAdd, ternshift_native_add, float, uvec4(floatBitsToUint(value), 0u, 0u, 0u),
	TERN_SHIFT_READ_FLOAT, TERN_SHIFT_PLUS)
TERN_SHIFT_REDUCE(subgroupAdd, ternshift_native_add, vec4, floatBitsToUint(value), uintBitsToFloat, TERN_SHIFT_PLUS)
TERN_SHIFT_REDUCE(subgroupAdd, ternshift_native_add, uint, uvec4(value, 0u, 0u, 0u), TERN_SHIFT_READ_UINT, TERN_SHIFT_PLUS)
TERN_SHIFT_REDUCE(subgroupMax, ternshift_native_max, float, uvec4(floatBitsToUint(value), 0u, 0u, 0u),
	TERN_SHIFT_READ_FLOAT, max)
TERN_SHIFT_REDUCE(subgroupMax, ternshift_native_max, uint, uvec4(value, 0u, 0u, 0u), TERN_SHIFT_READ_UINT, max)
TERN_SHIFT_REDUCE(subgroupMin, ternshift_native_min, uint, uvec4(value, 0u, 0u, 0u), TERN_SHIFT_READ_UINT, min)

uint subgroupExclusiveAdd(uint value) {
	uint index = gl_LocalInvocationIndex;
	uint lane = gl_SubgroupInvocationID;
#ifdef TERNSHIFT_NATIVE_SUBGROUP
	uint partial = ternshift_native_add(value);
	uint sum = ternshift_native_exclusive_add(value);
	if (ternshift_native_lane() == 0u) {
		ternshift_subgroup_values[index].x = partial;
	}
	barrier();
	for (uint peer = 0u; peer < (lane / ternshift_native_width()) * ternshift_native_width(); peer += ternshift_native_width()) {
		sum += ternshift_subgroup_values[(index & ~63u) + peer].x;
	}
#else
	ternshift_subgroup_values[index].x = value;
	barrier();
	uint sum = 0u;
	for (uint peer = 0u; peer < lane; ++peer) {
		sum += ternshift_subgroup_values[(index & ~63u) + peer].x;
	}
#endif
	barrier();
	return sum;
}
