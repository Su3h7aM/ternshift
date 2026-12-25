package spirv

import "../ir"
import "core:testing"

Instr_Types :: struct {
	f32, i32, u32, i64, b32:                  ir.Type_Id,
	vec3_f32, vec4_u32, vec4_i32, mat2x3_f32: ir.Type_Id,
	ref_f32, ref_i64:                         ir.Type_Id,
}

@(private)
instr_setup :: proc(
	module: ^ir.Module,
	writer: ^Writer,
	ctx: ^Emit_Context,
	types: ^Instr_Types,
	opts: Target_Options,
) {
	ir.module_init(module)
	table := &module.types
	types.f32 = ir.type_intern(table, ir.Scalar.F32)
	types.i32 = ir.type_intern(table, ir.Scalar.I32)
	types.u32 = ir.type_intern(table, ir.Scalar.U32)
	types.i64 = ir.type_intern(table, ir.Scalar.I64)
	types.b32 = ir.type_intern(table, ir.Scalar.B32)
	types.vec3_f32 = ir.type_intern(table, ir.Vector{types.f32, 3})
	types.vec4_u32 = ir.type_intern(table, ir.Vector{types.u32, 4})
	types.vec4_i32 = ir.type_intern(table, ir.Vector{types.i32, 4})
	types.mat2x3_f32 = ir.type_intern(table, ir.Matrix{types.f32, 2, 3})
	types.ref_f32 = ir.type_intern(table, ir.Ref{types.f32, .Storage, .Read_Write})
	types.ref_i64 = ir.type_intern(table, ir.Ref{types.i64, .Storage, .Read_Write})
	target, _ := resolve_target(opts)
	writer_init(writer, target)
	ctx^ = Emit_Context {
		writer  = writer,
		module  = module,
		values  = make(map[ir.Value_Id]u32, writer.allocator),
		globals = make(map[ir.Global_Id]u32, writer.allocator),
		blocks  = make(map[ir.Block_Id]u32, writer.allocator),
	}
	for index in 900 ..< 910 {
		ctx.values[ir.Value_Id(index)] = u32(index)
	}
}

@(private)
instr_opcodes :: proc(words: []u32) -> []u32 {
	result := make([dynamic]u32, context.temp_allocator)
	index := 0
	for index < len(words) {
		count := int(words[index] >> 16)
		if count == 0 {break}
		append(&result, words[index] & 0xffff)
		index += count
	}
	return result[:]
}

@(private)
instr_has_opcode :: proc(words: []u32, opcode: u32) -> bool {
	for word_op in instr_opcodes(words) {
		if word_op == opcode {return true}
	}
	return false
}

@(test)
core_arithmetic_and_math_decorations :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	add := ir.Inst {
		op     = .FADD,
		type   = types.f32,
		result = 1,
	}
	testing.expect(t, emit_instruction(&ctx, add, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, slice_equal_u32(writer.functions[:], []u32{0x50081, 1, 2, 900, 901}))
	testing.expect(t, slice_equal_u32(writer.decorations[:], []u32{0x30047, 2, 42}))
	iadd_start := len(writer.functions)
	iadd := ir.Inst {
		op     = .IADD,
		type   = types.i32,
		result = 2,
	}
	testing.expect(t, emit_instruction(&ctx, iadd, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, instr_has_opcode(writer.functions[iadd_start:], 128))
	testing.expect_value(t, len(writer.decorations), 3)
	neg := ir.Inst {
		op     = .FNEG,
		type   = types.f32,
		result = 3,
	}
	testing.expect(t, emit_instruction(&ctx, neg, {ir.Value_Id(900)}))
	testing.expect(t, instr_has_opcode(writer.functions[:], 127))
	// OpFNegate must not receive NoContraction (only FADD above did).
	testing.expect_value(t, len(writer.decorations), 3)
	div := ir.Inst {
		op     = .IDIV,
		type   = types.i32,
		result = 4,
	}
	testing.expect(t, emit_instruction(&ctx, div, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, instr_has_opcode(writer.functions[:], 135))
	rem := ir.Inst {
		op     = .FREM,
		type   = types.f32,
		result = 5,
	}
	testing.expect(t, emit_instruction(&ctx, rem, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, instr_has_opcode(writer.functions[:], 140))
}

@(private)
slice_equal_u32 :: proc(a, b: []u32) -> bool {
	if len(a) != len(b) {return false}
	for index in 0 ..< len(a) {
		if a[index] != b[index] {return false}
	}
	return true
}

@(test)
glsl_extended_and_min_max_variants :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	fmin := ir.Inst {
		op     = .FMIN,
		type   = types.f32,
		result = 1,
	}
	testing.expect(t, emit_instruction(&ctx, fmin, {ir.Value_Id(900), ir.Value_Id(901)}))
	// Strict IEEE (no .No_NaN) emits GLSL.std.450 NMin (79).
	testing.expect(t, slice_equal_u32(writer.functions[:], []u32{0x7000c, 2, 3, 1, 79, 900, 901}))
	start := len(writer.functions)
	fmin_nonan := ir.Inst {
		op          = .FMIN,
		type        = types.f32,
		result      = 2,
		math        = {.No_NaN, .Allow_Contract},
		math_policy = .Explicit_Flags,
	}
	testing.expect(t, emit_instruction(&ctx, fmin_nonan, {ir.Value_Id(900), ir.Value_Id(901)}))
	// .No_NaN emits GLSL.std.450 FMin (37).
	testing.expect(
		t,
		slice_equal_u32(writer.functions[start:], []u32{0x7000c, 2, 4, 1, 37, 900, 901}),
	)
	start = len(writer.functions)
	fmax_strict := ir.Inst {op = .FMAX, type = types.f32, result = 6}
	testing.expect(t, emit_instruction(&ctx, fmax_strict, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect_value(t, writer.functions[start + 4], u32(80)) // NMax
	start = len(writer.functions)
	fmax_nonan := ir.Inst {op = .FMAX, type = types.f32, result = 7, math = {.No_NaN}, math_policy = .Explicit_Flags}
	testing.expect(t, emit_instruction(&ctx, fmax_nonan, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect_value(t, writer.functions[start + 4], u32(40)) // FMax
	start = len(writer.functions)
	fclamp_strict := ir.Inst {op = .FCLAMP, type = types.f32, result = 8}
	testing.expect(t, emit_instruction(&ctx, fclamp_strict, {ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902)}))
	testing.expect_value(t, writer.functions[start + 4], u32(81)) // NClamp
	start = len(writer.functions)
	fclamp_nonan := ir.Inst {op = .FCLAMP, type = types.f32, result = 9, math = {.No_NaN}, math_policy = .Explicit_Flags}
	testing.expect(t, emit_instruction(&ctx, fclamp_nonan, {ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902)}))
	testing.expect_value(t, writer.functions[start + 4], u32(43)) // FClamp
	// None of FMIN/FMAX/FCLAMP/FABS/FFLOOR/FCEIL/FTRUNC/FROUND/FSIGN should emit NoContraction.
	testing.expect_value(t, len(writer.decorations), 0)
	start = len(writer.functions)
	fma := ir.Inst {
		op     = .FMA,
		type   = types.f32,
		result = 3,
	}
	testing.expect(
		t,
		emit_instruction(&ctx, fma, {ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902)}),
	)
	testing.expect(
		t,
		slice_equal_u32(writer.functions[start:], []u32{0x8000c, 2, writer.functions[start + 2], 1, 50, 900, 901, 902}),
	)
	// Fma (50) is valid for NoContraction.
	testing.expect_value(t, len(writer.decorations), 3)
	start = len(writer.functions)
	pack := ir.Inst {
		op     = .PACKHALF2X16,
		type   = types.u32,
		result = 4,
	}
	vec_const := ir.const_intern(
		&module.constants,
		&module.types,
		types.vec3_f32,
		ir.Literal{{0, 0, 0}},
	)
	_ = vec_const
	testing.expect(t, emit_instruction(&ctx, pack, {ir.Value_Id(900)}))
	testing.expect(t, writer.functions[start + 4] == 58)
	start = len(writer.functions)
	lsb := ir.Inst {
		op     = .ILSB,
		type   = types.i32,
		result = 5,
	}
	testing.expect(t, emit_instruction(&ctx, lsb, {ir.Value_Id(900)}))
	testing.expect(t, writer.functions[start + 4] == 73)
}

@(test)
conversions_and_comparisons :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	to_f := ir.Inst {
		op     = .CONVERT,
		type   = types.f32,
		result = 1,
	}
	testing.expect(t, emit_instruction(&ctx, to_f, {ir.Type_Id(types.i32), ir.Value_Id(900)}))
	testing.expect(t, instr_has_opcode(writer.functions[:], 111))
	to_s := ir.Inst {
		op     = .CONVERT,
		type   = types.i32,
		result = 2,
	}
	start := len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, to_s, {ir.Type_Id(types.f32), ir.Value_Id(900)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 110))
	to_u64 := ir.Inst {
		op     = .CONVERT,
		type   = types.i64,
		result = 3,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, to_u64, {ir.Type_Id(types.i32), ir.Value_Id(900)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 114))
	testing.expect(t, !instr_has_opcode(writer.functions[start:], 124))
	bitcast := ir.Inst {
		op     = .BITCAST,
		type   = types.u32,
		result = 4,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, bitcast, {ir.Type_Id(types.f32), ir.Value_Id(900)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 124))
	eq := ir.Inst {
		op     = .IEQ,
		type   = types.b32,
		result = 5,
	}
	start = len(writer.functions)
	testing.expect(
		t,
		emit_instruction(&ctx, eq, {ir.Type_Id(types.i32), ir.Value_Id(900), ir.Value_Id(901)}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 170))
	feq := ir.Inst {
		op     = .FEQ,
		type   = types.b32,
		result = 6,
	}
	start = len(writer.functions)
	testing.expect(
		t,
		emit_instruction(&ctx, feq, {ir.Type_Id(types.f32), ir.Value_Id(900), ir.Value_Id(901)}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 180))
	land := ir.Inst {
		op     = .LAND,
		type   = types.b32,
		result = 7,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, land, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 167))
}

@(test)
bitwise_bitfield_and_composites :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	bfi := ir.Inst {
		op     = .BFI,
		type   = types.i32,
		result = 1,
	}
	testing.expect(
		t,
		emit_instruction(
			&ctx,
			bfi,
			{ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902), ir.Value_Id(903)},
		),
	)
	testing.expect(t, instr_has_opcode(writer.functions[:], 201))
	bfe := ir.Inst {
		op     = .IBFE,
		type   = types.i32,
		result = 2,
	}
	start := len(writer.functions)
	testing.expect(
		t,
		emit_instruction(&ctx, bfe, {ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902)}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 202))
	count := ir.Inst {
		op     = .BCOUNT,
		type   = types.i32,
		result = 3,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, count, {ir.Value_Id(900)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 205))
	extract := ir.Inst {
		op     = .EXTRACT,
		type   = types.f32,
		result = 4,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, extract, {ir.Value_Id(900), ir.Literal_Operand(2)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 81))
	testing.expect_value(t, writer.functions[len(writer.functions) - 1], u32(2))
	dyn := ir.Inst {
		op     = .EXTRACT,
		type   = types.f32,
		result = 5,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, dyn, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 77))
	insert := ir.Inst {
		op     = .INSERT,
		type   = types.vec3_f32,
		result = 6,
	}
	start = len(writer.functions)
	testing.expect(
		t,
		emit_instruction(
			&ctx,
			insert,
			{ir.Value_Id(900), ir.Value_Id(901), ir.Literal_Operand(1)},
		),
	)
	testing.expect(
		t,
		slice_equal_u32(
			writer.functions[start:],
			[]u32{0x60052, writer.functions[start + 1], writer.functions[start + 2], 901, 900, 1},
		),
	)
	shuffle := ir.Inst {
		op     = .SHUFFLE,
		type   = types.vec3_f32,
		result = 7,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, shuffle, {ir.Value_Id(900), ir.Literal_Operand(4)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 79))
	construct := ir.Inst {
		op     = .CONSTRUCT,
		type   = types.vec3_f32,
		result = 8,
	}
	start = len(writer.functions)
	testing.expect(
		t,
		emit_instruction(&ctx, construct, {ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902)}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 80))
}

@(test)
memory_barriers_and_atomics :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	load := ir.Inst {
		op     = .LOAD,
		type   = types.f32,
		result = 1,
	}
	testing.expect(t, emit_instruction(&ctx, load, {ir.Value_Id(900)}))
	testing.expect(t, instr_has_opcode(writer.functions[:], 61))
	start := len(writer.functions)
	store := ir.Inst {
		op = .STORE,
	}
	testing.expect(t, emit_instruction(&ctx, store, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, slice_equal_u32(writer.functions[start:], []u32{0x3003e, 900, 901}))
	start = len(writer.functions)
	access := ir.Inst {
		op     = .ACCESS,
		type   = types.ref_f32,
		result = 2,
	}
	testing.expect(t, emit_instruction(&ctx, access, {ir.Value_Id(901), ir.Literal_Operand(3)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 65))
	start = len(writer.functions)
	barrier := ir.Inst {
		op = .BARRIER,
	}
	testing.expect(
		t,
		emit_instruction(
			&ctx,
			barrier,
			{
				ir.Execution_Scope.Workgroup,
				ir.Execution_Scope.Workgroup,
				ir.Memory_Order.Acquire_Release,
			},
		),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 224))
	// Explicit memory-class bits must be preserved (e.g. UniformMemory | WorkgroupMemory = 0x140).
	testing.expect_value(t, spirv_semantics(.Acquire_Release, .Workgroup, false, 0x140), u32(0x148))
	testing.expect_value(t, spirv_semantics(.Acquire_Release, .Workgroup, false, 0x40), u32(0x48))
	testing.expect_value(t, spirv_semantics(.Acquire, .Workgroup, false, 0x40), u32(0x42))
	testing.expect_value(t, spirv_semantics(.Relaxed, .Workgroup, false, 0x140), u32(0))
	// Bare SubgroupMemory (0x80) must not be emitted without an explicit storage class.
	testing.expect_value(t, spirv_semantics(.Acquire, .Subgroup), u32(0x2))
	testing.expect_value(t, spirv_semantics(.Acquire_Release, .Subgroup), u32(0x8))
	// Sequential is prohibited in Vulkan 1.2 and must be rejected cleanly.
	testing.expect_value(t, spirv_semantics(.Sequential, .Device), u32(0))
	testing.expect(t, !emit_instruction(&ctx, barrier, {ir.Execution_Scope.Device, ir.Execution_Scope.Device, ir.Memory_Order.Sequential}))
	start = len(writer.functions)
	testing.expect(
		t,
		emit_instruction(
			&ctx,
			barrier,
			{
				ir.Execution_Scope.Workgroup,
				ir.Execution_Scope.Workgroup,
				ir.Memory_Order.Acquire_Release,
				ir.Literal_Operand(0x140),
			},
		),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 224))
	start = len(writer.functions)
	fence := ir.Inst {
		op = .FENCE,
	}
	testing.expect(
		t,
		emit_instruction(&ctx, fence, {ir.Execution_Scope.Subgroup, ir.Memory_Order.Acquire}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 225))
	start = len(writer.functions)
	testing.expect(
		t,
		emit_instruction(&ctx, fence, {ir.Execution_Scope.Workgroup, ir.Memory_Order.Acquire_Release, ir.Literal_Operand(0x40)}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 225))
	start = len(writer.functions)
	iadd_inst := ir.Inst {
		op     = .ATOMICIADD,
		type   = types.i32,
		result = 3,
	}
	testing.expect(
		t,
		emit_instruction(
			&ctx,
			iadd_inst,
			{
				ir.Value_Id(900),
				ir.Value_Id(901),
				ir.Execution_Scope.Workgroup,
				ir.Memory_Order.Relaxed,
			},
		),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 234))
	start = len(writer.functions)
	cmp := ir.Inst {
		op     = .ATOMICCMPXCHG,
		type   = types.i32,
		result = 4,
	}
	testing.expect(
		t,
		emit_instruction(
			&ctx,
			cmp,
			{
				ir.Value_Id(900),
				ir.Value_Id(901),
				ir.Value_Id(902),
				ir.Execution_Scope.Workgroup,
				ir.Memory_Order.Acquire,
			},
		),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 230))
	cmp_words := writer.functions[start:]
	testing.expect_value(t, cmp_words[len(cmp_words) - 2], u32(902))
	testing.expect_value(t, cmp_words[len(cmp_words) - 1], u32(901))
	start = len(writer.functions)
	i64load := ir.Inst {
		op     = .ATOMICLOAD,
		type   = types.i64,
		result = 5,
	}
	testing.expect(
		t,
		emit_instruction(
			&ctx,
			i64load,
			{ir.Value_Id(900), ir.Execution_Scope.Device, ir.Memory_Order.Relaxed},
		),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 227))
	testing.expect(t, writer.caps[12])
	fadd_inst := ir.Inst {
		op     = .ATOMICFADD,
		type   = types.f32,
		result = 6,
	}
	testing.expect(
		t,
		!emit_instruction(
			&ctx,
			fadd_inst,
			{
				ir.Value_Id(900),
				ir.Value_Id(901),
				ir.Execution_Scope.Workgroup,
				ir.Memory_Order.Relaxed,
			},
		),
	)
}

@(test)
subgroups :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	elect := ir.Inst {
		op     = .SIMDELECT,
		type   = types.b32,
		result = 1,
	}
	testing.expect(t, emit_instruction(&ctx, elect, {}))
	testing.expect(t, instr_has_opcode(writer.functions[:], 333))
	testing.expect(t, writer.caps[61])
	ballot_count := ir.Inst {
		op     = .SIMDBALLOTCOUNT,
		type   = types.u32,
		result = 2,
	}
	start := len(writer.functions)
	testing.expect(
		t,
		emit_instruction(&ctx, ballot_count, {ir.Value_Id(900), ir.Literal_Operand(1)}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 342))
	testing.expect(t, writer.caps[64])
	shuffle := ir.Inst {
		op     = .SIMDSHUFFLEXOR,
		type   = types.i32,
		result = 3,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, shuffle, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 346))
	testing.expect(t, writer.caps[65])
	reduce := ir.Inst {
		op     = .SIMDIADD,
		type   = types.i32,
		result = 4,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, reduce, {ir.Value_Id(900), ir.Literal_Operand(0)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 349))
	testing.expect(t, writer.caps[63])
	clustered := ir.Inst {
		op     = .SIMDIADD,
		type   = types.i32,
		result = 5,
	}
	start = len(writer.functions)
	testing.expect(
		t,
		emit_instruction(
			&ctx,
			clustered,
			{ir.Value_Id(900), ir.Literal_Operand(0), ir.Literal_Operand(4)},
		),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 349))
	testing.expect(t, writer.caps[67])
	quad := ir.Inst {
		op     = .QUADSWAP,
		type   = types.f32,
		result = 6,
	}
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, quad, {ir.Value_Id(900), ir.Literal_Operand(1)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 366))
	testing.expect(t, writer.caps[68])
	rotate := ir.Inst {
		op     = .SIMDROTATE,
		type   = types.i32,
		result = 7,
	}
	testing.expect(t, !emit_instruction(&ctx, rotate, {ir.Value_Id(900), ir.Literal_Operand(1)}))
}

@(test)
subgroup_rotate_when_enabled :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {subgroup_rotate = true})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	rotate := ir.Inst {
		op     = .SIMDROTATE,
		type   = types.i32,
		result = 1,
	}
	testing.expect(t, emit_instruction(&ctx, rotate, {ir.Value_Id(900), ir.Literal_Operand(1)}))
	testing.expect(t, instr_has_opcode(writer.functions[:], 4431))
	testing.expect(t, writer.caps[6026] && writer.exts["SPV_KHR_subgroup_rotate"])
}

@(test)
dot_trinary_pairs_and_matrix :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {vulkan = .V1_3, integer_dot_product = true, trinary_minmax = true})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	vec_const := ir.const_intern(
		&module.constants,
		&module.types,
		types.vec4_i32,
		ir.Literal{{1, 2, 3, 4}},
	)
	idot := ir.Inst {
		op     = .IDOT,
		type   = types.i32,
		result = 1,
	}
	testing.expect(t, emit_instruction(&ctx, idot, {vec_const, vec_const}))
	testing.expect(t, instr_has_opcode(writer.functions[:], 4450))
	testing.expect(t, writer.caps[6016] && writer.caps[6019])
	start := len(writer.functions)
	dot4 := ir.Inst {
		op     = .DOT4ADDU8,
		type   = types.i32,
		result = 2,
	}
	testing.expect(
		t,
		emit_instruction(&ctx, dot4, {ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902)}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 4451))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 128))
	testing.expect(t, writer.caps[6018])
	start = len(writer.functions)
	min3 := ir.Inst {
		op     = .IMIN3,
		type   = types.i32,
		result = 3,
	}
	testing.expect(
		t,
		emit_instruction(&ctx, min3, {ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902)}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 12))
	testing.expect(t, writer.functions[start + 4] == 3)
	start = len(writer.functions)
	pair := ir.Inst {
		op               = .IADDC,
		type             = types.i32,
		secondary_type   = types.i32,
		result           = 4,
		secondary_result = 5,
	}
	testing.expect(t, emit_instruction(&ctx, pair, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 149))
	testing.expect(t, ctx.values[ir.Value_Id(4)] != 0 && ctx.values[ir.Value_Id(5)] != 0)
	start = len(writer.functions)
	mat := ir.const_intern(
		&module.constants,
		&module.types,
		types.mat2x3_f32,
		ir.Literal{{1, 1, 1, 1, 1, 1}},
	)
	vec := ir.const_intern(&module.constants, &module.types, types.vec3_f32, ir.Literal{{1, 1, 1}})
	mul := ir.Inst {
		op     = .MFMUL,
		type   = types.vec3_f32,
		result = 6,
	}
	testing.expect(t, emit_instruction(&ctx, mul, {mat, vec}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 145))
	start = len(writer.functions)
	transpose := ir.Inst {
		op     = .MTRANSPOSE,
		type   = types.mat2x3_f32,
		result = 7,
	}
	testing.expect(t, emit_instruction(&ctx, transpose, {mat}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 84))
}

@(test)
classify_extended_pairs_and_helpers :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {expect_assume = true})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	isnan_inst := ir.Inst {
		op     = .ISNAN,
		type   = types.b32,
		result = 1,
	}
	testing.expect(
		t,
		emit_instruction(&ctx, isnan_inst, {ir.Type_Id(types.f32), ir.Value_Id(900)}),
	)
	testing.expect(t, instr_has_opcode(writer.functions[:], 156))
	start := len(writer.functions)
	isfinite := ir.Inst {
		op     = .ISFINITE,
		type   = types.b32,
		result = 2,
	}
	testing.expect(t, emit_instruction(&ctx, isfinite, {ir.Type_Id(types.f32), ir.Value_Id(900)}))
	testing.expect_value(t, len(instr_opcodes(writer.functions[start:])), 5)
	start = len(writer.functions)
	fmodf := ir.Inst {
		op               = .FMODF,
		type             = types.f32,
		secondary_type   = types.i32,
		result           = 3,
		secondary_result = 4,
	}
	testing.expect(t, emit_instruction(&ctx, fmodf, {ir.Value_Id(900)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 12))
	testing.expect(t, ctx.values[ir.Value_Id(3)] != 0 && ctx.values[ir.Value_Id(4)] != 0)
	length_id := emit_array_length(&ctx, types.u32, ir.Value_Id(901), 2)
	testing.expect(t, length_id != 0)
	testing.expect(t, instr_has_opcode(writer.functions[:], 68))
	testing.expect(t, emit_assume_true(&ctx, ir.Value_Id(900)))
	testing.expect(t, instr_has_opcode(writer.functions[:], 5630))
	testing.expect(t, emit_expect(&ctx, 5, types.i32, ir.Value_Id(901), ir.Value_Id(902)))
	testing.expect(t, instr_has_opcode(writer.functions[:], 5631))
	testing.expect(t, writer.caps[5629] && writer.exts["SPV_KHR_expect_assume"])
}

@(test)
constants_select_and_float_controls2 :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {vulkan = .V1_4, float_controls2 = true})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	seven := ir.const_intern(&module.constants, &module.types, types.i32, ir.Literal{{7}})
	iadd := ir.Inst {
		op     = .IADD,
		type   = types.i32,
		result = 1,
	}
	testing.expect(t, emit_instruction(&ctx, iadd, {seven, ir.Value_Id(900)}))
	words := writer.functions[:]
	testing.expect_value(t, words[len(words) - 1], u32(900))
	testing.expect(t, words[len(words) - 2] != 0 && words[len(words) - 2] != 7)
	start := len(writer.functions)
	decor_start := len(writer.decorations)
	fadd := ir.Inst {
		op          = .FADD,
		type        = types.f32,
		result      = 2,
		math        = {.Allow_Contract, .No_NaN},
		math_policy = .Explicit_Flags,
	}
	testing.expect(t, emit_instruction(&ctx, fadd, {ir.Value_Id(900), ir.Value_Id(901)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 129))
	testing.expect(
		t,
		slice_equal_u32(
			writer.decorations[decor_start:],
			[]u32{0x40047, ctx.values[ir.Value_Id(2)], 40, 0x10001},
		),
	)
	select_inst := ir.Inst {
		op     = .SELECT,
		type   = types.vec3_f32,
		result = 3,
	}
	condition := ir.const_intern(&module.constants, &module.types, types.b32, ir.Literal{{1}})
	start = len(writer.functions)
	testing.expect(
		t,
		emit_instruction(
			&ctx,
			select_inst,
			{condition, ir.Value_Id(901), ir.Value_Id(902)},
		),
	)
	testing.expect(t, instr_has_opcode(writer.functions[start:], 169))
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, select_inst, {condition, ir.Value_Id(901), ir.Value_Id(901)}))
	testing.expect_value(t, len(writer.functions), start)
	testing.expect_value(t, ctx.values[select_inst.result], u32(901))
}

@(test)
fma_vector_scalar_broadcast :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)

	vec4_f32 := ir.type_intern(&module.types, ir.Vector{types.f32, 4})
	fn: ir.Function
	fn.allocator = context.allocator
	ctx.function = &fn
	defer {
		delete(fn.values)
		delete(fn.blocks)
		delete(fn.instructions)
		delete(fn.operands)
	}
	append(&fn.values, ir.Value_Def{type = vec4_f32}) // Value_Id 1
	append(&fn.values, ir.Value_Def{type = types.f32}) // Value_Id 2
	append(&fn.values, ir.Value_Def{type = vec4_f32}) // Value_Id 3
	ctx.values[ir.Value_Id(1)] = 900
	ctx.values[ir.Value_Id(2)] = 901
	ctx.values[ir.Value_Id(3)] = 902

	fma := ir.Inst {
		op     = .FMA,
		type   = vec4_f32,
		result = 4,
	}
	start := len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, fma, {ir.Value_Id(1), ir.Value_Id(2), ir.Value_Id(3)}))
	words := writer.functions[start:]
	// First instruction: OpCompositeConstruct (80) splatting scalar 901 into 4 lanes.
	testing.expect_value(t, words[0] & 0xffff, u32(80))
	testing.expect_value(t, words[0] >> 16, u32(7))
	splat_id := words[2]
	testing.expect_value(t, words[3], u32(901))
	testing.expect_value(t, words[4], u32(901))
	testing.expect_value(t, words[5], u32(901))
	testing.expect_value(t, words[6], u32(901))
	// Second instruction: OpExtInst (12) GLSL.std.450 Fma (50) with (900, splat_id, 902).
	testing.expect_value(t, words[7] & 0xffff, u32(12))
	testing.expect_value(t, words[11], u32(50))
	testing.expect_value(t, words[12], u32(900))
	testing.expect_value(t, words[13], splat_id)
	testing.expect_value(t, words[14], u32(902))
}

@(test)
writer_word_limit_and_single_constituent_construct :: proc(t: ^testing.T) {
	// 1. Word-limit guard refuses >65535-word instructions without truncating.
	section := make(Words)
	defer delete(section)
	ok_ops := make([]u32, WORD_LIMIT - 1) // 65534 operands + 1 header = 65535 words
	defer delete(ok_ops)
	testing.expect(t, emit_op_words(&section, 80, ok_ops))
	testing.expect_value(t, section[0] >> 16, u32(WORD_LIMIT))
	testing.expect_value(t, len(section), WORD_LIMIT)

	too_many := make([]u32, WORD_LIMIT) // 65535 operands + 1 header = 65536 words (overflow)
	defer delete(too_many)
	before := len(section)
	testing.expect(t, !emit_op_words(&section, 80, too_many))
	testing.expect_value(t, len(section), before)

	long_str := make([]u8, WORD_LIMIT * 4)
	defer delete(long_str)
	for &ch in long_str { ch = 'a' }
	testing.expect(t, !emit_string(&section, 10, string(long_str)))
	testing.expect_value(t, len(section), before)

	testing.expect(t, !emit_string(&section, 10, "ab\x00cd"))
	testing.expect_value(t, len(section), before)

	// 2. Single-constituent identity CONSTRUCT forwards operand instead of emitting OpCompositeConstruct.
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)

	vec4_f32 := ir.type_intern(&module.types, ir.Vector{types.f32, 4})
	one_field := ir.type_intern(&module.types, ir.Struct{identity = {0, 99}, fields = {{type = types.f32}}})
	fn: ir.Function
	fn.allocator = context.allocator
	ctx.function = &fn
	defer {
		delete(fn.values)
		delete(fn.blocks)
		delete(fn.instructions)
		delete(fn.operands)
	}
	append(&fn.values, ir.Value_Def{type = vec4_f32}) // Value_Id 1
	append(&fn.values, ir.Value_Def{type = types.f32}) // Value_Id 2
	ctx.values[ir.Value_Id(1)] = 900
	ctx.values[ir.Value_Id(2)] = 901

	start := len(writer.functions)
	id_construct := ir.Inst{op = .CONSTRUCT, type = vec4_f32, result = 3}
	testing.expect(t, emit_instruction(&ctx, id_construct, {ir.Value_Id(1)}))
	testing.expect_value(t, len(writer.functions), start)
	testing.expect_value(t, ctx.values[ir.Value_Id(3)], u32(900))

	// Mismatched single-constituent vector CONSTRUCT is refused.
	bad_construct := ir.Inst{op = .CONSTRUCT, type = vec4_f32, result = 4}
	testing.expect(t, !emit_instruction(&ctx, bad_construct, {ir.Value_Id(2)}))

	// 1-field struct CONSTRUCT still emits OpCompositeConstruct (different type).
	struct_construct := ir.Inst{op = .CONSTRUCT, type = one_field, result = 5}
	testing.expect(t, emit_instruction(&ctx, struct_construct, {ir.Value_Id(2)}))
	testing.expect(t, instr_has_opcode(writer.functions[start:], 80))
}

@(test)
isnormal_uses_exponent_bit_mask :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)

	start := len(writer.functions)
	isnorm := ir.Inst{op = .ISNORMAL, type = types.b32, result = 1}
	testing.expect(t, emit_instruction(&ctx, isnorm, {ir.Type_Id(types.f32), ir.Value_Id(900)}))
	ops := instr_opcodes(writer.functions[start:])
	// Expect: OpBitcast (124), OpBitwiseAnd (199), OpINotEqual (171), OpINotEqual (171), OpLogicalAnd (167).
	testing.expect(t, slice_equal_u32(ops, []u32{124, 199, 171, 171, 167}))
}

@(test)
minmax_vector_scalar_broadcast :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)

	vec4_f32 := ir.type_intern(&module.types, ir.Vector{types.f32, 4})
	fn: ir.Function
	fn.allocator = context.allocator
	ctx.function = &fn
	defer {
		delete(fn.values)
		delete(fn.blocks)
		delete(fn.instructions)
		delete(fn.operands)
	}
	append(&fn.values, ir.Value_Def{type = vec4_f32}) // 1
	append(&fn.values, ir.Value_Def{type = types.f32}) // 2
	ctx.values[ir.Value_Id(1)] = 900
	ctx.values[ir.Value_Id(2)] = 901

	fmin := ir.Inst{op = .FMIN, type = vec4_f32, result = 3}
	start := len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, fmin, {ir.Value_Id(1), ir.Value_Id(2)}))
	words := writer.functions[start:]
	testing.expect_value(t, words[0] & 0xffff, u32(80)) // OpCompositeConstruct splat
	testing.expect_value(t, words[7] & 0xffff, u32(12)) // OpExtInst NMin (79)
	testing.expect_value(t, words[11], u32(79))
}

@(test)
non_arithmetic_ops_skip_no_contraction :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)

	f16 := ir.type_intern(&module.types, ir.Scalar.F16)
	ops := [?]ir.Op{.FABS, .FFLOOR, .FCEIL, .FTRUNC, .FROUND, .FSIGN, .FNEG}
	for op, index in ops {
		inst := ir.Inst{op = op, type = types.f32, result = ir.Value_Id(index + 1)}
		testing.expect(t, emit_instruction(&ctx, inst, {ir.Value_Id(900)}))
	}
	conv := ir.Inst{op = .CONVERT, type = f16, result = 20}
	testing.expect(t, emit_instruction(&ctx, conv, {ir.Type_Id(types.f32), ir.Value_Id(900)}))
	testing.expect_value(t, len(writer.decorations), 0)
}
