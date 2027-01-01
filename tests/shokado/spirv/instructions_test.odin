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
mul24_mad24 :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)

	cases := []struct {
		op:     ir.Op,
		type:   ir.Type_Id,
		ar:     int,
		bfe_op: u32,
		is_mad: bool,
	}{
		{.IMUL24, types.i32, 2, 202, false},
		{.UMUL24, types.vec4_u32, 2, 203, false},
		{.IMAD24, types.vec4_i32, 3, 202, true},
		{.UMAD24, types.u32, 3, 203, true},
	}
	all_ops := [3]ir.Operand{ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902)}
	for c, i in cases {
		start := len(writer.functions)
		inst := ir.Inst{op = c.op, type = c.type, result = ir.Value_Id(10 + i)}
		testing.expect(t, emit_instruction(&ctx, inst, all_ops[:c.ar]))
		emitted := writer.functions[start:]
		testing.expect(t, instr_has_opcode(emitted, c.bfe_op))
		testing.expect(t, instr_has_opcode(emitted, 132))
		testing.expect(t, instr_has_opcode(emitted, 128) == c.is_mad)
	}

	sig := ir.type_intern(&module.types, ir.Signature{result = types.i32})
	fn_id := ir.function_add(&module, ir.name_intern(&module, "mad24_bfe"), sig, .Specialized)
	fn := ir.function_get(&module, fn_id)
	b := ir.builder_init(fn)
	ir.builder_block(&b)
	a_id := ir.builder_emit(&b, .IBFE, types.i32, {ir.Value_Id(900), ir.Literal_Operand(0), ir.Literal_Operand(8)})
	a_val := ir.inst_get(fn, a_id).result
	c_id := ir.builder_emit(&b, .IBFE, types.i32, {ir.Value_Id(901), ir.Literal_Operand(0), ir.Literal_Operand(8)})
	c_val := ir.inst_get(fn, c_id).result
	ctx.function = fn
	ctx.values[a_val] = 903
	ctx.values[c_val] = 904
	start := len(writer.functions)
	inst := ir.Inst{op = .IMAD24, type = types.i32, result = 20}
	testing.expect(t, emit_instruction(&ctx, inst, {a_val, c_val, ir.Value_Id(902)}))
	emitted := writer.functions[start:]
	testing.expect(t, !instr_has_opcode(emitted, 202))
	testing.expect(t, instr_has_opcode(emitted, 132))
	testing.expect(t, instr_has_opcode(emitted, 128))

	// Unwrap BITCAST over UBFE(8) and accept BAND(0xff) / small literal consts.
	ub := ir.builder_emit(&b, .UBFE, types.u32, {ir.Value_Id(900), ir.Literal_Operand(0), ir.Literal_Operand(8)})
	ub_val := ir.inst_get(fn, ub).result
	bc := ir.builder_emit(&b, .BITCAST, types.i32, {types.u32, ub_val})
	bc_val := ir.inst_get(fn, bc).result
	msk := ir.builder_emit(&b, .BAND, types.i32, {ir.Value_Id(901), ir.Literal_Operand(0xff)})
	msk_val := ir.inst_get(fn, msk).result
	ctx.values[bc_val] = 905
	ctx.values[msk_val] = 906
	start = len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, ir.Inst{op = .IMAD24, type = types.i32, result = 21}, {bc_val, msk_val, ir.Value_Id(902)}))
	emitted = writer.functions[start:]
	testing.expect(t, !instr_has_opcode(emitted, 202))
	testing.expect(t, instr_has_opcode(emitted, 132))
	testing.expect(t, instr_has_opcode(emitted, 128))

	for t_id, idx in ([]ir.Type_Id{types.i32, types.vec4_u32}) {
		start = len(writer.functions)
		mad_inst := ir.Inst{op = .IMAD, type = t_id, result = ir.Value_Id(30 + idx)}
		testing.expect(t, emit_instruction(&ctx, mad_inst, all_ops[:3]))
		emitted = writer.functions[start:]
		testing.expect(t, !instr_has_opcode(emitted, 202) && !instr_has_opcode(emitted, 203))
		testing.expect(t, instr_has_opcode(emitted, 132))
		testing.expect(t, instr_has_opcode(emitted, 128))
	}
}

@(test)
lowered_arith_p1 :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)

	i16_t := ir.type_intern(&module.types, ir.Scalar.I16)
	ops := [3]ir.Operand{ir.Value_Id(900), ir.Value_Id(901), ir.Value_Id(902)}
	cases := []struct {
		op:     ir.Op,
		type:   ir.Type_Id,
		ar:     int,
		expect: u32,
	}{
		{.IMULHI, types.i32, 2, 152},
		{.UMULHI, types.vec4_u32, 2, 151},
		{.IMADHI, types.i32, 3, 128},
		{.UMADHI, types.u32, 3, 128},
		{.IMULHI, i16_t, 2, 114},
		{.IMADSAT, types.i32, 3, 169},
		{.UMADSAT, types.u32, 3, 169},
		{.IMADSAT, i16_t, 3, 114},
		{.MSAD, types.u32, 3, 203},
		{.FSATURATE, types.f32, 1, 12},
		{.FLOG10, types.vec3_f32, 1, 133},
		{.FEXP10, types.f32, 1, 12},
		{.FSINPI, types.f32, 1, 12},
		{.FCOSPI, types.vec3_f32, 1, 12},
	}
	for c, i in cases {
		start := len(writer.functions)
		inst := ir.Inst{op = c.op, type = c.type, result = ir.Value_Id(40 + i)}
		testing.expect(t, emit_instruction(&ctx, inst, ops[:c.ar]))
		testing.expect(t, instr_has_opcode(writer.functions[start:], c.expect))
	}
}

@(test)
composites_and_issue65 :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)

	// Issue #65: single-operand non-identity vector CONSTRUCT must fail instead
	// of emitting invalid OpCompositeConstruct with 1 constituent.
	bad := ir.Inst{op = .CONSTRUCT, type = types.vec4_u32, result = 1}
	testing.expect(t, !emit_instruction(&ctx, bad, {ir.Value_Id(900)}))

	// Constant float splat emits OpConstantNull for zero (no runtime construct).
	g_start := len(writer.types_consts_globals)
	f_start := len(writer.functions)
	zero_vec := emit_float_splat(&ctx, types.vec3_f32, 0.0)
	testing.expect(t, zero_vec != 0)
	testing.expect(t, len(writer.functions) == f_start)
	testing.expect(t, instr_has_opcode(writer.types_consts_globals[g_start:], 46))

	// Replicated composites stay disabled by default; emit only when opted in.
	rep_mod: ir.Module
	rep_writer: Writer
	rep_ctx: Emit_Context
	rep_types: Instr_Types
	instr_setup(&rep_mod, &rep_writer, &rep_ctx, &rep_types, {replicated_composites = true})
	defer ir.module_destroy(&rep_mod)
	defer writer_destroy(&rep_writer)

	rep_inst := ir.Inst{op = .CONSTRUCT, type = rep_types.vec4_u32, result = 2}
	rep_start := len(rep_writer.functions)
	testing.expect(t, emit_instruction(&rep_ctx, rep_inst, {ir.Value_Id(900), ir.Value_Id(900), ir.Value_Id(900), ir.Value_Id(900)}))
	testing.expect(t, instr_has_opcode(rep_writer.functions[rep_start:], 4463))
	testing.expect(t, rep_writer.caps[6024])
	c_id := emit_constant(&rep_writer, .U32, 7)
	vec_id := emit_type(&rep_writer, &rep_mod.types, rep_types.vec4_u32)
	cg_start := len(rep_writer.types_consts_globals)
	testing.expect(t, emit_composite(&rep_writer, vec_id, c_id, c_id, c_id, c_id) != 0)
	testing.expect(t, instr_has_opcode(rep_writer.types_consts_globals[cg_start:], 4461))

	// Constant-only CONSTRUCT folds to OpConstantComposite in globals, not runtime.
	k1 := ir.const_intern(&module.constants, &module.types, types.u32, ir.Literal{{1}})
	k2 := ir.const_intern(&module.constants, &module.types, types.u32, ir.Literal{{2}})
	k3 := ir.const_intern(&module.constants, &module.types, types.u32, ir.Literal{{3}})
	k4 := ir.const_intern(&module.constants, &module.types, types.u32, ir.Literal{{4}})
	cf_start := len(writer.functions)
	cg2_start := len(writer.types_consts_globals)
	cc_inst := ir.Inst{op = .CONSTRUCT, type = types.vec4_u32, result = 3}
	testing.expect(t, emit_instruction(&ctx, cc_inst, {k1, k2, k3, k4}))
	testing.expect(t, len(writer.functions) == cf_start)
	testing.expect(t, instr_has_opcode(writer.types_consts_globals[cg2_start:], 44))

	// IROTATE lowers branchlessly without OpSelect (169).
	rot_start := len(writer.functions)
	testing.expect(t, emit_instruction(&ctx, ir.Inst{op = .IROTATE, type = types.u32, result = 4}, {ir.Value_Id(900), ir.Value_Id(901)}))
	rot_ops := writer.functions[rot_start:]
	testing.expect(t, !instr_has_opcode(rot_ops, 169))
	testing.expect(t, instr_has_opcode(rot_ops, 196))
	testing.expect(t, instr_has_opcode(rot_ops, 194))
	testing.expect(t, instr_has_opcode(rot_ops, 197))
}

@(test)
count_zeros_use_glsl_find :: proc(t: ^testing.T) {
	module: ir.Module
	writer: Writer
	ctx: Emit_Context
	types: Instr_Types
	instr_setup(&module, &writer, &ctx, &types, {})
	defer ir.module_destroy(&module)
	defer writer_destroy(&writer)
	u8_type := ir.type_intern(&module.types, ir.Scalar.U8)
	u16_type := ir.type_intern(&module.types, ir.Scalar.U16)
	u64_type := ir.type_intern(&module.types, ir.Scalar.U64)
	vec2_u64 := ir.type_intern(&module.types, ir.Vector{u64_type, 2})

	// ICLZ and ICTZ must not require the Intel integer-functions extension.
	// They lower to GLSL.std.450 FindUMsb (75) and FindILsb (73), one time for
	// 32-bit operands and two times for 64-bit operands.
	cases := []struct {
		type_id: ir.Type_Id,
		op:      ir.Op,
		find:    u32,
		count:   int,
	}{
		{types.u32, .ICLZ, 75, 1},
		{types.i32, .ICTZ, 73, 1},
		{u8_type, .ICLZ, 75, 1},
		{u16_type, .ICTZ, 73, 1},
		{types.vec4_u32, .ICLZ, 75, 1},
		{types.vec4_i32, .ICTZ, 73, 1},
		{u64_type, .ICLZ, 75, 2},
		{types.i64, .ICLZ, 75, 2},
		{types.i64, .ICTZ, 73, 2},
		{vec2_u64, .ICLZ, 75, 2},
	}
	for c, index in cases {
		start := len(writer.functions)
		inst := ir.Inst{op = c.op, type = c.type_id, result = ir.Value_Id(20 + index)}
		testing.expect(t, emit_instruction(&ctx, inst, {ir.Value_Id(900)}))
		words := writer.functions[start:]
		found := 0
		for i := 0; i + 4 < len(words); i += 1 {
			if (words[i] & 0xffff) == 12 && words[i + 4] == c.find {
				found += 1
			}
		}
		testing.expectf(t, found == c.count, "case %d: %d Find instructions, want %d", index, found, c.count)
	}
	testing.expect(t, !writer.caps[5584])
	testing.expect(t, !writer.exts["SPV_INTEL_shader_integer_functions2"])
}
