package spirv

import "../ir"

Emit_Context :: struct {
	writer:   ^Writer,
	module:   ^ir.Module,
	function: ^ir.Function,
	values:   map[ir.Value_Id]u32,
	globals:  map[ir.Global_Id]u32,
	blocks:   map[ir.Block_Id]u32,
	spec_ids: map[ir.Spec_Const_Id]u32,
	// Resources whose IR type is not a struct are declared as a one-field
	// Block struct in SPIR-V; accesses from their global need a leading
	// constant field index 0 that the IR does not carry.
	wrapped_globals:  map[ir.Global_Id]bool,
	// SPIR-V type id of the one-field Block struct for each wrapped global.
	wrapped_pointees: map[ir.Global_Id]u32,
	// Per-function promoted parameter slots: param_index -> wrapper Block
	// struct SPIR-V type id (0 means unpromoted).
	promoted_params:  map[^ir.Function][]u32,
	// Values in the current function that still hold a pointer to a
	// one-field Block wrapper struct (unfolded .GLOBALs or promoted params).
	wrapped_values:   map[ir.Value_Id]u32,
	// Cached per-function use indices (populated once per function).
	func_uses:        map[^ir.Function]Function_Uses,
	uses:             ^Function_Uses,
	// Per-function live masks over params+contexts (see live_mask in
	// control_flow.odin); prune_contexts enables dropping dead ones.
	// An empty mask compares equal to nil, so callers must not use nil
	// to test for failure or for pruning being enabled.
	prune_contexts: bool,
	live_contexts: map[^ir.Function][]bool,
	computing:     map[^ir.Function]bool,
	// Entry point local size, needed to materialize the WorkgroupSize
	// builtin as a constant composite (it may not be an OpVariable).
	local_size: ir.Local_Size,
}

@(private)
math_flags_of :: proc(ctx: ^Emit_Context, inst: ir.Inst) -> ir.Math_Flags {
	inherited: ir.Math_Flags
	if ctx.function != nil {inherited = ctx.function.math}
	return ir.math_flags_resolve(inst.math_policy, inst.math, inherited)
}

@(private)
scalar_of_type :: proc(table: ^ir.Type_Table, type: ir.Type_Id) -> (ir.Scalar, bool) {
	#partial switch data in ir.type_get(table, type) {
	case ir.Scalar:
		return data, true
	case ir.Enum:
		return scalar_of_type(table, data.base)
	case ir.Domain:
		return scalar_of_type(table, data.underlying)
	case ir.Vector:
		return scalar_of_type(table, data.element)
	case ir.Matrix:
		return scalar_of_type(table, data.element)
	}
	return {}, false
}

@(private)
scalar_with_class_bits :: proc(class: ir.Scalar_Class, bits: u8) -> (ir.Scalar, bool) {
	switch class {
	case .Bool:
		switch bits {
		case 8:
			return .B8, true
		case 16:
			return .B16, true
		case 32:
			return .B32, true
		}
	case .Sint:
		switch bits {
		case 8:
			return .I8, true
		case 16:
			return .I16, true
		case 32:
			return .I32, true
		case 64:
			return .I64, true
		}
	case .Uint:
		switch bits {
		case 8:
			return .U8, true
		case 16:
			return .U16, true
		case 32:
			return .U32, true
		case 64:
			return .U64, true
		}
	case .Float:
		switch bits {
		case 16:
			return .F16, true
		case 32:
			return .F32, true
		case 64:
			return .F64, true
		}
	}
	return {}, false
}

@(private)
operand_ir_type :: proc(ctx: ^Emit_Context, operand: ir.Operand) -> ir.Type_Id {
	#partial switch value in operand {
	case ir.Value_Id:
		if ctx.function != nil {return ir.value_get(ctx.function, value).type}
	case ir.Const_Id:
		return ir.const_get(&ctx.module.constants, value).type
	case ir.Type_Id:
		return value
	}
	return 0
}

@(private)
literal_word :: proc(ctx: ^Emit_Context, operand: ir.Operand) -> (u64, bool) {
	#partial switch value in operand {
	case ir.Literal_Operand:
		return u64(value), true
	case ir.Const_Id:
		constant := ir.const_get(&ctx.module.constants, value)
		if literal, ok := constant.value.(ir.Literal); ok && len(literal.lanes) == 1 {
			return literal.lanes[0], true
		}
	}
	return 0, false
}

@(private)
emit_literal :: proc(ctx: ^Emit_Context, type: ir.Type_Id, lanes: []u64, cursor: ^int) -> u32 {
	table := &ctx.module.types
	#partial switch data in ir.type_get(table, type) {
	case ir.Scalar:
		if cursor^ >= len(lanes) {return 0}
		lane := lanes[cursor^]
		cursor^ = cursor^ + 1
		return emit_constant(ctx.writer, data, lane)
	case ir.Enum:
		return emit_literal(ctx, data.base, lanes, cursor)
	case ir.Domain:
		return emit_literal(ctx, data.underlying, lanes, cursor)
	case ir.Vector:
		result_type := emit_type(ctx.writer, table, type)
		if result_type == 0 {return 0}
		parts := make([]u32, int(data.lanes))
		defer delete(parts)
		for index in 0 ..< int(data.lanes) {
			parts[index] = emit_literal(ctx, data.element, lanes, cursor)
			if parts[index] == 0 {return 0}
		}
		return emit_composite(ctx.writer, result_type, ..parts)
	case ir.Matrix:
		result_type := emit_type(ctx.writer, table, type)
		if result_type == 0 {return 0}
		column_type := ir.type_intern(table, ir.Vector{data.element, data.rows})
		parts := make([]u32, int(data.columns))
		defer delete(parts)
		for index in 0 ..< int(data.columns) {
			parts[index] = emit_literal(ctx, column_type, lanes, cursor)
			if parts[index] == 0 {return 0}
		}
		return emit_composite(ctx.writer, result_type, ..parts)
	case ir.Array:
		count, ok := data.count.(u64)
		if !ok {return 0}
		result_type := emit_type(ctx.writer, table, type)
		if result_type == 0 {return 0}
		parts := make([]u32, int(count))
		defer delete(parts)
		for index in 0 ..< int(count) {
			parts[index] = emit_literal(ctx, data.element, lanes, cursor)
			if parts[index] == 0 {return 0}
		}
		return emit_composite(ctx.writer, result_type, ..parts)
	case ir.Struct:
		result_type := emit_type(ctx.writer, table, type)
		if result_type == 0 {return 0}
		parts := make([dynamic]u32)
		defer delete(parts)
		for field in data.fields {
			if field.context_kind != nil {continue}
			part := emit_literal(ctx, field.type, lanes, cursor)
			if part == 0 {return 0}
			append(&parts, part)
		}
		return emit_composite(ctx.writer, result_type, ..parts[:])
	}
	return 0
}

@(private)
emit_const_id :: proc(ctx: ^Emit_Context, id: ir.Const_Id) -> u32 {
	constant := ir.const_get(&ctx.module.constants, id)
	if constant.type == 0 {return 0}
	table := &ctx.module.types
	switch value in constant.value {
	case ir.Literal:
		cursor := 0
		return emit_literal(ctx, constant.type, value.lanes, &cursor)
	case ir.Spec_Const_Id:
		// Reuse the OpSpecConstant emitted for iface.spec_constants (with
		// its default_value) when present; emitting a fresh one here with
		// a zero default would duplicate the SpecId decoration.
		spec := ctx.spec_ids[value]
		if spec == 0 {
			scalar, ok := scalar_of_type(table, constant.type)
			if !ok {return 0}
			spec = emit_constant(ctx.writer, scalar, 0, u32(value))
			if spec == 0 {return 0}
			if ctx.spec_ids != nil {ctx.spec_ids[value] = spec}
		}
		#partial switch data in ir.type_get(table, constant.type) {
		case ir.Vector:
			result_type := emit_type(ctx.writer, table, constant.type)
			if result_type == 0 {return 0}
			parts := make([]u32, int(data.lanes))
			defer delete(parts)
			for index in 0 ..< int(data.lanes) {parts[index] = spec}
			composite, _ := declare(ctx.writer, 51, result_type, 0, ..parts)
			return composite
		case ir.Scalar, ir.Enum, ir.Domain:
			return spec
		}
	case ir.Expr_Id:
	}
	return 0
}


operand_id :: proc(ctx: ^Emit_Context, operand: ir.Operand) -> u32 {
	#partial switch value in operand {
	case ir.Value_Id:
		return ctx.values[value]
	case ir.Const_Id:
		return emit_const_id(ctx, value)
	case ir.Global_Id:
		return ctx.globals[value]
	case ir.Literal_Operand:
		return emit_constant(ctx.writer, .U32, u64(value))
	case ir.Type_Id:
		return emit_type(ctx.writer, &ctx.module.types, value)
	}
	return 0
}

@(private)
resolve_operands :: proc(ctx: ^Emit_Context, operands: []ir.Operand, ids: []u32) -> bool {
	if len(ids) < len(operands) {return false}
	for operand, index in operands {
		ids[index] = operand_id(ctx, operand)
		if ids[index] == 0 {return false}
	}
	return true
}


@(private)
emit_op_typed :: proc(section: ^Words, opcode: u32, prefix: []u32, operands: []u32) -> bool {
	total := len(prefix) + len(operands)
	if total >= WORD_LIMIT {return false}
	if total <= 34 {
		words: [34]u32
		copy(words[:], prefix)
		copy(words[len(prefix):], operands)
		return emit_op_words(section, opcode, words[:total])
	}
	words := make([]u32, total, context.temp_allocator)
	copy(words[:], prefix)
	copy(words[len(prefix):], operands)
	return emit_op_words(section, opcode, words)
}

@(private)
emit_result_op :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	opcode: u32,
	operands: []u32,
	math := false,
) -> bool {
	if inst.result == 0 {return false}
	result_type := emit_type(ctx.writer, &ctx.module.types, inst.type)
	if result_type == 0 {return false}
	id := alloc_id(ctx.writer)
	if !emit_op_typed(&ctx.writer.functions, opcode, []u32{result_type, id}, operands) {return false}
	ctx.values[inst.result] = id
	if math {emit_math_decorations(ctx.writer, id, math_flags_of(ctx, inst), opcode_supports_no_contraction(opcode))}
	return true
}

@(private)
emit_temp_op :: proc(
	ctx: ^Emit_Context,
	result_type: ir.Type_Id,
	opcode: u32,
	operands: []u32,
	math := false,
	inst := ir.Inst{},
) -> u32 {
	type_id := emit_type(ctx.writer, &ctx.module.types, result_type)
	if type_id == 0 {return 0}
	id := alloc_id(ctx.writer)
	emit_op_typed(&ctx.writer.functions, opcode, []u32{type_id, id}, operands)
	if math {emit_math_decorations(ctx.writer, id, math_flags_of(ctx, inst), opcode_supports_no_contraction(opcode))}
	return id
}

@(private)
import_ext_inst :: proc(writer: ^Writer, name: string) -> u32 {
	if id, ok := writer.declarations[name]; ok {return id}
	id := alloc_id(writer)
	if !emit_string(&writer.ext_inst_imports, 11, name, id) {
		writer.overflow = true
		return 0
	}
	writer.declarations[name] = id
	return id
}

@(private)
emit_ext_result :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	set: u32,
	number: u32,
	operands: []u32,
	math := false,
) -> bool {
	if inst.result == 0 || set == 0 {return false}
	result_type := emit_type(ctx.writer, &ctx.module.types, inst.type)
	if result_type == 0 {return false}
	id := alloc_id(ctx.writer)
	emit_op_typed(&ctx.writer.functions, 12, []u32{result_type, id, set, number}, operands)
	ctx.values[inst.result] = id
	if math {
		// Only GLSL.std.450 Fma (50) is valid for NoContraction among ext insts.
		allow_nc := set == ctx.writer.glsl && number == 50
		emit_math_decorations(ctx.writer, id, math_flags_of(ctx, inst), allow_nc)
	}
	return true
}

@(private)
spirv_scope :: proc(scope: ir.Execution_Scope) -> u32 {
	switch scope {
	case .Device:
		return 1
	case .Workgroup:
		return 2
	case .Subgroup:
		return 3
	case .Thread:
		return 4
	}
	return 0
}

// spirv_semantics maps an IR ordering plus either an explicit memory-class
// bitmask (from std.bento BARRIER/FENCE calls) or the memory scope it applies
// to onto a SPIR-V memory semantics mask. The ordering bits are the
// std.bento constants (ACQUIRE 0x2, RELEASE 0x4, ACQUIRE_RELEASE 0x8);
// Sequential (0x10) is prohibited in Vulkan 1.2 and callers reject it cleanly.
// When explicit_classes is 0, the memory-class bit comes from the scope:
// Device storage is SPIR-V UniformMemory (std::STORAGE_MEMORY, 0x40),
// Workgroup is WorkgroupMemory (std::WORKGROUP_MEMORY, 0x100), and an image
// pointer adds ImageMemory (std::IMAGE_MEMORY, 0x800). Bare SubgroupMemory
// (0x80) is not emitted without an explicit storage class because Vulkan
// forbids it alone. When explicit_classes is non-zero (e.g. 0x140 for
// Workgroup + Storage), those bits are preserved verbatim so cross-wave
// storage barriers do not lose UniformMemory. Relaxed maps to 0 (None):
// Vulkan forbids storage-class memory bits with a relaxed memory order
// (VUID-StandaloneSpirv-MemorySemantics-10871).
@(private)
spirv_semantics :: proc(order: ir.Memory_Order, memory_scope: ir.Execution_Scope = .Thread, image_memory := false, explicit_classes: u32 = 0) -> u32 {
	if order == .Relaxed || order == .Sequential { return 0 }
	semantics: u32
	switch order {
	case .Relaxed, .Sequential:
	case .Acquire:
		semantics |= 0x2
	case .Release:
		semantics |= 0x4
	case .Acquire_Release:
		semantics |= 0x8
	}
	if explicit_classes != 0 {
		semantics |= explicit_classes & u32(ir.MEMORY_SEMANTICS_CLASS_MASK)
	} else {
		switch memory_scope {
		case .Device:
			semantics |= 0x40 // UniformMemory
		case .Workgroup:
			semantics |= 0x100 // WorkgroupMemory
		case .Subgroup, .Thread:
		}
	}
	if image_memory {semantics |= 0x800} // ImageMemory
	return semantics
}

@(private)
scope_constant :: proc(ctx: ^Emit_Context, scope: ir.Execution_Scope) -> u32 {
	if scope == .Thread {return 0}
	return emit_constant(ctx.writer, .U32, u64(spirv_scope(scope)))
}

@(private)
semantics_constant :: proc(ctx: ^Emit_Context, order: ir.Memory_Order, memory_scope: ir.Execution_Scope = .Thread, image_memory := false, explicit_classes: u32 = 0) -> u32 {
	return emit_constant(ctx.writer, .U32, u64(spirv_semantics(order, memory_scope, image_memory, explicit_classes)))
}

@(private)
emit_barrier :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if inst.op == .BARRIER {
		if len(operands) != 3 && len(operands) != 4 {return false}
		execution, exec_ok := operands[0].(ir.Execution_Scope)
		memory, mem_ok := operands[1].(ir.Execution_Scope)
		order, order_ok := operands[2].(ir.Memory_Order)
		if !exec_ok || !mem_ok || !order_ok || order == .Sequential {return false}
		explicit_classes: u32
		if len(operands) == 4 {
			raw, raw_ok := operands[3].(ir.Literal_Operand)
			if !raw_ok {return false}
			explicit_classes = u32(raw)
		}
		exec_id := scope_constant(ctx, execution)
		mem_id := scope_constant(ctx, memory)
		if exec_id == 0 || mem_id == 0 {return false}
		emit_op(&ctx.writer.functions, 224, exec_id, mem_id, semantics_constant(ctx, order, memory, false, explicit_classes))
		return true
	}
	if len(operands) != 2 && len(operands) != 3 {return false}
	memory, mem_ok := operands[0].(ir.Execution_Scope)
	order, order_ok := operands[1].(ir.Memory_Order)
	if !mem_ok || !order_ok || order == .Relaxed || order == .Sequential {return false}
	explicit_classes: u32
	if len(operands) == 3 {
		raw, raw_ok := operands[2].(ir.Literal_Operand)
		if !raw_ok {return false}
		explicit_classes = u32(raw)
	}
	mem_id := scope_constant(ctx, memory)
	if mem_id == 0 {return false}
	emit_op(&ctx.writer.functions, 225, mem_id, semantics_constant(ctx, order, memory, false, explicit_classes))
	return true
}

@(private)
emit_atomic :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	opcode: u32
	#partial switch inst.op {
	case .ATOMICLOAD:
		opcode = 227
	case .ATOMICSTORE:
		opcode = 228
	case .ATOMICXCHG:
		opcode = 229
	case .ATOMICCMPXCHG:
		opcode = 230
	case .ATOMICIADD:
		opcode = 234
	case .ATOMICISUB:
		opcode = 235
	case .ATOMICIMIN:
		opcode = 236
	case .ATOMICUMIN:
		opcode = 237
	case .ATOMICIMAX:
		opcode = 238
	case .ATOMICUMAX:
		opcode = 239
	case .ATOMICBAND:
		opcode = 240
	case .ATOMICBOR:
		opcode = 241
	case .ATOMICBXOR:
		opcode = 242
	case .ATOMICFADD:
		if !ctx.writer.target.options.atomic_float {return false}
		require_extension(ctx.writer, "SPV_EXT_shader_atomic_float_add")
		require_capability(ctx.writer, 6033)
		opcode = 6035
	case .ATOMICFMIN:
		if !ctx.writer.target.options.atomic_float {return false}
		require_extension(ctx.writer, "SPV_EXT_shader_atomic_float_min_max")
		require_capability(ctx.writer, 5612)
		opcode = 5614
	case .ATOMICFMAX:
		if !ctx.writer.target.options.atomic_float {return false}
		require_extension(ctx.writer, "SPV_EXT_shader_atomic_float_min_max")
		require_capability(ctx.writer, 5612)
		opcode = 5615
	case:
		return false
	}
	is_cmp := inst.op == .ATOMICCMPXCHG
	is_load := inst.op == .ATOMICLOAD
	expected := 3 if is_load else 5 if is_cmp else 4
	if len(operands) != expected {return false}
	scope, scope_ok := operands[len(operands) - 2].(ir.Execution_Scope)
	order, order_ok := operands[len(operands) - 1].(ir.Memory_Order)
	if !scope_ok || !order_ok || order == .Sequential {return false}
	pointer_type := operand_ir_type(ctx, operands[0])
	image_memory := false
	has_ref := false
	explicit_classes: u32
	scalar_type := operand_ir_type(ctx, operands[0])
	if ref, ok := ir.type_get(&ctx.module.types, pointer_type).(ir.Ref); ok {
		has_ref = true
		scalar_type = ref.target
		image_memory = ref.space == .Image
		#partial switch ref.space {
		case .Storage:
			explicit_classes = 0x40 // UniformMemory
		case .Workgroup:
			explicit_classes = 0x100 // WorkgroupMemory
		}
	}
	if inst.type != 0 && pointer_type == 0 {scalar_type = inst.type}
	{
		if scalar, scalar_ok := scalar_of_type(&ctx.module.types, scalar_type); scalar_ok {
			info := ir.scalar_info(scalar)
			if info.bits == 64 {
				if info.class == .Float {return false}
				require_capability(ctx.writer, 12)
			}
			if info.bits < 32 {return false}
		}
	}
	mem_scope: ir.Execution_Scope = .Thread if has_ref else scope
	scope_id := scope_constant(ctx, scope)
	sem_id := semantics_constant(ctx, order, mem_scope, image_memory, explicit_classes)
	pointer_id := operand_id(ctx, operands[0])
	if scope_id == 0 || pointer_id == 0 {return false}
	words: [8]u32
	count := 0
	words[count] = pointer_id
	count += 1
	words[count] = scope_id
	count += 1
	words[count] = sem_id
	count += 1
	if is_cmp {
		unequal_order: ir.Memory_Order = .Acquire if (order == .Acquire || order == .Acquire_Release) else .Relaxed
		words[count] = semantics_constant(ctx, unequal_order, mem_scope, image_memory, explicit_classes)
		count += 1
		value_id := operand_id(ctx, operands[2])
		expected_id := operand_id(ctx, operands[1])
		if value_id == 0 || expected_id == 0 {return false}
		words[count] = value_id
		count += 1
		words[count] = expected_id
		count += 1
	} else if !is_load {
		value_id := operand_id(ctx, operands[1])
		if value_id == 0 {return false}
		words[count] = value_id
		count += 1
	}
	if opcode == 228 {
		if !emit_op_words(&ctx.writer.functions, opcode, words[:count]) {
			ctx.writer.overflow = true
			return false
		}
		return true
	}
	return emit_result_op(ctx, inst, opcode, words[:count])
}

@(private)
emit_subgroup :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	opcode: u32
	is_scan := false
	is_float := false
	#partial switch inst.op {
	case .SIMDELECT:
		opcode = 333
		require_capability(ctx.writer, 61)
	case .SIMDALL:
		opcode, is_float = 334, false
	case .SIMDANY:
		opcode = 335
	case .SIMDIALLEQUAL, .SIMDFALLEQUAL, .SIMDBALLEQUAL:
		opcode = 336
	case .SIMDBROADCAST:
		opcode = 337
	case .SIMDBROADCASTFIRST:
		opcode = 338
	case .SIMDBALLOT:
		opcode = 339
	case .SIMDINVERSEBALLOT:
		opcode = 340
	case .SIMDBALLOTBIT:
		opcode = 341
	case .SIMDBALLOTCOUNT:
		opcode = 342
	case .SIMDBALLOTLSB:
		opcode = 343
	case .SIMDBALLOTMSB:
		opcode = 344
	case .SIMDSHUFFLE:
		opcode = 345
	case .SIMDSHUFFLEXOR:
		opcode = 346
	case .SIMDSHUFFLEUP:
		opcode = 347
	case .SIMDSHUFFLEDOWN:
		opcode = 348
	case .SIMDIADD:
		opcode, is_scan = 349, true
	case .SIMDFADD:
		opcode, is_scan, is_float = 350, true, true
	case .SIMDIMUL:
		opcode, is_scan = 351, true
	case .SIMDFMUL:
		opcode, is_scan, is_float = 352, true, true
	case .SIMDIMIN:
		opcode, is_scan = 353, true
	case .SIMDUMIN:
		opcode, is_scan = 354, true
	case .SIMDFMIN:
		opcode, is_scan, is_float = 355, true, true
	case .SIMDIMAX:
		opcode, is_scan = 356, true
	case .SIMDUMAX:
		opcode, is_scan = 357, true
	case .SIMDFMAX:
		opcode, is_scan, is_float = 358, true, true
	case .SIMDBAND:
		opcode, is_scan = 359, true
	case .SIMDBOR:
		opcode, is_scan = 360, true
	case .SIMDBXOR:
		opcode, is_scan = 361, true
	case .SIMDLAND:
		opcode, is_scan = 362, true
	case .SIMDLOR:
		opcode, is_scan = 363, true
	case .SIMDBNE:
		opcode, is_scan = 364, true
	case .QUADBROADCAST:
		opcode = 365
	case .QUADSWAP:
		opcode = 366
	case .SIMDROTATE:
		if !ctx.writer.target.options.subgroup_rotate {return false}
		require_extension(ctx.writer, "SPV_KHR_subgroup_rotate")
		require_capability(ctx.writer, 6026)
		opcode = 4431
	case:
		return false
	}
	require_capability(ctx.writer, 61)
	#partial switch inst.op {
	case .SIMDALL, .SIMDANY, .SIMDIALLEQUAL, .SIMDFALLEQUAL, .SIMDBALLEQUAL:
		require_capability(ctx.writer, 62)
	case .SIMDBALLOT,
	     .SIMDINVERSEBALLOT,
	     .SIMDBALLOTBIT,
	     .SIMDBALLOTCOUNT,
	     .SIMDBALLOTLSB,
	     .SIMDBALLOTMSB,
	     .SIMDBROADCAST,
	     .SIMDBROADCASTFIRST:
		require_capability(ctx.writer, 64)
	case .SIMDSHUFFLE, .SIMDSHUFFLEXOR:
		require_capability(ctx.writer, 65)
	case .SIMDSHUFFLEUP, .SIMDSHUFFLEDOWN:
		require_capability(ctx.writer, 66)
	case .QUADBROADCAST, .QUADSWAP:
		require_capability(ctx.writer, 68)
	}
	if is_scan {require_capability(ctx.writer, 63)}
	if is_scan && len(operands) == 3 {require_capability(ctx.writer, 67)}
	first := 0
	#partial switch inst.op {
	case .SIMDIALLEQUAL, .SIMDFALLEQUAL, .SIMDBALLEQUAL:
		first = 1
		if len(operands) != 2 {return false}
	}
	scope_id := emit_constant(ctx.writer, .U32, 3)
	if scope_id == 0 {return false}
	words: [16]u32
	count := 0
	words[count] = scope_id
	count += 1
	if is_scan || inst.op == .SIMDBALLOTCOUNT {
		if len(operands) < first + 2 {return false}
		operation, ok := literal_word(ctx, operands[first + 1])
		if !ok {return false}
		if is_scan && len(operands) == first + 3 {operation = 3}
		words[count] = u32(operation)
		count += 1
	}
	if inst.op == .SIMDELECT {
		if len(operands) != 0 {return false}
		return emit_result_op(ctx, inst, opcode, words[:count])
	}
	value_id := operand_id(ctx, operands[first])
	if value_id == 0 {return false}
	words[count] = value_id
	count += 1
	if is_scan {
		if len(operands) == first + 3 {
			cluster, ok := literal_word(ctx, operands[first + 2])
			if !ok {return false}
			cluster_id := emit_constant(ctx.writer, .U32, cluster)
			if cluster_id == 0 {return false}
			words[count] = cluster_id
			count += 1
		}
		return emit_result_op(ctx, inst, opcode, words[:count], is_float)
	}
	if inst.op == .SIMDBALLOTCOUNT {
		return emit_result_op(ctx, inst, opcode, words[:count])
	}
	if len(operands) > first + 1 {
		extra_id := operand_id(ctx, operands[first + 1])
		if extra_id == 0 {return false}
		words[count] = extra_id
		count += 1
	}
	return emit_result_op(ctx, inst, opcode, words[:count], is_float)
}

@(private)
convert_opcode :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	operands: []ir.Operand,
	opcode_out: ^u32,
	value_out: ^u32,
	already: ^bool,
) -> bool {
	if len(operands) != 2 {return false}
	named, named_ok := operands[0].(ir.Type_Id)
	if !named_ok {return false}
	value := operand_id(ctx, operands[1])
	if value == 0 {return false}
	value_out^ = value
	table := &ctx.module.types
	src_scalar, src_ok := scalar_of_type(table, named)
	dst_scalar, dst_ok := scalar_of_type(table, inst.type)
	if !src_ok || !dst_ok {return false}
	src := ir.scalar_info(src_scalar)
	dst := ir.scalar_info(dst_scalar)
	if src.class == .Bool || dst.class == .Bool {
		already^ = src.class == .Bool && dst.class == .Bool
		return already^
	}
	if src.class != .Float && dst.class == .Float {
		opcode_out^ = 111 if src.class == .Sint else 112
	} else if src.class == .Float && dst.class != .Float {
		opcode_out^ = 110 if dst.class == .Sint else 109
	} else if src.class == .Float && dst.class == .Float {
		if src.bits == dst.bits {
			already^ = true
			return true
		}
		opcode_out^ = 115
	} else if src.class != dst.class && src.bits == dst.bits {
		opcode_out^ = 124
	} else if src.bits != dst.bits {
		opcode_out^ = 114 if src.class == .Sint else 113
	} else {
		already^ = true
		return true
	}
	return true
}

@(private)
emit_convert_or_bitcast :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	operands: []ir.Operand,
) -> bool {
	if inst.op == .BITCAST {
		if len(operands) != 2 {return false}
		if _, ok := operands[0].(ir.Type_Id); !ok {return false}
		value := operand_id(ctx, operands[1])
		if value == 0 {return false}
		ids := [1]u32{value}
		return emit_result_op(ctx, inst, 124, ids[:])
	}
	opcode: u32
	value: u32
	already := false
	if !convert_opcode(ctx, inst, operands, &opcode, &value, &already) {return false}
	if already {
		ctx.values[inst.result] = value
		return true
	}
	is_bitcast_after_resize := (opcode == 113 || opcode == 114)
	named := operands[0].(ir.Type_Id)
	table := &ctx.module.types
	src_scalar, src_ok := scalar_of_type(table, named)
	dst_scalar, dst_ok := scalar_of_type(table, inst.type)
	if !src_ok || !dst_ok {return false}
	src := ir.scalar_info(src_scalar)
	dst := ir.scalar_info(dst_scalar)
	resized_value := value
	if is_bitcast_after_resize && src.class != dst.class {
		mid_scalar, mid_ok := scalar_with_class_bits(src.class, dst.bits)
		if !mid_ok {return false}
		mid_type := ir.Type_Id(0)
		#partial switch data in ir.type_get(table, inst.type) {
		case ir.Vector:
			mid_type = ir.type_intern(
				table,
				ir.Vector{ir.type_intern(table, ir.Scalar(mid_scalar)), data.lanes},
			)
		case ir.Scalar, ir.Enum, ir.Domain:
			mid_type = ir.type_intern(table, ir.Scalar(mid_scalar))
		case:
			return false
		}
		if mid_type == 0 {return false}
		resized_value = emit_temp_op(ctx, mid_type, opcode, []u32{value})
		if resized_value == 0 {return false}
		ids := [1]u32{resized_value}
		return emit_result_op(ctx, inst, 124, ids[:])
	}
	ids := [1]u32{resized_value}
	math := src.class == .Float || dst.class == .Float
	return emit_result_op(ctx, inst, opcode, ids[:], math && opcode == 115)
}

@(private)
emit_extract :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if len(operands) != 2 {return false}
	composite := operand_id(ctx, operands[0])
	if composite == 0 {return false}
	if index, ok := literal_word(ctx, operands[1]); ok {
		ids := [2]u32{composite, u32(index)}
		return emit_result_op(ctx, inst, 81, ids[:])
	}
	index_id := operand_id(ctx, operands[1])
	if index_id == 0 {return false}
	ids := [2]u32{composite, index_id}
	return emit_result_op(ctx, inst, 77, ids[:])
}

@(private)
emit_insert :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if len(operands) != 3 {return false}
	aggregate := operand_id(ctx, operands[0])
	part := operand_id(ctx, operands[1])
	if aggregate == 0 || part == 0 {return false}
	if index, ok := literal_word(ctx, operands[2]); ok {
		ids := [3]u32{part, aggregate, u32(index)}
		return emit_result_op(ctx, inst, 82, ids[:])
	}
	index_id := operand_id(ctx, operands[2])
	if index_id == 0 {return false}
	ids := [3]u32{aggregate, part, index_id}
	return emit_result_op(ctx, inst, 78, ids[:])
}

emit_array_length :: proc(
	ctx: ^Emit_Context,
	result_type: ir.Type_Id,
	structure: ir.Operand,
	member: u32,
) -> u32 {
	type_id := emit_type(ctx.writer, &ctx.module.types, result_type)
	if type_id == 0 {return 0}
	struct_id := operand_id(ctx, structure)
	if struct_id == 0 {return 0}
	id := alloc_id(ctx.writer)
	emit_op(&ctx.writer.functions, 68, type_id, id, struct_id, member)
	return id
}

emit_assume_true :: proc(ctx: ^Emit_Context, condition: ir.Operand) -> bool {
	if !ctx.writer.target.options.expect_assume {return false}
	require_extension(ctx.writer, "SPV_KHR_expect_assume")
	require_capability(ctx.writer, 5629)
	id := operand_id(ctx, condition)
	if id == 0 {return false}
	emit_op(&ctx.writer.functions, 5630, id)
	return true
}

emit_expect :: proc(
	ctx: ^Emit_Context,
	result: ir.Value_Id,
	type: ir.Type_Id,
	value, expected: ir.Operand,
) -> bool {
	if !ctx.writer.target.options.expect_assume || result == 0 {return false}
	require_extension(ctx.writer, "SPV_KHR_expect_assume")
	require_capability(ctx.writer, 5629)
	type_id := emit_type(ctx.writer, &ctx.module.types, type)
	if type_id == 0 {return false}
	value_id := operand_id(ctx, value)
	expected_id := operand_id(ctx, expected)
	if value_id == 0 || expected_id == 0 {return false}
	id := alloc_id(ctx.writer)
	emit_op(&ctx.writer.functions, 5631, type_id, id, value_id, expected_id)
	ctx.values[result] = id
	return true
}

@(private)
emit_extended_pair :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	operands: []ir.Operand,
	opcode: u32,
) -> bool {
	if inst.result == 0 || inst.secondary_result == 0 || len(operands) != 2 {return false}
	first_type := emit_type(ctx.writer, &ctx.module.types, inst.type)
	second_type := emit_type(ctx.writer, &ctx.module.types, inst.secondary_type)
	if first_type == 0 || second_type == 0 {return false}
	pair_type, _ := declare(ctx.writer, 30, 0, 0, first_type, second_type)
	ids: [2]u32
	if !resolve_operands(ctx, operands, ids[:]) {return false}
	both := alloc_id(ctx.writer)
	emit_op_typed(&ctx.writer.functions, opcode, []u32{pair_type, both}, ids[:])
	results := [2]ir.Value_Id{inst.result, inst.secondary_result}
	for result, index in results {
		type_id := first_type if index == 0 else second_type
		extract := alloc_id(ctx.writer)
		emit_op(&ctx.writer.functions, 81, type_id, extract, both, u32(index))
		ctx.values[result] = extract
	}
	return true
}

@(private)
emit_ext_pair :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	operands: []ir.Operand,
	number: u32,
) -> bool {
	if inst.result == 0 || inst.secondary_result == 0 || len(operands) != 1 {return false}
	first_type := emit_type(ctx.writer, &ctx.module.types, inst.type)
	second_type := emit_type(ctx.writer, &ctx.module.types, inst.secondary_type)
	if first_type == 0 || second_type == 0 {return false}
	pair_type, _ := declare(ctx.writer, 30, 0, 0, first_type, second_type)
	set := import_glsl_std_450(ctx.writer)
	value := operand_id(ctx, operands[0])
	if value == 0 {return false}
	both := alloc_id(ctx.writer)
	emit_op(&ctx.writer.functions, 12, pair_type, both, set, number, value)
	results := [2]ir.Value_Id{inst.result, inst.secondary_result}
	for result, index in results {
		type_id := first_type if index == 0 else second_type
		extract := alloc_id(ctx.writer)
		emit_op(&ctx.writer.functions, 81, type_id, extract, both, u32(index))
		ctx.values[result] = extract
	}
	return true
}

@(private)
emit_classify :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if len(operands) != 2 {return false}
	if _, ok := operands[0].(ir.Type_Id); !ok {return false}
	value := operand_id(ctx, operands[1])
	if value == 0 {return false}
	#partial switch inst.op {
	case .ISNAN:
		ids := [1]u32{value}
		return emit_result_op(ctx, inst, 156, ids[:])
	case .ISINF:
		ids := [1]u32{value}
		return emit_result_op(ctx, inst, 157, ids[:])
	case .ISFINITE:
		nan_id := emit_temp_op(ctx, inst.type, 156, []u32{value})
		inf_id := emit_temp_op(ctx, inst.type, 157, []u32{value})
		if nan_id == 0 || inf_id == 0 {return false}
		not_nan := emit_temp_op(ctx, inst.type, 168, []u32{nan_id})
		not_inf := emit_temp_op(ctx, inst.type, 168, []u32{inf_id})
		finite := emit_temp_op(ctx, inst.type, 167, []u32{not_nan, not_inf})
		if finite == 0 {return false}
		ctx.values[inst.result] = finite
		return true
	case .ISNORMAL:
		// Check exponent bits via unsigned bitcast: (exp != 0) && (exp != exp_mask).
		// This returns false for subnormals, ±0, ±Inf, and NaN.
		table := &ctx.module.types
		named := operands[0].(ir.Type_Id)
		float_scalar, scalar_ok := scalar_of_type(table, named)
		if !scalar_ok {return false}
		info := ir.scalar_info(float_scalar)
		if info.class != .Float {return false}
		uint_scalar: ir.Scalar
		exp_mask: u64
		switch info.bits {
		case 16:
			uint_scalar, exp_mask = .U16, 0x7c00
		case 32:
			uint_scalar, exp_mask = .U32, 0x7f800000
		case 64:
			uint_scalar, exp_mask = .U64, 0x7ff0000000000000
		case:
			return false
		}
		uint_scalar_type := ir.type_intern(table, uint_scalar)
		uint_type := uint_scalar_type
		mask_const: u32
		zero_const: u32
		if vector, is_vec := ir.type_get(table, named).(ir.Vector); is_vec {
			if vector.lanes == 0 || vector.lanes > 16 {return false}
			uint_type = ir.type_intern(table, ir.Vector{uint_scalar_type, vector.lanes})
			vec_id := emit_type(ctx.writer, table, uint_type)
			mask_scalar := emit_constant(ctx.writer, uint_scalar, exp_mask)
			if vec_id == 0 || mask_scalar == 0 {return false}
			parts: [16]u32
			for lane in 0 ..< int(vector.lanes) {parts[lane] = mask_scalar}
			mask_const = emit_composite(ctx.writer, vec_id, ..parts[:int(vector.lanes)])
			zero_const = emit_null(ctx.writer, vec_id)
		} else {
			mask_const = emit_constant(ctx.writer, uint_scalar, exp_mask)
			zero_const = emit_constant(ctx.writer, uint_scalar, 0)
		}
		if uint_type == 0 || mask_const == 0 || zero_const == 0 {return false}
		bits := emit_temp_op(ctx, uint_type, 124, []u32{value})
		exp := emit_temp_op(ctx, uint_type, 199, []u32{bits, mask_const})
		exp_nz := emit_temp_op(ctx, inst.type, 171, []u32{exp, zero_const})
		exp_nmax := emit_temp_op(ctx, inst.type, 171, []u32{exp, mask_const})
		if bits == 0 || exp == 0 || exp_nz == 0 || exp_nmax == 0 {return false}
		return emit_result_op(ctx, inst, 167, []u32{exp_nz, exp_nmax})
	}
	return false
}

@(private)
emit_matrix_product :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if len(operands) != 2 {return false}
	left_id := operand_id(ctx, operands[0])
	right_id := operand_id(ctx, operands[1])
	if left_id == 0 || right_id == 0 {return false}
	table := &ctx.module.types
	left_type := operand_ir_type(ctx, operands[0])
	right_type := operand_ir_type(ctx, operands[1])
	_, left_matrix := ir.type_get(table, left_type).(ir.Matrix)
	_, right_matrix := ir.type_get(table, right_type).(ir.Matrix)
	_, left_scalar := ir.type_get(table, left_type).(ir.Scalar)
	_, right_scalar := ir.type_get(table, right_type).(ir.Scalar)
	if left_scalar && !right_scalar {
		opcode: u32 = 143 if right_matrix else 142
		return emit_result_op(ctx, inst, opcode, []u32{right_id, left_id}, true)
	}
	if right_scalar && !left_scalar {
		opcode: u32 = 143 if left_matrix else 142
		return emit_result_op(ctx, inst, opcode, []u32{left_id, right_id}, true)
	}
	if left_matrix &&
	   right_matrix {return emit_result_op(ctx, inst, 146, []u32{left_id, right_id}, true)}
	if left_matrix {return emit_result_op(ctx, inst, 145, []u32{left_id, right_id}, true)}
	if right_matrix {return emit_result_op(ctx, inst, 144, []u32{left_id, right_id}, true)}
	return emit_result_op(ctx, inst, 133, []u32{left_id, right_id}, true)
}

@(private)
emit_dot :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if inst.op == .IDOT {
		if !ctx.writer.target.options.integer_dot_product || len(operands) != 2 {return false}
		require_extension(ctx.writer, "SPV_KHR_integer_dot_product")
		require_capability(ctx.writer, 6019)
		require_capability(ctx.writer, 6016)
		scalar, ok := scalar_of_type(&ctx.module.types, operand_ir_type(ctx, operands[0]))
		if !ok {return false}
		ids: [2]u32
		if !resolve_operands(ctx, operands, ids[:]) {return false}
		opcode: u32 = 4450 if ir.scalar_info(scalar).class == .Sint else 4451
		return emit_result_op(ctx, inst, opcode, ids[:])
	}
	if inst.op == .DOT4ADDI8 || inst.op == .DOT4ADDU8 {
		if !ctx.writer.target.options.integer_dot_product || len(operands) != 3 {return false}
		require_extension(ctx.writer, "SPV_KHR_integer_dot_product")
		require_capability(ctx.writer, 6019)
		require_capability(ctx.writer, 6018)
		first_id := operand_id(ctx, operands[0])
		second_id := operand_id(ctx, operands[1])
		addend_id := operand_id(ctx, operands[2])
		if first_id == 0 || second_id == 0 || addend_id == 0 {return false}
		opcode: u32 = 4450 if inst.op == .DOT4ADDI8 else 4451
		dot := emit_temp_op(ctx, inst.type, opcode, []u32{first_id, second_id, 0})
		if dot == 0 {return false}
		return emit_result_op(ctx, inst, 128, []u32{dot, addend_id})
	}
	if inst.op == .FDOT2ADD {
		if !ctx.writer.target.options.mixed_float_dot_product || len(operands) != 3 {return false}
		require_extension(ctx.writer, "SPV_VALVE_mixed_float_dot_product")
		require_capability(ctx.writer, 6912)
		ids: [3]u32
		if !resolve_operands(ctx, operands, ids[:]) {return false}
		return emit_result_op(ctx, inst, 6916, ids[:], true)
	}
	return false
}

// emit_indexed_load emits OpAccessChain + OpLoad of one member of base.
@(private)
emit_indexed_load :: proc(ctx: ^Emit_Context, base, storage, member: u32, index: u32) -> u32 {
	pointer_type := emit_pointer(ctx.writer, storage, member)
	index_id := emit_constant(ctx.writer, .U32, u64(index))
	if pointer_type == 0 || index_id == 0 { return 0 }
	access_id := alloc_id(ctx.writer)
	emit_op_typed(&ctx.writer.functions, 65, []u32{pointer_type, access_id, base}, []u32{index_id})
	load_id := alloc_id(ctx.writer)
	emit_op(&ctx.writer.functions, 61, member, load_id, access_id)
	return load_id
}

// emit_whole_global_load reconstructs a whole Block-backed global (a
// push-constant variable, a storage/uniform Block struct, or a wrapped
// one-field resource) as a plain value. The variable's pointee is the
// Block-decorated struct type while inst.type is the plain struct type:
// distinct SPIR-V types, so a direct OpLoad of the plain type from the
// Block pointer fails spirv-val. Load each field through an access chain
// and rebuild the plain aggregate with OpCompositeConstruct, which is
// valid on every SPIR-V version (unlike OpCopyLogical, 1.4+ only).
// Push-constant fields are addressed through their remapped indices; a
// field with no live push member reconstructs as a null constant, which
// is sound because the linker marks every field of a whole-loaded push
// global live (see immediate_usage in link/interface.odin), and fields
// absent from a hand-built interface are never read from the value.
@(private)
emit_whole_global_load :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> (bool, bool) {
	if len(operands) != 1 || inst.result == 0 { return false, false }
	pointer_value, is_value := operands[0].(ir.Value_Id)
	if !is_value || ctx.function == nil { return false, false }
	pointer_inst := ir.inst_get(ctx.function, ir.value_get(ctx.function, pointer_value).inst)
	if pointer_inst == nil || pointer_inst.op != .GLOBAL { return false, false }
	pointer_operands, operands_ok := ir.inst_operands(ctx.function, pointer_inst^)
	if !operands_ok || len(pointer_operands) != 1 { return false, false }
	global, is_global := pointer_operands[0].(ir.Global_Id)
	if !is_global { return false, false }
	global_data, global_ok := ir.global_get(ctx.module, global)
	if !global_ok { return false, false }
	_, is_immediate := global_data.binding.(ir.Immediate_Binding)
	_, is_storage := global_data.binding.(ir.Storage_Binding)
	_, is_constant := global_data.binding.(ir.Constant_Binding)
	if !is_immediate && !is_storage && !is_constant { return false, false }
	if global_data.type != inst.type { return false, false }
	base := ctx.globals[global]
	if base == 0 { return false, false }
	plain := emit_type(ctx.writer, &ctx.module.types, inst.type)
	if plain == 0 { return false, true }
	storage := u32(9) if is_immediate else u32(12) if is_storage else u32(2)
	if ctx.wrapped_globals[global] && !is_immediate {
		loaded_part := emit_indexed_load(ctx, base, storage, plain, 0)
		if loaded_part == 0 { return true, false }
		ctx.values[inst.result] = loaded_part
		return true, true
	}
	structure, is_struct := ir.type_get(&ctx.module.types, inst.type).(ir.Struct)
	if !is_struct { return false, false }
	layout, layout_err := ir.type_layout(&ctx.module.types, inst.type, structure.layout)
	if layout_err != .None { return true, false }
	parts := make([dynamic]u32, ctx.writer.allocator)
	defer delete(parts)
	sequence: u32 = 0
	for field, field_index in layout.fields {
		if !field.has_storage { continue }
		member := emit_type(ctx.writer, &ctx.module.types, structure.fields[field_index].type)
		if member == 0 { return true, false }
		if is_immediate {
			remapped, found := ctx.writer.declarations[push_remap_key(ctx.writer, global, u32(field_index))]
			if !found {
				null_part := emit_null(ctx.writer, member)
				if null_part == 0 { return true, false }
				append(&parts, null_part)
				sequence += 1
				continue
			}
			loaded_part := emit_indexed_load(ctx, base, storage, member, remapped)
			if loaded_part == 0 { return true, false }
			append(&parts, loaded_part)
		} else {
			loaded_part := emit_indexed_load(ctx, base, storage, member, sequence)
			if loaded_part == 0 { return true, false }
			append(&parts, loaded_part)
		}
		sequence += 1
	}
	if len(parts) == 0 { return true, false }
	return true, emit_result_op(ctx, inst, 80, parts[:])
}

emit_instruction :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	#partial switch inst.op {
	case .NOP:
		emit_op(&ctx.writer.functions, 0)
		return true
	case .UNDEF:
		return emit_result_op(ctx, inst, 1, nil)
	case .LOAD:
		if len(operands) != 1 {return false}
		handled, handled_ok := emit_whole_global_load(ctx, inst, operands)
		if handled { return handled_ok }
		type := emit_type(ctx.writer, &ctx.module.types, inst.type)
		if type == 0 || inst.result == 0 {return false}
		pointer := operand_id(ctx, operands[0])
		if pointer == 0 {return false}
		id := alloc_id(ctx.writer)
		ctx.values[inst.result] = id
		emit_op(&ctx.writer.functions, 61, type, id, pointer)
		return true
	case .STORE:
		if len(operands) != 2 {return false}
		pointer := operand_id(ctx, operands[0])
		value := operand_id(ctx, operands[1])
		if pointer == 0 || value == 0 {return false}
		emit_op(&ctx.writer.functions, 62, pointer, value)
		return true
	case .RETURN:
		if len(operands) == 0 {
			emit_op(&ctx.writer.functions, 253)
		} else {
			value := operand_id(ctx, operands[0])
			if value == 0 {return false}
			emit_op(&ctx.writer.functions, 254, value)
		}
		return true
	case .ASSUME:
		return !ctx.writer.target.options.expect_assume || emit_assume_true(ctx, operands[0])
	case .BARRIER, .FENCE:
		return emit_barrier(ctx, inst, operands)
	case .ATOMICLOAD,
	     .ATOMICSTORE,
	     .ATOMICXCHG,
	     .ATOMICCMPXCHG,
	     .ATOMICIADD,
	     .ATOMICISUB,
	     .ATOMICIMIN,
	     .ATOMICUMIN,
	     .ATOMICIMAX,
	     .ATOMICUMAX,
	     .ATOMICBAND,
	     .ATOMICBOR,
	     .ATOMICBXOR,
	     .ATOMICFADD,
	     .ATOMICFMIN,
	     .ATOMICFMAX:
		return emit_atomic(ctx, inst, operands)
	case .CONVERT, .BITCAST:
		return emit_convert_or_bitcast(ctx, inst, operands)
	case .ISNAN, .ISINF, .ISFINITE, .ISNORMAL:
		return emit_classify(ctx, inst, operands)
	case .IEQ,
	     .FEQ,
	     .BEQ,
	     .INE,
	     .FNE,
	     .BNE,
	     .ILT,
	     .ULT,
	     .FLT,
	     .ILEQ,
	     .ULEQ,
	     .FLEQ,
	     .IGT,
	     .UGT,
	     .FGT,
	     .IGEQ,
	     .UGEQ,
	     .FGEQ:
		if len(operands) != 3 {return false}
		if _, ok := operands[0].(ir.Type_Id); !ok {return false}
		opcode: u32
		#partial switch inst.op {
		case .IEQ:
			opcode = 170
		case .FEQ:
			opcode = 180
		case .BEQ:
			opcode = 164
		case .INE:
			opcode = 171
		case .FNE:
			opcode = 183
		case .BNE:
			opcode = 165
		case .ILT:
			opcode = 177
		case .ULT:
			opcode = 176
		case .FLT:
			opcode = 184
		case .ILEQ:
			opcode = 179
		case .ULEQ:
			opcode = 178
		case .FLEQ:
			opcode = 188
		case .IGT:
			opcode = 173
		case .UGT:
			opcode = 172
		case .FGT:
			opcode = 186
		case .IGEQ:
			opcode = 175
		case .UGEQ:
			opcode = 174
		case .FGEQ:
			opcode = 190
		case:
			return false
		}
		ids: [2]u32
		if !resolve_operands(ctx, operands[1:], ids[:]) {return false}
		// SPIR-V comparisons need both operands to share the named
		// vector type; Bento allows a scalar on either side.
		if !broadcast_binary_operands(ctx, operands[1:], ids[:], operands[0].(ir.Type_Id)) {return false}
		return emit_result_op(ctx, inst, opcode, ids[:])
	case .SELECT:
		if len(operands) != 3 || inst.result == 0 {return false}
		table := &ctx.module.types
		cond_type := operand_ir_type(ctx, operands[0])
		if mask, ok := ir.type_get(table, cond_type).(ir.Vector); ok {
			vector, is_vector := ir.type_get(table, inst.type).(ir.Vector)
			if !is_vector || mask.lanes != vector.lanes {return false}
			cond_type = mask.element
		}
		scalar, ok := ir.type_get(table, cond_type).(ir.Scalar)
		if !ok || ir.scalar_info(scalar).class != .Bool {return false}
		condition := operand_id(ctx, operands[0])
		arms: [2]u32
		if condition == 0 || !resolve_operands(ctx, operands[1:], arms[:]) {return false}
		if arms[0] == arms[1] {
			if !broadcast_binary_operands(ctx, operands[1:2], arms[:1], inst.type) {return false}
			ctx.values[inst.result] = arms[0]
			return true
		}
		if !broadcast_binary_operands(ctx, operands[1:], arms[:], inst.type) {return false}
		return emit_result_op(ctx, inst, 169, []u32{condition, arms[0], arms[1]})
	case .CONSTRUCT:
		if len(operands) == 0 {return false}
		if len(operands) == 1 {
			if operand_ir_type(ctx, operands[0]) == inst.type {
				value := operand_id(ctx, operands[0])
				if value == 0 {return false}
				ctx.values[inst.result] = value
				return true
			}
			if _, is_vec := ir.type_get(&ctx.module.types, inst.type).(ir.Vector); is_vec {
				return false
			}
		}
		ids := make([]u32, len(operands), ctx.writer.allocator)
		defer delete(ids, ctx.writer.allocator)
		if !resolve_operands(ctx, operands, ids) {return false}
		all_lit := true
		for op in operands {
			c, ok := op.(ir.Const_Id)
			if !ok { all_lit = false; break }
			if _, is_lit := ir.const_get(&ctx.module.constants, c).value.(ir.Literal); !is_lit {
				all_lit = false; break
			}
		}
		if all_lit && inst.result != 0 {
			result_type := emit_type(ctx.writer, &ctx.module.types, inst.type)
			if result_type == 0 {return false}
			ctx.values[inst.result] = emit_composite(ctx.writer, result_type, ..ids)
			return ctx.values[inst.result] != 0
		}
		if vec, is_vec := ir.type_get(&ctx.module.types, inst.type).(ir.Vector); is_vec && int(vec.lanes) == len(operands) && can_replicate(ctx.writer, ids) {
			require_extension(ctx.writer, "SPV_EXT_replicated_composites")
			require_capability(ctx.writer, 6024)
			return emit_result_op(ctx, inst, 4463, ids[:1])
		}
		return emit_result_op(ctx, inst, 80, ids)
	case .EXTRACT:
		return emit_extract(ctx, inst, operands)
	case .INSERT:
		return emit_insert(ctx, inst, operands)
	case .SHUFFLE:
		if len(operands) != 2 {return false}
		vector, ok := ir.type_get(&ctx.module.types, inst.type).(ir.Vector)
		if !ok {return false}
		mask, mask_ok := literal_word(ctx, operands[1])
		if !mask_ok {return false}
		source := operand_id(ctx, operands[0])
		if source == 0 {return false}
		words: [20]u32
		if int(vector.lanes) + 2 > len(words) {return false}
		words[0] = source
		words[1] = source
		for lane in 0 ..< int(vector.lanes) {
			words[2 + lane] = u32((mask >> uint(2 * lane)) & 3)
		}
		return emit_result_op(ctx, inst, 79, words[:2 + int(vector.lanes)])
	case .ACCESS:
		if len(operands) < 2 || len(operands) > 16 {return false}
		result_type := emit_type(ctx.writer, &ctx.module.types, inst.type)
		if result_type == 0 || inst.result == 0 {return false}
		base := operand_id(ctx, operands[0])
		if base == 0 {return false}
		// A wrapped (non-struct) resource global or promoted parameter is a
		// one-field Block struct in SPIR-V, so index field 0 before the IR indices.
		wrapped := false
		if base_value, is_value := operands[0].(ir.Value_Id); is_value {
			if ctx.uses != nil {
				wrapped = ctx.wrapped_values != nil && ctx.wrapped_values[base_value] != 0
			} else if ctx.function != nil {
				base_inst := ir.inst_get(ctx.function, ir.value_get(ctx.function, base_value).inst)
				if base_inst != nil && base_inst.op == .GLOBAL {
					if base_operands, operands_ok := ir.inst_operands(ctx.function, base_inst^); operands_ok && len(base_operands) == 1 {
						if global, is_global := base_operands[0].(ir.Global_Id); is_global && ctx.wrapped_globals[global] {
							global_data, global_ok := ir.global_get(ctx.module, global)
							ref, is_ref := ir.type_get(&ctx.module.types, base_inst.type).(ir.Ref)
							already_unwrapped := global_ok && global_data.type != base_inst.type && is_ref && ref.target == global_data.type
							if !already_unwrapped { wrapped = true }
						}
					}
				}
			}
		}
		ids: [16]u32
		offset := 0
		if wrapped {
			ids[0] = emit_constant(ctx.writer, .U32, 0)
			if ids[0] == 0 {return false}
			offset = 1
		}
		if len(operands) - 1 > len(ids) - offset {return false}
		if !resolve_operands(ctx, operands[1:], ids[offset:]) {return false}
		id := alloc_id(ctx.writer)
		emit_op_typed(
			&ctx.writer.functions,
			65,
			[]u32{result_type, id, base},
			ids[:len(operands) - 1 + offset],
		)
		ctx.values[inst.result] = id
		return true
	case .FCANONICALIZE:
		if len(operands) != 1 || inst.result == 0 {return false}
		value := operand_id(ctx, operands[0])
		if value == 0 {return false}
		ctx.values[inst.result] = value
		return true
	case .IADDC:
		return emit_extended_pair(ctx, inst, operands, 149)
	case .ISUBB:
		return emit_extended_pair(ctx, inst, operands, 150)
	case .UMULE:
		return emit_extended_pair(ctx, inst, operands, 151)
	case .IMULE:
		return emit_extended_pair(ctx, inst, operands, 152)
	case .FMODF:
		return emit_ext_pair(ctx, inst, operands, 36)
	case .FFREXP:
		return emit_ext_pair(ctx, inst, operands, 52)
	case .MFMUL:
		return emit_matrix_product(ctx, inst, operands)
	case .IDOT, .DOT4ADDI8, .DOT4ADDU8, .FDOT, .FDOT2ADD:
		if inst.op == .FDOT {
			if len(operands) != 2 {return false}
			ids: [2]u32
			if !resolve_operands(ctx, operands, ids[:]) {return false}
			return emit_result_op(ctx, inst, 148, ids[:], true)
		}
		return emit_dot(ctx, inst, operands)
	case .SIMDELECT,
	     .SIMDALL,
	     .SIMDANY,
	     .SIMDIALLEQUAL,
	     .SIMDFALLEQUAL,
	     .SIMDBALLEQUAL,
	     .SIMDBALLOT,
	     .SIMDINVERSEBALLOT,
	     .SIMDBALLOTBIT,
	     .SIMDBALLOTCOUNT,
	     .SIMDBALLOTLSB,
	     .SIMDBALLOTMSB,
	     .SIMDBROADCAST,
	     .SIMDBROADCASTFIRST,
	     .SIMDSHUFFLE,
	     .SIMDSHUFFLEXOR,
	     .SIMDSHUFFLEUP,
	     .SIMDSHUFFLEDOWN,
	     .SIMDROTATE,
	     .SIMDIADD,
	     .SIMDFADD,
	     .SIMDIMUL,
	     .SIMDFMUL,
	     .SIMDIMIN,
	     .SIMDUMIN,
	     .SIMDFMIN,
	     .SIMDIMAX,
	     .SIMDUMAX,
	     .SIMDFMAX,
	     .SIMDBAND,
	     .SIMDBOR,
	     .SIMDBXOR,
	     .SIMDLAND,
	     .SIMDLOR,
	     .SIMDBNE,
	     .QUADBROADCAST,
	     .QUADSWAP:
		return emit_subgroup(ctx, inst, operands)
	case .IMIN3, .UMIN3, .FMIN3, .IMAX3, .UMAX3, .FMAX3, .IMED3, .UMED3, .FMED3:
		if !ctx.writer.target.options.trinary_minmax {return false}
		require_extension(ctx.writer, "SPV_AMD_shader_trinary_minmax")
		set := import_ext_inst(ctx.writer, "SPV_AMD_shader_trinary_minmax")
		number: u32
		is_float := false
		#partial switch inst.op {
		case .FMIN3:
			number, is_float = 1, true
		case .UMIN3:
			number = 2
		case .IMIN3:
			number = 3
		case .FMAX3:
			number, is_float = 4, true
		case .UMAX3:
			number = 5
		case .IMAX3:
			number = 6
		case .FMED3:
			number, is_float = 7, true
		case .UMED3:
			number = 8
		case .IMED3:
			number = 9
		case:
			return false
		}
		if len(operands) != 3 {return false}
		ids: [3]u32
		if !resolve_operands(ctx, operands, ids[:]) {return false}
		return emit_ext_result(ctx, inst, set, number, ids[:], is_float)
	case .IADDSAT,
	     .UADDSAT,
	     .ISUBSAT,
	     .USUBSAT,
	     .IABSDIFF,
	     .UABSDIFF,
	     .IHADD,
	     .UHADD,
	     .IRHADD,
	     .URHADD:
		return emit_integer_pair(ctx, inst, operands)
	case .ICLZ, .ICTZ:
		return emit_count_zeros(ctx, inst, operands, inst.op == .ICLZ)
	}
	#partial switch inst.op {
	case .IADD:
		opcode := u32(128); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .FADD:
		opcode := u32(129); return emit_binary_core(ctx, inst, operands, opcode, true)
	case .ISUB:
		opcode := u32(130); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .FSUB:
		opcode := u32(131); return emit_binary_core(ctx, inst, operands, opcode, true)
	case .IMUL:
		opcode := u32(132); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .IMUL24, .UMUL24, .IMAD24, .UMAD24:
		return emit_mul24_mad24(ctx, inst, operands)
	case .IMAD:
		return emit_imad(ctx, inst, operands)
	case .IMULHI, .UMULHI, .IMADHI, .UMADHI:
		return emit_mulhi_madhi(ctx, inst, operands)
	case .IMADSAT, .UMADSAT:
		return emit_madsat(ctx, inst, operands)
	case .MSAD:
		return emit_msad(ctx, inst, operands)
	case .FSATURATE, .FLOG10, .FEXP10, .FSINPI, .FCOSPI:
		return emit_float_derived(ctx, inst, operands)
	case .FMUL:
		opcode := u32(133); return emit_binary_core(ctx, inst, operands, opcode, true)
	case .UDIV:
		opcode := u32(134); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .IDIV:
		opcode := u32(135); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .FDIV:
		opcode := u32(136); return emit_binary_core(ctx, inst, operands, opcode, true)
	case .UREM:
		opcode := u32(137); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .IREM:
		opcode := u32(138); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .FREM:
		opcode := u32(140); return emit_binary_core(ctx, inst, operands, opcode, true)
	case .INEG:
		opcode := u32(126); return emit_core(ctx, inst, operands, opcode, false)
	case .FNEG:
		opcode := u32(127); return emit_core(ctx, inst, operands, opcode, true)
	case .ANY:
		opcode := u32(154); return emit_core(ctx, inst, operands, opcode, false)
	case .ALL:
		opcode := u32(155); return emit_core(ctx, inst, operands, opcode, false)
	case .LAND:
		opcode := u32(167); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .LOR:
		opcode := u32(166); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .LNOT:
		opcode := u32(168); return emit_core(ctx, inst, operands, opcode, false)
	case .ISHL:
		opcode := u32(196); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .ISHR:
		opcode := u32(195); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .USHR:
		opcode := u32(194); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .IROTATE:
		return emit_irotate(ctx, inst, operands)
	case .BAND:
		opcode := u32(199); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .BOR:
		opcode := u32(197); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .BXOR:
		opcode := u32(198); return emit_binary_core(ctx, inst, operands, opcode, false)
	case .BNOT:
		opcode := u32(200); return emit_core(ctx, inst, operands, opcode, false)
	case .BFI:
		opcode := u32(201)
		if len(operands) != 4 {return false}
		return emit_core(ctx, inst, operands, opcode, false)
	case .IBFE:
		opcode := u32(202); return emit_core(ctx, inst, operands, opcode, false)
	case .UBFE:
		opcode := u32(203); return emit_core(ctx, inst, operands, opcode, false)
	case .BREV:
		opcode := u32(204); return emit_core(ctx, inst, operands, opcode, false)
	case .BCOUNT:
		opcode := u32(205); return emit_core(ctx, inst, operands, opcode, false)
	case .MTRANSPOSE:
		opcode := u32(84); return emit_core(ctx, inst, operands, opcode, false)
	}
	#partial switch inst.op {
	case .FABS:
		return emit_glsl(ctx, inst, operands, 4, true)
	case .IABS:
		return emit_glsl(ctx, inst, operands, 5, false)
	case .FSIGN:
		return emit_glsl(ctx, inst, operands, 6, true)
	case .ISIGN:
		return emit_glsl(ctx, inst, operands, 7, false)
	case .FFLOOR:
		return emit_glsl(ctx, inst, operands, 8, true)
	case .FCEIL:
		return emit_glsl(ctx, inst, operands, 9, true)
	case .FFRACT:
		return emit_glsl(ctx, inst, operands, 10, true)
	case .FRADIANS:
		return emit_glsl(ctx, inst, operands, 11, true)
	case .FDEGREES:
		return emit_glsl(ctx, inst, operands, 12, true)
	case .FSIN:
		return emit_glsl(ctx, inst, operands, 13, true)
	case .FCOS:
		return emit_glsl(ctx, inst, operands, 14, true)
	case .FTAN:
		return emit_glsl(ctx, inst, operands, 15, true)
	case .FASIN:
		return emit_glsl(ctx, inst, operands, 16, true)
	case .FACOS:
		return emit_glsl(ctx, inst, operands, 17, true)
	case .FATAN:
		return emit_glsl(ctx, inst, operands, 18, true)
	case .FSINH:
		return emit_glsl(ctx, inst, operands, 19, true)
	case .FCOSH:
		return emit_glsl(ctx, inst, operands, 20, true)
	case .FTANH:
		return emit_glsl(ctx, inst, operands, 21, true)
	case .FASINH:
		return emit_glsl(ctx, inst, operands, 22, true)
	case .FACOSH:
		return emit_glsl(ctx, inst, operands, 23, true)
	case .FATANH:
		return emit_glsl(ctx, inst, operands, 24, true)
	case .FATAN2:
		return emit_glsl(ctx, inst, operands, 25, true)
	case .FPOW:
		return emit_glsl(ctx, inst, operands, 26, true)
	case .FEXP:
		return emit_glsl(ctx, inst, operands, 27, true)
	case .FLOG:
		return emit_glsl(ctx, inst, operands, 28, true)
	case .FEXP2:
		return emit_glsl(ctx, inst, operands, 29, true)
	case .FLOG2:
		return emit_glsl(ctx, inst, operands, 30, true)
	case .FSQRT:
		return emit_glsl(ctx, inst, operands, 31, true)
	case .FRSQRT:
		return emit_glsl(ctx, inst, operands, 32, true)
	case .MFDET:
		return emit_glsl(ctx, inst, operands, 33, true)
	case .MFINV:
		return emit_glsl(ctx, inst, operands, 34, true)
	case .UMIN:
		return emit_glsl(ctx, inst, operands, 38, false, true)
	case .IMIN:
		return emit_glsl(ctx, inst, operands, 39, false, true)
	case .UMAX:
		return emit_glsl(ctx, inst, operands, 41, false, true)
	case .IMAX:
		return emit_glsl(ctx, inst, operands, 42, false, true)
	case .UCLAMP:
		return emit_glsl(ctx, inst, operands, 44, false)
	case .ICLAMP:
		return emit_glsl(ctx, inst, operands, 45, false)
	case .FMIX:
		return emit_glsl(ctx, inst, operands, 46, true)
	case .FSTEP:
		return emit_glsl(ctx, inst, operands, 48, true)
	case .FSMOOTHSTEP:
		return emit_glsl(ctx, inst, operands, 49, true)
	case .FMA:
		return emit_glsl(ctx, inst, operands, 50, true, true)
	case .FLDEXP:
		return emit_glsl(ctx, inst, operands, 53, true)
	case .PACKSNORM4X8:
		return emit_glsl(ctx, inst, operands, 54, false)
	case .PACKUNORM4X8:
		return emit_glsl(ctx, inst, operands, 55, false)
	case .PACKSNORM2X16:
		return emit_glsl(ctx, inst, operands, 56, false)
	case .PACKUNORM2X16:
		return emit_glsl(ctx, inst, operands, 57, false)
	case .PACKHALF2X16:
		return emit_glsl(ctx, inst, operands, 58, false)
	case .UNPACKSNORM2X16:
		return emit_glsl(ctx, inst, operands, 60, false)
	case .UNPACKUNORM2X16:
		return emit_glsl(ctx, inst, operands, 61, false)
	case .UNPACKHALF2X16:
		return emit_glsl(ctx, inst, operands, 62, false)
	case .UNPACKSNORM4X8:
		return emit_glsl(ctx, inst, operands, 63, false)
	case .UNPACKUNORM4X8:
		return emit_glsl(ctx, inst, operands, 64, false)
	case .FLENGTH:
		return emit_glsl(ctx, inst, operands, 66, true)
	case .FDIST:
		return emit_glsl(ctx, inst, operands, 67, true)
	case .FCROSS:
		return emit_glsl(ctx, inst, operands, 68, true)
	case .FNORMALIZE:
		return emit_glsl(ctx, inst, operands, 69, true)
	case .FFACEFORWARD:
		return emit_glsl(ctx, inst, operands, 70, true)
	case .FREFLECT:
		return emit_glsl(ctx, inst, operands, 71, true)
	case .FREFRACT:
		return emit_glsl(ctx, inst, operands, 72, true)
	case .ILSB:
		return emit_glsl(ctx, inst, operands, 73, false)
	case .IMSB:
		return emit_glsl(ctx, inst, operands, 74, false)
	case .UMSB:
		return emit_glsl(ctx, inst, operands, 75, false)
	case .FTRUNC:
		return emit_glsl(ctx, inst, operands, 3, true)
	case .FROUND:
		return emit_glsl(ctx, inst, operands, 2, true)
	case .FMIN:
		number: u32 = 37 if .No_NaN in math_flags_of(ctx, inst) else 79
		return emit_glsl(ctx, inst, operands, number, true, true)
	case .FMAX:
		number: u32 = 40 if .No_NaN in math_flags_of(ctx, inst) else 80
		return emit_glsl(ctx, inst, operands, number, true, true)
	case .FCLAMP:
		number: u32 = 43 if .No_NaN in math_flags_of(ctx, inst) else 81
		return emit_glsl(ctx, inst, operands, number, true)
	}
	return false
}

// is_scalar_ir_type reports whether type is a scalar rather than a vector.
@(private)
is_scalar_ir_type :: proc(table: ^ir.Type_Table, type: ir.Type_Id) -> bool {
	#partial switch _ in ir.type_get(table, type) {
	case ir.Scalar, ir.Enum, ir.Domain:
		return true
	}
	return false
}

// splat_scalar repeats one scalar id into every lane of a vector via
// OpCompositeConstruct. The instruction is emitted in the current function
// body so runtime operands precede it.
@(private)
splat_scalar :: proc(ctx: ^Emit_Context, result_type: ir.Type_Id, value: u32, lanes: int) -> u32 {
	if value == 0 || lanes <= 0 || lanes > 16 {return 0}
	if lanes == 1 {return value}
	if ctx.writer.target.options.replicated_composites {
		require_extension(ctx.writer, "SPV_EXT_replicated_composites")
		require_capability(ctx.writer, 6024)
		return emit_temp_op(ctx, result_type, 4463, []u32{value})
	}
	parts: [16]u32
	for lane in 0 ..< lanes {parts[lane] = value}
	return emit_temp_op(ctx, result_type, 80, parts[:lanes])
}

// broadcast_binary_operands splats scalar operands of a component-wise
// binary op to the result vector type. Bento permits vec op scalar and
// scalar op vec, but SPIR-V arithmetic, bitwise and comparison
// instructions require both operands to have the vector type. For
// comparisons result_type is the named vector operand type.
@(private)
broadcast_binary_operands :: proc(
	ctx: ^Emit_Context,
	operands: []ir.Operand,
	ids: []u32,
	result_type: ir.Type_Id,
) -> bool {
	if len(operands) != len(ids) {return false}
	vector, ok := ir.type_get(&ctx.module.types, result_type).(ir.Vector)
	if !ok || vector.lanes <= 1 {return true}
	table := &ctx.module.types
	for operand, index in operands {
		operand_type := operand_ir_type(ctx, operand)
		if operand_type == 0 || operand_type == result_type {continue}
		if _, is_vector := ir.type_get(table, operand_type).(ir.Vector); is_vector {continue}
		if !is_scalar_ir_type(table, operand_type) {continue}
		splatted := splat_scalar(ctx, result_type, ids[index], int(vector.lanes))
		if splatted == 0 {return false}
		ids[index] = splatted
	}
	return true
}

@(private)
is_24bit_operand :: proc(ctx: ^Emit_Context, operand: ir.Operand, signed: bool) -> bool {
	if c, is_const := operand.(ir.Const_Id); is_const {
		constant := ir.const_get(&ctx.module.constants, c)
		lit, is_lit := constant.value.(ir.Literal)
		if !is_lit || len(lit.lanes) == 0 {return false}
		for lane in lit.lanes {
			if signed {
				v := i32(u32(lane))
				if v < -(1 << 23) || v > (1 << 23) - 1 {return false}
			} else {
				if u32(lane) > 0x00ffffff {return false}
			}
		}
		return true
	}
	if ctx.function == nil {return false}
	cur := operand
	for depth := 0; depth < 8; depth += 1 {
		val, is_val := cur.(ir.Value_Id)
		if !is_val {return false}
		def := ir.inst_get(ctx.function, ir.value_get(ctx.function, val).inst)
		if def == nil {return false}
		ops, ok := ir.inst_operands(ctx.function, def^)
		if !ok {return false}
		#partial switch def.op {
		case .BITCAST:
			if len(ops) == 2 {
				cur = ops[1]
				continue
			}
			return false
		case .CONVERT:
			if len(ops) == 2 {
				if src_t, is_t := ops[0].(ir.Type_Id); is_t {
					if sc, sc_ok := scalar_of_type(&ctx.module.types, src_t); sc_ok {
						info := ir.scalar_info(sc)
						if info.class == .Sint && info.bits <= 24 && signed {return true}
						if info.class == .Uint && info.bits <= (23 if signed else 24) {return true}
					}
				}
			}
			return false
		case .IBFE:
			if len(ops) == 3 {
				if count, count_ok := literal_word(ctx, ops[2]); count_ok {
					return signed && count <= 24
				}
			}
			return false
		case .UBFE:
			if len(ops) == 3 {
				if count, count_ok := literal_word(ctx, ops[2]); count_ok {
					return count <= (23 if signed else 24)
				}
			}
			return false
		case .BAND:
			if len(ops) == 2 {
				limit: u32 = 0x007fffff if signed else 0x00ffffff
				for idx in 0 ..< 2 {
					if m, m_ok := literal_word(ctx, ops[idx]); m_ok && u32(m) <= limit {return true}
				}
			}
			return false
		case .USHR:
			if len(ops) == 2 {
				need: u64 = 9 if signed else 8
				if sh, sh_ok := literal_word(ctx, ops[1]); sh_ok && sh >= need {return true}
			}
			return false
		case .ISHR:
			if len(ops) == 2 && signed {
				if sh, sh_ok := literal_word(ctx, ops[1]); sh_ok && sh >= 8 {return true}
			}
			return false
		}
		return false
	}
	return false
}

@(private)
emit_mul24_mad24 :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	is_mad := inst.op == .IMAD24 || inst.op == .UMAD24
	signed := inst.op == .IMUL24 || inst.op == .IMAD24
	expected := 3 if is_mad else 2
	if len(operands) != expected || inst.result == 0 {return false}
	ids: [3]u32
	if !resolve_operands(ctx, operands, ids[:expected]) {return false}
	bfe_op: u32 = 202 if signed else 203
	zero_id, width_id: u32
	for i in 0 ..< 2 {
		if is_24bit_operand(ctx, operands[i], signed) {continue}
		if zero_id == 0 {
			zero_id = emit_constant(ctx.writer, .U32, 0)
			width_id = emit_constant(ctx.writer, .U32, 24)
			if zero_id == 0 || width_id == 0 {return false}
		}
		extracted := emit_temp_op(ctx, inst.type, bfe_op, []u32{ids[i], zero_id, width_id})
		if extracted == 0 {return false}
		ids[i] = extracted
	}
	if !is_mad {
		return emit_result_op(ctx, inst, 132, ids[:2])
	}
	product := emit_temp_op(ctx, inst.type, 132, ids[:2])
	if product == 0 {return false}
	return emit_result_op(ctx, inst, 128, []u32{product, ids[2]})
}

@(private)
emit_imad :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if len(operands) != 3 || inst.result == 0 {return false}
	ids: [3]u32
	if !resolve_operands(ctx, operands, ids[:]) {return false}
	product := emit_temp_op(ctx, inst.type, 132, ids[:2])
	if product == 0 {return false}
	return emit_result_op(ctx, inst, 128, []u32{product, ids[2]})
}

@(private)
emit_int_splat :: proc(ctx: ^Emit_Context, type: ir.Type_Id, bits: u64) -> u32 {
	table := &ctx.module.types
	scalar, ok := scalar_of_type(table, type)
	if !ok {return 0}
	elem := emit_constant(ctx.writer, scalar, bits)
	if elem == 0 {return 0}
	if vec, is_vec := ir.type_get(table, type).(ir.Vector); is_vec {
		vec_id := emit_type(ctx.writer, table, type)
		if vec_id == 0 {return 0}
		if bits == 0 {return emit_null(ctx.writer, vec_id)}
		parts: [16]u32
		for lane in 0 ..< int(vec.lanes) {parts[lane] = elem}
		return emit_composite(ctx.writer, vec_id, ..parts[:int(vec.lanes)])
	}
	return elem
}

@(private)
emit_float_splat :: proc(ctx: ^Emit_Context, type: ir.Type_Id, value: f64) -> u32 {
	table := &ctx.module.types
	scalar, ok := scalar_of_type(table, type)
	if !ok {return 0}
	raw: u64
	#partial switch scalar {
	case .F32:
		raw = u64(transmute(u32)f32(value))
	case .F64:
		raw = transmute(u64)value
	case .F16:
		raw = u64(transmute(u16)f16(value))
	case:
		return 0
	}
	elem := emit_constant(ctx.writer, scalar, raw)
	if elem == 0 {return 0}
	if vec, is_vec := ir.type_get(table, type).(ir.Vector); is_vec {
		vec_id := emit_type(ctx.writer, table, type)
		if vec_id == 0 {return 0}
		if raw == 0 {return emit_null(ctx.writer, vec_id)}
		parts: [16]u32
		for lane in 0 ..< int(vec.lanes) {parts[lane] = elem}
		return emit_composite(ctx.writer, vec_id, ..parts[:int(vec.lanes)])
	}
	return elem
}

@(private)
int_bool_type :: proc(ctx: ^Emit_Context, type: ir.Type_Id) -> ir.Type_Id {
	table := &ctx.module.types
	b32 := ir.type_intern(table, ir.Scalar.B32)
	if vec, is_vec := ir.type_get(table, type).(ir.Vector); is_vec {
		return ir.type_intern(table, ir.Vector{b32, vec.lanes})
	}
	return b32
}

@(private)
int_with_class_bits :: proc(ctx: ^Emit_Context, type: ir.Type_Id, class: ir.Scalar_Class, bits: u8) -> ir.Type_Id {
	table := &ctx.module.types
	sc, ok := scalar_with_class_bits(class, bits)
	if !ok {return 0}
	elem := ir.type_intern(table, sc)
	if vec, is_vec := ir.type_get(table, type).(ir.Vector); is_vec {
		return ir.type_intern(table, ir.Vector{elem, vec.lanes})
	}
	return elem
}

@(private)
emit_pair_ids :: proc(ctx: ^Emit_Context, type: ir.Type_Id, opcode: u32, a, b: u32) -> (lo, hi: u32, ok: bool) {
	elem_id := emit_type(ctx.writer, &ctx.module.types, type)
	if elem_id == 0 {return 0, 0, false}
	pair_type, _ := declare(ctx.writer, 30, 0, 0, elem_id, elem_id)
	both := alloc_id(ctx.writer)
	emit_op_typed(&ctx.writer.functions, opcode, []u32{pair_type, both}, []u32{a, b})
	lo = alloc_id(ctx.writer)
	hi = alloc_id(ctx.writer)
	emit_op(&ctx.writer.functions, 81, elem_id, lo, both, 0)
	emit_op(&ctx.writer.functions, 81, elem_id, hi, both, 1)
	return lo, hi, true
}

@(private)
emit_mulhi_madhi :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	signed := inst.op == .IMULHI || inst.op == .IMADHI
	add := inst.op == .IMADHI || inst.op == .UMADHI
	expected := 3 if add else 2
	if len(operands) != expected || inst.result == 0 {return false}
	scalar, ok := scalar_of_type(&ctx.module.types, inst.type)
	if !ok {return false}
	bits := ir.scalar_info(scalar).bits
	ids: [3]u32
	if !resolve_operands(ctx, operands, ids[:expected]) {return false}
	if bits < 32 {
		wide := int_with_class_bits(ctx, inst.type, .Sint if signed else .Uint, 32)
		if wide == 0 {return false}
		ext_op: u32 = 114 if signed else 113
		wa := emit_temp_op(ctx, wide, ext_op, []u32{ids[0]})
		wb := emit_temp_op(ctx, wide, ext_op, []u32{ids[1]})
		prod := emit_temp_op(ctx, wide, 132, []u32{wa, wb})
		shift := emit_int_splat(ctx, wide, u64(bits))
		shr_op: u32 = 195 if signed else 194
		res := emit_temp_op(ctx, wide, shr_op, []u32{prod, shift})
		if add {
			wc := emit_temp_op(ctx, wide, ext_op, []u32{ids[2]})
			res = emit_temp_op(ctx, wide, 128, []u32{res, wc})
		}
		if res == 0 {return false}
		return emit_result_op(ctx, inst, ext_op, []u32{res})
	}
	mul_op: u32 = 152 if signed else 151
	_, hi, pair_ok := emit_pair_ids(ctx, inst.type, mul_op, ids[0], ids[1])
	if !pair_ok {return false}
	if !add {
		ctx.values[inst.result] = hi
		return true
	}
	return emit_result_op(ctx, inst, 128, []u32{hi, ids[2]})
}

@(private)
emit_integer_pair :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	ids: [2]u32
	if len(operands) != 2 || !resolve_operands(ctx, operands, ids[:]) {return false}
	left, right := ids[0], ids[1]
	type := operand_ir_type(ctx, operands[0])
	scalar, ok := scalar_of_type(&ctx.module.types, type)
	if !ok {return false}
	info := ir.scalar_info(scalar)
	signed := info.class == .Sint
	#partial switch inst.op {
	case .IHADD, .UHADD, .IRHADD, .URHADD:
		round_up := inst.op == .IRHADD || inst.op == .URHADD
		base := emit_temp_op(ctx, type, 197 if round_up else 199, ids[:])
		different := emit_temp_op(ctx, type, 198, ids[:])
		one := emit_int_splat(ctx, type, 1)
		half := emit_temp_op(ctx, type, 195 if signed else 194, []u32{different, one})
		return emit_result_op(ctx, inst, 130 if round_up else 128, []u32{base, half})
	case .IABSDIFF, .UABSDIFF:
		less := emit_temp_op(ctx, int_bool_type(ctx, type), 177 if signed else 176, ids[:])
		forward := emit_temp_op(ctx, inst.type, 130, ids[:])
		reverse := emit_temp_op(ctx, inst.type, 130, []u32{right, left})
		return emit_result_op(ctx, inst, 169, []u32{less, reverse, forward})
	}
	subtract := inst.op == .ISUBSAT || inst.op == .USUBSAT
	result := emit_temp_op(ctx, type, 130 if subtract else 128, ids[:])
	bool_type := int_bool_type(ctx, type)
	zero := emit_int_splat(ctx, type, 0)
	if !signed {
		wrapped := emit_temp_op(ctx, bool_type, 172 if subtract else 176, []u32{result, left})
		limit := zero
		if !subtract {limit = emit_int_splat(ctx, type, ~u64(0) >> (64 - info.bits))}
		return emit_result_op(ctx, inst, 169, []u32{wrapped, limit, result})
	}
	reversed := emit_temp_op(ctx, bool_type, 173 if subtract else 177, []u32{result, left})
	negative := emit_temp_op(ctx, bool_type, 177, []u32{right, zero})
	overflow := emit_temp_op(ctx, bool_type, 165, []u32{reversed, negative})
	top := emit_int_splat(ctx, type, u64(info.bits - 1))
	sign := emit_temp_op(ctx, type, 195, []u32{left, top})
	maximum := emit_int_splat(ctx, type, (u64(1) << (info.bits - 1)) - 1)
	limit := emit_temp_op(ctx, type, 198, []u32{sign, maximum})
	return emit_result_op(ctx, inst, 169, []u32{overflow, limit, result})
}

@(private)
emit_madsat :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if len(operands) != 3 || inst.result == 0 {return false}
	signed := inst.op == .IMADSAT
	scalar, ok := scalar_of_type(&ctx.module.types, inst.type)
	if !ok {return false}
	bits := ir.scalar_info(scalar).bits
	ids: [3]u32
	if !resolve_operands(ctx, operands, ids[:]) {return false}
	glsl := import_glsl_std_450(ctx.writer)
	if bits < 32 {
		wide := int_with_class_bits(ctx, inst.type, .Sint if signed else .Uint, 32)
		if wide == 0 {return false}
		ext_op: u32 = 114 if signed else 113
		wa := emit_temp_op(ctx, wide, ext_op, []u32{ids[0]})
		wb := emit_temp_op(ctx, wide, ext_op, []u32{ids[1]})
		wc := emit_temp_op(ctx, wide, ext_op, []u32{ids[2]})
		prod := emit_temp_op(ctx, wide, 132, []u32{wa, wb})
		sum := emit_temp_op(ctx, wide, 128, []u32{prod, wc})
		max_val := (u64(1) << (bits - 1)) - 1 if signed else (u64(1) << bits) - 1
		min_val := (~max_val) & 0xffffffff if signed else 0
		lo_c := emit_int_splat(ctx, wide, min_val)
		hi_c := emit_int_splat(ctx, wide, max_val)
		clamp_fn: u32 = 45 if signed else 44
		clamped := alloc_id(ctx.writer)
		wide_id := emit_type(ctx.writer, &ctx.module.types, wide)
		emit_op(&ctx.writer.functions, 12, wide_id, clamped, glsl, clamp_fn, sum, lo_c, hi_c)
		return emit_result_op(ctx, inst, ext_op, []u32{clamped})
	}
	bool_t := int_bool_type(ctx, inst.type)
	zero := emit_int_splat(ctx, inst.type, 0)
	max_bits := (u64(1) << (bits - 1)) - 1 if signed else (~u64(0) >> (64 - bits))
	most := emit_int_splat(ctx, inst.type, max_bits)
	if !signed {
		lo, hi, p_ok := emit_pair_ids(ctx, inst.type, 151, ids[0], ids[1])
		if !p_ok {return false}
		s, carry, c_ok := emit_pair_ids(ctx, inst.type, 149, lo, ids[2])
		if !c_ok {return false}
		over := emit_temp_op(ctx, inst.type, 197, []u32{hi, carry})
		cond := emit_temp_op(ctx, bool_t, 171, []u32{over, zero})
		return emit_result_op(ctx, inst, 169, []u32{cond, most, s})
	}
	utype := int_with_class_bits(ctx, inst.type, .Uint, bits)
	if utype == 0 {return false}
	lo, hi, p_ok := emit_pair_ids(ctx, inst.type, 152, ids[0], ids[1])
	if !p_ok {return false}
	ulo := emit_temp_op(ctx, utype, 124, []u32{lo})
	uc := emit_temp_op(ctx, utype, 124, []u32{ids[2]})
	us, ucarry, c_ok := emit_pair_ids(ctx, utype, 149, ulo, uc)
	if !c_ok {return false}
	s := emit_temp_op(ctx, inst.type, 124, []u32{us})
	carry := emit_temp_op(ctx, inst.type, 124, []u32{ucarry})
	top := emit_int_splat(ctx, inst.type, u64(bits - 1))
	shifted := emit_temp_op(ctx, inst.type, 195, []u32{ids[2], top})
	partial := emit_temp_op(ctx, inst.type, 128, []u32{hi, shifted})
	t := emit_temp_op(ctx, inst.type, 128, []u32{partial, carry})
	sign := emit_temp_op(ctx, inst.type, 195, []u32{s, top})
	fits := emit_temp_op(ctx, bool_t, 170, []u32{t, sign})
	fill := emit_temp_op(ctx, inst.type, 195, []u32{t, top})
	limit := emit_temp_op(ctx, inst.type, 198, []u32{fill, most})
	return emit_result_op(ctx, inst, 169, []u32{fits, s, limit})
}

@(private)
emit_msad :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if len(operands) != 3 || inst.result == 0 {return false}
	ids: [3]u32
	if !resolve_operands(ctx, operands, ids[:]) {return false}
	glsl := import_glsl_std_450(ctx.writer)
	type_id := emit_type(ctx.writer, &ctx.module.types, inst.type)
	bool_t := int_bool_type(ctx, inst.type)
	zero := emit_int_splat(ctx, inst.type, 0)
	width := emit_constant(ctx.writer, .U32, 8)
	if type_id == 0 || zero == 0 || width == 0 {return false}
	acc := ids[2]
	for byte_idx in 0 ..< 4 {
		off := emit_constant(ctx.writer, .U32, u64(byte_idx * 8))
		rb := emit_temp_op(ctx, inst.type, 203, []u32{ids[0], off, width})
		sb := emit_temp_op(ctx, inst.type, 203, []u32{ids[1], off, width})
		hi := alloc_id(ctx.writer)
		lo := alloc_id(ctx.writer)
		emit_op(&ctx.writer.functions, 12, type_id, hi, glsl, 41, rb, sb)
		emit_op(&ctx.writer.functions, 12, type_id, lo, glsl, 38, rb, sb)
		diff := emit_temp_op(ctx, inst.type, 130, []u32{hi, lo})
		nz := emit_temp_op(ctx, bool_t, 171, []u32{rb, zero})
		term := emit_temp_op(ctx, inst.type, 169, []u32{nz, diff, zero})
		if byte_idx == 3 {
			return emit_result_op(ctx, inst, 128, []u32{acc, term})
		}
		acc = emit_temp_op(ctx, inst.type, 128, []u32{acc, term})
	}
	return false
}

@(private)
emit_float_derived :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if len(operands) != 1 || inst.result == 0 {return false}
	x := operand_id(ctx, operands[0])
	if x == 0 {return false}
	glsl := import_glsl_std_450(ctx.writer)
	type_id := emit_type(ctx.writer, &ctx.module.types, inst.type)
	if type_id == 0 {return false}
	#partial switch inst.op {
	case .FSATURATE:
		zero := emit_float_splat(ctx, inst.type, 0.0)
		one := emit_float_splat(ctx, inst.type, 1.0)
		if zero == 0 || one == 0 {return false}
		number: u32 = 43 if .No_NaN in math_flags_of(ctx, inst) else 81
		return emit_ext_result(ctx, inst, glsl, number, []u32{x, zero, one}, true)
	case .FLOG10:
		k := emit_float_splat(ctx, inst.type, 0.30102999566398119521373889472449)
		if k == 0 {return false}
		lg := alloc_id(ctx.writer)
		emit_op(&ctx.writer.functions, 12, type_id, lg, glsl, 30, x)
		return emit_result_op(ctx, inst, 133, []u32{lg, k}, true)
	case .FEXP10:
		k := emit_float_splat(ctx, inst.type, 3.3219280948873623478703194294894)
		if k == 0 {return false}
		scaled := emit_temp_op(ctx, inst.type, 133, []u32{x, k}, true, inst)
		return emit_ext_result(ctx, inst, glsl, 29, []u32{scaled}, true)
	case .FSINPI, .FCOSPI:
		pi := emit_float_splat(ctx, inst.type, 3.1415926535897932384626433832795)
		if pi == 0 {return false}
		scaled := emit_temp_op(ctx, inst.type, 133, []u32{x, pi}, true, inst)
		number: u32 = 13 if inst.op == .FSINPI else 14
		return emit_ext_result(ctx, inst, glsl, number, []u32{scaled}, true)
	}
	return false
}

@(private)
emit_irotate :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if len(operands) != 2 || inst.result == 0 {return false}
	scalar, ok := scalar_of_type(&ctx.module.types, inst.type)
	if !ok {return false}
	bits := ir.scalar_info(scalar).bits
	ids: [2]u32
	if !resolve_operands(ctx, operands, ids[:]) {return false}
	if !broadcast_binary_operands(ctx, operands, ids[:], inst.type) {return false}
	mask := emit_int_splat(ctx, inst.type, u64(bits - 1))
	one := emit_int_splat(ctx, inst.type, 1)
	if mask == 0 || one == 0 {return false}
	// Branchless rotate-left with shifts strictly in [0, bits-1]:
	//   (x << s) | ((x >> 1) >> ((bits - 1) - s))  where s = by & (bits - 1)
	s := emit_temp_op(ctx, inst.type, 199, []u32{ids[1], mask})
	inv := emit_temp_op(ctx, inst.type, 130, []u32{mask, s})
	lhs := emit_temp_op(ctx, inst.type, 196, []u32{ids[0], s})
	x1 := emit_temp_op(ctx, inst.type, 194, []u32{ids[0], one})
	rhs := emit_temp_op(ctx, inst.type, 194, []u32{x1, inv})
	if s == 0 || inv == 0 || lhs == 0 || x1 == 0 || rhs == 0 {return false}
	return emit_result_op(ctx, inst, 197, []u32{lhs, rhs})
}

// emit_word_zero_count counts the leading or trailing zero bits of one word
// with GLSL.std.450 FindUMsb (75) or FindILsb (73). top is the index of the
// word's highest bit (bits - 1) and zero_count is the count for a zero word.
@(private)
emit_word_zero_count :: proc(
	ctx: ^Emit_Context,
	word: u32,
	leading: bool,
	word_type: ir.Type_Id,
	bool_type: ir.Type_Id,
	word_bits: u64,
	all_ones: u32,
) -> (count: u32, ok: bool) {
	glsl := import_glsl_std_450(ctx.writer)
	number: u32 = 75 if leading else 73
	index := emit_temp_op(ctx, word_type, 12, []u32{glsl, number, word})
	if index == 0 {return 0, false}
	if leading {
		top := emit_int_splat(ctx, word_type, word_bits - 1)
		if top == 0 {return 0, false}
		// top - index; index is -1 (all bits set) for a zero word, which
		// gives word_bits.
		c := emit_temp_op(ctx, word_type, 130, []u32{top, index})
		if c == 0 {return 0, false}
		return c, true
	}
	is_zero := emit_temp_op(ctx, bool_type, 170, []u32{index, all_ones})
	zero_count := emit_int_splat(ctx, word_type, word_bits)
	if is_zero == 0 || zero_count == 0 {return 0, false}
	c := emit_temp_op(ctx, word_type, 169, []u32{is_zero, zero_count, index})
	if c == 0 {return 0, false}
	return c, true
}

// emit_count_zeros lowers ICLZ and ICTZ to the 32-bit GLSL.std.450 FindUMsb
// and FindILsb instructions. The Intel integer-functions instructions need a
// capability and an extension that the device may not enable, and the GLSL
// find instructions do not accept 64-bit components. For a 64-bit operand,
// count its two 32-bit words; for a narrower operand, widen the value to one
// 32-bit word and count in the width. FindUMsb and FindILsb return the bit
// index, or -1 (all bits set) for a zero operand.
@(private)
emit_count_zeros :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	operands: []ir.Operand,
	leading: bool,
) -> bool {
	if len(operands) != 1 || inst.result == 0 {return false}
	x := operand_id(ctx, operands[0])
	if x == 0 {return false}
	scalar, ok := scalar_of_type(&ctx.module.types, inst.type)
	if !ok {return false}
	info := ir.scalar_info(scalar)
	if info.class != .Sint && info.class != .Uint {return false}
	bits := u64(info.bits)
	if bits != 8 && bits != 16 && bits != 32 && bits != 64 {return false}
	wide_type := int_with_class_bits(ctx, inst.type, .Uint, 32)
	utype := int_with_class_bits(ctx, inst.type, .Uint, info.bits)
	if import_glsl_std_450(ctx.writer) == 0 || wide_type == 0 || utype == 0 {return false}
	signed := info.class == .Sint
	ux := x
	if signed {
		ux = emit_temp_op(ctx, utype, 124, []u32{x})
		if ux == 0 {return false}
	}
	all_ones := emit_int_splat(ctx, wide_type, 0xffff_ffff)
	zero_word := emit_int_splat(ctx, wide_type, 0)
	thirty_two := emit_int_splat(ctx, wide_type, 32)
	if all_ones == 0 || zero_word == 0 || thirty_two == 0 {return false}
	bool_type := int_bool_type(ctx, inst.type)
	count: u32
	if bits != 64 {
		// Widen the narrow operand to a 32-bit word. The zero-extended high
		// bits do not change a leading or trailing zero count within bits.
		word := ux
		if bits != 32 {
			word = emit_temp_op(ctx, wide_type, 113, []u32{ux})
			if word == 0 {return false}
		}
		c, c_ok := emit_word_zero_count(ctx, word, leading, wide_type, bool_type, bits, all_ones)
		if !c_ok {return false}
		count = c
	} else {
		// Truncate the low word to 32 bits and shift the high word down.
		low := emit_temp_op(ctx, wide_type, 113, []u32{ux})
		// The shift needs one count for each component of the base.
		shift := emit_int_splat(ctx, utype, 32)
		if low == 0 || shift == 0 {return false}
		high_bits := emit_temp_op(ctx, utype, 194, []u32{ux, shift})
		if high_bits == 0 {return false}
		high := emit_temp_op(ctx, wide_type, 113, []u32{high_bits})
		if high == 0 {return false}
		first := high if leading else low
		second := low if leading else high
		first_count, first_ok := emit_word_zero_count(ctx, first, leading, wide_type, bool_type, 32, all_ones)
		if !first_ok {return false}
		second_count, second_ok := emit_word_zero_count(ctx, second, leading, wide_type, bool_type, 32, all_ones)
		if !second_ok {return false}
		is_zero := emit_temp_op(ctx, bool_type, 170, []u32{first, zero_word})
		if is_zero == 0 {return false}
		added := emit_temp_op(ctx, wide_type, 128, []u32{second_count, thirty_two})
		if added == 0 {return false}
		count = emit_temp_op(ctx, wide_type, 169, []u32{is_zero, added, first_count})
		if count == 0 {return false}
	}
	narrow := count
	if wide_type != utype {
		narrow = emit_temp_op(ctx, utype, 113, []u32{count})
		if narrow == 0 {return false}
	}
	if signed {
		return emit_result_op(ctx, inst, 124, []u32{narrow})
	}
	ctx.values[inst.result] = narrow
	return true
}

@(private)
emit_binary_core :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	operands: []ir.Operand,
	opcode: u32,
	math: bool,
) -> bool {
	if len(operands) != 2 {return false}
	ids: [2]u32
	if !resolve_operands(ctx, operands, ids[:]) {return false}
	if !broadcast_binary_operands(ctx, operands, ids[:], inst.type) {return false}
	return emit_result_op(ctx, inst, opcode, ids[:], math)
}

@(private)
emit_core :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	operands: []ir.Operand,
	opcode: u32,
	math: bool,
) -> bool {
	ids: [8]u32
	if len(operands) > len(ids) || !resolve_operands(ctx, operands, ids[:]) {return false}
	return emit_result_op(ctx, inst, opcode, ids[:len(operands)], math)
}

@(private)
emit_glsl :: proc(
	ctx: ^Emit_Context,
	inst: ir.Inst,
	operands: []ir.Operand,
	number: u32,
	math: bool,
	broadcast := false,
) -> bool {
	ids: [8]u32
	if len(operands) > len(ids) || !resolve_operands(ctx, operands, ids[:]) {return false}
	if broadcast && !broadcast_binary_operands(ctx, operands, ids[:len(operands)], inst.type) {return false}
	set := import_glsl_std_450(ctx.writer)
	return emit_ext_result(ctx, inst, set, number, ids[:len(operands)], math)
}
