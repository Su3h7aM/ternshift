package ir

import "base:intrinsics"
import "core:math"
import "core:strconv"
import "core:strings"
import "core:testing"

@(test)
test_type_interning :: proc(t: ^testing.T) {
	module: Module
	module_init(&module, 1)
	defer module_destroy(&module)
	types := &module.types
	float := type_intern(types, Scalar.F32)
	vector := type_intern(types, Vector{float, 3})
	testing.expect(t, float != 0 && vector != 0 && float != vector)
	testing.expect_value(t, vector, type_intern(types, Vector{float, 3}))
	testing.expect_value(t, type_intern(types, Vector{float, 5}), Type_Id(0))
	testing.expect(t, Array_Count(u64(0)) != Array_Count(Runtime_Count{}))
	identity := Nominal_Id{module.id, 1}
	fields := [1]Field{{name = name_intern(&module, "item"), type = float}}
	structure := type_intern(types, Struct{identity = identity, fields = fields[:]})
	testing.expect_value(t, structure, type_intern(types, Struct{identity = identity, fields = fields[:]}))
	fields[0].type = vector
	testing.expect_value(t, type_get(types, structure).(Struct).fields[0].type, float)
	testing.expect(t, structure != type_intern(types, Struct{identity = {module.id, 2}, fields = fields[:]}))
	params := [1]Type_Id{vector}
	signature := type_intern(types, Signature{params = params[:], result = float})
	testing.expect_value(t, signature, type_intern(types, Signature{params = {vector}, result = float}))
	params[0] = float
	testing.expect(t, signature != type_intern(types, Signature{params = params[:], result = float}))
	testing.expect_value(t, type_get(types, signature).(Signature).params[0], vector)
}

@(test)
test_buffer_layouts :: proc(t: ^testing.T) {
	module: Module
	module_init(&module)
	defer module_destroy(&module)
	types := &module.types
	float := type_intern(types, Scalar.F32)
	vector := type_intern(types, Vector{float, 3})
	array := type_intern(types, Array{float, u64(2)})
	mat := type_intern(types, Matrix{float, 2, 3})
	fields := []Field{{type = float}, {type = vector}, {type = float}, {type = array}, {type = mat}}
	structure := type_intern(types, Struct{identity = {0, 1}, fields = fields})
	Expected :: struct {rule: Layout_Rule, alignment, size: u64, offsets: [5]u64, array_stride, matrix_stride: u64}
	for expected in ([]Expected{
		{.None, 16, 80, {0, 16, 28, 32, 48}, 4, 16},
		{.Std430, 16, 80, {0, 16, 28, 32, 48}, 4, 16},
		{.Std140, 16, 96, {0, 16, 28, 32, 64}, 16, 16},
		{.Scalar, 4, 52, {0, 4, 16, 20, 28}, 4, 12},
	}) {
		layout, err := type_layout(types, structure, expected.rule)
		if !testing.expect(t, err == .None) { continue }
		testing.expect_value(t, layout.size, expected.size)
		testing.expect_value(t, layout.alignment, expected.alignment)
		for field, index in layout.fields { testing.expect_value(t, field.offset, expected.offsets[index]) }
		testing.expect_value(t, layout.fields[3].array_stride, expected.array_stride)
		testing.expect_value(t, layout.fields[4].matrix_stride, expected.matrix_stride)
		cached, _ := type_layout(types, structure, expected.rule)
		testing.expect_value(t, raw_data(layout.fields), raw_data(cached.fields))
	}
	runtime_size := type_intern(types, Array{vector, Runtime_Count{}})
	tail_struct := type_intern(types, Struct{identity = {0, 2}, fields = {{type = float}, {type = runtime_size}}})
	tail, err := type_layout(types, tail_struct, .Std430)
	testing.expect(t, err == .None && tail.runtime_sized && tail.size == 16 && tail.fields[1].array_stride == 16)
	bad := type_intern(types, Array{runtime_size, u64(2)})
	_, bad_err := type_layout(types, bad, .Std430)
	testing.expect_value(t, bad_err, Layout_Error.Unsized_Element)
}

@(test)
test_literal_bits_and_software_floats :: proc(t: ^testing.T) {
	module: Module
	module_init(&module)
	defer module_destroy(&module)
	types, constants := &module.types, &module.constants
	float := type_intern(types, Scalar.F32)
	positive := const_intern(constants, types, float, Literal{{0}})
	negative := const_intern(constants, types, float, Literal{{0x80000000}})
	testing.expect(t, positive != 0 && negative != 0 && positive != negative)
	testing.expect_value(t, const_intern(constants, types, float, Literal{{0x80000000}}), negative)
	testing.expect(t, const_intern(constants, types, float, Literal{{0x7fc00000}}) !=
	                  const_intern(constants, types, float, Literal{{0x7fc00001}}))
	byte_type := type_intern(types, Scalar.I8)
	testing.expect(t, const_intern(constants, types, byte_type, Literal{{0x80}}) != 0)
	testing.expect_value(t, const_intern(constants, types, byte_type, Literal{{0xff80}}), Const_Id(0))
	for bits: u32; bits <= u32(max(u16)); bits += 1 {
		if f32_to_f16_bits(f16_to_f32_bits(u16(bits))) != u16(bits) {
			testing.expectf(t, false, "half round-trip failed for 0x%04x", bits)
			break
		}
	}
	testing.expect_value(t, f32_to_f16_bits(0x33000000), u16(0))
	testing.expect_value(t, f32_to_f16_bits(0x33000001), u16(1))
	testing.expect_value(t, f32_to_f16_bits(0x3f801000), u16(0x3c00))
	testing.expect_value(t, f32_to_f16_bits(0x3f803000), u16(0x3c02))
	testing.expect_value(t, pack_half2x16({f16_to_f32(0x8000), 1}), u32(0x3c008000))
	testing.expect_value(t, transmute(u32)unpack_half2x16(0x3c008000)[0], u32(0x80000000))
	value, ok := float_eval(.Fma, .F16, 0x3c01, 0x3bfe, 0xbc00)
	testing.expect(t, ok && value == 0x8010)
	value, ok = float_eval(.Add, .F16, 0x7d01, 0x7e02)
	testing.expect(t, ok && value == 0x7f01)
	value, ok = float_eval(.Div, .F64, 0x3ff0000000000000, 0)
	testing.expect(t, ok && value == 0x7ff0000000000000)
}

@(test)
test_software_float_matches_ieee :: proc(t: ^testing.T) {
	seed: u64 = 0x5f2bd187c9c2dc21
	for index in 0..<4000 {
		seed = seed * 6364136223846793005 + 1
		left := seed
		seed = seed * 6364136223846793005 + 1
		right := seed
		seed = seed * 6364136223846793005 + 1
		addend := seed
		input := transmute(f64)left
		other := transmute(f64)right
		add := transmute(f64)addend
		expected := [Float_Op]f64{
			.Add = input + other, .Sub = input - other, .Mul = input * other,
			.Div = input / other, .Rem = math.mod(input, other),
			.Sqrt = math.sqrt(input), .Fma = intrinsics.fused_mul_add(input, other, add),
			.Neg = -input, .Abs = abs(input), .Trunc = math.trunc(input),
			.Floor = math.floor(input), .Ceil = math.ceil(input), .Round = math.round(input),
			.Round_Even = intrinsics.simd_extract(intrinsics.simd_nearest(#simd[2]f64{input, 0}), 0),
		}
		order, ordered := float_compare(.F64, left, right)
		expected_order := Float_Order.Unordered
		if input < other { expected_order = .Less }
		if input == other { expected_order = .Equal }
		if input > other { expected_order = .Greater }
		if !testing.expect(t, ordered && order == expected_order) { return }
		for want, op in expected {
			if math.is_nan(want) { continue }
			actual, ok := float_eval(op, .F64, left, right, addend)
			if !testing.expectf(t, ok && actual == transmute(u64)want, "%v case %d: got %016x, want %016x", op, index, actual, transmute(u64)want) {
				return
			}
		}
	}
}

@(test)
test_std_bento_attributes :: proc(t: ^testing.T) {
	source :: #load("../../../third_party/shokado/std.bento", string)
	tables := []struct{prefix: string, count: int}{
		{"[[opcode(", int(max(Op))+1}, {"[[context(", int(max(Context_Kind))+1}, {"[[intrinsic(", int(max(Intrinsic))+1},
	}
	for table in tables {
		rest := source
		for {
			begin := strings.index(rest, table.prefix)
			if begin < 0 { break }
			rest = rest[begin+len(table.prefix):]
			end := strings.index(rest, ")")
			if !testing.expect(t, end > 0) { break }
			index, ok := strconv.parse_int(rest[:end])
			testing.expect(t, ok && index >= 0 && index < table.count)
			rest = rest[end+1:]
		}
	}
	pack, ok := op_from_index(125)
	testing.expect(t, ok && pack == .PACKHALF2X16 && op_info(pack).name == "packhalf2x16")
	unpack, _ := op_from_index(130)
	testing.expect_value(t, unpack, Op.UNPACKHALF2X16)
	round, _ := op_from_index(63)
	testing.expect_value(t, round, Op.FROUND)
	context_kind, _ := context_from_index(13)
	testing.expect_value(t, context_info(context_kind).name, "dispatch_thread_id")
	intrinsic, _ := intrinsic_from_index(3)
	testing.expect_value(t, intrinsic, Intrinsic.Count_Of)
}

@(test)
test_selection_and_compaction :: proc(t: ^testing.T) {
	module: Module
	module_init(&module)
	defer module_destroy(&module)
	diagnostics: Diagnostics
	diagnostics_init(&diagnostics)
	defer diagnostics_destroy(&diagnostics)
	types := &module.types
	boolean := type_intern(types, Scalar.B32)
	int_type := type_intern(types, Scalar.I32)
	signature := type_intern(types, Signature{params = {boolean, int_type}, result = int_type})
	function := function_get(&module, function_add(&module, 0, signature, .Specialized))
	builder := builder_init(function)
	entry := builder_block(&builder)
	condition := builder_param(&builder, boolean)
	input := builder_param(&builder, int_type)
	left := builder_block(&builder)
	right := builder_block(&builder)
	merge := builder_block(&builder)
	testing.expect_value(t, builder.block, entry)
	dead := builder_emit(&builder, .IADD, int_type, {input, input})
	builder_if(&builder, condition, {target = left}, {target = right}, merge)
	builder_position(&builder, left)
	add := builder_emit(&builder, .IADD, int_type, {input, input})
	left_value := inst_get(function, add).result
	builder_terminate(&builder, .YIELD, edges = {{merge, {left_value}}})
	builder_position(&builder, right)
	builder_terminate(&builder, .YIELD, edges = {{merge, {input}}})
	builder_position(&builder, merge)
	result := builder_param(&builder, int_type)
	builder_terminate(&builder, .RETURN, {result})
	testing.expect(t, verify_module(&module, &diagnostics, .Specialized))
	testing.expect(t, inst_erase(function, dead))
	remap := function_compact(function)
	defer delete(remap)
	testing.expect(t, remap[dead] == 0 && remap[add] != add)
	testing.expect_value(t, value_get(function, left_value).inst, remap[add])
	testing.expect(t, verify_module(&module, &diagnostics, .Specialized))
	block_get(function, right).edges[0].arguments[0] = left_value
	testing.expect(t, !verify_module(&module, &diagnostics, .Specialized))
	formatted := diagnostics_format(&diagnostics)
	defer delete(formatted)
	testing.expect(t, strings.contains(formatted, "invalid edge argument type or dominance"))
}

@(test)
test_uniformity_and_recursive_calls :: proc(t: ^testing.T) {
	module: Module
	module_init(&module)
	defer module_destroy(&module)
	diagnostics: Diagnostics
	diagnostics_init(&diagnostics)
	defer diagnostics_destroy(&diagnostics)
	types := &module.types
	boolean := type_intern(types, Scalar.B32)
	void := type_intern(types, Void{})
	signature := type_intern(types, Signature{params = {boolean}, result = void})
	function_id := function_add(&module, 0, signature, .Specialized)
	function := function_get(&module, function_id)
	builder := builder_init(function)
	builder_block(&builder)
	condition := builder_param(&builder, boolean)
	left := builder_block(&builder)
	right := builder_block(&builder)
	merge := builder_block(&builder)
	builder_if(&builder, condition, {target = left}, {target = right}, merge)
	builder_position(&builder, left)
	builder_emit(&builder, .BARRIER, 0, {Execution_Scope.Workgroup, Execution_Scope.Workgroup, Memory_Order.Acquire_Release})
	builder_terminate(&builder, .YIELD, edges = {{target = merge}})
	builder_position(&builder, right)
	builder_terminate(&builder, .YIELD, edges = {{target = merge}})
	builder_position(&builder, merge)
	builder_emit(&builder, .CALL, 0, {function_id, condition})
	builder_terminate(&builder, .RETURN)
	testing.expect(t, !verify_module(&module, &diagnostics))
	formatted := diagnostics_format(&diagnostics)
	defer delete(formatted)
	testing.expect(t, strings.contains(formatted, "more uniform control flow"))
	testing.expect(t, strings.contains(formatted, "recursive calls are forbidden"))
}

// Builds `slot = value; if slot { barrier }` where the condition travels through a mutable local.
@(test)
test_mutable_local_keeps_uniformity :: proc(t: ^testing.T) {
	for value_uniformity in ([2]Uniformity{.Workgroup, .Thread}) {
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		types := &module.types
		boolean := type_intern(types, Scalar.B32)
		slot_type := type_intern(types, Ref{target = boolean, space = .Function, access = .Read_Write})
		void := type_intern(types, Void{})
		signature := type_intern(types, Signature{params = {boolean}, result = void})
		function := function_get(&module, function_add(&module, 0, signature, .Specialized))
		builder := builder_init(function)
		builder_block(&builder)
		left := builder_block(&builder)
		merge := builder_block(&builder)
		value := builder_param(&builder, boolean, value_uniformity)
		slot := inst_get(function, builder_emit(&builder, .ALLOCA, slot_type, {boolean})).result
		builder_emit(&builder, .STORE, 0, {slot, value})
		condition := inst_get(function, builder_emit(&builder, .LOAD, boolean, {slot})).result
		builder_if(&builder, condition, {target = left}, {target = merge}, merge)
		builder_position(&builder, left)
		builder_emit(&builder, .BARRIER, 0, {Execution_Scope.Workgroup, Execution_Scope.Workgroup, Memory_Order.Acquire_Release})
		builder_terminate(&builder, .YIELD, edges = {{target = merge}})
		builder_position(&builder, merge)
		builder_terminate(&builder, .RETURN)
		ok := verify_module(&module, &diagnostics)
		formatted := diagnostics_format(&diagnostics)
		defer delete(formatted)
		if value_uniformity == .Workgroup {
			// A workgroup-uniform value stored into a mutable local stays workgroup-uniform.
			testing.expectf(t, ok, "%s", formatted)
		} else {
			// A thread-varying value stored into the same local still makes the barrier divergent.
			testing.expect(t, !ok && strings.contains(formatted, "more uniform control flow"))
		}
	}
}

@(test)
test_const_for_and_generic_call :: proc(t: ^testing.T) {
	module: Module
	module_init(&module)
	defer module_destroy(&module)
	diagnostics: Diagnostics
	diagnostics_init(&diagnostics)
	defer diagnostics_destroy(&diagnostics)
	types, constants := &module.types, &module.constants
	param := type_intern(types, Generic_Param{owner = {0, 1}, constraint = Bound.Numeric})
	int_type := type_intern(types, Scalar.I32)
	void := type_intern(types, Void{})
	lower := const_intern(constants, types, int_type, Literal{{0}})
	upper := const_intern(constants, types, int_type, Literal{{3}})
	step := const_intern(constants, types, int_type, Literal{{1}})
	generic_signature := type_intern(types, Signature{params = {param}, result = param, generics = {param}})
	generic_id := function_add(&module, 0, generic_signature, .Template)
	generic := function_get(&module, generic_id)
	generic_builder := builder_init(generic)
	builder_block(&generic_builder)
	arg := builder_param(&generic_builder, param)
	builder_terminate(&generic_builder, .RETURN, {arg})
	signature := type_intern(types, Signature{result = void})
	function := function_get(&module, function_add(&module, 0, signature, .Template))
	builder := builder_init(function)
	builder_block(&builder)
	header := builder_block(&builder)
	body := builder_block(&builder)
	continuation := builder_block(&builder)
	merge := builder_block(&builder)
	builder_terminate(&builder, .BR, edges = {{target = header}})
	builder_position(&builder, header)
	builder_const_for(&builder, lower, upper, step, {body, {lower}}, merge, continuation)
	builder_position(&builder, body)
	induction := builder_param(&builder, int_type, .Const)
	builder_template_call(&builder, generic_id, int_type, {induction}, {int_type})
	builder_terminate(&builder, .CONTINUE, edges = {{target = continuation}})
	builder_position(&builder, continuation)
	builder_terminate(&builder, .LATCH_CONST, {induction, step}, {{target = header}})
	builder_position(&builder, merge)
	builder_terminate(&builder, .RETURN)
	success := verify_module(&module, &diagnostics)
	formatted := diagnostics_format(&diagnostics)
	defer delete(formatted)
	testing.expectf(t, success, "%s", formatted)
	testing.expect(t, !verify_module(&module, &diagnostics, .Specialized))
}

@(test)
test_entry_interface :: proc(t: ^testing.T) {
	size := Local_Size{u32(32), Spec_Const_Id(3), u32(1)}
	reflection := Entry_Interface{
		entry_name = 1, export_name = 2, stage = .Compute, local_size = size, shared_memory_bytes = 256,
		resources = {{space = .Storage, set = 1, binding = 2}, {space = .Constant, set = 3, binding = 4}},
		push_members = {{original_offset = 24, remapped_index = 0}},
		spec_constants = {{id = 3, constant_id = 7}},
		workgroup_vars = {{bytes = 256, zero_init = true}},
		builtins = {{kind = .Workgroup_Id}},
		required_caps = {.Local_Size_Id, .Scalar_Block_Layout},
	}
	testing.expect_value(t, reflection.local_size[0].(u32), u32(32))
	testing.expect_value(t, reflection.local_size[1].(Spec_Const_Id), reflection.spec_constants[0].id)
	testing.expect_value(t, reflection.resources[1].binding, u32(4))
	testing.expect_value(t, reflection.push_members[0].original_offset, u64(24))
	testing.expect(t, reflection.workgroup_vars[0].zero_init && .Local_Size_Id in reflection.required_caps)
}

@(test)
test_verify_barrier_and_fence_semantics :: proc(t: ^testing.T) {
	Case :: struct {
		op:       Op,
		operands: []Operand,
		want_ok:  bool,
	}
	cases := []Case{
		{.BARRIER, {Execution_Scope.Workgroup, Execution_Scope.Workgroup, Memory_Order.Acquire_Release, Literal_Operand(0x140)}, true},
		{.BARRIER, {Execution_Scope.Workgroup, Execution_Scope.Workgroup, Memory_Order.Relaxed}, true},
		{.BARRIER, {Execution_Scope.Workgroup, Execution_Scope.Workgroup, Memory_Order.Relaxed, Literal_Operand(0)}, true},
		{.BARRIER, {Execution_Scope.Workgroup, Execution_Scope.Workgroup, Memory_Order.Relaxed, Literal_Operand(0x100)}, false},
		{.BARRIER, {Execution_Scope.Workgroup, Execution_Scope.Workgroup, Memory_Order.Acquire_Release, Literal_Operand(0x200)}, false},
		{.FENCE, {Execution_Scope.Workgroup, Memory_Order.Acquire_Release, Literal_Operand(0x40)}, true},
		{.FENCE, {Execution_Scope.Workgroup, Memory_Order.Acquire_Release, Literal_Operand(0x1000)}, false},
		{.FENCE, {Execution_Scope.Workgroup, Memory_Order.Relaxed, Literal_Operand(0x40)}, false},
	}
	for tc, index in cases {
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		void := type_intern(&module.types, Void{})
		signature := type_intern(&module.types, Signature{result = void})
		function := function_get(&module, function_add(&module, 0, signature, .Specialized))
		builder := builder_init(function)
		builder_block(&builder)
		builder_emit(&builder, tc.op, 0, tc.operands)
		builder_terminate(&builder, .RETURN)
		ok := verify_module(&module, &diagnostics, .Specialized)
		testing.expectf(t, ok == tc.want_ok, "case %d (%v): got ok=%v, want %v (errors=%d)", index, tc.op, ok, tc.want_ok, diagnostics.error_count)
	}
}

@(test)
test_verify_written_uniformity_scope_proven :: proc(t: ^testing.T) {
	Case :: struct {
		cond_u:  Uniformity,
		scope:   Uniformity,
		want_ok: bool,
	}
	cases := []Case{
		{.Thread, .Workgroup, false},
		{.Thread, .Subgroup, false},
		{.Subgroup, .Workgroup, false},
		{.Workgroup, .Workgroup, true},
		{.Subgroup, .Subgroup, true},
		{.Const, .Workgroup, true},
		{.Thread, .Thread, true},
	}
	for tc, index in cases {
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		boolean := type_intern(&module.types, Scalar.B32)
		void := type_intern(&module.types, Void{})
		signature := type_intern(&module.types, Signature{params = {boolean}, result = void})
		function := function_get(&module, function_add(&module, 0, signature, .Specialized))
		builder := builder_init(function)
		builder_block(&builder)
		cond := builder_param(&builder, boolean, tc.cond_u)
		left := builder_block(&builder)
		right := builder_block(&builder)
		merge := builder_block(&builder)
		builder_if(&builder, cond, {target = left}, {target = right}, merge, tc.scope)
		builder_position(&builder, left)
		if tc.scope == .Workgroup {
			builder_emit(&builder, .BARRIER, 0, {Execution_Scope.Workgroup, Execution_Scope.Workgroup, Memory_Order.Acquire_Release})
		}
		builder_terminate(&builder, .YIELD, edges = {{target = merge}})
		builder_position(&builder, right)
		builder_terminate(&builder, .YIELD, edges = {{target = merge}})
		builder_position(&builder, merge)
		builder_terminate(&builder, .RETURN)
		ok := verify_module(&module, &diagnostics, .Specialized)
		formatted := diagnostics_format(&diagnostics)
		defer delete(formatted)
		testing.expectf(t, ok == tc.want_ok, "case %d (%v in %v): got ok=%v want %v\n%s", index, tc.cond_u, tc.scope, ok, tc.want_ok, formatted)
		if !tc.want_ok {
			testing.expect(t, strings.contains(formatted, "less uniform than its declared scope"))
		}
	}
}

@(test)
test_verify_workgroup_limit_bytes_and_dedup :: proc(t: ^testing.T) {
	// Helper and entry both reference the same 256-byte workgroup global;
	// thread count is 512 (> 256), so checking bytes counts it once as 256 bytes.
	build_case :: proc(limit: u32, add_second: bool) -> (bool, string) {
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		u32_ty := type_intern(&module.types, Scalar.U32)
		arr64 := type_intern(&module.types, Array{u32_ty, u64(64)}) // 256 bytes
		ref64 := type_intern(&module.types, Ref{arr64, .Workgroup, .Read_Write})
		void := type_intern(&module.types, Void{})
		g1 := global_add(&module, {name = name_intern(&module, "shared1"), type = arr64, binding = Workgroup_Binding{}, access = .Read_Write})
		g2: Global_Id
		if add_second {
			g2 = global_add(&module, {name = name_intern(&module, "shared2"), type = arr64, binding = Workgroup_Binding{}, access = .Read_Write})
		}
		helper_sig := type_intern(&module.types, Signature{result = void})
		helper_id := function_add(&module, name_intern(&module, "helper"), helper_sig, .Specialized)
		hb := builder_init(function_get(&module, helper_id))
		builder_block(&hb)
		builder_emit(&hb, .GLOBAL, ref64, {g1})
		if add_second { builder_emit(&hb, .GLOBAL, ref64, {g2}) }
		builder_terminate(&hb, .RETURN)

		entry_id := function_add(&module, name_intern(&module, "main"), helper_sig, .Specialized)
		eb := builder_init(function_get(&module, entry_id))
		builder_block(&eb)
		builder_emit(&eb, .GLOBAL, ref64, {g1})
		builder_emit(&eb, .CALL, 0, {helper_id})
		builder_terminate(&eb, .RETURN)
		append(&module.entry_points, Entry_Point{
			function = entry_id,
			export_name = name_intern(&module, "main"),
			stage = .Compute,
			workgroup_size = {u32(512), u32(1), u32(1)},
			workgroup_limit = limit,
		})
		ok := verify_module(&module, &diagnostics, .Specialized)
		return ok, diagnostics_format(&diagnostics)
	}
	ok1, msg1 := build_case(256, false)
	defer delete(msg1)
	testing.expectf(t, ok1, "256B shared (deduped across caller+callee) with 512 threads must fit 256B limit: %s", msg1)

	ok2, msg2 := build_case(255, false)
	defer delete(msg2)
	testing.expect(t, !ok2 && strings.contains(msg2, "workgroup memory exceeds its workgroup limit"))

	ok3, msg3 := build_case(256, true)
	defer delete(msg3)
	testing.expect(t, !ok3 && strings.contains(msg3, "workgroup memory exceeds its workgroup limit"))
}

@(test)
test_verify_storage_load_uniformity :: proc(t: ^testing.T) {
	// Read-only storage load at a workgroup-uniform index satisfies `workgroup if`;
	// writing to the storage buffer in the same dispatch makes it thread-varying.
	run_case :: proc(write_buf: bool) -> (bool, string) {
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		u32_ty := type_intern(&module.types, Scalar.U32)
		b32_ty := type_intern(&module.types, Scalar.B32)
		arr_ty := type_intern(&module.types, Array{u32_ty, Runtime_Count{}})
		arr_ref := type_intern(&module.types, Ref{arr_ty, .Storage, .Read_Write})
		elem_ref := type_intern(&module.types, Ref{u32_ty, .Storage, .Read_Write})
		void := type_intern(&module.types, Void{})
		zero := const_intern(&module.constants, &module.types, u32_ty, Literal{{0}})
		g := global_add(&module, {name = name_intern(&module, "meta"), type = arr_ty, binding = Storage_Binding{0, 0}, access = .Read_Write})
		sig := type_intern(&module.types, Signature{result = void})
		entry_id := function_add(&module, name_intern(&module, "main"), sig, .Specialized)
		b := builder_init(function_get(&module, entry_id))
		builder_block(&b)
		base := inst_get(b.function, builder_emit(&b, .GLOBAL, arr_ref, {g})).result
		ptr := inst_get(b.function, builder_emit(&b, .ACCESS, elem_ref, {base, zero})).result
		if write_buf { builder_emit(&b, .STORE, 0, {ptr, zero}) }
		val := inst_get(b.function, builder_emit(&b, .LOAD, u32_ty, {ptr})).result
		cond := inst_get(b.function, builder_emit(&b, .IEQ, b32_ty, {u32_ty, val, zero})).result
		then_b := builder_block(&b)
		merge_b := builder_block(&b)
		builder_if(&b, cond, {target = then_b}, {target = merge_b}, merge_b, .Workgroup)
		builder_position(&b, then_b)
		builder_terminate(&b, .YIELD, edges = {{target = merge_b}})
		builder_position(&b, merge_b)
		builder_terminate(&b, .RETURN)
		append(&module.entry_points, Entry_Point{function = entry_id, export_name = name_intern(&module, "main"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
		ok := verify_module(&module, &diagnostics, .Specialized)
		return ok, diagnostics_format(&diagnostics)
	}
	ok_ro, msg_ro := run_case(false)
	defer delete(msg_ro)
	testing.expectf(t, ok_ro, "read-only storage load at constant index should satisfy workgroup if: %s", msg_ro)
	ok_rw, msg_rw := run_case(true)
	defer delete(msg_rw)
	testing.expect(t, !ok_rw && strings.contains(msg_rw, "less uniform than its declared scope"))
}

@(test)
test_verify_local_slot_definite_init :: proc(t: ^testing.T) {
	run_case :: proc(mode: enum { Uninit, Partial, Cond_Init, Both_Init }) -> (bool, string) {
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		u32_ty := type_intern(&module.types, Scalar.U32)
		b32_ty := type_intern(&module.types, Scalar.B32)
		arr_ty := type_intern(&module.types, Array{u32_ty, u64(2)})
		slot_ty := u32_ty if mode != .Partial else arr_ty
		slot_ref := type_intern(&module.types, Ref{slot_ty, .Thread, .Read_Write})
		elem_ref := type_intern(&module.types, Ref{u32_ty, .Thread, .Read_Write})
		void := type_intern(&module.types, Void{})
		zero := const_intern(&module.constants, &module.types, u32_ty, Literal{{0}})
		one := const_intern(&module.constants, &module.types, u32_ty, Literal{{1}})
		sig := type_intern(&module.types, Signature{params = {b32_ty}, result = void})
		entry_id := function_add(&module, name_intern(&module, "main"), sig, .Specialized)
		b := builder_init(function_get(&module, entry_id))
		builder_block(&b)
		pcond := builder_param(&b, b32_ty, .Workgroup)
		slot := inst_get(b.function, builder_emit(&b, .ALLOCA, slot_ref, {slot_ty})).result
		if mode == .Partial {
			elem_ptr := inst_get(b.function, builder_emit(&b, .ACCESS, elem_ref, {slot, zero})).result
			builder_emit(&b, .STORE, 0, {elem_ptr, one})
			load_ptr := inst_get(b.function, builder_emit(&b, .ACCESS, elem_ref, {slot, zero})).result
			val := inst_get(b.function, builder_emit(&b, .LOAD, u32_ty, {load_ptr})).result
			cond := inst_get(b.function, builder_emit(&b, .IEQ, b32_ty, {u32_ty, val, one})).result
			tb := builder_block(&b)
			mb := builder_block(&b)
			builder_if(&b, cond, {target = tb}, {target = mb}, mb, .Workgroup)
			builder_position(&b, tb)
			builder_terminate(&b, .YIELD, edges = {{target = mb}})
			builder_position(&b, mb)
			builder_terminate(&b, .RETURN)
		} else {
			if mode == .Cond_Init || mode == .Both_Init {
				it := builder_block(&b)
				ie := builder_block(&b)
				im := builder_block(&b)
				builder_if(&b, pcond, {target = it}, {target = ie}, im, .Workgroup)
				builder_position(&b, it)
				builder_emit(&b, .STORE, 0, {slot, one})
				builder_terminate(&b, .YIELD, edges = {{target = im}})
				builder_position(&b, ie)
				if mode == .Both_Init { builder_emit(&b, .STORE, 0, {slot, zero}) }
				builder_terminate(&b, .YIELD, edges = {{target = im}})
				builder_position(&b, im)
			}
			val := inst_get(b.function, builder_emit(&b, .LOAD, u32_ty, {slot})).result
			cond := inst_get(b.function, builder_emit(&b, .IEQ, b32_ty, {u32_ty, val, one})).result
			tb := builder_block(&b)
			mb := builder_block(&b)
			builder_if(&b, cond, {target = tb}, {target = mb}, mb, .Workgroup)
			builder_position(&b, tb)
			builder_terminate(&b, .YIELD, edges = {{target = mb}})
			builder_position(&b, mb)
			builder_terminate(&b, .RETURN)
		}
		ok := verify_module(&module, &diagnostics, .Specialized)
		return ok, diagnostics_format(&diagnostics)
	}

	ok_u, msg_u := run_case(.Uninit)
	defer delete(msg_u)
	testing.expect(t, !ok_u && strings.contains(msg_u, "less uniform than its declared scope"))

	ok_p, msg_p := run_case(.Partial)
	defer delete(msg_p)
	testing.expect(t, !ok_p && strings.contains(msg_p, "less uniform than its declared scope"))

	ok_c, msg_c := run_case(.Cond_Init)
	defer delete(msg_c)
	testing.expect(t, !ok_c && strings.contains(msg_c, "less uniform than its declared scope"))

	ok_b, msg_b := run_case(.Both_Init)
	defer delete(msg_b)
	testing.expectf(t, ok_b, "definitely initialized local slot must satisfy workgroup if: %s", msg_b)
}

@(test)
test_verify_unwritten_workgroup_requires_init :: proc(t: ^testing.T) {
	run_case :: proc(zero_init: bool) -> (bool, string) {
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		u32_ty := type_intern(&module.types, Scalar.U32)
		b32_ty := type_intern(&module.types, Scalar.B32)
		wg_ref := type_intern(&module.types, Ref{u32_ty, .Workgroup, .Read_Write})
		void := type_intern(&module.types, Void{})
		zero := const_intern(&module.constants, &module.types, u32_ty, Literal{{0}})
		g := global_add(&module, {name = name_intern(&module, "shared"), type = u32_ty, binding = Workgroup_Binding{}, access = .Read_Write, zero_init = zero_init})
		sig := type_intern(&module.types, Signature{result = void})
		entry_id := function_add(&module, name_intern(&module, "main"), sig, .Specialized)
		b := builder_init(function_get(&module, entry_id))
		builder_block(&b)
		ptr := inst_get(b.function, builder_emit(&b, .GLOBAL, wg_ref, {g})).result
		val := inst_get(b.function, builder_emit(&b, .LOAD, u32_ty, {ptr})).result
		cond := inst_get(b.function, builder_emit(&b, .IEQ, b32_ty, {u32_ty, val, zero})).result
		tb := builder_block(&b)
		mb := builder_block(&b)
		builder_if(&b, cond, {target = tb}, {target = mb}, mb, .Workgroup)
		builder_position(&b, tb)
		builder_terminate(&b, .YIELD, edges = {{target = mb}})
		builder_position(&b, mb)
		builder_terminate(&b, .RETURN)
		append(&module.entry_points, Entry_Point{function = entry_id, export_name = name_intern(&module, "main"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
		ok := verify_module(&module, &diagnostics, .Specialized)
		return ok, diagnostics_format(&diagnostics)
	}
	ok_uninit, msg_uninit := run_case(false)
	defer delete(msg_uninit)
	testing.expect(t, !ok_uninit && strings.contains(msg_uninit, "less uniform than its declared scope"))

	ok_init, msg_init := run_case(true)
	defer delete(msg_init)
	testing.expectf(t, ok_init, "zero_init unwritten workgroup load should satisfy workgroup if: %s", msg_init)
}

@(test)
test_verify_broadcast_and_region_scope_and_edge_cases :: proc(t: ^testing.T) {
	// 1. SIMDBROADCAST requires lane index <= .Subgroup; QUADBROADCAST requires == .Const.
	{
		run_bcast :: proc(op: Op, lane_u: Uniformity) -> bool {
			module: Module
			module_init(&module)
			defer module_destroy(&module)
			diagnostics: Diagnostics
			diagnostics_init(&diagnostics)
			defer diagnostics_destroy(&diagnostics)
			u32_ty := type_intern(&module.types, Scalar.U32)
			void := type_intern(&module.types, Void{})
			sig := type_intern(&module.types, Signature{params = {u32_ty, u32_ty}, result = void})
			fn := function_get(&module, function_add(&module, name_intern(&module, "f"), sig, .Specialized))
			b := builder_init(fn)
			builder_block(&b)
			val := builder_param(&b, u32_ty, .Thread)
			lane := builder_param(&b, u32_ty, lane_u)
			builder_emit(&b, op, u32_ty, {val, lane})
			builder_terminate(&b, .RETURN)
			return verify_module(&module, &diagnostics, .Specialized)
		}
		testing.expect(t, !run_bcast(.SIMDBROADCAST, .Thread))
		testing.expect(t, run_bcast(.SIMDBROADCAST, .Subgroup))
		testing.expect(t, !run_bcast(.QUADBROADCAST, .Workgroup))
		testing.expect(t, run_bcast(.QUADBROADCAST, .Const))
	}

	// 2. Explicit workgroup region with constant condition inside thread-divergent branch is rejected.
	{
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		b32_ty := type_intern(&module.types, Scalar.B32)
		void := type_intern(&module.types, Void{})
		true_c := const_intern(&module.constants, &module.types, b32_ty, Literal{{1}})
		sig := type_intern(&module.types, Signature{params = {b32_ty}, result = void})
		fn := function_get(&module, function_add(&module, name_intern(&module, "f"), sig, .Specialized))
		b := builder_init(fn)
		builder_block(&b)
		cond := builder_param(&b, b32_ty, .Thread)
		outer_t := builder_block(&b)
		outer_m := builder_block(&b)
		inner_t := builder_block(&b)
		inner_m := builder_block(&b)
		builder_if(&b, cond, {target = outer_t}, {target = outer_m}, outer_m, .Thread)
		builder_position(&b, outer_t)
		builder_if(&b, true_c, {target = inner_t}, {target = inner_m}, inner_m, .Workgroup)
		builder_position(&b, inner_t)
		builder_terminate(&b, .YIELD, edges = {{target = inner_m}})
		builder_position(&b, inner_m)
		builder_terminate(&b, .YIELD, edges = {{target = outer_m}})
		builder_position(&b, outer_m)
		builder_terminate(&b, .RETURN)
		testing.expect(t, !verify_module(&module, &diagnostics, .Specialized))
	}

	// 3. Duplicate conditional successors targeting a parameterized block are rejected.
	{
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		u32_ty := type_intern(&module.types, Scalar.U32)
		b32_ty := type_intern(&module.types, Scalar.B32)
		void := type_intern(&module.types, Void{})
		one := const_intern(&module.constants, &module.types, u32_ty, Literal{{1}})
		two := const_intern(&module.constants, &module.types, u32_ty, Literal{{2}})
		sig := type_intern(&module.types, Signature{params = {b32_ty}, result = void})
		fn := function_get(&module, function_add(&module, name_intern(&module, "f"), sig, .Specialized))
		b := builder_init(fn)
		builder_block(&b)
		cond := builder_param(&b, b32_ty, .Workgroup)
		merge := builder_block(&b)
		builder_if(&b, cond, {merge, {one}}, {merge, {two}}, merge, .Workgroup)
		builder_position(&b, merge)
		builder_param(&b, u32_ty, .Thread)
		builder_terminate(&b, .RETURN)
		ok := verify_module(&module, &diagnostics, .Specialized)
		msg := diagnostics_format(&diagnostics)
		defer delete(msg)
		testing.expect(t, !ok && strings.contains(msg, "identical conditional successors"))
	}

	// 4. Explicit workgroup_limit = u32(0) is distinguished from absent (nil).
	{
		run_limit :: proc(limit: Maybe(u32), with_wg: bool) -> bool {
			module: Module
			module_init(&module)
			defer module_destroy(&module)
			diagnostics: Diagnostics
			diagnostics_init(&diagnostics)
			defer diagnostics_destroy(&diagnostics)
			u32_ty := type_intern(&module.types, Scalar.U32)
			wg_ref := type_intern(&module.types, Ref{u32_ty, .Workgroup, .Read_Write})
			void := type_intern(&module.types, Void{})
			g := global_add(&module, {name = name_intern(&module, "s"), type = u32_ty, binding = Workgroup_Binding{}, access = .Read_Write})
			sig := type_intern(&module.types, Signature{result = void})
			eid := function_add(&module, name_intern(&module, "main"), sig, .Specialized)
			b := builder_init(function_get(&module, eid))
			builder_block(&b)
			if with_wg { builder_emit(&b, .GLOBAL, wg_ref, {g}) }
			builder_terminate(&b, .RETURN)
			append(&module.entry_points, Entry_Point{
				function = eid,
				export_name = name_intern(&module, "main"),
				stage = .Compute,
				workgroup_size = {u32(1), u32(1), u32(1)},
				workgroup_limit = limit,
			})
			return verify_module(&module, &diagnostics, .Specialized)
		}
		testing.expect(t, run_limit(u32(0), false))
		testing.expect(t, !run_limit(u32(0), true))
		testing.expect(t, run_limit(nil, true))
	}

	// 5. Malformed cyclic .ACCESS chain returns an error without hanging.
	{
		module: Module
		module_init(&module)
		defer module_destroy(&module)
		diagnostics: Diagnostics
		diagnostics_init(&diagnostics)
		defer diagnostics_destroy(&diagnostics)
		u32_ty := type_intern(&module.types, Scalar.U32)
		ref_ty := type_intern(&module.types, Ref{u32_ty, .Thread, .Read_Write})
		void := type_intern(&module.types, Void{})
		zero := const_intern(&module.constants, &module.types, u32_ty, Literal{{0}})
		sig := type_intern(&module.types, Signature{result = void})
		fn := function_get(&module, function_add(&module, name_intern(&module, "f"), sig, .Specialized))
		b := builder_init(fn)
		entry := builder_block(&b)
		append(&fn.values, Value_Def{type = ref_ty, block = entry, inst = 1, param = 0})
		v1 := Value_Id(len(fn.values))
		append(&fn.operands, v1, zero)
		append(&fn.instructions, Inst{op = .ACCESS, type = ref_ty, result = v1, operands = {0, 2}})
		append(&block_get(fn, entry).instructions, Inst_Id(1))
		builder_terminate(&b, .RETURN)
		testing.expect(t, !verify_module(&module, &diagnostics, .Specialized))
	}
}
