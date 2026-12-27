package ir

import "base:intrinsics"
import "core:math"
import "core:strings"
import "core:testing"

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
