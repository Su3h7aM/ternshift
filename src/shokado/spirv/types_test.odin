package spirv

import "core:slice"
import "core:testing"
import "../ir"

@(test)
binary_sections :: proc(test: ^testing.T) {
	for version in Vulkan_Version {
		target, ok := resolve_target({vulkan = version})
		testing.expect(test, ok)
		testing.expect(test, target.options.integer_dot_product == (version >= .V1_3))
		testing.expect(test, target.options.scalar_block_layout == (version >= .V1_4))
		testing.expect(test, target.options.float_controls2 == (version >= .V1_4))
		writer: Writer
		writer_init(&writer, target)
		defer writer_destroy(&writer)
		testing.expect(test, import_glsl_std_450(&writer) == 1)
		testing.expect(test, import_glsl_std_450(&writer) == 1)
		require_extension(&writer, "ABCD")
		require_extension(&writer, "ABCD")
		require_capability(&writer, 1)
		words := assemble_module(&writer)
		defer delete(words)
		expected: u32 = 0x10500 if version == .V1_2 else 0x10600
		testing.expect(test, slice.equal(words, []u32{
			0x07230203, expected, 0, 2, 0, 0x20011, 1, 0x3000a, 0x44434241, 0,
			0x6000b, 1, 0x4c534c47, 0x6474732e, 0x3035342e, 0, 0x3000e, 0, 1,
		}))
	}
	_, valid := resolve_target({vulkan = Vulkan_Version(3)})
	testing.expect(test, !valid)
}

@(test)
constant_interning :: proc(test: ^testing.T) {
	writer: Writer
	target, _ := resolve_target({})
	writer_init(&writer, target)
	defer writer_destroy(&writer)
	for _ in 0..<2 {
		testing.expect(test, emit_scalar(&writer, .U32) == 1)
		testing.expect(test, emit_constant(&writer, .U32, 9) == 2)
		testing.expect(test, emit_constant(&writer, .U32, 9, u32(0)) == 3)
		testing.expect(test, emit_constant(&writer, .B32, 1, u32(7)) == 5)
		testing.expect(test, emit_null(&writer, 1) == 6)
	}
	testing.expect(test, writer.bound == 7)
	testing.expect(test, slice.equal(writer.types_consts_globals[:], []u32{
		0x40015, 1, 32, 0, 0x4002b, 1, 2, 9, 0x40032, 1, 3, 9,
		0x20014, 4, 0x30030, 4, 5, 0x3002e, 1, 6,
	}))
	testing.expect(test, slice.equal(writer.decorations[:], []u32{0x40047, 3, 1, 0, 0x40047, 5, 1, 7}))
}

@(test)
block_layout :: proc(test: ^testing.T) {
	module: ir.Module
	ir.module_init(&module)
	defer ir.module_destroy(&module)
	table := &module.types
	scalar := ir.type_intern(table, ir.Scalar.F32)
	matrix_type := ir.type_intern(table, ir.Matrix{scalar, 2, 3})
	array := ir.type_intern(table, ir.Array{matrix_type, u64(2)})
	structure := ir.type_intern(table, ir.Struct{
		identity = {decl = 1}, fields = []ir.Field{{type = scalar}, {type = array}},
	})
	writer: Writer
	target, _ := resolve_target({scalar_block_layout = true})
	writer_init(&writer, target)
	defer writer_destroy(&writer)
	rules := [?]ir.Layout_Rule{.Std430, .Scalar}
	for rule in rules {
		start := len(writer.decorations)
		id := emit_type(&writer, table, structure, rule, true)
		testing.expect(test, id != 0 && id == emit_type(&writer, table, structure, rule, true))
		stride: u32 = 16 if rule == .Std430 else 12
		offset: u32 = 16 if rule == .Std430 else 4
		testing.expect(test, slice.equal(writer.decorations[start:], []u32{
			0x40047, id-1, 6, stride*2, 0x30047, id, 2,
			0x50048, id, 0, 35, 0, 0x50048, id, 1, 35, offset,
			0x40048, id, 1, 5, 0x50048, id, 1, 7, stride,
		}))
	}
}

@(test)
math_modes :: proc(test: ^testing.T) {
	writer: Writer
	target, _ := resolve_target({})
	writer_init(&writer, target)
	defer writer_destroy(&writer)
	emit_math_decorations(&writer, 1, {})
	emit_math_decorations(&writer, 2, {.Allow_Contract})
	emit_math_decorations(&writer, 3, {.Allow_Reassoc, .Allow_Transform})
	writer.target.options.float_controls2 = true
	emit_math_decorations(&writer, 4, {.Allow_Contract, .No_NaN, .Allow_Recip})
	emit_math_decorations(&writer, 5, {})
	testing.expect(test, writer.caps[6029] && writer.exts["SPV_KHR_float_controls2"])
	testing.expect(test, slice.equal(writer.decorations[:], []u32{
		0x30047, 1, 42, 0x30047, 3, 42, 0x40047, 4, 40, 0x10009, 0x40047, 5, 40, 0,
	}))
}
