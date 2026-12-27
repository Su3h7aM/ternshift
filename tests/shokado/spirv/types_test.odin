package spirv

import "core:slice"
import "core:testing"
import "../ir"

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
