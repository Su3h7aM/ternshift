package spirv

import "core:mem"
import "core:strings"

WORD_LIMIT :: 0xffff

Words :: [dynamic]u32

Float_Width :: enum u8 {F16, F32, F64}

Writer :: struct {
	arena: mem.Dynamic_Arena,
	allocator: mem.Allocator,
	target: Target,
	bound, glsl: u32,
	overflow: bool,
	float_widths: bit_set[Float_Width],
	capabilities, extensions, ext_inst_imports, memory_model: Words,
	entry_points, execution_modes, debug_names, decorations: Words,
	types_consts_globals, functions: Words,
	caps: map[u32]bool,
	exts: map[string]bool,
	declarations: map[string]u32,
}

@(private)
sections :: proc(writer: ^Writer) -> [10]^Words {
	return {
		&writer.capabilities, &writer.extensions, &writer.ext_inst_imports,
		&writer.memory_model, &writer.entry_points, &writer.execution_modes,
		&writer.debug_names, &writer.decorations, &writer.types_consts_globals,
		&writer.functions,
	}
}

writer_init :: proc(writer: ^Writer, target: Target, allocator := context.allocator) {
	writer^ = {target = target, bound = 1}
	mem.dynamic_arena_init(&writer.arena, allocator, allocator)
	arena := mem.dynamic_arena_allocator(&writer.arena)
	writer.allocator = arena
	for section in sections(writer) { section^ = make(Words, arena) }
	writer.caps = make(map[u32]bool, arena)
	writer.exts = make(map[string]bool, arena)
	writer.declarations = make(map[string]u32, arena)
	require_capability(writer, 1)
	emit_op(&writer.memory_model, 14, 0, 1)
}

writer_destroy :: proc(writer: ^Writer) {
	mem.dynamic_arena_destroy(&writer.arena)
	writer^ = {}
}

alloc_id :: proc(writer: ^Writer) -> u32 {
	id := writer.bound
	writer.bound += 1
	return id
}

// emit_op_words appends a SPIR-V instruction and returns false without mutating
// section if opcode or the total word count exceeds the 16-bit SPIR-V limit.
emit_op_words :: proc(section: ^Words, opcode: u32, words: []u32) -> bool {
	if opcode > WORD_LIMIT || len(words) < 0 || len(words) >= WORD_LIMIT { return false }
	append(section, u32(len(words) + 1) << 16 | opcode)
	append(section, ..words)
	return true
}

emit_op :: proc(section: ^Words, opcode: u32, operands: ..u32) {
	if !emit_op_words(section, opcode, operands) {
		panic("SPIR-V instruction exceeds 65535-word limit")
	}
}

// emit_string appends a SPIR-V instruction with a NUL-terminated UTF-8 string
// operand and returns false without mutating section if the instruction would
// exceed the 16-bit SPIR-V word limit or the string contains an embedded NUL.
emit_string :: proc(section: ^Words, opcode: u32, text: string, prefix: ..u32) -> bool {
	string_words := len(text) / 4 + 1
	if opcode > WORD_LIMIT || len(prefix) + string_words >= WORD_LIMIT { return false }
	for index in 0 ..< len(text) {
		if text[index] == 0 { return false }
	}
	start := len(section)
	total_words := 1 + len(prefix) + string_words
	append(section, u32(total_words) << 16 | opcode)
	append(section, ..prefix)
	word: u32
	for index in 0 ..< len(text) {
		word |= u32(text[index]) << (8 * uint(index % 4))
		if index % 4 == 3 {
			append(section, word)
			word = 0
		}
	}
	append(section, word)
	assert(len(section) - start == total_words)
	return true
}

require_capability :: proc(writer: ^Writer, capability: u32) {
	if writer.caps[capability] { return }
	writer.caps[capability] = true
	emit_op(&writer.capabilities, 17, capability)
}

require_extension :: proc(writer: ^Writer, extension: string) {
	if writer.exts[extension] { return }
	writer.exts[strings.clone(extension, writer.allocator)] = true
	if !emit_string(&writer.extensions, 10, extension) { writer.overflow = true }
}

import_glsl_std_450 :: proc(writer: ^Writer) -> u32 {
	if writer.glsl == 0 {
		writer.glsl = alloc_id(writer)
		if !emit_string(&writer.ext_inst_imports, 11, "GLSL.std.450", writer.glsl) {
			writer.overflow = true
			return 0
		}
	}
	return writer.glsl
}

assemble_module :: proc(writer: ^Writer, allocator := context.allocator) -> []u32 {
	count := 5
	for section in sections(writer) { count += len(section) }
	result := make([]u32, count, allocator)
	header := [?]u32{0x07230203, writer.target.version, 0, writer.bound, 0}
	offset := copy(result, header[:])
	for section in sections(writer) { offset += copy(result[offset:], section[:]) }
	return result
}
