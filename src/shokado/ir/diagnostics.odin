package ir

import "core:fmt"
import "core:mem"
import "core:strings"

// Spans refer to half-open byte offsets. File, line and column are optional.
Span :: struct {
	file: string,
	start, end: u32,
	line, column: u32,
}
Severity :: enum u8 {Error, Warning, Remark, Help, Note}
Diagnostic :: struct {span: Span, severity: Severity, message: string}
Diagnostics :: struct {
	arena: mem.Dynamic_Arena,
	items: [dynamic]Diagnostic,
	error_count: int,
}

diagnostics_init :: proc(diagnostics: ^Diagnostics, allocator := context.allocator) {
	diagnostics^ = {}
	mem.dynamic_arena_init(&diagnostics.arena, allocator, allocator)
	diagnostics.items = make([dynamic]Diagnostic, mem.dynamic_arena_allocator(&diagnostics.arena))
}

diagnostics_destroy :: proc(diagnostics: ^Diagnostics) {
	mem.dynamic_arena_destroy(&diagnostics.arena)
	diagnostics^ = {}
}

diagnostic_add :: proc(diagnostics: ^Diagnostics, severity: Severity, span: Span, message: string) {
	span := span
	allocator := mem.dynamic_arena_allocator(&diagnostics.arena)
	span.file = strings.clone(span.file, allocator)
	append(&diagnostics.items, Diagnostic{span, severity, strings.clone(message, allocator)})
	if severity == .Error { diagnostics.error_count += 1 }
}

diagnostic_addf :: proc(diagnostics: ^Diagnostics, severity: Severity, span: Span, format: string, args: ..any) {
	span := span
	allocator := mem.dynamic_arena_allocator(&diagnostics.arena)
	span.file = strings.clone(span.file, allocator)
	append(&diagnostics.items, Diagnostic{span, severity, fmt.aprintf(format, ..args, allocator = allocator)})
	if severity == .Error { diagnostics.error_count += 1 }
}

// The returned text belongs to the caller's allocator.
diagnostics_format :: proc(diagnostics: ^Diagnostics, allocator := context.allocator) -> string {
	output := strings.builder_make(allocator)
	labels := [Severity]string{.Error = "error", .Warning = "warning", .Remark = "remark", .Help = "help", .Note = "note"}
	for item in diagnostics.items {
		span := item.span
		if span.file != "" {
			if span.line != 0 {
				fmt.sbprintf(&output, "%s:%d:%d: ", span.file, span.line, span.column)
			} else {
				fmt.sbprintf(&output, "%s:%d: ", span.file, span.start)
			}
		}
		fmt.sbprintf(&output, "%s: %s\n", labels[item.severity], item.message)
	}
	return strings.to_string(output)
}
