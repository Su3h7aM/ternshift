package ir

import "core:mem"
import "core:strings"

Descriptor_Binding :: struct {set, binding: u32}
Storage_Binding :: distinct Descriptor_Binding
Constant_Binding :: distinct Descriptor_Binding
Immediate_Binding :: struct {offset: u32}
Workgroup_Binding :: struct {}
Spec_Const_Binding :: struct {id: Spec_Const_Id}
Global_Binding :: union {Storage_Binding, Constant_Binding, Immediate_Binding, Workgroup_Binding, Spec_Const_Binding}

Global :: struct {
	name: Name_Id,
	type: Type_Id,
	binding: Global_Binding,
	access: Access_Mode,
	initializer: Const_Id,
	feature: Feature_Id,
	zero_init: bool,
	span: Span_Id,
}
Feature :: struct {name: Name_Id, type: Type_Id, default_value: Const_Id, span: Span_Id}
Requirement_Target :: union {Feature_Id, Func_Id, Global_Id}
Requirement :: struct {
	target: Requirement_Target,
	condition: Const_Id,
	clause: Name_Id,
	span: Span_Id,
}
Import :: struct {module: Module_Id, name, alias: Name_Id, span: Span_Id}
Export_Target :: union {Func_Id, Global_Id, Type_Id}
Export :: struct {name: Name_Id, target: Export_Target, span: Span_Id}
Local_Size_Dimension :: union {u32, Spec_Const_Id, Const_Id}
Local_Size :: [3]Local_Size_Dimension
Entry_Point :: struct {
	function: Func_Id,
	export_name: Name_Id,
	stage: Stage,
	workgroup_size: Local_Size,
	workgroup_limit: Maybe(u32),
	span: Span_Id,
}

Module :: struct {
	arena: mem.Dynamic_Arena,
	allocator: mem.Allocator,
	id: Module_Id,
	names: [dynamic]string,
	name_ids: map[string]Name_Id,
	spans: [dynamic]Span,
	types: Type_Table,
	constants: Const_Table,
	globals: [dynamic]Global,
	features: [dynamic]Feature,
	requirements: [dynamic]Requirement,
	imports: [dynamic]Import,
	functions: [dynamic]^Function,
	exports: [dynamic]Export,
	entry_points: [dynamic]Entry_Point,
}

module_init :: proc(module: ^Module, id: Module_Id = 0, allocator := context.allocator) {
	module^ = {}
	mem.dynamic_arena_init(&module.arena, allocator, allocator)
	arena := mem.dynamic_arena_allocator(&module.arena)
	module.allocator = arena
	module.id = id
	module.names = make([dynamic]string, arena)
	module.name_ids = make(map[string]Name_Id, arena)
	module.spans = make([dynamic]Span, arena)
	module.globals = make([dynamic]Global, arena)
	module.features = make([dynamic]Feature, arena)
	module.requirements = make([dynamic]Requirement, arena)
	module.imports = make([dynamic]Import, arena)
	module.functions = make([dynamic]^Function, arena)
	module.exports = make([dynamic]Export, arena)
	module.entry_points = make([dynamic]Entry_Point, arena)
	type_table_init(&module.types, arena)
	const_table_init(&module.constants, arena)
}

module_destroy :: proc(module: ^Module) {
	mem.dynamic_arena_destroy(&module.arena)
	module^ = {}
}

name_intern :: proc(module: ^Module, name: string) -> Name_Id {
	if name == "" { return 0 }
	if id, ok := module.name_ids[name]; ok { return id }
	owned := strings.clone(name, module.allocator)
	append(&module.names, owned)
	id := Name_Id(len(module.names))
	module.name_ids[owned] = id
	return id
}

name_get :: proc(module: ^Module, id: Name_Id) -> string {
	if !valid_id(id, len(module.names)) { return "" }
	return module.names[int(id)-1]
}

span_add :: proc(module: ^Module, span: Span) -> Span_Id {
	span := span
	span.file = name_get(module, name_intern(module, span.file))
	append(&module.spans, span)
	return Span_Id(len(module.spans))
}

span_get :: proc(module: ^Module, id: Span_Id) -> Span {
	if !valid_id(id, len(module.spans)) { return {} }
	return module.spans[int(id)-1]
}

global_add :: proc(module: ^Module, global: Global) -> Global_Id {
	append(&module.globals, global)
	return Global_Id(len(module.globals))
}

global_get :: proc(module: ^Module, id: Global_Id) -> (Global, bool) {
	if !valid_id(id, len(module.globals)) { return {}, false }
	return module.globals[int(id)-1], true
}

feature_add :: proc(module: ^Module, feature: Feature) -> Feature_Id {
	append(&module.features, feature)
	return Feature_Id(len(module.features))
}

valid_requirement :: proc(module: ^Module, requirement: Requirement) -> bool {
	switch target in requirement.target {
	case nil: return false
	case Feature_Id: if !valid_id(target, len(module.features)) { return false }
	case Func_Id: if function_get(module, target) == nil { return false }
	case Global_Id: if !valid_id(target, len(module.globals)) { return false }
	}
	if name_get(module, requirement.clause) == "" || (requirement.span != 0 && !valid_id(requirement.span, len(module.spans))) {
		return false
	}
	condition := const_get(&module.constants, requirement.condition)
	scalar, ok := type_get(&module.types, condition.type).(Scalar)
	_, spec := condition.value.(Spec_Const_Id)
	return ok && scalar_info(scalar).class == .Bool && !spec
}

function_get :: proc(module: ^Module, id: Func_Id) -> ^Function {
	if !valid_id(id, len(module.functions)) { return nil }
	return module.functions[int(id)-1]
}
