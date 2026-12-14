package bento

import "../ir"
import "core:fmt"
import "core:mem"
import "core:strings"

// Import_Provider loads the module an `import` names. The returned module is
// the export surface that `check` produced for it, or one built by hand.
Import_Provider :: struct {
	data: rawptr,
	load: proc(data: rawptr, name: string) -> (^ir.Module, bool),
}

// Options configures one `check`. A Registry lets importers read the syntax of
// the modules a provider returns, which the IR alone cannot hold, such as
// `[vector; const N]T` parameters. Without it only what the IR carries is
// imported.
Options :: struct {
	provider: Import_Provider,
	registry: ^Registry,
}

// Registry maps the module of a Sema_Result to that result. The results stay
// owned by their creator and must outlive every importer.
Registry :: struct {
	results: map[^ir.Module]^Sema_Result,
	next_module: u32,
}

registry_init :: proc(registry: ^Registry, allocator := context.allocator) {
	registry^ = {results = make(map[^ir.Module]^Sema_Result, allocator)}
}

registry_destroy :: proc(registry: ^Registry) {
	delete(registry.results)
	registry^ = {}
}

Decl_Kind :: enum u8 {Struct, Feature, Enum, Domain, Alias, Const, Fn}
Decl_State :: enum u8 {Unresolved, Resolving, Resolved}

// Generic is one generic parameter of a function or struct. Const generics come
// from `const N` in an array or vector type.
Generic_Spec :: struct {
	name: string,
	kind: enum u8 {Type, Const, Space},
	bound: ir.Bound,
	type: ir.Type_Id, // type of a const generic
	node: Node_Id,
}

Instance_Entry :: struct {
	args: []ir.Generic_Arg,
	type: ir.Type_Id,
}

// Decl is a top-level declaration, registered before any is checked so that
// their order in the file does not matter.
Decl :: struct {
	kind: Decl_Kind,
	state: Decl_State,
	name: string,
	node: Node_Id,
	info: Decl_Info,
	env: ^Module_Env,
	id: ir.Decl_Id,
	type: ir.Type_Id, // in env.module's table: the declared type, or the value type of a const
	val: Const_Val,
	comptime: bool,
	func: ir.Func_Id,
	instances: [dynamic]Instance_Entry,
	attrs: Attrs,
	// Imported from IR only.
	signature: ir.Type_Id,
}

// Module_Env is the declarations of one module and the modules it imports.
Module_Env :: struct {
	name: string,
	ast: ^AST,
	module: ^ir.Module,
	decls: [dynamic]^Decl,
	names: map[string][dynamic]^Decl,
	imports: map[string]^Module_Env,
	usings: [dynamic]^Module_Env,
	result: ^Sema_Result,
}

// CONST_PARAM_OWNER marks the owner of a Generic_Param that stands for a `const`
// parameter in the size of an array. The low bits hold the parameter position.
CONST_PARAM_OWNER :: ir.Decl_Id(0x8000_0000)

Local_Kind :: enum u8 {Var, Type_Param, Const_Param, Space_Param, Context}

// Local is a name in a lexical scope: a variable, a generic parameter or a
// `with` context.
Local :: struct {
	kind: Local_Kind,
	name: string,
	type: ir.Type_Id,
	node: Node_Id,
	val: Const_Val, // a known const, or the folded value of an untyped literal variable
	sym: ir.Type_Id, // the generic count of the caller that a const generic is bound to
	position: u32, // one more than the index of a `const` parameter, which sizes an array of a signature; zero otherwise
	known: bool,
	space: ir.Address_Space,
	access: ir.Access_Mode,
	lit: Lit_Kind, // an untyped literal variable whose type is not fixed yet
	uses: [dynamic]Node_Id, // nodes to retype when the literal variable is fixed
	uniformity: ir.Uniformity,
	comptime: bool, // an induction variable of `const for`, or a const param
	mutated: bool,
}

Scope_Frame :: struct {
	locals: [dynamic]^Local,
}

env_find_decls :: proc(env: ^Module_Env, name: string, exported_only: bool, out: ^[dynamic]^Decl) {
	for decl in env.names[name] {
		if !exported_only || decl.info.exported { append(out, decl) }
	}
}

// split_qualified splits `mod::name` at its last `::`.
split_qualified :: proc(name: string) -> (module, rest: string) {
	if at := strings.last_index(name, "::"); at >= 0 { return name[:at], name[at + 2:] }
	return "", name
}

// Entity is what a name refers to.
Entity :: struct {
	kind: enum u8 {None, Local, Decls, Module},
	local: ^Local,
	decls: [dynamic]^Decl,
	env: ^Module_Env,
}

// lookup finds a name from the innermost scope outwards, then in the current
// module and its `using` modules, then through `mod::name` in imports.
lookup :: proc(c: ^Checker, name: string) -> (found: Entity) {
	module, rest := split_qualified(name)
	if module != "" {
		env, ok := c.env.imports[module]
		if !ok { return }
		found.kind, found.env = .Module, env
		found.decls = make([dynamic]^Decl, context.temp_allocator)
		env_find_decls(env, rest, true, &found.decls)
		if len(found.decls) > 0 { found.kind = .Decls }
		return
	}
	#reverse for frame in c.scopes[c.floor:] {
		#reverse for local in frame.locals {
			if local.name == name {
				found.kind, found.local = .Local, local
				return
			}
		}
	}
	found.decls = make([dynamic]^Decl, context.temp_allocator)
	env_find_decls(c.env, name, false, &found.decls)
	for env in c.env.usings { env_find_decls(env, name, true, &found.decls) }
	if len(found.decls) > 0 {
		found.kind = .Decls
	} else if env, ok := c.env.imports[name]; ok {
		found.kind, found.env = .Module, env
	}
	return
}

scope_push :: proc(c: ^Checker) {
	append(&c.scopes, Scope_Frame{locals = make([dynamic]^Local)})
}

scope_pop :: proc(c: ^Checker) {
	frame := pop(&c.scopes)
	delete(frame.locals)
}

scope_add :: proc(c: ^Checker, local: Local) -> ^Local {
	entry := new(Local)
	entry^ = local
	append(&c.scopes[len(c.scopes) - 1].locals, entry)
	return entry
}

// Env_Save remembers the module context so that the syntax of an imported
// declaration can be read in the module that wrote it.
Env_Save :: struct {
	env: ^Module_Env,
	ast: ^AST,
	floor: int,
	fn: ^Fn_State,
}

enter_env :: proc(c: ^Checker, env: ^Module_Env) -> Env_Save {
	saved := Env_Save{c.env, c.ast, c.floor, c.fn}
	c.env, c.ast, c.floor, c.fn = env, env.ast, len(c.scopes), nil
	return saved
}

leave_env :: proc(c: ^Checker, saved: Env_Save) {
	c.env, c.ast, c.floor, c.fn = saved.env, saved.ast, saved.floor, saved.fn
}

env_destroy :: proc(env: ^Module_Env) {
	for decl in env.decls { delete(decl.instances) }
	delete(env.decls)
	for _, list in env.names { delete(list) }
	delete(env.names)
	delete(env.imports)
	delete(env.usings)
}

// register_decls adds every top-level declaration to the environment before
// anything is resolved. Overloads of functions share a name. Any other
// duplicate is an error.
register_decls :: proc(c: ^Checker) {
	root, _ := c.ast.nodes[c.ast.root].data.(Root)
	for id in ast_list(c.ast, root.decls) {
		node_id, attrs_range, exported := id, Node_Range{}, false
		if attributed, ok := c.ast.nodes[id].data.(Attributed); ok {
			node_id, attrs_range, exported = attributed.node, attributed.attrs, attributed.exported
		}
		decl := new(Decl)
		decl.env, decl.node, decl.id = c.env, node_id, ir.Decl_Id(len(c.env.decls) + 1)
		switch d in c.ast.nodes[node_id].data {
		case Module:
			c.env.name = d.name
			free(decl)
			continue
		case Import: add_import(c, node_id, d.name)
		case Using: add_using(c, node_id, d)
		case Fn:
			decl.kind, decl.name, decl.info = .Fn, d.name, d.info
		case Struct:
			decl.kind, decl.name, decl.info = .Feature if d.is_feature else .Struct, d.name, d.info
		case Enum:
			decl.kind, decl.name, decl.info = .Enum, d.name, d.info
		case Domain:
			decl.kind, decl.name, decl.info = .Domain, d.name, d.info
		case Alias:
			decl.kind, decl.name, decl.info = .Alias, d.name, d.info
		case Const:
			decl.kind, decl.name, decl.info = .Const, d.name, d.info
		case Poison, Root, Param, With_Param, Generic, Field, Enumerator, Attributed, Attr, Binding, Pattern, Bit_Field, Let,
		     Block, If, For, For_In, Const_If, Const_For, Return, Jump, Assign, Expr_Stmt, Ident, Literal, Selector, Unary,
		     Ref, Deref, Binary, Range, Conditional, Cast, Spread, Key_Value, Call, Instance, Placeholder, Index, Field_Expr,
		     Compound, Pack, Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
			if _, poisoned := c.ast.nodes[node_id].data.(Poison); !poisoned {
				error_at(c, node_id, "unexpected declaration at file scope")
			}
		}
		if decl.name == "" {
			free(decl)
			continue
		}
		if attrs_range.count != 0 || exported {
			decl.info.attrs, decl.info.exported = attrs_range, decl.info.exported || exported
		}
		append(&c.env.decls, decl)
		list, found := &c.env.names[decl.name]
		if !found {
			c.env.names[decl.name] = make([dynamic]^Decl)
			list = &c.env.names[decl.name]
		}
		if len(list) > 0 && (decl.kind != .Fn || list[0].kind != .Fn) {
			error_at(c, node_id, "'%s' is already declared", decl.name)
		}
		append(list, decl)
	}
}

add_import :: proc(c: ^Checker, node: Node_Id, name: string) {
	if name in c.env.imports { return }
	env := load_module(c, node, name)
	if env != nil { c.env.imports[name] = env }
}

add_using :: proc(c: ^Checker, node: Node_Id, using_: Using) {
	if using_.is_module {
		add_import(c, node, using_.name)
		if env, ok := c.env.imports[using_.name]; ok { append(&c.env.usings, env) }
		return
	}
	module, rest := split_qualified(using_.name)
	env, ok := c.env.imports[module]
	if !ok {
		error_at(c, node, "module '%s' is not imported", module)
		return
	}
	found := make([dynamic]^Decl, context.temp_allocator)
	env_find_decls(env, rest, true, &found)
	if len(found) == 0 {
		error_at(c, node, "'%s' is not exported by '%s'", rest, module)
		return
	}
	for decl in found {
		list, exists := &c.env.names[rest]
		if !exists {
			c.env.names[rest] = make([dynamic]^Decl)
			list = &c.env.names[rest]
		}
		append(list, decl)
	}
}

// load_module asks the provider for a module and finds its environment.
load_module :: proc(c: ^Checker, node: Node_Id, name: string) -> ^Module_Env {
	provider := c.options.provider
	if provider.load == nil {
		error_at(c, node, "cannot import '%s': no import provider", name)
		return nil
	}
	module, ok := call_provider(c, provider, name)
	if !ok || module == nil {
		error_at(c, node, "cannot import '%s'", name)
		return nil
	}
	if c.options.registry != nil {
		if result, found := c.options.registry.results[module]; found { return &result.env }
	}
	if env, found := c.outside[module]; found { return env }
	env := env_from_ir(c, module, name)
	c.outside[module] = env
	return env
}

// call_provider runs the provider in the allocator of the caller of `check`,
// not in the arena of this check, so that what it loads outlives the check.
call_provider :: proc(c: ^Checker, provider: Import_Provider, name: string) -> (^ir.Module, bool) {
	context.allocator = c.r.allocator
	return provider.load(provider.data, name)
}

// env_from_ir builds an environment from the exports of a module that has no
// syntax available. Types, features and constants come across. Functions
// come across with the signature the IR holds.
env_from_ir :: proc(c: ^Checker, module: ^ir.Module, name: string) -> ^Module_Env {
	env := new(Module_Env)
	env.name, env.module = name, module
	env.names = make(map[string][dynamic]^Decl)
	env.imports = make(map[string]^Module_Env)
	for export in module.exports {
		decl := new(Decl)
		decl.env, decl.state = env, .Resolved
		decl.id = ir.Decl_Id(len(env.decls) + 1)
		decl.name = ir.name_get(module, export.name)
		decl.info.exported = true
		switch target in export.target {
		case ir.Type_Id:
			decl.type = target
			switch data in ir.type_get(&module.types, target) {
			case ir.Struct: decl.kind = .Feature if data.feature != 0 else .Struct
			case ir.Enum: decl.kind = .Enum
			case ir.Domain: decl.kind = .Domain
			case ir.Scalar, ir.Vector, ir.Matrix, ir.Array, ir.Ref, ir.Resource, ir.Void, ir.Poison, ir.Generic_Param, ir.Signature,
			     ir.Generic_Vector, ir.Generic_Matrix, ir.Generic_Ref:
				decl.kind = .Alias
			case nil: free(decl); continue
			}
		case ir.Global_Id:
			global, ok := ir.global_get(module, target)
			if !ok { free(decl); continue }
			decl.kind, decl.type = .Const, global.type
			if binding, is_spec := global.binding.(ir.Spec_Const_Binding); is_spec {
				decl.val, decl.comptime = {kind = .Spec, spec = binding.id}, true
			} else if global.initializer != 0 {
				decl.val, decl.comptime = const_from_ir(&module.constants, &module.types, global.initializer), true
			}
		case ir.Func_Id:
			function := ir.function_get(module, target)
			if function == nil { free(decl); continue }
			decl.kind, decl.func, decl.signature = .Fn, target, function.signature
		}
		append(&env.decls, decl)
		list, found := &env.names[decl.name]
		if !found {
			env.names[decl.name] = make([dynamic]^Decl)
			list = &env.names[decl.name]
		}
		append(list, decl)
	}
	append(&c.owned_envs, env)
	return env
}

// Diagnostics.

error_at :: proc(c: ^Checker, node: Node_Id, format: string, args: ..any) {
	diag_at(c, .Error, node, format, ..args)
}

diag_at :: proc(c: ^Checker, severity: ir.Severity, node: Node_Id, format: string, args: ..any) {
	if c.quiet_depth > 0 { return }
	span := ast_span(c.ast, node)
	// The same mistake is reported once, however many times its node is revisited.
	key := [2]u32{span.start, span.end}
	if severity == .Error {
		if key in c.reported { return }
		c.reported[key] = {}
	}
	ir.diagnostic_add(c.diagnostics, severity, span, fmt.tprintf(format, ..args))
}

// Sema_Result owns the arena the checker allocated in.
Result_Arena :: struct {
	arena: mem.Dynamic_Arena,
}
