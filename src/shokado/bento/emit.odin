package bento

import "../ir"
import "core:mem"
import "core:slice"
import "core:strings"

// Compile_Options configures compile_source. Provider and registry resolve the
// imports of the source, as in Options. Diagnostics receives every message and
// may be nil.
Compile_Options :: struct {
	provider: Import_Provider,
	registry: ^Registry,
	diagnostics: ^ir.Diagnostics,
}

// compile_source parses, checks and emits one module. The returned module is
// owned by a heap record that compile_destroy releases. A registry keeps
// reading the syntax of the module, so source must outlive it.
compile_source :: proc(name, source: string, opts: Compile_Options = {}, allocator := context.allocator) -> (mod: ^ir.Module, ok: bool) {
	diagnostics := opts.diagnostics
	local: ir.Diagnostics
	if diagnostics == nil {
		ir.diagnostics_init(&local, allocator)
		diagnostics = &local
	}
	defer if opts.diagnostics == nil { ir.diagnostics_destroy(&local) }
	ast := new(AST, allocator)
	ast^, _ = parse(source, diagnostics, name, allocator)
	result, checked := check(ast, diagnostics, {provider = opts.provider, registry = opts.registry}, allocator)
	if !checked || !emit_module(ast, result, diagnostics) {
		sema_destroy(result)
		ast_destroy(ast)
		free(ast, allocator)
		return nil, false
	}
	return &result.module, true
}

// compile_destroy releases a module returned by compile_source.
compile_destroy :: proc(mod: ^ir.Module, allocator := context.allocator) {
	if mod == nil { return }
	result := (^Sema_Result)(uintptr(mod) - offset_of(Sema_Result, module))
	ast := result.ast
	sema_destroy(result)
	ast_destroy(ast)
	free(ast, allocator)
}

// A constant global carries no descriptor, so it gets this set. Nothing refers
// to it at run time: uses are folded into constants.
CONSTANT_SET :: max(u32)

Bound_Field :: struct {
	name: string,
	global: ir.Global_Id,
}

Var_Kind :: enum u8 {Value, Memory, Context, Bindings}

// Var is a name of the function being emitted. A value is an SSA operand, a
// memory variable holds the pointer to its slot, a context is a `with`
// parameter and bindings are the fields of an entry point's resource struct.
Var :: struct {
	name: string,
	kind: Var_Kind,
	type: ir.Type_Id,
	operand: ir.Operand,
	fields: []Bound_Field,
}

Loop_Target :: struct {
	merge, continue_block: ir.Block_Id,
	exits: int,
}

Import_Key :: struct {
	module: ^ir.Module,
	function: ir.Func_Id,
}

Emitter :: struct {
	r: ^Sema_Result,
	ast: ^AST,
	mod: ^ir.Module,
	diagnostics: ^ir.Diagnostics,
	c: Checker,
	lines: []u32,
	spans: map[[2]u32]ir.Span_Id,
	imports: map[Import_Key]ir.Func_Id,
	aliases: map[string]struct{},
	bound: map[[2]u32][]Bound_Field,
	decl: ^Decl,
	fn: ^ir.Function,
	b: ir.Builder,
	vars: [dynamic]Var,
	marks: [dynamic]int,
	memory: map[string]struct{},
	loops: [dynamic]Loop_Target,
	ret: ir.Type_Id,
	allocas: int,
	contexts: map[ir.Context_Kind]ir.Value_Id,
	dead: bool,
	failed: bool,
	control_scope: ir.Uniformity,
	pair: ir.Operand,
}

// emit_module lowers every function body of a checked module into its IR. The
// declarations that check made stay as they are.
emit_module :: proc(ast: ^AST, sema: ^Sema_Result, diagnostics: ^ir.Diagnostics) -> bool {
	if !sema.ok { return false }
	// The checker's helpers allocate in the arena of the result, so emitting does too.
	context.allocator = mem.dynamic_arena_allocator(&sema.arena)
	e := Emitter{r = sema, ast = ast, mod = &sema.module, diagnostics = diagnostics}
	emitter_init(&e)
	defer emitter_destroy(&e)
	for &global in e.mod.globals {
		if global.binding == nil { global.binding = ir.Constant_Binding{CONSTANT_SET, 0} }
	}
	for decl in sema.env.decls {
		if decl.kind != .Fn || decl.func == 0 { continue }
		emit_function(&e, decl)
	}
	return !e.failed
}

@(private = "file")
emitter_init :: proc(e: ^Emitter) {
	line_starts := make([dynamic]u32)
	append(&line_starts, 0)
	for char, at in transmute([]u8)e.ast.source {
		if char == '\n' { append(&line_starts, u32(at + 1)) }
	}
	e.lines = line_starts[:]
	e.spans = make(map[[2]u32]ir.Span_Id)
	e.imports = make(map[Import_Key]ir.Func_Id)
	e.aliases = make(map[string]struct{})
	e.bound = make(map[[2]u32][]Bound_Field)
	e.memory = make(map[string]struct{})
	e.contexts = make(map[ir.Context_Kind]ir.Value_Id)
	e.c = Checker {
		r = e.r,
		diagnostics = e.diagnostics,
		module = e.mod,
		types = &e.mod.types,
		env = &e.r.env,
		ast = e.ast,
		scopes = make([dynamic]Scope_Frame),
		reported = make(map[[2]u32]struct{}),
		outside = make(map[^ir.Module]^Module_Env),
		xlated = make(map[Xlate_Key]ir.Type_Id),
		features = make(map[Feature_Key]ir.Feature_Id),
	}
	intern_basic_types(&e.c)
	scope_push(&e.c)
}

@(private = "file")
emitter_destroy :: proc(e: ^Emitter) {
	delete(e.lines)
	delete(e.spans)
	delete(e.imports)
	delete(e.aliases)
	for _, fields in e.bound { delete(fields) }
	delete(e.bound)
	delete(e.memory)
	delete(e.contexts)
	delete(e.vars)
	delete(e.marks)
	delete(e.loops)
	for len(e.c.scopes) > 0 { scope_pop(&e.c) }
	delete(e.c.scopes)
	delete(e.c.reported)
	delete(e.c.outside)
	delete(e.c.xlated)
	delete(e.c.features)
}

// ---- diagnostics and small helpers ----

@(private = "file")
fail :: proc(e: ^Emitter, node: Node_Id, format: string, args: ..any) {
	e.failed = true
	ir.diagnostic_addf(e.diagnostics, .Error, ast_span(e.ast, node), format, ..args)
}

@(private = "file")
span_of :: proc(e: ^Emitter, node: Node_Id) -> ir.Span_Id {
	start, end := e.ast.nodes[node].start, e.ast.nodes[node].end
	if id, ok := e.spans[{start, end}]; ok { return id }
	line, _ := slice.binary_search(e.lines, start + 1)
	line_start := e.lines[line - 1] if line > 0 else 0
	span := ir.Span{file = e.ast.file, start = start, end = end, line = u32(line), column = start - line_start + 1}
	id := ir.span_add(e.mod, span)
	e.spans[{start, end}] = id
	return id
}

@(private = "file")
locate :: proc(e: ^Emitter, node: Node_Id) { e.b.span = span_of(e, node) }

@(private = "file")
type_at :: proc(e: ^Emitter, node: Node_Id) -> ir.Type_Id {
	if node == NIL || int(node) >= len(e.r.types) { return 0 }
	return e.r.types[node]
}

@(private = "file")
tget :: proc(e: ^Emitter, id: ir.Type_Id) -> ir.Type { return ir.type_get(&e.mod.types, id) }

@(private = "file")
is_ref :: proc(e: ^Emitter, id: ir.Type_Id) -> bool {
	_, ok := tget(e, id).(ir.Ref)
	return ok
}

@(private = "file")
operand_type :: proc(e: ^Emitter, operand: ir.Operand) -> ir.Type_Id {
	#partial switch value in operand {
	case ir.Value_Id: return ir.value_get(e.fn, value).type
	case ir.Const_Id: return ir.const_get(&e.mod.constants, value).type
	case ir.Type_Id:
		if generic, ok := tget(e, value).(ir.Generic_Param); ok {
			type, _ := generic.constraint.(ir.Type_Id)
			return type
		}
	}
	return 0
}

@(private = "file")
ref_type :: proc(e: ^Emitter, target: ir.Type_Id, space: ir.Address_Space, access: ir.Access_Mode) -> ir.Type_Id {
	return ir.type_intern(&e.mod.types, ir.Ref{target, space, access})
}

@(private = "file")
terminated :: proc(e: ^Emitter) -> bool {
	block := ir.block_get(e.fn, e.b.block)
	return block == nil || block.terminator != 0
}

// emit appends an instruction to the current block.
@(private = "file")
emit :: proc(e: ^Emitter, op: ir.Op, type: ir.Type_Id, operands: []ir.Operand = nil, secondary: ir.Type_Id = 0) -> ir.Inst_Id {
	id := ir.builder_emit(&e.b, op, type, operands, secondary)
	if id == 0 { e.failed = true }
	return id
}

@(private = "file")
emit_value :: proc(e: ^Emitter, op: ir.Op, type: ir.Type_Id, operands: ..ir.Operand) -> ir.Operand {
	id := emit(e, op, type, operands)
	if inst := ir.inst_get(e.fn, id); inst != nil { return inst.result }
	return nil
}

@(private = "file")
terminate :: proc(e: ^Emitter, op: ir.Op, operands: []ir.Operand = nil, edges: []ir.Edge = nil, region: ir.Region = {}) {
	if ir.builder_terminate(&e.b, op, operands, edges, region) == 0 { e.failed = true }
	e.dead = true
}

@(private = "file")
new_block :: proc(e: ^Emitter) -> ir.Block_Id { return ir.builder_block(&e.b) }

@(private = "file")
position :: proc(e: ^Emitter, block: ir.Block_Id) {
	ir.builder_position(&e.b, block)
	e.dead = false
}

@(private = "file")
branch :: proc(e: ^Emitter, target: ir.Block_Id) {
	terminate(e, .BR, edges = {{target = target}})
}

// close_unreachable gives a block that no edge reaches a terminator, so that
// the function stays well formed, and marks the emitter dead.
@(private = "file")
close_unreachable :: proc(e: ^Emitter) {
	if _, void := tget(e, e.ret).(ir.Void); void || e.ret == 0 {
		terminate(e, .RETURN)
		return
	}
	value := emit_value(e, .UNDEF, e.ret)
	terminate(e, .RETURN, {value})
}

@(private = "file")
const_value :: proc(e: ^Emitter, value: Const_Val, type: ir.Type_Id) -> ir.Operand {
	id := const_id(&e.c, value, type)
	if id == 0 {
		e.failed = true
		return nil
	}
	return id
}

@(private = "file")
u32_const :: proc(e: ^Emitter, value: u64) -> ir.Operand { return const_value(e, const_int(i128(value)), e.c.u32_type) }

// const_lane reads the first lane of a constant operand.
@(private = "file")
const_lane :: proc(e: ^Emitter, operand: ir.Operand) -> (value: u64, ok: bool) {
	id := operand.(ir.Const_Id) or_return
	literal := ir.const_get(&e.mod.constants, id).value.(ir.Literal) or_return
	if len(literal.lanes) == 0 { return 0, false }
	return literal.lanes[0], true
}

@(private = "file")
const_known_bool :: proc(e: ^Emitter, node: Node_Id) -> (value: bool, known: bool) {
	if literal, ok := e.ast.nodes[node].data.(Literal); ok {
		#partial switch literal.kind {
		case .True: return true, true
		case .False: return false, true
		}
	}
	if id, ok := e.r.consts[node]; ok {
		lane, valid := const_lane(e, id)
		return lane != 0, valid
	}
	return false, false
}

// ---- shapes ----

Shape :: struct {
	scalar: ir.Scalar,
	class: ir.Scalar_Class,
	lanes: int, // zero for a scalar
	is_matrix: bool,
	ok: bool,
}

@(private = "file")
shape_of :: proc(e: ^Emitter, id: ir.Type_Id) -> Shape {
	#partial switch data in tget(e, id) {
	case ir.Scalar: return {data, ir.scalar_info(data).class, 0, false, true}
	case ir.Vector:
		inner := shape_of(e, data.element)
		inner.lanes = int(data.lanes)
		return inner
	case ir.Matrix:
		inner := shape_of(e, data.element)
		inner.lanes, inner.is_matrix = int(data.rows), true
		return inner
	case ir.Enum: return shape_of(e, data.base)
	case ir.Domain: return shape_of(e, data.underlying)
	case ir.Generic_Param:
		bound, _ := data.constraint.(ir.Bound)
		class := ir.Scalar_Class.Sint
		scalar := ir.Scalar.I32
		#partial switch bound {
		case .Floating, .Floating_Like, .Floating_Vector: class, scalar = .Float, .F32
		case .Unsigned, .Unsigned_Like, .Unsigned_Vector: class, scalar = .Uint, .U32
		case .Boolean, .Boolean_Like, .Boolean_Vector: class, scalar = .Bool, .B32
		}
		return {scalar, class, 0, false, true}
	}
	return {}
}

// ---- functions ----

@(private = "file")
push_scope :: proc(e: ^Emitter) { append(&e.marks, len(e.vars)) }

@(private = "file")
pop_scope :: proc(e: ^Emitter) { resize(&e.vars, pop(&e.marks)) }

@(private = "file")
declare :: proc(e: ^Emitter, var: Var) { append(&e.vars, var) }

@(private = "file")
find_var :: proc(e: ^Emitter, name: string) -> (var: Var, found: bool) {
	#reverse for item in e.vars {
		if item.name == name { return item, true }
	}
	return {}, false
}

@(private = "file")
emit_function :: proc(e: ^Emitter, decl: ^Decl) {
	fn := ir.function_get(e.mod, decl.func)
	data := e.ast.nodes[decl.node].data.(Fn)
	if fn == nil || fn.definition != .Body || data.body == NIL { return }
	signature := ir.type_get(&e.mod.types, fn.signature).(ir.Signature)
	entry := decl.attrs.stage != nil
	e.decl, e.fn, e.b, e.ret, e.allocas = decl, fn, ir.builder_init(fn), signature.result, 0
	e.dead = false
	e.control_scope = .Const
	clear(&e.vars)
	clear(&e.marks)
	clear(&e.loops)
	clear(&e.memory)
	clear(&e.contexts)
	saved := enter_env(&e.c, &e.r.env)
	defer leave_env(&e.c, saved)
	scope_push(&e.c)
	defer scope_pop(&e.c)
	push_generics(&e.c, decl, data)
	fn.math = e.r.math[decl.node]
	e.b.math = fn.math
	if _, has_math := decl.attrs.math.?; has_math {
		e.b.math_policy = .Explicit_Flags if card(fn.math) != 0 else .Explicit_Strict
	}
	e.b.span = span_of(e, decl.node)
	new_block(e)
	scan_memory(e, data.body)
	push_scope(e)
	defer pop_scope(e)
	generics := collect_generics(&e.c, data)
	for spec, index in generics {
		if spec.kind == .Const && index < len(signature.generics) {
			declare(e, {name = spec.name, kind = .Value, type = spec.type, operand = signature.generics[index]})
		}
	}
	params := ast_list(e.ast, data.params)
	kept := make([dynamic]ir.Type_Id, context.temp_allocator)
	kept_const_params: bit_set[0 ..< ir.MAX_CONST_PARAMS; u32]
	dropped_bindings := false
	spills := make([dynamic]Var, context.temp_allocator)
	for id, index in params {
		param := e.ast.nodes[id].data.(Param) or_continue
		type := signature.params[index] if index < len(signature.params) else e.c.poison_type
		if entry || is_bindings_struct(&e.c, type) {
			if !entry { dropped_bindings = true }
			declare(e, {name = param.name, kind = .Bindings, type = type, fields = bind_fields(e, id, type)})
			continue
		}
		if param.is_const && len(kept) < ir.MAX_CONST_PARAMS { kept_const_params += {len(kept)} }
		append(&kept, type)
		// A callee cannot know how uniform its arguments are, so a parameter claims the widest scope
		// a call can be uniform in, and each call checks its own control flow.
		uniformity := ir.Uniformity.Const if param.is_const else .Workgroup
		value := ir.builder_param(&e.b, type, uniformity)
		name := "self" if param.is_self else param.name
		if name in e.memory && !is_ref(e, type) {
			append(&spills, Var{name = name, kind = .Memory, type = type, operand = value})
		} else {
			declare(e, {name = name, kind = .Value, type = type, operand = value})
		}
	}
	if entry || dropped_bindings {
		fn.signature = ir.type_intern(&e.mod.types, ir.Signature{
			params = kept[:], contexts = signature.contexts, result = signature.result, second = signature.second,
			const_params = kept_const_params,
			generics = signature.generics, compile_time = signature.compile_time,
		})
	}
	for context_param in signature.contexts {
		e.contexts[context_param.kind] = ir.builder_param(&e.b, context_param.type, ir.context_info(context_param.kind).uniformity)
	}
	for spill in spills {
		slot := emit_alloca(e, spill.type)
		emit(e, .STORE, 0, {slot, spill.operand})
		declare(e, {name = spill.name, kind = .Memory, type = spill.type, operand = slot})
	}
	for id in ast_list(e.ast, data.with) {
		with := e.ast.nodes[id].data.(With_Param) or_continue
		quiet(&e.c)
		type := resolve_type(&e.c, with.type)
		unquiet(&e.c)
		declare(e, {name = with.name, kind = .Context, type = type})
	}
	body := e.ast.nodes[data.body].data.(Block) or_else {}
	emit_stmts(e, ast_list(e.ast, body.stmts))
	if !e.dead {
		if _, void := tget(e, e.ret).(ir.Void); void || e.ret == 0 {
			terminate(e, .RETURN)
		} else {
			close_unreachable(e)
		}
	}
}

// bind_fields declares the resources of an entry point's binding struct as
// module globals.
@(private = "file")
bind_fields :: proc(e: ^Emitter, param: Node_Id, type: ir.Type_Id) -> []Bound_Field {
	structure, ok := tget(e, type).(ir.Struct)
	if !ok {
		fail(e, param, "an entry point takes a struct of bindings")
		return nil
	}
	key := [2]u32{u32(structure.identity.module), u32(structure.identity.decl)}
	if fields, found := e.bound[key]; found { return fields }
	node := NIL
	for decl in e.r.env.decls {
		if decl.kind != .Struct || decl.type != type { continue }
		node = decl.node
	}
	fields := make([]Bound_Field, len(structure.fields))
	if node == NIL {
		fail(e, param, "the bindings of an entry point must be declared in its module")
		e.bound[key] = fields
		return fields
	}
	items := ast_list(e.ast, e.ast.nodes[node].data.(Struct).fields)
	at := 0
	for item in items {
		field := e.ast.nodes[item].data.(Field) or_continue
		if at >= len(structure.fields) { break }
		member := structure.fields[at]
		fields[at].name = field.name
		quiet(&e.c)
		attrs := parse_attrs(&e.c, field.info.attrs, .Field)
		unquiet(&e.c)
		global := ir.Global{name = ir.name_intern(e.mod, field.name), type = member.type, span = span_of(e, item)}
		switch {
		case attrs.storage != nil:
			global.binding, global.access = ir.Storage_Binding{0, attrs.storage.?}, .Read_Write
		case attrs.constant != nil:
			global.binding = ir.Constant_Binding{0, attrs.constant.?}
		case attrs.immediate != nil:
			global.binding = ir.Immediate_Binding{attrs.immediate.?}
		case:
			fail(e, item, "binding '%s' is not a buffer, constant or immediate resource", field.name)
			at += 1
			continue
		}
		fields[at].global = ir.global_add(e.mod, global)
		if requirement, guarded := e.r.field_requirements[attrs.requires]; guarded {
			requirement.target = fields[at].global
			append(&e.mod.requirements, requirement)
		}
		at += 1
	}
	e.bound[key] = fields
	return fields
}

// ---- memory variables ----

// scan_memory finds the names that the function assigns or takes the address
// of. Those variables live in memory.
@(private = "file")
scan_memory :: proc(e: ^Emitter, id: Node_Id) {
	if id == NIL { return }
	children := make([dynamic]Node_Id, context.temp_allocator)
	#partial switch data in e.ast.nodes[id].data {
	case Assign:
		if name, ok := root_name(e, data.target); ok { e.memory[name] = {} }
	case Ref:
		if name, ok := root_name(e, data.operand); ok { e.memory[name] = {} }
	case Const_For:
		scan_memory(e, data.body)
		return
	}
	node_children(e.ast, id, &children)
	for child in children { scan_memory(e, child) }
}

@(private = "file")
root_name :: proc(e: ^Emitter, id: Node_Id) -> (string, bool) {
	#partial switch data in e.ast.nodes[id].data {
	case Ident: return data.name, true
	case Field_Expr: return root_name(e, data.base)
	case Index: return root_name(e, data.base)
	}
	return "", false
}

@(private = "file")
node_children :: proc(ast: ^AST, id: Node_Id, out: ^[dynamic]Node_Id) {
	add :: proc(out: ^[dynamic]Node_Id, id: Node_Id) {
		if id != NIL { append(out, id) }
	}
	list :: proc(ast: ^AST, out: ^[dynamic]Node_Id, range: Node_Range) {
		for id in ast_list(ast, range) { append(out, id) }
	}
	#partial switch data in ast.nodes[id].data {
	case Let: add(out, data.binding); add(out, data.value)
	case Const: add(out, data.value)
	case Block: list(ast, out, data.stmts)
	case If: add(out, data.init); add(out, data.cond); add(out, data.then); add(out, data.else_)
	case For: add(out, data.init); add(out, data.cond); add(out, data.step); add(out, data.body)
	case For_In: add(out, data.iterable); add(out, data.body)
	case Const_If: add(out, data.cond); add(out, data.then); add(out, data.else_)
	case Const_For: add(out, data.init); add(out, data.cond); add(out, data.step); add(out, data.body)
	case Return: list(ast, out, data.values)
	case Assign: add(out, data.target); add(out, data.value)
	case Expr_Stmt: add(out, data.expr)
	case Attributed: add(out, data.node)
	case Unary: add(out, data.operand)
	case Ref: add(out, data.operand)
	case Deref: add(out, data.operand)
	case Binary: add(out, data.lhs); add(out, data.rhs)
	case Range: add(out, data.lo); add(out, data.hi)
	case Conditional: add(out, data.cond); add(out, data.then); add(out, data.else_)
	case Cast: add(out, data.expr)
	case Spread: add(out, data.operand)
	case Key_Value: add(out, data.key); add(out, data.value)
	case Call: add(out, data.callee); list(ast, out, data.args)
	case Index: add(out, data.base); list(ast, out, data.indices)
	case Field_Expr: add(out, data.base)
	case Compound: list(ast, out, data.items)
	case Pattern: list(ast, out, data.items)
	}
}

// emit_alloca reserves a slot in the entry block, whichever block asks.
@(private = "file")
emit_alloca :: proc(e: ^Emitter, type: ir.Type_Id) -> ir.Operand {
	slot_type := ref_type(e, type, .Thread, .Read_Write)
	here := e.b.block
	id := emit(e, .ALLOCA, slot_type, {type})
	inst := ir.inst_get(e.fn, id)
	if inst == nil { return nil }
	if here != e.fn.entry {
		block := ir.block_get(e.fn, here)
		pop(&block.instructions)
		entry := ir.block_get(e.fn, e.fn.entry)
		inject_at(&entry.instructions, e.allocas, id)
		e.fn.values[int(inst.result) - 1].block = e.fn.entry
	} else {
		block := ir.block_get(e.fn, here)
		// Keep slots ahead of the other instructions of the entry block.
		pop(&block.instructions)
		inject_at(&block.instructions, e.allocas, id)
	}
	e.allocas += 1
	return inst.result
}

// ---- statements ----

@(private = "file")
emit_stmts :: proc(e: ^Emitter, stmts: []Node_Id) {
	for stmt in stmts {
		if e.dead || e.failed { return }
		emit_stmt(e, stmt)
	}
}

@(private = "file")
emit_block :: proc(e: ^Emitter, id: Node_Id) {
	if id == NIL { return }
	if block, ok := e.ast.nodes[id].data.(Block); ok {
		push_scope(e)
		defer pop_scope(e)
		emit_stmts(e, ast_list(e.ast, block.stmts))
		return
	}
	emit_stmt(e, id)
}

@(private = "file")
emit_stmt :: proc(e: ^Emitter, id: Node_Id) {
	locate(e, id)
	switch data in e.ast.nodes[id].data {
	case Attributed: emit_attributed(e, data)
	case Block: emit_block(e, id)
	case Let: emit_let(e, id, data)
	case Const: emit_local_const(e, id, data)
	case Assign: emit_assign(e, id, data)
	case Expr_Stmt:
		if data.assume {
			cond := emit_expr_as(e, data.expr, e.c.b32_type)
			locate(e, id)
			emit(e, .ASSUME, 0, {cond})
		} else {
			emit_expr(e, data.expr)
		}
	case Return: emit_return(e, id, data)
	case Jump: emit_jump(e, id, data)
	case If: emit_if(e, id, data)
	case Const_If: emit_const_if(e, id, data)
	case For: emit_for(e, id, data)
	case For_In: emit_for_in(e, id, data)
	case Const_For: emit_const_for(e, id, data)
	case Poison, Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias,
	     Attr, Binding, Pattern, Bit_Field, Ident, Literal, Selector, Unary, Ref, Deref, Binary, Range, Conditional, Cast,
	     Spread, Key_Value, Call, Instance, Placeholder, Index, Field_Expr, Compound, Pack, Type_Name, Type_Bracket,
	     Type_Tuple, Type_Ref, Type_Function, Type_Space:
		fail(e, id, "this statement cannot be emitted")
	}
}

@(private = "file")
emit_attributed :: proc(e: ^Emitter, data: Attributed) {
	saved, policy := e.b.math, e.b.math_policy
	if flags, ok := e.r.math[data.node]; ok {
		if _, is_block := e.ast.nodes[data.node].data.(Block); is_block {
			e.b.math = flags
			e.b.math_policy = .Explicit_Flags if card(flags) != 0 else .Explicit_Strict
		}
	}
	emit_stmt(e, data.node)
	e.b.math, e.b.math_policy = saved, policy
}

@(private = "file")
emit_return :: proc(e: ^Emitter, id: Node_Id, data: Return) {
	values := ast_list(e.ast, data.values)
	if len(values) > 1 {
		fail(e, id, "a function returns at most one value in IR")
		return
	}
	if len(values) == 0 {
		terminate(e, .RETURN)
		return
	}
	value := emit_expr_as(e, values[0], e.ret)
	terminate(e, .RETURN, {value})
}

@(private = "file")
emit_jump :: proc(e: ^Emitter, id: Node_Id, data: Jump) {
	switch data.kind {
	case .Break, .Continue:
		if len(e.loops) == 0 {
			fail(e, id, "no loop to leave")
			return
		}
		target := &e.loops[len(e.loops) - 1]
		if data.kind == .Break {
			target.exits += 1
			terminate(e, .BREAK, edges = {{target = target.merge}})
		} else {
			terminate(e, .CONTINUE, edges = {{target = target.continue_block}})
		}
	case .Kill: terminate(e, .KILL)
	case .Demote: emit(e, .DEMOTE, 0)
	}
}

// ---- bindings ----

@(private = "file")
let_type :: proc(e: ^Emitter, id: Node_Id, data: Let) -> ir.Type_Id {
	if type := type_at(e, id); type != 0 { return type }
	return type_at(e, data.value)
}

@(private = "file")
emit_let :: proc(e: ^Emitter, id: Node_Id, data: Let) {
	if data.is_with { return }
	switch binding in e.ast.nodes[data.binding].data {
	case Binding: emit_binding(e, id, data, binding)
	case Pattern: emit_pattern(e, id, data, binding)
	case Poison, Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias,
	     Const, Attributed, Attr, Bit_Field, Let, Block, If, For, For_In, Const_If, Const_For, Return, Jump, Assign,
	     Expr_Stmt, Ident, Literal, Selector, Unary, Ref, Deref, Binary, Range, Conditional, Cast, Spread, Key_Value, Call,
	     Instance, Placeholder, Index, Field_Expr, Compound, Pack, Type_Name, Type_Bracket, Type_Tuple, Type_Ref,
	     Type_Function, Type_Space:
		fail(e, id, "expected a variable")
	}
}

@(private = "file")
emit_binding :: proc(e: ^Emitter, id: Node_Id, data: Let, binding: Binding) {
	type := let_type(e, id, data)
	if type == 0 {
		fail(e, id, "the type of '%s' is unknown", binding.name)
		return
	}
	space := ir.Address_Space.Thread
	if binding.type != NIL {
		if space_type, ok := e.ast.nodes[binding.type].data.(Type_Space); ok {
			found: bool
			space, found = resolve_space(&e.c, binding.type, space_type.space)
			if !found {
				fail(e, id, "unknown memory space '%s'", space_type.space)
				return
			}
		}
	}
	if space == .Workgroup {
		global := ir.global_add(e.mod, {
			name = ir.name_intern(e.mod, binding.name), type = type, binding = ir.Workgroup_Binding{}, access = .Read_Write,
			zero_init = id in e.r.zero_init, span = span_of(e, id),
		})
		slot := emit_value(e, .GLOBAL, ref_type(e, type, .Workgroup, .Read_Write), global)
		declare(e, {name = binding.name, kind = .Memory, type = type, operand = slot})
		return
	}
	if space != .Thread {
		fail(e, id, "a local variable cannot live in the '%s' space", space_names[space])
		return
	}
	var := Var{name = binding.name, type = type}
	value: ir.Operand
	if data.value != NIL { value = emit_expr_as(e, data.value, type) }
	if binding.name == "" || binding.name == "_" { return }
	if binding.name in e.memory && !is_ref(e, type) {
		slot := emit_alloca(e, type)
		if data.value != NIL { emit(e, .STORE, 0, {slot, value}) }
		var.kind, var.operand = .Memory, slot
	} else {
		var.kind, var.operand = .Value, value
	}
	declare(e, var)
}

@(private = "file")
emit_local_const :: proc(e: ^Emitter, id: Node_Id, data: Const) {
	type := type_at(e, data.value)
	declare(e, {name = data.name, kind = .Value, type = type, operand = emit_expr_as(e, data.value, type)})
}

@(private = "file")
emit_pattern :: proc(e: ^Emitter, id: Node_Id, data: Let, pattern: Pattern) {
	items := ast_list(e.ast, pattern.items)
	type := type_at(e, data.value)
	#partial switch pattern.open {
	case .LParen:
		first := emit_expr(e, data.value)
		second := e.pair
		parts := [2]ir.Operand{first, second}
		types := [2]ir.Type_Id{type, e.r.second[data.value]}
		for item, index in items {
			if index >= 2 { break }
			bind_part(e, item, parts[index], types[index])
		}
	case .LBracket:
		value := emit_expr(e, data.value)
		base := type
		if ref, ok := tget(e, type).(ir.Ref); ok { base = ref.target }
		count: int
		element: ir.Type_Id
		#partial switch shape in tget(e, base) {
		case ir.Vector: count, element = int(shape.lanes), shape.element
		case ir.Array:
			known, _ := shape.count.(u64)
			count, element = int(known), shape.element
		case:
			fail(e, id, "cannot destructure this value")
			return
		}
		for item, index in items {
			if index >= count { break }
			if _, spread := e.ast.nodes[item].data.(Spread); spread { break }
			part := emit_value(e, .EXTRACT, element, value, ir.Literal_Operand(index))
			bind_part(e, item, part, element)
		}
	case .LBrace:
		value := emit_expr(e, data.value)
		structure, ok := tget(e, type).(ir.Struct)
		if !ok {
			fail(e, id, "cannot destructure this value")
			return
		}
		for item in items {
			part := e.ast.nodes[item].data.(Binding) or_continue
			for field, index in structure.fields {
				if ir.name_get(e.mod, field.name) != part.name { continue }
				member := emit_value(e, .EXTRACT, field.type, value, ir.Literal_Operand(index))
				bind_part(e, item, member, field.type)
			}
		}
	case:
		fail(e, id, "this pattern is not supported")
	}
}

@(private = "file")
bind_part :: proc(e: ^Emitter, item: Node_Id, value: ir.Operand, type: ir.Type_Id) {
	part, ok := e.ast.nodes[item].data.(Binding)
	if !ok || part.name == "_" || part.name == "" { return }
	if part.name in e.memory && !is_ref(e, type) {
		slot := emit_alloca(e, type)
		emit(e, .STORE, 0, {slot, value})
		declare(e, {name = part.name, kind = .Memory, type = type, operand = slot})
		return
	}
	declare(e, {name = part.name, kind = .Value, type = type, operand = value})
}

// ---- assignment ----

@(private = "file")
emit_assign :: proc(e: ^Emitter, id: Node_Id, data: Assign) {
	target_type := type_at(e, data.target)
	value: ir.Operand
	if data.op == .Assign {
		value = emit_expr_as(e, data.value, target_type)
	} else {
		current := emit_expr(e, data.target)
		right := emit_expr(e, data.value)
		value = apply_binary(e, data.op, current, target_type, right, type_at(e, data.value), target_type)
	}
	store_to(e, id, data.target, value)
}

@(private = "file")
store_to :: proc(e: ^Emitter, id: Node_Id, target: Node_Id, value: ir.Operand) {
	locate(e, id)
	if access, ok := e.ast.nodes[target].data.(Field_Expr); ok {
		base_type := type_at(e, access.base)
		if ref, is_pointer := tget(e, base_type).(ir.Ref); is_pointer { base_type = ref.target }
		if vector, is_vector := tget(e, base_type).(ir.Vector); is_vector {
			indices, count, valid := swizzle_indices(access.name)
			if !valid {
				fail(e, id, "cannot assign to this swizzle")
				return
			}
			pointer := emit_pointer(e, access.base)
			space, mode := pointer_space(e, pointer)
			for lane in 0 ..< count {
				slot := emit_value(e, .ACCESS, ref_type(e, vector.element, space, mode), pointer, ir.Literal_Operand(indices[lane]))
				part := value
				if count > 1 { part = emit_value(e, .EXTRACT, vector.element, value, ir.Literal_Operand(lane)) }
				emit(e, .STORE, 0, {slot, part})
			}
			return
		}
	}
	if !is_place(e, target) {
		fail(e, target, "cannot assign to this expression")
		return
	}
	emit(e, .STORE, 0, {emit_pointer(e, target), value})
}

@(private = "file")
pointer_space :: proc(e: ^Emitter, pointer: ir.Operand) -> (ir.Address_Space, ir.Access_Mode) {
	if ref, ok := tget(e, operand_type(e, pointer)).(ir.Ref); ok { return ref.space, ref.access }
	return .Thread, .Read_Write
}

// ---- control flow ----

@(private = "file")
emit_branch_arm :: proc(e: ^Emitter, arm: Node_Id, merge: ir.Block_Id) -> (open: bool) {
	emit_block(e, arm)
	if e.dead || e.failed { return false }
	// A plain branch: the code after a loop in the arm may be reached through
	// the break of the loop, which a yield from there would not name.
	branch(e, merge)
	return true
}

@(private = "file")
explicit_control_scope :: proc(scope: Scope) -> ir.Uniformity {
	switch scope {
	case .Thread: return .Thread
	case .Simdgroup: return .Subgroup
	case .Workgroup: return .Workgroup
	case .None: return .Const
	}
	return .Const
}

@(private = "file")
emit_if :: proc(e: ^Emitter, id: Node_Id, data: If) {
	push_scope(e)
	defer pop_scope(e)
	if data.init != NIL { emit_stmt(e, data.init) }
	condition := emit_expr_as(e, data.cond, e.c.b32_type)
	locate(e, id)
	then_block, merge := new_block(e), new_block(e)
	else_block := merge
	if data.else_ != NIL { else_block = new_block(e) }
	if ir.builder_if(&e.b, condition, {then_block, nil}, {else_block, nil}, merge, scope_uniformity(data.scope, .Thread)) == 0 {
		e.failed = true
	}
	saved_scope := e.control_scope
	e.control_scope = max(e.control_scope, explicit_control_scope(data.scope))
	position(e, then_block)
	then_open := emit_branch_arm(e, data.then, merge)
	else_open := true
	if data.else_ != NIL {
		position(e, else_block)
		else_open = emit_branch_arm(e, data.else_, merge)
	}
	e.control_scope = saved_scope
	position(e, merge)
	if !then_open && !else_open { close_unreachable(e) }
}

@(private = "file")
emit_const_if :: proc(e: ^Emitter, id: Node_Id, data: Const_If) {
	if known, is_known := const_known_bool(e, data.cond); is_known {
		arm := data.then if known else data.else_
		emit_block(e, arm)
		return
	}
	condition := emit_expr_as(e, data.cond, e.c.b32_type)
	locate(e, id)
	then_block, merge := new_block(e), new_block(e)
	else_block := merge
	if data.else_ != NIL { else_block = new_block(e) }
	if ir.builder_const_if(&e.b, condition, {then_block, nil}, {else_block, nil}, merge) == 0 { e.failed = true }
	position(e, then_block)
	then_open := emit_branch_arm(e, data.then, merge)
	else_open := true
	if data.else_ != NIL {
		position(e, else_block)
		else_open = emit_branch_arm(e, data.else_, merge)
	}
	position(e, merge)
	if !then_open && !else_open { close_unreachable(e) }
}

@(private = "file")
emit_for :: proc(e: ^Emitter, id: Node_Id, data: For) {
	push_scope(e)
	defer pop_scope(e)
	if data.init != NIL { emit_stmt(e, data.init) }
	saved_scope := e.control_scope
	e.control_scope = max(e.control_scope, explicit_control_scope(data.scope))
	emit_loop(e, id, data.cond, data.step, data.body, scope_uniformity(data.scope, .Thread))
	e.control_scope = saved_scope
}

// emit_loop builds the header, the exit test, the body and the continue block
// of a loop.
@(private = "file")
emit_loop :: proc(e: ^Emitter, id: Node_Id, cond, step, body: Node_Id, scope: ir.Uniformity) {
	locate(e, id)
	header, head, continue_block, merge := new_block(e), new_block(e), new_block(e), new_block(e)
	branch(e, header)
	position(e, header)
	terminate(e, .LOOP, edges = {{target = head}}, region = {.Loop, merge, continue_block, scope, e.r.loop_flags[id]})
	append(&e.loops, Loop_Target{merge, continue_block, 0})
	position(e, head)
	work := head
	if cond != NIL {
		test := emit_expr_as(e, cond, e.c.b32_type)
		work = new_block(e)
		leave := new_block(e)
		if ir.builder_if(&e.b, test, {work, nil}, {leave, nil}, work, scope) == 0 { e.failed = true }
		position(e, leave)
		terminate(e, .BREAK, edges = {{target = merge}})
		e.loops[len(e.loops) - 1].exits += 1
		position(e, work)
	}
	emit_block(e, body)
	if !e.dead && !e.failed { terminate(e, .CONTINUE, edges = {{target = continue_block}}) }
	position(e, continue_block)
	if step != NIL { emit_stmt(e, step) }
	if !e.dead { branch(e, header) }
	exits := pop(&e.loops).exits
	position(e, merge)
	if exits == 0 { close_unreachable(e) }
}

@(private = "file")
emit_for_in :: proc(e: ^Emitter, id: Node_Id, data: For_In) {
	iter, ok := e.ast.nodes[data.iterable].data.(Range)
	binding, named := e.ast.nodes[data.binding].data.(Binding)
	if !ok || !named || iter.hi == NIL {
		fail(e, id, "only a bounded range can be looped over")
		return
	}
	push_scope(e)
	defer pop_scope(e)
	type := type_at(e, iter.lo)
	slot := emit_alloca(e, type)
	emit(e, .STORE, 0, {slot, emit_expr_as(e, iter.lo, type)})
	limit := emit_expr_as(e, iter.hi, type)
	inclusive := iter.op == .IRange
	compare_op := ir.Op.ILEQ if inclusive else .ILT
	if shape_of(e, type).class == .Uint { compare_op = .ULEQ if inclusive else .ULT }
	// The test is emitted by hand, since it has no source node.
	locate(e, id)
	header, head, continue_block, merge := new_block(e), new_block(e), new_block(e), new_block(e)
	branch(e, header)
	position(e, header)
	scope := scope_uniformity(data.scope, .Thread)
	saved_scope := e.control_scope
	e.control_scope = max(e.control_scope, explicit_control_scope(data.scope))
	terminate(e, .LOOP, edges = {{target = head}}, region = {.Loop, merge, continue_block, scope, e.r.loop_flags[id]})
	append(&e.loops, Loop_Target{merge, continue_block, 0})
	position(e, head)
	current := emit_value(e, .LOAD, type, slot)
	test := emit_value(e, compare_op, e.c.b32_type, type, current, limit)
	work, leave := new_block(e), new_block(e)
	if ir.builder_if(&e.b, test, {work, nil}, {leave, nil}, work, scope) == 0 { e.failed = true }
	position(e, leave)
	terminate(e, .BREAK, edges = {{target = merge}})
	e.loops[len(e.loops) - 1].exits += 1
	position(e, work)
	push_scope(e)
	declare(e, {name = binding.name, kind = .Value, type = type, operand = emit_value(e, .LOAD, type, slot)})
	emit_block(e, data.body)
	pop_scope(e)
	if !e.dead && !e.failed { terminate(e, .CONTINUE, edges = {{target = continue_block}}) }
	position(e, continue_block)
	one := const_value(e, const_int(1), type)
	next := emit_value(e, .IADD, type, emit_value(e, .LOAD, type, slot), one)
	emit(e, .STORE, 0, {slot, next})
	branch(e, header)
	exits := pop(&e.loops).exits
	e.control_scope = saved_scope
	position(e, merge)
	if exits == 0 { close_unreachable(e) }
}

// emit_const_for builds a `const for` as a counted region. The bounds are the
// initial value, the limit of the test and the step.
@(private = "file")
emit_const_for :: proc(e: ^Emitter, id: Node_Id, data: Const_For) {
	push_scope(e)
	defer pop_scope(e)
	init, init_ok := e.ast.nodes[data.init].data.(Let)
	binding, named := e.ast.nodes[init.binding].data.(Binding)
	test, test_ok := e.ast.nodes[data.cond].data.(Binary)
	step, step_ok := e.ast.nodes[data.step].data.(Assign)
	if !init_ok || !named || !test_ok || !step_ok {
		fail(e, id, "this 'const for' is not a counted loop")
		return
	}
	type := let_type(e, data.init, init)
	lower := emit_expr_as(e, init.value, type)
	upper := emit_expr_as(e, test.rhs, type)
	if lhs_ident, lhs_ok := e.ast.nodes[test.lhs].data.(Ident); lhs_ok && lhs_ident.name == binding.name {
		// Direct comparison against loop counter.
	} else if lhs_bin, bin_ok := e.ast.nodes[test.lhs].data.(Binary); bin_ok && (lhs_bin.op == .Add || lhs_bin.op == .Sub) {
		inner_ident, inner_ok := e.ast.nodes[lhs_bin.lhs].data.(Ident)
		if !inner_ok || inner_ident.name != binding.name {
			fail(e, data.cond, "the test of a 'const for' must compare the loop counter '%s'", binding.name)
			return
		}
		offset := emit_expr_as(e, lhs_bin.rhs, type)
		upper_lane, u_ok := const_lane(e, upper)
		offset_lane, o_ok := const_lane(e, offset)
		if u_ok && o_ok {
			shape := shape_of(e, type)
			val := wrap_int(shape_of_scalar(shape.scalar), i128(upper_lane) - i128(offset_lane) if lhs_bin.op == .Add else i128(upper_lane) + i128(offset_lane))
			upper = const_value(e, const_int(val), type)
		} else {
			upper = emit_value(e, .ISUB if lhs_bin.op == .Add else .IADD, type, upper, offset)
		}
	} else {
		fail(e, data.cond, "the test of a 'const for' must compare the loop counter '%s'", binding.name)
		return
	}
	step_ident, step_target_ok := e.ast.nodes[step.target].data.(Ident)
	if !step_target_ok || step_ident.name != binding.name {
		fail(e, data.step, "the step of a 'const for' must update the loop counter '%s'", binding.name)
		return
	}
	increment := emit_expr_as(e, step.value, type)
	loop_flags: ir.Loop_Flags
	if step.op == .Sub {
		loop_flags += {.Descending}
	} else if step.op != .Add {
		fail(e, data.step, "the step of a 'const for' adds or subtracts")
		return
	}
	#partial switch test.op {
	case .Leq, .Geq: loop_flags += {.Inclusive}
	case .Lt, .Gt:
	case:
		fail(e, data.cond, "the test of a 'const for' compares the counter")
		return
	}
	locate(e, id)
	header, body, continue_block, merge := new_block(e), new_block(e), new_block(e), new_block(e)
	branch(e, header)
	position(e, header)
	if ir.builder_const_for(&e.b, lower, upper, increment, {body, {lower}}, merge, continue_block, nil, loop_flags) == 0 { e.failed = true }
	e.dead = true
	append(&e.loops, Loop_Target{merge, continue_block, 1})
	position(e, body)
	counter := ir.builder_param(&e.b, type, .Const)
	declare(e, {name = binding.name, kind = .Value, type = type, operand = counter})
	emit_block(e, data.body)
	if !e.dead && !e.failed { terminate(e, .CONTINUE, edges = {{target = continue_block}}) }
	position(e, continue_block)
	terminate(e, .LATCH_CONST, {counter, increment}, {{target = header}})
	pop(&e.loops)
	position(e, merge)
}

// ---- expressions ----

// emit_expr_as emits an expression and gives an untyped literal the type that
// the context chose.
@(private = "file")
emit_expr_as :: proc(e: ^Emitter, id: Node_Id, want: ir.Type_Id) -> ir.Operand {
	if want == 0 || type_at(e, id) == want { return emit_expr(e, id) }
	if _, folded := e.r.consts[id]; !folded {
		#partial switch data in e.ast.nodes[id].data {
		case Literal: return emit_literal(e, id, data, want)
		case Unary:
			if literal, ok := e.ast.nodes[data.operand].data.(Literal); ok && data.op == .Sub {
				return emit_literal(e, id, literal, want, true)
			}
		}
	}
	return emit_expr(e, id)
}

@(private = "file")
emit_literal :: proc(e: ^Emitter, id: Node_Id, data: Literal, type: ir.Type_Id, negate := false) -> ir.Operand {
	value: Const_Val
	#partial switch data.kind {
	case .Int:
		number, _ := parse_int_literal(data.text)
		if negate { number = -number }
		value = const_int(number)
		if shape_of(e, type).class == .Float { value = const_float(f64(number)) }
	case .Float:
		number, _ := parse_float_literal(data.text)
		if negate { number = -number }
		value = const_float(number)
	case .True: value = const_bool(true)
	case .False: value = const_bool(false)
	case:
		fail(e, id, "strings are not supported")
		return nil
	}
	if shape := shape_of(e, type); shape.class == .Float && value.kind == .Float {
		value.f = round_float(shape.scalar, value.f)
	}
	return const_value(e, value, type)
}

@(private = "file")
emit_expr :: proc(e: ^Emitter, id: Node_Id) -> ir.Operand {
	if e.failed || e.dead { return nil }
	if folded, ok := e.r.consts[id]; ok { return folded }
	locate(e, id)
	switch data in e.ast.nodes[id].data {
	case Literal: return emit_literal(e, id, data, type_at(e, id))
	case Selector: return emit_selector(e, id, data)
	case Ident: return emit_ident(e, id, data)
	case Unary: return emit_unary(e, id, data)
	case Ref:
		if is_place(e, data.operand) { return emit_pointer(e, data.operand) }
		return emit_expr(e, data.operand)
	case Deref: return emit_value(e, .LOAD, type_at(e, id), emit_expr(e, data.operand))
	case Binary: return emit_binary(e, id, data)
	case Conditional: return emit_conditional(e, id, data)
	case Cast: return emit_cast(e, id, data)
	case Call:
		value, _ := emit_call(e, id, data)
		return value
	case Index: return emit_access(e, id)
	case Field_Expr: return emit_access(e, id)
	case Compound: return emit_compound(e, id, data)
	case Poison, Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias,
	     Const, Attributed, Attr, Binding, Pattern, Bit_Field, Let, Block, If, For, For_In, Const_If, Const_For, Return, Jump,
	     Assign, Expr_Stmt, Range, Spread, Key_Value, Instance, Placeholder, Pack, Type_Name, Type_Bracket, Type_Tuple,
	     Type_Ref, Type_Function, Type_Space:
		fail(e, id, "this expression cannot be emitted")
	}
	return nil
}

@(private = "file")
emit_selector :: proc(e: ^Emitter, id: Node_Id, data: Selector) -> ir.Operand {
	type := type_at(e, id)
	if enumeration, ok := tget(e, type).(ir.Enum); ok {
		for member in enumeration.members {
			if ir.name_get(e.mod, member.name) == data.name { return const_value(e, const_int(i128(member.value)), type) }
		}
	}
	fail(e, id, "unknown enumerator '.%s'", data.name)
	return nil
}

@(private = "file")
emit_ident :: proc(e: ^Emitter, id: Node_Id, data: Ident) -> ir.Operand {
	var, found := find_var(e, data.name)
	if !found {
		fail(e, id, "'%s' is not available here", data.name)
		return nil
	}
	#partial switch var.kind {
	case .Value:
		return var.operand
	case .Memory: return emit_value(e, .LOAD, var.type, var.operand)
	}
	fail(e, id, "'%s' is not a value", data.name)
	return nil
}

// ---- places ----

// is_place reports whether an expression names memory that has an address.
@(private = "file")
is_place :: proc(e: ^Emitter, id: Node_Id) -> bool {
	#partial switch data in e.ast.nodes[id].data {
	case Ident:
		var, found := find_var(e, data.name)
		return found && (var.kind == .Memory || (var.kind == .Value && is_ref(e, var.type)))
	case Deref: return true
	case Field_Expr:
		if ident, ok := e.ast.nodes[data.base].data.(Ident); ok {
			if var, found := find_var(e, ident.name); found && var.kind == .Bindings { return true }
		}
		if _, context_read := context_kind(e, data.base, data.name); context_read { return false }
		return is_place(e, data.base) || is_ref(e, type_at(e, data.base))
	case Index: return is_place(e, data.base) || is_ref(e, type_at(e, data.base))
	}
	return false
}

// emit_pointer returns the address of a place.
@(private = "file")
emit_pointer :: proc(e: ^Emitter, id: Node_Id) -> ir.Operand {
	locate(e, id)
	switch data in e.ast.nodes[id].data {
	case Ident:
		var, _ := find_var(e, data.name)
		return var.operand
	case Deref: return emit_expr(e, data.operand)
	case Field_Expr: return emit_field_pointer(e, id, data)
	case Index: return emit_index_pointer(e, id, data)
	case Poison, Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias,
	     Const, Attributed, Attr, Binding, Pattern, Bit_Field, Let, Block, If, For, For_In, Const_If, Const_For, Return, Jump,
	     Assign, Expr_Stmt, Literal, Selector, Unary, Ref, Binary, Range, Conditional, Cast, Spread, Key_Value, Call,
	     Instance, Placeholder, Compound, Pack, Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
	}
	fail(e, id, "this expression has no address")
	return nil
}

@(private = "file")
base_pointer :: proc(e: ^Emitter, base: Node_Id) -> ir.Operand {
	if is_place(e, base) { return emit_pointer(e, base) }
	return emit_expr(e, base)
}

@(private = "file")
emit_field_pointer :: proc(e: ^Emitter, id: Node_Id, data: Field_Expr) -> ir.Operand {
	if ident, ok := e.ast.nodes[data.base].data.(Ident); ok {
		if var, found := find_var(e, ident.name); found && var.kind == .Bindings {
			for field in var.fields {
				if field.name != data.name || field.global == 0 { continue }
				global, _ := ir.global_get(e.mod, field.global)
				space := ir.Address_Space.Storage
				#partial switch _ in global.binding {
				case ir.Constant_Binding: space = .Constant
				case ir.Immediate_Binding: space = .Immediate
				}
				return emit_value(e, .GLOBAL, ref_type(e, global.type, space, global.access), field.global)
			}
			fail(e, id, "unknown binding '%s'", data.name)
			return nil
		}
	}
	pointer := base_pointer(e, data.base)
	space, mode := pointer_space(e, pointer)
	target := ir.Type_Id(0)
	if ref, ok := tget(e, operand_type(e, pointer)).(ir.Ref); ok { target = ref.target }
	#partial switch shape in tget(e, target) {
	case ir.Struct:
		for field, index in shape.fields {
			if ir.name_get(e.mod, field.name) != data.name { continue }
			return emit_value(e, .ACCESS, ref_type(e, field.type, space, mode), pointer, ir.Literal_Operand(index))
		}
	case ir.Vector:
		if indices, count, ok := swizzle_indices(data.name); ok && count == 1 {
			return emit_value(e, .ACCESS, ref_type(e, shape.element, space, mode), pointer, ir.Literal_Operand(indices[0]))
		}
	}
	fail(e, id, "'%s' is not a field of this place", data.name)
	return nil
}

@(private = "file")
emit_index_pointer :: proc(e: ^Emitter, id: Node_Id, data: Index) -> ir.Operand {
	pointer := base_pointer(e, data.base)
	space, mode := pointer_space(e, pointer)
	indices := ast_list(e.ast, data.indices)
	index := emit_expr_as(e, indices[0], e.c.u32_type)
	if value, ok := const_lane(e, index); ok { index = ir.Literal_Operand(value) }
	return emit_value(e, .ACCESS, ref_type(e, type_at(e, id), space, mode), pointer, index)
}

// context_kind finds the context a field of a `with` parameter reads.
@(private = "file")
context_kind :: proc(e: ^Emitter, base: Node_Id, name: string) -> (kind: ir.Context_Kind, ok: bool) {
	structure := context_struct(e, base) or_return
	for field in structure.fields {
		if ir.name_get(e.mod, field.name) != name { continue }
		return field.context_kind.?
	}
	return
}

@(private = "file")
context_struct :: proc(e: ^Emitter, id: Node_Id) -> (structure: ir.Struct, ok: bool) {
	#partial switch data in e.ast.nodes[id].data {
	case Ident:
		var, found := find_var(e, data.name)
		if !found || var.kind != .Context { return }
		return tget(e, var.type).(ir.Struct)
	case Field_Expr:
		_ = context_struct(e, data.base) or_return
		return tget(e, type_at(e, id)).(ir.Struct)
	}
	return
}

// emit_access reads a field or an element.
@(private = "file")
emit_access :: proc(e: ^Emitter, id: Node_Id) -> ir.Operand {
	type := type_at(e, id)
	if access, ok := e.ast.nodes[id].data.(Field_Expr); ok {
		if kind, is_context := context_kind(e, access.base, access.name); is_context {
			return emit_value(e, .INPUT, type, kind)
		}
		if is_place(e, id) {
			base_type := type_at(e, access.base)
			if ref, is_pointer := tget(e, base_type).(ir.Ref); is_pointer { base_type = ref.target }
			if _, is_vector := tget(e, base_type).(ir.Vector); is_vector {
				if _, _, single := single_lane(access.name); !single { return emit_swizzle(e, id, access) }
			}
			return emit_value(e, .LOAD, type, emit_pointer(e, id))
		}
		return emit_field_value(e, id, access)
	}
	data := e.ast.nodes[id].data.(Index)
	if is_place(e, id) { return emit_value(e, .LOAD, type, emit_pointer(e, id)) }
	base := emit_expr(e, data.base)
	index := emit_expr_as(e, ast_list(e.ast, data.indices)[0], e.c.u32_type)
	if value, ok := const_lane(e, index); ok { return emit_value(e, .EXTRACT, type, base, ir.Literal_Operand(value)) }
	slot := emit_alloca(e, type_at(e, data.base))
	emit(e, .STORE, 0, {slot, base})
	space, mode := pointer_space(e, slot)
	element := emit_value(e, .ACCESS, ref_type(e, type, space, mode), slot, index)
	return emit_value(e, .LOAD, type, element)
}

@(private = "file")
single_lane :: proc(name: string) -> (lane: u8, count: int, ok: bool) {
	indices, total, valid := swizzle_indices(name)
	return indices[0], total, valid && total == 1
}

@(private = "file")
emit_swizzle :: proc(e: ^Emitter, id: Node_Id, data: Field_Expr) -> ir.Operand {
	type := type_at(e, id)
	indices, count, _ := swizzle_indices(data.name)
	base := emit_expr(e, data.base)
	if is_ref(e, operand_type(e, base)) { base = emit_value(e, .LOAD, peel_ref(&e.c, operand_type(e, base)), base) }
	if count == 1 { return emit_value(e, .EXTRACT, type, base, ir.Literal_Operand(indices[0])) }
	mask: u64
	for lane in 0 ..< count { mask |= u64(indices[lane]) << (2 * uint(lane)) }
	return emit_value(e, .SHUFFLE, type, base, ir.Literal_Operand(mask))
}

@(private = "file")
emit_field_value :: proc(e: ^Emitter, id: Node_Id, data: Field_Expr) -> ir.Operand {
	base_type := type_at(e, data.base)
	if ref, ok := tget(e, base_type).(ir.Ref); ok { base_type = ref.target }
	#partial switch shape in tget(e, base_type) {
	case ir.Vector: return emit_swizzle(e, id, data)
	case ir.Struct:
		base := emit_expr(e, data.base)
		for field, index in shape.fields {
			if ir.name_get(e.mod, field.name) == data.name {
				return emit_value(e, .EXTRACT, field.type, base, ir.Literal_Operand(index))
			}
		}
	}
	fail(e, id, "'%s' is not a field", data.name)
	return nil
}

// ---- operators ----

@(private = "file")
emit_unary :: proc(e: ^Emitter, id: Node_Id, data: Unary) -> ir.Operand {
	type := type_at(e, id)
	if literal, ok := e.ast.nodes[data.operand].data.(Literal); ok && data.op == .Sub {
		return emit_literal(e, id, literal, type, true)
	}
	value := emit_expr(e, data.operand)
	shape := shape_of(e, type)
	#partial switch data.op {
	case .Sub: return emit_value(e, .FNEG if shape.class == .Float else .INEG, type, value)
	case .LNot: return emit_value(e, .LNOT, type, value)
	case .BNot: return emit_value(e, .BNOT, type, value)
	case .Any: return emit_value(e, .ANY, type, value)
	case .All: return emit_value(e, .ALL, type, value)
	}
	fail(e, id, "unknown unary operator")
	return nil
}

@(private = "file")
emit_binary :: proc(e: ^Emitter, id: Node_Id, data: Binary) -> ir.Operand {
	left := emit_expr(e, data.lhs)
	right := emit_expr(e, data.rhs)
	return apply_binary(e, data.op, left, type_at(e, data.lhs), right, type_at(e, data.rhs), type_at(e, id))
}

// splat fills the lanes of a vector with one scalar.
@(private = "file")
splat :: proc(e: ^Emitter, value: ir.Operand, type: ir.Type_Id) -> ir.Operand {
	vector, ok := tget(e, type).(ir.Vector)
	if !ok { return value }
	lanes := make([]ir.Operand, vector.lanes, context.temp_allocator)
	for &lane in lanes { lane = value }
	id := emit(e, .CONSTRUCT, type, lanes)
	if inst := ir.inst_get(e.fn, id); inst != nil { return inst.result }
	return nil
}

@(private = "file")
is_scalar :: proc(e: ^Emitter, type: ir.Type_Id) -> bool {
	shape := shape_of(e, type)
	return shape.ok && shape.lanes == 0
}

// apply_binary emits one arithmetic, comparison or logic operation.
@(private = "file")
apply_binary :: proc(e: ^Emitter, op: Token_Kind, left: ir.Operand, left_type: ir.Type_Id, right: ir.Operand,
                     right_type: ir.Type_Id, result: ir.Type_Id) -> ir.Operand {
	left, right := left, right
	named := left_type
	if is_scalar(e, left_type) && !is_scalar(e, right_type) { named = right_type }
	shape := shape_of(e, named)
	if op == .LAnd || op == .LOr {
		if left_type != result { left = convert(e, left, left_type, result) }
		if right_type != result { right = convert(e, right, right_type, result) }
		return emit_value(e, .LAND if op == .LAnd else .LOR, result, left, right)
	}
	compare := token_has(op, .Compare)
	if compare {
		ir_op: ir.Op
		float, boolean, signed := shape.class == .Float, shape.class == .Bool, shape.class == .Sint
		#partial switch op {
		case .Eq: ir_op = .FEQ if float else (.BEQ if boolean else .IEQ)
		case .Ne: ir_op = .FNE if float else (.BNE if boolean else .INE)
		case .Lt: ir_op = .FLT if float else (.ILT if signed else .ULT)
		case .Leq: ir_op = .FLEQ if float else (.ILEQ if signed else .ULEQ)
		case .Gt: ir_op = .FGT if float else (.IGT if signed else .UGT)
		case .Geq: ir_op = .FGEQ if float else (.IGEQ if signed else .UGEQ)
		}
		return emit_value(e, ir_op, result, named, left, right)
	}
	if shape.is_matrix || shape_of(e, left_type).is_matrix || shape_of(e, right_type).is_matrix {
		both_aggregate := !is_scalar(e, left_type) && !is_scalar(e, right_type)
		if op == .Mul && both_aggregate { return emit_value(e, .MFMUL, result, left, right) }
	}
	if left_type != result && is_scalar(e, left_type) { left = splat(e, left, result) }
	if right_type != left_type && is_scalar(e, left_type) == is_scalar(e, right_type) && right_type != result {
		right = convert(e, right, right_type, left_type)
	}
	class := shape_of(e, result).class
	ir_op: ir.Op
	float := class == .Float
	#partial switch op {
	case .Add: ir_op = .FADD if float else .IADD
	case .Sub: ir_op = .FSUB if float else .ISUB
	case .Mul: ir_op = .FMUL if float else .IMUL
	case .Div: ir_op = .FDIV if float else (.UDIV if class == .Uint else .IDIV)
	case .Mod: ir_op = .FREM if float else (.UREM if class == .Uint else .IREM)
	case .BAnd: ir_op = .LAND if class == .Bool else .BAND
	case .BOr: ir_op = .LOR if class == .Bool else .BOR
	case .BXor: ir_op = .BNE if class == .Bool else .BXOR
	case .LShift: ir_op = .ISHL
	case .RShift: ir_op = .USHR if class == .Uint else .ISHR
	case:
		e.failed = true
		return nil
	}
	if ir_op == .BNE {
		return emit_value(e, .BNE, result, result, left, right)
	}
	return emit_value(e, ir_op, result, left, right)
}

// convert changes the type of a value, going through a comparison or a select
// where one side is a boolean.
@(private = "file")
convert :: proc(e: ^Emitter, value: ir.Operand, from, to: ir.Type_Id) -> ir.Operand {
	if from == to || from == 0 || to == 0 { return value }
	source, target := shape_of(e, from), shape_of(e, to)
	if !source.ok || !target.ok { return value }
	if source.class == .Bool && target.class != .Bool {
		one := const_value(e, const_float(1) if target.class == .Float else const_int(1), scalar_of(e, to))
		zero := const_value(e, const_float(0) if target.class == .Float else const_int(0), scalar_of(e, to))
		if target.lanes != 0 {
			one, zero = splat(e, one, to), splat(e, zero, to)
		}
		return emit_value(e, .SELECT, to, value, one, zero)
	}
	if target.class == .Bool && source.class != .Bool {
		zero := const_value(e, const_float(0) if source.class == .Float else const_int(0), scalar_of(e, from))
		if source.lanes != 0 { zero = splat(e, zero, from) }
		return emit_value(e, .FNE if source.class == .Float else .INE, to, from, value, zero)
	}
	return emit_value(e, .CONVERT, to, from, value)
}

// scalar_of returns the scalar type that a scalar or vector type is made of.
@(private = "file")
scalar_of :: proc(e: ^Emitter, type: ir.Type_Id) -> ir.Type_Id {
	return e.c.scalar_types[shape_of(e, type).scalar]
}

@(private = "file")
emit_cast :: proc(e: ^Emitter, id: Node_Id, data: Cast) -> ir.Operand {
	target := type_at(e, id)
	source := type_at(e, data.expr)
	value := emit_expr(e, data.expr)
	return convert(e, value, source, target)
}

@(private = "file")
emit_conditional :: proc(e: ^Emitter, id: Node_Id, data: Conditional) -> ir.Operand {
	type := type_at(e, id)
	mask, vector_condition := tget(e, type_at(e, data.cond)).(ir.Vector)
	if vector_condition {
		result, ok := tget(e, type).(ir.Vector)
		if !ok || mask.lanes != result.lanes {
			fail(e, id, "a vector condition requires a result of the same width")
			return nil
		}
	} else if known, is_known := const_known_bool(e, data.cond); is_known {
		return emit_expr_as(e, data.then if known else data.else_, type)
	}
	condition := emit_expr(e, data.cond)
	if vector_condition || (pure_expr(e, data.then) && pure_expr(e, data.else_)) {
		yes := emit_expr_as(e, data.then, type)
		no := emit_expr_as(e, data.else_, type)
		return emit_value(e, .SELECT, type, condition, yes, no)
	}
	then_block, else_block, merge := new_block(e), new_block(e), new_block(e)
	if ir.builder_if(&e.b, condition, {then_block, nil}, {else_block, nil}, merge) == 0 { e.failed = true }
	position(e, then_block)
	yes := emit_expr_as(e, data.then, type)
	terminate(e, .YIELD, edges = {{merge, {yes}}})
	position(e, else_block)
	no := emit_expr_as(e, data.else_, type)
	terminate(e, .YIELD, edges = {{merge, {no}}})
	position(e, merge)
	return ir.builder_param(&e.b, type)
}

// pure_expr reports whether an expression can run without being asked to, as
// both arms of a select do.
@(private = "file")
pure_expr :: proc(e: ^Emitter, id: Node_Id) -> bool {
	if _, folded := e.r.consts[id]; folded { return true }
	#partial switch data in e.ast.nodes[id].data {
	case Literal, Selector: return true
	case Ident:
		var, found := find_var(e, data.name)
		return found && var.kind != .Bindings
	case Unary: return pure_expr(e, data.operand)
	case Binary:
		#partial switch data.op {
		case .Div, .Mod: return false
		}
		return pure_expr(e, data.lhs) && pure_expr(e, data.rhs)
	case Cast:
		return safe_cast(e, data.expr, id) && pure_expr(e, data.expr)
	case Conditional: return pure_expr(e, data.cond) && pure_expr(e, data.then) && pure_expr(e, data.else_)
	}
	return false
}

// safe_cast reports whether a cast is total (cannot trap or invoke undefined
// behavior when speculated on an inactive branch of a scalar select).
@(private = "file")
safe_cast :: proc(e: ^Emitter, src_node, dst_node: Node_Id) -> bool {
	source, target := shape_of(e, type_at(e, src_node)), shape_of(e, type_at(e, dst_node))
	if !source.ok || !target.ok { return false }
	if source.scalar == target.scalar { return true }
	src_info, dst_info := ir.scalar_info(source.scalar), ir.scalar_info(target.scalar)
	if dst_info.class == .Float {
		return src_info.class == .Sint || src_info.class == .Uint || (src_info.class == .Float && dst_info.bits >= src_info.bits)
	}
	if src_info.class == .Sint && dst_info.class == .Sint { return dst_info.bits >= src_info.bits }
	if src_info.class == .Uint && dst_info.class == .Uint { return dst_info.bits >= src_info.bits }
	if src_info.class == .Uint && dst_info.class == .Sint { return dst_info.bits > src_info.bits }
	return false
}

// ---- literals of several parts ----

@(private = "file")
emit_compound :: proc(e: ^Emitter, id: Node_Id, data: Compound) -> ir.Operand {
	type := type_at(e, id)
	items := ast_list(e.ast, data.items)
	parts := make([dynamic]ir.Operand, context.temp_allocator)
	#partial switch shape in tget(e, type) {
	case ir.Vector:
		lanes := 0
		for item in items {
			part := emit_expr_as(e, item, shape.element)
			append(&parts, part)
			lanes += shape_of(e, type_at(e, item)).lanes if !is_scalar(e, type_at(e, item)) else 1
		}
		if len(items) == 1 && lanes == 1 {
			for _ in 1 ..< int(shape.lanes) { append(&parts, parts[0]) }
		}
	case ir.Matrix:
		column := ir.type_intern(&e.mod.types, ir.Vector{shape.element, shape.rows})
		for item in items { append(&parts, emit_expr_as(e, item, column)) }
	case ir.Array:
		for item in items { append(&parts, emit_expr_as(e, item, shape.element)) }
	case ir.Struct:
		slots := make([]ir.Operand, len(shape.fields), context.temp_allocator)
		next := 0
		for item in items {
			node, field_index := item, -1
			if pair, is_pair := e.ast.nodes[item].data.(Key_Value); is_pair {
				selector := e.ast.nodes[pair.key].data.(Selector) or_continue
				for field, index in shape.fields {
					if ir.name_get(e.mod, field.name) == selector.name { field_index = index }
				}
				node = pair.value
			} else {
				for next < len(shape.fields) && shape.fields[next].context_kind != nil { next += 1 }
				field_index = next
				next += 1
			}
			if field_index < 0 || field_index >= len(shape.fields) {
				fail(e, item, "this value does not belong to a field")
				return nil
			}
			slots[field_index] = emit_expr_as(e, node, shape.fields[field_index].type)
		}
		for slot, index in slots {
			if slot == nil { slots[index] = emit_value(e, .UNDEF, shape.fields[index].type) }
			append(&parts, slots[index])
		}
	case:
		fail(e, id, "this literal cannot be built")
		return nil
	}
	return emit_value(e, .CONSTRUCT, type, ..parts[:])
}

// ---- calls ----

@(private = "file")
emit_call :: proc(e: ^Emitter, id: Node_Id, data: Call) -> (value, second: ir.Operand) {
	e.pair = nil
	callee, resolved := e.r.callees[id]
	if !resolved {
		fail(e, id, "this call has no resolved function")
		return
	}
	target := ir.function_get(callee.module, callee.function)
	args := make([dynamic]Node_Id, context.temp_allocator)
	if access, is_method := e.ast.nodes[data.callee].data.(Field_Expr); is_method { append(&args, access.base) }
	for arg in ast_list(e.ast, data.args) { append(&args, arg) }
	if target.definition == .Primitive {
		if op, is_op := target.primitive.?; is_op { return emit_opcode(e, id, op, args[:]) }
		fail(e, id, "the type intrinsic needs a constant argument")
		return
	}
	operands := make([dynamic]ir.Operand, context.temp_allocator)
	signature := ir.type_get(&callee.module.types, target.signature).(ir.Signature)
	for arg, index in args {
		if ident, is_ident := e.ast.nodes[arg].data.(Ident); is_ident {
			if var, found := find_var(e, ident.name); found && var.kind == .Bindings {
				continue
			}
		}
		want := type_at(e, arg)
		if index < len(signature.params) {
			param := xlate_type(&e.c, callee.module, signature.params[index])
			if _, scalar := tget(e, param).(ir.Scalar); scalar { want = param }
		}
		operand := emit_expr_as(e, arg, want)
		if actual := operand_type(e, operand); actual != want && is_scalar(e, actual) && is_scalar(e, want) {
			operand = convert(e, operand, actual, want)
		}
		append(&operands, operand)
	}
	locate(e, id)
	for context_param in signature.contexts {
		kind := context_param.kind
		if value, passed := e.contexts[kind]; passed {
			append(&operands, value)
		} else {
			append(&operands, emit_value(e, .INPUT, context_type(e, kind), kind))
		}
	}
	function := callee.function
	if callee.module != e.mod { function = import_function(e, callee, target) }
	type := type_at(e, id)
	if _, void := tget(e, type).(ir.Void); void { type = 0 }
	if len(signature.generics) != 0 || signature.compile_time {
		arguments := slice.clone(callee.generic_args, context.temp_allocator)
		local_signature := tget(e, ir.function_get(e.mod, function).signature).(ir.Signature)
		for param, index in local_signature.params {
			forward_generic_values(e, param, operand_type(e, operands[index]), local_signature.generics, arguments)
		}
		id := ir.builder_template_call(&e.b, function, type, operands[:], arguments)
		if id == 0 { e.failed = true }
		if inst := ir.inst_get(e.fn, id); inst != nil { return inst.result, nil }
		return
	}
	full := make([dynamic]ir.Operand, context.temp_allocator)
	append(&full, function)
	append(&full, ..operands[:])
	call := emit(e, .CALL, type, full[:])
	if inst := ir.inst_get(e.fn, call); inst != nil { return inst.result, nil }
	return
}

@(private = "file")
forward_generic_values :: proc(e: ^Emitter, pattern, actual: ir.Type_Id, generics: []ir.Type_Id, arguments: []ir.Generic_Arg) {
	#partial switch expected in tget(e, pattern) {
	case ir.Ref:
		if ref, ok := tget(e, actual).(ir.Ref); ok {
			forward_generic_values(e, expected.target, ref.target, generics, arguments)
		}
	case ir.Array:
		if array, ok := tget(e, actual).(ir.Array); ok {
			param, dependent := expected.count.(ir.Type_Id)
			if value, forwarded := array.count.(ir.Type_Id); dependent && forwarded {
				for generic, index in generics {
					if generic == param && (arguments[index] == nil || arguments[index] == ir.Generic_Arg(ir.Const_Id(0))) {
						arguments[index] = value
					}
				}
			}
			forward_generic_values(e, expected.element, array.element, generics, arguments)
		}
	}
}

@(private = "file")
context_type :: proc(e: ^Emitter, kind: ir.Context_Kind) -> ir.Type_Id {
	name := ir.context_info(kind).type_name
	table := ir.SCALAR_INFO
	for info, scalar in table {
		if info.name == name { return e.c.scalar_types[scalar] }
	}
	scalar, lanes, ok := parse_vector_name(name)
	if !ok { return e.c.poison_type }
	return ir.type_intern(&e.mod.types, ir.Vector{e.c.scalar_types[scalar], lanes})
}

// import_function declares a function of another module and records the import.
@(private = "file")
import_function :: proc(e: ^Emitter, callee: Callee, target: ^ir.Function) -> ir.Func_Id {
	key := Import_Key{callee.module, callee.function}
	if existing, ok := e.imports[key]; ok { return existing }
	other := callee.module
	signature := ir.type_get(&other.types, target.signature).(ir.Signature)
	params := make([]ir.Type_Id, len(signature.params), context.temp_allocator)
	for param, index in signature.params { params[index] = xlate_type(&e.c, other, param) }
	contexts := make([]ir.Context_Param, len(signature.contexts), context.temp_allocator)
	for param, index in signature.contexts { contexts[index] = {param.kind, xlate_type(&e.c, other, param.type)} }
	generics := make([]ir.Type_Id, len(signature.generics), context.temp_allocator)
	for param, index in signature.generics { generics[index] = xlate_type(&e.c, other, param) }
	translated := ir.type_intern(&e.mod.types, ir.Signature{
		params = params, contexts = contexts, result = xlate_type(&e.c, other, signature.result),
		second = xlate_type(&e.c, other, signature.second), const_params = signature.const_params,
		generics = generics, compile_time = signature.compile_time,
	})
	name := ir.name_get(other, target.name)
	module_name := callee.decl.env.name if callee.decl != nil else ""
	alias := strings.concatenate({module_name, "::", name}, context.temp_allocator)
	count := 2
	for {
		if _, taken := e.aliases[alias]; !taken { break }
		alias = strings.concatenate({module_name, "::", name, "#", string_of_int(count)}, context.temp_allocator)
		count += 1
	}
	owned := strings.clone(alias, e.mod.allocator)
	e.aliases[owned] = {}
	id := ir.function_add(e.mod, ir.name_intern(e.mod, owned), translated, .Template)
	declaration := ir.function_get(e.mod, id)
	declaration.definition, declaration.span = .External, e.b.span
	append(&e.mod.imports, ir.Import{other.id, ir.name_intern(e.mod, name), ir.name_intern(e.mod, owned), e.b.span})
	e.imports[key] = id
	return id
}

@(private = "file")
string_of_int :: proc(value: int) -> string {
	digits: [20]u8
	at := len(digits)
	number := value
	for number > 0 || at == len(digits) {
		at -= 1
		digits[at] = u8('0' + number % 10)
		number /= 10
	}
	return strings.clone(string(digits[at:]), context.temp_allocator)
}

@(private = "file")
execution_scope :: proc(value: u64) -> ir.Execution_Scope {
	switch value {
	case 0: return .Device
	case 1: return .Workgroup
	}
	return .Subgroup
}

@(private = "file")
memory_order :: proc(semantics: u64) -> (ir.Memory_Order, bool) {
	switch semantics & 0x1e {
	case 0:    return .Relaxed, true
	case 0x2:  return .Acquire, true
	case 0x4:  return .Release, true
	case 0x8:  return .Acquire_Release, true
	case 0x10: return .Sequential, true
	}
	return .Relaxed, false
}

// emit_opcode emits the instruction a `[[opcode]]` function stands for.
@(private = "file")
emit_opcode :: proc(e: ^Emitter, id: Node_Id, op: ir.Op, args: []Node_Id) -> (value, second: ir.Operand) {
	info := ir.op_info(op)
	values := make([dynamic]ir.Operand, context.temp_allocator)
	for arg in args { append(&values, emit_expr(e, arg)) }
	locate(e, id)
	operands := make([dynamic]ir.Operand, context.temp_allocator)
	literal :: proc(e: ^Emitter, operand: ir.Operand) -> ir.Operand {
		if lane, ok := const_lane(e, operand); ok { return ir.Literal_Operand(lane) }
		return operand
	}
	lane :: proc(e: ^Emitter, operand: ir.Operand) -> u64 {
		value, _ := const_lane(e, operand)
		return value
	}
	#partial switch info.encoding {
	case .TYPED:
		append(&operands, operand_type(e, values[0]))
		append(&operands, ..values[:])
	case .BARRIER:
		exec_scope := execution_scope(lane(e, values[0]))
		if exec_scope == .Workgroup && e.control_scope > .Workgroup {
			fail(e, id, "workgroup barrier cannot execute inside a '%s' branch or loop (requires workgroup-uniform control flow)",
				"thread" if e.control_scope == .Thread else "simdgroup")
			return
		}
		raw_sem := lane(e, values[2])
		order, order_ok := memory_order(raw_sem)
		if !order_ok {
			fail(e, id, "memory semantics must specify at most one ordering bit")
			return
		}
		append(&operands, exec_scope, execution_scope(lane(e, values[1])), order)
		if classes := raw_sem & ir.MEMORY_SEMANTICS_CLASS_MASK; classes != 0 {
			append(&operands, ir.Literal_Operand(classes))
		}
	case .FENCE:
		raw_sem := lane(e, values[1])
		order, order_ok := memory_order(raw_sem)
		if !order_ok {
			fail(e, id, "memory semantics must specify at most one ordering bit")
			return
		}
		append(&operands, execution_scope(lane(e, values[0])), order)
		if classes := raw_sem & ir.MEMORY_SEMANTICS_CLASS_MASK; classes != 0 {
			append(&operands, ir.Literal_Operand(classes))
		}
	case .LOAD, .STORE, .ATOMIC, .CMPXCHG:
		count := len(values)
		order, order_ok := memory_order(lane(e, values[count - 1]))
		if !order_ok {
			fail(e, id, "memory semantics must specify at most one ordering bit")
			return
		}
		append(&operands, ..values[:count - 2])
		append(&operands, execution_scope(lane(e, values[count - 2])), order)
	case .SCAN, .BALLOTCOUNT, .QUADSWAP, .POWER, .SHUFFLE:
		for operand, index in values { append(&operands, operand if index == 0 else literal(e, operand)) }
	case .MASK2, .MASK3, .PICK, .GLOBAL, .INPUT:
		fail(e, id, "the instruction '%s' is not supported", info.name)
		return
	case:
		append(&operands, ..values[:])
	}
	type := type_at(e, id)
	if _, void := tget(e, type).(ir.Void); void { type = 0 }
	inst := emit(e, op, type, operands[:], e.r.second[id])
	if built := ir.inst_get(e.fn, inst); built != nil {
		e.pair = built.secondary_result if built.secondary_result != 0 else nil
		return built.result if built.result != 0 else nil, e.pair
	}
	return
}
