package link

import "core:mem"
import "../ir"

Opt_Flag :: enum u8 {
	Inline,
	Global_DCE,
	Mem2Reg,
	SROA,
	Fold,
	Algebra,
	CSE,
	Local_Memory,
	DCE,
	LICM,
	Sink,
	Unroll,
}

Opt_Flags :: bit_set[Opt_Flag; u16]

OPT_ALL :: Opt_Flags{.Inline, .Global_DCE, .Mem2Reg, .SROA, .Fold, .Algebra, .CSE, .Local_Memory, .DCE, .LICM, .Sink, .Unroll}
OPT_POST_LOWER :: OPT_ALL - {.Inline}

// Optimizes valid specialized IR in place. Global DCE renumbers functions and
// globals. Use the updated entry point declaration to look up the new entry ID.
optimize :: proc(mod: ^ir.Module, entry: ir.Func_Id, flags: Opt_Flags = OPT_ALL) -> bool {
	if mod == nil { return false }
	root := ir.function_get(mod, entry)
	if root == nil || root.definition != .Body || root.mode != .Specialized { return false }
	if flags == {} { return true }
	module_arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&module_arena, context.allocator, context.allocator)
	defer mem.dynamic_arena_destroy(&module_arena)
	allocator := mem.dynamic_arena_allocator(&module_arena)
	order, callers := opt_call_order(mod, allocator)
	if len(order) != len(mod.functions) { return false }
	if .Inline in flags { opt_inline(mod, order, callers) }
	sizes := make([][]u64, len(mod.functions)+1, allocator)
	if .Fold in flags && len(mod.entry_points) == 1 && mod.entry_points[0].function == entry {
		lanes := make([]u64, 3, allocator)
		for dimension, index in mod.entry_points[0].workgroup_size {
			size, literal := dimension.(u32)
			if !literal { lanes = nil; break }
			lanes[index] = u64(size)
		}
		sizes[entry] = lanes
		#reverse for id in order {
			for caller in callers[id] {
				if sizes[caller] != nil { sizes[id] = lanes; break }
			}
		}
	}
	dead_args := make([][]bool, len(mod.functions)+1, allocator)
	for id in order {
		function := ir.function_get(mod, id)
		if function.definition != .Body || function.mode != .Specialized { continue }
		arena: mem.Dynamic_Arena
		mem.dynamic_arena_init(&arena, context.allocator, context.allocator)
		defer mem.dynamic_arena_destroy(&arena)
		scratch := mem.dynamic_arena_allocator(&arena)
		if .DCE in flags { opt_prune_calls(function, dead_args) }
		cfg := opt_cfg(function, scratch)
		if .Mem2Reg in flags { opt_mem2reg(mod, function, cfg, scratch) }
		if .SROA in flags && opt_sroa(mod, function, scratch) && .Mem2Reg in flags {
			opt_mem2reg(mod, function, cfg, scratch)
		}
		for pass in 0..<2 {
			if pass == 1 && .Local_Memory in flags { opt_local_memory(mod, function, scratch) }
			if .Fold in flags { opt_scalar(mod, function, cfg, scratch, opt_fold, sizes[id]) }
			if .Algebra in flags { opt_scalar(mod, function, cfg, scratch, opt_algebra) }
			if pass == 1 && .LICM in flags { opt_licm(mod, function, cfg, scratch) }
			if .CSE in flags {
				opt_cse(function, cfg, scratch)
				opt_cse_readonly_loads(mod, function, cfg, scratch)
			}
		}
		if .Fold in flags {
			opt_sccp(mod, function, cfg, scratch)
			opt_fold_selections(mod, function, scratch)
		}
		if .Unroll in flags {
			cfg = opt_cfg(function, scratch)
			if opt_unroll(mod, function, cfg, scratch) {
				cfg = opt_cfg(function, scratch)
				if .Mem2Reg in flags { opt_mem2reg(mod, function, cfg, scratch) }
				if .SROA in flags && opt_sroa(mod, function, scratch) && .Mem2Reg in flags {
					opt_mem2reg(mod, function, cfg, scratch)
				}
				if .Fold in flags {
					opt_scalar(mod, function, cfg, scratch, opt_fold, sizes[id])
					opt_sccp(mod, function, cfg, scratch)
					opt_fold_selections(mod, function, scratch)
					cfg = opt_cfg(function, scratch)
					opt_scalar(mod, function, cfg, scratch, opt_fold, sizes[id])
				}
				if .Algebra in flags { opt_scalar(mod, function, cfg, scratch, opt_algebra) }
				if .CSE in flags {
					opt_cse(function, cfg, scratch)
					opt_cse_readonly_loads(mod, function, cfg, scratch)
				}
			}
		}
		if .DCE in flags {
			cfg = opt_cfg(function, scratch)
			opt_simplify_phis(function, cfg, scratch)
			live := opt_dce(function, scratch)
			if id != entry && len(callers[id]) != 0 {
				dead_args[id] = opt_prune_params(mod, function, live, allocator)
			}
		}
		if .Sink in flags {
			cfg = opt_cfg(function, scratch)
			opt_sink(function, cfg, scratch)
		}
		ir.function_compact(function, scratch)
	}
	if .Global_DCE in flags { opt_global_dce(mod, entry) }
	return true
}

@(private)
Opt_CFG :: struct {
	order: [dynamic]ir.Block_Id,
	index: []int,
	idom: []ir.Block_Id,
	preds: [][dynamic]ir.Block_Id,
}

@(private)
opt_cfg :: proc(function: ^ir.Function, scratch: mem.Allocator) -> Opt_CFG {
	Visit :: struct {block: ir.Block_Id, next: int}
	count := len(function.blocks) + 1
	cfg := Opt_CFG{
		order = make([dynamic]ir.Block_Id, 0, count-1, scratch),
		index = make([]int, count, scratch),
		idom = make([]ir.Block_Id, count, scratch),
		preds = make([][dynamic]ir.Block_Id, count, scratch),
	}
	for block, index in function.blocks {
		for edge in block.edges {
			preds := &cfg.preds[edge.target]
			preds.allocator = scratch
			append(preds, ir.Block_Id(index+1))
		}
	}
	entry := function.entry
	stack := make([dynamic]Visit, scratch)
	append(&stack, Visit{entry, 0})
	cfg.index[entry] = -1
	for len(stack) != 0 {
		visit := &stack[len(stack)-1]
		edges := ir.block_get(function, visit.block).edges
		if visit.next == len(edges) {
			append(&cfg.order, visit.block)
			pop(&stack)
			continue
		}
		target := edges[visit.next].target
		visit.next += 1
		if cfg.index[target] != 0 { continue }
		cfg.index[target] = -1
		append(&stack, Visit{target, 0})
	}
	for left := 0; left < len(cfg.order)/2; left += 1 {
		right := len(cfg.order)-1-left
		cfg.order[left], cfg.order[right] = cfg.order[right], cfg.order[left]
	}
	for block, index in cfg.order { cfg.index[block] = index+1 }
	cfg.idom[entry] = entry
	for changed := true; changed; {
		changed = false
		for block in cfg.order[1:] {
			parent: ir.Block_Id
			for pred in cfg.preds[block] {
				if cfg.idom[pred] == 0 { continue }
				if parent == 0 { parent = pred; continue }
				left, right := parent, pred
				for left != right {
					if cfg.index[left] > cfg.index[right] { left = cfg.idom[left] } else { right = cfg.idom[right] }
				}
				parent = left
			}
			if cfg.idom[block] != parent {
				cfg.idom[block] = parent
				changed = true
			}
		}
	}
	return cfg
}

@(private)
opt_dominates :: proc(cfg: Opt_CFG, left, right: ir.Block_Id) -> bool {
	block := right
	for cfg.index[block] > cfg.index[left] && block != cfg.idom[block] { block = cfg.idom[block] }
	return left == block
}

@(private)
opt_resolve :: proc(replacements: []ir.Operand, input: ir.Operand) -> ir.Operand {
	operand := input
	for {
		value, ok := operand.(ir.Value_Id)
		if !ok || replacements[value] == nil { break }
		operand = replacements[value]
	}
	return operand
}

@(private)
opt_rewrite :: proc(function: ^ir.Function, replacements: []ir.Operand) {
	any := false
	for replacement in replacements { if replacement != nil { any = true; break } }
	if !any { return }
	for &operand in function.operands { operand = opt_resolve(replacements, operand) }
	for &block in function.blocks {
		for &edge in block.edges {
			for &operand in edge.arguments { operand = opt_resolve(replacements, operand) }
		}
	}
}

@(private)
instruction_pure :: proc(inst: ir.Inst) -> bool {
	return !ir.op_is_terminator(inst.op) && ir.op_info(inst.op).effects == {}
}
