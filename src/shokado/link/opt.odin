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
}

Opt_Flags :: bit_set[Opt_Flag; u16]

OPT_ALL :: Opt_Flags{.Inline, .Global_DCE, .Mem2Reg, .SROA, .Fold, .Algebra, .CSE, .Local_Memory, .DCE}

// Optimizes valid specialized IR in place. Global DCE renumbers functions and
// globals. Use the updated entry point declaration to look up the new entry ID.
optimize :: proc(mod: ^ir.Module, entry: ir.Func_Id, flags: Opt_Flags = OPT_ALL) -> bool {
	if mod == nil { return false }
	root := ir.function_get(mod, entry)
	if root == nil || root.definition != .Body || root.mode != .Specialized { return false }
	if flags == {} { return true }
	if .Inline in flags { opt_inline(mod) }
	if .Global_DCE in flags { opt_global_dce(mod, entry) }
	for function in mod.functions {
		if function.definition != .Body || function.mode != .Specialized { continue }
		arena: mem.Dynamic_Arena
		mem.dynamic_arena_init(&arena, context.allocator, context.allocator)
		defer mem.dynamic_arena_destroy(&arena)
		scratch := mem.dynamic_arena_allocator(&arena)
		cfg := opt_cfg(function, scratch)
		if .Mem2Reg in flags { opt_mem2reg(mod, function, cfg, scratch) }
		if .SROA in flags && opt_sroa(mod, function, scratch) && .Mem2Reg in flags {
			opt_mem2reg(mod, function, cfg, scratch)
		}
		for pass in 0..<2 {
			if pass == 1 && .Local_Memory in flags { opt_local_memory(mod, function, scratch) }
			if .Fold in flags { opt_scalar(mod, function, cfg, scratch, opt_fold) }
			if .Algebra in flags { opt_scalar(mod, function, cfg, scratch, opt_algebra) }
			if .CSE in flags { opt_cse(function, cfg, scratch) }
		}
		if .Fold in flags { opt_fold_selections(mod, function, scratch) }
		if .DCE in flags { opt_dce(function, scratch) }
		ir.function_compact(function, scratch)
	}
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
