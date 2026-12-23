package link

import "core:mem"
import "../ir"

@(private)
opt_speculatable :: proc(mod: ^ir.Module, inst: ir.Inst, args: []ir.Operand) -> bool {
	if inst.result == 0 || inst.secondary_result != 0 || !instruction_pure(inst) { return false }
	#partial switch inst.op {
	case .IADD, .ISUB, .IMUL, .IMAD, .INEG, .IMIN, .IMAX, .UMIN, .UMAX,
	     .FADD, .FSUB, .FMUL, .FMA, .FNEG, .FABS, .FMIN, .FMAX,
	     .BAND, .BOR, .BXOR, .BNOT, .BCOUNT, .BREV, .ICLZ, .ICTZ,
	     .IEQ, .INE, .ILT, .ILEQ, .IGT, .IGEQ, .ULT, .ULEQ, .UGT, .UGEQ,
	     .FEQ, .FNE, .FLT, .FLEQ, .FGT, .FGEQ, .BEQ, .BNE, .LNOT, .LAND, .LOR,
	     .SELECT, .ANY, .ALL, .SHUFFLE, .ACCESS:
		return true
	case .ISHL, .ISHR, .USHR:
		scalar, _ := opt_shape(mod, inst.type)
		counts := opt_literal(mod, args[1])
		for count in counts {
			if count >= u64(ir.scalar_info(scalar).bits) { return false }
		}
		return len(counts) != 0
	case .IBFE, .UBFE:
		scalar, _ := opt_shape(mod, inst.type)
		bit_width := u64(ir.scalar_info(scalar).bits)
		offsets := opt_literal(mod, args[1])
		counts := opt_literal(mod, args[2])
		if len(offsets) != 1 || len(counts) != 1 { return false }
		return offsets[0] <= bit_width && counts[0] <= bit_width - offsets[0]
	case .CONVERT, .BITCAST:
		from, inputs := opt_shape(mod, args[0].(ir.Type_Id))
		to, outputs := opt_shape(mod, inst.type)
		if inputs == 0 || outputs == 0 { return false }
		return inst.op == .BITCAST || ir.scalar_info(from).class != .Float || ir.scalar_info(to).class == .Float
	case .CONSTRUCT:
		_, vector := ir.type_get(&mod.types, inst.type).(ir.Vector)
		return vector
	case .EXTRACT:
		_, known := static_index(mod, args[1])
		return known
	}
	return false
}

@(private)
opt_licm :: proc(mod: ^ir.Module, function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) {
	members := make([]ir.Block_Id, len(cfg.index), scratch)
	work := make([dynamic]ir.Block_Id, scratch)
	#reverse for header in cfg.order {
		if ir.block_get(function, header).region.kind != .Loop { continue }
		preheader := cfg.idom[header]
		destination := ir.block_get(function, preheader)
		if preheader == header || len(destination.edges) != 1 || destination.edges[0].target != header { continue }
		clear(&work)
		members[header] = header
		for pred in cfg.preds[header] {
			if pred == preheader || cfg.index[pred] == 0 { continue }
			if !opt_dominates(cfg, header, pred) { clear(&work); break }
			members[pred] = header
			append(&work, pred)
		}
		if len(work) == 0 { continue }
		last := cfg.index[header]
		for at := 0; at < len(work); at += 1 {
			block := work[at]
			last = max(last, cfg.index[block])
			for pred in cfg.preds[block] {
				if members[pred] == header || cfg.index[pred] == 0 { continue }
				members[pred] = header
				append(&work, pred)
			}
		}
		pop(&destination.instructions)
		for block_id in cfg.order[cfg.index[header]-1:last] {
			if members[block_id] != header { continue }
			block := ir.block_get(function, block_id)
			kept := 0
			for id in block.instructions {
				inst := ir.inst_get(function, id)
				if inst == nil { continue }
				args, _ := ir.inst_operands(function, inst^)
				move := opt_speculatable(mod, inst^, args)
				if move {
					for arg in args {
						value := arg.(ir.Value_Id) or_continue
						if !opt_dominates(cfg, ir.value_get(function, value).block, preheader) {
							move = false
							break
						}
					}
				}
				if move {
					append(&destination.instructions, id)
					function.values[inst.result-1].block = preheader
				} else {
					block.instructions[kept] = id
					kept += 1
				}
			}
			resize(&block.instructions, kept)
		}
		append(&destination.instructions, destination.terminator)
	}
}
