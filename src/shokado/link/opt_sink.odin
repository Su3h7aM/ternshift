package link

import "core:mem"
import "../ir"

@(private)
opt_sinkable :: proc(inst: ir.Inst) -> bool {
	if inst.result == 0 || inst.secondary_result != 0 { return false }
	info := ir.op_info(inst.op)
	if info.effects != {} || info.scope != .Thread || info.phase != .REAL { return false }
	#partial switch inst.op {
	case .IADD, .ISUB, .IMUL, .IMAD, .INEG, .IMIN, .IMAX, .UMIN, .UMAX,
	     .IMIN3, .UMIN3, .IMAX3, .UMAX3, .IMED3, .UMED3, .IABS, .ISIGN,
	     .IADDSAT, .UADDSAT, .ISUBSAT, .USUBSAT, .IMADSAT, .UMADSAT,
	     .IABSDIFF, .UABSDIFF, .IHADD, .UHADD, .IRHADD, .URHADD,
	     .IMULHI, .UMULHI, .IMADHI, .UMADHI, .IMUL24, .UMUL24, .IMAD24, .UMAD24,
	     .IDIV, .UDIV, .IREM, .UREM, .IDOT, .DOT4ADDI8, .DOT4ADDU8, .MSAD,
	     .FADD, .FSUB, .FMUL, .FDIV, .FREM, .FMA, .FNEG, .FABS, .FSIGN,
	     .FMIN, .FMAX, .FMIN3, .FMAX3, .FMED3, .FCLAMP, .ICLAMP, .UCLAMP,
	     .FSATURATE, .FMIX, .FSTEP, .FSMOOTHSTEP, .FCANONICALIZE,
	     .FFLOOR, .FTRUNC, .FROUND, .FCEIL, .FFRACT,
	     .FRADIANS, .FDEGREES, .FSIN, .FCOS, .FTAN, .FASIN, .FACOS, .FATAN,
	     .FSINH, .FCOSH, .FTANH, .FASINH, .FACOSH, .FATANH, .FATAN2,
	     .FSINPI, .FCOSPI, .FTANPI, .FPOW, .FEXP, .FLOG, .FEXP2, .FLOG2,
	     .FEXP10, .FLOG10, .FSQRT, .FRSQRT, .FLDEXP, .FNEXTAFTER,
	     .FLENGTH, .FDIST, .FNORMALIZE, .FFACEFORWARD, .FREFLECT, .FREFRACT,
	     .FDOT, .FDOT2ADD, .FCROSS, .MFMUL, .MFDET, .MFINV, .MTRANSPOSE,
	     .PACKSNORM4X8, .PACKUNORM4X8, .PACKSNORM2X16, .PACKUNORM2X16, .PACKHALF2X16,
	     .UNPACKSNORM4X8, .UNPACKUNORM4X8, .UNPACKSNORM2X16, .UNPACKUNORM2X16, .UNPACKHALF2X16,
	     .PACKUNORM10A2, .PACKSNORM10A2, .PACKUNORM565, .PACKSRGB4X8,
	     .UNPACKUNORM10A2, .UNPACKSNORM10A2, .UNPACKUNORM565, .UNPACKSRGB4X8,
	     .PACK8, .PACKCLAMPU8, .PACKCLAMPS8, .UNPACKU8, .UNPACKS8,
	     .PACKHALF, .UNPACKHALF,
	     .BAND, .BOR, .BXOR, .BNOT, .ISHL, .ISHR, .USHR, .IROTATE,
	     .BFI, .IBFE, .UBFE, .BCOUNT, .BREV, .ICLZ, .ICTZ, .ILSB, .IMSB, .UMSB,
	     .ISNAN, .ISINF, .ISFINITE, .ISNORMAL,
	     .IEQ, .INE, .ILT, .ILEQ, .IGT, .IGEQ, .ULT, .ULEQ, .UGT, .UGEQ,
	     .FEQ, .FNE, .FLT, .FLEQ, .FGT, .FGEQ, .BEQ, .BNE,
	     .LNOT, .LAND, .LOR, .ANY, .ALL, .SELECT,
	     .CONVERT, .BITCAST, .CONSTRUCT, .EXTRACT, .INSERT, .SHUFFLE, .ACCESS:
		return true
	}
	return false
}

@(private)
opt_common_dom :: proc(cfg: Opt_CFG, left_id, right_id: ir.Block_Id) -> ir.Block_Id {
	if left_id == 0 { return right_id }
	if right_id == 0 { return left_id }
	left, right := left_id, right_id
	for left != right {
		if cfg.index[left] > cfg.index[right] {
			left = cfg.idom[left]
		} else {
			right = cfg.idom[right]
		}
	}
	return left
}

@(private)
opt_loop_depths :: proc(cfg: Opt_CFG, function: ^ir.Function, scratch: mem.Allocator) -> []int {
	depths := make([]int, len(cfg.index), scratch)
	for header in cfg.order {
		region := ir.block_get(function, header).region
		if region.kind != .Loop && region.kind != .Const_For { continue }
		merge := region.merge
		has_merge := merge != 0 && cfg.index[merge] != 0
		for block in cfg.order[cfg.index[header]-1:] {
			if !opt_dominates(cfg, header, block) { continue }
			if has_merge && opt_dominates(cfg, merge, block) { continue }
			depths[block] += 1
		}
	}
	return depths
}

// Sinks pure thread-scope instructions to the lowest common dominator of
// their users without moving instructions into a deeper loop.
@(private)
opt_sink :: proc(function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) -> int {
	if len(cfg.order) <= 1 { return 0 }
	uses := opt_uses(function, scratch)
	loop_depth := opt_loop_depths(cfg, function, scratch)
	inst_block := make([]ir.Block_Id, len(function.instructions)+1, scratch)
	for block_id in cfg.order {
		block := ir.block_get(function, block_id)
		for id in block.instructions {
			if id != 0 { inst_block[id] = block_id }
		}
		if block.terminator != 0 { inst_block[block.terminator] = block_id }
	}
	pending := make([][dynamic]ir.Inst_Id, len(cfg.index), scratch)
	sunk := 0
	#reverse for block_id in cfg.order {
		block := ir.block_get(function, block_id)
		moved := false
		#reverse for id in block.instructions {
			if id == block.terminator { continue }
			inst := ir.inst_get(function, id)
			if inst == nil || !opt_sinkable(inst^) { continue }
			result_uses := opt_uses_of(&uses, inst.result)
			if len(result_uses) == 0 { continue }
			target: ir.Block_Id
			valid := true
			for use in result_uses {
				use_block := inst_block[use.inst] if use.inst != 0 else use.block
				if use_block == 0 || cfg.index[use_block] == 0 {
					valid = false
					break
				}
				target = opt_common_dom(cfg, target, use_block)
			}
			if !valid || target == 0 || target == block_id { continue }
			if !opt_dominates(cfg, block_id, target) { continue }
			if loop_depth[target] > loop_depth[block_id] { continue }
			inst_block[id] = target
			function.values[inst.result-1].block = target
			list := &pending[target]
			list.allocator = scratch
			append(list, id)
			moved = true
			sunk += 1
		}
		if moved {
			kept := 0
			for id in block.instructions {
				if id == 0 || inst_block[id] == block_id {
					block.instructions[kept] = id
					kept += 1
				}
			}
			resize(&block.instructions, kept)
		}
	}
	if sunk == 0 { return 0 }
	for target in cfg.order {
		list := pending[target]
		if len(list) == 0 { continue }
		for left := 0; left < len(list)/2; left += 1 {
			right := len(list) - 1 - left
			list[left], list[right] = list[right], list[left]
		}
		block := ir.block_get(function, target)
		old_len := len(block.instructions)
		add_len := len(list)
		resize(&block.instructions, old_len + add_len)
		copy(block.instructions[add_len:], block.instructions[:old_len])
		copy(block.instructions[:add_len], list[:])
	}
	return sunk
}
