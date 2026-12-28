package model

import "core:math"
import cpu "../cpu"

// DFLASH2_MAX_BLOCK bounds the draft block length (1 anchor + 15 predictions).
DFLASH2_MAX_BLOCK :: 16

// DFLASH2_MAX_PRED is the maximum number of prediction positions per block.
DFLASH2_MAX_PRED :: DFLASH2_MAX_BLOCK - 1

// DFLASH2_MAX_TOP_K bounds the selector branching factor per block position.
DFLASH2_MAX_TOP_K :: 16

// DFLASH2_MAX_TREE_NODES bounds draft nodes excluding row 0 (anchor), so total
// verify rows stay within 64 and fit in a single `u64` ancestor bitmask.
DFLASH2_MAX_TREE_NODES :: 63

// DFLASH2_MAX_TREE_ROWS is the maximum total row count (1 anchor + 63 nodes).
DFLASH2_MAX_TREE_ROWS :: DFLASH2_MAX_TREE_NODES + 1

// DFLASH2_STACK_RANK covers typical selector ranks (e.g. 256) on the stack so
// `dflash2_build_lattice` never allocates during drafting.
@(private)
DFLASH2_STACK_RANK :: 512

// DFlash2_Lattice holds the top-K candidates and pairwise conditional
// log-probabilities produced by the DFlash2 selector head for one draft block.
//
//   - `cand[k][c]` is the draft-vocabulary index (or full token id when
//     `dvocab` is nil) of the c-th highest-logit candidate at block step `k`.
//   - `lpo[k][pi][c]` is `log P(c | pi) + cm[k]` where `cm[k]` is the log
//     probability mass captured by the top-K candidates at step `k`. For
//     `k == 0`, only predecessor slot `pi == 0` (the anchor token) is populated.
DFlash2_Lattice :: struct {
	cand:        [DFLASH2_MAX_PRED][DFLASH2_MAX_TOP_K]i32,
	lpo:         [DFLASH2_MAX_PRED][DFLASH2_MAX_TOP_K][DFLASH2_MAX_TOP_K]f32,
	top_k:       int,
	pred_tokens: int,
}

// DFlash2_Tree represents a rooted draft tree laid out in topological order.
// Row 0 is the anchor token. Every node `n` in `1..<count` satisfies
// `parent[n] < n`, `1 <= depth[n] <= pred_tokens`, and `anc_mask[n]` carries
// bits set for every ancestor on the path from row 0 through `n` inclusive.
// `child_head` / `child_next` form an intrusive singly-linked list of each
// node's children in ascending node-index order for allocation-free traversal.
DFlash2_Tree :: struct {
	count:      int,
	tokens:     [DFLASH2_MAX_TREE_ROWS]i32,
	parent:     [DFLASH2_MAX_TREE_ROWS]i32,
	depth:      [DFLASH2_MAX_TREE_ROWS]i32,
	anc_mask:   [DFLASH2_MAX_TREE_ROWS]u64,
	child_head: [DFLASH2_MAX_TREE_ROWS]i32,
	child_next: [DFLASH2_MAX_TREE_ROWS]i32,
}

// dflash2_tree_longest_path is the number of drafts on the longest path of the tree.
@(private)
dflash2_tree_longest_path :: proc(tree: ^DFlash2_Tree) -> (longest: int) {
	for depth in tree.depth[:tree.count] {
		longest = max(longest, int(depth))
	}
	return
}

// DFlash2_Verify_Result reports the accepted path and bonus token from verifying
// one draft tree against the target model.
//
//   - `accepted_count` is the number of accepted draft tree nodes (0..max_depth).
//   - `path_nodes[0]` is always `0` (anchor); `path_nodes[1..accepted_count]`
//     are the verify row indices of the accepted tree nodes.
//   - `accepted_tokens[:accepted_count]` are the accepted full-vocab token ids.
//   - `bonus_token` is the target token drawn after `path_nodes[accepted_count]`.
DFlash2_Verify_Result :: struct {
	accepted_count:  int,
	path_nodes:      [DFLASH2_MAX_BLOCK]i32,
	accepted_tokens: [DFLASH2_MAX_BLOCK]i32,
	bonus_token:     i32,
}

// dflash2_build_lattice_from_top_k scores pairwise selector transitions from
// pre-computed top-K draft candidates and full-vocab logsumexp values (e.g.
// produced on the GPU by `dflash2_top16_lse_partial`).
//
// Allocates nothing for `rank <= DFLASH2_STACK_RANK`.
dflash2_build_lattice_from_top_k :: proc(
	cand: [][DFLASH2_MAX_TOP_K]i32,
	cu: [][DFLASH2_MAX_TOP_K]f32,
	lse_all: []f64,
	hp: []f32,
	pred_codebook: Tensor_View,
	succ_codebook: Tensor_View,
	dvocab: []i32,
	anchor_token: i32,
	pred_tokens: int,
	k_eff: int,
	rank: int,
	out: ^DFlash2_Lattice,
) {
	ensure(out != nil, "out lattice must not be nil")
	ensure(pred_tokens >= 1 && pred_tokens <= DFLASH2_MAX_PRED, "pred_tokens out of range")
	ensure(k_eff >= 1 && k_eff <= DFLASH2_MAX_TOP_K, "top_k out of range")
	ensure(rank >= 1, "rank must be positive")
	ensure(len(cand) >= pred_tokens && len(cu) >= pred_tokens && len(lse_all) >= pred_tokens, "top_k arrays too short")
	ensure(len(hp) == pred_tokens * rank, "hp length must be pred_tokens * rank")
	ensure(pred_codebook.cols == rank && succ_codebook.cols == rank, "codebook width must match rank")

	out^ = {}
	out.top_k = k_eff
	out.pred_tokens = pred_tokens

	pred_stack: [DFLASH2_STACK_RANK]f32
	hp_stack: [DFLASH2_STACK_RANK]f32
	succ_stack: [DFLASH2_MAX_TOP_K * DFLASH2_STACK_RANK]f32

	pred_row: []f32
	pred_hp: []f32
	succ_buf: []f32
	if rank <= DFLASH2_STACK_RANK {
		pred_row = pred_stack[:rank]
		pred_hp = hp_stack[:rank]
		succ_buf = succ_stack[:k_eff * rank]
	} else {
		pred_row = make([]f32, rank, context.temp_allocator)
		pred_hp = make([]f32, rank, context.temp_allocator)
		succ_buf = make([]f32, k_eff * rank, context.temp_allocator)
	}

	scores: [DFLASH2_MAX_TOP_K]f64

	for k in 0 ..< pred_tokens {
		cand_slice := out.cand[k][:k_eff]
		copy(cand_slice, cand[k][:k_eff])
		cu_slice := cu[k][:k_eff]

		lse_topk := dflash2_logsumexp_f32(cu_slice)
		cm := lse_topk - lse_all[k]

		// Pre-dequantize each successor candidate row once for this position.
		for c in 0 ..< k_eff {
			dv_idx := cand_slice[c]
			succ_tok := int(dv_idx if dvocab == nil else dvocab[dv_idx])
			ensure(succ_tok >= 0 && succ_tok < succ_codebook.rows, "successor token out of codebook bounds")
			cpu.embed_row(succ_codebook.data, succ_codebook.dtype, succ_tok, rank, succ_buf[c * rank:(c + 1) * rank])
		}

		hp_row := hp[k * rank:(k + 1) * rank]
		n_pred := 1 if k == 0 else k_eff
		for pi in 0 ..< n_pred {
			pred_tok: int
			if k == 0 {
				pred_tok = int(anchor_token)
			} else {
				prev_dv := out.cand[k - 1][pi]
				pred_tok = int(prev_dv if dvocab == nil else dvocab[prev_dv])
			}
			ensure(pred_tok >= 0 && pred_tok < pred_codebook.rows, "predecessor token out of codebook bounds")
			cpu.embed_row(pred_codebook.data, pred_codebook.dtype, pred_tok, rank, pred_row)
			for r in 0 ..< rank {
				pred_hp[r] = pred_row[r] * hp_row[r]
			}

			max_s := math.NEG_INF_F64
			for c in 0 ..< k_eff {
				succ_row := succ_buf[c * rank:(c + 1) * rank]
				dot: f64 = 0
				for r in 0 ..< rank {
					dot += f64(pred_hp[r]) * f64(succ_row[r])
				}
				s := f64(cu_slice[c]) + dot
				scores[c] = s
				if s > max_s {
					max_s = s
				}
			}

			if math.is_inf(max_s, -1) {
				for c in 0 ..< k_eff {
					out.lpo[k][pi][c] = math.NEG_INF_F32
				}
				continue
			}
			sum_exp: f64 = 0
			for c in 0 ..< k_eff {
				sum_exp += math.exp(scores[c] - max_s)
			}
			lse_s := max_s + math.ln(sum_exp)
			for c in 0 ..< k_eff {
				out.lpo[k][pi][c] = f32(scores[c] - lse_s + cm)
			}
		}
	}
}

// dflash2_build_lattice scores the top-K candidates and pairwise selector
// transitions for `pred_tokens` draft positions without altering the codebook
// tensors (rows are dequantized on demand via `cpu.embed_row`).
//
// For each position `k in 0..<pred_tokens`:
//   - `cand[k][0..k_eff]` selects the top-K draft-vocab entries by logit,
//     breaking ties toward the lower index.
//   - `cm[k] = logsumexp(top_k) - logsumexp(all DV)`.
//   - `s(pi, c) = cu[k][c] + dot(Pred[pred_tok] * hp[k], Succ[succ_tok])`.
//   - `lpo[k][pi][c] = s(pi, c) - logsumexp_c(s(pi, .)) + cm[k]`.
//
// Allocates nothing for `rank <= DFLASH2_STACK_RANK`.
dflash2_build_lattice :: proc(
	draft_logits: []f32,
	hp: []f32,
	pred_codebook: Tensor_View,
	succ_codebook: Tensor_View,
	dvocab: []i32,
	anchor_token: i32,
	pred_tokens: int,
	top_k: int,
	rank: int,
	out: ^DFlash2_Lattice,
) {
	ensure(out != nil, "out lattice must not be nil")
	ensure(pred_tokens >= 1 && pred_tokens <= DFLASH2_MAX_PRED, "pred_tokens out of range")
	ensure(top_k >= 1 && top_k <= DFLASH2_MAX_TOP_K, "top_k out of range")
	ensure(len(draft_logits) > 0 && len(draft_logits) % pred_tokens == 0, "draft_logits length mismatch")
	dv_size := len(draft_logits) / pred_tokens
	k_eff := min(top_k, dv_size)
	ensure(dvocab == nil || len(dvocab) == dv_size, "dvocab length must match draft vocab size")

	cand: [DFLASH2_MAX_PRED][DFLASH2_MAX_TOP_K]i32
	cu: [DFLASH2_MAX_PRED][DFLASH2_MAX_TOP_K]f32
	lse_all: [DFLASH2_MAX_PRED]f64
	for k in 0 ..< pred_tokens {
		row := draft_logits[k * dv_size:(k + 1) * dv_size]
		dflash2_select_top_k(row, cand[k][:k_eff], cu[k][:k_eff])
		lse_all[k] = dflash2_logsumexp_f32(row)
	}
	dflash2_build_lattice_from_top_k(
		cand[:pred_tokens],
		cu[:pred_tokens],
		lse_all[:pred_tokens],
		hp,
		pred_codebook,
		succ_codebook,
		dvocab,
		anchor_token,
		pred_tokens,
		k_eff,
		rank,
		out,
	)
}

@(private)
Tree_Edge :: struct {
	score:    f64,
	tie:      i32, // parent * top_k + cand_idx
	parent:   i32,
	cand_idx: i32,
}

@(private)
DFLASH2_EDGE_HEAP_CAP :: DFLASH2_MAX_TREE_ROWS * DFLASH2_MAX_TOP_K

// dflash2_build_tree constructs a connected draft tree of at most
// `1 + max_nodes` rows using best-first search over cumulative path log
// probabilities (`sum lpo`), breaking ties toward lower `parent * top_k + c`.
// Allocates nothing.
dflash2_build_tree :: proc(
	lattice: ^DFlash2_Lattice,
	anchor_token: i32,
	dvocab: []i32,
	max_nodes: int,
	out: ^DFlash2_Tree,
) {
	ensure(lattice != nil && out != nil, "lattice and out must not be nil")
	out^ = {}
	for i in 0 ..< DFLASH2_MAX_TREE_ROWS {
		out.child_head[i] = -1
		out.child_next[i] = -1
	}

	child_tail: [DFLASH2_MAX_TREE_ROWS]i32
	for i in 0 ..< DFLASH2_MAX_TREE_ROWS {
		child_tail[i] = -1
	}
	node_score: [DFLASH2_MAX_TREE_ROWS]f64
	node_cand: [DFLASH2_MAX_TREE_ROWS]i32

	out.count = 1
	out.tokens[0] = anchor_token
	out.parent[0] = -1
	out.depth[0] = 0
	out.anc_mask[0] = 1

	limit := clamp(max_nodes, 0, DFLASH2_MAX_TREE_NODES)
	top_k := min(lattice.top_k, DFLASH2_MAX_TOP_K)
	pred_tokens := min(lattice.pred_tokens, DFLASH2_MAX_PRED)
	if limit == 0 || top_k <= 0 || pred_tokens <= 0 {
		return
	}

	heap: [DFLASH2_EDGE_HEAP_CAP]Tree_Edge
	heap_len := 0

	// Expand root (depth 0, predecessor slot 0).
	for c in 0 ..< top_k {
		edge := Tree_Edge{
			score    = f64(lattice.lpo[0][0][c]),
			tie      = i32(c),
			parent   = 0,
			cand_idx = i32(c),
		}
		heap_len = dflash2_edge_push(heap[:], heap_len, edge)
	}

	for out.count <= limit && heap_len > 0 {
		best: Tree_Edge
		best, heap_len = dflash2_edge_pop(heap[:], heap_len)

		p := best.parent
		k := int(out.depth[p])
		if k >= pred_tokens {
			continue
		}
		n := out.count
		dv_idx := lattice.cand[k][best.cand_idx]
		tok := dv_idx if dvocab == nil else dvocab[dv_idx]

		out.tokens[n] = tok
		out.parent[n] = p
		out.depth[n] = i32(k + 1)
		out.anc_mask[n] = out.anc_mask[p] | (u64(1) << u64(n))
		out.child_next[n] = -1
		if out.child_head[p] < 0 {
			out.child_head[p] = i32(n)
		} else {
			out.child_next[child_tail[p]] = i32(n)
		}
		child_tail[p] = i32(n)

		node_score[n] = best.score
		node_cand[n] = best.cand_idx
		out.count += 1

		next_depth := k + 1
		if next_depth < pred_tokens && out.count <= limit {
			for c in 0 ..< top_k {
				edge := Tree_Edge{
					score    = node_score[n] + f64(lattice.lpo[next_depth][best.cand_idx][c]),
					tie      = i32(n * top_k + c),
					parent   = i32(n),
					cand_idx = i32(c),
				}
				heap_len = dflash2_edge_push(heap[:], heap_len, edge)
			}
		}
	}
}

// dflash2_verify_tree_greedy walks `tree` from anchor node 0, following any
// child whose token matches `target_argmax[cur]`. When no child matches (or a
// leaf is reached), `target_argmax[cur]` becomes the bonus token.
dflash2_verify_tree_greedy :: proc(
	tree: ^DFlash2_Tree,
	target_argmax: []i32,
) -> DFlash2_Verify_Result {
	ensure(tree != nil && tree.count >= 1 && tree.count <= DFLASH2_MAX_TREE_ROWS, "invalid tree")
	ensure(len(target_argmax) >= tree.count, "target_argmax must cover every tree node")

	result: DFlash2_Verify_Result
	cur: i32 = 0
	result.path_nodes[0] = 0

	for {
		want := target_argmax[cur]
		matched: i32 = -1
		for child := tree.child_head[cur]; child >= 0; child = tree.child_next[child] {
			if tree.tokens[child] == want {
				matched = child
				break
			}
		}
		if matched < 0 {
			result.bonus_token = want
			return result
		}
		result.accepted_count += 1
		result.path_nodes[result.accepted_count] = matched
		result.accepted_tokens[result.accepted_count - 1] = want
		cur = matched
	}
}

// dflash2_verify_tree_sampled performs exact SpecInfer-style point-mass tree
// rejection sampling using `sampler_build_dist` with the full `Sampler_Params`
// (`temp`, `top_k`, `top_p`, `repeat_penalty`, `repeat_last_n`, `seed`).
//
// At each visited tree node `cur`, the target distribution is built over the
// effective repeat-penalty window `history ++ accepted_tokens[:accepted_count]`.
// Children are tested sequentially in ascending node order, skipping duplicate
// sibling token ids. When no child is accepted, the bonus token is drawn from
// the exact residual `(p - sum rejected) / (1 - gone)`.
//
// Neither `target_logits` nor `history` is mutated, and nothing is allocated.
dflash2_verify_tree_sampled :: proc(
	tree: ^DFlash2_Tree,
	target_logits: []f32,
	vocab_size: int,
	history: []i32,
	sampler: ^Sampler,
) -> DFlash2_Verify_Result {
	ensure(tree != nil && tree.count >= 1 && tree.count <= DFLASH2_MAX_TREE_ROWS, "invalid tree")
	ensure(sampler != nil, "sampler must not be nil")
	ensure(vocab_size > 0 && vocab_size <= sampler.vocab_size, "vocab_size exceeds sampler workspace")
	ensure(len(target_logits) >= tree.count * vocab_size, "target_logits must cover every tree node")

	result: DFlash2_Verify_Result
	rejected: [DFLASH2_MAX_TREE_NODES]i32
	cur: i32 = 0
	result.path_nodes[0] = 0

	for {
		row := target_logits[int(cur) * vocab_size:(int(cur) + 1) * vocab_size]
		p_dist := sampler_build_dist(sampler, row, history, result.accepted_tokens[:result.accepted_count])
		if len(p_dist) == 0 {
			result.bonus_token = -1
			return result
		}

		gone: f64 = 0
		n_rejected := 0
		accepted_child: i32 = -1
		accepted_token: i32 = -1

		for child := tree.child_head[cur]; child >= 0; child = tree.child_next[child] {
			tok := tree.tokens[child]
			duplicate := false
			for i in 0 ..< n_rejected {
				if rejected[i] == tok {
					duplicate = true
					break
				}
			}
			if duplicate {
				continue
			}

			px := dist_prob_linear(p_dist, tok)
			if px > 0 {
				rem := 1.0 - gone
				if rem <= 0 {
					break
				}
				if next_uniform(sampler) * rem < px {
					accepted_child = child
					accepted_token = tok
					break
				}
			}
			if n_rejected < len(rejected) {
				rejected[n_rejected] = tok
				n_rejected += 1
			}
			gone += px
		}

		if accepted_child >= 0 {
			result.accepted_count += 1
			result.path_nodes[result.accepted_count] = accepted_child
			result.accepted_tokens[result.accepted_count - 1] = accepted_token
			cur = accepted_child
			continue
		}

		result.bonus_token = dflash2_sample_residual_excluding(sampler, p_dist, rejected[:n_rejected])
		return result
	}
}

@(private)
dflash2_sample_residual_excluding :: proc(
	sampler: ^Sampler,
	p_dist: []Candidate,
	excluded: []i32,
) -> i32 {
	if len(excluded) == 0 {
		return sample_from_dist(sampler, p_dist)
	}
	res_total: f64 = 0
	for pc in p_dist {
		if pc.weight <= 0 || dflash2_contains_i32(excluded, pc.index) {
			continue
		}
		res_total += pc.weight
	}
	if res_total <= 0 {
		return sample_from_dist(sampler, p_dist)
	}
	draw := next_uniform(sampler) * res_total
	mass: f64 = 0
	last := p_dist[0].index
	for pc in p_dist {
		if pc.weight <= 0 || dflash2_contains_i32(excluded, pc.index) {
			continue
		}
		last = pc.index
		mass += pc.weight
		if draw < mass {
			return pc.index
		}
	}
	return last
}

@(private)
dflash2_contains_i32 :: proc(items: []i32, target: i32) -> bool {
	for item in items {
		if item == target {
			return true
		}
	}
	return false
}

// dflash2_select_top_k fills `out_idx` and `out_val` with the `len(out_idx)`
// highest finite logits from `row`, sorted descending by logit with ties
// broken toward the lower index.
@(private)
dflash2_select_top_k :: proc(row: []f32, out_idx: []i32, out_val: []f32) {
	k := len(out_idx)
	kept := 0
	for logit, idx in row {
		if math.is_nan(f64(logit)) {
			continue
		}
		pos := -1
		if kept < k {
			pos = kept
			kept += 1
		} else {
			last := kept - 1
			if logit < out_val[last] || (logit == out_val[last] && i32(idx) >= out_idx[last]) {
				continue
			}
			pos = last
		}
		for pos > 0 {
			prev := pos - 1
			if logit > out_val[prev] || (logit == out_val[prev] && i32(idx) < out_idx[prev]) {
				out_val[pos] = out_val[prev]
				out_idx[pos] = out_idx[prev]
				pos = prev
			} else {
				break
			}
		}
		out_val[pos] = logit
		out_idx[pos] = i32(idx)
	}
	for i in kept ..< k {
		out_idx[i] = 0
		out_val[i] = math.NEG_INF_F32
	}
}

// dflash2_key_to_f32 reverses `topk::order_key` from shaders/lib/topk.bento.
@(private)
dflash2_key_to_f32 :: proc(key: u32) -> f32 {
	bits := (key & 0x80000000) == 0 ? ~key : (key & 0x7fffffff)
	return transmute(f32)bits
}

@(private)
dflash2_logsumexp_f32 :: proc(values: []f32) -> f64 {
	peak := math.NEG_INF_F64
	for v in values {
		fv := f64(v)
		if math.is_nan(fv) {
			continue
		}
		if fv > peak {
			peak = fv
		}
	}
	if math.is_inf(peak, -1) {
		return math.NEG_INF_F64
	}
	sum: f64 = 0
	for v in values {
		fv := f64(v)
		if math.is_nan(fv) || math.is_inf(fv, -1) {
			continue
		}
		sum += math.exp(fv - peak)
	}
	return peak + math.ln(sum)
}

@(private)
dflash2_edge_better :: proc(a, b: Tree_Edge) -> bool {
	if a.score != b.score {
		return a.score > b.score
	}
	return a.tie < b.tie
}

@(private)
dflash2_edge_push :: proc(heap: []Tree_Edge, len_in: int, edge: Tree_Edge) -> int {
	ensure(len_in < len(heap), "DFlash2 edge heap overflow")
	i := len_in
	heap[i] = edge
	for i > 0 {
		parent := (i - 1) / 2
		if !dflash2_edge_better(heap[i], heap[parent]) {
			break
		}
		heap[i], heap[parent] = heap[parent], heap[i]
		i = parent
	}
	return len_in + 1
}

@(private)
dflash2_edge_pop :: proc(heap: []Tree_Edge, len_in: int) -> (Tree_Edge, int) {
	ensure(len_in > 0, "DFlash2 edge heap underflow")
	best := heap[0]
	n := len_in - 1
	if n > 0 {
		heap[0] = heap[n]
		i := 0
		for {
			left := 2 * i + 1
			if left >= n {
				break
			}
			strongest := left
			if right := left + 1; right < n && dflash2_edge_better(heap[right], heap[left]) {
				strongest = right
			}
			if !dflash2_edge_better(heap[strongest], heap[i]) {
				break
			}
			heap[i], heap[strongest] = heap[strongest], heap[i]
			i = strongest
		}
	}
	return best, n
}
