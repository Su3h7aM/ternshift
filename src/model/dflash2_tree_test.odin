package model

import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"
import gguf "../gguf"
import quant "../quant"

@(test)
dflash2_cpu_branch_matches_sequential :: proc(t: ^testing.T) {
	target: Synthetic_Model
	if !synthetic_open(t, &target) {
		return
	}
	defer synthetic_close(&target)
	spec := LFM3_Cpu_DFlash2_State{
		target = &target.weights, state = &target.state_a, scratch = &target.scratch, pool = &target.pool,
		tree_nodes = 5, tree = {count = 4},
	}
	copy(spec.tree.tokens[:], []i32{3, 17, 42, 99})
	copy(spec.tree.parent[:], []i32{-1, 0, 0, 2})
	copy(spec.tree.depth[:], []i32{0, 1, 1, 2})
	defer lfm3_cpu_dflash2_destroy(&spec)
	if !testing.expect(t, lfm3_cpu_tree_init(&spec)) {
		return
	}
	prompt := SYNTHETIC_TOKENS
	for state in ([]^LFM3_State{&target.state_a, &target.state_b}) {
		lfm3_forward_batch(spec.target, state, spec.scratch, spec.pool, prompt[:], 0, false)
	}
	pos := len(prompt)
	testing.expect(t, lfm3_cpu_tree_forward(&spec, pos))
	path := []i32{0, 2, 3}
	lfm3_cpu_tree_commit(&spec, pos, path)
	for node, step in path {
		want := lfm3_forward_token(spec.target, &target.state_b, spec.scratch, spec.pool, spec.tree.tokens[node], pos + step)
		got := spec.logits[int(node)*len(want):][:len(want)]
		testing.expect(t, forward_test_cosine(got, want) > 0.9999)
	}
	got := lfm3_forward_token(spec.target, spec.state, spec.scratch, spec.pool, 7, spec.state.pos)
	want := lfm3_forward_token(spec.target, &target.state_b, spec.scratch, spec.pool, 7, target.state_b.pos)
	testing.expect(t, forward_test_cosine(got, want) > 0.9999)
}

@(private)
dflash2_f32_view :: proc(values: []f32, rows, cols: int) -> Tensor_View {
	return {
		data  = slice.reinterpret([]u8, values),
		dtype = .F32,
		rows  = rows,
		cols  = cols,
	}
}

@(private)
dflash2_bf16_view :: proc(values: []u16, rows, cols: int) -> Tensor_View {
	return {
		data  = slice.reinterpret([]u8, values),
		dtype = .BF16,
		rows  = rows,
		cols  = cols,
	}
}

@(private)
dflash2_check_tree_invariants :: proc(t: ^testing.T, tree: ^DFlash2_Tree, max_nodes, max_depth: int) {
	testing.expect(t, tree.count >= 1, "tree must contain anchor")
	testing.expect(t, tree.count <= 1 + max_nodes, "tree exceeded max_nodes")
	testing.expect(t, tree.count <= DFLASH2_MAX_TREE_ROWS, "tree exceeded row limit")
	testing.expect_value(t, tree.parent[0], i32(-1))
	testing.expect_value(t, tree.depth[0], i32(0))
	testing.expect_value(t, tree.anc_mask[0], u64(1))

	for n in 1 ..< tree.count {
		p := int(tree.parent[n])
		testing.expectf(t, p >= 0 && p < n, "node %d parent %d must satisfy 0 <= parent < n", n, p)
		testing.expect_value(t, tree.depth[n], tree.depth[p] + 1)
		testing.expectf(t, int(tree.depth[n]) <= max_depth, "node %d depth %d exceeded %d", n, tree.depth[n], max_depth)

		// Recompute ancestor bitset independently from parent chain.
		want_mask: u64 = 0
		cur := n
		for cur >= 0 {
			want_mask |= u64(1) << u64(cur)
			cur = int(tree.parent[cur])
		}
		testing.expectf(t, tree.anc_mask[n] == want_mask, "node %d anc_mask %x != %x", n, tree.anc_mask[n], want_mask)
	}

	// Verify intrusive child lists contain exact children in ascending order.
	seen: [DFLASH2_MAX_TREE_ROWS]int
	for p in 0 ..< tree.count {
		prev: i32 = -1
		for c := tree.child_head[p]; c >= 0; c = tree.child_next[c] {
			testing.expectf(t, int(c) > int(prev), "parent %d children out of order: %d after %d", p, c, prev)
			testing.expectf(t, int(c) < tree.count, "child %d out of range", c)
			testing.expect_value(t, tree.parent[c], i32(p))
			seen[c] += 1
			prev = c
		}
	}
	testing.expect_value(t, seen[0], 0)
	for n in 1 ..< tree.count {
		testing.expect_value(t, seen[n], 1)
	}
}

@(test)
test_dflash2_is_dflash2_gguf :: proc(t: ^testing.T) {
	markov_file: gguf.File
	dflash_test_file(
		&markov_file,
		{{"general.architecture", "dflash"}, {"dflash.has_markov_context", true}},
		{"markov_w1.weight", "joint_proj.weight"},
	)
	testing.expect(t, !dflash2_is_dflash2_gguf(&markov_file), "Markov DFlash must not match DFlash2")

	rank_file: gguf.File
	dflash_test_file(
		&rank_file,
		{{"general.architecture", "dflash"}, {"dflash.selector_rank", u32(256)}},
		{"blk.0.attn_q.weight"},
	)
	testing.expect(t, dflash2_is_dflash2_gguf(&rank_file), "dflash.selector_rank must match DFlash2")

	fc_file: gguf.File
	dflash_test_file(
		&fc_file,
		{{"general.architecture", "dflash"}},
		{"fc.weight"},
	)
	testing.expect(t, dflash2_is_dflash2_gguf(&fc_file), "fc.weight must match DFlash2")

	lfm3_file: gguf.File
	dflash_test_file(
		&lfm3_file,
		{{"general.architecture", "lfm3"}, {"dflash.selector_rank", u32(256)}},
		{"fc.weight"},
	)
	testing.expect(t, !dflash2_is_dflash2_gguf(&lfm3_file), "non-dflash arch must not match DFlash2")
	testing.expect(t, !dflash2_is_dflash2_gguf(nil), "nil file must not match DFlash2")
}

@(test)
test_dflash2_lattice_math_and_bf16_codebook :: proc(t: ^testing.T) {
	// vocab=5, dvocab={0,1,2,3,4}, pred_tokens=2, top_k=3, rank=4.
	dv_size :: 5
	rank :: 4
	top_k :: 3
	pred_tokens :: 2

	draft_logits := [pred_tokens * dv_size]f32{
		// pos 0: tie between idx 1 and idx 3 at 1.5 -> lower index (1) comes first!
		-0.5, 1.5, 2.0, 1.5, 0.0,
		// pos 1: distinct top-3 are idx 4 (3.0), idx 0 (1.0), idx 2 (0.5).
		1.0, -1.0, 0.5, -2.0, 3.0,
	}
	hp := [pred_tokens * rank]f32{
		0.5, -0.25, 1.0, 0.75,
		-0.5, 0.5, 0.25, -1.0,
	}
	pred_f32 := [dv_size * rank]f32{
		0.1, 0.2, 0.3, 0.4,
		0.5, -0.1, 0.2, -0.3,
		-0.4, 0.6, -0.2, 0.1,
		0.2, 0.3, -0.5, 0.4,
		-0.2, -0.3, 0.4, 0.5,
	}
	succ_f32 := [dv_size * rank]f32{
		0.3, -0.2, 0.1, 0.5,
		-0.1, 0.4, -0.3, 0.2,
		0.6, 0.1, 0.2, -0.4,
		-0.3, 0.2, 0.5, 0.1,
		0.4, -0.5, 0.3, 0.2,
	}

	pred_view := dflash2_f32_view(pred_f32[:], dv_size, rank)
	succ_view := dflash2_f32_view(succ_f32[:], dv_size, rank)

	lattice: DFlash2_Lattice
	dflash2_build_lattice(
		draft_logits[:],
		hp[:],
		pred_view,
		succ_view,
		nil,
		4, // anchor_token
		pred_tokens,
		top_k,
		rank,
		&lattice,
	)

	// Verify top-K selection and lower-index tie-breaking.
	testing.expect_value(t, lattice.cand[0][0], i32(2))
	testing.expect_value(t, lattice.cand[0][1], i32(1))
	testing.expect_value(t, lattice.cand[0][2], i32(3))
	testing.expect_value(t, lattice.cand[1][0], i32(4))
	testing.expect_value(t, lattice.cand[1][1], i32(0))
	testing.expect_value(t, lattice.cand[1][2], i32(2))

	// Independently compute expected cm[k], s(pi, c), and lpo[k][pi][c].
	for k in 0 ..< pred_tokens {
		row := draft_logits[k * dv_size:(k + 1) * dv_size]
		lse_all := dflash2_logsumexp_f32(row)
		topk_vals: [top_k]f32
		for c in 0 ..< top_k {
			topk_vals[c] = row[lattice.cand[k][c]]
		}
		cm := dflash2_logsumexp_f32(topk_vals[:]) - lse_all
		want_mass := math.exp(cm)

		n_pred := 1 if k == 0 else top_k
		for pi in 0 ..< n_pred {
			pred_tok := 4 if k == 0 else int(lattice.cand[k - 1][pi])
			s: [top_k]f64
			max_s := math.NEG_INF_F64
			for c in 0 ..< top_k {
				succ_tok := int(lattice.cand[k][c])
				dot: f64 = 0
				for r in 0 ..< rank {
					dot += f64(pred_f32[pred_tok * rank + r] * hp[k * rank + r]) * f64(succ_f32[succ_tok * rank + r])
				}
				s[c] = f64(topk_vals[c]) + dot
				if s[c] > max_s {
					max_s = s[c]
				}
			}
			sum_s: f64 = 0
			for c in 0 ..< top_k {
				sum_s += math.exp(s[c] - max_s)
			}
			lse_s := max_s + math.ln(sum_s)

			got_mass: f64 = 0
			for c in 0 ..< top_k {
				want_lpo := s[c] - lse_s + cm
				got_lpo := f64(lattice.lpo[k][pi][c])
				testing.expectf(
					t,
					math.abs(got_lpo - want_lpo) <= 1e-6,
					"lpo[%d][%d][%d]: got %v want %v",
					k, pi, c, got_lpo, want_lpo,
				)
				got_mass += math.exp(got_lpo)
			}
			testing.expectf(
				t,
				math.abs(got_mass - want_mass) <= 1e-6,
				"exp(lpo) mass at k=%d pi=%d: got %v want %v",
				k, pi, got_mass, want_mass,
			)
		}
	}

	// Verify BF16 codebook dequantization matches F32 reference after rounding.
	pred_bf16: [dv_size * rank]u16
	succ_bf16: [dv_size * rank]u16
	for v, i in pred_f32 {
		pred_bf16[i] = quant.f32_to_bf16(v)
		pred_f32[i] = quant.bf16_to_f32(pred_bf16[i])
	}
	for v, i in succ_f32 {
		succ_bf16[i] = quant.f32_to_bf16(v)
		succ_f32[i] = quant.bf16_to_f32(succ_bf16[i])
	}
	dvocab := [dv_size]i32{10, 20, 30, 40, 50}
	pred_full: [60 * rank]f32
	succ_full: [60 * rank]f32
	pred_full_bf16: [60 * rank]u16
	succ_full_bf16: [60 * rank]u16
	for id, dv in dvocab {
		copy(pred_full[int(id) * rank:], pred_f32[dv * rank:(dv + 1) * rank])
		copy(succ_full[int(id) * rank:], succ_f32[dv * rank:(dv + 1) * rank])
		copy(pred_full_bf16[int(id) * rank:], pred_bf16[dv * rank:(dv + 1) * rank])
		copy(succ_full_bf16[int(id) * rank:], succ_bf16[dv * rank:(dv + 1) * rank])
	}
	lat_f32, lat_bf16: DFlash2_Lattice
	dflash2_build_lattice(
		draft_logits[:], hp[:],
		dflash2_f32_view(pred_full[:], 60, rank),
		dflash2_f32_view(succ_full[:], 60, rank),
		dvocab[:], 50, pred_tokens, top_k, rank, &lat_f32,
	)
	dflash2_build_lattice(
		draft_logits[:], hp[:],
		dflash2_bf16_view(pred_full_bf16[:], 60, rank),
		dflash2_bf16_view(succ_full_bf16[:], 60, rank),
		dvocab[:], 50, pred_tokens, top_k, rank, &lat_bf16,
	)
	for k in 0 ..< pred_tokens {
		for pi in 0 ..< top_k {
			for c in 0 ..< top_k {
				testing.expect_value(t, lat_bf16.lpo[k][pi][c], lat_f32.lpo[k][pi][c])
			}
		}
	}
}

@(test)
test_dflash2_tree_invariants_branch_and_chain :: proc(t: ^testing.T) {
	// Confident chain lattice: candidate 0 has near-1 probability at every depth.
	chain_lat: DFlash2_Lattice
	chain_lat.pred_tokens = 5
	chain_lat.top_k = 3
	for k in 0 ..< 5 {
		for c in 0 ..< 3 {
			chain_lat.cand[k][c] = i32(k * 10 + c + 1)
		}
		for pi in 0 ..< 3 {
			chain_lat.lpo[k][pi][0] = -0.01
			chain_lat.lpo[k][pi][1] = -5.0
			chain_lat.lpo[k][pi][2] = -6.0
		}
	}
	chain_tree: DFlash2_Tree
	dflash2_build_tree(&chain_lat, 99, nil, 5, &chain_tree)
	dflash2_check_tree_invariants(t, &chain_tree, 5, 5)
	testing.expect_value(t, chain_tree.count, 6)
	for n in 1 ..< 6 {
		testing.expect_value(t, chain_tree.parent[n], i32(n - 1))
		testing.expect_value(t, chain_tree.depth[n], i32(n))
	}

	// Uncertain root lattice: 3 siblings at depth 1 beat going deep immediately.
	branch_lat: DFlash2_Lattice
	branch_lat.pred_tokens = 3
	branch_lat.top_k = 3
	for k in 0 ..< 3 {
		for c in 0 ..< 3 {
			branch_lat.cand[k][c] = i32(k * 10 + c + 1)
		}
		for pi in 0 ..< 3 {
			branch_lat.lpo[k][pi][0] = math.ln(f32(0.35))
			branch_lat.lpo[k][pi][1] = math.ln(f32(0.33))
			branch_lat.lpo[k][pi][2] = math.ln(f32(0.32))
		}
	}
	branch_tree: DFlash2_Tree
	dflash2_build_tree(&branch_lat, 7, nil, 4, &branch_tree)
	dflash2_check_tree_invariants(t, &branch_tree, 4, 3)
	testing.expect_value(t, branch_tree.count, 5)
	// First 3 added nodes must all be depth-1 siblings under anchor 0.
	testing.expect_value(t, branch_tree.parent[1], i32(0))
	testing.expect_value(t, branch_tree.parent[2], i32(0))
	testing.expect_value(t, branch_tree.parent[3], i32(0))
	testing.expect_value(t, branch_tree.depth[4], i32(2))
	testing.expect_value(t, branch_tree.parent[4], i32(1))

	// max_nodes clamping to 0 and to DFLASH2_MAX_TREE_NODES.
	empty_tree: DFlash2_Tree
	dflash2_build_tree(&branch_lat, 7, nil, 0, &empty_tree)
	dflash2_check_tree_invariants(t, &empty_tree, 0, 3)
	testing.expect_value(t, empty_tree.count, 1)

	capped_tree: DFlash2_Tree
	dflash2_build_tree(&chain_lat, 7, nil, 1000, &capped_tree)
	dflash2_check_tree_invariants(t, &capped_tree, DFLASH2_MAX_TREE_NODES, 5)
}

@(private)
dflash2_make_branching_test_tree :: proc() -> DFlash2_Tree {
	// Root 0 (tok 100)
	//   -> node 1 (tok 1) -> node 4 (tok 2), node 5 (tok 3)
	//   -> node 2 (tok 2) -> node 6 (tok 0), node 7 (tok 4)
	//   -> node 3 (tok 3)
	tree: DFlash2_Tree
	for i in 0 ..< DFLASH2_MAX_TREE_ROWS {
		tree.child_head[i] = -1
		tree.child_next[i] = -1
	}
	tree.count = 8
	tree.tokens[0] = 100
	tree.parent[0] = -1
	tree.depth[0] = 0
	tree.anc_mask[0] = 1

	edges := [7][2]i32{
		{0, 1}, // node 1: tok 1
		{0, 2}, // node 2: tok 2
		{0, 3}, // node 3: tok 3
		{1, 2}, // node 4: tok 2
		{1, 3}, // node 5: tok 3
		{2, 0}, // node 6: tok 0
		{2, 4}, // node 7: tok 4
	}
	tail: [DFLASH2_MAX_TREE_ROWS]i32
	for i in 0 ..< DFLASH2_MAX_TREE_ROWS {
		tail[i] = -1
	}
	for e, idx in edges {
		n := i32(idx + 1)
		p := e[0]
		tree.tokens[n] = e[1]
		tree.parent[n] = p
		tree.depth[n] = tree.depth[p] + 1
		tree.anc_mask[n] = tree.anc_mask[p] | (u64(1) << u64(n))
		if tree.child_head[p] < 0 {
			tree.child_head[p] = n
		} else {
			tree.child_next[tail[p]] = n
		}
		tail[p] = n
	}
	return tree
}

@(test)
test_dflash2_verify_tree_greedy_cases :: proc(t: ^testing.T) {
	tree := dflash2_make_branching_test_tree()
	dflash2_check_tree_invariants(t, &tree, 7, 2)

	// Branching acceptance down second child to leaf node 7 (path 0 -> 2 -> 7).
	am_branch := [8]i32{2, 5, 4, 5, 5, 5, 5, 6}
	res := dflash2_verify_tree_greedy(&tree, am_branch[:])
	testing.expect_value(t, res.accepted_count, 2)
	testing.expect_value(t, res.path_nodes[0], i32(0))
	testing.expect_value(t, res.path_nodes[1], i32(2))
	testing.expect_value(t, res.path_nodes[2], i32(7))
	testing.expect_value(t, res.accepted_tokens[0], i32(2))
	testing.expect_value(t, res.accepted_tokens[1], i32(4))
	testing.expect_value(t, res.bonus_token, i32(6))

	// Depth-1 leaf acceptance (path 0 -> 3).
	am_leaf := [8]i32{3, 0, 0, 7, 0, 0, 0, 0}
	res = dflash2_verify_tree_greedy(&tree, am_leaf[:])
	testing.expect_value(t, res.accepted_count, 1)
	testing.expect_value(t, res.path_nodes[1], i32(3))
	testing.expect_value(t, res.accepted_tokens[0], i32(3))
	testing.expect_value(t, res.bonus_token, i32(7))

	// Full rejection at root.
	am_reject := [8]i32{5, 0, 0, 0, 0, 0, 0, 0}
	res = dflash2_verify_tree_greedy(&tree, am_reject[:])
	testing.expect_value(t, res.accepted_count, 0)
	testing.expect_value(t, res.path_nodes[0], i32(0))
	testing.expect_value(t, res.bonus_token, i32(5))

	// Greedy parity: dflash2_verify_tree_sampled with temp=0, repeat_penalty=1.0
	// matches dflash2_verify_tree_greedy identically.
	vocab :: 8
	logits: [8 * vocab]f32
	for node in 0 ..< 8 {
		for tok in 0 ..< vocab {
			logits[node * vocab + tok] = -1.0
		}
		logits[node * vocab + int(am_branch[node])] = 5.0
	}
	sampler, err := sampler_init({temp = 0, repeat_penalty = 1.0, seed = 123}, vocab)
	if !testing.expectf(t, err == nil, "sampler_init: %v", err) {
		return
	}
	defer sampler_destroy(&sampler)
	sres := dflash2_verify_tree_sampled(&tree, logits[:], vocab, nil, &sampler)
	gres := dflash2_verify_tree_greedy(&tree, am_branch[:])
	testing.expect_value(t, sres.accepted_count, gres.accepted_count)
	testing.expect_value(t, sres.bonus_token, gres.bonus_token)
	testing.expect(t, slice.equal(sres.path_nodes[:sres.accepted_count + 1], gres.path_nodes[:gres.accepted_count + 1]))
	testing.expect(t, slice.equal(sres.accepted_tokens[:sres.accepted_count], gres.accepted_tokens[:gres.accepted_count]))
}

@(test)
test_dflash2_verify_tree_sampled_statistical_parity :: proc(t: ^testing.T) {
	vocab :: 8
	trials :: 40000
	tree := dflash2_make_branching_test_tree()
	params := Sampler_Params{
		temp           = 0.8,
		top_k          = 5,
		top_p          = 0.9,
		repeat_penalty = 1.25,
		repeat_last_n  = 16,
		seed           = 0xD71A_5402,
	}
	history := []i32{1, 4, 2}

	// Distinct logits per node so depth-0, depth-1, and depth-2 conditional
	// distributions are all non-trivial and interact with repeat_penalty.
	target_logits := [8 * vocab]f32{
		// node 0 (root)
		1.2, 2.3, 1.9, 1.5, 0.8, 1.0, 0.4, -0.5,
		// node 1 (after tok 1)
		0.7, 1.0, 2.4, 2.1, 1.3, 1.1, 0.2, 0.0,
		// node 2 (after tok 2)
		2.2, 0.9, 1.1, 1.4, 2.0, 0.6, 0.3, -0.2,
		// node 3 (after tok 3)
		1.5, 1.5, 1.0, 0.5, 2.1, 1.8, 0.0, 0.1,
		// node 4 (after 1, 2)
		1.8, 0.4, 0.9, 2.3, 1.2, 1.7, 0.6, -0.3,
		// node 5 (after 1, 3)
		0.5, 1.1, 2.2, 0.7, 1.6, 1.9, 1.0, 0.2,
		// node 6 (after 2, 0)
		0.9, 2.0, 1.4, 1.8, 1.1, 0.8, 1.5, 0.3,
		// node 7 (after 2, 4)
		2.1, 1.3, 0.8, 1.6, 0.6, 1.9, 1.2, 0.1,
	}

	ref_sampler, ref_err := sampler_init(params, vocab)
	if !testing.expectf(t, ref_err == nil, "sampler_init ref: %v", ref_err) {
		return
	}
	defer sampler_destroy(&ref_sampler)

	tree_sampler, tree_err := sampler_init(params, vocab)
	if !testing.expectf(t, tree_err == nil, "sampler_init tree: %v", tree_err) {
		return
	}
	defer sampler_destroy(&tree_sampler)

	// Marginal t0 and conditional t1|t0=1, t1|t0=2, t2|(t0,t1)=(1,2), (2,0).
	got_t0: [vocab]int
	want_t0: [vocab]f64
	got_t1_1: [vocab]int
	want_t1_1: [vocab]f64
	got_t1_2: [vocab]int
	want_t1_2: [vocab]f64
	got_t2_12: [vocab]int
	want_t2_12: [vocab]f64

	// Exact target probabilities computed via sampler_build_dist (same as sample).
	p0 := sampler_build_dist(&ref_sampler, target_logits[0:vocab], history)
	for c in p0 {
		want_t0[c.index] = c.weight
	}
	p1 := sampler_build_dist(&ref_sampler, target_logits[vocab:2 * vocab], history, []i32{1})
	for c in p1 {
		want_t1_1[c.index] = c.weight
	}
	p2 := sampler_build_dist(&ref_sampler, target_logits[2 * vocab:3 * vocab], history, []i32{2})
	for c in p2 {
		want_t1_2[c.index] = c.weight
	}
	p12 := sampler_build_dist(&ref_sampler, target_logits[4 * vocab:5 * vocab], history, []i32{1, 2})
	for c in p12 {
		want_t2_12[c.index] = c.weight
	}

	// Also verify plain `sample` matches `want_t0` (sanity cross-check).
	plain_t0: [vocab]int
	scratch: [vocab]f32
	for _ in 0 ..< trials {
		copy(scratch[:], target_logits[0:vocab])
		tok := sample(&ref_sampler, scratch[:], history)
		plain_t0[tok] += 1
	}

	n_t1_1 := 0
	n_t1_2 := 0
	n_t2_12 := 0
	for _ in 0 ..< trials {
		res := dflash2_verify_tree_sampled(&tree, target_logits[:], vocab, history, &tree_sampler)
		t0 := res.bonus_token if res.accepted_count == 0 else res.accepted_tokens[0]
		got_t0[t0] += 1
		if res.accepted_count >= 1 {
			t1 := res.bonus_token if res.accepted_count == 1 else res.accepted_tokens[1]
			if res.accepted_tokens[0] == 1 {
				got_t1_1[t1] += 1
				n_t1_1 += 1
			} else if res.accepted_tokens[0] == 2 {
				got_t1_2[t1] += 1
				n_t1_2 += 1
			}
		}
		if res.accepted_count == 2 && res.accepted_tokens[0] == 1 && res.accepted_tokens[1] == 2 {
			got_t2_12[res.bonus_token] += 1
			n_t2_12 += 1
		}
	}

	dflash2_expect_dist_match(t, "t0 vs exact", got_t0[:], trials, want_t0[:], 0.012, 25.0)
	dflash2_expect_dist_match(t, "plain sample t0 vs exact", plain_t0[:], trials, want_t0[:], 0.012, 25.0)
	testing.expectf(t, n_t1_1 > 5000, "expected enough t1|t0=1 trials, got %d", n_t1_1)
	testing.expectf(t, n_t1_2 > 5000, "expected enough t1|t0=2 trials, got %d", n_t1_2)
	testing.expectf(t, n_t2_12 > 1500, "expected enough t2|(1,2) trials, got %d", n_t2_12)
	dflash2_expect_dist_match(t, "t1|t0=1 vs exact", got_t1_1[:], n_t1_1, want_t1_1[:], 0.02, 25.0)
	dflash2_expect_dist_match(t, "t1|t0=2 vs exact", got_t1_2[:], n_t1_2, want_t1_2[:], 0.02, 25.0)
	dflash2_expect_dist_match(t, "t2|(1,2) vs exact", got_t2_12[:], n_t2_12, want_t2_12[:], 0.03, 25.0)
}

@(private)
dflash2_expect_dist_match :: proc(
	t: ^testing.T,
	label: string,
	counts: []int,
	total: int,
	want: []f64,
	max_tvd: f64,
	max_chi2: f64,
) {
	tvd: f64 = 0
	chi2: f64 = 0
	for c, i in counts {
		p := want[i]
		if p == 0 {
			testing.expectf(t, c == 0, "%s: zero-probability token %d appeared %d times", label, i, c)
			continue
		}
		obs := f64(c) / f64(total)
		tvd += 0.5 * math.abs(obs - p)
		expected := p * f64(total)
		diff := f64(c) - expected
		chi2 += (diff * diff) / expected
	}
	testing.expectf(t, tvd <= max_tvd, "%s TVD %v > %v", label, tvd, max_tvd)
	testing.expectf(t, chi2 <= max_chi2, "%s chi2 %v > %v", label, chi2, max_chi2)
}

@(test)
test_dflash2_zero_allocations :: proc(t: ^testing.T) {
	vocab :: 8
	tree := dflash2_make_branching_test_tree()
	logits: [8 * vocab]f32
	for i in 0 ..< len(logits) {
		logits[i] = f32((i * 37) % 11) * 0.25
	}
	history := []i32{1, 2, 3}

	sampler, err := sampler_init({temp = 0.8, top_k = 5, top_p = 0.9, repeat_penalty = 1.25, repeat_last_n = 8, seed = 42}, vocab)
	if !testing.expectf(t, err == nil, "sampler_init: %v", err) {
		return
	}
	defer sampler_destroy(&sampler)

	lat: DFlash2_Lattice
	lat.pred_tokens = 3
	lat.top_k = 3
	for k in 0 ..< 3 {
		for c in 0 ..< 3 {
			lat.cand[k][c] = i32(c)
		}
		for pi in 0 ..< 3 {
			for c in 0 ..< 3 {
				lat.lpo[k][pi][c] = -f32(c + 1) * 0.5
			}
		}
	}

	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)

	prev_alloc := context.allocator
	context.allocator = mem.tracking_allocator(&track)
	defer context.allocator = prev_alloc

	built: DFlash2_Tree
	dflash2_build_tree(&lat, 0, nil, 15, &built)
	_ = dflash2_verify_tree_sampled(&tree, logits[:], vocab, history, &sampler)
	_ = dflash2_verify_tree_greedy(&tree, []i32{1, 2, 3, 4, 5, 6, 7, 0})

	testing.expect_value(t, track.total_allocation_count, 0)
	testing.expect_value(t, len(track.allocation_map), 0)
}

@(private)
dflash2_synthetic_tensor :: proc(
	file: ^gguf.File,
	buf: ^[dynamic]u8,
	name: string,
	dtype: gguf.GGML_Type,
	dims: [4]u64,
	n_dims: u32,
	nbytes: int,
) {
	offset := u64(len(buf^))
	resize(buf, len(buf^) + nbytes)
	file.tensor_index[name] = u32(len(file.tensors))
	append(&file.tensors, gguf.Tensor{
		name   = name,
		dims   = dims,
		n_dims = n_dims,
		type   = dtype,
		shard  = 0,
		offset = offset,
		nbytes = u64(nbytes),
	})
}

@(test)
test_dflash2_weights_load_and_validation :: proc(t: ^testing.T) {
	// Synthetic target: 24 layers, emb=32, vocab=64 (BF16/Q8_0/F32 mix preserved).
	emb :: 32
	ff :: 64
	vocab :: 64
	rank :: 32
	head_count :: 4
	head_count_kv :: 2
	key_len :: 8
	val_len :: 8
	conv_k :: 2
	conv_g :: 16
	conv_proj_dim :: 2 * conv_k * (emb / conv_g)
	conv_base_elems :: 2 * conv_k * emb
	block_count :: 2
	n_taps :: 2

	target_file: gguf.File
	target_file.kv_index = make(map[string]int, context.temp_allocator)
	target_file.kvs = make([dynamic]gguf.KV, context.temp_allocator)
	target_kv := gguf.KV{key = "tokenizer.ggml.padding_token_id", value = u32(7)}
	target_file.kv_index[target_kv.key] = 0
	append(&target_file.kvs, target_kv)

	emb_bytes := make([]u8, vocab * emb * size_of(u16), context.temp_allocator)
	target := LFM3_Weights{
		cfg = {
			block_count      = 24,
			embedding_length = emb,
			vocab_size       = vocab,
		},
		file       = &target_file,
		token_embd = {data = emb_bytes, dtype = .BF16, rows = vocab, cols = emb},
		output     = {data = emb_bytes, dtype = .BF16, rows = vocab, cols = emb},
	}

	build_draft :: proc(
		taps: []i32,
		use_weight_suffix_for_conv_base: bool,
		include_mask_token: bool,
	) -> (file: gguf.File, backing: [dynamic]u8) {
		file.kv_index = make(map[string]int, context.temp_allocator)
		file.kvs = make([dynamic]gguf.KV, context.temp_allocator)
		file.tensor_index = make(map[string]u32, context.temp_allocator)
		file.tensors = make([dynamic]gguf.Tensor, context.temp_allocator)

		kvs := []gguf.KV{
			{"general.architecture", "dflash"},
			{"dflash.block_count", u32(block_count)},
			{"dflash.context_length", u32(1024)},
			{"dflash.embedding_length", u32(emb)},
			{"dflash.feed_forward_length", u32(ff)},
			{"dflash.attention.head_count", u32(head_count)},
			{"dflash.attention.head_count_kv", u32(head_count_kv)},
			{"dflash.attention.key_length", u32(key_len)},
			{"dflash.attention.value_length", u32(val_len)},
			{"dflash.attention.layer_norm_rms_epsilon", f32(1e-5)},
			{"dflash.rope.freq_base", f32(1e6)},
			{"dflash.block_size", u32(16)},
			{"dflash.conv_kernel_size", u32(conv_k)},
			{"dflash.conv_group_size", u32(conv_g)},
			{"dflash.selector_rank", u32(rank)},
			{"dflash.selector_top_k", u32(8)},
			{"dflash.target_layers", gguf.Array{elem = .I32, count = u64(len(taps)), data = taps}},
		}
		for kv in kvs {
			file.kv_index[kv.key] = len(file.kvs)
			append(&file.kvs, kv)
		}
		if include_mask_token {
			kv := gguf.KV{key = "tokenizer.ggml.mask_token_id", value = u32(13)}
			file.kv_index[kv.key] = len(file.kvs)
			append(&file.kvs, kv)
		}

		backing = make([dynamic]u8, context.temp_allocator)
		dflash2_synthetic_tensor(&file, &backing, "fc.weight", .F32, {u64(n_taps * emb), u64(emb), 0, 0}, 2, n_taps * emb * emb * 4)
		dflash2_synthetic_tensor(&file, &backing, "enc.output_norm.weight", .F32, {u64(emb), 0, 0, 0}, 1, emb * 4)
		dflash2_synthetic_tensor(&file, &backing, "output_norm.weight", .F32, {u64(emb), 0, 0, 0}, 1, emb * 4)
		dflash2_synthetic_tensor(&file, &backing, "selector_hidden.weight", .BF16, {u64(emb), u64(rank), 0, 0}, 2, rank * emb * 2)
		// Native Q8_0 (34 bytes per 32 elems) and BF16 codebooks preserved as-is.
		dflash2_synthetic_tensor(&file, &backing, "selector_predecessor.weight", .Q8_0, {u64(rank), u64(vocab), 0, 0}, 2, vocab * 34)
		dflash2_synthetic_tensor(&file, &backing, "selector_successor.weight", .BF16, {u64(rank), u64(vocab), 0, 0}, 2, vocab * rank * 2)

		q_dim :: head_count * key_len
		kv_dim :: head_count_kv * key_len
		suffix := ".weight" if use_weight_suffix_for_conv_base else ""
		for i in 0 ..< block_count {
			p := i == 0 ? "blk.0." : "blk.1."
			join :: proc(prefix, name: string) -> string {
				buf := make([]u8, len(prefix) + len(name), context.temp_allocator)
				copy(buf, prefix)
				copy(buf[len(prefix):], name)
				return string(buf)
			}
			dflash2_synthetic_tensor(&file, &backing, join(p, "attn_norm.weight"), .F32, {u64(emb), 0, 0, 0}, 1, emb * 4)
			dflash2_synthetic_tensor(&file, &backing, join(p, "ffn_norm.weight"), .F32, {u64(emb), 0, 0, 0}, 1, emb * 4)
			dflash2_synthetic_tensor(&file, &backing, join(p, "attn_q.weight"), .F16, {u64(emb), u64(q_dim), 0, 0}, 2, q_dim * emb * 2)
			dflash2_synthetic_tensor(&file, &backing, join(p, "attn_k.weight"), .F16, {u64(emb), u64(kv_dim), 0, 0}, 2, kv_dim * emb * 2)
			dflash2_synthetic_tensor(&file, &backing, join(p, "attn_v.weight"), .F16, {u64(emb), u64(kv_dim), 0, 0}, 2, kv_dim * emb * 2)
			dflash2_synthetic_tensor(&file, &backing, join(p, "attn_output.weight"), .F16, {u64(q_dim), u64(emb), 0, 0}, 2, emb * q_dim * 2)
			dflash2_synthetic_tensor(&file, &backing, join(p, "attn_q_norm.weight"), .F32, {u64(key_len), 0, 0, 0}, 1, key_len * 4)
			dflash2_synthetic_tensor(&file, &backing, join(p, "attn_k_norm.weight"), .F32, {u64(key_len), 0, 0, 0}, 1, key_len * 4)
			dflash2_synthetic_tensor(&file, &backing, join(p, "ffn_gate.weight"), .Q8_0, {u64(emb), u64(ff), 0, 0}, 2, ff * 34)
			dflash2_synthetic_tensor(&file, &backing, join(p, "ffn_up.weight"), .Q8_0, {u64(emb), u64(ff), 0, 0}, 2, ff * 34)
			dflash2_synthetic_tensor(&file, &backing, join(p, "ffn_down.weight"), .Q8_0, {u64(ff), u64(emb), 0, 0}, 2, emb * 68)
			dflash2_synthetic_tensor(&file, &backing, join(p, "attn_conv_proj.weight"), .F32, {u64(emb), u64(conv_proj_dim), 0, 0}, 2, conv_proj_dim * emb * 4)
			dflash2_synthetic_tensor(&file, &backing, join(p, join("attn_conv_base", suffix)), .F32, {u64(emb), u64(conv_k), 2, 0}, 3, conv_base_elems * 4)
			dflash2_synthetic_tensor(&file, &backing, join(p, "ffn_conv_proj.weight"), .F32, {u64(emb), u64(conv_proj_dim), 0, 0}, 2, conv_proj_dim * emb * 4)
			dflash2_synthetic_tensor(&file, &backing, join(p, join("ffn_conv_base", suffix)), .F32, {u64(emb), u64(conv_k), 2, 0}, 3, conv_base_elems * 4)
		}

		file.shards = make([dynamic]gguf.Shard, context.temp_allocator)
		append(&file.shards, gguf.Shard{mapped = backing[:]})
		return
	}

	// Case 1: bare conv_base, explicit mask_token_id, 1-based [3, 23] -> 0-based [2, 22].
	file1, _ := build_draft([]i32{3, 23}, false, true)
	w1, fail1 := dflash2_weights_load(&file1, &target)
	testing.expectf(t, fail1 == "", "unexpected load failure: %s", fail1)
	defer dflash2_weights_destroy(&w1)
	testing.expect(t, slice.equal(w1.cfg.target_layer_ids, []i32{2, 22}))
	testing.expect_value(t, w1.cfg.mask_token_id, i32(13))
	testing.expect_value(t, w1.selector_predecessor.dtype, .Q8_0)
	testing.expect_value(t, w1.selector_successor.dtype, .BF16)
	testing.expect_value(t, w1.layers[0].attn_q.dtype, .F16)
	testing.expect_value(t, w1.layers[0].ffn_gate.dtype, .Q8_0)
	testing.expect_value(t, raw_data(w1.token_embd.data), raw_data(target.token_embd.data))
	testing.expect_value(t, raw_data(w1.output.data), raw_data(target.output.data))

	// Case 2: conv_base.weight suffix, mask_token_id falls back to target padding_token_id (7).
	file2, _ := build_draft([]i32{1, 24}, true, false)
	w2, fail2 := dflash2_weights_load(&file2, &target)
	testing.expectf(t, fail2 == "", "unexpected load failure: %s", fail2)
	defer dflash2_weights_destroy(&w2)
	testing.expect(t, slice.equal(w2.cfg.target_layer_ids, []i32{0, 23}))
	testing.expect_value(t, w2.cfg.mask_token_id, i32(7))

	// Case 3: out-of-range 1-based target_layers (0 -> -1, 25 -> 24) must fail cleanly.
	file_low, _ := build_draft([]i32{0, 3}, false, true)
	_, fail_low := dflash2_weights_load(&file_low, &target)
	testing.expect(t, fail_low != "", "expected error for target_layers entry 0")

	file_high, _ := build_draft([]i32{3, 25}, false, true)
	_, fail_high := dflash2_weights_load(&file_high, &target)
	testing.expect(t, fail_high != "", "expected error for target_layers entry 25")

	// Double destroy is a safe no-op.
	dflash2_weights_destroy(&w1)
	dflash2_weights_destroy(&w1)
}
