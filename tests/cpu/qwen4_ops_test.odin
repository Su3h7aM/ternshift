package cpu

import "core:math"
import "core:testing"

@(private)
qwen4_expect_close :: proc(t: ^testing.T, got, want: []f32, tol: f32, label: string) {
	if len(got) < len(want) {
		testing.expectf(t, false, "%s: got %d values, want %d", label, len(got), len(want))
		return
	}
	for i in 0..<len(want) {
		diff := math.abs(got[i]-want[i])
		if diff > tol*(1.0+math.abs(want[i])) {
			testing.expectf(t, false, "%s[%d]: got %v, want %v", label, i, got[i], want[i])
			return
		}
	}
}

@(private)
qwen4_test_silu :: proc(x: f32) -> f32 {
	return x/(1.0+math.exp_f32(-x))
}

@(private)
qwen4_test_sigmoid :: proc(x: f32) -> f32 {
	return 1.0/(1.0+math.exp_f32(-x))
}

@(private)
qwen4_test_mat_weight :: proc(values: []f32, rows, cols: int) -> Mat_Weight {
	return Mat_Weight{data = pack_bytes(values), dtype = .F32, rows = rows, cols = cols}
}

@(test)
qwen4_imrope_section_limits :: proc(t: ^testing.T) {
	// ggml IMROPE with sections {4,1,1,0}: sectors 0 and 3 are time, 1 height,
	// 2 width, and 4 and 5 fall past the height/width limits to the extra axis.
	values := [12]f32{1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0}
	qwen4_rope_imrope(values[:], {2, 5, 9, 7}, 1, 12, 12, {4, 1, 1, 0}, 1)
	for angle, pair in ([6]f32{2, 5, 9, 2, 7, 7}) {
		testing.expect_value(t, values[pair], math.cos_f32(angle))
		testing.expect_value(t, values[pair+6], math.sin_f32(angle))
	}

	// Sections {1,2,2,1} total 6, so pairs 6 and 7 wrap to sectors 0 and 1, and
	// sector 3 is past the time limit 3*1 and takes the extra axis.
	wrapped: [16]f32
	for i in 0..<8 {
		wrapped[i] = 1
	}
	qwen4_rope_imrope(wrapped[:], {2, 5, 9, 7}, 1, 16, 16, {1, 2, 2, 1}, 1)
	for angle, pair in ([8]f32{2, 5, 9, 7, 5, 9, 2, 5}) {
		testing.expect_value(t, wrapped[pair], math.cos_f32(angle))
		testing.expect_value(t, wrapped[pair+8], math.sin_f32(angle))
	}

	axes := [8]int{0, 1, 2, 3, 1, 2, 0, 1}
	for want, pair in axes {
		testing.expect_value(t, qwen4_imrope_axis(pair, {1, 2, 2, 1}), want)
	}
	// Text positions are equal on every axis and reduce to NEOX; an extra-axis
	// position that some pair reads breaks the reduction.
	testing.expect(t, qwen4_imrope_is_neox({4, 4, 4, 4}, 16, {1, 2, 2, 1}))
	testing.expect(t, !qwen4_imrope_is_neox({4, 4, 4, 0}, 16, {1, 2, 2, 1}))
	testing.expect(t, qwen4_imrope_is_neox({4, 4, 4, 0}, 64, {11, 11, 10, 0}))
}

@(test)
qwen4_qsa_projection_pool_score_topk_and_mask :: proc(t: ^testing.T) {
	query_weight_values := []f32{
		1, 0, 0,
		0, 1, 0,
		0, 0, 1,
		1, 1, 1,
	}
	query_weight := qwen4_test_mat_weight(query_weight_values, 4, 3)
	defer delete(query_weight.data)
	key_weight_values := []f32{1, 0, 0, 0, 1, 0}
	key_weight := qwen4_test_mat_weight(key_weight_values, 2, 3)
	defer delete(key_weight.data)
	mat_scratch: Scratch
	err := scratch_init(&mat_scratch, 3)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&mat_scratch)
	input := []f32{1, 2, 3}
	query := make([]f32, 4)
	defer delete(query)
	query_norm := []f32{1, 1, 1, 1}
	qwen4_qsa_project_query(query, input, query_norm, query_weight, {3, 3, 3, 0}, 1, 4, 4, {1, 1, 0, 0}, 1e7, 1e-5, &mat_scratch)
	query_ref := []f32{1, 2, 3, 6}
	sum := f32(0)
	for value in query_ref {
		sum += value*value
	}
	scale := 1.0/math.sqrt_f32(sum/4+1e-5)
	for &value in query_ref {
		value *= scale
	}
	rope_neox_heads(query_ref, 3, 1, 4, 4, 1e7)
	qwen4_expect_close(t, query, query_ref, 2e-6, "QSA projected normalized query")
	key := make([]f32, 2)
	defer delete(key)
	qwen4_qsa_project_key(key, input, key_weight, &mat_scratch)
	qwen4_expect_close(t, key, []f32{1, 2}, 0, "QSA projected key")

	kpool :: 4
	head_dim :: 2
	raw_keys := make([]f32, 2*kpool*head_dim)
	defer delete(raw_keys)
	for member in 0..<kpool {
		raw_keys[member*head_dim] = 1
		raw_keys[member*head_dim+1] = 0
		raw_keys[kpool*head_dim+member*head_dim] = 0
		raw_keys[kpool*head_dim+member*head_dim+1] = 1
	}
	positions := []int{2, 2, 2, 2, 5, 5, 5, 5}
	pooled := make([]f32, 2*head_dim)
	defer delete(pooled)
	qwen4_qsa_pool_keys(pooled, raw_keys, []f32{1, 1}, positions, 2, kpool, head_dim, 2, {1, 0, 0, 0}, 1e7, 1e-5)
	for pool in 0..<2 {
		position := f32(positions[pool*kpool])
		theta := position
		cos_theta := math.cos_f32(theta)
		sin_theta := math.sin_f32(theta)
		want0 := pool == 0 ? 1.4142135*cos_theta : -1.4142135*sin_theta
		want1 := pool == 0 ? 1.4142135*sin_theta : 1.4142135*cos_theta
		testing.expectf(t, math.abs(pooled[pool*head_dim]-want0) < 2e-3, "QSA pool first coordinate %d", pool)
		testing.expectf(t, math.abs(pooled[pool*head_dim+1]-want1) < 2e-3, "QSA pool second coordinate %d", pool)
	}

	queries := []f32{1, 0, 0, 1}
	pool_keys := []f32{0.2, 0, 0.5, 0.5, -1, 0, 0, 2}
	visible_mask := []bool{true, true, false, true}
	scores := make([]f32, 4)
	defer delete(scores)
	qwen4_qsa_scores(scores, queries, pool_keys, visible_mask, 4, 2, 2)
	scale_score := 1.0/math.sqrt_f32(2)
	want_scores := []f32{0.2*scale_score, scale_score, -math.INF_F32, 2*scale_score}
	qwen4_expect_close(t, scores, want_scores, 1e-6, "QSA rectified pool scores")
	selected := make([]int, 4)
	defer delete(selected)
	working_scores := make([]f32, 4)
	defer delete(working_scores)
	count := qwen4_qsa_select_pools(selected, scores, working_scores, visible_mask, 4, 8, kpool)
	testing.expect_value(t, count, 2)
	testing.expect_value(t, selected[0], 3)
	testing.expect_value(t, selected[1], 1)
	members := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
	tail := []int{16, 17, 18, 99}
	mask := make([]bool, 19)
	defer delete(mask)
	qwen4_qsa_build_mask(mask, selected[:count], members, tail, len(mask), kpool)
	for i in 0..<19 {
		want := (i >= 4 && i < 8) || (i >= 12 && i < 16) || (i >= 16 && i < 19)
		testing.expectf(t, mask[i] == want, "QSA mask cell %d got %v want %v", i, mask[i], want)
	}
}

@(test)
qwen4_ple_signed_sqrt_gate_dilated_conv_and_residual :: proc(t: ^testing.T) {
	streams :: 4
	width :: 2
	flat_width :: streams*width
	key := []f32{1, -1, 0.5, 1, -0.5, 1.5, 2, 0.25}
	query := []f32{0.5, -0.5, -1, 0.5, 0.25, -0.5, -2, 1}
	value := []f32{2, -3}
	weight := []f32{1, 1, 1, 1, 1, 1, 1, 1}
	key_norm := make([]f32, flat_width)
	defer delete(key_norm)
	query_norm := make([]f32, flat_width)
	defer delete(query_norm)
	gated := make([]f32, flat_width)
	defer delete(gated)
	gates := make([]f32, streams)
	defer delete(gates)
	qwen4_ple_gate_values(gated, gates, key, query, value, weight, weight, key_norm, query_norm, streams, width, 1e-5)
	for stream in 0..<streams {
		base := stream*width
		key_sum := key[base]*key[base]+key[base+1]*key[base+1]
		query_sum := query[base]*query[base]+query[base+1]*query[base+1]
		similarity := (key[base]*query[base]/math.sqrt_f32(key_sum/2+1e-5)/math.sqrt_f32(query_sum/2+1e-5) +
			key[base+1]*query[base+1]/math.sqrt_f32(key_sum/2+1e-5)/math.sqrt_f32(query_sum/2+1e-5))/math.sqrt_f32(2)
		signed_root := f32(0)
		if similarity != 0 {
			signed_root = math.sqrt_f32(max(math.abs(similarity), 1e-6))
			if similarity < 0 {
				signed_root = -signed_root
			}
		}
		gate := qwen4_test_sigmoid(signed_root)
		testing.expectf(t, math.abs(gates[stream]-gate) < 1e-6, "PLE gate %d", stream)
		for d in 0..<width {
			testing.expectf(t, math.abs(gated[base+d]-value[d]*gate) < 1e-6, "PLE gated value %d", base+d)
		}
	}

	kernel :: 4
	dilation :: 3
	history := make([]f32, (kernel-1)*dilation*flat_width)
	defer delete(history)
	for i in 0..<len(history) {
		history[i] = f32(i%13-6)*0.01
	}
	history_ref := make([]f32, len(history))
	defer delete(history_ref)
	copy(history_ref, history)
	conv_weight := make([]f32, flat_width*kernel)
	defer delete(conv_weight)
	for i in 0..<len(conv_weight) {
		conv_weight[i] = f32(i%7-3)*0.02
	}
	hidden := []f32{0.1, 0.2, -0.1, -0.2, 0.3, 0.4, -0.3, -0.4}
	norm_weight := []f32{1, 1, 1, 1, 1, 1, 1, 1}
	norm_scratch := make([]f32, flat_width)
	defer delete(norm_scratch)
	conv_scratch := make([]f32, flat_width)
	defer delete(conv_scratch)
	out := make([]f32, flat_width)
	defer delete(out)
	qwen4_ple_finish(out, hidden, gated, history, conv_weight, norm_weight, norm_scratch, conv_scratch, streams, width, kernel, dilation, 1e-5)

	norm_ref := make([]f32, flat_width)
	defer delete(norm_ref)
	for stream in 0..<streams {
		base := stream*width
		sum := gated[base]*gated[base]+gated[base+1]*gated[base+1]
		inv := 1.0/math.sqrt_f32(sum/2+1e-5)
		norm_ref[base] = gated[base]*inv
		norm_ref[base+1] = gated[base+1]*inv
	}
	out_ref := make([]f32, flat_width)
	defer delete(out_ref)
	for channel in 0..<flat_width {
		acc := norm_ref[channel]*conv_weight[channel*kernel+kernel-1]
		for tap in 0..<kernel-1 {
			acc += history_ref[tap*dilation*flat_width+channel]*conv_weight[channel*kernel+tap]
		}
		out_ref[channel] = hidden[channel]+gated[channel]+qwen4_test_silu(acc)
	}
	for tap in 0..<len(history)/flat_width-1 {
		for channel in 0..<flat_width {
			history_ref[tap*flat_width+channel] = history_ref[(tap+1)*flat_width+channel]
		}
	}
	last := len(history)/flat_width-1
	for channel in 0..<flat_width {
		history_ref[last*flat_width+channel] = norm_ref[channel]
	}
	qwen4_expect_close(t, out, out_ref, 2e-6, "PLE triple residual")
	qwen4_expect_close(t, history, history_ref, 0, "PLE dilation-3 nine-column history")
}

// qsa_select_reference is the original O(n*k) selection loop, kept verbatim as
// the oracle that the scan and radix paths must reproduce exactly.
@(private)
qsa_select_reference :: proc(
	selected: []int,
	scores, visible: []f32,
	visible_mask: []bool,
	n_pool, top_k, kpool: int,
) -> int {
	count := min(len(selected), min(n_pool, top_k/kpool))
	copy(visible[:n_pool], scores[:n_pool])
	for i in 0..<count {
		best_index := -1
		best_score := -math.INF_F32
		for pool in 0..<n_pool {
			if visible_mask != nil && !visible_mask[pool] {
				continue
			}
			if visible[pool] > best_score {
				best_score = visible[pool]
				best_index = pool
			}
		}
		if best_index < 0 || best_score == -math.INF_F32 {
			return i
		}
		selected[i] = best_index
		visible[best_index] = -math.INF_F32
	}
	return count
}

@(private)
qsa_select_next :: proc(state: ^u64) -> u64 {
	value := state^
	value ~= value << 13
	value ~= value >> 7
	value ~= value << 17
	state^ = value
	return value
}

// Fills scores from one of four families: uniform random values, ties around
// both zeros and small magnitudes, +-Inf and NaN only, and ties mixed with specials.
@(private)
qsa_select_fill_scores :: proc(scores: []f32, state: ^u64, family: int) {
	palette := [?]f32{
		0,
		transmute(f32)u32(0x8000_0000),
		1,
		-1,
		0.5,
		transmute(f32)u32(0x0000_0001),
		transmute(f32)u32(0x8000_0001),
		math.INF_F32,
		-math.INF_F32,
		transmute(f32)u32(0x7fc0_0000),
	}
	for &score in scores {
		next := qsa_select_next(state)
		switch family {
		case 0:
			score = f32(next>>40)/f32(1<<24)*2 - 1
		case 1:
			score = palette[next%7]
		case 2:
			score = palette[7+next%3]
		case:
			score = palette[next%u64(len(palette))]
		}
	}
}

// Visible masks: family 1 hides one pool in five, family 2 keeps one in sixteen.
@(private)
qsa_select_fill_mask :: proc(mask: []bool, state: ^u64, family: int) {
	for &visible in mask {
		next := qsa_select_next(state)
		if family == 1 {
			visible = next%5 != 0
		} else {
			visible = next%16 == 0
		}
	}
}

@(private)
qsa_select_check_case :: proc(t: ^testing.T, n_pool, family, mask_family, want_pools: int, seed: u64) {
	state := seed
	scores := make([]f32, n_pool)
	defer delete(scores)
	qsa_select_fill_scores(scores, &state, family)

	mask_storage := make([]bool, n_pool)
	defer delete(mask_storage)
	mask: []bool
	if mask_family != 0 {
		qsa_select_fill_mask(mask_storage, &state, mask_family)
		mask = mask_storage
	}

	top_k := want_pools*QWEN4_QSA_KPOOL
	want_selected := make([]int, want_pools)
	defer delete(want_selected)
	want_visible := make([]f32, n_pool)
	defer delete(want_visible)
	want_count := qsa_select_reference(want_selected, scores, want_visible, mask, n_pool, top_k, QWEN4_QSA_KPOOL)

	got_selected := make([]int, want_pools)
	defer delete(got_selected)
	got_visible := make([]f32, n_pool)
	defer delete(got_visible)
	got_count := qwen4_qsa_select_pools(got_selected, scores, got_visible, mask, n_pool, top_k, QWEN4_QSA_KPOOL)

	if !testing.expectf(t, got_count == want_count, "n_pool=%d family=%d mask=%d pools=%d: count %d, want %d", n_pool, family, mask_family, want_pools, got_count, want_count) {
		return
	}
	for i in 0 ..< want_count {
		if got_selected[i] != want_selected[i] {
			testing.expectf(t, false, "n_pool=%d family=%d mask=%d pools=%d: selected[%d] = %d, want %d", n_pool, family, mask_family, want_pools, i, got_selected[i], want_selected[i])
			return
		}
	}
	for i in 0 ..< n_pool {
		if transmute(u32)got_visible[i] != transmute(u32)want_visible[i] {
			testing.expectf(t, false, "n_pool=%d family=%d mask=%d pools=%d: visible[%d] bits differ", n_pool, family, mask_family, want_pools, i)
			return
		}
	}
}

@(test)
qwen4_qsa_select_pools_matches_reference_bit_for_bit :: proc(t: ^testing.T) {
	pool_counts := [?]int{0, 1, 63, 64, 65, 512, 4096, 8192}
	selection_pools := [?]int{1, 5, 32, 512}
	for n_pool, size_index in pool_counts {
		for family in 0 ..< 4 {
			for mask_family in 0 ..< 3 {
				for want_pools, want_index in selection_pools {
					seed := u64(0x2545_f491_4f6c_dd1d) + u64(size_index)*1009 + u64(family)*101 + u64(mask_family)*11 + u64(want_index)*3
					qsa_select_check_case(t, n_pool, family, mask_family, want_pools, seed)
				}
			}
		}
	}
}
