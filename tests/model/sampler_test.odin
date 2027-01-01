package model

import "core:fmt"
import "core:math"
import "core:net"
import "core:os"
import "core:slice"
import "core:strings"
import "core:testing"

// filled_sampler builds a sampler with `params` over `vocab_size` logits and
// registers its release with the test.
@(private)
filled_sampler :: proc(t: ^testing.T, params: Sampler_Params, vocab_size: int) -> (Sampler, bool) {
	sampler, err := sampler_init(params, vocab_size)
	if !testing.expectf(t, err == nil, "sampler_init: %v", err) {
		return {}, false
	}
	return sampler, true
}

// oracle_descending is the reference order for sampled candidates: logit first,
// then the lower token id. It is written without the sampler's comparator so the
// heap selection is checked against an independent rule.
@(private)
oracle_descending :: proc(a, b: Candidate) -> bool {
	if a.logit == b.logit {
		return a.index < b.index
	}
	return a.logit > b.logit
}

// oracle_top_k returns the token ids the top-k filter must keep, in the order a
// full descending sort of every finite candidate produces.
@(private)
oracle_top_k :: proc(logits: []f32, k: int, allocator := context.allocator) -> [dynamic]i32 {
	pool := make([dynamic]Candidate, 0, len(logits), allocator)
	defer delete(pool)
	for logit, index in logits {
		if math.is_nan(logit) || math.is_inf(logit) {
			continue
		}
		append(&pool, Candidate{logit = logit, index = i32(index)})
	}
	slice.sort_by(pool[:], oracle_descending)
	ids := make([dynamic]i32, 0, min(k, len(pool)), allocator)
	for candidate in pool[:min(k, len(pool))] {
		append(&ids, candidate.index)
	}
	return ids
}

@(test)
test_sampler_top_k_sampling_stays_inside_the_selection :: proc(t: ^testing.T) {
	logits := []f32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2}
	for k in ([]i32{1, 2, 3, 6, 11, 12, 40}) {
		params := Sampler_Params {
			temp  = 1.0,
			top_k = k,
			top_p = 0.001,
			seed  = 0x5A_5A,
		}
		sampler, ready := filled_sampler(t, params, len(logits))
		if !ready {
			return
		}
		want := oracle_top_k(logits, int(k))
		// A 0.1% nucleus keeps only the best candidate, so the draw reports it.
		testing.expectf(t, sample(&sampler, logits, nil) == want[0], "k=%d: best candidate differs", k)

		sampler.params.top_p = 1
		seen: [12]int
		for _ in 0 ..< 256 {
			token := sample(&sampler, logits, nil)
			testing.expectf(t, token >= 0 && int(token) < len(logits), "k=%d: token %d", k, token)
			seen[int(token)] += 1
		}
		reachable := 0
		for count, index in seen {
			if count > 0 {
				reachable += 1
			}
			inside := false
			for id in want {
				inside = inside || id == i32(index)
			}
			testing.expectf(t, (count > 0) == inside, "k=%d: token %d reachable %v", k, index, inside)
		}
		testing.expectf(t, reachable == len(want), "k=%d: %d reachable, want %d", k, reachable, len(want))
		delete(want)
		sampler_destroy(&sampler)
	}
}

@(test)
test_sampler_ignores_nonfinite_logits :: proc(t: ^testing.T) {
	logits := make([]f32, 96, context.temp_allocator)
	for &logit in logits {
		logit = -1000
	}
	logits[3] = 0.5
	logits[7] = 0.9
	logits[10] = math.nan_f32()
	logits[41] = math.inf_f32(-1)
	logits[70] = math.nan_f32()
	logits[85] = math.inf_f32(1)
	for params in ([]Sampler_Params{
		{temp = 0, top_k = 0, top_p = 1, seed = 1},
		{temp = 1, top_k = 2, top_p = 0.0001, seed = 1},
		{temp = 1, top_k = 0, top_p = 0.0001, seed = 1},
	}) {
		sampler, ready := filled_sampler(t, params, len(logits))
		if !ready {
			return
		}
		testing.expect_value(t, sample(&sampler, logits, nil), i32(7))
		sampler_destroy(&sampler)
	}
	nonfinite := []f32{math.nan_f32(), math.inf_f32(1), math.inf_f32(-1)}
	sampler, ready := filled_sampler(t, Sampler_Params{temp = 1, top_k = 2, top_p = 1, seed = 1}, len(nonfinite))
	if !ready {
		return
	}
	testing.expect_value(t, sample(&sampler, nonfinite, nil), i32(-1))
	sampler_destroy(&sampler)
}

@(private)
SAMPLER_TRACE_FIXTURE :: `package main

import "core:math"
import "core:os"
import model "repo:model"
import tracy "repo:tracy"

main :: proc() {
	when tracy.ENABLED {
		logits := make([]f32, 96, context.temp_allocator)
		for &logit in logits {
			logit = -1000
		}
		logits[7] = 0.9
		logits[10] = math.nan_f32()
		logits[41] = math.inf_f32(-1)
		logits[70] = math.nan_f32()
		logits[85] = math.inf_f32(1)
		for params in ([]model.Sampler_Params{
			{temp = 0, top_k = 0, top_p = 1, seed = 1},
			{temp = 1, top_k = 2, top_p = 0.0001, seed = 1},
			{temp = 1, top_k = 0, top_p = 0.0001, seed = 1},
		}) {
			sampler, err := model.sampler_init(params, len(logits))
			if err != nil {
				os.exit(2)
			}
			if model.sample(&sampler, logits, nil) != 7 {
				os.exit(3)
			}
			model.sampler_destroy(&sampler)
		}
		finite := []f32{0.1, 0.2, 0.9, 0.3}
		sampler, err := model.sampler_init({temp = 0, top_p = 1, seed = 1}, len(finite))
		if err != nil {
			os.exit(4)
		}
		if model.sample(&sampler, finite, nil) != 2 {
			os.exit(5)
		}
		model.sampler_destroy(&sampler)
		tracy.exit(0)
	}
}
`

@(test)
test_sampler_reports_nonfinite_logits_in_tracy :: proc(t: ^testing.T) {
	root :: #directory + "../../"
	capture :: root + "build/tracy/bin/tracy-capture"
	report :: root + "build/tracy/bin/tracy-report"
	if !os.exists(capture) || !os.exists(report) || !os.exists(root + "build/tracy/libTracyClient.a") {
		return
	}
	dir, dir_err := os.make_directory_temp("", "ternshift-sampler-trace-*", context.temp_allocator)
	if !testing.expect(t, dir_err == nil) {
		return
	}
	defer os.remove_all(dir)
	source := fmt.tprintf("%s/main.odin", dir)
	program := fmt.tprintf("%s/program", dir)
	trace := fmt.tprintf("%s/trace.tracy", dir)
	if !testing.expect(t, os.write_entire_file(source, SAMPLER_TRACE_FIXTURE) == nil) {
		return
	}
	build := []string{"odin", "build", source, "-file", "-collection:repo=" + root + "src",
		"-define:TERNSHIFT_TRACY=true", "-define:TERNSHIFT_RUNTIME_SHADERS=true", fmt.tprintf("-out:%s", program)}
	built, _, build_err, build_exec_err := os.process_exec({command = build}, context.temp_allocator)
	if !testing.expectf(t, build_exec_err == nil && built.success, "build: %v %s", build_exec_err, build_err) {
		return
	}
	socket, listen_err := net.listen_tcp({net.IP4_Loopback, 0})
	if !testing.expect(t, listen_err == nil) {
		return
	}
	endpoint, _ := net.bound_endpoint(socket)
	net.close(socket)
	port := fmt.tprint(endpoint.port)
	recorder, start_err := os.process_start({command = {"timeout", "-k", "5", "60", capture, "-o", trace, "-p", port}})
	if !testing.expect(t, start_err == nil) {
		return
	}
	env, _ := os.environ(context.temp_allocator)
	with_port := make([dynamic]string, context.temp_allocator)
	append(&with_port, ..env)
	append(&with_port, fmt.tprintf("TRACY_PORT=%s", port), "TRACY_NO_EXIT=1")
	ran, _, run_err, run_exec_err := os.process_exec({command = {"timeout", "30", program}, env = with_port[:]}, context.temp_allocator)
	wait_state, wait_err := os.process_wait(recorder)
	if !testing.expectf(t, run_exec_err == nil && ran.success && wait_err == nil && wait_state.success, "run: %v %s", run_exec_err, run_err) {
		return
	}
	zones_state, zones_out, _, zones_err := os.process_exec({command = {report, "zones", trace, "--name", "sample"}}, context.temp_allocator)
	zones := string(zones_out)
	if !testing.expectf(t, zones_err == nil && zones_state.success, "zones: %v %s", zones_err, zones) {
		return
	}
	for want in ([]string{
		"path=greedy n=96 kept=1 nonfinite=4",
		"path=topk n=96 kept=1 nonfinite=4",
		"path=full n=96 kept=1 nonfinite=4",
		"path=greedy n=4 kept=1\t",
	}) {
		testing.expectf(t, strings.contains(zones, want), "no %q in:\n%s", want, zones)
	}
	testing.expect_value(t, strings.count(zones, "nonfinite=4"), 3)
	summary_state, summary_out, _, summary_err := os.process_exec({command = {report, "summary", trace, "--json"}}, context.temp_allocator)
	summary := string(summary_out)
	if !testing.expectf(t, summary_err == nil && summary_state.success, "summary: %v %s", summary_err, summary) {
		return
	}
	testing.expectf(t, strings.contains(summary, `"nonfinite":{"count":12,"first_ms":`), "summary:\n%s", summary)
}

// oracle_token_repeated reports whether `id` is in `window`.
@(private)
oracle_token_repeated :: proc(id: i32, window: []i32) -> bool {
	for token in window {
		if token == id {
			return true
		}
	}
	return false
}

// oracle_build_dist is the scalar full-scan reference for one distribution.
@(private)
oracle_build_dist :: proc(
	params: Sampler_Params,
	logits: []f32,
	history, extra_prefix: []i32,
	vocab_ids: []i32,
) -> [dynamic]Candidate {
	window: [256]i32
	window_len := 0
	penalty := params.repeat_penalty
	repeat_active := penalty > 0 && penalty != 1 && !math.is_nan(penalty) && !math.is_inf(penalty) &&
		params.repeat_last_n != 0
	total_window := len(history) + len(extra_prefix)
	if repeat_active && total_window > 0 {
		start := 0
		if params.repeat_last_n > 0 && total_window > int(params.repeat_last_n) {
			start = total_window - int(params.repeat_last_n)
		}
		for i in start ..< total_window {
			token := history[i] if i < len(history) else extra_prefix[i-len(history)]
			if window_len < len(window) {
				window[window_len] = token
				window_len += 1
			}
		}
	}
	pool := make([dynamic]Candidate, 0, len(logits))
	for raw, index in logits {
		id := i32(index) if vocab_ids == nil else vocab_ids[index]
		logit := raw
		if repeat_active && oracle_token_repeated(id, window[:window_len]) {
			logit = logit/penalty if logit > 0 else logit*penalty
		}
		if math.is_nan(logit) || math.is_inf(logit) {
			continue
		}
		append(&pool, Candidate{logit = logit, index = id})
	}
	if len(pool) == 0 {
		return pool
	}
	slice.sort_by(pool[:], oracle_descending)
	if params.temp <= 0 || math.is_nan(params.temp) || math.is_inf(params.temp) {
		head := pool[0]
		clear(&pool)
		append(&pool, Candidate{logit = head.logit, index = head.index, weight = 1.0})
		return pool
	}
	limit := len(pool)
	if params.top_k > 0 {
		limit = min(limit, int(params.top_k))
	}
	scaled := 1.0 / f64(params.temp)
	peak := f64(pool[0].logit)
	total: f64 = 0
	for &candidate in pool[:limit] {
		candidate.weight = math.exp((f64(candidate.logit) - peak) * scaled)
		total += candidate.weight
	}
	cut := limit
	kept_total := total
	if params.top_p > 0 && params.top_p < 1 {
		threshold := f64(params.top_p) * total
		mass: f64 = 0
		for candidate, index in pool[:limit] {
			mass += candidate.weight
			if mass >= threshold {
				cut = index + 1
				kept_total = mass
				break
			}
		}
	}
	inv_total := 1.0 / kept_total
	for &candidate in pool[:cut] {
		candidate.weight *= inv_total
	}
	resize(&pool, cut)
	return pool
}

@(test)
test_sampler_distribution_matches_scalar_oracle :: proc(t: ^testing.T) {
	vocab := 160
	logits := make([]f32, vocab)
	defer delete(logits)
	state: u32 = 0x51A7_3301
	for &value, index in logits {
		state = state * 1664525 + 1013904223
		value = (f32(state >> 8) / f32(1 << 24) - 0.5) * 7.0
		if index == 3 {
			value = math.nan_f32()
		} else if index == 47 {
			value = math.inf_f32(1)
		} else if index == 96 {
			value = math.inf_f32(-1)
		} else if index == 129 || index == 130 || index == 131 {
			value = 2.5
		}
	}
	// Put the top values on both sides of SIMD block boundaries.
	logits[31] = 4.2
	logits[32] = 4.6
	logits[63] = 4.6
	logits[95] = 4.1
	logits[127] = 4.4
	logits[159] = 3.9
	history := []i32{32, 63, 63, 95, 7, 7, 127, -1, i32(vocab+9), 159, 32, 4}
	extra := []i32{63, 2, 4}
	ids := make([]i32, vocab)
	defer delete(ids)
	for &id, index in ids {
		id = i32((index*5 + 3) % (vocab+40))
	}
	params_list := []Sampler_Params{
		{temp = 0.9, top_k = 40, top_p = 0.95, repeat_penalty = 1.05, repeat_last_n = 64, seed = 1},
		{temp = 0, top_k = 40, top_p = 0.95, repeat_penalty = 1.05, repeat_last_n = 64, seed = 2},
		{temp = 0.9, top_k = 40, top_p = 0.95, repeat_penalty = 0.5, repeat_last_n = -1, seed = 3},
		{temp = 0, top_k = 40, top_p = 0.95, repeat_penalty = 0.5, repeat_last_n = 8, seed = 4},
		{temp = 0.9, top_k = 40, top_p = 0.95, repeat_penalty = 1.05, repeat_last_n = 64, seed = 5},
		{temp = 0.9, top_k = 97, top_p = 0.8, repeat_penalty = 1.0, repeat_last_n = 64, seed = 6},
	}
	for params, case_index in params_list {
		for use_ids in ([]bool{false, true}) {
			sampler, ready := filled_sampler(t, params, vocab)
			if !ready {
				return
			}
			mapped := ids[:] if use_ids else nil
			got := sampler_build_dist(&sampler, logits, history, extra, mapped)
			want := oracle_build_dist(params, logits, history, extra, mapped)
			label := fmt.tprintf("case %d ids=%v", case_index, use_ids)
			testing.expectf(t, len(got) == len(want), "%s: len %d != %d", label, len(got), len(want))
			if len(got) == len(want) {
				for candidate, index in want {
					match := got[index].index == candidate.index &&
						transmute(u32)got[index].logit == transmute(u32)candidate.logit &&
						transmute(u64)got[index].weight == transmute(u64)candidate.weight
					testing.expectf(t, match, "%s: candidate %d differs", label, index)
				}
			}
			delete(want)
			sampler_destroy(&sampler)
		}
	}
}

@(test)
test_sampler_repeat_penalty_greedy_sample_matches_build_dist :: proc(t: ^testing.T) {
	vocab := 64
	base := make([]f32, vocab)
	defer delete(base)
	for &value, index in base {
		value = -2.0 + f32(index) * 0.04
	}
	base[20] = 3.0
	base[41] = 2.8
	history := []i32{20, 20, 41, 20}
	for params in ([]Sampler_Params{
		{temp = 0, top_k = 40, top_p = 0.95, repeat_penalty = 1.05, repeat_last_n = 64, seed = 11},
		{temp = 0, top_k = 40, top_p = 0.95, repeat_penalty = 2.0, repeat_last_n = 64, seed = 12},
		{temp = 0, top_k = 40, top_p = 0.95, repeat_penalty = 0.5, repeat_last_n = -1, seed = 13},
	}) {
		sampler, ready := filled_sampler(t, params, vocab)
		if !ready {
			return
		}
		want := oracle_build_dist(params, base, history, nil, nil)
		got := sampler_build_dist(&sampler, base, history, nil, nil)
		testing.expect(t, len(got) == 1 && len(want) == 1)
		if len(got) == 1 && len(want) == 1 {
			testing.expect_value(t, got[0].index, want[0].index)
			testing.expect_value(t, got[0].weight, 1.0)
		}
		logits := make([]f32, vocab)
		defer delete(logits)
		copy(logits, base)
		testing.expect_value(t, sample(&sampler, logits, history), want[0].index)
		delete(want)
		sampler_destroy(&sampler)
	}
}
