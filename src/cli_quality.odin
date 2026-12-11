package main

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"

// Logit-quality comparison for `perplexity`, model-agnostic: `--save-logits`
// writes the reference distribution of every scored position, `--kld` scores
// a run against such a file. It works on the session's all-rows logits, so
// every engine that runs `perplexity` gets it.
//
// The reference keeps the top QUALITY_TOP_K log-probabilities of each row
// plus the remaining tail mass, which keeps a 2K x 3-chunk file small at any
// vocabulary size. The KL divergence is then taken over those K tokens and
// one tail bucket: a lower bound of the full KL(ref || test) that is exact
// when the tail carries no mass, and tight for the peaked rows that decide
// generation.

QUALITY_TOP_K :: 64

@(private)
QUALITY_MAGIC :: [8]u8{'T', 'S', 'K', 'L', 'D', '0', '0', '1'}

Quality_Header :: struct #packed {
	magic:       [8]u8,
	vocab:       u32,
	ctx:         u32,
	chunks:      u32,
	rows:        u32,
	top_k:       u32,
	tokens_hash: u64,
}

Quality_Row :: struct #packed {
	ids:  [QUALITY_TOP_K]u32,
	logp: [QUALITY_TOP_K]f32,
}

Quality_Mode :: enum u8 {
	None,
	Save,
	Compare,
}

// Quality_State carries one run's reference rows (saved or loaded) and the
// comparison totals.
Quality_State :: struct {
	mode:        Quality_Mode,
	path:        string,
	header:      Quality_Header,
	rows:        [dynamic]Quality_Row,
	next:        int,
	klds:        [dynamic]f32,
	kld_sum:     f64,
	top1_same:   int,
	non_finite:  int,
	compared:    int,
}

// quality_tokens_hash identifies the scored token stream, so a comparison
// against a reference built from another corpus or tokenizer fails loudly.
quality_tokens_hash :: proc(ids: []i32) -> u64 {
	hash := u64(14695981039346656037)
	for id in ids {
		hash = (hash ~ u64(u32(id))) * 1099511628211
	}
	return hash
}

// quality_log_sum_exp returns log(sum(exp(logits))) in f64 and whether every
// logit is finite.
quality_log_sum_exp :: proc(logits: []f32) -> (lse: f64, finite: bool) {
	finite = true
	peak := f64(math.NEG_INF_F64)
	for value in logits {
		if math.is_nan(value) || math.is_inf(value) {
			finite = false
			continue
		}
		peak = max(peak, f64(value))
	}
	if !finite || len(logits) == 0 {
		return 0, false
	}
	sum: f64
	for value in logits {
		sum += math.exp(f64(value) - peak)
	}
	return peak + math.ln(sum), true
}

// quality_row_from_logits stores the K most likely tokens of `logits`, most
// likely first (ties by lower id), with their log-probabilities.
quality_row_from_logits :: proc(logits: []f32, row: ^Quality_Row) -> bool {
	lse, finite := quality_log_sum_exp(logits)
	if !finite || len(logits) < QUALITY_TOP_K {
		return false
	}
	count := 0
	for value, id in logits {
		// Insertion into the descending top-K list.
		if count == QUALITY_TOP_K && value <= logits[row.ids[count-1]] {
			continue
		}
		at := min(count, QUALITY_TOP_K-1)
		for at > 0 && logits[row.ids[at-1]] < value {
			row.ids[at] = row.ids[at-1]
			at -= 1
		}
		row.ids[at] = u32(id)
		count = min(count+1, QUALITY_TOP_K)
	}
	for id, index in row.ids {
		row.logp[index] = f32(f64(logits[id]) - lse)
	}
	return true
}

// quality_compare_row returns KL(ref || test) over the reference's top K plus
// one tail bucket, whether test's argmax is the reference's top token, and
// whether every test logit is finite.
quality_compare_row :: proc(ref: ^Quality_Row, logits: []f32) -> (kld: f64, top1_same: bool, finite: bool) {
	lse, ok := quality_log_sum_exp(logits)
	if !ok {
		return 0, false, false
	}
	ref_mass, test_mass: f64
	for id, index in ref.ids {
		if int(id) >= len(logits) {
			return 0, false, false
		}
		lp := f64(ref.logp[index])
		lq := f64(logits[id]) - lse
		p := math.exp(lp)
		ref_mass += p
		test_mass += math.exp(lq)
		kld += p * (lp - lq)
	}
	ref_tail := max(1 - ref_mass, 0)
	test_tail := max(1 - test_mass, 1e-30)
	if ref_tail > 1e-12 {
		kld += ref_tail * (math.ln(ref_tail) - math.ln(test_tail))
	}
	best := 0
	for value, id in logits {
		if value > logits[best] {
			best = id
		}
	}
	return max(kld, 0), u32(best) == ref.ids[0], true
}

// quality_begin loads the reference for `--kld` or prepares `--save-logits`.
// It fails when both are given or the reference does not match this run.
quality_begin :: proc(state: ^Quality_State, save_path, kld_path: string, header: Quality_Header) {
	if save_path != "" && kld_path != "" {
		fail("--save-logits and --kld are exclusive")
	}
	state.header = header
	state.header.magic = QUALITY_MAGIC
	state.header.top_k = QUALITY_TOP_K
	switch {
	case save_path != "":
		state.mode = .Save
		state.path = save_path
	case kld_path != "":
		state.mode = .Compare
		state.path = kld_path
		data, err := os.read_entire_file(kld_path, context.allocator)
		if err != nil {
			fail(fmt.tprintf("cannot read %s: %v", kld_path, err))
		}
		defer delete(data, context.allocator)
		if len(data) < size_of(Quality_Header) {
			fail(fmt.tprintf("%s is not a logit reference", kld_path))
		}
		saved := (^Quality_Header)(raw_data(data))^
		if saved.magic != QUALITY_MAGIC || saved.top_k != QUALITY_TOP_K {
			fail(fmt.tprintf("%s is not a logit reference of this version", kld_path))
		}
		if saved.vocab != header.vocab || saved.ctx != header.ctx || saved.tokens_hash != header.tokens_hash {
			fail(fmt.tprintf("%s was saved for another vocabulary, --ctx or corpus", kld_path))
		}
		body := data[size_of(Quality_Header):]
		if len(body) != int(saved.rows)*size_of(Quality_Row) {
			fail(fmt.tprintf("%s is truncated", kld_path))
		}
		resize(&state.rows, int(saved.rows))
		mem.copy(raw_data(state.rows), raw_data(body), len(body))
		state.header.rows = saved.rows
	}
}

// quality_observe records or compares one scored row.
quality_observe :: proc(state: ^Quality_State, logits: []f32) {
	switch state.mode {
	case .None:
	case .Save:
		row: Quality_Row
		if !quality_row_from_logits(logits, &row) {
			fail("cannot save a reference row: non-finite logits")
		}
		append(&state.rows, row)
	case .Compare:
		if state.next >= len(state.rows) {
			fail("the reference has fewer rows than this run scores")
		}
		kld, same, finite := quality_compare_row(&state.rows[state.next], logits)
		state.next += 1
		state.compared += 1
		if !finite {
			state.non_finite += 1
			return
		}
		state.kld_sum += kld
		append(&state.klds, f32(kld))
		state.top1_same += int(same)
	}
}

// quality_finish writes the reference or prints the comparison.
quality_finish :: proc(state: ^Quality_State) {
	defer delete(state.rows)
	defer delete(state.klds)
	switch state.mode {
	case .None:
	case .Save:
		state.header.rows = u32(len(state.rows))
		header := state.header
		file, err := os.open(state.path, {.Write, .Create, .Trunc}, os.Permissions_Default_File)
		if err != nil {
			fail(fmt.tprintf("cannot write %s: %v", state.path, err))
		}
		defer os.close(file)
		_, header_err := os.write(file, mem.ptr_to_bytes(&header))
		_, body_err := os.write(file, mem.slice_to_bytes(state.rows[:]))
		if header_err != nil || body_err != nil {
			fail(fmt.tprintf("cannot write %s", state.path))
		}
		fmt.eprintfln("perplexity: saved %d reference rows (top %d) to %s", len(state.rows), QUALITY_TOP_K, state.path)
	case .Compare:
		if state.next != len(state.rows) {
			fail(fmt.tprintf("the reference has %d rows, this run scored %d", len(state.rows), state.next))
		}
		mean, p99, peak := quality_summary(state.klds[:])
		fmt.printfln(
			"KLD mean %.6g p99 %.6g max %.6g nats/token, top-1 agreement %.2f%% (%d/%d), non-finite rows %d",
			mean, p99, peak, 100*f64(state.top1_same)/f64(max(state.compared, 1)),
			state.top1_same, state.compared, state.non_finite,
		)
	}
}

// quality_summary returns the mean, 99th percentile and maximum of `klds`.
quality_summary :: proc(klds: []f32) -> (mean, p99, peak: f64) {
	if len(klds) == 0 {
		return
	}
	sorted := slice.clone(klds, context.temp_allocator)
	slice.sort(sorted)
	sum: f64
	for value in sorted {
		sum += f64(value)
	}
	index := min(len(sorted)-1, int(math.ceil(0.99*f64(len(sorted))))-1)
	return sum/f64(len(sorted)), f64(sorted[max(index, 0)]), f64(sorted[len(sorted)-1])
}
