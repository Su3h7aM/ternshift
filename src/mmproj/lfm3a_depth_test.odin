package mmproj

import "core:math"
import "core:os"
import "core:slice"
import "core:testing"
import cpu "../cpu"
import modeldir "../modeldir"

// Expected values come from g++ 16 / libstdc++: `std::mt19937 rng(seed)`, then
// per frame `std::shuffle` of 0..11 followed by one
// `std::uniform_real_distribution<double>(0, 1)` draw.
@(test)
test_lfm3a_depth_rng_matches_libstdcxx :: proc(t: ^testing.T) {
	Case :: struct {
		seed:  u32,
		order: [3][12]int,
		u:     [3]f64,
	}
	cases := [?]Case{
		{0, {{0, 2, 1, 5, 9, 11, 4, 7, 6, 10, 3, 8}, {1, 5, 6, 11, 3, 7, 0, 2, 4, 9, 8, 10}, {2, 9, 7, 6, 1, 5, 3, 8, 10, 4, 0, 11}},
		 {0.84725173738433124, 0.056712975933163663, 0.47997717152556751}},
		{42, {{1, 6, 7, 0, 5, 9, 11, 2, 10, 4, 3, 8}, {11, 3, 0, 2, 5, 10, 4, 1, 6, 7, 9, 8}, {10, 9, 0, 5, 7, 4, 1, 11, 2, 3, 8, 6}},
		 {0.59685016158005655, 0.33370861151865128, 0.72199877164557336}},
		{1234, {{5, 3, 0, 8, 2, 7, 10, 6, 11, 9, 1, 4}, {7, 6, 11, 2, 9, 3, 4, 0, 5, 1, 8, 10}, {10, 11, 9, 8, 4, 0, 7, 2, 1, 5, 6, 3}},
		 {0.77135991905474999, 0.81516293408392748, 0.48683344491314962}},
	}
	for c in cases {
		rng: MT19937
		mt19937_seed(&rng, c.seed)
		for f in 0..<3 {
			order: [12]int
			for i in 0..<12 {
				order[i] = i
			}
			mt19937_shuffle(&rng, order[:])
			testing.expectf(t, order == c.order[f], "seed %d frame %d: %v", c.seed, f, order)
			testing.expect_value(t, mt19937_canonical(&rng), c.u[f])
		}
	}
	// The 10000th output of the default-seeded engine is fixed by the standard.
	rng: MT19937
	mt19937_seed(&rng, 5489)
	last: u32
	for _ in 0..<10000 {
		last = mt19937_next(&rng)
	}
	testing.expect_value(t, last, 4123659995)
}

// CTRL penalty: positive scores shrink, negative ones grow, each distinct code
// once, only codes of the asked codebook inside the window.
@(test)
test_lfm3a_depth_rep_penalty_sign_rule :: proc(t: ^testing.T) {
	l := [6]f32{2, -2, 1, 4, 0.5, -1}
	// Two codebooks; frames (cb0, cb1): (0, 5) (1, 3) (1, 3) (4, 2).
	hist := []i32{0, 5, 1, 3, 1, 3, 4, 2}
	lfm3a_depth_rep_penalty(l[:], hist, 2, 0, 2, 3)
	// Window of 3 frames drops frame 0 (code 0 for cb0).
	testing.expect(t, l == [6]f32{2, -4, 1, 4, 0.25, -1}, "penalized scores differ")
	lfm3a_depth_rep_penalty(l[:], hist, 2, 0, 1, 3)
	testing.expect(t, l == [6]f32{2, -4, 1, 4, 0.25, -1}, "penalty 1 must be a no-op")
}

@(test)
test_lfm3a_depth_sample_greedy_and_top_k :: proc(t: ^testing.T) {
	rng: MT19937
	mt19937_seed(&rng, 7)
	l := [5]f32{1, 3, 3, -1, 2}
	testing.expect_value(t, lfm3a_depth_sample(&rng, l[:], 0, 0), 1)
	// top-k 1 with a tie keeps both maxima: only codes 1 and 2 come out.
	hits: [5]int
	for _ in 0..<400 {
		hits[lfm3a_depth_sample(&rng, l[:], 1, 1)] += 1
	}
	testing.expect_value(t, hits[0] + hits[3] + hits[4], 0)
	testing.expect(t, hits[1] > 150 && hits[2] > 150, "tied maxima must share the draws")
	// Without top-k the distribution follows softmax(l / temp).
	hits = {}
	N :: 20000
	for _ in 0..<N {
		hits[lfm3a_depth_sample(&rng, l[:], 1, 0)] += 1
	}
	z := f64(0)
	for v in l {
		z += math.exp(f64(v))
	}
	for v, i in l {
		p := math.exp(f64(v))/z
		sigma := math.sqrt(p*(1 - p)/N)
		got := f64(hits[i])/N
		testing.expectf(t, abs(got - p) < 5*sigma + 1e-3, "code %d: %v vs %v", i, got, p)
	}
}

@(test)
test_lfm3a_depth_load_rejects_missing_gen :: proc(t: ^testing.T) {
	_, err := lfm3a_depth_load(nil)
	testing.expect_value(t, err, Error.Unsupported_Encoder)
	p: Projector
	p.modalities = {.Audio}
	_, err = lfm3a_depth_load(&p)
	testing.expect_value(t, err, Error.Unsupported_Encoder)
}

// Loads the real depthformer and checks its shapes, that the feedback
// embedding is the sum of its rows, and that a greedy frame is deterministic.
@(test)
test_lfm3a_depth_loads_lfm3_audio :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_mmproj_path()
	if path == "" {
		return
	}
	p, err := open(path)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	defer close(&p)
	d, derr := lfm3a_depth_load(&p)
	if !testing.expect_value(t, derr, Error.None) {
		return
	}
	defer lfm3a_depth_destroy(&d)
	testing.expect_value(t, len(d.blocks), 3)
	testing.expect_value(t, d.n_embd, 1024)
	testing.expect_value(t, d.n_llm, 2048)
	testing.expect_value(t, d.n_vocab, 2017)
	testing.expect_value(t, d.n_head, 32)
	testing.expect_value(t, d.n_head_kv, 8)
	testing.expect_value(t, d.n_ff, 2816)
	testing.expect_value(t, d.sampling, LFM3A_Depth_Sampling{temp = 1, top_k = 128, penalty_repeat = 1.1, penalty_last_n = 4096})

	hidden := make([]f32, d.n_llm)
	defer delete(hidden)
	for &v, i in hidden {
		v = math.sin(f32(i)*0.37)
	}
	greedy := d.sampling
	greedy.temp = 0
	codes_a, codes_b: [12]i32
	fb := make([]f32, d.n_llm)
	defer delete(fb)
	for codes in ([]^[12]i32{&codes_a, &codes_b}) {
		rng: MT19937
		mt19937_seed(&rng, 1)
		_, serr := lfm3a_depth_sample_frame(&d, &rng, greedy, hidden, nil, codes[:], fb, true)
		testing.expect_value(t, serr, Error.None)
	}
	testing.expect(t, codes_a == codes_b, "greedy frames differ")
	for c in codes_a {
		testing.expect(t, c >= 0 && c < 2017)
	}
	row := make([]f32, d.n_llm)
	defer delete(row)
	want := f64(0)
	for c, cb in codes_a {
		cpu.embed_row(d.out_embd.data, d.out_embd.dtype, cb*d.n_vocab + int(c), d.n_llm, row)
		want += f64(row[5])
	}
	testing.expect_value(t, fb[5], f32(want))
}

// Teacher-forced golden: llama.cpp 2d69dd657e5e's prompt-end hidden state for
// the cli_speak_test TTS prompt (`llama-tts --temp 0 --seed 42`, CPU, default
// settings; testdata/audio/lfm3a_tts_hidden0.f32, 2048 little-endian f32) must
// give its exact first frame with the seed-42 reveal order.
@(test)
test_lfm3a_depth_matches_llama_cpp_on_its_hidden :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_mmproj_path()
	if path == "" {
		return
	}
	raw, read_err := os.read_entire_file_from_path("testdata/audio/lfm3a_tts_hidden0.f32", context.allocator)
	if !testing.expect(t, read_err == nil && len(raw) == 2048*4, "testdata/audio/lfm3a_tts_hidden0.f32 is missing") {
		return
	}
	defer delete(raw)
	hidden := slice.reinterpret([]f32, raw)
	p, err := open(path)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	defer close(&p)
	d, derr := lfm3a_depth_load(&p)
	if !testing.expect_value(t, derr, Error.None) {
		return
	}
	defer lfm3a_depth_destroy(&d)
	greedy := d.sampling
	greedy.temp = 0
	rng: MT19937
	mt19937_seed(&rng, 42)
	codes: [12]i32
	is_eos, serr := lfm3a_depth_sample_frame(&d, &rng, greedy, hidden, nil, codes[:], nil)
	testing.expect_value(t, serr, Error.None)
	testing.expect(t, !is_eos)
	want := [12]i32{591, 603, 1632, 689, 1200, 399, 98, 1621, 1080, 1044, 1460, 1753}
	testing.expectf(t, codes == want, "got %v, llama.cpp %v", codes, want)
}
