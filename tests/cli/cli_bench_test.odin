package main

import "core:fmt"
import "core:os"
import "core:testing"
import "core:time"
import model "./model"
import modeldir "./modeldir"
import tokenizer "./tokenizer"

// Tests for the benchmark and perplexity commands: the profile every benchmark
// runs under, and the optional full-model perplexity comparison with the
// llama.cpp reference number.
//
// The comparison needs a local Qwen4 35B-A3B checkpoint, so it takes the models
// root from TERNSHIFT_MODEL_DIR and skips when the variable is unset or the file
// is missing. Nothing here hardcodes one machine's home directory.

// BENCH_TEST_QWEN4_PPL is llama.cpp's perplexity for the same corpus and window.
// Candidate PPL must not exceed it by more than BENCH_TEST_QWEN4_PPL_TOLERANCE,
// and must stay within BENCH_TEST_QWEN4_PPL_LOWER_TOLERANCE below it (higher
// GPU F32 residency can slightly improve PPL over CPU Q8_K activations).
BENCH_TEST_QWEN4_PPL :: 3.9503
BENCH_TEST_QWEN4_PPL_TOLERANCE :: 0.02
BENCH_TEST_QWEN4_PPL_LOWER_TOLERANCE :: 0.08

// BENCH_TEST_QWEN4_CTX and BENCH_TEST_QWEN4_CHUNKS are the reference protocol:
// the perplexity window llama.cpp scored and how many windows fit.
BENCH_TEST_QWEN4_CTX :: 512
BENCH_TEST_QWEN4_CHUNKS :: 3

@(test)
test_qwen4_perplexity_matches_llama_reference :: proc(t: ^testing.T) {
	trunk, ngram := modeldir.path(.Qwen4), modeldir.path(.Qwen4_Ngram)
	if trunk == "" || ngram == "" {
		return
	}

	text, read_err := os.read_entire_file(
		model.QUALITY_FIXTURES_TESTDATA + "/ppl_corpus.txt",
		context.allocator,
	)
	if !testing.expectf(t, read_err == nil, "read perplexity corpus: %v", read_err) {
		return
	}
	defer delete(text, context.allocator)

	session, opened := open_session(
		trunk,
		BENCH_TEST_QWEN4_CTX,
		8,
		.Vk,
		.Performance,
		false,
		ngram_path = ngram,
	)
	if !testing.expect(t, opened, "Qwen4 Vulkan session must open") {
		return
	}
	defer destroy_session(session)

	ids, encode_err := tokenizer.encode(&session.tokenizer, string(text), true)
	if !testing.expectf(t, encode_err == .None, "tokenize perplexity corpus: %v", encode_err) {
		return
	}
	defer delete(ids)

	started := time.tick_now()
	acc, _, chunks := perplexity_eval(session, ids, BENCH_TEST_QWEN4_CTX, BENCH_TEST_QWEN4_CHUNKS)
	wall := seconds_since(started)
	ppl := model.ppl(&acc)
	fmt.printfln(
		"Qwen4 PPL %.4f vs llama.cpp %.4f (%d chunks, %.2f s)",
		ppl,
		BENCH_TEST_QWEN4_PPL,
		chunks,
		wall,
	)
	testing.expectf(
		t,
		ppl <= BENCH_TEST_QWEN4_PPL + BENCH_TEST_QWEN4_PPL_TOLERANCE &&
			ppl >= BENCH_TEST_QWEN4_PPL - BENCH_TEST_QWEN4_PPL_LOWER_TOLERANCE,
		"Qwen4 PPL %.6f outside [%.4f, %.4f] around llama.cpp %.4f",
		ppl,
		BENCH_TEST_QWEN4_PPL - BENCH_TEST_QWEN4_PPL_LOWER_TOLERANCE,
		BENCH_TEST_QWEN4_PPL + BENCH_TEST_QWEN4_PPL_TOLERANCE,
		BENCH_TEST_QWEN4_PPL,
	)
}
