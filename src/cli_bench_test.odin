package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:testing"
import "core:time"
import model "./model"
import tokenizer "./tokenizer"

// Tests for the benchmark and perplexity commands: the profile every benchmark
// runs under, and the optional full-model perplexity comparison with the
// llama.cpp reference number.
//
// The comparison needs a local Qwen4 35B-A3B checkpoint, so it takes the models
// root from TERNSHIFT_MODEL_DIR and skips when the variable is unset or the file
// is missing. Nothing here hardcodes one machine's home directory.

@(test)
bench_commands_default_to_performance :: proc(t: ^testing.T) {
	options := options_parse([]string{"model.gguf"}, []string{"profile"})
	defer options_destroy(&options)
	testing.expect_value(
		t,
		option_profile(&options, BENCH_DEFAULT_PROFILE),
		model.Execution_Profile.Performance,
	)

	options.named["profile"] = "balanced"
	testing.expect_value(
		t,
		option_profile(&options, BENCH_DEFAULT_PROFILE),
		model.Execution_Profile.Balanced,
	)
}

@(test)
bench_prompt_preserves_text_tokens_without_an_early_eos :: proc(t: ^testing.T) {
	tok, err := tokenizer.init({
		tokens = {"A", "b", "<s>", "</s>"},
		bos_id = 2,
		eos_id = 3,
		add_bos = true,
		add_eos = true,
	})
	if !testing.expect_value(t, err, tokenizer.Tokenize_Error.None) {
		return
	}
	defer tokenizer.destroy(&tok)

	prefix := bench_prompt(&tok, "Abb", 3)
	defer delete(prefix)
	testing.expect(t, slice.equal(prefix, []i32{2, 0, 1}))
	repeated := bench_prompt(&tok, "Abb", 6)
	defer delete(repeated)
	testing.expect(t, slice.equal(repeated, []i32{2, 0, 1, 1, 0, 1}))
}

// BENCH_TEST_MODEL_DIR_ENV names the directory that holds the local GGUF trees,
// for example `/home/you/Models`.
BENCH_TEST_MODEL_DIR_ENV :: "TERNSHIFT_MODEL_DIR"

// BENCH_TEST_QWEN4_SHARD is the first shard of the two-shard Q4_K_S reference
// model, relative to the models root. The sibling shard opens with it.
BENCH_TEST_QWEN4_SHARD :: "Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"

// BENCH_TEST_QWEN4_PPL is llama.cpp's perplexity for the same corpus and window,
// the value the comparison must reproduce within BENCH_TEST_QWEN4_PPL_TOLERANCE.
BENCH_TEST_QWEN4_PPL :: 3.7869
BENCH_TEST_QWEN4_PPL_TOLERANCE :: 0.02

// BENCH_TEST_QWEN4_CTX and BENCH_TEST_QWEN4_CHUNKS are the reference protocol:
// the perplexity window llama.cpp scored and how many windows fit.
BENCH_TEST_QWEN4_CTX :: 512
BENCH_TEST_QWEN4_CHUNKS :: 3

// bench_test_qwen4_model_path resolves the reference model from
// TERNSHIFT_MODEL_DIR. It returns "" when the variable is unset or the shard is
// absent, which is the comparison test's skip signal. The caller owns the
// returned path.
@(private)
bench_test_qwen4_model_path :: proc() -> string {
	root := os.get_env(BENCH_TEST_MODEL_DIR_ENV, context.temp_allocator)
	if root == "" {
		return ""
	}
	path := fmt.aprintf("%s/%s", root, BENCH_TEST_QWEN4_SHARD)
	if !os.exists(path) {
		delete(path)
		return ""
	}
	return path
}

@(test)
test_qwen4_perplexity_matches_llama_reference :: proc(t: ^testing.T) {
	model_path_from_env := bench_test_qwen4_model_path()
	if model_path_from_env == "" {
		fmt.printfln(
			"SKIPPED: Qwen4 perplexity reference comparison: set %s to the directory holding the model trees",
			BENCH_TEST_MODEL_DIR_ENV,
		)
		return
	}
	defer delete(model_path_from_env)

	text, read_err := os.read_entire_file(
		model.QUALITY_FIXTURES_TESTDATA + "/ppl_corpus.txt",
		context.allocator,
	)
	if !testing.expectf(t, read_err == nil, "read perplexity corpus: %v", read_err) {
		return
	}
	defer delete(text, context.allocator)

	session, opened := open_session(
		model_path_from_env,
		BENCH_TEST_QWEN4_CTX,
		8,
		.Vk,
		.Performance,
		false,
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
		math.abs(ppl - BENCH_TEST_QWEN4_PPL) < BENCH_TEST_QWEN4_PPL_TOLERANCE,
		"Qwen4 PPL %.6f differs from llama.cpp %.4f by more than %v",
		ppl,
		BENCH_TEST_QWEN4_PPL,
		BENCH_TEST_QWEN4_PPL_TOLERANCE,
	)
}
