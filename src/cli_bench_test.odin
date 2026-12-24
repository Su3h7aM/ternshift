package main

import "core:fmt"
import "core:os"
import "core:slice"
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

@(test)
bench_dflash_options :: proc(t: ^testing.T) {
	options := bench_options([]string{"model.gguf", "--draft-model", "draft.gguf", "--draft-steps", "3"})
	defer options_destroy(&options)
	testing.expect_value(t, model_path(&options), "model.gguf")
	testing.expect_value(t, options.named["draft-model"], "draft.gguf")
	testing.expect_value(t, session_options(&options).draft_steps, 3)
}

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
bench_spec_options_default_on_and_off :: proc(t: ^testing.T) {
	allowed := []string{SPEC_GATE_OPTION, ADAPTIVE_DEPTH_OPTION, RESERVE_MTP_OPTION, "mtp", "draft"}
	plain := options_parse([]string{"model.gguf"}, allowed)
	defer options_destroy(&plain)
	testing.expect(t, option_flag_enabled_by_default(&plain, SPEC_GATE_OPTION))
	testing.expect(t, !option_flag(&plain, ADAPTIVE_DEPTH_OPTION))
	testing.expect(t, !option_flag(&plain, RESERVE_MTP_OPTION))

	disabled := options_parse(
		[]string{"model.gguf", "--spec-gate=off", "--adaptive-depth", "--reserve-mtp", "--mtp=2", "--draft=3"},
		allowed,
	)
	defer options_destroy(&disabled)
	testing.expect(t, !option_flag_enabled_by_default(&disabled, SPEC_GATE_OPTION))
	testing.expect(t, option_flag(&disabled, ADAPTIVE_DEPTH_OPTION))
	testing.expect(t, option_flag(&disabled, RESERVE_MTP_OPTION))
	drafts, mtp_failure := parse_draft_count(&disabled, "mtp", model.QWEN4_VK_SPEC_MAX_DRAFT_MTP)
	testing.expect_value(t, mtp_failure, "")
	testing.expect_value(t, drafts, 2)
	draft_count, draft_failure := parse_draft_count(
		&disabled, "draft", max(model.LFM3_VK_SPEC_MAX_M-1, model.QWEN4_VK_SPEC_MAX_DRAFT_NGRAM),
	)
	testing.expect_value(t, draft_failure, "")
	testing.expect_value(t, draft_count, 3)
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

// BENCH_TEST_QWEN4_SHARD is the first shard of the two-shard Q4_K_S reference
// model, relative to the models root. The sibling shard opens with it.
BENCH_TEST_QWEN4_SHARD :: "Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"

// BENCH_TEST_QWEN4_PPL is llama.cpp's perplexity for the same corpus and window.
// Candidate PPL must not exceed it by more than BENCH_TEST_QWEN4_PPL_TOLERANCE,
// and must stay within BENCH_TEST_QWEN4_PPL_LOWER_TOLERANCE below it (higher
// GPU F32 residency can slightly improve PPL over CPU Q8_K activations).
BENCH_TEST_QWEN4_PPL :: 3.7869
BENCH_TEST_QWEN4_PPL_TOLERANCE :: 0.02
BENCH_TEST_QWEN4_PPL_LOWER_TOLERANCE :: 0.08

// BENCH_TEST_QWEN4_CTX and BENCH_TEST_QWEN4_CHUNKS are the reference protocol:
// the perplexity window llama.cpp scored and how many windows fit.
BENCH_TEST_QWEN4_CTX :: 512
BENCH_TEST_QWEN4_CHUNKS :: 3

@(test)
test_qwen4_perplexity_matches_llama_reference :: proc(t: ^testing.T) {
	model_path_from_env := modeldir.resolve(BENCH_TEST_QWEN4_SHARD)
	if model_path_from_env == "" {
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
		ppl <= BENCH_TEST_QWEN4_PPL + BENCH_TEST_QWEN4_PPL_TOLERANCE &&
			ppl >= BENCH_TEST_QWEN4_PPL - BENCH_TEST_QWEN4_PPL_LOWER_TOLERANCE,
		"Qwen4 PPL %.6f outside [%.4f, %.4f] around llama.cpp %.4f",
		ppl,
		BENCH_TEST_QWEN4_PPL - BENCH_TEST_QWEN4_PPL_LOWER_TOLERANCE,
		BENCH_TEST_QWEN4_PPL + BENCH_TEST_QWEN4_PPL_TOLERANCE,
		BENCH_TEST_QWEN4_PPL,
	)
}
