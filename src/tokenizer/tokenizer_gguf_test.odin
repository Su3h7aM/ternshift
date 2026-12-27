package tokenizer

import "core:os"
import "core:testing"
import modeldir "../modeldir"
import "../gguf"

/*
Parity tests against the GGUF metadata and the token IDs that llama.cpp's
`llama-tokenize` (build 13023) produces for the same text. Every expected ID
array below was captured from that binary and is reproduced exactly.

The `gguf` import lives in this test file only: production code in this package
stays independent of the model file format so the dependency graph stays acyclic.
*/

// Probe texts. Each one exercises a pre-tokenizer branch: contractions, letters
// with a leading space, three digit groups, punctuation runs, whitespace runs,
// combining marks, CJK, and literal special-token spellings.
@(private)
P1_TEXT :: "Olá, mundo! Explique inteligência artificial em duas frases."

@(private)
P2_TEXT :: "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n"

@(private)
P3_TEXT :: "The quick brown fox jumps over 123 lazy dogs. \U0001F680"

@(private)
P3B_TEXT :: "The quick brown fox jumps over 123456 lazy dogs. \U0001F680"

@(private)
P4_TEXT :: "   leading spaces\t\tand tabs\n\n"

@(private)
P4C_TEXT :: "   leading spaces\t\tand tabs\n\nI'm don't we're they've you'll he'd"

@(private)
P5_TEXT :: "<|startoftext|><|im_start|>user\nOlá<|im_end|>\n<|endoftext|><|endoftext|>"

// U+0301 combining acute after a bare `e`: LFM3 treats the mark as punctuation
// while Qwen4 folds it into the word, so the two vocabularies diverge here.
@(private)
P6_TEXT :: "e\u0301 cafe\u0301 你好世界"

@(private)
IDS_P1_LFM3 := [?]i32{38513, 519, 20, 12511, 9, 11448, 1304, 107100, 14915, 13086, 854, 41267, 1760, 1434, 22}

@(private)
IDS_P1_QWEN4 := [?]i32{41304, 1886, 11, 27429, 0, 17467, 2295, 235635, 19820, 945, 68825, 209510, 13}

@(private)
IDS_P2_LFM3 := [?]i32{3162, 8474, 7946, 4673, 360, 1288, 316, 787, 316, 927, 229, 26, 3080, 8474, 7946, 21, 25, 17, 1510, 8474, 7946, 21, 26, 514}

@(private)
IDS_P2_QWEN4 := [?]i32{727, 15336, 1393, 1590, 198, 262, 460, 307, 413, 307, 361, 220, 17, 745, 15336, 1393, 12, 16, 8, 478, 15336, 1393, 12, 17, 8, 198}

@(private)
IDS_P3_LFM3 := [?]i32{597, 4104, 10299, 35886, 56085, 890, 229, 9792, 45698, 9388, 22, 89611, 231}

@(private)
IDS_P3_QWEN4 := [?]i32{760, 3841, 13477, 37550, 33075, 888, 220, 16, 17, 18, 15217, 12228, 13, 10838, 248, 222}

@(private)
IDS_P3B_LFM3 := [?]i32{597, 4104, 10299, 35886, 56085, 890, 229, 9792, 25677, 45698, 9388, 22, 89611, 231}

@(private)
IDS_P3B_QWEN4 := [?]i32{760, 3841, 13477, 37550, 33075, 888, 220, 16, 17, 18, 19, 20, 21, 15217, 12228, 13, 10838, 248, 222}

@(private)
IDS_P4_LFM3 := [?]i32{266, 5344, 12413, 206, 206, 404, 61334, 8}

@(private)
IDS_P4_QWEN4 := [?]i32{256, 6187, 12258, 197, 50711, 21700, 271}

@(private)
IDS_P4C_LFM3 := [?]i32{266, 5344, 12413, 206, 206, 404, 61334, 8, 49, 5716, 1507, 1400, 522, 4143, 685, 5901, 509, 5515, 449, 5850}

@(private)
IDS_P4C_QWEN4 := [?]i32{256, 6187, 12258, 197, 50711, 21700, 271, 40, 2688, 1459, 914, 567, 2224, 781, 2908, 488, 3172, 551, 4035}

@(private)
IDS_P6_LFM3 := [?]i32{77, 9685, 280, 12759, 9685, 229, 11253, 5899, 10869}

@(private)
IDS_P6_QWEN4 := [?]i32{68, 52033, 39579, 52033, 220, 109266, 96748}

@(private)
IDS_P5_LFM3 := [?]i32{124894, 124899, 5922, 207, 38513, 519, 124900, 207, 124895, 124895}

@(private)
IDS_P5_QWEN4 := [?]i32{27, 91, 2388, 13713, 419, 91, 29, 248045, 846, 198, 41304, 1886, 248046, 198, 248044, 248044}

@(private)
IDS_P5RAW_LFM3 := [?]i32{36, 100, 13886, 1378, 1384, 100, 3206, 100, 333, 35670, 117671, 5922, 207, 38513, 519, 36, 100, 333, 36008, 100, 703, 36, 100, 458, 1378, 1384, 100, 3206, 100, 458, 1378, 1384, 117671}

@(private)
IDS_P5RAW_QWEN4 := [?]i32{27, 91, 2388, 13713, 419, 91, 1721, 91, 316, 4747, 91, 29, 846, 198, 41304, 1886, 27, 91, 316, 6018, 91, 29, 198, 27, 91, 8426, 703, 419, 91, 1721, 91, 8426, 703, 419, 91, 29}

// Expected `decode` output when it differs from the input, because control
// special tokens are dropped and `parse_special = false` spells them out.
@(private)
DECODE_P5_LFM3 :: "user\nOlá\n"

@(private)
DECODE_P5_QWEN4 :: "<|startoftext|>user\nOlá\n"

@(private)
CASE_COUNT :: 9

@(private)
Parity_Case :: struct {
	name:          string,
	text:          string,
	parse_special: bool,
	decode:        string, // empty means "the input text round-trips byte for byte"
	lfm3:          []i32,
	qwen4:         []i32,
}

@(private)
Model :: struct {
	file:      ^gguf.File,
	tokenizer: Tokenizer,
}

// pre_settings mirrors llama.cpp's pre-tokenizer table for `tokenizer.ggml.pre`.
// Both supported families look the token up whole (`ignore_merges`) and neither
// rewrites spaces before BPE.
@(private)
pre_settings :: proc(pre: string) -> (kind: Pre_Type, ignore_merges: bool, ok: bool) {
	switch pre {
	case "lfm2":
		return .Lfm2, true, true
	case "qwen4":
		return .Qwen4, true, true
	case "inkling2":
		return .Inkling2, true, true
	}
	return .Default, false, false
}

// load_model opens `path` cold and builds a tokenizer from its GGUF metadata.
// The tokenizer borrows the file's token and merge tables; `unload_model`
// releases both in the right order.
@(private)
load_model :: proc(t: ^testing.T, path: string) -> (model: Model, ok: bool) {
	file: ^gguf.File
	file_err: gguf.Error
	if path == modeldir.path(.Qwen4) {
		file, file_err = gguf.open_split_with_companion(path, modeldir.path(.Qwen4_Ngram), "per_layer_token_embd.weight", .Cold_Fd)
	} else {
		file, file_err = gguf.open(path, .Cold_Fd)
	}
	if !testing.expectf(t, file_err == .None, "gguf.open %s: %v", path, file_err) {
		return {}, false
	}

	tokens, tokens_ok := gguf.get_string_array(file, "tokenizer.ggml.tokens")
	merges, merges_ok := gguf.get_string_array(file, "tokenizer.ggml.merges")
	types, types_ok := gguf.get_i32_array(file, "tokenizer.ggml.token_type")
	if !testing.expectf(t, tokens_ok && merges_ok && types_ok, "%s: tokenizer arrays missing", path) {
		gguf.close(file)
		return {}, false
	}

	pre, _ := gguf.get_string(file, "tokenizer.ggml.pre")
	kind, ignore_merges, pre_ok := pre_settings(pre)
	if !testing.expectf(t, pre_ok, "%s: unsupported pre-tokenizer %q", path, pre) {
		gguf.close(file)
		return {}, false
	}

	// Absent bos/eos ids mean "this model has none"; -1 never matches a token.
	bos_id: i32 = -1
	if found, bos_ok := gguf.get_i32(file, "tokenizer.ggml.bos_token_id"); bos_ok {
		bos_id = found
	}
	eos_id: i32 = -1
	if found, eos_ok := gguf.get_i32(file, "tokenizer.ggml.eos_token_id"); eos_ok {
		eos_id = found
	}
	add_bos, _ := gguf.get_bool(file, "tokenizer.ggml.add_bos_token")
	add_eos, _ := gguf.get_bool(file, "tokenizer.ggml.add_eos_token")
	clean_spaces, _ := gguf.get_bool(file, "tokenizer.ggml.clean_spaces")

	config := Config {
		pre_type      = kind,
		tokens        = tokens,
		merges        = merges,
		token_types   = types,
		bos_id        = bos_id,
		eos_id        = eos_id,
		add_bos       = add_bos,
		add_eos       = add_eos,
		ignore_merges = ignore_merges,
		clean_spaces  = clean_spaces,
	}
	tokenizer, init_err := init(config)
	if !testing.expectf(t, init_err == .None, "%s: init: %v", path, init_err) {
		gguf.close(file)
		return {}, false
	}
	return Model{file = file, tokenizer = tokenizer}, true
}

@(private)
unload_model :: proc(model: ^Model) {
	destroy(&model.tokenizer)
	gguf.close(model.file)
	model.file = nil
}

@(private)
parity_cases :: proc(cases: ^[CASE_COUNT]Parity_Case) {
	cases[0] = Parity_Case{"p1-ptbr", P1_TEXT, true, "", IDS_P1_LFM3[:], IDS_P1_QWEN4[:]}
	cases[1] = Parity_Case{"p2-python", P2_TEXT, true, "", IDS_P2_LFM3[:], IDS_P2_QWEN4[:]}
	cases[2] = Parity_Case{"p3-english", P3_TEXT, true, "", IDS_P3_LFM3[:], IDS_P3_QWEN4[:]}
	cases[3] = Parity_Case{"p3b-digits", P3B_TEXT, true, "", IDS_P3B_LFM3[:], IDS_P3B_QWEN4[:]}
	cases[4] = Parity_Case{"p4-whitespace", P4_TEXT, true, "", IDS_P4_LFM3[:], IDS_P4_QWEN4[:]}
	cases[5] = Parity_Case{"p4c-contractions", P4C_TEXT, true, "", IDS_P4C_LFM3[:], IDS_P4C_QWEN4[:]}
	cases[6] = Parity_Case{"p6-unicode", P6_TEXT, true, "", IDS_P6_LFM3[:], IDS_P6_QWEN4[:]}
	cases[7] = Parity_Case{"p5-special", P5_TEXT, true, "", IDS_P5_LFM3[:], IDS_P5_QWEN4[:]}
	cases[8] = Parity_Case{"p5-raw", P5_TEXT, false, "", IDS_P5RAW_LFM3[:], IDS_P5RAW_QWEN4[:]}
}

@(private)
expect_ids :: proc(t: ^testing.T, label, name: string, got, want: []i32) -> bool {
	for id, index in got {
		if index < len(want) && id == want[index] {
			continue
		}
		testing.expectf(
			t,
			false,
			"%s/%s: id %d is %d, want %d (got %d ids, want %d)",
			label,
			name,
			index,
			id,
			want[index] if index < len(want) else -1,
			len(got),
			len(want),
		)
		return false
	}
	if len(got) != len(want) {
		testing.expectf(t, false, "%s/%s: got %d ids, want %d", label, name, len(got), len(want))
		return false
	}
	return true
}

@(private)
run_parity :: proc(t: ^testing.T, path: string, kind: Pre_Type) {
	if !os.exists(path) {
		return
	}
	model, model_ok := load_model(t, path)
	if !model_ok {
		return
	}
	defer unload_model(&model)

	cases: [CASE_COUNT]Parity_Case
	parity_cases(&cases)

	for prompt in cases {
		expected := prompt.lfm3
		decode_want := DECODE_P5_LFM3
		label := "lfm3"
		if kind == .Qwen4 {
			expected = prompt.qwen4
			decode_want = DECODE_P5_QWEN4
			label = "qwen4"
		}
		if prompt.text != P5_TEXT || !prompt.parse_special {
			decode_want = prompt.text
		}

		ids, encode_err := encode(&model.tokenizer, prompt.text, prompt.parse_special)
		if !testing.expectf(t, encode_err == .None, "%s/%s: encode: %v", label, prompt.name, encode_err) {
			delete(ids)
			continue
		}
		expect_ids(t, label, prompt.name, ids, expected)

		decoded, decode_err := decode(&model.tokenizer, ids)
		if testing.expectf(t, decode_err == .None, "%s/%s: decode: %v", label, prompt.name, decode_err) {
			testing.expectf(
				t,
				decoded == decode_want,
				"%s/%s: decode gave %q, want %q",
				label,
				prompt.name,
				decoded,
				decode_want,
			)
			delete(decoded, context.allocator)
		}
		delete(ids)
	}
}

@(test)
lfm3_gguf_encode_parity_test :: proc(t: ^testing.T) {
	run_parity(t, modeldir.path(.Lfm3), .Lfm2)
}

@(test)
qwen4_gguf_encode_parity_test :: proc(t: ^testing.T) {
	run_parity(t, modeldir.path(.Qwen4), .Qwen4)
}

// The metadata these tokenizers are built from must not drift silently: a
// changed pre-tokenizer, vocabulary size or special-token id changes every ID.
@(test)
gguf_tokenizer_metadata_test :: proc(t: ^testing.T) {
	lfm3_cases := [?]struct {
		path:  string,
		vocab: int,
		bos:   i32,
		eos:   i32,
	}{
		{modeldir.path(.Lfm3), 128000, 124894, 124900},
		{modeldir.path(.Qwen4), 248320, -1, 248046},
	}
	for entry in lfm3_cases {
		if !os.exists(entry.path) {
			continue
		}
		model, model_ok := load_model(t, entry.path)
		if !model_ok {
			continue
		}
		testing.expect_value(t, len(model.tokenizer.config.tokens), entry.vocab)
		testing.expect_value(t, model.tokenizer.config.bos_id, entry.bos)
		testing.expect_value(t, model.tokenizer.config.eos_id, entry.eos)
		testing.expect(t, !model.tokenizer.config.add_bos, "both models declare add_bos_token = false")
		testing.expect(t, !model.tokenizer.config.add_eos, "both models declare add_eos_token = false")
		testing.expect(t, len(model.tokenizer.merge_ranks) > 0)
		testing.expect(t, len(model.tokenizer.special_ids) > 0)
		unload_model(&model)
	}
}
