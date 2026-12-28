package model

import "../tracy"
import gguf "../gguf"
import tokenizer "../tokenizer"

// Tokenizer_Load_Error is the closed set of failures from building a tokenizer
// out of GGUF metadata. `None` means success.
Tokenizer_Load_Error :: enum {
	None,
	Missing_Metadata,
	Unsupported_Model,
	Unsupported_Pre_Tokenizer,
	Invalid_Metadata,
}

// NONE_TOKEN_ID marks a token id the file does not declare. `tokenizer.Tokenizer`
// stores -1 for "no BOS/EOS", which can never match a vocabulary index.
NONE_TOKEN_ID :: i32(-1)

// load_tokenizer builds a `tokenizer.Tokenizer` from the GPT-2 style metadata a
// GGUF file carries: the vocabulary, the ranked merges, the per-token types, the
// special-token ids and the three boolean switches.
//
// `pre` selects the pre-tokenizer family: `lfm2` and `qwen4` are the Llama-3
// regex and `inkling2` the GPT-4o regex, all with `ignore_merges` set,
// matching llama.cpp's pre-tokenizer table. A file that names any other family, or any other `tokenizer.ggml.model`
// than `gpt2`, is rejected instead of silently mis-tokenized.
//
// The result borrows `file` for the token and merge strings, so the file must
// outlive the tokenizer. Release the tokenizer with `tokenizer.destroy`; the file
// is never touched by it.
load_tokenizer :: proc(
	file: ^gguf.File,
	allocator := context.allocator,
	loc := #caller_location,
) -> (tok: tokenizer.Tokenizer, err: Tokenizer_Load_Error) {
	tracy.zone("load.tokenizer")
	if file == nil {
		return {}, .Missing_Metadata
	}

	model_name, model_found := gguf.get_string(file, "tokenizer.ggml.model")
	if !model_found {
		return {}, .Missing_Metadata
	}
	if model_name != "gpt2" {
		return {}, .Unsupported_Model
	}

	pre, pre_found := gguf.get_string(file, "tokenizer.ggml.pre")
	if !pre_found {
		return {}, .Missing_Metadata
	}
	pre_type, ignore_merges, pre_ok := tokenizer_pre_settings(pre)
	if !pre_ok {
		return {}, .Unsupported_Pre_Tokenizer
	}

	tokens, tokens_found := gguf.get_string_array(file, "tokenizer.ggml.tokens")
	merges, merges_found := gguf.get_string_array(file, "tokenizer.ggml.merges")
	types, types_found := gguf.get_i32_array(file, "tokenizer.ggml.token_type")
	if !tokens_found || !merges_found || !types_found {
		return {}, .Missing_Metadata
	}
	if len(tokens) == 0 || len(tokens) != len(types) {
		return {}, .Invalid_Metadata
	}

	config := tokenizer.Config {
		pre_type      = pre_type,
		tokens        = tokens,
		merges        = merges,
		token_types   = types,
		bos_id        = NONE_TOKEN_ID,
		eos_id        = NONE_TOKEN_ID,
		add_bos       = false,
		add_eos       = false,
		ignore_merges = ignore_merges,
		clean_spaces  = false,
	}
	if bos, bos_found := gguf.get_i32(file, "tokenizer.ggml.bos_token_id"); bos_found {
		config.bos_id = bos
	}
	if eos, eos_found := gguf.get_i32(file, "tokenizer.ggml.eos_token_id"); eos_found {
		config.eos_id = eos
	}
	if add_bos, add_bos_found := gguf.get_bool(file, "tokenizer.ggml.add_bos_token"); add_bos_found {
		config.add_bos = add_bos
	}
	if add_eos, add_eos_found := gguf.get_bool(file, "tokenizer.ggml.add_eos_token"); add_eos_found {
		config.add_eos = add_eos
	}
	if clean_spaces, clean_found := gguf.get_bool(file, "tokenizer.ggml.clean_spaces"); clean_found {
		config.clean_spaces = clean_spaces
	}

	built, init_err := tokenizer.init(config, allocator)
	if init_err != .None {
		return {}, .Invalid_Metadata
	}
	return built, .None
}

// tokenizer_pre_settings maps a `tokenizer.ggml.pre` value onto the pre-tokenizer
// the tokenizer package implements and its merge policy.
@(private)
tokenizer_pre_settings :: proc(pre: string) -> (kind: tokenizer.Pre_Type, ignore_merges: bool, ok: bool) {
	switch pre {
	case "lfm2":
		return .Lfm2, true, true
	case "qwen4", "qwen35":
		return .Qwen4, true, true
	case "inkling2":
		return .Inkling2, true, true
	}
	return .Default, false, false
}
