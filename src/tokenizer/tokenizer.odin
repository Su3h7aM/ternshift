package tokenizer

import "core:unicode"
import "core:unicode/utf8"

Pre_Type :: enum {Default, Lfm2, Qwen4}
Token_Type :: enum i32 {Normal = 1, Unknown = 2, Control = 3, User_Defined = 4, Unused = 5}

Config :: struct {
	pre_type: Pre_Type,
	tokens: []string,
	merges: []string,
	token_types: []i32,
	bos_id: i32,
	eos_id: i32,
	add_bos: bool,
	add_eos: bool,
	ignore_merges: bool,
	clean_spaces: bool,
}

// One special token, as stored in the first-byte index.
Special_Entry :: struct {
	token: string,
	id:    i32,
	kind:  i32,
}

Tokenizer :: struct {
	config: Config,
	vocab: map[string]i32,
	merge_ranks: map[Merge_Pair]int,
	special_ids: map[string]i32,
	special_types: map[string]i32,
	// Special tokens grouped by their first byte, longest first inside a group,
	// so a scan at one position compares only the tokens that can start there.
	special_by_first: map[u8][dynamic]Special_Entry,
}

Tokenize_Error :: enum {None, Invalid_Config, Allocation_Failed}

Merge_Pair :: struct {left, right: string}
Symbol :: struct {start, end: int}

// Initializes lookup tables. The tokenizer borrows all slices in config; keep them alive until destroy.
init :: proc(config: Config, allocator := context.allocator) -> (tokenizer: Tokenizer, err: Tokenize_Error) {
	vocab_size := len(config.tokens)
	if config.bos_id < -1 || int(config.bos_id) >= vocab_size || (config.add_bos && config.bos_id == -1) {
		return {}, .Invalid_Config
	}
	if config.eos_id < -1 || int(config.eos_id) >= vocab_size || (config.add_eos && config.eos_id == -1) {
		return {}, .Invalid_Config
	}
	tokenizer.config = config
	tokenizer.vocab = make(map[string]i32, allocator)
	tokenizer.merge_ranks = make(map[Merge_Pair]int, allocator)
	tokenizer.special_ids = make(map[string]i32, allocator)
	tokenizer.special_types = make(map[string]i32, allocator)
	tokenizer.special_by_first = make(map[u8][dynamic]Special_Entry, allocator)
	for token, id in config.tokens {
		tokenizer.vocab[token] = i32(id)
		kind := i32(Token_Type.Normal)
		if id < len(config.token_types) {
			kind = config.token_types[id]
		}
		if kind == i32(Token_Type.Unknown) || kind == i32(Token_Type.Control) || kind == i32(Token_Type.User_Defined) {
			tokenizer.special_ids[token] = i32(id)
			tokenizer.special_types[token] = kind
			if len(token) > 0 {
				group, found := tokenizer.special_by_first[token[0]]
				if !found {
					group = make([dynamic]Special_Entry, allocator)
				}
				// Insertion sort by length, so every group ends up longest first
				// and the first hit of a scan is the longest match.
				at := len(group)
				append(&group, Special_Entry{token, i32(id), kind})
				for at > 0 && len(group[at-1].token) < len(token) {
					group[at] = group[at-1]
					at -= 1
				}
				group[at] = Special_Entry{token, i32(id), kind}
				tokenizer.special_by_first[token[0]] = group
			}
		}
	}
	for merge, rank in config.merges {
		space := -1
		for i in 0..<len(merge) {
			if merge[i] == ' ' { space = i; break }
		}
		if space > 0 && space+1 < len(merge) {
			tokenizer.merge_ranks[Merge_Pair{merge[:space], merge[space+1:]}] = rank
		}
	}
	return tokenizer, .None
}

destroy :: proc(tokenizer: ^Tokenizer) {
	delete(tokenizer.vocab)
	delete(tokenizer.merge_ranks)
	delete(tokenizer.special_ids)
	delete(tokenizer.special_types)
	for _, group in tokenizer.special_by_first {
		delete(group)
	}
	delete(tokenizer.special_by_first)
}

byte_rune :: proc(b: u8) -> rune {
	if (0x21 <= b && b <= 0x7e) || (0xa1 <= b && b <= 0xac) || (0xae <= b && b <= 0xff) {
		return rune(b)
	}
	if b <= 0x20 { return rune(0x100 + int(b)) }
	if 0x7f <= b && b <= 0xa0 { return rune(0x121 + int(b) - 0x7f) }
	return 0x143
}

encode_bytes :: proc(text: string, allocator := context.allocator) -> (string, Tokenize_Error) {
	out := make([dynamic]u8, allocator)
	for b in transmute([]u8)text {
		r := byte_rune(b)
		buf, n := utf8.encode_rune(r)
		for i in 0..<n { append(&out, buf[i]) }
	}
	return string(out[:]), .None
}

byte_from_rune :: proc(r: rune) -> (u8, bool) {
	if (0x21 <= r && r <= 0x7e) || (0xa1 <= r && r <= 0xac) || (0xae <= r && r <= 0xff) {
		return u8(r), true
	}
	if 0x100 <= r && r <= 0x120 { return u8(r - 0x100), true }
	if 0x121 <= r && r <= 0x142 { return u8(r - 0x121 + 0x7f), true }
	if r == 0x143 { return 0xad, true }
	return 0, false
}



decode_bytes :: proc(encoded: string, allocator := context.allocator) -> (string, Tokenize_Error) {
	out := make([dynamic]u8, allocator)
	for i := 0; i < len(encoded); {
		r, n := utf8.decode_rune_in_string(encoded[i:])
		if n <= 0 { break }
		b, ok := byte_from_rune(r)
		if ok { append(&out, b) }
		i += n
	}
	return string(out[:]), .None
}

is_mark :: proc(r: rune) -> bool {
	return unicode.is_nonspacing_mark(r) || unicode.is_spacing_mark(r) || unicode.is_enclosing_mark(r)
}

is_letter_or_mark :: proc(t: ^Tokenizer, r: rune) -> bool {
	return unicode.is_letter(r) || (t.config.pre_type == .Qwen4 && is_mark(r))
}

rune_at :: proc(s: string, i: int) -> (rune, int) {
	if i >= len(s) { return 0, 0 }
	r, n := utf8.decode_rune_in_string(s[i:])
	return r, n
}

// Returns UTF-8 byte ranges matching the selected llama.cpp pre-tokenizer.
split_pieces :: proc(t: ^Tokenizer, text: string, allocator := context.allocator) -> ([]string, Tokenize_Error) {
	pieces := make([dynamic]string, allocator)
	runes := make([dynamic]rune, allocator)
	starts := make([dynamic]int, allocator)
	for i := 0; i < len(text); {
		r, n := rune_at(text, i)
		append(&runes, r); append(&starts, i); i += n
	}
	append(&starts, len(text))
	is_space := proc(r: rune) -> bool { return unicode.is_space(r) }
	is_num := proc(r: rune) -> bool { return unicode.is_number(r) }
	for i := 0; i < len(runes); {
		start := i
		r := runes[i]
		if r == '\'' && i+1 < len(runes) {
			next := unicode.to_lower(runes[i+1])
			if next == 's' || next == 't' || next == 'm' || next == 'd' { i += 2 } else if i+2 < len(runes) && ((next == 'r' && unicode.to_lower(runes[i+2]) == 'e') || (next == 'v' && unicode.to_lower(runes[i+2]) == 'e') || (next == 'l' && unicode.to_lower(runes[i+2]) == 'l')) { i += 3 }
		}
		if i == start {
			if r != '\r' && r != '\n' && !is_num(r) && (is_letter_or_mark(t, r) || (i+1 < len(runes) && is_letter_or_mark(t, runes[i+1]))) {
				i += 1
				for i < len(runes) && is_letter_or_mark(t, runes[i]) { i += 1 }
			} else if is_num(r) {
				if t.config.pre_type == .Qwen4 { i += 1 } else { i += 1; for i < len(runes) && is_num(runes[i]) && i-start < 3 { i += 1 } }
			} else {
				// Punctuation includes an optional leading ASCII space and trailing newlines.
				j := i
				if runes[j] == ' ' && j+1 < len(runes) && !is_space(runes[j+1]) && !is_letter_or_mark(t, runes[j+1]) && !is_num(runes[j+1]) { j += 1 }
				if j < len(runes) && !is_space(runes[j]) && !is_letter_or_mark(t, runes[j]) && !is_num(runes[j]) {
					i = j+1
					for i < len(runes) && !is_space(runes[i]) && !is_letter_or_mark(t, runes[i]) && !is_num(runes[i]) { i += 1 }
					for i < len(runes) && (runes[i] == '\r' || runes[i] == '\n') { i += 1 }
				} else {
					count, last_nl := 0, -1
					for i+count < len(runes) && is_space(runes[i+count]) { if runes[i+count] == '\r' || runes[i+count] == '\n' { last_nl = i+count+1 }; count += 1 }
					if count > 0 {
						if last_nl >= 0 { i = last_nl } else if count > 1 && i+count < len(runes) { i += count-1 } else { i += count }
					} else { i += 1 }
				}
			}
		}
		if i > start { append(&pieces, text[starts[start]:starts[i]]) }
	}
	delete(runes); delete(starts)
	return pieces[:], .None
}

encode_piece :: proc(t: ^Tokenizer, piece: string, output: ^[dynamic]i32, allocator := context.allocator) {
	encoded, _ := encode_bytes(piece, allocator)
	if t.config.ignore_merges {
		if id, ok := t.vocab[encoded]; ok { append(output, id); delete(encoded, allocator); return }
	}
	symbols := make([dynamic]Symbol, allocator)
	for i := 0; i < len(encoded); {
		_, n := utf8.decode_rune_in_string(encoded[i:])
		if n <= 0 { break }
		append(&symbols, Symbol{i, i+n}); i += n
	}
	symbol_count := len(symbols)
	for {
		best_rank := 1<<30
		best_index := -1
		for i := 0; i+1 < symbol_count; i += 1 {
			if rank, ok := t.merge_ranks[Merge_Pair{encoded[symbols[i].start:symbols[i].end], encoded[symbols[i+1].start:symbols[i+1].end]}]; ok && rank < best_rank { best_rank = rank; best_index = i }
		}
		if best_index < 0 { break }
		symbols[best_index].end = symbols[best_index+1].end
		for j := best_index+1; j+1 < symbol_count; j += 1 { symbols[j] = symbols[j+1] }
		symbol_count -= 1
	}
	for i := 0; i < symbol_count; i += 1 {
		symbol := symbols[i]
		fragment := encoded[symbol.start:symbol.end]
		if id, ok := t.vocab[fragment]; ok {
			append(output, id)
			continue
		}
		// Not a token: fall back to one token per encoded byte, as llama.cpp does.
		for atom_start := 0; atom_start < len(fragment); {
			_, n := utf8.decode_rune_in_string(fragment[atom_start:])
			if n <= 0 { break }
			if atom_id, found := t.vocab[fragment[atom_start:atom_start+n]]; found { append(output, atom_id) }
			atom_start += n
		}
	}
	delete(symbols)
	delete(encoded, allocator)
}

encode_segment :: proc(t: ^Tokenizer, text: string, output: ^[dynamic]i32, allocator := context.allocator) {
	pieces, _ := split_pieces(t, text, allocator)
	for piece in pieces { encode_piece(t, piece, output, allocator) }
	delete(pieces, allocator)
}

// Encodes text, optionally recognizing literal special-token spellings.
encode :: proc(t: ^Tokenizer, text: string, parse_special: bool, allocator := context.allocator) -> ([]i32, Tokenize_Error) {
	ids := make([dynamic]i32, allocator)
	if t.config.add_bos { append(&ids, t.config.bos_id) }
	position, plain_start := 0, 0
	for position < len(text) {
		match, match_id := "", i32(0)
		if group, ok := t.special_by_first[text[position]]; ok {
			for entry in group {
				if !parse_special && entry.kind != i32(Token_Type.User_Defined) { continue }
				if len(entry.token) <= len(text)-position && text[position:position+len(entry.token)] == entry.token {
					match, match_id = entry.token, entry.id
					break
				}
			}
		}
		if match == "" { _, n := rune_at(text, position); position += n; continue }
		if position > plain_start { encode_segment(t, text[plain_start:position], &ids, allocator) }
		append(&ids, match_id); position += len(match); plain_start = position
	}
	if plain_start < len(text) { encode_segment(t, text[plain_start:], &ids, allocator) }
	if t.config.add_eos { append(&ids, t.config.eos_id) }
	return ids[:], .None
}

// Decodes one token into its byte-level contribution.
decode_token :: proc(t: ^Tokenizer, id: i32, allocator := context.allocator) -> (string, Tokenize_Error) {
	if id < 0 || int(id) >= len(t.config.tokens) { return "", .Invalid_Config }
	token := t.config.tokens[id]
	kind := i32(Token_Type.Normal)
	if int(id) < len(t.config.token_types) { kind = t.config.token_types[id] }
	if kind == i32(Token_Type.Control) || kind == i32(Token_Type.Unknown) || kind == i32(Token_Type.Unused) { return "", .None }
	return decode_bytes(token, allocator)
}

// Decodes token IDs to UTF-8 text.
//
// The returned string owns its bytes: the caller must `delete` it with the same
// allocator. On error nothing is returned and nothing needs deleting.
decode :: proc(t: ^Tokenizer, ids: []i32, allocator := context.allocator) -> (string, Tokenize_Error) {
	out := make([dynamic]u8, allocator)
	for id in ids {
		part, err := decode_token(t, id, allocator)
		if err != .None { delete(out); return "", err }
		for b in transmute([]u8)part { append(&out, b) }
		if len(part) > 0 { delete(part, allocator) }
	}
	return string(out[:]), .None
}

