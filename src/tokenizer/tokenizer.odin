package tokenizer

import "core:unicode"
import "core:unicode/utf8"
@(require) import "core:fmt"
import tracy "../tracy"

// Pre_Type selects the pre-tokenizer: Lfm2 and Qwen4 are Llama-3 style
// regexes, Inkling2 is the GPT-4o regex (split_gpt4o.odin).
Pre_Type :: enum {Default, Lfm2, Qwen4, Inkling2}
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
	// Special tokens grouped by their first byte, longest first inside a group,
	// so a scan at one position compares only the tokens that can start there.
	special_by_first: map[u8][dynamic]Special_Entry,
}

Tokenize_Error :: enum {None, Invalid_Config, Allocation_Failed}

Merge_Pair :: struct {left, right: string}

// BPE_Symbol is one symbol of a piece while it is being merged: the byte range it
// covers in the encoded piece and its neighbours in a doubly linked list of the
// symbols still standing. A merge unlinks its right symbol, so the list stays
// valid without shifting the tail the way a compacted array needs to.
BPE_Symbol :: struct {
	start: int,
	end:   int,
	prev:  i32,
	next:  i32,
	// gen counts how often the symbol absorbed its right neighbour, so a queued
	// pair can tell that the symbol it named no longer covers the same bytes.
	gen:   i32,
	live:  bool,
}

// BPE_Merge is one queued merge: the two neighbouring symbols to join, and the
// rank that orders it against every other queued pair. Ordering by rank first
// and leftmost symbol second reproduces a full rescan of the symbol list, which
// takes the lowest-ranked pair and, on a tie, the first one it meets.
BPE_Merge :: struct {
	rank:      int,
	left:      i32,
	right:     i32,
	left_gen:  i32,
	right_gen: i32,
}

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
	tokenizer.special_by_first = make(map[u8][dynamic]Special_Entry, allocator)
	// Both hot lookups are filled exactly once below, so reserve their final size
	// up front instead of letting a quarter-million entries rehash on the way in.
	if reserve(&tokenizer.vocab, len(config.tokens)) != nil ||
	   reserve(&tokenizer.merge_ranks, len(config.merges)) != nil {
		destroy(&tokenizer)
		return {}, .Allocation_Failed
	}
	for token, id in config.tokens {
		tokenizer.vocab[token] = i32(id)
		kind := i32(Token_Type.Normal)
		if id < len(config.token_types) {
			kind = config.token_types[id]
		}
		if kind == i32(Token_Type.Unknown) || kind == i32(Token_Type.Control) || kind == i32(Token_Type.User_Defined) {
			tokenizer.special_ids[token] = i32(id)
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
	if t.config.pre_type == .Inkling2 {
		split_pieces_gpt4o(text, runes[:], starts[:], &pieces)
		delete(runes)
		delete(starts)
		return pieces[:], .None
	}
	is_space :=proc(r: rune) -> bool { return unicode.is_space(r) }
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

// bpe_merge_before reports whether `a` is the next pair to merge: the lowest
// rank wins and, among equal ranks, the leftmost pair.
@(private)
bpe_merge_before :: proc(a, b: BPE_Merge) -> bool {
	return a.rank < b.rank || (a.rank == b.rank && a.left < b.left)
}

// bpe_heap_push stores `entry` at `count^` and restores the min-heap invariant.
@(private)
bpe_heap_push :: proc(heap: []BPE_Merge, count: ^int, entry: BPE_Merge) {
	at := count^
	count^ = at + 1
	heap[at] = entry
	for at > 0 {
		parent := (at - 1) / 2
		if !bpe_merge_before(heap[at], heap[parent]) {
			break
		}
		heap[at], heap[parent] = heap[parent], heap[at]
		at = parent
	}
}

// bpe_heap_pop removes and returns the next pair to merge.
@(private)
bpe_heap_pop :: proc(heap: []BPE_Merge, count: ^int) -> BPE_Merge {
	top := heap[0]
	count^ -= 1
	if count^ == 0 {
		return top
	}
	heap[0] = heap[count^]
	at := 0
	for {
		left := 2*at + 1
		if left >= count^ {
			break
		}
		best := left
		if right := left + 1; right < count^ && bpe_merge_before(heap[right], heap[left]) {
			best = right
		}
		if !bpe_merge_before(heap[best], heap[at]) {
			break
		}
		heap[at], heap[best] = heap[best], heap[at]
		at = best
	}
	return top
}

// bpe_queue_pair queues the merge of the neighbouring `symbols[left]` and
// `symbols[right]`, unless the merge table does not know that pair.
@(private)
bpe_queue_pair :: proc(
	t: ^Tokenizer,
	encoded: string,
	symbols: []BPE_Symbol,
	heap: []BPE_Merge,
	count: ^int,
	left, right: i32,
) {
	a, b := symbols[left], symbols[right]
	if rank, ok := t.merge_ranks[Merge_Pair{encoded[a.start:a.end], encoded[b.start:b.end]}]; ok {
		entry := BPE_Merge {
			rank      = rank,
			left      = left,
			right     = right,
			left_gen  = a.gen,
			right_gen = b.gen,
		}
		bpe_heap_push(heap, count, entry)
	}
}

// bpe_merge_is_stale reports whether a queued pair no longer names two adjacent,
// unchanged symbols, which happens when the pair was superseded by a merge.
@(private)
bpe_merge_is_stale :: proc(symbols: []BPE_Symbol, merge: BPE_Merge) -> bool {
	left, right := symbols[merge.left], symbols[merge.right]
	if !left.live || !right.live || left.next != merge.right {
		return true
	}
	return left.gen != merge.left_gen || right.gen != merge.right_gen
}

encode_piece :: proc(t: ^Tokenizer, piece: string, output: ^[dynamic]i32, allocator := context.allocator) {
	encoded, _ := encode_bytes(piece, allocator)
	if t.config.ignore_merges {
		if id, ok := t.vocab[encoded]; ok { append(output, id); delete(encoded, allocator); return }
	}
	symbol_count := 0
	for i := 0; i < len(encoded); {
		_, n := utf8.decode_rune_in_string(encoded[i:])
		if n <= 0 { break }
		symbol_count += 1
		i += n
	}
	if symbol_count > 0 {
		symbols := make([]BPE_Symbol, symbol_count, allocator)
		defer delete(symbols, allocator)
		for i, at := 0, 0; i < len(encoded); at += 1 {
			_, n := utf8.decode_rune_in_string(encoded[i:])
			if n <= 0 { break }
			symbols[at] = BPE_Symbol{start = i, end = i + n, prev = i32(at - 1), next = i32(at + 1), live = true}
			i += n
		}
		symbols[symbol_count-1].next = -1
		queued := 0
		// A single symbol cannot merge, so the queue and the walk below skip it.
		if symbol_count > 1 {
			// Each merge queues at most two replacement pairs and there are fewer
			// than `symbol_count` merges, so three slots per symbol bound the queue.
			heap := make([]BPE_Merge, 3*symbol_count, allocator)
			defer delete(heap, allocator)
			for i in 0 ..< symbol_count - 1 {
				bpe_queue_pair(t, encoded, symbols, heap, &queued, i32(i), i32(i + 1))
			}
			for queued > 0 {
				merge := bpe_heap_pop(heap, &queued)
				if bpe_merge_is_stale(symbols, merge) {
					continue
				}
				left, right := merge.left, merge.right
				symbols[left].end = symbols[right].end
				symbols[left].next = symbols[right].next
				symbols[left].gen += 1
				symbols[right].live = false
				if symbols[right].next >= 0 {
					symbols[symbols[right].next].prev = left
				}
				if prev := symbols[left].prev; prev >= 0 {
					bpe_queue_pair(t, encoded, symbols, heap, &queued, prev, left)
				}
				if next := symbols[left].next; next >= 0 {
					bpe_queue_pair(t, encoded, symbols, heap, &queued, left, next)
				}
			}
		}
		// Symbol 0 has no left neighbour, so it is only ever the left half of a
		// merge and always stays live: walking the list from there visits the piece.
		for at := i32(0); at >= 0; at = symbols[at].next {
			fragment := encoded[symbols[at].start:symbols[at].end]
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
	}
	delete(encoded, allocator)
}

encode_segment :: proc(t: ^Tokenizer, text: string, output: ^[dynamic]i32, allocator := context.allocator) {
	pieces, _ := split_pieces(t, text, allocator)
	for piece in pieces { encode_piece(t, piece, output, allocator) }
	delete(pieces, allocator)
}

// Encodes text, optionally recognizing literal special-token spellings.
encode :: proc(t: ^Tokenizer, text: string, parse_special: bool, allocator := context.allocator) -> ([]i32, Tokenize_Error) {
	if parse_special {
		return encode_protected(t, text, nil, allocator)
	}
	whole := [1][2]int{{0, len(text)}}
	return encode_protected(t, text, whole[:], allocator)
}

// encode_protected encodes text and recognizes control-token spellings only
// outside `protected`, a sorted list of non-overlapping [start, end) byte
// ranges. A chat server passes the ranges that hold request text, so a user
// who types `<|im_start|>` gets those characters, not a new turn. Added
// (user-defined) tokens such as `<think>` match everywhere, as with
// parse_special off. Plain text between matches is encoded as one segment
// across range borders, so the ranges change no merge.
encode_protected :: proc(t: ^Tokenizer, text: string, protected: [][2]int, allocator := context.allocator) -> ([]i32, Tokenize_Error) {
	z := tracy.zone("tok.encode")
	when !tracy.ENABLED {
		_ = z
	}
	ids := make([dynamic]i32, allocator)
	when tracy.ENABLED {
		defer tracy.zone_text(z, fmt.tprintf("bytes=%d tokens=%d", len(text), len(ids)))
	}
	if t.config.add_bos { append(&ids, t.config.bos_id) }
	position, plain_start := 0, 0
	range_index := 0
	for position < len(text) {
		for range_index < len(protected) && protected[range_index][1] <= position { range_index += 1 }
		inside := range_index < len(protected) && protected[range_index][0] <= position
		match, match_id := "", i32(0)
		if group, ok := t.special_by_first[text[position]]; ok {
			for entry in group {
				if inside && entry.kind != i32(Token_Type.User_Defined) { continue }
				// A control token that starts outside a protected range must
				// not reach into one.
				if !inside && entry.kind != i32(Token_Type.User_Defined) && range_index < len(protected) && position + len(entry.token) > protected[range_index][0] { continue }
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

// Appends one token's byte-level contribution to `out`.
@(private)
decode_token_into :: proc(t: ^Tokenizer, id: i32, out: ^[dynamic]u8) -> Tokenize_Error {
	if id < 0 || int(id) >= len(t.config.tokens) { return .Invalid_Config }
	token := t.config.tokens[id]
	kind := i32(Token_Type.Normal)
	if int(id) < len(t.config.token_types) { kind = t.config.token_types[id] }
	if kind == i32(Token_Type.Control) || kind == i32(Token_Type.Unknown) || kind == i32(Token_Type.Unused) { return .None }
	for i := 0; i < len(token); {
		r, n := utf8.decode_rune_in_string(token[i:])
		if n <= 0 { break }
		if b, ok := byte_from_rune(r); ok { append(out, b) }
		i += n
	}
	return .None
}

// Decodes one token into its byte-level contribution.
decode_token :: proc(t: ^Tokenizer, id: i32, allocator := context.allocator) -> (string, Tokenize_Error) {
	out := make([dynamic]u8, allocator)
	if err := decode_token_into(t, id, &out); err != .None {
		delete(out)
		return "", err
	}
	return string(out[:]), .None
}

// Decodes token IDs to UTF-8 text.
//
// The returned string owns its bytes: the caller must `delete` it with the same
// allocator. On error nothing is returned and nothing needs deleting.
decode :: proc(t: ^Tokenizer, ids: []i32, allocator := context.allocator) -> (string, Tokenize_Error) {
	z := tracy.zone("tok.decode")
	when !tracy.ENABLED {
		_ = z
	}
	out := make([dynamic]u8, allocator)
	when tracy.ENABLED {
		defer tracy.zone_text(z, fmt.tprintf("bytes=%d tokens=%d", len(out), len(ids)))
	}
	// One buffer for every token, so a long decode does not allocate per token.
	scratch := make([dynamic]u8, allocator)
	defer delete(scratch)
	for id in ids {
		clear(&scratch)
		if err := decode_token_into(t, id, &scratch); err != .None {
			delete(out)
			return "", err
		}
		if len(scratch) > 0 { append(&out, ..scratch[:]) }
	}
	return string(out[:]), .None
}

// align returns `ids` with the tokens of `held` in each part, from the start, where
// both spell the same text. A model can write a text with other tokens than `encode`
// does, thus an answer that comes back as text differs from the tokens that the KV
// cache holds, but not in its text. A token that is not plain text is only equal to
// itself. The result is `ids` when nothing changes, else a new slice.
align :: proc(t: ^Tokenizer, ids, held: []i32, allocator := context.allocator) -> []i32 {
	// The text since the last position where a token ends in both lists.
	text, held_text: [dynamic]u8
	text.allocator, held_text.allocator = allocator, allocator
	defer delete(text)
	defer delete(held_text)
	i, j, same, held_same := 0, 0, 0, 0
	changed := false
	for {
		if len(text) == len(held_text) {
			changed ||= len(text) > 0
			same, held_same = i, j
			clear(&text)
			clear(&held_text)
			if i == len(ids) || j == len(held) {
				break
			}
			if ids[i] == held[j] {
				i += 1
				j += 1
				continue
			}
		}
		compared := min(len(text), len(held_text))
		if len(text) <= len(held_text) {
			if i == len(ids) || !align_append(t, ids[i], &text) {
				break
			}
			i += 1
		} else {
			if j == len(held) || !align_append(t, held[j], &held_text) {
				break
			}
			j += 1
		}
		end := min(len(text), len(held_text))
		if string(text[compared:end]) != string(held_text[compared:end]) {
			break
		}
	}
	if !changed {
		return ids
	}
	result := make([]i32, held_same+len(ids)-same, allocator)
	copy(result, held[:held_same])
	copy(result[held_same:], ids[same:])
	return result
}

@(private)
align_append :: proc(t: ^Tokenizer, id: i32, text: ^[dynamic]u8) -> bool {
	if id < 0 || int(id) >= len(t.config.tokens) || t.config.tokens[id] in t.special_ids {
		return false
	}
	before := len(text)
	return decode_token_into(t, id, text) == .None && len(text) > before
}
