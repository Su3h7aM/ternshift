package model

import "core:mem"
import "core:slice"
import "../cpu"
import "../quant"

// LFM3_KV_Cache is the key and value history of one attention layer.
//
// Each of `k` and `v` holds all F32 rows or one scratch row when its history
// is packed. A full-attention layer keeps `max_seq` slots and
// `ring` is false, so position `p` lives at slot `p`. An SWA layer only ever
// reads the last `sliding_window` positions, so it keeps exactly that many slots
// and `ring` is true, making position `p` live at slot `p % slots` and letting
// the cache wrap instead of growing with the context.
LFM3_KV_Cache :: struct {
	slots: int,
	dim:   int,
	ring:  bool,
	k:     []f32,
	v:     []f32,
	k_type, v_type: quant.KV_Cache_Type,
	k_data, v_data: []u8,
}

// LFM3_Conv_State is the ShortConv history of one ShortConv layer.
//
// `state` holds `taps - 1` columns of `channels` floats, oldest column first,
// which is the six columns an `l_cache = 7` convolution needs before the current
// token. `lfm3_conv_history` borrows the columns and `lfm3_conv_commit` slides
// them once the current token has been consumed.
LFM3_Conv_State :: struct {
	taps:     int,
	channels: int,
	state:    []f32,
}

// LFM3_Scratch is every activation one decode step needs, sized for the model
// and reused in place. A step therefore allocates nothing.
//
// Vector widths follow `lfm3_spec.md`: `attn_gate` has one scalar per query
// head, `bcx` holds the three ShortConv projections (B, C and x), `conv_out`
// holds the convolved channels. `conv_weight` holds the tap-major kernel of
// the current ShortConv layer. The FFN gate buffer also holds its SwiGLU result.
LFM3_Scratch :: struct {
	x:            []f32,
	h:            []f32,
	q:            []f32,
	k:            []f32,
	v:            []f32,
	attn_out:     []f32,
	attn_gate:    []f32,
	bcx:          []f32,
	conv_out:     []f32,
	conv_weight:  []f32,
	ffn_gate:     []f32,
	ffn_up:       []f32,
	logits:       []f32,
}

// LFM3_State is the pre-allocated inference state of one LFM3 model: the KV
// cache of every attention layer, the convolution history of every ShortConv
// layer, and the activation scratch of a single decode step.
//
// `cfg` is a copy of the geometry the state was built for, and it still refers
// to the config's per-layer slices, so those must outlive the state. The state
// owns every slice in `kv`, `conv` and `scratch`; `lfm3_state_destroy` releases
// them and a zero state is a valid destroy target.
LFM3_State :: struct {
	allocator: mem.Allocator,
	cfg:       LFM3_Config,
	max_seq:   int,
	// pos is the position the next decode step writes.
	pos:       int,
	kv:        []LFM3_KV_Cache,
	conv:      []LFM3_Conv_State,
	scratch:   LFM3_Scratch,
	tap_layers: []i32,
	tap_buf:    []f32,
}

// lfm3_state_init allocates every buffer a decode step needs: one KV cache per
// attention layer (full attention gets `max_seq` slots, SWA gets
// `min(max_seq, sliding_window)` wrapped as a ring), one convolution history per
// ShortConv layer, and the activation scratch of a single token.
//
// `max_seq` bounds the positions the state can hold; it may not exceed the
// config's `context_length`. On failure every buffer already acquired is
// released and the zero state is returned.
lfm3_state_init :: proc(
	cfg: ^LFM3_Config,
	max_seq: int,
	cache_type_k: quant.KV_Cache_Type = .Auto,
	cache_type_v: quant.KV_Cache_Type = .Auto,
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	state: LFM3_State,
	err: mem.Allocator_Error,
) #optional_allocator_error {
	ensure(cfg != nil, "config must not be nil")
	ensure(cfg.block_count > 0, "config has no layers")
	ensure(len(cfg.head_count_kv) == cfg.block_count, "head_count_kv must cover every layer")
	ensure(len(cfg.sliding_window_pattern) == cfg.block_count, "sliding_window_pattern must cover every layer")
	ensure(max_seq > 0, "max_seq must be positive")
	if cfg.context_length > 0 {
		ensure(max_seq <= cfg.context_length, "max_seq exceeds the model context length")
	}

	key_type := quant.KV_Cache_Type.F32 if cache_type_k == .Auto else cache_type_k
	value_type := quant.KV_Cache_Type.F32 if cache_type_v == .Auto else cache_type_v
	if quant.kv_row_bytes(key_type, cfg.key_length) == 0 || quant.kv_row_bytes(value_type, cfg.value_length) == 0 {
		return {}, .Invalid_Argument
	}
	state.allocator = allocator
	state.cfg = cfg^
	state.max_seq = max_seq
	defer if err != nil {
		lfm3_state_destroy(&state)
	}

	state.kv = make([]LFM3_KV_Cache, cfg.block_count, allocator, loc) or_return
	state.conv = make([]LFM3_Conv_State, cfg.block_count, allocator, loc) or_return

	for layer in 0 ..< cfg.block_count {
		kind := lfm3_layer_kind(cfg, layer)
		switch kind {
		case .ShortConv:
			columns := cfg.shortconv_l_cache - 1
			history := make([]f32, columns * cfg.embedding_length, allocator, loc) or_return
			state.conv[layer] = LFM3_Conv_State {
				taps     = cfg.shortconv_l_cache,
				channels = cfg.embedding_length,
				state    = history,
			}
		case .Full_Attn, .SWA_Attn:
			slots := max_seq
			ring := false
			if kind == .SWA_Attn && cfg.sliding_window < slots {
				slots = cfg.sliding_window
				ring = true
			}
			dim := lfm3_kv_dim(cfg, layer)
			cache := &state.kv[layer]
			cache^ = LFM3_KV_Cache {
				slots = slots,
				dim   = dim,
				ring  = ring,
				k_type = key_type,
				v_type = value_type,
			}
			cache.k = make([]f32, dim * (slots if key_type == .F32 else 1), allocator, loc) or_return
			cache.v = make([]f32, dim * (slots if value_type == .F32 else 1), allocator, loc) or_return
			if key_type != .F32 {
				cache.k_data = make([]u8, slots*quant.kv_row_bytes(key_type, dim), allocator, loc) or_return
			}
			if value_type != .F32 {
				cache.v_data = make([]u8, slots*quant.kv_row_bytes(value_type, dim), allocator, loc) or_return
			}
		}
	}

	q_dim := cfg.head_count * cfg.key_length
	out_dim := cfg.head_count * cfg.value_length
	kv_dim := 0
	for kv_heads in cfg.head_count_kv {
		kv_dim = max(kv_dim, int(kv_heads) * cfg.value_length)
	}

	scratch := &state.scratch
	scratch.x = make([]f32, cfg.embedding_length, allocator, loc) or_return
	scratch.h = make([]f32, cfg.embedding_length, allocator, loc) or_return
	scratch.q = make([]f32, q_dim, allocator, loc) or_return
	scratch.k = make([]f32, kv_dim, allocator, loc) or_return
	scratch.v = make([]f32, kv_dim, allocator, loc) or_return
	scratch.attn_out = make([]f32, out_dim, allocator, loc) or_return
	scratch.attn_gate = make([]f32, cfg.head_count, allocator, loc) or_return
	scratch.bcx = make([]f32, 3 * cfg.embedding_length, allocator, loc) or_return
	scratch.conv_out = make([]f32, cfg.embedding_length, allocator, loc) or_return
	scratch.conv_weight = make([]f32, cfg.shortconv_l_cache * cfg.embedding_length, allocator, loc) or_return
	scratch.ffn_gate = make([]f32, cfg.feed_forward_length, allocator, loc) or_return
	scratch.ffn_up = make([]f32, cfg.feed_forward_length, allocator, loc) or_return
	scratch.logits = make([]f32, cfg.vocab_size, allocator, loc) or_return
	return
}

// lfm3_state_reset clears every KV cache and convolution history and rewinds the
// position to zero, so the state can serve a fresh sequence. Scratch buffers are
// left untouched because each decode step overwrites what it reads.
lfm3_state_reset :: proc(state: ^LFM3_State) {
	ensure(state != nil, "state must not be nil")
	for &cache in state.kv {
		slice.zero(cache.k)
		slice.zero(cache.v)
		slice.zero(cache.k_data)
		slice.zero(cache.v_data)
	}
	for &conv in state.conv {
		slice.zero(conv.state)
	}
	state.pos = 0
}

// lfm3_state_destroy releases every buffer the state owns. A zero state, and a
// second call, are no-ops.
lfm3_state_destroy :: proc(state: ^LFM3_State) {
	if state == nil {
		return
	}
	allocator := state.allocator
	for &cache in state.kv {
		delete(cache.k, allocator)
		delete(cache.v, allocator)
		delete(cache.k_data, allocator)
		delete(cache.v_data, allocator)
	}
	delete(state.kv, allocator)
	for &conv in state.conv {
		delete(conv.state, allocator)
	}
	delete(state.conv, allocator)

	scratch := &state.scratch
	delete(scratch.x, allocator)
	delete(scratch.h, allocator)
	delete(scratch.q, allocator)
	delete(scratch.k, allocator)
	delete(scratch.v, allocator)
	delete(scratch.attn_out, allocator)
	delete(scratch.attn_gate, allocator)
	delete(scratch.bcx, allocator)
	delete(scratch.conv_out, allocator)
	delete(scratch.conv_weight, allocator)
	delete(scratch.ffn_gate, allocator)
	delete(scratch.ffn_up, allocator)
	delete(scratch.logits, allocator)

	state^ = {}
}

// lfm3_kv_slot maps a sequence position onto the cache slot that holds it.
// A full-attention cache keeps one slot per position; a ring cache wraps.
lfm3_kv_slot :: proc(cache: ^LFM3_KV_Cache, pos: int) -> int {
	ensure(cache != nil, "cache must not be nil")
	ensure(pos >= 0, "position must not be negative")
	if cache.ring {
		ensure(cache.slots > 0, "ring cache has no slots")
		return pos % cache.slots
	}
	ensure(pos < cache.slots, "position beyond the full-attention cache")
	return pos
}

// lfm3_kv_store records the key and value of one position.
lfm3_kv_store :: proc(cache: ^LFM3_KV_Cache, pos: int, k, v: []f32) {
	ensure(len(k) == cache.dim && len(v) == cache.dim, "key and value width must match the cache")
	slot := lfm3_kv_slot(cache, pos)
	lfm3_store_row(cache.k_type, cache.k_data, cache.k, slot, k)
	lfm3_store_row(cache.v_type, cache.v_data, cache.v, slot, v)
}

@(private)
lfm3_store_row :: proc(dtype: quant.KV_Cache_Type, data: []u8, rows: []f32, slot: int, src: []f32) {
	if data == nil {
		copy(rows[slot*len(src):], src)
		return
	}
	stride := quant.kv_row_bytes(dtype, len(src))
	quant.quantize_kv_row(dtype, src, data[slot*stride:][:stride])
}

// lfm3_kv_rows returns the key and value rows stored in one slot. The rows
// borrow the cache until the next read or write.
lfm3_kv_rows :: proc(cache: ^LFM3_KV_Cache, slot: int) -> (k, v: []f32) {
	ensure(cache != nil, "cache must not be nil")
	ensure(slot >= 0 && slot < cache.slots, "slot out of range")
	start := slot*cache.dim
	return cpu.kv_decode_row({cache.k_type, cache.k_data, cache.k}, start, cache.dim),
		cpu.kv_decode_row({cache.v_type, cache.v_data, cache.v}, start, cache.dim)
}

// lfm3_conv_history returns the `taps - 1` retained input columns of a ShortConv
// layer, oldest column first. The result borrows the state.
lfm3_conv_history :: proc(conv: ^LFM3_Conv_State) -> []f32 {
	ensure(conv != nil, "conv state must not be nil")
	return conv.state
}

// lfm3_conv_commit records `newest` as the most recent input column and drops
// the oldest one, keeping exactly `taps - 1` columns.
lfm3_conv_commit :: proc(conv: ^LFM3_Conv_State, newest: []f32) {
	ensure(conv != nil, "conv state must not be nil")
	ensure(len(newest) == conv.channels, "input column width must match the conv state")
	columns := conv.taps - 1
	if columns <= 0 {
		return
	}
	// Shift towards the front, one column at a time. Copying forward is safe
	// because every destination index is below its source index.
	for index in 0 ..< (columns - 1) * conv.channels {
		conv.state[index] = conv.state[index + conv.channels]
	}
	copy(conv.state[(columns - 1) * conv.channels:], newest)
}
