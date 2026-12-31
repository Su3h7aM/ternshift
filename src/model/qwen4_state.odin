package model

import "core:mem"
import "core:slice"
import cpu "../cpu"
import tensor "../tensor"

// Qwen4_Recurrent_State is the per-sequence cache of one Gated DeltaNet layer.
//
// `conv` holds the `ssm_conv_kernel - 1` causal-convolution columns of
// `2 * ssm_inner_size` channels, oldest column first. `state` holds the
// `[ssm_time_step_rank, ssm_state_size, ssm_state_size]` recurrent matrix,
// value-head major, and `state[h*state_size*state_size + i*state_size + j]` is
// `S[i][j]` of head `h`.
Qwen4_Recurrent_State :: struct {
	conv:  []f32,
	state: []f32,
}

// Qwen4_Attention_State is the per-sequence cache of one full-attention QSA
// layer: the f16 key and value history at one slot per position, the raw
// indexer keys at one row per position, and the pooled indexer keys at one row
// per complete `compress_ratio` pool.
//
// The caches are f16 like the checkpoint's own decode path, which halves the
// KV footprint and matches the residency plan's per-element width. Pooling
// precedes the indexer key norm and rotation, so `idx_raw` stores the untouched
// projection and `idx_pooled` stores the pooled, normalized and rotated key that
// the sparse selection scores against.
Qwen4_Attention_State :: struct {
	k:          []u16,
	v:          []u16,
	idx_raw:    []u16,
	idx_pooled: []u16,
}

// Qwen4_Ple_State is the layer-1 per-layer embedding state: the dilated
// convolution history, the rolling predecessor tokens the n-gram hash reads,
// the resident f32 copy of `ple_conv1d`, and the cold-table row cache.
//
// `history` is oldest first and stores -1 for a missing predecessor; a decode
// step at position zero clears it. `head_offsets` and `head_vocab_sizes` are the
// config's u64 hash tables narrowed to u32, which is what the hash helper
// consumes.
Qwen4_Ple_State :: struct {
	cache:            PLE_Cold_Cache,
	conv_hist:        []f32,
	conv_weight:      []f32,
	history:          [2]i32,
	head_offsets:     []u32,
	head_vocab_sizes: []u32,
	// has_table is true when the model carries a PLE layer, i.e. when the cache
	// and history buffers are live.
	has_table:        bool,
}

// Qwen4_Scratch is every activation one decode step needs, sized once for the
// model and reused in place so a step allocates nothing. The `arena` fields own
// the memory; the named slices are views into them.
Qwen4_Scratch :: struct {
	arena:       []f32,
	mask_arena:  []bool,
	index_arena: []int,
	row_arena:   []u32,

	embd:      []f32,
	mixed:     []f32,
	layer_out: []f32,
	inject:    []f32,
	head:      []f32,
	logits:    []f32,

	hc_normed:     []f32,
	hc_projection: []f32,
	hc_gate:       []f32,

	gdn_projected:  []f32,
	gdn_conv:       []f32,
	gdn_q:          []f32,
	gdn_k:          []f32,
	gdn_v:          []f32,
	gdn_z:          []f32,
	gdn_beta_alpha: []f32,
	gdn_beta:       []f32,
	gdn_decay:      []f32,
	gdn_rec:        []f32,
	gdn_gated:      []f32,

	attn_q_packed: []f32,
	attn_q:        []f32,
	attn_gate:     []f32,
	attn_k:        []f32,
	attn_v:        []f32,
	attn_out:      []f32,
	attn_scores:   []f32,
	attn_mask:     []bool,

	idx_q:           []f32,
	idx_k_raw:       []f32,
	idx_raw_f32:     []f32,
	idx_pooled_f32:  []f32,
	idx_scores:      []f32,
	idx_scores_work: []f32,
	idx_selected:    []int,
	idx_members:     []int,
	idx_tail:        []int,

	ple_rows:       []u32,
	ple_emb:        []f32,
	ple_key:        []f32,
	ple_value:      []f32,
	ple_key_norm:   []f32,
	ple_query_norm: []f32,
	ple_gated:      []f32,
	ple_norm:       []f32,
	ple_conv:       []f32,
	ple_gates:      []f32,

	router_logits:  []f32,
	router_probs:   []f32,
	experts:        []int,
	expert_weights: []f32,
	expert_outputs: []f32,
	expert_gate:    []f32,
	expert_up:      []f32,
	expert_buf:     []f32,
	expert_down:    []f32,
	routed:         []f32,
	shared_gate:    []f32,
	shared_up:      []f32,
	shared_buf:     []f32,
	shared_out:     []f32,
}

// Qwen4_State is the pre-allocated inference state of one Qwen4 model: the
// recurrent and full-attention caches of every trunk layer, the layer-1
// per-layer embedding history and cold-row cache, the four-stream residual, and
// the activation scratch of a single decode step.
//
// `cfg` is a copy of the geometry the state was built for and still borrows the
// config's per-layer slices, so those must outlive the state. The state owns
// every cache and scratch buffer; `qwen4_state_destroy` releases exactly those
// and never touches the model file. A zero state is a valid destroy target.
Qwen4_State :: struct {
	allocator: mem.Allocator,
	cfg:       Qwen4_Config,
	max_seq:   int,
	// pos is the position the next decode step is expected to write.
	pos:       int,
	rope_pos_delta: int,
	rope_pool: Qwen4_Rope_Pool,
	multimodal: Multimodal_Input,
	multimodal_start: int,
	width:     int,
	streams:   int,
	hidden:    int,
	res_hc:    []f32,
	recurrent: []Qwen4_Recurrent_State,
	attention: []Qwen4_Attention_State,
	ple:       Qwen4_Ple_State,
	scratch:   Qwen4_Scratch,
	fitq:      Qwen4_Fitq_Scratch,
}

// qwen4_state_geometry reports whether the config's independent fields agree on
// one head layout. The loader already rules this out for a loaded model, so a
// failure here can only come from a hand-built config.
@(private)
qwen4_state_geometry :: proc(cfg: ^Qwen4_Config) -> bool {
	if cfg == nil || cfg.trunk_block_count <= 0 || cfg.embedding_length <= 0 {
		return false
	}
	if cfg.hc_count <= 1 || cfg.hc_low_rank <= 0 {
		return false
	}
	if cfg.ssm_state_size <= 0 || cfg.ssm_time_step_rank <= 0 || cfg.ssm_conv_kernel <= 1 {
		return false
	}
	// Q/K use the attention head count, V/Z the time-step rank, all with
	// ssm_state_size channels; one convolution covers the concatenation.
	qk := cfg.head_count*cfg.ssm_state_size
	vv := cfg.ssm_time_step_rank*cfg.ssm_state_size
	if cfg.ssm_inner_size != vv || 2*cfg.ssm_inner_size != 2*qk+vv {
		return false
	}
	if cfg.head_count <= 0 || cfg.head_count_kv <= 0 || cfg.head_count%cfg.head_count_kv != 0 {
		return false
	}
	if cfg.indexer_head_count <= 0 || cfg.indexer_key_length <= 0 || cfg.indexer_top_k <= 0 {
		return false
	}
	if cfg.expert_count <= 0 || cfg.expert_used_count <= 0 || cfg.expert_used_count > cfg.expert_count {
		return false
	}
	if len(cfg.recurrent_layers) < cfg.trunk_block_count || len(cfg.compress_ratios) < cfg.trunk_block_count {
		return false
	}
	full_attention := 0
	for layer in 0 ..< cfg.trunk_block_count {
		if !cfg.recurrent_layers[layer] {
			full_attention += 1
		}
	}
	if full_attention > 0 && qwen4_state_compress_ratio(cfg) <= 1 {
		return false
	}
	if len(cfg.ple.layers) > 0 && cfg.ple.embedding_length <= 0 {
		return false
	}
	return true
}

// qwen4_state_kv_dim is the key and value width of one full-attention layer.
@(private)
qwen4_state_kv_dim :: proc(cfg: ^Qwen4_Config) -> int {
	return cfg.head_count_kv*cfg.key_length
}

// qwen4_state_indexer_key_dim is the indexer key width stored once per cache
// cell. The pool score sums one dot per indexer head against this shared key.
@(private)
qwen4_state_indexer_key_dim :: proc(cfg: ^Qwen4_Config) -> int {
	return cfg.indexer_key_length
}

// qwen4_state_indexer_query_dim is the indexer query width, i.e. all indexer
// heads concatenated.
@(private)
qwen4_state_indexer_query_dim :: proc(cfg: ^Qwen4_Config) -> int {
	return cfg.indexer_head_count*cfg.indexer_key_length
}

// qwen4_state_compress_ratio is the QSA pool size. Every full-attention layer of
// the observed model shares one ratio, so the first non-zero entry defines it.
@(private)
qwen4_state_compress_ratio :: proc(cfg: ^Qwen4_Config) -> int {
	for ratio in cfg.compress_ratios {
		if ratio > 1 {
			return int(ratio)
		}
	}
	return 0
}

// qwen4_state_pool_count is the number of complete QSA pools a sequence of
// `max_seq` positions can produce.
@(private)
qwen4_state_pool_count :: proc(cfg: ^Qwen4_Config, max_seq: int) -> int {
	kpool := qwen4_state_compress_ratio(cfg)
	if kpool <= 1 {
		return 0
	}
	return max_seq/kpool
}

// Qwen4_Bump is a linear allocator over one pre-sized f32 slice.
@(private)
Qwen4_Bump :: struct {
	data: []f32,
	used: int,
}

@(private)
qwen4_bump_take :: proc(bump: ^Qwen4_Bump, count: int) -> []f32 {
	ensure(count >= 0 && bump.used+count <= len(bump.data), "Qwen4 scratch arena is too small")
	out := bump.data[bump.used:bump.used+count]
	bump.used += count
	return out
}

// qwen4_scratch_floats is the exact f32 arena a decode step needs. It is kept
// next to `qwen4_scratch_reserve`, which asserts the two agree, so the sizing can
// never silently drift from the carving.
@(private)
qwen4_scratch_floats :: proc(cfg: ^Qwen4_Config, max_seq: int) -> int {
	w := cfg.embedding_length
	s := cfg.hc_count
	h := s*w
	qk := cfg.head_count*cfg.ssm_state_size
	vv := cfg.ssm_time_step_rank*cfg.ssm_state_size
	attn_out := cfg.head_count*cfg.key_length
	kv := qwen4_state_kv_dim(cfg)
	idx := qwen4_state_indexer_key_dim(cfg)
	idx_q := qwen4_state_indexer_query_dim(cfg)
	pools := max(qwen4_state_pool_count(cfg, max_seq), 1)
	kpool := max(qwen4_state_compress_ratio(cfg), 1)
	ple_heads := 2*cfg.ple.heads_per_ngram
	ple_emb := ple_heads*cfg.ple.embedding_length
	total := 0
	total += w+w+w+w+s
	total += cfg.vocab_size
	total += h+(cfg.hc_low_rank+s)+h
	total += 2*qk+2*vv
	total += 2*qk+2*vv
	total += qk+qk+vv+vv
	total += 2*cfg.ssm_time_step_rank+2*cfg.ssm_time_step_rank
	total += vv+vv
	total += 2*attn_out+2*attn_out
	total += kv+kv+attn_out
	total += max_seq
	total += idx_q+idx+kpool*idx+pools*idx+2*pools
	total += ple_emb+h+w+h+h+h+h+h+s
	total += cfg.expert_count+cfg.expert_count+cfg.expert_used_count
	total += cfg.expert_used_count*w
	total += cfg.expert_ff_len+cfg.expert_ff_len+cfg.expert_ff_len+w
	total += w
	total += cfg.shared_ff_len+cfg.shared_ff_len+cfg.shared_ff_len+w
	return total
}

// qwen4_scratch_reserve carves one pre-sized arena into the named buffers a
// decode step uses.
@(private)
qwen4_scratch_reserve :: proc(scratch: ^Qwen4_Scratch, cfg: ^Qwen4_Config, max_seq, pools: int) {
	w := cfg.embedding_length
	s := cfg.hc_count
	h := s*w
	qk := cfg.head_count*cfg.ssm_state_size
	vv := cfg.ssm_time_step_rank*cfg.ssm_state_size
	attn_out := cfg.head_count*cfg.key_length
	kv := qwen4_state_kv_dim(cfg)
	idx := qwen4_state_indexer_key_dim(cfg)
	ple_heads := 2*cfg.ple.heads_per_ngram

	bump := Qwen4_Bump{data = scratch.arena}
	scratch.embd = qwen4_bump_take(&bump, w)
	scratch.mixed = qwen4_bump_take(&bump, w)
	scratch.layer_out = qwen4_bump_take(&bump, w)
	scratch.inject = qwen4_bump_take(&bump, s)
	scratch.head = qwen4_bump_take(&bump, w)
	scratch.logits = qwen4_bump_take(&bump, cfg.vocab_size)

	scratch.hc_normed = qwen4_bump_take(&bump, h)
	scratch.hc_projection = qwen4_bump_take(&bump, cfg.hc_low_rank+s)
	scratch.hc_gate = qwen4_bump_take(&bump, h)

	scratch.gdn_projected = qwen4_bump_take(&bump, 2*qk+2*vv)
	scratch.gdn_conv = qwen4_bump_take(&bump, 2*qk+2*vv)
	scratch.gdn_q = qwen4_bump_take(&bump, qk)
	scratch.gdn_k = qwen4_bump_take(&bump, qk)
	scratch.gdn_v = qwen4_bump_take(&bump, vv)
	scratch.gdn_z = qwen4_bump_take(&bump, vv)
	scratch.gdn_beta_alpha = qwen4_bump_take(&bump, 2*cfg.ssm_time_step_rank)
	scratch.gdn_beta = qwen4_bump_take(&bump, cfg.ssm_time_step_rank)
	scratch.gdn_decay = qwen4_bump_take(&bump, cfg.ssm_time_step_rank)
	scratch.gdn_rec = qwen4_bump_take(&bump, vv)
	scratch.gdn_gated = qwen4_bump_take(&bump, vv)

	scratch.attn_q_packed = qwen4_bump_take(&bump, 2*attn_out)
	scratch.attn_q = qwen4_bump_take(&bump, attn_out)
	scratch.attn_gate = qwen4_bump_take(&bump, attn_out)
	scratch.attn_k = qwen4_bump_take(&bump, kv)
	scratch.attn_v = qwen4_bump_take(&bump, kv)
	scratch.attn_out = qwen4_bump_take(&bump, attn_out)
	scratch.attn_scores = qwen4_bump_take(&bump, max_seq)

	scratch.idx_q = qwen4_bump_take(&bump, qwen4_state_indexer_query_dim(cfg))
	scratch.idx_k_raw = qwen4_bump_take(&bump, cfg.indexer_key_length)
	raw_pool := max(qwen4_state_compress_ratio(cfg), 1)
	scratch.idx_raw_f32 = qwen4_bump_take(&bump, raw_pool*idx)
	scratch.idx_pooled_f32 = qwen4_bump_take(&bump, pools*idx)
	scratch.idx_scores = qwen4_bump_take(&bump, pools)
	scratch.idx_scores_work = qwen4_bump_take(&bump, pools)

	scratch.ple_emb = qwen4_bump_take(&bump, ple_heads*cfg.ple.embedding_length)
	scratch.ple_key = qwen4_bump_take(&bump, h)
	scratch.ple_value = qwen4_bump_take(&bump, w)
	scratch.ple_key_norm = qwen4_bump_take(&bump, h)
	scratch.ple_query_norm = qwen4_bump_take(&bump, h)
	scratch.ple_gated = qwen4_bump_take(&bump, h)
	scratch.ple_norm = qwen4_bump_take(&bump, h)
	scratch.ple_conv = qwen4_bump_take(&bump, h)
	scratch.ple_gates = qwen4_bump_take(&bump, s)

	scratch.router_logits = qwen4_bump_take(&bump, cfg.expert_count)
	scratch.router_probs = qwen4_bump_take(&bump, cfg.expert_count)
	scratch.expert_weights = qwen4_bump_take(&bump, cfg.expert_used_count)
	scratch.expert_outputs = qwen4_bump_take(&bump, cfg.expert_used_count*w)
	scratch.expert_gate = qwen4_bump_take(&bump, cfg.expert_ff_len)
	scratch.expert_up = qwen4_bump_take(&bump, cfg.expert_ff_len)
	scratch.expert_buf = qwen4_bump_take(&bump, cfg.expert_ff_len)
	scratch.expert_down = qwen4_bump_take(&bump, w)
	scratch.routed = qwen4_bump_take(&bump, w)
	scratch.shared_gate = qwen4_bump_take(&bump, cfg.shared_ff_len)
	scratch.shared_up = qwen4_bump_take(&bump, cfg.shared_ff_len)
	scratch.shared_buf = qwen4_bump_take(&bump, cfg.shared_ff_len)
	scratch.shared_out = qwen4_bump_take(&bump, w)

	ensure(bump.used == len(scratch.arena), "Qwen4 scratch arena size disagrees with its layout")

	kpool := max(qwen4_state_compress_ratio(cfg), 1)
	selected := min(pools, cfg.indexer_top_k/kpool)
	top_k := cfg.expert_used_count
	scratch.attn_mask = scratch.mask_arena
	scratch.experts = scratch.index_arena[:top_k]
	scratch.idx_selected = scratch.index_arena[top_k:top_k+selected]
	scratch.idx_members = scratch.index_arena[top_k+selected:top_k+selected+pools*kpool]
	scratch.idx_tail = scratch.index_arena[top_k+selected+pools*kpool:]
	scratch.ple_rows = scratch.row_arena[:ple_heads]
}

// qwen4_state_init allocates every buffer a decode step needs: one cache per
// trunk layer (a GDN convolution history and recurrent matrix, or a full
// attention KV and indexer cache for `max_seq` positions), the layer-1 per-layer
// embedding history with its cold-row cache of at most `cache_bytes`, and the
// activation scratch of a single token. Pass `allocate_host_kv = false` when
// the caller owns attention history on the device. The host attention slice
// stays nil in that mode.
//
// `max_seq` bounds the positions the state can hold and may not exceed the
// model's context length. The state borrows the config copied from `weights` and
// the cold PLE table reference, so the file must stay open and the weights must
// outlive it. On failure every buffer already acquired is released and the zero
// state is returned.
qwen4_state_init :: proc(
	weights: ^Qwen4_Weights,
	max_seq: int,
	cache_bytes := int(PLE_COLD_CACHE_DEFAULT_BYTES),
	allocator := context.allocator,
	loc := #caller_location,
	allocate_host_kv := true,
) -> (
	state: Qwen4_State,
	err: Qwen4_Error,
) {
	if weights == nil || max_seq <= 0 {
		return {}, .Invalid_Argument
	}
	cfg := &weights.cfg
	if !qwen4_state_geometry(cfg) || len(weights.blocks) != cfg.trunk_block_count {
		return {}, .Invalid_Argument
	}
	if cfg.context_length > 0 && max_seq > cfg.context_length {
		return {}, .Invalid_Argument
	}

	built: Qwen4_State
	built.allocator = allocator
	built.cfg = cfg^
	built.max_seq = max_seq
	built.width = cfg.embedding_length
	built.streams = cfg.hc_count
	built.hidden = cfg.hc_count*cfg.embedding_length
	built.ple.history = {-1, -1}
	defer if err != .None {
		qwen4_state_destroy(&built, loc)
	}

	if err = qwen4_state_alloc_caches(&built, allocate_host_kv, loc); err != .None {
		return {}, err
	}
	if err = qwen4_state_alloc_scratch(&built, loc); err != .None {
		return {}, err
	}
	if err = qwen4_ple_state_init(&built, weights, cache_bytes, loc); err != .None {
		return {}, err
	}
	if weights.is_fitq {
		if err = qwen4_fitq_scratch_init(&built, weights, loc); err != .None {
			return {}, err
		}
	}
	return built, .None
}

// qwen4_state_alloc_caches allocates the residual, one recurrent cache per GDN
// layer and, when requested, one attention cache per full-attention layer.
@(private)
qwen4_state_alloc_caches :: proc(state: ^Qwen4_State, allocate_host_kv: bool, loc := #caller_location) -> (err: Qwen4_Error) {
	cfg := &state.cfg
	state.res_hc, err = qwen4_alloc_f32(state, state.hidden, loc)
	if err != .None {
		return err
	}

	recurrent, alloc_err := make([]Qwen4_Recurrent_State, cfg.trunk_block_count, state.allocator, loc)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	state.recurrent = recurrent
	channels := 2*cfg.ssm_inner_size
	history := cfg.ssm_conv_kernel-1
	state_size := cfg.ssm_state_size
	for layer in 0 ..< cfg.trunk_block_count {
		if qwen4_block_kind(cfg, layer) != .Recurrent {
			continue
		}
		cache := &state.recurrent[layer]
		cache.conv, err = qwen4_alloc_f32(state, history*channels, loc)
		if err != .None {
			return err
		}
		cache.state, err = qwen4_alloc_f32(state, cfg.ssm_time_step_rank*state_size*state_size, loc)
		if err != .None {
			return err
		}
	}

	if !allocate_host_kv {
		return .None
	}
	return qwen4_state_alloc_host_kv(state, loc)
}

// qwen4_state_alloc_host_kv adds the KV and indexer caches that the CPU attention
// reads. They hold the whole context, several GiB for a long one.
qwen4_state_alloc_host_kv :: proc(state: ^Qwen4_State, loc := #caller_location) -> (err: Qwen4_Error) {
	cfg := &state.cfg
	attention, attention_err := make([]Qwen4_Attention_State, cfg.trunk_block_count, state.allocator, loc)
	if attention_err != nil {
		return .Out_Of_Memory
	}
	state.attention = attention
	kv_dim := qwen4_state_kv_dim(cfg)
	indexer_dim := qwen4_state_indexer_key_dim(cfg)
	pools := max(qwen4_state_pool_count(cfg, state.max_seq), 1)
	for layer in 0 ..< cfg.trunk_block_count {
		if qwen4_block_kind(cfg, layer) == .Recurrent {
			continue
		}
		cache := &state.attention[layer]
		cache.k, err = qwen4_alloc_u16s(state, state.max_seq*kv_dim, loc)
		if err != .None {
			return err
		}
		cache.v, err = qwen4_alloc_u16s(state, state.max_seq*kv_dim, loc)
		if err != .None {
			return err
		}
		cache.idx_raw, err = qwen4_alloc_u16s(state, state.max_seq*indexer_dim, loc)
		if err != .None {
			return err
		}
		cache.idx_pooled, err = qwen4_alloc_u16s(state, pools*indexer_dim, loc)
		if err != .None {
			return err
		}
	}
	return .None
}

// qwen4_state_alloc_scratch allocates and carves the per-token workspace.
@(private)
qwen4_state_alloc_scratch :: proc(state: ^Qwen4_State, loc := #caller_location) -> (err: Qwen4_Error) {
	cfg := &state.cfg
	scratch := &state.scratch
	scratch.arena, err = qwen4_alloc_f32(state, qwen4_scratch_floats(cfg, state.max_seq), loc)
	if err != .None {
		return err
	}
	scratch.mask_arena, err = qwen4_alloc_bools(state, state.max_seq, loc)
	if err != .None {
		return err
	}
	pools := max(qwen4_state_pool_count(cfg, state.max_seq), 1)
	kpool := max(qwen4_state_compress_ratio(cfg), 1)
	index_count := cfg.expert_used_count+min(pools, cfg.indexer_top_k/kpool)+pools*kpool+max(kpool-1, 0)
	scratch.index_arena, err = qwen4_alloc_ints(state, index_count, loc)
	if err != .None {
		return err
	}
	scratch.row_arena, err = qwen4_alloc_u32s(state, 2*cfg.ple.heads_per_ngram, loc)
	if err != .None {
		return err
	}
	qwen4_scratch_reserve(scratch, cfg, state.max_seq, pools)
	for pool in 0 ..< pools {
		for member in 0 ..< kpool {
			scratch.idx_members[pool*kpool+member] = pool*kpool+member
		}
	}
	return .None
}

@(private)
qwen4_alloc_f32 :: proc(state: ^Qwen4_State, count: int, loc := #caller_location) -> ([]f32, Qwen4_Error) {
	data, alloc_err := make([]f32, max(count, 0), state.allocator, loc)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	return data, .None
}

@(private)
qwen4_alloc_bools :: proc(state: ^Qwen4_State, count: int, loc := #caller_location) -> ([]bool, Qwen4_Error) {
	data, alloc_err := make([]bool, max(count, 0), state.allocator, loc)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	return data, .None
}

@(private)
qwen4_alloc_ints :: proc(state: ^Qwen4_State, count: int, loc := #caller_location) -> ([]int, Qwen4_Error) {
	data, alloc_err := make([]int, max(count, 0), state.allocator, loc)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	return data, .None
}

@(private)
qwen4_alloc_u32s :: proc(state: ^Qwen4_State, count: int, loc := #caller_location) -> ([]u32, Qwen4_Error) {
	data, alloc_err := make([]u32, max(count, 0), state.allocator, loc)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	return data, .None
}

@(private)
qwen4_alloc_u16s :: proc(state: ^Qwen4_State, count: int, loc := #caller_location) -> ([]u16, Qwen4_Error) {
	data, alloc_err := make([]u16, max(count, 0), state.allocator, loc)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	return data, .None
}

// qwen4_ple_state_init sizes the layer-1 per-layer embedding state. A model
// without a PLE layer leaves the state inert; a model with one must carry the
// cold table reference and every PLE tensor of its layer.
@(private)
qwen4_ple_state_init :: proc(
	state: ^Qwen4_State,
	weights: ^Qwen4_Weights,
	cache_bytes: int,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	cfg := &state.cfg
	ple := &state.ple
	if len(cfg.ple.layers) == 0 {
		return .None
	}
	block_elems := tensor.dtype_block_elements(weights.ple_table.dtype)
	if block_elems <= 0 || cfg.ple.embedding_length%block_elems != 0 {
		return .Invalid_Cold_Tensor
	}
	heads := 2*cfg.ple.heads_per_ngram
	if len(cfg.ple.head_offsets) < heads || len(cfg.ple.head_vocab_sizes) < heads {
		return .Invalid_Metadata
	}
	ple.head_offsets, err = qwen4_alloc_u32s(state, heads, loc)
	if err != .None {
		return err
	}
	ple.head_vocab_sizes, err = qwen4_alloc_u32s(state, heads, loc)
	if err != .None {
		return err
	}
	for head in 0 ..< heads {
		offset := cfg.ple.head_offsets[head]
		vocab := cfg.ple.head_vocab_sizes[head]
		// The hash helper narrows its row index to u32, and the loader already
		// bounds the table, so a wider head range is a config the state refuses.
		if offset > u64(max(u32)) || vocab == 0 || vocab > u64(max(u32)) {
			return .Invalid_Metadata
		}
		ple.head_offsets[head] = u32(offset)
		ple.head_vocab_sizes[head] = u32(vocab)
	}

	history := (cfg.ple.conv_kernel-1)*cfg.ple.ngram_size
	ple.conv_hist, err = qwen4_alloc_f32(state, history*state.hidden, loc)
	if err != .None {
		return err
	}
	ple.conv_weight, err = qwen4_alloc_f32(state, state.hidden*cfg.ple.conv_kernel, loc)
	if err != .None {
		return err
	}

	// `ple_conv1d` is stored F16 in the observed file while the convolution
	// kernel consumes f32, so unpack it once here instead of per token.
	layer := int(cfg.ple.layers[0])
	if layer < 0 || layer >= len(weights.blocks) {
		return .Invalid_Metadata
	}
	conv := weights.blocks[layer].ple_conv1d
	if conv.info == nil || conv.rows != state.hidden || conv.cols != cfg.ple.conv_kernel {
		return .Missing_Tensor
	}
	for row in 0 ..< conv.rows {
		cpu.embed_row(conv.data, conv.dtype, row, conv.cols, ple.conv_weight[row*conv.cols:(row+1)*conv.cols])
	}

	if cache_err := ple_cold_cache_init(&ple.cache, weights.ple_table, cache_bytes, state.allocator, loc); cache_err != .None {
		return cache_err
	}
	ple.has_table = true
	return .None
}

// qwen4_state_reset clears every cache and rollback history and rewinds the
// position, so the state can serve a fresh sequence. The cold PLE row cache is
// deliberately kept warm; only its counters restart. Scratch buffers are left
// untouched because each decode step overwrites what it reads.
qwen4_state_reset :: proc(state: ^Qwen4_State) {
	ensure(state != nil, "state must not be nil")
	for &recurrent in state.recurrent {
		slice.zero(recurrent.conv)
		slice.zero(recurrent.state)
	}
	for &attention in state.attention {
		slice.zero(attention.k)
		slice.zero(attention.v)
		slice.zero(attention.idx_raw)
		slice.zero(attention.idx_pooled)
	}
	slice.zero(state.res_hc)
	ple := &state.ple
	slice.zero(ple.conv_hist)
	ple.history = {-1, -1}
	ple.cache.hits = 0
	ple.cache.misses = 0
	ple.cache.disk_bytes_read = 0
	ple.cache.evictions = 0
	state.pos = 0
	state.rope_pos_delta = 0
	state.rope_pool = {}
	state.multimodal = {}
	state.multimodal_start = 0
}

// qwen4_state_destroy releases every buffer the state owns, including the cold
// PLE row cache. A zero state, and a second call, are no-ops.
qwen4_state_destroy :: proc(state: ^Qwen4_State, loc := #caller_location) {
	if state == nil {
		return
	}
	allocator := state.allocator
	for &recurrent in state.recurrent {
		delete(recurrent.conv, allocator, loc)
		delete(recurrent.state, allocator, loc)
	}
	delete(state.recurrent, allocator, loc)
	for &attention in state.attention {
		delete(attention.k, allocator, loc)
		delete(attention.v, allocator, loc)
		delete(attention.idx_raw, allocator, loc)
		delete(attention.idx_pooled, allocator, loc)
	}
	delete(state.attention, allocator, loc)
	delete(state.res_hc, allocator, loc)
	delete(state.ple.conv_hist, allocator, loc)
	delete(state.ple.conv_weight, allocator, loc)
	delete(state.ple.head_offsets, allocator, loc)
	delete(state.ple.head_vocab_sizes, allocator, loc)
	ple_cold_cache_destroy(&state.ple.cache, loc)
	delete(state.scratch.arena, allocator, loc)
	delete(state.scratch.mask_arena, allocator, loc)
	delete(state.scratch.index_arena, allocator, loc)
	delete(state.scratch.row_arena, allocator, loc)
	qwen4_fitq_scratch_destroy(&state.fitq, allocator, loc)
	state^ = {}
}

// qwen4_state_logits is the output head's destination, exposed so a caller can
// size a sampler without reaching into the scratch layout.
qwen4_state_logits :: proc(state: ^Qwen4_State) -> []f32 {
	ensure(state != nil, "state must not be nil")
	return state.scratch.logits
}
