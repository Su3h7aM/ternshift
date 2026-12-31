package model

import "core:mem"
import "core:sync"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import tracy "../tracy"

// Fast host-side Mixture-of-Experts runners for the CPU tier.
//
// The hybrid executor runs a missed expert one projection at a time, and every
// projection is its own pool dispatch. A token that misses N experts therefore
// pays 3*N dispatch handshakes, N row scans of the same input and N interleaved
// streams through DRAM, which is why the CPU tier tops out around 14 GB/s.
//
// The runners here restructure that work around the streaming cost instead:
//
//   - `qwen4_moe_cpu_run_decode` handles one token. When multiple workers are
//     available and `expert_swiglu` can stage the missed experts, gate+up rows
//     are flattened in 4-row tile units and then down rows are split across
//     every worker so no core idles on odd miss counts and all workers stream
//     each expert cooperatively. Single-threaded runs (or misses beyond the
//     staging capacity) run one whole expert per worker in a single dispatch.
//   - `qwen4_moe_cpu_run_buckets` handles a prefill or MTP verification batch.
//     Each CPU bucket gathers its tokens and streams the expert's weights once
//     for the whole bucket, then scatters the weighted result per token.
//
// Everything both paths touch lives in `Qwen4_Moe_Cpu_Scratch`, allocated once
// at init, so a step allocates nothing. The activation staging buffers inside
// every worker are the same `cpu.Scratch` the quantized kernels encode into, so
// the input row is quantized once per streamed matrix instead of once per row,
// and the encoded copy stays in L1 for the whole stream. A resident bitset of
// 40 trunk blocks x 256 experts records which experts were already streamed: a
// warm expert never asks the kernel for readahead again.

// QWEN4_MOE_CPU_CACHE_LINE is the alignment and padding granule of the
// per-worker accumulation buffers. Two workers must never write one line.
QWEN4_MOE_CPU_CACHE_LINE :: 64

// QWEN4_MOE_CPU_SINGLE_DISPATCH_MIN is kept for callers inspecting the legacy
// threshold; `qwen4_moe_cpu_decode` now uses balanced row-tiled dispatch on
// multi-threaded pools whenever `expert_swiglu` covers the missed experts.
QWEN4_MOE_CPU_SINGLE_DISPATCH_MIN :: 6

// QWEN4_MOE_CPU_BUCKET_TILE caps the per-worker token tile used when
// streaming a multi-token CPU bucket. A prefill bucket averages ~16 tokens per
// expert, so the tile is large enough to hold a whole bucket in one gathered
// chunk: the bucket loop enters the projection kernels once per expert instead
// of once per 8 entries, and the caller's weight scan is not restarted inside
// the bucket. It stays a compile-time bound because the tile is a stack-fixed
// pair of gather arrays and sizes the worker's activation scratch.
//
// The tile bounds the chunk, not the arithmetic: cpu.mat_mul keeps its own
// output tiles and each lane's dot order is unchanged, so any tile size
// gives the per-token mat_vec result byte for byte.
QWEN4_MOE_CPU_BUCKET_TILE :: 32

// QWEN4_MOE_CPU_DEFAULT_EXPERTS and QWEN4_MOE_CPU_DEFAULT_LAYERS size the warm
// bitset to the observed model: 256 routed experts in each of 40 trunk blocks,
// i.e. 10240 bits or 1.25 KiB of resident state.
QWEN4_MOE_CPU_DEFAULT_EXPERTS :: QWEN4_BATCH_ROUTES_DEFAULT_EXPERTS
QWEN4_MOE_CPU_DEFAULT_LAYERS :: QWEN4_TRUNK_BLOCK_COUNT

// Qwen4_Moe_Cpu_Expert_Ref pairs one missed expert with its renormalized router
// weight. `expert_id` indexes the block's rank 3 routed-expert tensors.
Qwen4_Moe_Cpu_Expert_Ref :: struct {
	expert_id: int,
	weight:    f32,
}

// Qwen4_Moe_Cpu_Worker is one thread's private streaming workspace.
//
// `scratch` owns the activation encodings the quantized kernels consume and is
// never shared, so two workers cannot interleave their quantize and dot passes.
// `gate`, `up`, `swiglu` and `down` hold the projections of the expert the
// worker is streaming, and `partial` is the worker's `dim`-wide accumulation
// buffer. `partial` starts on a cache line of its own so the join only pays for
// the lines it actually reads.
@(private)
Qwen4_Moe_Cpu_Worker :: struct {
	scratch:     cpu.Scratch,
	gate:        []f32,
	up:          []f32,
	swiglu:      []f32,
	down:        []f32,
	partial:     []f32,
	tile_x:      []f32,
	tile_gate:   []f32,
	tile_up:     []f32,
	tile_swiglu: []f32,
	tile_down:   []f32,
}

// Qwen4_Moe_Cpu_Scratch is the pre-allocated workspace of the fast CPU MoE
// runners: per-worker streams, the tiled per-expert SwiGLU rows, the gathered
// batch buffers and the warm-expert bitset.
//
// One workspace serves one step at a time. `qwen4_moe_cpu_scratch_init` sizes
// everything for the model geometry; after that neither runner allocates, and
// both are safe to call with a nil or single-threaded pool, in which case they
// stream inline on the calling thread.
//
// `token_capacity` bounds the batch buffers. A decode-only deployment can pass
// 1 and skip the prefill memory; `pp512` passes 512. The zero value owns
// nothing and destroys cleanly.
Qwen4_Moe_Cpu_Scratch :: struct {
	allocator:          mem.Allocator,
	dim:                int,
	ff:                 int,
	expert_capacity:    int,
	token_capacity:     int,
	threads:            int,
	// warm_experts is the per-layer expert count the bitset indexes, so bit
	// index `layer*warm_experts + expert` names one routed expert.
	warm_experts:       int,
	workers:            []Qwen4_Moe_Cpu_Worker,
	worker_arena:       []f32,
	// Only the tiled path stages one SwiGLU row per expert.
	expert_swiglu:      []f32,
	batch_in_scratch:   cpu.Scratch,
	bucket_partials:    []f32,
	// route_present is the serial CPU-bucket assignment table: validation
	// rejects duplicate valid (token,slot) entries and marks slots so sparse
	// runs need neither zeroing nor reducing untouched GPU/offload slots.
	route_present:      []u8,
	worker_tile_arena:  []f32,
	worker_tile_cap:    int,
	hadamard_x:         []f32,
	warm:               []u64,
}

// qwen4_moe_cpu_scratch_init allocates the whole fast-path workspace for
// `dim`-wide activations, `ff`-wide expert hidden rows, at most `max_experts`
// missed experts and at most `max_tokens` batched tokens, with `threads`
// private workers. The warm bitset covers `warm_layers * warm_experts` routed
// experts and defaults to the observed 40 x 256 model.
//
// It returns false on invalid geometry or out of memory, leaving the workspace
// zeroed. Re-initialising an initialized workspace releases the old buffers
// first. Only this call allocates; the runners do not.
// Callers that supply route partials to every bucket run can omit their
// dedicated allocation.
qwen4_moe_cpu_scratch_init :: proc(
	ws: ^Qwen4_Moe_Cpu_Scratch,
	dim, ff, max_experts, max_tokens, threads: int,
	warm_experts := QWEN4_MOE_CPU_DEFAULT_EXPERTS,
	warm_layers := QWEN4_MOE_CPU_DEFAULT_LAYERS,
	allocator := context.allocator,
	loc := #caller_location,
	route_slots := 0,
	allocate_bucket_partials := true,
	enable_hadamard := false,
) -> bool {
	route_slots := route_slots if route_slots > 0 else max_experts
	if ws == nil {
		return false
	}
	qwen4_moe_cpu_scratch_destroy(ws, loc)
	if dim <= 0 || ff <= 0 || max_experts <= 0 || max_tokens <= 0 || threads <= 0 {
		return false
	}
	if warm_experts <= 0 || warm_layers <= 0 || route_slots <= 0 {
		return false
	}
	if warm_experts > max(int)/8 || warm_layers > max(int)/warm_experts {
		return false
	}
	// Always size expert_swiglu for max_experts so multi-threaded decode can
	// use balanced row-tiled dispatch even at 6-8 misses without leaving cores
	// idle (for Qwen4 ff=512, 8 experts is only 16 KiB).
	tiled_experts := max_experts
	if ff > max(int)/tiled_experts {
		return false
	}
	if max_tokens > max(int)/(2*dim) || ff > max(int)/(3*max_tokens) ||
	   max_tokens > max(int)/route_slots ||
	   max(threads, route_slots) > max(int)/(max_tokens*dim) {
		return false
	}
	if threads > max(int)/(3*ff+2*dim) {
		return false
	}
	tile_cap := min(max_tokens, QWEN4_MOE_CPU_BUCKET_TILE)
	tile_stride := 3*ff + 2*dim
	if tile_cap > 1 && (tile_cap > max(int)/tile_stride || threads > max(int)/(tile_cap*tile_stride)) {
		return false
	}

	built: Qwen4_Moe_Cpu_Scratch
	built.allocator = allocator
	built.dim = dim
	built.ff = ff
	built.expert_capacity = max_experts
	built.token_capacity = max_tokens
	built.threads = threads
	built.warm_experts = warm_experts
	built.worker_tile_cap = tile_cap
	ok := false
	defer if !ok {
		qwen4_moe_cpu_scratch_destroy(&built, loc)
	}

	workers, workers_err := make([]Qwen4_Moe_Cpu_Worker, threads, allocator, loc)
	if workers_err != nil {
		return false
	}
	built.workers = workers

	// One cache line of slack per worker lets every partial start aligned
	// without assuming anything about the arena's own alignment.
	pad := QWEN4_MOE_CPU_CACHE_LINE/size_of(f32)
	stride := 3*ff + 2*dim + pad
	worker_arena, worker_err := make([]f32, threads*stride, allocator, loc)
	if worker_err != nil {
		return false
	}
	built.worker_arena = worker_arena

	if tile_cap > 1 {
		worker_tile_arena, tile_err := make([]f32, threads*tile_cap*tile_stride, allocator, loc)
		if tile_err != nil {
			return false
		}
		built.worker_tile_arena = worker_tile_arena
	}

	for index in 0..<threads {
		base := index*stride
		worker := &built.workers[index]
		worker.gate = worker_arena[base:][:ff]
		worker.up = worker_arena[base+ff:][:ff]
		worker.swiglu = worker_arena[base+2*ff:][:ff]
		worker.down = worker_arena[base+3*ff:][:dim]
		partial_raw := worker_arena[base+3*ff+dim:][:dim+pad]
		worker.partial = qwen4_moe_cpu_aligned(partial_raw, dim)
		if tile_cap > 1 {
			tbase := index*tile_cap*tile_stride
			worker.tile_x = built.worker_tile_arena[tbase:][:tile_cap*dim]
			worker.tile_gate = built.worker_tile_arena[tbase+tile_cap*dim:][:tile_cap*ff]
			worker.tile_up = built.worker_tile_arena[tbase+tile_cap*(dim+ff):][:tile_cap*ff]
			worker.tile_swiglu = built.worker_tile_arena[tbase+tile_cap*(dim+2*ff):][:tile_cap*ff]
			worker.tile_down = built.worker_tile_arena[tbase+tile_cap*(dim+3*ff):][:tile_cap*dim]
		}
		if scratch_err := cpu.scratch_init(&worker.scratch, max(dim, ff), tile_cap, allocator, loc); scratch_err != nil {
			return false
		}
	}

	expert_swiglu, expert_err := make([]f32, tiled_experts*ff, allocator, loc)
	if expert_err != nil {
		return false
	}
	built.expert_swiglu = expert_swiglu

	if in_err := cpu.scratch_init(&built.batch_in_scratch, dim, max_tokens, allocator, loc); in_err != nil {
		return false
	}

	if allocate_bucket_partials {
		bucket_partials, bucket_err := make([]f32, max(threads, route_slots)*max_tokens*dim, allocator, loc)
		if bucket_err != nil {
			return false
		}
		built.bucket_partials = bucket_partials
	}
	if enable_hadamard {
		hadamard_x, had_err := make([]f32, max_tokens*dim, allocator, loc)
		if had_err != nil {
			return false
		}
		built.hadamard_x = hadamard_x
	}
	route_present, present_err := make([]u8, max_tokens*route_slots, allocator, loc)
	if present_err != nil {
		return false
	}
	built.route_present = route_present

	bit_count := warm_layers*warm_experts
	warm, warm_err := make([]u64, (bit_count+63)/64, allocator, loc)
	if warm_err != nil {
		return false
	}
	built.warm = warm

	ws^ = built
	ok = true
	return true
}

// qwen4_moe_cpu_scratch_destroy releases every buffer the workspace owns,
// including the per-worker activation staging. A zero workspace and a second
// call are no-ops.
qwen4_moe_cpu_scratch_destroy :: proc(ws: ^Qwen4_Moe_Cpu_Scratch, loc := #caller_location) {
	if ws == nil {
		return
	}
	allocator := ws.allocator
	for &worker in ws.workers {
		cpu.scratch_destroy(&worker.scratch)
	}
	cpu.scratch_destroy(&ws.batch_in_scratch)
	if ws.workers != nil {
		delete(ws.workers, allocator, loc)
	}
	if ws.worker_arena != nil {
		delete(ws.worker_arena, allocator, loc)
	}
	if ws.expert_swiglu != nil {
		delete(ws.expert_swiglu, allocator, loc)
	}
	if ws.bucket_partials != nil {
		delete(ws.bucket_partials, allocator, loc)
	}
	if ws.route_present != nil {
		delete(ws.route_present, allocator, loc)
	}
	if ws.worker_tile_arena != nil {
		delete(ws.worker_tile_arena, allocator, loc)
	}
	if ws.hadamard_x != nil {
		delete(ws.hadamard_x, allocator, loc)
	}
	if ws.warm != nil {
		delete(ws.warm, allocator, loc)
	}
	ws^ = {}
}

// qwen4_moe_cpu_is_warm reports whether expert `expert` of `layer` is already
// resident, i.e. whether an earlier step streamed its weights. An out-of-range
// index is reported as cold.
qwen4_moe_cpu_is_warm :: proc(ws: ^Qwen4_Moe_Cpu_Scratch, layer, expert: int) -> bool {
	if ws == nil || ws.warm == nil || ws.warm_experts <= 0 {
		return false
	}
	if layer < 0 || expert < 0 || expert >= ws.warm_experts {
		return false
	}
	bit := layer*ws.warm_experts + expert
	if bit/64 >= len(ws.warm) {
		return false
	}
	return ws.warm[bit/64] & (u64(1) << u64(bit%64)) != 0
}

// qwen4_moe_cpu_mark_warm records that expert `expert` of `layer` has been
// streamed, so later steps skip its readahead. An out-of-range index is
// ignored.
qwen4_moe_cpu_mark_warm :: proc(ws: ^Qwen4_Moe_Cpu_Scratch, layer, expert: int) {
	if ws == nil || ws.warm == nil || ws.warm_experts <= 0 {
		return
	}
	if layer < 0 || expert < 0 || expert >= ws.warm_experts {
		return
	}
	bit := layer*ws.warm_experts + expert
	if bit/64 >= len(ws.warm) {
		return
	}
	ws.warm[bit/64] |= u64(1) << u64(bit%64)
}

// qwen4_moe_cpu_clear_warm forgets every warm expert, which is what a residency
// change or a new sequence wants: the next touch asks for readahead again.
qwen4_moe_cpu_clear_warm :: proc(ws: ^Qwen4_Moe_Cpu_Scratch) {
	if ws == nil {
		return
	}
	for &word in ws.warm {
		word = 0
	}
}

// qwen4_moe_cpu_run_decode accumulates the weighted routed output of the missed
// experts of one token into `out`, allocating nothing.
//
// `x` is the token's `dim`-wide activation, `refs` the missed experts in router
// order and `out` a zeroed `dim`-wide buffer the results are added to, so a
// caller that also has GPU-resident experts can keep their contributions.
// `layer` indexes the warm bitset.
//
// Six misses or more run as a single dispatch with one expert per worker; one
// to five misses run as two tiled dispatches over all workers. A nil or
// single-threaded `pool` streams the same work inline. It returns false for an
// uninitialized workspace, a block whose expert geometry disagrees with the
// workspace, or buffers that are too short.
qwen4_moe_cpu_run_decode :: proc(
	ws: ^Qwen4_Moe_Cpu_Scratch,
	block: ^Qwen4_Block_Weights,
	layer: int,
	x: []f32,
	refs: []Qwen4_Moe_Cpu_Expert_Ref,
	out: []f32,
	pool: ^tensor.Thread_Pool = nil,
) -> bool {
	return qwen4_moe_cpu_decode(ws, block, layer, x, refs, out, pool, share_down_encoding = true)
}

@(private)
qwen4_moe_cpu_use_single_dispatch :: proc(n_refs, threads, tiled_cap: int) -> bool {
	if threads <= 1 {
		return true
	}
	// Balanced row-tiled dispatch keeps every worker busy on all miss counts
	// and streams each expert cooperatively across cores (measured faster than
	// single dispatch on Zen 3 for both 4 and 8 threads, including exact
	// multiples like m=4 and m=8). Fall back to single dispatch only when
	// `expert_swiglu` cannot hold all missed experts.
	return n_refs > tiled_cap
}

@(private)
qwen4_moe_cpu_decode :: proc(
	ws: ^Qwen4_Moe_Cpu_Scratch,
	block: ^Qwen4_Block_Weights,
	layer: int,
	x: []f32,
	refs: []Qwen4_Moe_Cpu_Expert_Ref,
	out: []f32,
	pool: ^tensor.Thread_Pool,
	share_down_encoding: bool,
	hadamard: ^Qwen4_Hadamard = nil,
) -> bool {
	tracy.zone("qwen4.moe_cpu_decode", u64(layer))
	if ws == nil || block == nil || layer < 0 {
		return false
	}
	if len(x) < ws.dim || len(out) < ws.dim {
		return false
	}
	if len(refs) > ws.expert_capacity {
		return false
	}
	if !qwen4_moe_cpu_block_fits(ws, block) {
		return false
	}
	if len(refs) == 0 {
		return true
	}
	expert_count := qwen4_moe_cpu_expert_count(block)
	for &ref in refs {
		if ref.expert_id < 0 || ref.expert_id >= expert_count {
			return false
		}
		qwen4_moe_cpu_touch(ws, block, layer, ref.expert_id)
	}

	x_row := x[:ws.dim]
	had_gate_up := qwen4_hadamard_layer_gate_up(hadamard, layer)
	had_down := qwen4_hadamard_layer_down(hadamard, layer)
	down_signs: []f32
	down_block_size := 0
	down_signs_after := false
	if had_gate_up {
		if len(ws.hadamard_x) < ws.dim {
			return false
		}
		in_signs, signs_ok := qwen4_hadamard_signs(hadamard, ws.dim)
		if !signs_ok {
			return false
		}
		cpu.hadamard_apply(ws.hadamard_x[:ws.dim], x_row, ws.dim, hadamard.block_size, in_signs, hadamard.sign_mode == .Explicit_Post)
		x_row = ws.hadamard_x[:ws.dim]
	}
	if had_down {
		ok_down: bool
		down_signs, ok_down = qwen4_hadamard_signs(hadamard, ws.ff)
		if !ok_down {
			return false
		}
		down_block_size = hadamard.block_size
		down_signs_after = hadamard.sign_mode == .Explicit_Post
	}
	encode_err := cpu.mat_vec_prepare_pair(
		x_row, block.ffn_gate_exps.dtype, block.ffn_up_exps.dtype, &ws.batch_in_scratch,
	)
	if encode_err != .None {
		return false
	}
	tiled_cap := len(ws.expert_swiglu)/ws.ff if ws.ff > 0 else 0
	if qwen4_moe_cpu_use_single_dispatch(len(refs), ws.threads, tiled_cap) {
		workers_used := qwen4_moe_cpu_run_decode_single(ws, block, x_row, refs, pool, had_down, down_block_size, down_signs, down_signs_after)
		qwen4_moe_cpu_combine(ws, out, workers_used)
	} else {
		qwen4_moe_cpu_run_decode_tiled(ws, block, x_row, refs, out, pool, share_down_encoding, had_down, down_block_size, down_signs, down_signs_after)
	}
	return true
}

// qwen4_moe_cpu_run_buckets accumulates the weighted expert output of every CPU
// bucket of a batched step into a token-major `out_partials`, allocating
// nothing.
//
// `x` is token-major `[token_count, dim]`; bucket `b` gathers the activations of
// its entries, streams that expert's gate, up and down weights once for the
// whole bucket with `cpu.mat_mul`, and adds `weight * output` into the entry's
// token row. `layer` indexes the warm bitset. It returns false for an
// uninitialized workspace, a bucket larger than the workspace token capacity,
// or buffers that are too short. A routes workspace that was never split has no
// CPU bucket and a build with no assignment has no bucket, so both are no-op
// successes; entries naming a token outside `token_count` are skipped by the
// gather and the scatter alike.
//
// Each route writes a private token/slot partial, then the reduction adds these
// in router-slot order regardless of which worker processed each bucket. CPU
// bucket validation is serial and rejects duplicate valid (token,slot) entries
// across buckets before any workers start, so partial writes are disjoint;
// entries naming tokens outside `token_count` remain ignored.
// Set `all_routes_on_cpu` only after a dense `qwen4_batch_routes_build` and a
// split with an empty slab table. Every partial is then written before the
// reduction, so the caller may supply scratch containing stale values.
// With `sparse_routes`, only slots marked by the serial validation are reduced;
// absent (GPU/offload) slots are skipped instead of zeroed and added, so stale
// scratch is never read and router-slot order is unchanged.
qwen4_moe_cpu_run_buckets :: proc(
	ws: ^Qwen4_Moe_Cpu_Scratch,
	block: ^Qwen4_Block_Weights,
	layer: int,
	routes: ^Qwen4_Batch_Routes,
	x: []f32,
	out_partials: []f32,
	pool: ^tensor.Thread_Pool = nil,
	route_partials: []f32 = nil,
	all_routes_on_cpu := false,
	sparse_routes := false,
	lora: ^LoRA_Adapter = nil,
	hadamard: ^Qwen4_Hadamard = nil,
) -> bool {
	tracy.zone("qwen4.moe_cpu_buckets", u64(layer))
	if ws == nil || block == nil || routes == nil || layer < 0 {
		return false
	}
	token_count := routes.token_count
	if token_count <= 0 {
		return true
	}
	if token_count > ws.token_capacity {
		return false
	}
	if len(x) < token_count*ws.dim || len(out_partials) < token_count*ws.dim {
		return false
	}
	if !qwen4_moe_cpu_block_fits(ws, block) {
		return false
	}
	if !qwen4_moe_cpu_lora_fits(block, lora) {
		return false
	}

	workers := len(ws.workers)
	route_partials := route_partials
	if route_partials == nil && len(ws.bucket_partials) >= token_count*routes.top_k*ws.dim {
		route_partials = ws.bucket_partials
	}
	slot_count := token_count*routes.top_k
	if len(route_partials) < slot_count*ws.dim || workers == 0 ||
	   len(ws.route_present) < slot_count {
		return false
	}
	partials := route_partials[:slot_count*ws.dim]
	present := ws.route_present[:slot_count]
	mem.zero_slice(present)
	valid_slots := 0
	if !qwen4_moe_cpu_buckets_valid(ws, block, layer, routes, present, &valid_slots) {
		return false
	}
	if !sparse_routes && !all_routes_on_cpu {
		mem.zero_slice(partials)
	}
	moe_x := x
	had_gate_up := qwen4_hadamard_layer_gate_up(hadamard, layer)
	had_down := qwen4_hadamard_layer_down(hadamard, layer)
	down_signs: []f32
	down_block_size := 0
	down_signs_after := false
	if had_gate_up {
		needed := token_count*ws.dim
		if len(ws.hadamard_x) < needed {
			return false
		}
		in_signs, signs_ok := qwen4_hadamard_signs(hadamard, ws.dim)
		if !signs_ok {
			return false
		}
		cpu.hadamard_apply(ws.hadamard_x[:needed], x[:needed], ws.dim, hadamard.block_size, in_signs, hadamard.sign_mode == .Explicit_Post)
		moe_x = ws.hadamard_x[:needed]
	}
	if had_down {
		ok_down: bool
		down_signs, ok_down = qwen4_hadamard_signs(hadamard, ws.ff)
		if !ok_down {
			return false
		}
		down_block_size = hadamard.block_size
		down_signs_after = hadamard.sign_mode == .Explicit_Post
	}
	prepared := cpu.mat_mul_prepare_rows(
		moe_x, token_count, ws.dim, block.ffn_gate_exps.dtype, block.ffn_up_exps.dtype, &ws.batch_in_scratch, pool,
	) == .None
	job := Qwen4_Moe_Cpu_Buckets_Job {
		ws = ws, block = block, routes = routes, x = moe_x,
		token_count = token_count, units = min(len(routes.cpu_buckets), workers),
		route_partials = partials, prepared = prepared, lora = lora,
		had_down = had_down, down_block_size = down_block_size, down_signs = down_signs, down_signs_after = down_signs_after,
	}
	pool_threads := pool.num_threads if job.units > 0 && pool != nil else 0
	bucket_count := len(routes.cpu_buckets)
	MAX_SORTED_BUCKETS :: 256
	order_buf: [MAX_SORTED_BUCKETS]int = ---
	start_bucket := 0
	total_entries := 0
	if bucket_count > 1 && bucket_count <= MAX_SORTED_BUCKETS {
		for i in 0 ..< bucket_count {
			order_buf[i] = i
			c := int(routes.cpu_buckets[i].count)
			if c > 0 {
				total_entries += c
			}
		}
		// Insertion sort descending by bucket token count (LPT scheduling) so
		// large buckets start first and small buckets fill the tail evenly.
		for i in 1 ..< bucket_count {
			key := order_buf[i]
			key_count := routes.cpu_buckets[key].count
			j := i - 1
			for j >= 0 && routes.cpu_buckets[order_buf[j]].count < key_count {
				order_buf[j + 1] = order_buf[j]
				j -= 1
			}
			order_buf[j + 1] = key
		}
		job.bucket_order = order_buf[:bucket_count]
	}
	if pool_threads > 1 && bucket_count > 0 {
		if bucket_count < pool_threads {
			// Fewer buckets than threads: stream every bucket cooperatively so
			// no core sits idle (e.g. 3 buckets on 4 cores).
			job.units = 1
			job.pool = pool
			job.next_bucket = 0
			qwen4_moe_cpu_buckets_body(0, 1, 0, rawptr(&job))
			start_bucket = bucket_count
		} else if job.bucket_order != nil && total_entries > 0 {
			// Stream dominant leading buckets cooperatively across all cores
			// before dispatching the remaining balanced buckets one per worker.
			dominant_end := 0
			for dominant_end < bucket_count {
				c := int(routes.cpu_buckets[job.bucket_order[dominant_end]].count)
				if c < 16 || c * pool_threads < total_entries * 2 {
					break
				}
				dominant_end += 1
			}
			if dominant_end > 0 {
				job.units = 1
				job.pool = pool
				job.next_bucket = 0
				job.end_bucket = dominant_end
				qwen4_moe_cpu_buckets_body(0, 1, 0, rawptr(&job))
				start_bucket = dominant_end
			}
		}
	}
	remaining := bucket_count - start_bucket
	if remaining > 0 {
		job.units = min(remaining, workers)
		job.pool = nil
		job.next_bucket = start_bucket
		job.end_bucket = bucket_count
		tensor.parallel_for(pool, job.units, rawptr(&job), qwen4_moe_cpu_buckets_body)
	}
	if valid_slots == 0 && (all_routes_on_cpu || sparse_routes) {
		return true
	}
	reduce_present: []u8
	if sparse_routes {
		reduce_present = present
	}
	reduce := Qwen4_Moe_Cpu_Reduce_Job{out_partials, partials, reduce_present, ws.dim, routes.top_k}
	reduce_work := valid_slots*ws.dim if sparse_routes else len(partials)
	if pool_threads > 1 && token_count >= pool_threads &&
	   reduce_work/pool_threads >= 64*1024/size_of(f32) {
		tensor.parallel_for(pool, token_count, rawptr(&reduce), qwen4_moe_cpu_reduce_rows)
	} else {
		qwen4_moe_cpu_reduce_rows(0, token_count, 0, rawptr(&reduce))
	}
	return true
}

@(private)
Qwen4_Moe_Cpu_Reduce_Job :: struct {
	out:      []f32,
	partials: []f32,
	present:  []u8,
	dim:      int,
	top_k:    int,
}

@(private)
qwen4_moe_cpu_reduce_rows :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Moe_Cpu_Reduce_Job)(user_data)
	dim := job.dim
	for token in start ..< end {
		target := job.out[token*dim:][:dim]
		for slot in 0 ..< job.top_k {
			index := token*job.top_k+slot
			if job.present != nil && job.present[index] == 0 {
				continue
			}
			source := job.partials[index*dim:][:dim]
			for value, channel in source {
				target[channel] += value
			}
		}
	}
}

// qwen4_moe_cpu_buckets_valid checks every CPU bucket on the calling thread
// (range checks, expert weights present, warm-bit touches) and marks valid
// token/slot assignments in `present`, rejecting duplicates before dispatch so
// workers never race the same partial. Invalid-token entries stay ignored,
// matching the gather and scatter.
@(private)
qwen4_moe_cpu_buckets_valid :: proc(
	ws: ^Qwen4_Moe_Cpu_Scratch,
	block: ^Qwen4_Block_Weights,
	layer: int,
	routes: ^Qwen4_Batch_Routes,
	present: []u8,
	valid_slots: ^int = nil,
) -> bool {
	count_valid := 0
	for &bucket in routes.cpu_buckets {
		count := int(bucket.count)
		if count <= 0 {
			continue
		}
		if count > ws.token_capacity {
			return false
		}
		offset := int(bucket.offset)
		if offset < 0 || offset > len(routes.entries) || count > len(routes.entries)-offset {
			return false
		}
		expert := int(bucket.expert_id)
		if expert < 0 || expert >= qwen4_moe_cpu_expert_count(block) {
			return false
		}
		gate := qwen4_moe_cpu_expert_weight(block.ffn_gate_exps, expert, 0, ws.ff)
		up := qwen4_moe_cpu_expert_weight(block.ffn_up_exps, expert, 0, ws.ff)
		down := qwen4_moe_cpu_expert_weight(block.ffn_down_exps, expert, 0, ws.dim)
		if gate.data == nil || up.data == nil || down.data == nil {
			return false
		}
		for entry in routes.entries[offset:offset+count] {
			if entry.slot < 0 || int(entry.slot) >= routes.top_k {
				return false
			}
			token := int(entry.token_idx)
			if token < 0 || token >= routes.token_count {
				continue
			}
			index := token*routes.top_k+int(entry.slot)
			if index >= len(present) || present[index] != 0 {
				return false
			}
			present[index] = 1
			count_valid += 1
		}
		qwen4_moe_cpu_touch(ws, block, layer, expert)
	}
	if valid_slots != nil {
		valid_slots^ = count_valid
	}
	return true
}

// Qwen4_Moe_Cpu_Buckets_Job shares the bucket queue and route-slot outputs.
@(private)
Qwen4_Moe_Cpu_Buckets_Job :: struct {
	ws:             ^Qwen4_Moe_Cpu_Scratch,
	block:          ^Qwen4_Block_Weights,
	routes:         ^Qwen4_Batch_Routes,
	x:              []f32,
	token_count:    int,
	units:          int,
	route_partials: []f32,
	pool:             ^tensor.Thread_Pool,
	bucket_order:     []int,
	next_bucket:      int,
	end_bucket:       int,
	prepared:         bool,
	lora:             ^LoRA_Adapter,
	had_down:         bool,
	down_block_size:  int,
	down_signs:       []f32,
	down_signs_after: bool,
}

@(private)
qwen4_moe_cpu_bucket_scatter :: proc(job: ^Qwen4_Moe_Cpu_Buckets_Job, values: []f32, entry: Qwen4_Route_Entry) {
	dim := job.ws.dim
	token := int(entry.token_idx)
	slot_index := token*job.routes.top_k+int(entry.slot)
	target := job.route_partials[slot_index*dim:][:dim]
	for value, channel in values {
		target[channel] = entry.weight*value
	}
}

// qwen4_moe_cpu_buckets_body streams whole buckets, one slot per worker, with
// the decode runner's per-entry mat-vec sequence (gate and up share the
// worker's encoded input row, down consumes the SwiGLU product). Buckets were
// validated and touched warm before dispatch, and duplicate valid token/slot
// assignments were rejected then, so this body never fails and writes each
// route partial exactly once.
//
// Entries are gathered in chunks of `worker_tile_cap`. A bucket no larger than
// the tile - which covers the whole prefill average - is therefore one gathered
// chunk, and the expert's projections are entered once for it instead of once
// per 8 entries. Larger buckets keep the chunking, and every chunk stays
// byte-identical to the per-token pass because the kernels tile per 8 lanes
// without changing any single row's dot order.
@(private)
qwen4_moe_cpu_lora_active_on_view :: proc(lora: ^LoRA_Adapter, view: Tensor_View) -> bool {
	if lora == nil || view.info == nil {
		return false
	}
	_, found := lora.expert_pairs[view.info.name]
	return found
}

@(private)
qwen4_moe_cpu_buckets_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Moe_Cpu_Buckets_Job)(user_data)
	ws := job.ws
	dim := ws.dim
	ff := ws.ff
	blocks_k := tensor.dtype_block_count(.Q8_K, dim)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, dim)
	gate_kind, _ := cpu.activation_kind(job.block.ffn_gate_exps.dtype)
	up_kind, _ := cpu.activation_kind(job.block.ffn_up_exps.dtype)
	lora_gate_up := qwen4_moe_cpu_lora_active_on_view(job.lora, job.block.ffn_gate_exps) ||
		qwen4_moe_cpu_lora_active_on_view(job.lora, job.block.ffn_up_exps)
	end_bucket := job.end_bucket if job.end_bucket > 0 else len(job.routes.cpu_buckets)
	for slot in start ..< end {
		worker := &ws.workers[slot]
		for {
			queue_index := sync.atomic_add_explicit(&job.next_bucket, 1, .Relaxed)
			if queue_index >= end_bucket {
				break
			}
			bucket_index := job.bucket_order[queue_index] if job.bucket_order != nil else queue_index
			bucket := job.routes.cpu_buckets[bucket_index]
			count := int(bucket.count)
			if count <= 0 {
				continue
			}
			expert := int(bucket.expert_id)
			gate := qwen4_moe_cpu_expert_weight(job.block.ffn_gate_exps, expert, 0, ff)
			up := qwen4_moe_cpu_expert_weight(job.block.ffn_up_exps, expert, 0, ff)
			down := qwen4_moe_cpu_expert_weight(job.block.ffn_down_exps, expert, 0, dim)
			offset := int(bucket.offset)
			if count == 1 || ws.worker_tile_cap <= 1 {
				for entry_index in 0 ..< count {
					entry := job.routes.entries[offset+entry_index]
					token := int(entry.token_idx)
					if token < 0 || token >= job.token_count {
						continue
					}
					row := job.x[token*dim:][:dim]
					if !lora_gate_up {
						if job.prepared {
							row_scratch := cpu.Scratch {
								max_cols = dim,
								max_rows = 1,
								q8_k     = ws.batch_in_scratch.q8_k[token*blocks_k:][:blocks_k] if blocks_k > 0 else nil,
								q8_0     = ws.batch_in_scratch.q8_0[token*blocks_q8_0:][:blocks_q8_0] if blocks_q8_0 > 0 else nil,
							}
							cpu.mat_vec_swiglu_prepared(worker.swiglu, gate, up, row, &row_scratch, job.pool)
						} else {
							_ = cpu.mat_vec_prepare_pair(row, gate.dtype, up.dtype, &worker.scratch)
							cpu.mat_vec_swiglu_prepared(worker.swiglu, gate, up, row, &worker.scratch, job.pool)
						}
					} else {
						if job.prepared {
							row_scratch := cpu.Scratch {
								max_cols = dim,
								max_rows = 1,
								q8_k     = ws.batch_in_scratch.q8_k[token*blocks_k:][:blocks_k] if blocks_k > 0 else nil,
								q8_0     = ws.batch_in_scratch.q8_0[token*blocks_q8_0:][:blocks_q8_0] if blocks_q8_0 > 0 else nil,
							}
							cpu.mat_vec_pair_prepared(worker.gate, worker.up, gate, up, row, &row_scratch, job.pool)
						} else {
							cpu.mat_vec_pair(worker.gate, worker.up, gate, up, row, &worker.scratch, job.pool)
						}
						_ = lora_apply_expert_view(job.lora, worker.gate[:ff], row, job.block.ffn_gate_exps, expert, 1)
						_ = lora_apply_expert_view(job.lora, worker.up[:ff], row, job.block.ffn_up_exps, expert, 1)
						cpu.swiglu(worker.swiglu, worker.gate, worker.up)
					}
					if job.had_down {
						cpu.hadamard_apply(worker.swiglu, worker.swiglu, ff, job.down_block_size, job.down_signs, job.down_signs_after)
					}
					cpu.mat_vec(worker.down, down, worker.swiglu, &worker.scratch, job.pool)
					if job.lora != nil {
						_ = lora_apply_expert_view(job.lora, worker.down[:dim], worker.swiglu[:ff], job.block.ffn_down_exps, expert, 1)
					}
					qwen4_moe_cpu_bucket_scatter(job, worker.down, entry)
				}
				continue
			}
			need_tile_x := !job.prepared || lora_gate_up || gate_kind == .None || up_kind == .None
			for base := 0; base < count; base += ws.worker_tile_cap {
				chunk := min(ws.worker_tile_cap, count-base)
				valid_entries: [QWEN4_MOE_CPU_BUCKET_TILE]Qwen4_Route_Entry
				valid := 0
				for k in 0 ..< chunk {
					entry := job.routes.entries[offset+base+k]
					token := int(entry.token_idx)
					if token < 0 || token >= job.token_count {
						continue
					}
					if need_tile_x {
						copy(worker.tile_x[valid*dim:][:dim], job.x[token*dim:][:dim])
					}
					if job.prepared {
						if gate_kind == .Q8_K || up_kind == .Q8_K {
							copy(worker.scratch.q8_k[valid*blocks_k:][:blocks_k], ws.batch_in_scratch.q8_k[token*blocks_k:][:blocks_k])
						}
						if gate_kind == .Q8_0 || up_kind == .Q8_0 {
							copy(worker.scratch.q8_0[valid*blocks_q8_0:][:blocks_q8_0], ws.batch_in_scratch.q8_0[token*blocks_q8_0:][:blocks_q8_0])
						}
					}
					valid_entries[valid] = entry
					valid += 1
				}
				if valid == 0 {
					continue
				}
				if !job.prepared {
					cpu.mat_mul_prepare_rows(worker.tile_x[:valid*dim], valid, dim, gate.dtype, up.dtype, &worker.scratch)
				}
				if !lora_gate_up {
					cpu.mat_mul_swiglu_prepared(worker.tile_swiglu[:valid*ff], gate, up, worker.tile_x[:valid*dim], valid, &worker.scratch, job.pool)
				} else {
					cpu.mat_mul_pair_prepared(worker.tile_gate[:valid*ff], worker.tile_up[:valid*ff], gate, up, worker.tile_x[:valid*dim], valid, &worker.scratch, job.pool)
					_ = lora_apply_expert_view(
						job.lora, worker.tile_gate[:valid*ff], worker.tile_x[:valid*dim],
						job.block.ffn_gate_exps, expert, valid,
					)
					_ = lora_apply_expert_view(
						job.lora, worker.tile_up[:valid*ff], worker.tile_x[:valid*dim],
						job.block.ffn_up_exps, expert, valid,
					)
					for k in 0 ..< valid {
						cpu.swiglu(
							worker.tile_swiglu[k*ff:][:ff],
							worker.tile_gate[k*ff:][:ff],
							worker.tile_up[k*ff:][:ff],
						)
					}
				}
				if job.had_down {
					cpu.hadamard_apply(
						worker.tile_swiglu[:valid*ff], worker.tile_swiglu[:valid*ff],
						ff, job.down_block_size, job.down_signs, job.down_signs_after,
					)
				}
				cpu.mat_mul(worker.tile_down[:valid*dim], down, worker.tile_swiglu[:valid*ff], valid, &worker.scratch, job.pool)
				if job.lora != nil {
					_ = lora_apply_expert_view(
						job.lora, worker.tile_down[:valid*dim], worker.tile_swiglu[:valid*ff],
						job.block.ffn_down_exps, expert, valid,
					)
				}
				for k in 0 ..< valid {
					src := worker.tile_down[k*dim:][:dim]
					qwen4_moe_cpu_bucket_scatter(job, src, valid_entries[k])
				}
			}
		}
	}
}

// qwen4_moe_cpu_run_decode_single assigns one missed expert per worker inside a
// single dispatch and returns the number of worker partials that hold a result.
@(private)
qwen4_moe_cpu_run_decode_single :: proc(
	ws: ^Qwen4_Moe_Cpu_Scratch,
	block: ^Qwen4_Block_Weights,
	x: []f32,
	refs: []Qwen4_Moe_Cpu_Expert_Ref,
	pool: ^tensor.Thread_Pool,
	had_down := false,
	down_block_size := 0,
	down_signs: []f32 = nil,
	down_signs_after := false,
) -> int {
	units := min(len(refs), ws.threads)
	job := Qwen4_Moe_Cpu_Decode_Job {
		ws               = ws,
		block            = block,
		x                = x,
		refs             = refs,
		units            = units,
		had_down         = had_down,
		down_block_size  = down_block_size,
		down_signs       = down_signs,
		down_signs_after = down_signs_after,
	}
	tensor.parallel_for(pool, units, rawptr(&job), qwen4_moe_cpu_decode_body)
	return units
}

// qwen4_moe_cpu_run_decode_tiled spreads the fused gate+up rows and then the
// down rows of tiled missed experts across every worker, in two dispatches.
// Gate+up rows are flattened across experts in 4-row tile units so odd miss
// counts (e.g. 3, 5, 6 or 7 misses on 4 threads) balance evenly across workers
// instead of leaving threads idle. Vulkan decode can encode finished SwiGLU
// rows into separate workers' scratches between dispatches; the down dispatch
// reads those encodings while writing only its own projection and accumulation
// rows.
@(private)
qwen4_moe_cpu_run_decode_tiled :: proc(
	ws: ^Qwen4_Moe_Cpu_Scratch,
	block: ^Qwen4_Block_Weights,
	x: []f32,
	refs: []Qwen4_Moe_Cpu_Expert_Ref,
	out: []f32,
	pool: ^tensor.Thread_Pool,
	share_down_encoding: bool,
	had_down := false,
	down_block_size := 0,
	down_signs: []f32 = nil,
	down_signs_after := false,
) {
	// Split total gate+up rows in 4-row tile units so every worker receives a
	// balanced slice of full AVX2 row tiles across experts (e.g. 5 misses on
	// 4 cores gives 1.25 experts/core instead of 2 vs 1).
	tile_rows := 4 if ws.ff%4 == 0 else 1
	groups_per_expert := ws.ff/tile_rows
	total_groups := len(refs)*groups_per_expert
	slots := min(total_groups, ws.threads)
	gate_job := Qwen4_Moe_Cpu_Gate_Job {
		ws                = ws,
		block             = block,
		x                 = x,
		refs              = refs,
		tile_rows         = tile_rows,
		groups_per_expert = groups_per_expert,
		total_groups      = total_groups,
		slots             = slots,
	}
	tensor.parallel_for(pool, slots, rawptr(&gate_job), qwen4_moe_cpu_gate_body)

	if had_down {
		for expert_slot in 0 ..< len(refs) {
			row := ws.expert_swiglu[expert_slot*ws.ff:][:ws.ff]
			cpu.hadamard_apply(row, row, ws.ff, down_block_size, down_signs, down_signs_after)
		}
	}

	down_dtype := block.ffn_down_exps.dtype
	down_kind, _ := cpu.activation_kind(down_dtype)
	// Only share down encodings when every expert has its own worker scratch;
	// otherwise fallback mat_vec calls for un-prepared experts would overwrite
	// a worker scratch that sibling threads are still reading concurrently.
	prepared_count := 0
	if share_down_encoding && len(refs) <= ws.threads && ws.threads > 1 && down_kind != .None {
		prepared_count = len(refs)
		for expert_slot in 0..<prepared_count {
			source := ws.expert_swiglu[expert_slot*ws.ff:][:ws.ff]
			cpu.mat_vec_prepare_pair(source, down_dtype, down_dtype, &ws.workers[expert_slot].scratch)
		}
	}

	down_job := Qwen4_Moe_Cpu_Down_Job {
		ws             = ws,
		block          = block,
		refs           = refs,
		out            = out,
		units          = ws.threads,
		prepared_count = prepared_count,
	}
	tensor.parallel_for(pool, ws.threads, rawptr(&down_job), qwen4_moe_cpu_down_body)
}

// Qwen4_Moe_Cpu_Decode_Job is the single-dispatch decode plan: `units` workers
// each stream the experts whose index matches their slot modulo `units`.
@(private)
Qwen4_Moe_Cpu_Decode_Job :: struct {
	ws:               ^Qwen4_Moe_Cpu_Scratch,
	block:            ^Qwen4_Block_Weights,
	x:                []f32,
	refs:             []Qwen4_Moe_Cpu_Expert_Ref,
	units:            int,
	had_down:         bool,
	down_block_size:  int,
	down_signs:       []f32,
	down_signs_after: bool,
}

// qwen4_moe_cpu_decode_body streams whole experts, one per worker, and folds
// each expert's router weight into the worker's partial as it goes.
@(private)
qwen4_moe_cpu_decode_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Moe_Cpu_Decode_Job)(user_data)
	ws := job.ws
	dim := ws.dim
	ff := ws.ff
	for slot in start..<end {
		worker := &ws.workers[slot]
		has_partial := false
		for index := slot; index < len(job.refs); index += job.units {
			ref := job.refs[index]
			gate := qwen4_moe_cpu_expert_weight(job.block.ffn_gate_exps, ref.expert_id, 0, ff)
			up := qwen4_moe_cpu_expert_weight(job.block.ffn_up_exps, ref.expert_id, 0, ff)
			down := qwen4_moe_cpu_expert_weight(job.block.ffn_down_exps, ref.expert_id, 0, dim)
			if gate.data == nil || up.data == nil || down.data == nil {
				continue
			}
			cpu.mat_vec_swiglu_prepared(worker.swiglu, gate, up, job.x, &ws.batch_in_scratch)
			if job.had_down {
				cpu.hadamard_apply(worker.swiglu, worker.swiglu, ff, job.down_block_size, job.down_signs, job.down_signs_after)
			}
			cpu.mat_vec(worker.down, down, worker.swiglu, &worker.scratch)
			weight := ref.weight
			if !has_partial {
				for value, channel in worker.down {
					worker.partial[channel] = weight*value
				}
				has_partial = true
			} else {
				for value, channel in worker.down {
					worker.partial[channel] += weight*value
				}
			}
		}
		if !has_partial {
			qwen4_moe_cpu_clear(worker.partial)
		}
	}
}

// Qwen4_Moe_Cpu_Gate_Job is the first tiled dispatch: each slot owns a
// contiguous range of 4-row gate+up tile groups across the flattened expert
// rows.
@(private)
Qwen4_Moe_Cpu_Gate_Job :: struct {
	ws:                ^Qwen4_Moe_Cpu_Scratch,
	block:             ^Qwen4_Block_Weights,
	x:                 []f32,
	refs:              []Qwen4_Moe_Cpu_Expert_Ref,
	tile_rows:         int,
	groups_per_expert: int,
	total_groups:      int,
	slots:             int,
}

// qwen4_moe_cpu_gate_body streams the gate and up rows of each slot's
// flattened tile-group range and writes their SwiGLU product, so the second
// dispatch only has to stream down.
@(private)
qwen4_moe_cpu_gate_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Moe_Cpu_Gate_Job)(user_data)
	ws := job.ws
	ff := ws.ff
	gpe := job.groups_per_expert
	tile_rows := job.tile_rows
	for slot in start..<end {
		g_start, g_count := qwen4_moe_cpu_row_split(job.total_groups, slot, job.slots)
		g_end := g_start + g_count
		for g := g_start; g < g_end; {
			expert_slot := g/gpe
			if expert_slot >= len(job.refs) {
				break
			}
			in_expert := g%gpe
			take := min(g_end-g, gpe-in_expert)
			row_start := in_expert*tile_rows
			row_count := take*tile_rows
			g += take
			ref := job.refs[expert_slot]
			gate := qwen4_moe_cpu_expert_weight(job.block.ffn_gate_exps, ref.expert_id, row_start, row_count)
			up := qwen4_moe_cpu_expert_weight(job.block.ffn_up_exps, ref.expert_id, row_start, row_count)
			if gate.data == nil || up.data == nil {
				continue
			}
			base := expert_slot*ff+row_start
			swiglu_dst := ws.expert_swiglu[base:][:row_count]
			cpu.mat_vec_swiglu_prepared(swiglu_dst, gate, up, job.x, &ws.batch_in_scratch)
		}
	}
}

// Qwen4_Moe_Cpu_Down_Job is the second tiled dispatch: each unit owns one
// contiguous `dim/units` range of output rows.
@(private)
Qwen4_Moe_Cpu_Down_Job :: struct {
	ws:             ^Qwen4_Moe_Cpu_Scratch,
	block:          ^Qwen4_Block_Weights,
	refs:           []Qwen4_Moe_Cpu_Expert_Ref,
	out:            []f32,
	units:          int,
	prepared_count: int,
}

// qwen4_moe_cpu_down_body streams the down rows of every missed expert against
// the SwiGLU rows the first dispatch produced, weighted per expert.
@(private)
qwen4_moe_cpu_down_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Moe_Cpu_Down_Job)(user_data)
	ws := job.ws
	dim := ws.dim
	ff := ws.ff
	for unit in start..<end {
		row_start, row_count := qwen4_moe_cpu_row_split(dim, unit, job.units)
		if row_count <= 0 {
			continue
		}
		worker := &ws.workers[unit]
		buf := worker.down[:row_count]
		partial := worker.partial[:row_count]
		has_partial := false
		for &ref, expert_slot in job.refs {
			down := qwen4_moe_cpu_expert_weight(job.block.ffn_down_exps, ref.expert_id, row_start, row_count)
			if down.data == nil {
				continue
			}
			source := ws.expert_swiglu[expert_slot*ff:][:ff]
			if expert_slot < job.prepared_count {
				cpu.mat_mul_prepared(buf, down, source, 1, &ws.workers[expert_slot].scratch)
			} else {
				cpu.mat_vec(buf, down, source, &worker.scratch)
			}
			weight := ref.weight
			if !has_partial {
				for value, channel in buf {
					partial[channel] = weight*value
				}
				has_partial = true
			} else {
				for value, channel in buf {
					partial[channel] += weight*value
				}
			}
		}
		if has_partial {
			out := job.out[row_start:][:row_count]
			for value, channel in partial {
				out[channel] += value
			}
		}
	}
}

// qwen4_moe_cpu_combine adds the first `workers_used` worker partials into
// `out`. Each partial is a separate sequential pass, so the fold reads whole
// cache lines and the compiler can vectorize it.
@(private)
qwen4_moe_cpu_combine :: proc(ws: ^Qwen4_Moe_Cpu_Scratch, out: []f32, workers_used: int) {
	if ws == nil || workers_used <= 0 {
		return
	}
	count := min(workers_used, len(ws.workers))
	for worker_index in 0..<count {
		for value, channel in ws.workers[worker_index].partial {
			out[channel] += value
		}
	}
}

// qwen4_moe_cpu_touch asks the kernel for readahead of one expert's three
// projections the first time the expert is streamed, then records it as warm so
// later steps issue no readahead syscall at all.
@(private)
qwen4_moe_cpu_touch :: proc(ws: ^Qwen4_Moe_Cpu_Scratch, block: ^Qwen4_Block_Weights, layer, expert: int) {
	if qwen4_moe_cpu_is_warm(ws, layer, expert) {
		return
	}
	qwen4_vk_hybrid_prefetch(expert_slice(block.ffn_gate_exps, expert))
	qwen4_vk_hybrid_prefetch(expert_slice(block.ffn_up_exps, expert))
	qwen4_vk_hybrid_prefetch(expert_slice(block.ffn_down_exps, expert))
	qwen4_moe_cpu_mark_warm(ws, layer, expert)
}

// qwen4_moe_cpu_expert_weight views `row_count` rows of expert `expert`,
// starting at `row_start`, of a rank 3 routed-expert tensor as a row-major
// weight matrix. A view that cannot address that range returns a nil payload.
@(private)
qwen4_moe_cpu_expert_weight :: proc(
	view: Tensor_View,
	expert, row_start, row_count: int,
) -> cpu.Mat_Weight {
	data := expert_slice(view, expert)
	if data == nil || row_count <= 0 || row_start < 0 {
		return {}
	}
	row_bytes := tensor_view_row_bytes(view)
	if row_bytes <= 0 {
		return {}
	}
	offset := row_start*row_bytes
	if offset > len(data) || row_count > (len(data)-offset)/row_bytes {
		return {}
	}
	return cpu.Mat_Weight {
		data = data[offset:offset+row_count*row_bytes],
		dtype = view.dtype,
		rows = row_count,
		cols = view.cols,
	}
}

// qwen4_moe_cpu_block_fits reports whether one block's routed-expert tensors
// have exactly the geometry and dtypes the workspace and the quantized kernels
// were sized for. It is the guard that keeps a mis-sized model from reading
// past a payload inside a worker.
@(private)
qwen4_moe_cpu_block_fits :: proc(ws: ^Qwen4_Moe_Cpu_Scratch, block: ^Qwen4_Block_Weights) -> bool {
	gate := block.ffn_gate_exps
	up := block.ffn_up_exps
	down := block.ffn_down_exps
	if gate.cols != ws.dim || up.cols != ws.dim || down.cols != ws.ff {
		return false
	}
	if !qwen4_matrix_dtype(gate.dtype) ||
	   !qwen4_matrix_dtype(up.dtype) ||
	   !qwen4_matrix_dtype(down.dtype) {
		return false
	}
	if expert_slice_bytes(gate) != ws.ff*tensor_view_row_bytes(gate) {
		return false
	}
	if expert_slice_bytes(up) != ws.ff*tensor_view_row_bytes(up) {
		return false
	}
	if expert_slice_bytes(down) != ws.dim*tensor_view_row_bytes(down) {
		return false
	}
	return expert_slice_count(gate) > 0 && expert_slice_count(up) > 0 && expert_slice_count(down) > 0
}

// qwen4_moe_cpu_lora_fits rejects any routed-expert adapter pair whose loaded
// geometry disagrees with the block's rank-3 tensors before a worker reads it.
@(private)
qwen4_moe_cpu_lora_fits :: proc(block: ^Qwen4_Block_Weights, lora: ^LoRA_Adapter) -> bool {
	if lora == nil {
		return true
	}
	views := [3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}
	for view in views {
		if view.info == nil {
			continue
		}
		pair, found := lora.expert_pairs[view.info.name]
		if !found {
			continue
		}
		if !lora_expert_pair_matches_view(&pair, view) {
			return false
		}
	}
	return true
}

// qwen4_moe_cpu_expert_count is the routed expert count all three expert
// tensors agree on. A block with mismatched counts addresses nothing.
@(private)
qwen4_moe_cpu_expert_count :: proc(block: ^Qwen4_Block_Weights) -> int {
	gate := expert_slice_count(block.ffn_gate_exps)
	return min(gate, min(expert_slice_count(block.ffn_up_exps), expert_slice_count(block.ffn_down_exps)))
}

// qwen4_moe_cpu_row_split maps part `part` of `parts` onto a contiguous range of
// `rows`, handing the remainder one row at a time to the leading parts.
@(private)
qwen4_moe_cpu_row_split :: proc(rows, part, parts: int) -> (start, count: int) {
	if rows <= 0 || parts <= 0 || part < 0 || part >= parts {
		return 0, 0
	}
	base := rows/parts
	remainder := rows%parts
	start = part*base+min(part, remainder)
	count = base
	if part < remainder {
		count += 1
	}
	return
}

// qwen4_moe_cpu_aligned returns a `count`-element window of `raw` whose first
// element starts on a cache line. `raw` must hold at least `count` elements
// plus one cache line of slack.
@(private)
qwen4_moe_cpu_aligned :: proc(raw: []f32, count: int) -> []f32 {
	if count <= 0 || len(raw) < count {
		return raw
	}
	address := uintptr(raw_data(raw))
	offset := address%uintptr(QWEN4_MOE_CPU_CACHE_LINE)
	if offset == 0 {
		return raw[:count]
	}
	skip := int((uintptr(QWEN4_MOE_CPU_CACHE_LINE)-offset)/uintptr(size_of(f32)))
	return raw[skip:][:count]
}

// qwen4_moe_cpu_clear zeroes a slice in place.
@(private)
qwen4_moe_cpu_clear :: proc(values: []f32) {
	for &value in values {
		value = 0
	}
}

@(private)
Fitq_Moe_Tile_Job :: struct {
	mat:        ^quant.Fitq_Matrix,
	a_q:        []i8,
	a_blocks:   []quant.Fitq_A8_Block,
	block_size: int,
	y:          []f32,
}

@(private)
qwen4_moe_cpu_fitq_tile_worker :: proc(start, end, thread_idx: int, user_data: rawptr) {
	_ = thread_idx
	job := (^Fitq_Moe_Tile_Job)(user_data)
	cpu.fitq_avx2_gemv_tiles(
		job.mat, job.a_q, job.a_blocks, 1, job.block_size,
		start * quant.FITQ_TILE_SIDE, end * quant.FITQ_TILE_SIDE, job.y,
	)
}

// qwen4_moe_cpu_run_decode_fitq runs the missed routed experts of one FITQ 2.0
// token on the CPU: prepares the shared `gate_up` input once per layer, splits
// 16-row tiles across `pool`, applies SwiGLU, and accumulates weighted `down`
// projections into `dst`.
@(private)
Fitq_Moe_Expert_Job :: struct {
	weights:    ^Qwen4_Weights,
	block:      ^Qwen4_Block_Weights,
	experts:    []Qwen4_Moe_Cpu_Expert_Ref,
	gu_a_q:     []i8,
	gu_a_blk:   []quant.Fitq_A8_Block,
	gu_bs:      int,
	gu_signs:   []u32,
	width:      int,
	ff:         int,
	out_stride: int,
	out_buf:    []f32,
}

@(private)
qwen4_moe_cpu_fitq_expert_worker :: proc(start, end, thread_idx: int, user_data: rawptr) {
	_ = thread_idx
	job := (^Fitq_Moe_Expert_Job)(user_data)
	width := job.width
	ff := job.ff
	gu_bs := job.gu_bs
	gu_signs := job.gu_signs
	block := job.block
	weights := job.weights

	// Fixed stack-local scratch per worker: thread-safe, L1D/L2 resident.
	ensure(ff <= 512 && width <= 2048, "FITQ CPU MoE worker shape exceeds stack scratch")
	y_gu_arr: [1024]f32
	act_arr: [512]f32
	x_rot_arr: [512]f32
	a_q_arr: [512]i8
	a_blk_arr: [64]quant.Fitq_A8_Block
	y_gu := y_gu_arr[:2 * ff]
	act := act_arr[:ff]
	x_rot := x_rot_arr[:ff]
	a_q := a_q_arr[:ff]
	a_blk := a_blk_arr[:max(1, ff / 16)]

	for slot in start ..< end {
		ref := job.experts[slot]
		pair := block.fitq_experts[ref.expert_id]
		gu := pair.gate_up
		gu_out_signs := fitq_bytes_as_u32(gu.out_signs) if gu.rot_out > 1 else nil
		gu_mat := quant.Fitq_Matrix{
			code          = gu.code,
			n             = gu.n,
			k             = gu.k,
			unit          = gu.unit,
			rot_in        = gu.rot_in,
			rot_out       = gu.rot_out,
			a8_block_size = gu_bs,
			streams       = fitq_bytes_as_u32(gu.streams),
			s_row         = fitq_bytes_as_f32(gu.s_row),
			sign_in       = gu_signs,
			out_signs     = gu_out_signs,
		}
		cpu.fitq_avx2_gemv_tiles(&gu_mat, job.gu_a_q, job.gu_a_blk, 1, gu_bs, 0, gu.n, y_gu)
		if gu.rot_out > 1 {
			cpu.fitq_avx2_finish(y_gu, 1, gu.n, gu.rot_out, gu_out_signs)
		}
		cpu.swiglu(act, y_gu[:ff], y_gu[ff : 2 * ff])

		dn := pair.down
		dn_bs := quant.fitq_a8_effective_block_size(dn.k, weights.fitq.a8_block_size)
		dn_nblocks := dn.k / dn_bs
		dn_signs := fitq_bytes_as_u32(weights.fitq.entries[dn.sign_in_id].bits) if dn.rot_in > 1 else nil
		dn_out_signs := fitq_bytes_as_u32(dn.out_signs) if dn.rot_out > 1 else nil
		ok_dn := cpu.fitq_avx2_prepare(
			act[:dn.k], 1, dn.k, dn_bs, dn.rot_in,
			dn_signs, x_rot[:dn.k], a_q[:dn.k], a_blk[:dn_nblocks],
		)
		ensure(ok_dn, "FITQ MoE down AVX2 prepare failed")
		dn_mat := quant.Fitq_Matrix{
			code          = dn.code,
			n             = dn.n,
			k             = dn.k,
			unit          = dn.unit,
			rot_in        = dn.rot_in,
			rot_out       = dn.rot_out,
			a8_block_size = dn_bs,
			streams       = fitq_bytes_as_u32(dn.streams),
			s_row         = fitq_bytes_as_f32(dn.s_row),
			sign_in       = dn_signs,
			out_signs     = dn_out_signs,
		}
		dst_slot := job.out_buf[slot * job.out_stride : slot * job.out_stride + width]
		cpu.fitq_avx2_gemv_tiles(&dn_mat, a_q[:dn.k], a_blk[:dn_nblocks], 1, dn_bs, 0, dn.n, dst_slot)
		if dn.rot_out > 1 {
			cpu.fitq_avx2_finish(dst_slot, 1, dn.n, dn.rot_out, dn_out_signs)
		}
	}
}

qwen4_moe_cpu_run_decode_fitq :: proc(
	dst: []f32,
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	block: ^Qwen4_Block_Weights,
	x: []f32,
	experts: []Qwen4_Moe_Cpu_Expert_Ref,
	pool: ^tensor.Thread_Pool,
) {
	width := weights.cfg.embedding_length
	ff := weights.cfg.expert_ff_len
	ensure(len(dst) >= width && len(x) >= width, "FITQ CPU MoE buffer too short")
	qwen4_moe_cpu_clear(dst[:width])
	if len(experts) == 0 {
		return
	}

	fs := &state.fitq
	s := &state.scratch
	when ODIN_ARCH == .amd64 {
		if cpu.fitq_avx2_available() {
			first_gu := block.fitq_experts[experts[0].expert_id].gate_up
			gu_bs := quant.fitq_a8_effective_block_size(first_gu.k, weights.fitq.a8_block_size)
			gu_nblocks := first_gu.k / gu_bs
			gu_sign_id := first_gu.sign_in_id
			gu_signs: []u32
			if first_gu.rot_in > 1 {
				gu_signs = fitq_bytes_as_u32(weights.fitq.entries[gu_sign_id].bits)
			}
			// Prepare the shared gate_up input once for the layer.
			ok := cpu.fitq_avx2_prepare(
				x[:first_gu.k], 1, first_gu.k, gu_bs, first_gu.rot_in,
				gu_signs, fs.x_rot[:first_gu.k], fs.a_q[:first_gu.k], fs.a_blocks[:gu_nblocks],
			)
			ensure(ok, "FITQ MoE AVX2 prepare failed")

			// Fast path: 1 thread-pool wakeup for ALL missed experts in the layer
			// when len(experts) >= 2 (each worker computes gate_up -> SwiGLU -> down
			// for its own expert, keeping activations in cache with zero barriers).
			if pool != nil && len(experts) >= 2 {
				out_buf := make([]f32, len(experts) * width, context.temp_allocator)
				job := Fitq_Moe_Expert_Job{
					weights    = weights,
					block      = block,
					experts    = experts,
					gu_a_q     = fs.a_q[:first_gu.k],
					gu_a_blk   = fs.a_blocks[:gu_nblocks],
					gu_bs      = gu_bs,
					gu_signs   = gu_signs,
					width      = width,
					ff         = ff,
					out_stride = width,
					out_buf    = out_buf,
				}
				tensor.parallel_for(pool, len(experts), rawptr(&job), qwen4_moe_cpu_fitq_expert_worker)
				for ref, slot in experts {
					w := ref.weight
					src_slot := out_buf[slot * width : (slot + 1) * width]
					for i in 0 ..< width {
						dst[i] += w * src_slot[i]
					}
				}
				fs.last_sign_id = -2
				return
			}

			// Single-miss path: tile-split across workers.
			max_stage := len(s.expert_outputs) / ff
			can_stage := max_stage >= len(experts)
			gu_tiles := (2 * ff) / quant.FITQ_TILE_SIDE
			dn_tiles := width / quant.FITQ_TILE_SIDE

			if can_stage {
				for ref, slot in experts {
					gu := block.fitq_experts[ref.expert_id].gate_up
					gu_out_signs := fitq_bytes_as_u32(gu.out_signs) if gu.rot_out > 1 else nil
					gu_mat := quant.Fitq_Matrix{
						code          = gu.code,
						n             = gu.n,
						k             = gu.k,
						unit          = gu.unit,
						rot_in        = gu.rot_in,
						rot_out       = gu.rot_out,
						a8_block_size = gu_bs,
						streams       = fitq_bytes_as_u32(gu.streams),
						s_row         = fitq_bytes_as_f32(gu.s_row),
						sign_in       = gu_signs,
						out_signs     = gu_out_signs,
					}
					job := Fitq_Moe_Tile_Job{
						mat        = &gu_mat,
						a_q        = fs.a_q[:gu.k],
						a_blocks   = fs.a_blocks[:gu_nblocks],
						block_size = gu_bs,
						y          = fs.y_tmp[:gu.n],
					}
					if pool != nil && gu_tiles >= 4 {
						tensor.parallel_for(pool, gu_tiles, rawptr(&job), qwen4_moe_cpu_fitq_tile_worker)
					} else {
						cpu.fitq_avx2_gemv_tiles(&gu_mat, job.a_q, job.a_blocks, 1, gu_bs, 0, gu.n, job.y)
					}
					if gu.rot_out > 1 {
						cpu.fitq_avx2_finish(fs.y_tmp[:gu.n], 1, gu.n, gu.rot_out, gu_out_signs)
					}
					cpu.swiglu(s.expert_outputs[slot * ff : (slot + 1) * ff], fs.y_tmp[:ff], fs.y_tmp[ff : 2 * ff])
				}
				for ref, slot in experts {
					dn := block.fitq_experts[ref.expert_id].down
					dn_bs := quant.fitq_a8_effective_block_size(dn.k, weights.fitq.a8_block_size)
					dn_nblocks := dn.k / dn_bs
					dn_signs := fitq_bytes_as_u32(weights.fitq.entries[dn.sign_in_id].bits) if dn.rot_in > 1 else nil
					dn_out_signs := fitq_bytes_as_u32(dn.out_signs) if dn.rot_out > 1 else nil
					act := s.expert_outputs[slot * ff : (slot + 1) * ff]
					ok_dn := cpu.fitq_avx2_prepare(
						act, 1, dn.k, dn_bs, dn.rot_in,
						dn_signs, fs.x_rot[:dn.k], fs.a_q[:dn.k], fs.a_blocks[:dn_nblocks],
					)
					ensure(ok_dn, "FITQ MoE down AVX2 prepare failed")
					dn_mat := quant.Fitq_Matrix{
						code          = dn.code,
						n             = dn.n,
						k             = dn.k,
						unit          = dn.unit,
						rot_in        = dn.rot_in,
						rot_out       = dn.rot_out,
						a8_block_size = dn_bs,
						streams       = fitq_bytes_as_u32(dn.streams),
						s_row         = fitq_bytes_as_f32(dn.s_row),
						sign_in       = dn_signs,
						out_signs     = dn_out_signs,
					}
					job := Fitq_Moe_Tile_Job{
						mat        = &dn_mat,
						a_q        = fs.a_q[:dn.k],
						a_blocks   = fs.a_blocks[:dn_nblocks],
						block_size = dn_bs,
						y          = fs.y_tmp[:dn.n],
					}
					if pool != nil && dn_tiles >= 4 {
						tensor.parallel_for(pool, dn_tiles, rawptr(&job), qwen4_moe_cpu_fitq_tile_worker)
					} else {
						cpu.fitq_avx2_gemv_tiles(&dn_mat, job.a_q, job.a_blocks, 1, dn_bs, 0, dn.n, job.y)
					}
					if dn.rot_out > 1 {
						cpu.fitq_avx2_finish(fs.y_tmp[:dn.n], 1, dn.n, dn.rot_out, dn_out_signs)
					}
					w := ref.weight
					for i in 0 ..< width {
						dst[i] += w * fs.y_tmp[i]
					}
				}
				fs.last_sign_id = -2
				return
			}
		}
	}

	// Scalar / non-staged fallback.
	for ref in experts {
		pair := block.fitq_experts[ref.expert_id]
		qwen4_fitq_project_vec(weights, state, fs.y_tmp[:2 * ff], pair.gate_up, x, pool)
		cpu.swiglu(s.expert_buf[:ff], fs.y_tmp[:ff], fs.y_tmp[ff : 2 * ff])
		qwen4_fitq_project_vec(weights, state, s.expert_down[:width], pair.down, s.expert_buf[:ff], pool)
		w := ref.weight
		for i in 0 ..< width {
			dst[i] += w * s.expert_down[i]
		}
	}
}
