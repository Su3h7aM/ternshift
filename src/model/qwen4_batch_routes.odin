package model

import "core:mem"

// QWEN4_BATCH_ROUTES_DEFAULT_EXPERTS is the routed expert count of the observed
// Qwen4 model: 256 experts per block.
QWEN4_BATCH_ROUTES_DEFAULT_EXPERTS :: 256

// QWEN4_BATCH_ROUTES_DEFAULT_TOP_K is the number of routed experts one token
// selects per block.
QWEN4_BATCH_ROUTES_DEFAULT_TOP_K :: 8

// QWEN4_BATCH_ROUTES_DEFAULT_MAX_TOKENS bounds one batched routing workspace:
// the largest prefill chunk (`pp512`) and comfortably above every MTP
// verification batch (`M=2..5`).
QWEN4_BATCH_ROUTES_DEFAULT_MAX_TOKENS :: 512

// Qwen4_Route_Entry is one `(token, slot)` routing assignment inside an expert
// bucket. `weight` is the router weight of that assignment, copied verbatim so
// the scatter-combine can weight the expert output without touching the router
// arrays again.
Qwen4_Route_Entry :: struct {
	token_idx: i32,
	slot:      i32,
	weight:    f32,
}

// Qwen4_Route_Bucket describes one active expert's contiguous run of entries
// after a residency split. `offset` and `count` slice the workspace entries,
// `bucket_index` is the expert's position in `active_experts`, and
// `slab_index` is the VRAM slab the expert occupies, or -1 for a CPU bucket.
// `promoted` marks a bucket whose expert entered `slab_index` during this step,
// so its slab still holds the previous occupant's bytes until the weights are
// uploaded.
Qwen4_Route_Bucket :: struct {
	expert_id:    i32,
	slab_index:   i32,
	bucket_index: i32,
	offset:       i32,
	count:        i32,
	promoted:     bool,
}

// Qwen4_Batch_Routes is the pre-allocated MoE routing workspace of one batched
// step: `pp128`/`pp512` prefill or `M=2..5` MTP verification.
//
// `qwen4_batch_routes_init` allocates every buffer once, sized by
// `max_tokens * top_k` assignments and `n_experts` experts. After that,
// `qwen4_batch_routes_build`, `qwen4_batch_routes_split_by_residency` and
// `qwen4_batch_routes_scatter_combine` allocate nothing: building is a stable
// two-pass counting sort in `O(T*K + E)`, and the split only writes bucket
// descriptors into pre-allocated tables.
//
// After a successful build the workspace exposes three views:
//
//   - `active_experts`: the deduplicated experts with at least one assignment,
//     in ascending expert order.
//   - `bucket_offsets`: CSR offsets of length `len(active_experts) + 1`;
//     bucket `b` owns `entries[bucket_offsets[b]:bucket_offsets[b+1]]`.
//   - `entries`: every `(token_idx, slot, weight)` assignment grouped by
//     expert, in stable token order inside each bucket (token ascending, then
//     slot ascending).
//
// Grouping this way lets a grouped GEMM stream each active expert's weights
// once for all tokens in its bucket instead of once per token. The residency
// split then partitions the active buckets into GPU-resident buckets (with
// their slab index), offload buckets (large enough to stage onto the GPU for
// one submission) and CPU-miss buckets, so every tier runs over a disjoint
// entry range. The zero value owns nothing and destroys
// cleanly; a second destroy is a no-op.
Qwen4_Batch_Routes :: struct {
	allocator: mem.Allocator,
	max_tokens: int,
	n_experts:  int,
	top_k:      int,
	// token_count is the token count of the last successful build, or 0.
	token_count: int,
	// counts[e] is the assignment count of expert e in the last build.
	counts:  []i32,
	// cursors is scratch used while filling the buckets: the next write
	// position of each expert.
	cursors: []i32,
	// active_experts, bucket_offsets and entries are the truncated views of
	// the last build; their lengths are the valid counts, their storage is
	// the matching `*_storage` slice.
	active_experts: []i32,
	bucket_offsets: []i32,
	entries:        []Qwen4_Route_Entry,
	gpu_buckets:     []Qwen4_Route_Bucket,
	offload_buckets: []Qwen4_Route_Bucket,
	cpu_buckets:     []Qwen4_Route_Bucket,
	active_storage:  []i32,
	offsets_storage: []i32,
	entries_storage: []Qwen4_Route_Entry,
	gpu_storage:     []Qwen4_Route_Bucket,
	offload_storage: []Qwen4_Route_Bucket,
	cpu_storage:     []Qwen4_Route_Bucket,
}

// qwen4_batch_routes_init allocates the whole workspace for batches of at most
// `max_tokens` tokens routing to `top_k` of `n_experts` experts, using
// `allocator` for every buffer. It returns false on invalid geometry or out of
// memory, leaving the workspace zeroed. Re-initialising an initialized
// workspace releases the old buffers first.
qwen4_batch_routes_init :: proc(
	br: ^Qwen4_Batch_Routes,
	max_tokens: int,
	n_experts: int,
	top_k: int,
	allocator := context.allocator,
	loc := #caller_location,
) -> bool {
	if br == nil {
		return false
	}
	qwen4_batch_routes_destroy(br, loc)
	if max_tokens <= 0 || n_experts <= 0 || top_k <= 0 {
		return false
	}
	if max_tokens > max(int) / top_k || max_tokens > int(max(i32)) {
		return false
	}
	if n_experts >= int(max(i32)) {
		return false
	}
	max_entries := max_tokens * top_k
	if max_entries > int(max(i32)) {
		return false
	}

	built: Qwen4_Batch_Routes
	built.allocator = allocator
	built.max_tokens = max_tokens
	built.n_experts = n_experts
	built.top_k = top_k
	ok := false
	defer if !ok {
		qwen4_batch_routes_destroy(&built, loc)
	}

	counts, counts_err := make([]i32, n_experts, allocator, loc)
	if counts_err != nil {
		return false
	}
	built.counts = counts
	cursors, cursors_err := make([]i32, n_experts, allocator, loc)
	if cursors_err != nil {
		return false
	}
	built.cursors = cursors
	active, active_err := make([]i32, n_experts, allocator, loc)
	if active_err != nil {
		return false
	}
	built.active_storage = active
	offsets, offsets_err := make([]i32, n_experts + 1, allocator, loc)
	if offsets_err != nil {
		return false
	}
	built.offsets_storage = offsets
	entries, entries_err := make([]Qwen4_Route_Entry, max_entries, allocator, loc)
	if entries_err != nil {
		return false
	}
	built.entries_storage = entries
	gpu, gpu_err := make([]Qwen4_Route_Bucket, n_experts, allocator, loc)
	if gpu_err != nil {
		return false
	}
	built.gpu_storage = gpu
	cpu, cpu_err := make([]Qwen4_Route_Bucket, n_experts, allocator, loc)
	if cpu_err != nil {
		return false
	}
	built.cpu_storage = cpu
	offload, offload_err := make([]Qwen4_Route_Bucket, n_experts, allocator, loc)
	if offload_err != nil {
		return false
	}
	built.offload_storage = offload

	built.active_experts = built.active_storage[:0]
	built.bucket_offsets = built.offsets_storage[:0]
	built.entries = built.entries_storage[:0]
	built.gpu_buckets = built.gpu_storage[:0]
	built.offload_buckets = built.offload_storage[:0]
	built.cpu_buckets = built.cpu_storage[:0]

	br^ = built
	ok = true
	return true
}

// qwen4_batch_routes_destroy releases every buffer the workspace owns. A zero
// workspace and a second call are no-ops.
qwen4_batch_routes_destroy :: proc(br: ^Qwen4_Batch_Routes, loc := #caller_location) {
	if br == nil {
		return
	}
	allocator := br.allocator
	if br.counts != nil {
		delete(br.counts, allocator, loc)
	}
	if br.cursors != nil {
		delete(br.cursors, allocator, loc)
	}
	if br.active_storage != nil {
		delete(br.active_storage, allocator, loc)
	}
	if br.offsets_storage != nil {
		delete(br.offsets_storage, allocator, loc)
	}
	if br.entries_storage != nil {
		delete(br.entries_storage, allocator, loc)
	}
	if br.gpu_storage != nil {
		delete(br.gpu_storage, allocator, loc)
	}
	if br.offload_storage != nil {
		delete(br.offload_storage, allocator, loc)
	}
	if br.cpu_storage != nil {
		delete(br.cpu_storage, allocator, loc)
	}
	br^ = {}
}

// qwen4_batch_routes_clear empties every output view and zeroes the counting
// scratch, so a failed build never leaves stale buckets behind.
@(private)
qwen4_batch_routes_clear :: proc(br: ^Qwen4_Batch_Routes) {
	br.token_count = 0
	for &count in br.counts {
		count = 0
	}
	for &cursor in br.cursors {
		cursor = 0
	}
	if br.active_storage != nil {
		br.active_experts = br.active_storage[:0]
	} else {
		br.active_experts = nil
	}
	if br.offsets_storage != nil {
		br.bucket_offsets = br.offsets_storage[:0]
	} else {
		br.bucket_offsets = nil
	}
	if br.entries_storage != nil {
		br.entries = br.entries_storage[:0]
	} else {
		br.entries = nil
	}
	if br.gpu_storage != nil {
		br.gpu_buckets = br.gpu_storage[:0]
	} else {
		br.gpu_buckets = nil
	}
	if br.offload_storage != nil {
		br.offload_buckets = br.offload_storage[:0]
	} else {
		br.offload_buckets = nil
	}
	if br.cpu_storage != nil {
		br.cpu_buckets = br.cpu_storage[:0]
	} else {
		br.cpu_buckets = nil
	}
}

// qwen4_batch_routes_build groups the `token_count * top_k` routing assignments
// of one batched step by expert, in place, with no allocation.
//
// `expert_ids` and `expert_weights` are token-major: assignment `t * top_k + s`
// is slot `s` of token `t`. The build is a stable counting sort: the first pass
// counts assignments per expert, a prefix over the experts yields the CSR
// bucket offsets and the sorted active list, and the second token-major pass
// fills each bucket, preserving token (then slot) order inside it.
//
// It returns false, with the outputs cleared, when the workspace is
// uninitialized, `token_count` exceeds the workspace capacity, either input
// slice has the wrong length, or an expert id is out of range. `token_count`
// of 0 is valid and produces empty buckets. A successful build also clears any
// previous residency split.
qwen4_batch_routes_build :: proc(
	br: ^Qwen4_Batch_Routes,
	token_count: int,
	expert_ids: []i32,
	expert_weights: []f32,
) -> bool {
	if br == nil || br.entries_storage == nil {
		return false
	}
	if token_count < 0 || token_count > br.max_tokens {
		qwen4_batch_routes_clear(br)
		return false
	}
	total := token_count * br.top_k
	if len(expert_ids) != total || len(expert_weights) != total {
		qwen4_batch_routes_clear(br)
		return false
	}

	qwen4_batch_routes_clear(br)

	// Pass 1: count assignments per expert, validating every id.
	for expert_id in expert_ids {
		if expert_id < 0 || int(expert_id) >= br.n_experts {
			qwen4_batch_routes_clear(br)
			return false
		}
		br.counts[expert_id] += 1
	}

	// Prefix pass: ascending active experts, CSR offsets, fill cursors.
	active_count := 0
	running: i32 = 0
	for expert, expert_index in br.counts {
		if expert > 0 {
			br.active_storage[active_count] = i32(expert_index)
			br.offsets_storage[active_count] = running
			br.cursors[expert_index] = running
			running += expert
			active_count += 1
		}
	}
	br.offsets_storage[active_count] = running

	// Pass 2: stable fill in token-major order.
	for token in 0 ..< token_count {
		base := token * br.top_k
		for slot in 0 ..< br.top_k {
			index := base + slot
			expert_id := expert_ids[index]
			position := br.cursors[expert_id]
			br.entries_storage[position] = Qwen4_Route_Entry {
				token_idx = i32(token),
				slot      = i32(slot),
				weight    = expert_weights[index],
			}
			br.cursors[expert_id] += 1
		}
	}

	br.token_count = token_count
	br.active_experts = br.active_storage[:active_count]
	br.bucket_offsets = br.offsets_storage[:active_count + 1]
	br.entries = br.entries_storage[:total]
	return true
}

// qwen4_batch_routes_split_by_slabs partitions the active buckets of the last
// build into GPU-resident and CPU-miss buckets using one layer's slab table:
// `slab_for_expert[e] >= 0` means expert `e` occupies that VRAM slab, -1 means
// it stays in RAM. An empty table means every bucket is a CPU bucket.
//
// Both partitions preserve ascending expert order and carry each bucket's
// entry range, so the GPU tier and the CPU tier can process disjoint ranges
// concurrently with no further allocation. It returns false when the workspace
// is uninitialized or the table covers fewer than `n_experts` experts.
qwen4_batch_routes_split_by_slabs :: proc(
	br: ^Qwen4_Batch_Routes,
	slab_for_expert: []i32,
) -> bool {
	if br == nil || br.entries_storage == nil {
		return false
	}
	br.gpu_buckets = br.gpu_storage[:0]
	br.offload_buckets = br.offload_storage[:0]
	br.cpu_buckets = br.cpu_storage[:0]
	if len(slab_for_expert) != 0 && len(slab_for_expert) < br.n_experts {
		return false
	}
	gpu_count := 0
	cpu_count := 0
	for bucket_index in 0 ..< len(br.active_experts) {
		expert_id := br.active_experts[bucket_index]
		offset := br.bucket_offsets[bucket_index]
		bucket := Qwen4_Route_Bucket {
			expert_id    = expert_id,
			slab_index   = -1,
			bucket_index = i32(bucket_index),
			offset       = offset,
			count        = br.bucket_offsets[bucket_index + 1] - offset,
		}
		if len(slab_for_expert) != 0 {
			bucket.slab_index = slab_for_expert[expert_id]
		}
		if bucket.slab_index >= 0 {
			br.gpu_storage[gpu_count] = bucket
			gpu_count += 1
		} else {
			bucket.slab_index = -1
			br.cpu_storage[cpu_count] = bucket
			cpu_count += 1
		}
	}
	br.gpu_buckets = br.gpu_storage[:gpu_count]
	br.cpu_buckets = br.cpu_storage[:cpu_count]
	return true
}

// qwen4_batch_routes_split_by_residency is `qwen4_batch_routes_split_by_slabs`
// over one layer of a `Residency_Manager`: buckets whose expert occupies a
// VRAM slab in `layer` go to `gpu_buckets` with that slab index, the rest go
// to `cpu_buckets`. A nil manager splits everything to the CPU tier. It
// returns false for an uninitialized workspace or an out-of-range layer, and
// allocates nothing.
qwen4_batch_routes_split_by_residency :: proc(
	br: ^Qwen4_Batch_Routes,
	manager: ^Residency_Manager,
	layer: int,
) -> bool {
	if br == nil {
		return false
	}
	if manager == nil {
		return qwen4_batch_routes_split_by_slabs(br, nil)
	}
	if layer < 0 || layer >= manager.layer_count || manager.expert_count != br.n_experts {
		return false
	}
	start := layer * br.n_experts
	if start < 0 || start > len(manager.slab_for_expert) || br.n_experts > len(manager.slab_for_expert) - start {
		return false
	}
	return qwen4_batch_routes_split_by_slabs(br, manager.slab_for_expert[start:start + br.n_experts])
}

// qwen4_batch_routes_scatter_combine writes the per-token weighted parts sum
// into `dst`, allocating nothing.
//
// `expert_outs` is entry-major, in bucket order: row `i` of `dim` values is
// the expert output produced for `entries[i]`, exactly the layout a grouped
// GEMM emits. `dst` is zeroed over `token_count * dim` and then accumulated as
// `dst[t] += entries[i].weight * expert_outs[i]` for every entry of token `t`.
//
// The accumulation visits slots in ascending order per token (one pass over
// the entries per slot), so the additions for each token happen in the same
// order a naive token-major loop over slots would make them, bit for bit.
// Entries naming a token outside `token_count` or a negative slot are skipped,
// and a call with undersized `dst` or `expert_outs` is a no-op.
qwen4_batch_routes_scatter_combine :: proc(
	dst: []f32,
	token_count: int,
	dim: int,
	entries: []Qwen4_Route_Entry,
	expert_outs: []f32,
) {
	if token_count <= 0 || dim <= 0 {
		return
	}
	if token_count > max(int) / dim {
		return
	}
	total := token_count * dim
	if len(dst) < total || len(entries) > max(int) / dim || len(expert_outs) < len(entries) * dim {
		return
	}
	for &value in dst[:total] {
		value = 0
	}
	if len(entries) == 0 {
		return
	}

	max_slot: i32 = -1
	for entry in entries {
		if entry.slot > max_slot {
			max_slot = entry.slot
		}
	}
	// Slot passes cost one sweep per slot. Valid build output has
	// `max_slot + 1 == top_k <= len(entries)`, so the exact-order path is
	// linear in `top_k`. A sparse caller-supplied entry set with a huge slot
	// falls back to a single grouped sweep instead of looping over the gap.
	if max_slot >= 0 && int(max_slot) + 1 <= len(entries) {
		for slot in i32(0) ..= max_slot {
			for entry, entry_index in entries {
				if entry.slot != slot {
					continue
				}
				token := int(entry.token_idx)
				if entry.token_idx < 0 || token >= token_count {
					continue
				}
				source := entry_index * dim
				target := token * dim
				for d in 0 ..< dim {
					dst[target + d] += entry.weight * expert_outs[source + d]
				}
			}
		}
		return
	}

	for entry, entry_index in entries {
		if entry.slot < 0 {
			continue
		}
		token := int(entry.token_idx)
		if entry.token_idx < 0 || token >= token_count {
			continue
		}
		source := entry_index * dim
		target := token * dim
		for d in 0 ..< dim {
			dst[target + d] += entry.weight * expert_outs[source + d]
		}
	}
}
