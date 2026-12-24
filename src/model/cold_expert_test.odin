package model

import "core:bytes"
import "core:mem"
import "core:os"
import "core:testing"
import gguf "../gguf"

@(test)
cold_expert_bounds :: proc(t: ^testing.T) {
	testing.expect(t, cold_expert_enabled(true, 101, 100))
	testing.expect(t, !cold_expert_enabled(true, 100, 100) && !cold_expert_enabled(false, 101, 100))
	file: gguf.File
	append(&file.shards, gguf.Shard{size = 12289})
	defer delete(file.shards)
	ref := Cold_Expert_Ref{file = &file, tensor_offset = 4089, expert_bytes = 4100, expert_count = 2}
	aligned, ok := cold_expert_range(ref, 1, 4096)
	testing.expect(t, ok && aligned.offset == 4096 && aligned.prefix == 4093 && aligned.span == 12288)
	for expert in ([]int{-1, 2}) {
		_, valid := cold_expert_range(ref, expert, 4096)
		testing.expect(t, !valid)
	}
	_, bad_alignment := cold_expert_range(ref, 0, 3)
	testing.expect(t, !bad_alignment)
	ref.expert_bytes = max(u64)
	_, overflow := cold_expert_range(ref, 1, 4096)
	testing.expect(t, !overflow)
}

@(test)
cold_expert_round_trip :: proc(t: ^testing.T) {
	image: [dynamic]u8
	defer delete(image)
	for symbol in gguf.GGUF_MAGIC {
		append(&image, u8(symbol))
	}
	ple_batch_put_u32(&image, 3)
	ple_batch_put_u64(&image, 3)
	ple_batch_put_u64(&image, 0)
	names := [3]string{"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"}
	for name, index in names {
		ple_batch_put_text(&image, name)
		ple_batch_put_u32(&image, 3)
		ple_batch_put_u64(&image, 4)
		ple_batch_put_u64(&image, 2)
		ple_batch_put_u64(&image, 2)
		ple_batch_put_u32(&image, u32(gguf.GGML_Type.F32))
		ple_batch_put_u64(&image, u64(index * 64))
	}
	for len(image) % 32 != 0 {
		append(&image, 0)
	}
	for index in 0 ..< 192 {
		append(&image, u8(index))
	}
	temp, create_err := os.create_temp_file("", "ternshift-experts-*.gguf")
	if !testing.expect(t, create_err == nil) {
		return
	}
	defer os.close(temp)
	defer os.remove(os.name(temp))
	written, write_err := os.write(temp, image[:])
	if !testing.expect(t, write_err == nil && written == len(image)) {
		return
	}
	file, open_err := gguf.open(os.name(temp), .Cold_Fd)
	if !testing.expect(t, open_err == .None) {
		return
	}
	defer gguf.close(file)
	mappings: [3][]u8
	state := Qwen4_Load_State{mappings = mappings[:]}
	refs: [3]Cold_Expert_Ref
	for name, index in names {
		_, ordinary_err := qwen4_require_view(file, name)
		testing.expect(t, ordinary_err == .Unmapped_Tensor)
		view, err := qwen4_require_view(file, name, &state, &refs[index])
		testing.expect(t, err == .None && view.data == nil && refs[index].expert_bytes == 32)
	}
	invalid := file.tensors[0]
	invalid.nbytes -= 1
	rejected: Cold_Expert_Ref
	_, size_err := tensor_view_cold_expert(file, &invalid, &rejected)
	testing.expect(t, size_err == .Invalid_Shape && rejected.file == nil)
	invalid = file.tensors[0]
	invalid.n_dims = 2
	invalid.dims[1] = 4
	_, rank_err := tensor_view_cold_expert(file, &invalid, &rejected)
	testing.expect(t, rank_err == .Invalid_Shape && rejected.file == nil)
	when ODIN_OS == .Linux || ODIN_OS == .Darwin || ODIN_OS == .FreeBSD || ODIN_OS == .OpenBSD || ODIN_OS == .NetBSD {
		dense, err := qwen4_require_view(file, names[0], &state)
		defer gguf.unmap_read_only(mappings[0])
		testing.expect(t, err == .None && len(dense.data) == 64 && dense.data[63] == 63)
	}
	cache: Warm_Expert_Cache
	testing.expect(t, warm_expert_cache_init(&cache, 4096, 0, 0, 0, 96, 1, 2))
	defer warm_expert_cache_destroy(&cache)
	ring: Cold_IO_Ring
	cold_io_init(&ring)
	defer cold_io_destroy(&ring)
	storage: [8192]u8
	bounce := (cast([^]u8)mem.align_forward(&storage[0], 4096))[:4096]
	scratch: [96]u8
	_, short_ok := cold_expert_acquire(nil, nil, {0, 1}, refs, scratch[:95], nil)
	testing.expect(t, !short_ok)
	queued: [4]u8
	testing.expect(t, cold_io_enqueue(&ring, {
		key = {.Ple_Run, 1}, priority = .Prefetch, file = file.shards[0].file, dst = queued[:],
	}) == .Accepted)
	for pass in 0 ..< 3 {
		if pass == 1 {
			gguf.enable_direct_io(&file.shards[0])
		}
		before := cache.bytes_read_cold
		lease, ok := cold_expert_acquire(&cache, &ring if pass != 0 else nil, {0, 1}, refs, scratch[:], bounce)
		if !testing.expect(t, ok) {
			return
		}
		defer cold_expert_release(&lease)
		testing.expect(t, (lease.slot == nil) == (pass == 0))
		for index in 0 ..< 3 {
			start := len(image) - 192 + index * 64 + 32
			testing.expect(t, bytes.equal(lease.data[index * 32:][:32], image[start:start + 32]))
		}
		testing.expect(t, (cache.bytes_read_cold == before) == (pass == 2))
		scratch = {}
	}
	testing.expect(t, cache.admits == 1 && cache.hits == 1 && cache.misses == 2)
	when ODIN_OS == .Linux {
		for ring.backend.pending > 0 {
			cold_io_linux_reap(&ring, 1)
		}
	}
	results: [1]Cold_IO_Result
	testing.expect(t, cold_io_poll(&ring, results[:]) == 1 && results[0].key.kind == .Ple_Run && results[0].bytes == 4)
}
