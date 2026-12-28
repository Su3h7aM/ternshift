package model

import "core:os"
import gguf "../gguf"
import tensor "../tensor"
import tracy "../tracy"

Cold_Expert_Ref :: struct {
	file: ^gguf.File,
	shard: u32,
	tensor_offset: u64,
	expert_count: int,
	expert_bytes: u64,
	dtype: tensor.DType,
	rows, cols: int,
}

Cold_Expert_Range :: struct {
	offset: u64,
	prefix, span: int,
}

cold_expert_enabled :: proc(enabled: bool, model_bytes, ram_budget_bytes: u64) -> bool {
	return enabled && model_bytes > ram_budget_bytes
}

cold_expert_range :: proc(ref: Cold_Expert_Ref, expert: int, alignment: u64) -> (Cold_Expert_Range, bool) {
	if ref.file == nil || int(ref.shard) >= len(ref.file.shards) || expert < 0 ||
	   expert >= ref.expert_count || ref.expert_bytes == 0 || alignment == 0 ||
	   alignment > u64(max(int)) || alignment & (alignment - 1) != 0 {
		return {}, false
	}
	limit := min(ref.file.shards[ref.shard].size, u64(max(i64)))
	if ref.tensor_offset > limit || ref.expert_bytes > (limit - ref.tensor_offset) / u64(ref.expert_count) {
		return {}, false
	}
	start := ref.tensor_offset + u64(expert) * ref.expert_bytes
	mask := alignment - 1
	prefix := start & mask
	span := (prefix + ref.expert_bytes + mask) &~ mask
	if span > u64(max(int)) {
		return {}, false
	}
	return {start - prefix, int(prefix), int(span)}, true
}

// Consume only our own completion; unrelated prefetch results remain queued.
@(private)
cold_expert_read :: proc(ring: ^Cold_IO_Ring, request: Cold_IO_Request) -> int {
	zone := tracy.zone("io.expert_read")
	if ring != nil && cold_io_enqueue(ring, request) == .Accepted {
		cold_io_submit(ring)
		for &slot in ring.slots {
			if slot.state == .Free || slot.request.key != request.key {
				continue
			}
			when ODIN_OS == .Linux {
				for slot.state == .Pending {
					cold_io_linux_reap(ring, 1)
				}
			}
			count := slot.bytes
			slot = {}
			if count >= 0 {
				tracy.zone_bytes(zone, u64(count))
				trace_read_bytes(u64(count))
				return count
			}
			break
		}
	}
	count, _ := os.read_at(request.file, request.dst, i64(request.offset))
	size := max(0, count)
	tracy.zone_bytes(zone, u64(size))
	trace_read_bytes(u64(size))
	return count
}

Cold_Expert_Lease :: struct {
	data: []u8,
	cache: ^Warm_Expert_Cache,
	slot: ^Warm_Expert_Slot,
}

// Refs and packed bytes are gate, up, down, in order. Scratch must outlive
// the lease; the optional aligned bounce buffer is reusable on return.
cold_expert_acquire :: proc(
	cache: ^Warm_Expert_Cache, ring: ^Cold_IO_Ring, key: Expert_Key,
	refs: [3]Cold_Expert_Ref, scratch, bounce: []u8,
) -> (Cold_Expert_Lease, bool) {
	zone := tracy.zone("io.cold_expert")
	total := 0
	for ref in refs {
		if _, ok := cold_expert_range(ref, int(key.expert), 1); !ok || ref.expert_bytes > u64(max(int) - total) {
			return {}, false
		}
		total += int(ref.expert_bytes)
	}
	if cache != nil {
		if slot := warm_expert_cache_pin(cache, key); slot != nil {
			if len(slot.data) != total {
				warm_expert_cache_unpin(cache, slot)
				return {}, false
			}
			tracy.zone_bytes(zone, u64(total))
			return {slot.data, cache, slot}, true
		}
	}
	if total > len(scratch) {
		return {}, false
	}
	cursor := 0
	kinds := [3]Cold_IO_Kind{.Expert_Gate, .Expert_Up, .Expert_Down}
	for ref, index in refs {
		shard := &ref.file.shards[ref.shard]
		size := int(ref.expert_bytes)
		dst := scratch[cursor:cursor + size]
		cursor += size
		request := Cold_IO_Request{
			key = {kinds[index], u64(key.layer) << 32 | u64(key.expert)},
			priority = .Demand,
		}
		if shard.direct_fd != nil && shard.direct_align > 0 {
			aligned, ok := cold_expert_range(ref, int(key.expert), u64(shard.direct_align))
			if ok && aligned.span <= len(bounce) && uintptr(raw_data(bounce)) % uintptr(shard.direct_align) == 0 {
				request.file = shard.direct_fd
				request.offset = aligned.offset
				request.dst = bounce[:aligned.span]
				count := cold_expert_read(ring, request)
				if cache != nil {
					cache.bytes_read_cold += u64(max(0, count))
				}
				if count >= aligned.prefix + size {
					copy(dst, bounce[aligned.prefix:aligned.prefix + size])
					continue
				}
			}
		}
		if shard.file == nil {
			return {}, false
		}
		request.file = shard.file
		request.offset = ref.tensor_offset + u64(key.expert) * ref.expert_bytes
		request.dst = dst
		count := cold_expert_read(ring, request)
		if cache != nil {
			cache.bytes_read_cold += u64(max(0, count))
		}
		if count != size {
			return {}, false
		}
	}
	if cache != nil {
		if slot := warm_expert_cache_admit(cache, key, scratch[:total]); slot != nil {
			return {slot.data, cache, slot}, true
		}
	}
	return {data = scratch[:total]}, true
}

cold_expert_release :: proc(lease: ^Cold_Expert_Lease) {
	if lease.slot != nil {
		warm_expert_cache_unpin(lease.cache, lease.slot)
	}
	lease^ = {}
}
