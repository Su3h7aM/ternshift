package vk

import "../tracy"
@(require) import "core:fmt"
@(require) import "core:sync"

// The memory data of a trace: the Tracy memory events of each Vulkan
// allocation, the use of the memory by purpose, and the process totals. Without
// -define:TERNSHIFT_TRACY=true the procedures do nothing.

// Mem_Use is the purpose of an allocation. None: no scope gave one.
Mem_Use :: enum u8 {
	None,
	Weights,
	Kv,
	Expert_Slabs,
	Staging,
	Compute,
	Drafter,
	Encoder,
	Other,
}

@(private)
Mem_Pool :: enum u8 {
	Vram,
	Host_Visible,
}

when tracy.ENABLED {
	@(private)
	Buffer_Trace :: struct {
		bytes, connection: u64, // connection: of the alloc event, zero: none
		use:               Mem_Use,
		pool:              Mem_Pool,
		sent:              bool,
	}

	// Tracy compares the pool names by address.
	@(private)
	MEM_POOL_NAMES := [Mem_Pool]cstring{.Vram = "vram", .Host_Visible = "host_visible"}
	@(private)
	MEM_POOL_TEXT := [Mem_Pool]string{.Vram = "vram", .Host_Visible = "host_visible"}
	@(private)
	MEM_USE_TEXT := [Mem_Use]string{
		.None = "", .Weights = "weights", .Kv = "kv", .Expert_Slabs = "expert_slabs", .Staging = "staging",
		.Compute = "compute", .Drafter = "drafter", .Encoder = "encoder", .Other = "other",
	}

	@(private)
	Mem_State :: struct {
		mutex:          sync.Mutex,
		connection:     u64, // the one that `sent`, `declared` and the reported values are of
		live, sent:     [Mem_Pool]u64,
		use, reported:  [Mem_Use][Mem_Pool]u64,
		declared:       bool,
		plots:          [5]f64,
		io_sampled:     [2]u64,
	}
	@(private)
	mem_state: Mem_State

	@(private)
	mem_read_bytes, mem_host_copy_bytes: u64

	@(private, thread_local)
	mem_current_use: Mem_Use

	@(private)
	mem_connect :: proc(state: ^Mem_State) {
		connection := tracy.connection_id()
		if connection != state.connection {
			state.connection = connection
			state.sent = {}
			state.reported = {}
			state.declared = false
			state.plots = -1
			state.io_sampled = {
				sync.atomic_load_explicit(&mem_read_bytes, .Relaxed),
				sync.atomic_load_explicit(&mem_host_copy_bytes, .Relaxed),
			}
		}
	}
} else {
	@(private)
	Buffer_Trace :: struct {}
}

// The completed bytes of file reads and host copies, for the plots io.read_bytes
// and host.copy_bytes.
@(disabled = !tracy.ENABLED)
trace_read_bytes :: proc(bytes: u64) {
	when tracy.ENABLED {
		if bytes > 0 {
			sync.atomic_add_explicit(&mem_read_bytes, bytes, .Relaxed)
		}
	}
}

@(disabled = !tracy.ENABLED)
trace_host_copy_bytes :: proc(bytes: u64) {
	when tracy.ENABLED {
		if bytes > 0 {
			sync.atomic_add_explicit(&mem_host_copy_bytes, bytes, .Relaxed)
		}
	}
}

// mem_use gives the purpose of the allocations until the end of the scope.
// A drafter or an encoder keeps its purpose in the scopes inside it.
@(deferred_out = mem_use_end)
mem_use :: #force_inline proc "contextless" (use: Mem_Use) -> (previous: Mem_Use) {
	when tracy.ENABLED {
		previous = mem_current_use
		if previous != .Drafter && previous != .Encoder {
			mem_current_use = use
		}
	}
	return
}

@(private)
mem_use_end :: #force_inline proc "contextless" (previous: Mem_Use) {
	when tracy.ENABLED {
		mem_current_use = previous
	}
}

@(private, disabled = !tracy.ENABLED)
mem_trace_alloc :: proc(buffer: ^Buffer, bytes: u64, pool: Mem_Pool) {
	when tracy.ENABLED {
		use := mem_current_use
		staging := buffer.kind == .Staging || buffer.kind == .Staging_GTT || buffer.kind == .Readback
		if staging && use != .Drafter && use != .Encoder {
			use = .Staging
		}
		sync.mutex_lock(&mem_state.mutex)
		defer sync.mutex_unlock(&mem_state.mutex)
		mem_connect(&mem_state)
		buffer.trace = {bytes = bytes, use = use, pool = pool}
		mem_state.live[pool] += bytes
		mem_state.use[use][pool] += bytes
		if tracy.connected() {
			buffer.trace.sent = true
			buffer.trace.connection = mem_state.connection
			mem_state.sent[pool] += bytes
			tracy.memory_alloc(u64(buffer.memory), bytes, MEM_POOL_NAMES[pool])
		}
	}
}

@(private, disabled = !tracy.ENABLED)
mem_trace_free :: proc(buffer: ^Buffer) {
	when tracy.ENABLED {
		info := buffer.trace
		if info.bytes == 0 {
			return
		}
		sync.mutex_lock(&mem_state.mutex)
		defer sync.mutex_unlock(&mem_state.mutex)
		mem_connect(&mem_state)
		mem_state.live[info.pool] -= info.bytes
		mem_state.use[info.use][info.pool] -= info.bytes
		if info.sent && info.connection == mem_state.connection {
			mem_state.sent[info.pool] -= info.bytes
			tracy.memory_free(u64(buffer.memory), MEM_POOL_NAMES[info.pool])
		}
		buffer.trace = {}
	}
}

// mem_sample sends the values that changed: the memory use by purpose and the
// memory plots. Call it at most one time for each token. `ctx` gives the use of
// the card by all processes.
@(disabled = !tracy.ENABLED)
mem_sample :: proc(ctx: ^Compute_Context = nil) {
	when tracy.ENABLED {
		if !tracy.connected() {
			return
		}
		gpu_state_sample(ctx)
		card: u64
		if ctx != nil && ctx.caps.memory_budget_supported {
			budget := query_memory_budget(ctx)
			free := budget.device_local_budget_bytes - min(budget.device_local_budget_bytes, budget.device_local_usage_bytes)
			card = budget.device_local_size_bytes - min(budget.device_local_size_bytes, free)
		}
		rss, major, minor := process_memory()

		sync.mutex_lock(&mem_state.mutex)
		defer sync.mutex_unlock(&mem_state.mutex)
		mem_connect(&mem_state)
		text: [96]u8
		if !mem_state.declared {
			mem_state.declared = true
			for pool in Mem_Pool {
				// Allocated before the capture connected: it has no memory event.
				if before := mem_state.live[pool] - mem_state.sent[pool]; before > 0 {
					tracy.message(fmt.bprintf(text[:], "mem.before pool=%s bytes=%d", MEM_POOL_TEXT[pool], before))
				}
			}
		}
		for use in Mem_Use {
			for pool in Mem_Pool {
				if use == .None || mem_state.use[use][pool] == mem_state.reported[use][pool] {
					continue
				}
				mem_state.reported[use][pool] = mem_state.use[use][pool]
				tracy.message(fmt.bprintf(text[:], "mem.use what=%s pool=%s bytes=%d", MEM_USE_TEXT[use], MEM_POOL_TEXT[pool], mem_state.use[use][pool]))
			}
		}
		last := &mem_state.plots
		if v := f64(mem_state.live[.Vram]); v != last[0] {
			last[0] = v
			tracy.plot("mem.vram_bytes", v)
		}
		if v := f64(card); card > 0 && v != last[1] {
			last[1] = v
			tracy.plot("mem.vram_card_bytes", v)
		}
		if v := f64(rss); rss > 0 && v != last[2] {
			last[2] = v
			tracy.plot("mem.rss_bytes", v)
		}
		if v := f64(major); v != last[3] {
			last[3] = v
			tracy.plot("mem.page_faults_major", v)
		}
		if v := f64(minor); v != last[4] {
			last[4] = v
			tracy.plot("mem.page_faults_minor", v)
		}
		for &value, index in mem_state.io_sampled {
			counter := index == 0 ? &mem_read_bytes : &mem_host_copy_bytes
			now := sync.atomic_load_explicit(counter, .Relaxed)
			if now == value {
				continue
			}
			change := now - value
			value = now
			if index == 0 {
				tracy.plot("io.read_bytes", f64(change))
			} else {
				tracy.plot("host.copy_bytes", f64(change))
			}
		}
	}
}

// copy_scope names the copies of copy_buffer and of the raw copy zones with the
// name "copy" until the end of the scope. `name` must be static. A name that
// ends in "_upload" is host to GPU, one in "_readback" GPU to host.
@(deferred_out = copy_scope_end)
copy_scope :: #force_inline proc "contextless" (name: string) -> (previous: string) {
	when tracy.ENABLED {
		previous = copy_current_name
		copy_current_name = name
	}
	return
}

@(private)
copy_scope_end :: #force_inline proc "contextless" (previous: string) {
	when tracy.ENABLED {
		copy_current_name = previous
	}
}

when tracy.ENABLED {
	@(private, thread_local)
	copy_current_name: string
}

@(private)
scoped_copy_name :: #force_inline proc "contextless" (name: string) -> string {
	when tracy.ENABLED {
		if copy_current_name != "" && (name == "copy" || name == "copy.upload" || name == "copy.readback" || name == "copy.device") {
			return copy_current_name
		}
	}
	return name
}

// The name of a copy that has no scope: its direction.
@(private)
transfer_name :: #force_inline proc "contextless" (dst, src: ^Buffer) -> string {
	when tracy.ENABLED {
		to_device := .DEVICE_LOCAL in dst.memory_flags
		from_device := .DEVICE_LOCAL in src.memory_flags
		if to_device != from_device {
			return to_device ? "copy.upload" : "copy.readback"
		}
		return "copy.device"
	} else {
		return "copy"
	}
}
