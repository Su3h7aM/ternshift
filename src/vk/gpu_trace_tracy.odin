package vk

import "../tracy"
@(require) import "base:runtime"
@(require) import "core:fmt"
@(require) import "core:strings"
@(require) import "core:sync"
@(require) import "core:time"
@(require) import "vendor:vulkan"

// The GPU zones of Tracy. Each command buffer owns its queries and its list of
// zones. When a submission is complete, its times are read, all its zones go to
// Tracy as one group, and the host resets the queries. Thus a cached buffer
// gives new zones for each submission.
//
// Time stamps on RADV: TOP_OF_PIPE is a copy of the clock by the command
// processor. CmdWriteTimestamp first emits the waits of the earlier barriers, so
// a start is the moment when the dispatch can go. All other stages are an
// end-of-pipe event: it waits for the shaders of all earlier dispatches. Thus the
// end of an independent dispatch is not before the end of the one before it.

when tracy.ENABLED {
	// Queries in one pool. A multiple of each stride.
	TRACE_POOL :: 128
	TRACE_NO_QUERY :: max(u32)
	TRACE_CALIBRATE_NS :: 100_000_000
	// Drift between the clocks that the estimate without calibration permits.
	TRACE_DRIFT :: 200e-6

	Gpu_Trace :: struct {
		slots:   map[vulkan.CommandBuffer]^Trace_Slot,
		// The slot of the last lookup.
		last:    ^Trace_Slot,
		// Slots of freed buffers. They keep their pools.
		idle:    [dynamic]^Trace_Slot,
		// Compute queue, dedicated transfer queue.
		lanes:   [2]Trace_Lane,
		results: [dynamic]Trace_Result,
		// Messages about untimed work that the present capture has.
		told:    map[Trace_Untimed]struct {},
		told_connection: u64,
		host_clock: enum {Unknown, Calibrated, Estimated},
		// Submissions and dispatches while a capture is connected, timed dispatches
		// in the trace, and zones that a missing timestamp removed.
		submissions, dispatches, timed, incomplete: u64,
	}

	Trace_Clock :: struct {
		ticks: u64,
		// Of time.tick_now.
		ns:    i64,
	}

	// Trace_Lane is one queue and its Tracy context.
	Trace_Lane :: struct {
		state:      enum {New, Ready, Off},
		id:         u8,
		// The connection that the calibration is for. A new connection knows only
		// the creation of the context.
		connection: u64,
		origin:     Trace_Clock,
		anchor:     Trace_Clock,
		// A recent tick value without a wrap at the valid bits of the queue.
		ticks:      u64,
		// Without calibration: the smallest delay from the end of a submission to
		// the moment when the host saw it, as an offset between the clocks.
		offset:     i64,
		offset_at:  i64,
		// Submitted buffers in the order of submission.
		pending:    [dynamic]^Trace_Slot,
	}

	Trace_Zone :: struct {
		location:   ^tracy.Source_Location,
		start, end: u32,
		dispatch:   bool,
	}

	Trace_Untimed :: struct {
		kernel, reason: string,
	}

	Trace_Result :: struct {
		ticks, available: u64,
	}

	Trace_Slot :: struct {
		buffer:      vulkan.CommandBuffer,
		lane:        int,
		pools:       [dynamic]vulkan.QueryPool,
		used:        u32,
		stride:      u32,
		// The first zone is the submission.
		zones:       [dynamic]Trace_Zone,
		untimed:     [dynamic]Trace_Untimed,
		dispatches:  u64,
		phase:       string,
		line:        u32,
		recorded:    bool,
		depth:       int,
		conditional: bool,
		// First kernel in the conditional block.
		first:       string,
		pending:     bool,
		// The connection at the submission. Zero: none.
		connection:  u64,
	}

	Trace_Location_Key :: struct {
		name, function: string,
		line:           u32,
	}

	// Tracy reads a source location by its address at any later time, so they live
	// until the process ends. The set is bounded by kernels, phases and layers.
	@(private = "file")
	locations: map[Trace_Location_Key]^tracy.Source_Location
	@(private = "file")
	locations_mutex: sync.Mutex
	// Tracy accepts an id only once in a process.
	@(private = "file")
	next_id: u32

	@(private = "file")
	trace_location :: proc(name, function: string, line: u32) -> ^tracy.Source_Location {
		key := Trace_Location_Key{name != "" ? name : "unnamed", function, line}
		sync.guard(&locations_mutex)
		if location, found := locations[key]; found {
			return location
		}
		context.allocator = runtime.heap_allocator()
		c_name, c_function := strings.clone_to_cstring(key.name), strings.clone_to_cstring(function)
		location := new_clone(tracy.Source_Location{c_name, c_function, "gpu", line, 0})
		locations[{string(c_name), string(c_function), line}] = location
		return location
	}

	@(private = "file")
	trace_slot :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) -> ^Trace_Slot {
		if ctx == nil {
			return nil
		}
		trace := &submission_owner(ctx).trace
		if trace.last == nil || trace.last.buffer != buffer {
			slot, found := trace.slots[buffer]
			if !found {
				return nil
			}
			trace.last = slot
		}
		return trace.last
	}

	@(private = "file")
	trace_recording :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) -> ^Trace_Slot {
		slot := trace_slot(ctx, buffer)
		return slot != nil && slot.recorded && !slot.pending ? slot : nil
	}

	@(private = "file")
	trace_write :: proc(ctx: ^Compute_Context, slot: ^Trace_Slot, stage: vulkan.PipelineStageFlag) -> u32 {
		index := slot.used
		pool := int(index / TRACE_POOL)
		if pool == len(slot.pools) {
			info := vulkan.QueryPoolCreateInfo{sType = .QUERY_POOL_CREATE_INFO, queryType = .TIMESTAMP, queryCount = TRACE_POOL}
			handle: vulkan.QueryPool
			if vulkan.CreateQueryPool(ctx.device, &info, nil, &handle) != .SUCCESS {
				return TRACE_NO_QUERY
			}
			vulkan.ResetQueryPool(ctx.device, handle, 0, TRACE_POOL)
			context.allocator = runtime.heap_allocator()
			append(&slot.pools, handle)
		}
		vulkan.CmdWriteTimestamp(slot.buffer, {stage}, slot.pools[pool], index % TRACE_POOL)
		slot.used += slot.stride
		return index
	}

	@(private = "file")
	trace_open :: proc(ctx: ^Compute_Context, slot: ^Trace_Slot, location: ^tracy.Source_Location, dispatch := false) {
		context.allocator = runtime.heap_allocator()
		append(&slot.zones, Trace_Zone{location, trace_write(ctx, slot, .TOP_OF_PIPE), TRACE_NO_QUERY, dispatch})
	}

	@(private = "file")
	trace_untimed :: proc(slot: ^Trace_Slot, kernel, reason: string) {
		item := Trace_Untimed{kernel, reason}
		for known in slot.untimed {
			if known == item {
				return
			}
		}
		context.allocator = runtime.heap_allocator()
		append(&slot.untimed, item)
	}

	@(private)
	trace_begin :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, queue: vulkan.Queue, phase: Submission_Phase, layer: Maybe(int)) {
		context.allocator = runtime.heap_allocator()
		trace := &submission_owner(ctx).trace
		slot := trace_slot(ctx, buffer)
		if slot != nil {
			trace_settle(ctx, slot)
			slot.recorded = false
		}
		lane := queue == ctx.queue ? 0 : 1
		bits := lane == 0 ? ctx.compute_timestamp_bits : ctx.transfer_timestamp_bits
		if submission_status(ctx) != .None || bits == 0 || !host_query_reset_enabled(ctx) {
			return
		}
		if slot == nil {
			recycled: bool
			slot, recycled = pop_safe(&trace.idle)
			if !recycled {
				slot = new(Trace_Slot)
			}
			slot.buffer = buffer
			trace.slots[buffer] = slot
			trace.last = slot
		}
		clear(&slot.zones)
		clear(&slot.untimed)
		slot.lane = lane
		slot.used = 0
		// See SUBMISSION_LAST_QUERY: results of a transfer queue are 32 bytes apart.
		slot.stride = lane == 0 ? 1 : SUBMISSION_LAST_QUERY
		slot.dispatches = 0
		slot.phase = submission_phase_label(phase)
		index, known := layer.?
		slot.line = known ? u32(index + 1) : 0
		slot.depth = 0
		slot.conditional = false
		slot.recorded = true
		name := slot.phase
		if sample, found := submission_owner(ctx).submission_log.slots[buffer]; found && sample.label != "" {
			name = sample.label
		}
		trace_open(ctx, slot, trace_location(name, slot.phase, slot.line))
	}

	@(private)
	trace_end :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
		if slot := trace_recording(ctx, buffer); slot != nil {
			slot.zones[0].end = trace_write(ctx, slot, .BOTTOM_OF_PIPE)
		}
	}

	@(private)
	trace_transfer_begin :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, name: string) {
		slot := trace_recording(ctx, buffer)
		if slot == nil {
			return
		}
		slot.depth += 1
		if slot.depth == 1 {
			trace_open(ctx, slot, trace_location(name, slot.phase, slot.line))
		} else {
			trace_untimed(slot, name, slot.conditional ? "in a conditional block" : "in another zone")
		}
	}

	@(private)
	trace_transfer_end :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
		trace_close(ctx, trace_recording(ctx, buffer), .TRANSFER)
	}

	@(private = "file")
	trace_close :: proc(ctx: ^Compute_Context, slot: ^Trace_Slot, stage: vulkan.PipelineStageFlag) {
		if slot == nil || slot.depth == 0 {
			return
		}
		slot.depth -= 1
		if slot.depth == 0 {
			slot.zones[len(slot.zones)-1].end = trace_write(ctx, slot, stage)
		}
	}

	@(private)
	trace_dispatch_begin :: proc(command: ^Command, indirect: bool) {
		slot := trace_recording(command.ctx, command.buffer)
		if slot == nil {
			return
		}
		name := command.profile_name
		slot.dispatches += 1
		slot.depth += 1
		switch {
		case slot.conditional || command.conditional_depth > 0:
			if slot.first == "" {
				slot.first = name
			}
			trace_untimed(slot, name, "in a conditional block")
		case slot.depth > 1:
			trace_untimed(slot, name, "in another zone")
		case indirect && command.skip_indirect_timestamps:
			trace_untimed(slot, name, "indirect dispatch, timestamps are off for an unknown reason (not tested)")
		case:
			trace_open(command.ctx, slot, trace_location(name, slot.phase, slot.line), dispatch = true)
		}
	}

	@(private)
	trace_dispatch_end :: proc(command: ^Command, indirect: bool) {
		slot := trace_recording(command.ctx, command.buffer)
		if slot == nil {
			return
		}
		if slot.depth == 1 && (command.conditional_depth > 0 || indirect && command.skip_indirect_timestamps) {
			slot.depth = 0
			return
		}
		trace_close(command.ctx, slot, .COMPUTE_SHADER)
	}

	@(private)
	trace_conditional_begin :: proc(command: ^Command) {
		slot := trace_recording(command.ctx, command.buffer)
		if slot == nil {
			return
		}
		slot.depth += 1
		slot.conditional = true
		slot.first = ""
		if slot.depth == 1 {
			trace_open(command.ctx, slot, nil)
		}
	}

	@(private)
	trace_conditional_end :: proc(command: ^Command) {
		slot := trace_recording(command.ctx, command.buffer)
		if slot == nil || !slot.conditional {
			return
		}
		slot.conditional = false
		if slot.depth == 1 {
			text: [256]u8
			name := slot.first == "" ? "conditional" : fmt.bprintf(text[:], "conditional %s", slot.first)
			slot.zones[len(slot.zones)-1].location = trace_location(name, slot.phase, slot.line)
		}
		trace_close(command.ctx, slot, .BOTTOM_OF_PIPE)
	}

	@(private)
	trace_submitted :: proc(ctx: ^Compute_Context, infos: []vulkan.SubmitInfo, zone: tracy.Zone) {
		context.allocator = runtime.heap_allocator()
		trace := &submission_owner(ctx).trace
		line: u32
		for info in infos {
			for buffer in info.pCommandBuffers[:info.commandBufferCount] {
				slot := trace_slot(ctx, buffer)
				if slot == nil || !slot.recorded || slot.pending {
					continue
				}
				slot.pending = true
				slot.connection = zone.active != 0 ? zone.connection_id : 0
				append(&trace.lanes[slot.lane].pending, slot)
				if slot.connection != 0 {
					trace.submissions += 1
					trace.dispatches += slot.dispatches
				}
				line = line != 0 ? line : slot.line
			}
		}
		if line != 0 {
			tracy.zone_value(zone, u64(line - 1))
		}
	}

	@(private)
	trace_retire :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
		if slot := trace_slot(ctx, buffer); slot != nil {
			trace_settle(ctx, slot)
		}
	}

	@(private)
	trace_release :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
		slot := trace_slot(ctx, buffer)
		if slot == nil {
			return
		}
		trace_settle(ctx, slot)
		if slot.pending {
			return
		}
		context.allocator = runtime.heap_allocator()
		trace := &submission_owner(ctx).trace
		slot.recorded = false
		trace.last = nil
		delete_key(&trace.slots, buffer)
		append(&trace.idle, slot)
	}

	@(private)
	trace_destroy :: proc(ctx: ^Compute_Context) {
		// A borrowed context is a copy that points to its owner.
		if ctx.submission_owner != nil {
			return
		}
		trace := &ctx.trace
		for &lane in trace.lanes {
			if count := len(lane.pending); count > 0 {
				trace_settle(ctx, lane.pending[count-1])
			}
			delete(lane.pending)
		}
		if trace.submissions > 0 {
			text: [256]u8
			tracy.message(fmt.bprintf(text[:], "gpu.trace: %d submissions, %d dispatches, %d with a zone, %d zones without times",
				trace.submissions, trace.dispatches, trace.timed, trace.incomplete))
		}
		for _, slot in trace.slots {
			append(&trace.idle, slot)
		}
		for slot in trace.idle {
			for pool in slot.pools {
				vulkan.DestroyQueryPool(ctx.device, pool, nil)
			}
			delete(slot.pools)
			delete(slot.zones)
			delete(slot.untimed)
			free(slot, runtime.heap_allocator())
		}
		delete(trace.idle)
		delete(trace.slots)
		delete(trace.results)
		delete(trace.told)
		trace^ = {}
	}

	// The submission of `slot` is complete. Thus the earlier submissions of its
	// queue are complete too, and they go first: Tracy wants the times in order.
	@(private = "file")
	trace_settle :: proc(ctx: ^Compute_Context, slot: ^Trace_Slot) {
		if !slot.pending || submission_status(ctx) != .None {
			return
		}
		zone := tracy.zone("gpu.trace")
		context.allocator = runtime.heap_allocator()
		lane := &submission_owner(ctx).trace.lanes[slot.lane]
		kept, count := 0, 0
		for other in lane.pending {
			count += 1
			if trace_collect(ctx, lane, other, other == slot, zone) {
				other.pending = false
			} else {
				lane.pending[kept] = other
				kept += 1
			}
			if other == slot {
				break
			}
		}
		remove_range(&lane.pending, kept, count)
	}

	// Emits the zones of a submission and resets its queries. It returns false and
	// changes nothing when a result is missing and the caller is not `sure` that
	// the submission is complete.
	@(private = "file")
	trace_collect :: proc(ctx: ^Compute_Context, lane: ^Trace_Lane, slot: ^Trace_Slot, sure: bool, zone: tracy.Zone) -> bool {
		trace := &submission_owner(ctx).trace
		live := zone.active != 0 && slot.connection == zone.connection_id
		if live || !sure {
			resize(&trace.results, int(slot.used))
			for &result in trace.results {
				result = {}
			}
			for pool, index in slot.pools {
				first := u32(index * TRACE_POOL)
				if first >= slot.used {
					break
				}
				count := min(slot.used - first, TRACE_POOL)
				vulkan.GetQueryPoolResults(
					ctx.device, pool, 0, count, int(count) * size_of(Trace_Result), &trace.results[first],
					size_of(Trace_Result), {._64, .WITH_AVAILABILITY},
				)
			}
			if !sure {
				for index := u32(0); index < slot.used; index += slot.stride {
					if trace.results[index].available == 0 {
						return false
					}
				}
			}
			if live {
				trace_emit(ctx, trace, lane, slot, zone.connection_id)
			}
		}
		for pool, index in slot.pools {
			first := u32(index * TRACE_POOL)
			if first >= slot.used {
				break
			}
			vulkan.ResetQueryPool(ctx.device, pool, 0, min(slot.used - first, TRACE_POOL))
		}
		return true
	}

	// The connection can still change between this call and the next event.
	@(private = "file")
	trace_connection_is :: proc(connection: u64) -> bool {
		return tracy.connected() && tracy.connection_id() == connection
	}

	// A group is balanced: each zone has its begin, its end and its two times, or
	// it is not in the trace. Tracy drops all events while there is no connection,
	// and a new connection must not get the end of a zone that it does not know.
	// Thus the group stops when the connection changes. The two query ids of a zone are
	// free again after its times, so a group needs only four.
	@(private = "file")
	trace_emit :: proc(ctx: ^Compute_Context, trace: ^Gpu_Trace, lane: ^Trace_Lane, slot: ^Trace_Slot, connection: u64) {
		bits := slot.lane == 0 ? ctx.compute_timestamp_bits : ctx.transfer_timestamp_bits
		times :: proc(trace: ^Gpu_Trace, lane: ^Trace_Lane, zone: Trace_Zone, bits: u32) -> (start, end: i64, ok: bool) {
			if zone.location == nil || zone.start == TRACE_NO_QUERY || zone.end == TRACE_NO_QUERY {
				return
			}
			first, last := trace.results[zone.start], trace.results[zone.end]
			length := tick_delta(first.ticks, last.ticks, bits)
			if first.available == 0 || last.available == 0 || first.ticks == 0 || last.ticks == 0 || length < 0 {
				return
			}
			start = i64(lane.ticks) + tick_delta(lane.ticks, first.ticks, bits)
			return start, start + length, true
		}

		parent := slot.zones[0]
		if parent.end != TRACE_NO_QUERY && trace.results[parent.end].available != 0 {
			trace_observe(ctx, lane, trace.results[parent.end].ticks, bits)
		}
		if !trace_connection_is(connection) || !trace_sync(ctx, trace, lane, bits, connection) {
			return
		}
		if trace.told_connection != connection {
			clear(&trace.told)
			trace.told_connection = connection
		}
		for item in slot.untimed {
			if item not_in trace.told {
				trace.told[item] = {}
				text: [256]u8
				tracy.message(fmt.bprintf(text[:], "untimed: %s %s", item.kernel, item.reason))
			}
		}

		begin :: proc(lane: ^Trace_Lane, zone: Trace_Zone, id: u16) {
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(zone.location)), query_id = id, ctx = lane.id})
		}
		end :: proc(lane: ^Trace_Lane, id: u16, start, end: i64) {
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = id + 1, ctx = lane.id})
			tracy.___tracy_emit_gpu_time_serial({gpu_time = start, query_id = id, ctx = lane.id})
			tracy.___tracy_emit_gpu_time_serial({gpu_time = end, query_id = id + 1, ctx = lane.id})
		}
		parent_start, parent_end, parent_ok := times(trace, lane, parent, bits)
		if !trace_connection_is(connection) {
			return
		}
		if parent_ok {
			begin(lane, parent, 0)
		} else {
			trace.incomplete += 1
		}
		for zone in slot.zones[1:] {
			if !trace_connection_is(connection) {
				return
			}
			start, stop, ok := times(trace, lane, zone, bits)
			if !ok {
				trace.incomplete += 1
				continue
			}
			begin(lane, zone, 2)
			end(lane, 2, start, stop)
			trace.timed += u64(zone.dispatch)
		}
		if parent_ok && trace_connection_is(connection) {
			end(lane, 0, parent_start, parent_end)
		}
	}

	// Without calibrated timestamps, the end of a submission is not later than the
	// moment when the host sees it. The smallest difference is the best estimate.
	// The limit on drift lets it follow the clocks.
	// Zones are late by that difference, most of all before the second alignment.
	@(private = "file")
	trace_observe :: proc(ctx: ^Compute_Context, lane: ^Trace_Lane, ticks: u64, bits: u32) {
		trace := &submission_owner(ctx).trace
		if trace.host_clock == .Unknown {
			trace.host_clock = trace_can_calibrate(ctx) ? .Calibrated : .Estimated
		}
		if trace.host_clock == .Calibrated || ticks == 0 {
			return
		}
		now := time.tick_now()._nsec
		first := lane.ticks == 0
		lane.ticks = first ? ticks : lane.ticks + u64(tick_delta(lane.ticks, ticks, bits))
		offset := now - i64(ticks_to_ns(ctx, lane.ticks))
		if !first {
			offset = min(offset, lane.offset + i64(f64(now - lane.offset_at) * TRACE_DRIFT))
		}
		lane.offset, lane.offset_at = offset, now
	}

	@(private = "file")
	trace_can_calibrate :: proc(ctx: ^Compute_Context) -> bool {
		list := vulkan.GetPhysicalDeviceCalibrateableTimeDomainsKHR
		if list == nil {
			list = vulkan.GetPhysicalDeviceCalibrateableTimeDomainsEXT
		}
		// time.tick_now reads CLOCK_MONOTONIC_RAW only on Linux.
		if ODIN_OS != .Linux || ctx.calibrated_timestamp == nil || list == nil {
			return false
		}
		domains: [16]vulkan.TimeDomainKHR
		count := u32(len(domains))
		if result := list(ctx.physical_device, &count, &domains[0]); result != .SUCCESS && result != .INCOMPLETE {
			return false
		}
		device, host: bool
		for domain in domains[:count] {
			device ||= domain == .DEVICE
			host ||= domain == .CLOCK_MONOTONIC_RAW
		}
		return device && host
	}

	// The two clocks at this moment.
	@(private = "file")
	trace_sample :: proc(ctx: ^Compute_Context, trace: ^Gpu_Trace, lane: ^Trace_Lane, bits: u32) -> (clock: Trace_Clock, ok: bool) {
		if trace.host_clock == .Calibrated {
			infos := [2]vulkan.CalibratedTimestampInfoKHR {
				{sType = .CALIBRATED_TIMESTAMP_INFO_KHR, timeDomain = .DEVICE},
				{sType = .CALIBRATED_TIMESTAMP_INFO_KHR, timeDomain = .CLOCK_MONOTONIC_RAW},
			}
			best := max(u64)
			for _ in 0 ..< 4 {
				stamps: [2]u64
				deviation: u64
				if ctx.calibrated_timestamp(ctx.device, 2, &infos[0], &stamps[0], &deviation) == .SUCCESS && deviation < best {
					best = deviation
					clock = {stamps[0], i64(stamps[1])}
				}
			}
			if best == max(u64) {
				return {}, false
			}
			if lane.ticks != 0 {
				clock.ticks = lane.ticks + u64(tick_delta(lane.ticks, clock.ticks, bits))
			}
			lane.ticks = clock.ticks
		} else {
			if lane.ticks == 0 {
				return {}, false
			}
			clock = {lane.ticks, i64(ticks_to_ns(ctx, lane.ticks)) + lane.offset}
		}
		// Tracy takes its own CPU time when it gets the event.
		now := time.tick_now()._nsec
		clock.ticks += u64(max(f64(now - clock.ns) / f64(ctx.timestamp_period_ns), 0))
		clock.ns = now
		return clock, true
	}

	// Makes the Tracy context of the lane, or aligns its clock again.
	@(private = "file")
	trace_sync :: proc(ctx: ^Compute_Context, trace: ^Gpu_Trace, lane: ^Trace_Lane, bits: u32, connection: u64) -> bool {
		switch lane.state {
		case .Off:
			return false
		case .New:
			clock := trace_sample(ctx, trace, lane, bits) or_return
			id := sync.atomic_add(&next_id, 1)
			if id >= 255 {
				lane.state = .Off
				tracy.message("untimed: all GPU work of a context, too many contexts")
				return false
			}
			lane.id = u8(id)
			lane.state = .Ready
			lane.origin, lane.anchor = clock, clock
			lane.connection = connection
			name: cstring = lane == &trace.lanes[0] ? "compute" : "transfer"
			// flags 1: calibrated. type 2: Vulkan.
			tracy.___tracy_emit_gpu_new_context_serial({
				gpu_time = i64(clock.ticks), period = ctx.timestamp_period_ns, ctx = lane.id, flags = 1, type = 2,
			})
			tracy.___tracy_emit_gpu_context_name_serial({ctx = lane.id, name = name, len = u16(len(name))})
		case .Ready:
			if lane.connection != connection {
				lane.connection = connection
				lane.anchor = lane.origin
			} else if time.tick_now()._nsec - lane.anchor.ns < TRACE_CALIBRATE_NS {
				return true
			}
			clock, ok := trace_sample(ctx, trace, lane, bits)
			if ok && clock.ticks > lane.anchor.ticks && clock.ns > lane.anchor.ns {
				tracy.___tracy_emit_gpu_calibration_serial({
					gpu_time = i64(clock.ticks), cpu_delta = clock.ns - lane.anchor.ns, ctx = lane.id,
				})
				lane.anchor = clock
			}
		}
		return true
	}
}
