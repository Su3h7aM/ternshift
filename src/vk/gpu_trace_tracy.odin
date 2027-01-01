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
	// Tracy accepts 32767 source locations in a trace. New shapes stop here.
	TRACE_LOCATIONS :: 30_000
	// The expert dispatches of a prefill have shapes that depend on the data. They
	// stop earlier, so that the decode after a long prompt keeps its shapes.
	TRACE_EXPERT_LOCATIONS :: 22_000

	Gpu_Trace :: struct {
		slots:   map[vulkan.CommandBuffer]^Trace_Slot,
		// The slot of the last lookup.
		last:    ^Trace_Slot,
		// Slots of freed buffers. They keep their pools.
		idle:    [dynamic]^Trace_Slot,
		// Compute queue, dedicated transfer queue.
		lanes:   [2]Trace_Lane,
		results: [dynamic]Trace_Result,
		group:   [dynamic]tracy.Gpu_Zone,
		// Messages about untimed work that the present capture has.
		told:    map[Trace_Untimed]struct {},
		told_connection: u64,
		host_clock: enum {Unknown, Calibrated, Estimated},
		// Submissions and dispatches while a capture is connected, timed dispatches
		// in the trace, and zones that a missing timestamp removed.
		submissions, dispatches, timed, incomplete: u64,
		pipeline_executable_info: bool,
	}

	// Why a lane or a buffer has no zones.
	Trace_Loss :: enum {
		No_Timestamps,
		No_Host_Query_Reset,
		No_Query_Pool,
		No_Clock,
		Too_Many_Contexts,
		Not_Recorded,
		Device_Lost,
		Wait_Failed,
	}

	// Trace_Lane is one queue and its Tracy context.
	Trace_Lane :: struct {
		state:      enum {New, Ready, Off},
		id:         u8,
		// `compute` or `transfer`. A later device context of the process adds its
		// number, for example `compute2`.
		name:       string,
		// The losses that the present capture knows.
		lost:       bit_set[Trace_Loss],
		// Number of submitted batches and buffers.
		batches:    u64,
		buffers:    u64,
		// The connection that the calibration is for. A new connection knows only
		// the creation of the context.
		connection: u64,
		origin:     Trace_Clock,
		anchor:     Trace_Clock,
		// A recent moment with full tick values, for trace_unwrap.
		known:      Trace_Clock,
		// Largest error between the clocks, and the value in the last message.
		deviation:  u64,
		told_deviation: Maybe(u64),
		// Without calibration: the smallest delay from the end of a submission to
		// the moment when the host saw it, as an offset between the clocks.
		offset:     i64,
		offset_at:  i64,
		// Submitted buffers in the order of submission.
		pending:    [dynamic]^Trace_Slot,
	}

	Trace_Zone :: struct {
		location:   ^Trace_Location,
		start, end: u32,
		dispatch:   bool,
		// Number of its conditional block in the recording. Zero: none.
		block:      u32,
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
		// The location of each zone in this recording or an earlier one. The same
		// dispatch at the same position needs no search.
		known:       [dynamic]^Trace_Location,
		untimed:     [dynamic]Trace_Untimed,
		untimed_count: u64,
		// The shape of the next dispatch.
		shape:       Trace_Shape,
		no_pool:     bool,
		dispatches:  u64,
		phase:       string,
		// Phase of the submission.
		submission_phase: string,
		// Layer + 1 of the buffer, and of the next zone.
		line:        u32,
		zone_line:   u32,
		recorded:    bool,
		depth:       int,
		conditional: bool,
		// The host address of the predicate of each conditional block. nil: none.
		predicates:  [dynamic]^u32,
		pending:     bool,
		// The connection at the submission. Zero: none.
		connection:  u64,
		// Number of the buffer and of its batch in the lane.
		number, batch: u64,
		// Host time immediately before the submission.
		submitted_ns: i64,
	}

	Trace_Shape :: struct {
		// Zero: not known.
		groups:            [3]u32,
		rows, cols, batch: u32,
		bytes:             u64,
		ctx:  u32,
		// The shape did not fit in TRACE_LOCATIONS.
		lost: bool,
	}

	Trace_Location_Key :: struct {
		name, function: string,
		line:           u32,
		shape:          Trace_Shape,
		skipped:        bool,
	}

	Trace_Location :: struct {
		using source: tracy.Source_Location,
		key:          Trace_Location_Key,
		// The location of the same dispatch in a skipped block. nil: not made.
		skipped:      ^Trace_Location,
	}

	// Tracy reads a source location by its address at any later time, so they live
	// until the process ends. TRACE_LOCATIONS bounds the set.
	@(private = "file")
	locations: map[Trace_Location_Key]^Trace_Location
	@(private = "file")
	locations_mutex: sync.Mutex
	// Tracy accepts an id only once in a process.
	@(private = "file")
	next_id: u32
	// Device contexts with a submission in a capture.
	@(private = "file")
	owners: u32

	// The location of the next zone in the recording.
	@(private = "file")
	trace_location :: proc(slot: ^Trace_Slot, name: string, shape: Trace_Shape = {}) -> ^Trace_Location {
		index := len(slot.zones)
		key := Trace_Location_Key{name != "" ? name : "unnamed", slot.phase, slot.zone_line, shape, false}
		if index < len(slot.known) && slot.known[index] != nil && slot.known[index].key == key {
			return slot.known[index]
		}
		location := trace_intern(key)
		if index >= len(slot.known) {
			context.allocator = runtime.heap_allocator()
			resize(&slot.known, index + 1)
		}
		slot.known[index] = location
		return location
	}

	@(private = "file")
	trace_intern :: proc(key: Trace_Location_Key) -> ^Trace_Location {
		key := key
		sync.guard(&locations_mutex)
		if location, found := locations[key]; found {
			return location
		}
		limit := key.function == "prefill-experts" ? TRACE_EXPERT_LOCATIONS : TRACE_LOCATIONS
		if key.function == "prefill-experts" && !tracy.recording() {
			limit = 0
		}
		if len(locations) >= limit && key.shape != {} {
			key.shape = {lost = true}
			if location, found := locations[key]; found {
				return location
			}
		}
		text: [160]u8
		file := strings.builder_from_bytes(text[:])
		fmt.sbprint(&file, key.skipped ? "gpu skipped" : "gpu")
		shape := key.shape
		if shape.lost {
			fmt.sbprint(&file, " shape=lost")
		}
		if shape.groups != {} {
			fmt.sbprintf(&file, " groups=%dx%dx%d", shape.groups.x, shape.groups.y, shape.groups.z)
		}
		if shape.rows != 0 {
			fmt.sbprintf(&file, " rows=%d", shape.rows)
		}
		if shape.cols != 0 {
			fmt.sbprintf(&file, " cols=%d", shape.cols)
		}
		if shape.batch != 0 {
			fmt.sbprintf(&file, " batch=%d", shape.batch)
		}
		if shape.bytes != 0 {
			fmt.sbprintf(&file, " bytes=%d", shape.bytes)
		}
		if shape.ctx != 0 {
			fmt.sbprintf(&file, " ctx=%d", shape.ctx)
		}
		context.allocator = runtime.heap_allocator()
		name, function := strings.clone_to_cstring(key.name), strings.clone_to_cstring(key.function)
		key.name, key.function = string(name), string(function)
		location := new_clone(Trace_Location{{name, function, strings.clone_to_cstring(strings.to_string(file)), key.line, 0}, key, nil})
		locations[key] = location
		return location
	}

	// Makes a device loss known to the engine, which then submits nothing more.
	@(private = "file")
	trace_check :: proc(ctx: ^Compute_Context, result: vulkan.Result) {
		if result == .ERROR_DEVICE_LOST {
			submission_error(ctx, result)
		}
	}

	// A new capture knows no names and no messages.
	@(private = "file")
	trace_connect :: proc(trace: ^Gpu_Trace, connection: u64) {
		if trace.told_connection == connection {
			return
		}
		trace.told_connection = connection
		clear(&trace.told)
		for &lane in trace.lanes {
			lane.lost = {}
			lane.told_deviation = nil
		}
		if trace.lanes[0].name == "" {
			context.allocator = runtime.heap_allocator()
			number := sync.atomic_add(&owners, 1) + 1
			for &lane, index in trace.lanes {
				name := index == 0 ? "compute" : "transfer"
				lane.name = number == 1 ? strings.clone(name) : fmt.aprintf("%s%d", name, number)
			}
		}
	}

	@(private = "file")
	pipeline_stat_key :: proc(name: string, buffer: []u8) -> string {
		length := 0
		index := 0
		for index < len(name) {
			for index < len(name) && !pipeline_stat_alnum(name[index]) {
				index += 1
			}
			if index >= len(name) {
				break
			}
			word: [64]u8
			word_length := 0
			for index < len(name) && pipeline_stat_alnum(name[index]) {
				c := name[index]
				if c >= 'A' && c <= 'Z' {
					c += 'a' - 'A'
				}
				if word_length < len(word) {
					word[word_length] = c
					word_length += 1
				}
				index += 1
			}
			value := word[:word_length]
			if string(value) == "size" {
				copy(word[:], "bytes")
				value = word[:len("bytes")]
			}
			if length > 0 && length < len(buffer) {
				buffer[length] = '_'
				length += 1
			}
			room := len(buffer) - length
			if len(value) > room {
				value = value[:max(room, 0)]
			}
			copy(buffer[length:], value)
			length += len(value)
		}
		return string(buffer[:length])
	}

	@(private = "file")
	pipeline_stat_alnum :: proc(c: u8) -> bool {
		return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
	}

	@(private)
	trace_pipeline :: proc(ctx: ^Compute_Context, pipeline: vulkan.Pipeline, name: string) {
		if !ctx.trace.pipeline_executable_info || !tracy.connected() ||
		   vulkan.GetPipelineExecutablePropertiesKHR == nil || vulkan.GetPipelineExecutableStatisticsKHR == nil {
			return
		}
		pipeline_info := vulkan.PipelineInfoKHR {
			sType    = .PIPELINE_INFO_KHR,
			pipeline = pipeline,
		}
		count: u32
		if vulkan.GetPipelineExecutablePropertiesKHR(ctx.device, &pipeline_info, &count, nil) != .SUCCESS || count == 0 {
			return
		}
		allocator := runtime.heap_allocator()
		properties := make([]vulkan.PipelineExecutablePropertiesKHR, int(count), allocator)
		defer delete(properties, allocator)
		for &property in properties {
			property.sType = .PIPELINE_EXECUTABLE_PROPERTIES_KHR
		}
		if vulkan.GetPipelineExecutablePropertiesKHR(ctx.device, &pipeline_info, &count, raw_data(properties)) != .SUCCESS {
			return
		}
		text: [4096]u8
		builder := strings.builder_from_bytes(text[:])
		fmt.sbprintf(&builder, "gpu.pipeline name=%s", name != "" ? name : "unnamed")
		for index in 0 ..< int(count) {
			executable := vulkan.PipelineExecutableInfoKHR {
				sType           = .PIPELINE_EXECUTABLE_INFO_KHR,
				pipeline        = pipeline,
				executableIndex = u32(index),
			}
			stat_count: u32
			if vulkan.GetPipelineExecutableStatisticsKHR(ctx.device, &executable, &stat_count, nil) != .SUCCESS || stat_count == 0 {
				continue
			}
			stats := make([]vulkan.PipelineExecutableStatisticKHR, int(stat_count), allocator)
			for &stat in stats {
				stat.sType = .PIPELINE_EXECUTABLE_STATISTIC_KHR
			}
			if vulkan.GetPipelineExecutableStatisticsKHR(ctx.device, &executable, &stat_count, raw_data(stats)) == .SUCCESS {
				for &stat in stats[:int(stat_count)] {
					key_buffer: [128]u8
					key := pipeline_stat_key(fixed_string(stat.name[:]), key_buffer[:])
					if key == "" {
						continue
					}
					switch stat.format {
					case .BOOL32:
						fmt.sbprintf(&builder, " %s=%d", key, int(stat.value.b32 != false))
					case .INT64:
						fmt.sbprintf(&builder, " %s=%d", key, stat.value.i64)
					case .UINT64:
						fmt.sbprintf(&builder, " %s=%d", key, stat.value.u64)
					case .FLOAT64:
						fmt.sbprintf(&builder, " %s=%.6g", key, stat.value.f64)
					}
				}
			}
			delete(stats, allocator)
		}
		tracy.message(strings.to_string(builder))
	}

	// One message for each reason, lane and capture.
	@(private = "file")
	trace_lost :: proc(trace: ^Gpu_Trace, lane: ^Trace_Lane, loss: Trace_Loss) {
		if !tracy.connected() {
			return
		}
		trace_connect(trace, tracy.connection_id())
		if loss in lane.lost {
			return
		}
		lane.lost += {loss}
		@(static, rodata) reasons := [Trace_Loss]string {
			.No_Timestamps       = "no_timestamps",
			.No_Host_Query_Reset = "no_host_query_reset",
			.No_Query_Pool       = "no_query_pool",
			.No_Clock            = "no_clock",
			.Too_Many_Contexts   = "too_many_contexts",
			.Not_Recorded        = "not_recorded",
			.Device_Lost         = "device_lost",
			.Wait_Failed         = "wait_failed",
		}
		text: [128]u8
		tracy.message(fmt.bprintf(text[:], "gpu.lost lane=%s reason=%s", lane.name, reasons[loss]))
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
		if submission_status(ctx) != .None {
			return TRACE_NO_QUERY
		}
		index := slot.used
		pool := int(index / TRACE_POOL)
		if pool == len(slot.pools) {
			info := vulkan.QueryPoolCreateInfo{sType = .QUERY_POOL_CREATE_INFO, queryType = .TIMESTAMP, queryCount = TRACE_POOL}
			handle: vulkan.QueryPool
			if result := vulkan.CreateQueryPool(ctx.device, &info, nil, &handle); result != .SUCCESS {
				trace_check(ctx, result)
				slot.no_pool = true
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
	trace_open :: proc(ctx: ^Compute_Context, slot: ^Trace_Slot, location: ^Trace_Location, dispatch := false) {
		context.allocator = runtime.heap_allocator()
		append(&slot.zones, Trace_Zone{
			location, trace_write(ctx, slot, .TOP_OF_PIPE), TRACE_NO_QUERY, dispatch, slot.conditional ? u32(len(slot.predicates)) : 0,
		})
	}

	@(private = "file")
	trace_untimed :: proc(slot: ^Trace_Slot, kernel, reason: string) {
		slot.untimed_count += 1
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
		slot.untimed_count = 0
		slot.shape = {}
		slot.no_pool = false
		slot.lane = lane
		slot.used = 0
		// See SUBMISSION_LAST_QUERY: results of a transfer queue are 32 bytes apart.
		slot.stride = lane == 0 ? 1 : SUBMISSION_LAST_QUERY
		slot.dispatches = 0
		slot.phase = submission_phase_label(phase)
		slot.submission_phase = slot.phase
		index, known := layer.?
		slot.line = known ? u32(index + 1) : 0
		slot.zone_line = slot.line
		slot.depth = 0
		slot.conditional = false
		clear(&slot.predicates)
		slot.recorded = true
		name := slot.phase
		// submission_sample_begin comes immediately before this call.
		if label := submission_owner(ctx).submission_log.label; label != "" {
			name = label
		}
		trace_open(ctx, slot, trace_location(slot, name))
	}

	@(private)
	trace_end :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
		if slot := trace_recording(ctx, buffer); slot != nil {
			slot.zones[0].end = trace_write(ctx, slot, .BOTTOM_OF_PIPE)
		}
	}

	@(private)
	trace_transfer_begin :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, name: string, bytes: u64) {
		slot := trace_recording(ctx, buffer)
		if slot == nil {
			return
		}
		slot.depth += 1
		if slot.depth == 1 {
			trace_open(ctx, slot, trace_location(slot, name, {bytes = bytes}))
		} else {
			trace_untimed(slot, name, "in another zone")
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
	trace_layer :: proc(command: ^Command, layer: Maybe(int)) {
		if slot := trace_recording(command.ctx, command.buffer); slot != nil {
			index, known := layer.?
			slot.zone_line = known ? u32(index + 1) : 0
		}
	}

	@(private)
	trace_phase :: proc(command: ^Command, name: string) {
		if slot := trace_recording(command.ctx, command.buffer); slot != nil {
			slot.phase = name != "" ? name : slot.submission_phase
		}
	}

	@(private)
	trace_phase_name :: proc(command: ^Command) -> string {
		slot := trace_recording(command.ctx, command.buffer)
		return slot != nil && slot.phase != slot.submission_phase ? slot.phase : ""
	}

	@(private)
	trace_dispatches :: proc(command: ^Command) -> u32 {
		slot := trace_recording(command.ctx, command.buffer)
		return slot != nil ? u32(slot.dispatches) : 0
	}

	@(private)
	trace_describe :: proc(command: ^Command, rows, cols, batch: u32, bytes: u64, ctx: u32) {
		if slot := trace_recording(command.ctx, command.buffer); slot != nil {
			shape := &slot.shape
			shape.rows = shape.rows != 0 ? shape.rows : rows
			shape.cols = shape.cols != 0 ? shape.cols : cols
			shape.batch = shape.batch != 0 ? shape.batch : batch
			shape.bytes = shape.bytes != 0 ? shape.bytes : bytes
			shape.ctx = shape.ctx != 0 ? shape.ctx : ctx
		}
	}

	@(private)
	trace_dispatch_begin :: proc(command: ^Command, groups: [3]u32) {
		slot := trace_recording(command.ctx, command.buffer)
		if slot == nil {
			return
		}
		if tracy.submissions_only() {
			slot.shape = {}
			slot.dispatches += 1
			return
		}
		name := command.profile_name
		shape := slot.shape
		// A dispatch with `ctx` runs at each position: its grid would make a source
		// location for each step of the position.
		shape.groups = shape.ctx != 0 ? {} : groups
		slot.shape = {}
		slot.dispatches += 1
		slot.depth += 1
		if slot.depth == 1 {
			trace_open(command.ctx, slot, trace_location(slot, name, shape), dispatch = true)
		} else {
			trace_untimed(slot, name, "in another zone")
		}
	}

	@(private)
	trace_dispatch_end :: proc(command: ^Command) {
		trace_close(command.ctx, trace_recording(command.ctx, command.buffer), .COMPUTE_SHADER)
	}

	@(private)
	trace_conditional_begin :: proc(command: ^Command, predicate: ^Buffer, offset: u64) {
		if slot := trace_recording(command.ctx, command.buffer); slot != nil {
			slot.conditional = true
			context.allocator = runtime.heap_allocator()
			append(&slot.predicates, predicate.mapped != nil ? cast(^u32)(uintptr(predicate.mapped) + uintptr(offset)) : nil)
		}
	}

	@(private)
	trace_conditional_end :: proc(command: ^Command) {
		if slot := trace_recording(command.ctx, command.buffer); slot != nil {
			slot.conditional = false
		}
	}

	@(private)
	trace_prepare :: proc(ctx: ^Compute_Context, infos: []vulkan.SubmitInfo) {
		for info in infos {
			for buffer in info.pCommandBuffers[:info.commandBufferCount] {
				if slot := trace_slot(ctx, buffer); slot != nil {
					trace_settle(ctx, slot)
					if !slot.pending {
						slot.submitted_ns = time.tick_now()._nsec
					}
				}
			}
		}
	}

	@(private)
	trace_submitted :: proc(ctx: ^Compute_Context, queue: vulkan.Queue, infos: []vulkan.SubmitInfo, zone: tracy.Zone) {
		context.allocator = runtime.heap_allocator()
		trace := &submission_owner(ctx).trace
		index := queue == ctx.queue ? 0 : 1
		lane := &trace.lanes[index]
		live := zone.active != 0
		if live {
			trace_connect(trace, zone.connection_id)
		}
		line: u32
		for info in infos {
			lane.batches += 1
			if live {
				text: [128]u8
				tracy.message(fmt.bprintf(text[:], "gpu.batch lane=%s batch=%d buffers=%d first=%d",
					lane.name, lane.batches, info.commandBufferCount, lane.buffers + 1))
			}
			for buffer in info.pCommandBuffers[:info.commandBufferCount] {
				lane.buffers += 1
				slot := trace_slot(ctx, buffer)
				if slot == nil || !slot.recorded || slot.pending || slot.lane != index {
					if live {
						bits := index == 0 ? ctx.compute_timestamp_bits : ctx.transfer_timestamp_bits
						trace_lost(trace, lane, bits == 0 ? .No_Timestamps : !host_query_reset_enabled(ctx) ? .No_Host_Query_Reset : .Not_Recorded)
					}
					continue
				}
				slot.pending = true
				slot.connection = live ? zone.connection_id : 0
				slot.number, slot.batch = lane.buffers, lane.batches
				append(&lane.pending, slot)
				if live {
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
			trace_settle(ctx, slot, retired = true)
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
			for count := len(lane.pending); count > 0; count = len(lane.pending) {
				trace_settle(ctx, lane.pending[0])
				if len(lane.pending) == count {
					break
				}
			}
			delete(lane.pending)
			delete(lane.name, runtime.heap_allocator())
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
			delete(slot.known)
			delete(slot.predicates)
			free(slot, runtime.heap_allocator())
		}
		delete(trace.idle)
		delete(trace.slots)
		delete(trace.results)
		delete(trace.group)
		delete(trace.told)
		trace^ = {}
	}

	// The submission of `slot` is complete. Thus the earlier submissions of its
	// queue are complete too, and they go first: Tracy wants the times in order.
	// `retired`: the engine waited for `slot` now, thus its predicates are in memory
	// and have the values that the queue read. At a later time neither is sure.
	@(private = "file")
	trace_settle :: proc(ctx: ^Compute_Context, slot: ^Trace_Slot, retired := false) {
		if !slot.pending {
			return
		}
		trace := &submission_owner(ctx).trace
		lane := &trace.lanes[slot.lane]
		// The buffers stay pending: the device cannot give their times.
		defer if status := submission_status(ctx); status != .None {
			trace_lost(trace, lane, status == .Device_Lost ? .Device_Lost : .Wait_Failed)
		}
		if submission_status(ctx) != .None {
			return
		}
		tracy.zone("gpu.trace")
		context.allocator = runtime.heap_allocator()
		kept, count := 0, 0
		for other in lane.pending {
			if submission_status(ctx) != .None {
				break
			}
			count += 1
			if trace_collect(ctx, lane, other, other == slot, retired) {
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
	// changes nothing when the device is lost, or when a result is missing and the
	// caller is not `sure` that the submission is complete.
	@(private = "file")
	trace_collect :: proc(ctx: ^Compute_Context, lane: ^Trace_Lane, slot: ^Trace_Slot, sure, retired: bool) -> bool {
		trace := &submission_owner(ctx).trace
		// The window of the submission can be closed now.
		live := slot.connection != 0 && tracy.connected() && slot.connection == tracy.connection_id()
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
				result := vulkan.GetQueryPoolResults(
					ctx.device, pool, 0, count, int(count) * size_of(Trace_Result), &trace.results[first],
					size_of(Trace_Result), {._64, .WITH_AVAILABILITY},
				)
				trace_check(ctx, result)
				if submission_status(ctx) != .None {
					return false
				}
				// NOT_READY also gives the results that are available.
				if result != .SUCCESS && result != .NOT_READY {
					for &item in trace.results[first:][:count] {
						item = {}
					}
				}
			}
			if !sure {
				for index := u32(0); index < slot.used; index += slot.stride {
					if trace.results[index].available == 0 {
						return false
					}
				}
			}
			if live {
				trace_emit(ctx, trace, lane, slot, slot.connection, retired)
				if submission_status(ctx) != .None {
					return false
				}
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

	@(private = "file")
	trace_times :: proc(trace: ^Gpu_Trace, zone: Trace_Zone, bits: u32) -> (start: u64, length: i64, ok: bool) {
		if zone.location == nil || zone.start == TRACE_NO_QUERY || zone.end == TRACE_NO_QUERY {
			return
		}
		first, last := trace.results[zone.start], trace.results[zone.end]
		length = tick_delta(first.ticks, last.ticks, bits)
		ok = first.available != 0 && last.available != 0 && first.ticks != 0 && last.ticks != 0 && length >= 0
		return first.ticks, length, ok
	}

	// Tracy drops all events while there is no connection, and a new connection must
	// not get a part of a group. Thus the record of the buffer and all its zones go
	// in one call, which examines the connection. A zone without two valid times is
	// not in the trace, and without the times of the submission no zone is.
	@(private = "file")
	trace_emit :: proc(ctx: ^Compute_Context, trace: ^Gpu_Trace, lane: ^Trace_Lane, slot: ^Trace_Slot, connection: u64, retired: bool) {
		bits := slot.lane == 0 ? ctx.compute_timestamp_bits : ctx.transfer_timestamp_bits
		trace_connect(trace, connection)
		parent := slot.zones[0]
		parent_raw, parent_length, ok := trace_times(trace, parent, bits)
		if ok {
			trace_observe(ctx, trace, lane, slot.submitted_ns, trace.results[parent.end].ticks, parent_length, bits)
		}
		if slot.no_pool {
			trace_lost(trace, lane, .No_Query_Pool)
		}
		ok = trace_sync(ctx, trace, lane, bits, connection) && ok
		if submission_status(ctx) != .None {
			return
		}
		for item in slot.untimed {
			if item not_in trace.told {
				trace.told[item] = {}
				text: [256]u8
				tracy.message(fmt.bprintf(text[:], "untimed: %s %s", item.kernel, item.reason))
			}
		}

		clear(&trace.group)
		timed: u64
		if ok {
			start := trace_unwrap(lane.known, slot.submitted_ns, parent_raw, bits, f64(ctx.timestamp_period_ns))
			append(&trace.group, tracy.Gpu_Zone{parent.location, start, start + parent_length})
			for zone in slot.zones[1:] {
				raw, length, valid := trace_times(trace, zone, bits)
				if valid {
					location := zone.location
					// The queue writes the timestamps also when the predicate is zero, and
					// it does not skip a copy or a fill.
					predicate := retired && zone.dispatch && zone.block != 0 ? slot.predicates[zone.block-1] : nil
					if predicate != nil && sync.atomic_load(predicate) == 0 {
						if location.skipped == nil {
							key := location.key
							key.skipped = true
							location.skipped = trace_intern(key)
						}
						location = location.skipped
					}
					first := start + tick_delta(parent_raw, raw, bits)
					append(&trace.group, tracy.Gpu_Zone{location, first, first + length})
					timed += u64(zone.dispatch)
				}
			}
		}
		sent := max(len(trace.group) - 1, 0)
		missing := len(slot.zones) - 1 - sent
		text: [192]u8
		group := tracy.Gpu_Group {
			connection = connection,
			text = fmt.bprintf(text[:], "gpu.buffer lane=%s seq=%d batch=%d parent=%d zones=%d untimed=%d missing=%d",
				lane.name, slot.number, slot.batch, int(ok), sent, slot.untimed_count, missing),
			zones = trace.group[:],
			ctx = lane.id,
		}
		if tracy.ternshift_tracy_gpu_group(&group) != 0 {
			trace.timed += timed
			trace.incomplete += u64(missing) + u64(!ok)
		}
	}

	// Without calibrated timestamps, the end of a submission is not later than the
	// moment when the host sees it. The smallest difference is the best estimate.
	// The limit on drift lets it follow the clocks.
	// Zones are late by that difference, most of all before the second alignment.
	// The start is not before the submission, which gives the largest error.
	@(private = "file")
	trace_observe :: proc(ctx: ^Compute_Context, trace: ^Gpu_Trace, lane: ^Trace_Lane, submitted_ns: i64, raw: u64, length: i64, bits: u32) {
		if trace.host_clock == .Unknown {
			trace.host_clock = trace_can_calibrate(ctx) ? .Calibrated : .Estimated
		}
		if trace.host_clock == .Calibrated {
			return
		}
		now := time.tick_now()._nsec
		period := f64(ctx.timestamp_period_ns)
		first := lane.known.ns == 0
		lane.known = {trace_unwrap(lane.known, submitted_ns, raw, bits, period), submitted_ns}
		offset := now - i64(f64(lane.known.ticks) * period)
		deviation := u64(max(now - submitted_ns - i64(f64(length) * period), 0))
		if !first {
			drift := i64(f64(now - lane.offset_at) * TRACE_DRIFT)
			if limit := lane.offset + drift; offset > limit {
				offset, deviation = limit, lane.deviation + u64(drift)
			}
		}
		lane.offset, lane.offset_at, lane.deviation = offset, now, deviation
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
		period := f64(ctx.timestamp_period_ns)
		if trace.host_clock == .Calibrated {
			infos := [2]vulkan.CalibratedTimestampInfoKHR {
				{sType = .CALIBRATED_TIMESTAMP_INFO_KHR, timeDomain = .DEVICE},
				{sType = .CALIBRATED_TIMESTAMP_INFO_KHR, timeDomain = .CLOCK_MONOTONIC_RAW},
			}
			best := max(u64)
			raw: u64
			for _ in 0 ..< 4 {
				stamps: [2]u64
				deviation: u64
				result := ctx.calibrated_timestamp(ctx.device, 2, &infos[0], &stamps[0], &deviation)
				trace_check(ctx, result)
				if result == .ERROR_DEVICE_LOST {
					return {}, false
				}
				if result == .SUCCESS && deviation < best {
					best, raw = deviation, stamps[0]
					clock.ns = i64(stamps[1])
				}
			}
			if best == max(u64) {
				return {}, false
			}
			clock.ticks = trace_unwrap(lane.known, clock.ns, raw, bits, period)
			lane.known, lane.deviation = clock, best
		} else {
			if lane.known.ns == 0 {
				return {}, false
			}
			clock = {lane.known.ticks, i64(f64(lane.known.ticks) * period) + lane.offset}
		}
		// Tracy takes its own CPU time when it gets the event.
		now := time.tick_now()._nsec
		clock.ticks += i64(f64(now - clock.ns) / period)
		clock.ns = now
		return clock, true
	}

	// Tells the quality of the clock at the start of a capture, and when it becomes
	// more than two times worse.
	@(private = "file")
	trace_tell_clock :: proc(trace: ^Gpu_Trace, lane: ^Trace_Lane) {
		if told, known := lane.told_deviation.?; known && lane.deviation <= 2 * told {
			return
		}
		lane.told_deviation = lane.deviation
		text: [128]u8
		tracy.message(fmt.bprintf(text[:], "gpu.clock lane=%s mode=%s deviation_ns=%d",
			lane.name, trace.host_clock == .Calibrated ? "calibrated" : "estimated", lane.deviation))
	}

	// Makes the Tracy context of the lane, or aligns its clock again. False: the
	// lane has no context.
	@(private = "file")
	trace_sync :: proc(ctx: ^Compute_Context, trace: ^Gpu_Trace, lane: ^Trace_Lane, bits: u32, connection: u64) -> bool {
		switch lane.state {
		case .Off:
			trace_lost(trace, lane, .Too_Many_Contexts)
			return false
		case .New:
			if trace.host_clock == .Unknown {
				return false
			}
			clock, ok := trace_sample(ctx, trace, lane, bits)
			if !ok {
				if submission_status(ctx) == .None {
					trace_lost(trace, lane, .No_Clock)
				}
				return false
			}
			id := sync.atomic_add(&next_id, 1)
			if id >= 255 {
				lane.state = .Off
				trace_lost(trace, lane, .Too_Many_Contexts)
				return false
			}
			lane.id = u8(id)
			lane.state = .Ready
			lane.origin, lane.anchor = clock, clock
			lane.connection = connection
			// flags 1: calibrated. type 2: Vulkan.
			tracy.___tracy_emit_gpu_new_context_serial({
				gpu_time = clock.ticks, period = ctx.timestamp_period_ns, ctx = lane.id, flags = 1, type = 2,
			})
			tracy.___tracy_emit_gpu_context_name_serial({ctx = lane.id, name = cstring(raw_data(lane.name)), len = u16(len(lane.name))})
		case .Ready:
			if lane.connection != connection {
				lane.connection = connection
				lane.anchor = lane.origin
			} else if time.tick_now()._nsec - lane.anchor.ns < TRACE_CALIBRATE_NS {
				return true
			}
			clock, ok := trace_sample(ctx, trace, lane, bits)
			if ok && clock.ticks > lane.anchor.ticks && clock.ns > lane.anchor.ns {
				group := tracy.Gpu_Group {
					connection = connection, ctx = lane.id, calibrate = true,
					gpu_time = clock.ticks, cpu_delta = clock.ns - lane.anchor.ns,
				}
				tracy.ternshift_tracy_gpu_group(&group)
				lane.anchor = clock
			}
		}
		trace_tell_clock(trace, lane)
		return true
	}
}
