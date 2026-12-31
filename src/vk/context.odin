package vk

import "core:dynlib"
import "core:fmt"
import "core:os"
import "core:strings"
import "core:time"
import "vendor:vulkan"
import tracy "../tracy"

// Highest number of physical devices considered at init; a machine with more
// than this (8) only needs the first GPU anyway.
MAX_PHYSICAL_DEVICES :: 8

// Queue families per physical device examined at init.
MAX_QUEUE_FAMILIES :: 64

// Descriptor sets the shared pool can hand out at once.
DESCRIPTOR_POOL_MAX_SETS :: 256

// Storage-buffer descriptors the shared pool can hold at once.
DESCRIPTOR_POOL_STORAGE_BUFFERS :: 1024

// Uniform-buffer descriptors the shared pool can hold at once.
DESCRIPTOR_POOL_UNIFORM_BUFFERS :: 128

SUBMIT_TIMEOUT_NS :: u64(1_000_000_000)

// Capabilities the scheduler needs to know about, gathered once at init.
Device_Caps :: struct {
	name:                              [vulkan.MAX_PHYSICAL_DEVICE_NAME_SIZE]u8,
	api_version:                       u32,
	effective_api_version:             u32,
	driver_version:                    u32,
	vendor_id:                         u32,
	device_id:                         u32,
	device_type:                       vulkan.PhysicalDeviceType,
	subgroup_size:                     u32,
	subgroup_supported_stages:         vulkan.ShaderStageFlags,
	subgroup_supported_operations:     vulkan.SubgroupFeatureFlags,
	subgroup_size_control:             bool,
	compute_full_subgroups:            bool,
	min_subgroup_size:                 u32,
	max_subgroup_size:                 u32,
	max_compute_workgroup_subgroups:   u32,
	required_subgroup_size_stages:     vulkan.ShaderStageFlags,
	subgroup_broadcast_dynamic_id:     bool,
	timeline_semaphore:                bool,
	host_query_reset:                  bool,
	// Buffers may be partly backed, and the compute queue can change the backing.
	sparse_buffers:                    bool,
	max_compute_workgroup_invocations: u32,
	max_compute_workgroup_size:        [3]u32,
	max_compute_workgroup_count:       [3]u32,
	max_compute_shared_memory_size:    u32,
	max_per_stage_storage_buffers:     u32,
	max_descriptor_set_storage_buffers: u32,
	max_storage_buffer_range:          u32,
	min_storage_buffer_offset_alignment: u64,
	timestamp_supported:               bool,
	timestamp_valid_bits:              u32,
	timestamp_period_ns:               f32,
	shader_float16:                    bool,
	shader_int8:                       bool,
	storage_buffer_16bit_access:       bool,
	scalar_block_layout:               bool,
	variable_pointers:                 bool,
	variable_pointers_storage_buffer:  bool,
	cooperative_matrix_compute:        bool,
	cooperative_matrix_shape_count:    u32,
	shader_integer_dot_product:        bool,
	shader_zero_initialize_workgroup_memory: bool,
	maintenance4:                      bool,
	shader_subgroup_rotate:            bool,
	shader_subgroup_rotate_clustered:  bool,
	shader_float_controls2:            bool,
	shader_expect_assume:              bool,
	shader_signed_zero_inf_nan_preserve_float32: bool,
	maintenance5:                      bool,
	maintenance6:                      bool,
	push_descriptor:                   bool,
	max_push_descriptors:              u32,
	max_push_constants_size:           u32,
	global_priority_query:             bool,
	memory_properties:                 vulkan.PhysicalDeviceMemoryProperties,
	device_local_host_visible_bytes:   u64,
	// VK_KHR_shader_integer_dot_product / Vulkan 1.3 properties. These report
	// hardware acceleration only; the instructions remain available without it.
	integer_dot_product_4x8_signed_accelerated:          bool,
	integer_dot_product_4x8_mixed_signedness_accelerated: bool,
	integer_dot_product_8bit_signed_accelerated:         bool,
	integer_dot_product_16bit_signed_accelerated:        bool,
	memory_budget_supported:                             bool,
	// VK_EXT_conditional_rendering with the conditionalRendering feature:
	// dispatches can be predicated on a GPU-written word.
	conditional_rendering:                               bool,
}

// One GPU heap as reported by VK_EXT_memory_budget.
Heap_Budget :: struct {
	size_bytes:   u64,
	budget_bytes: u64,
	usage_bytes:  u64,
	device_local: bool,
}

// VRAM (and other heap) headroom. Populated by query_memory_budget.
Gpu_Memory_Budget :: struct {
	heaps: [vulkan.MAX_MEMORY_HEAPS]Heap_Budget,
	heap_count: int,
	// All heaps, including host-visible ones.
	total_size_bytes:   u64,
	total_budget_bytes: u64,
	total_usage_bytes:  u64,
	// Device-local heaps only: dedicated VRAM.
	device_local_size_bytes:   u64,
	device_local_budget_bytes: u64,
	device_local_usage_bytes:  u64,
}

// Headless Vulkan compute context: one physical device, one compute queue, an
// optional dedicated transfer queue, a command pool, and a descriptor pool.
//
// Not thread-safe: a context and everything created from it belong to the thread
// that created it.
Compute_Context :: struct {
	// Holds the guard of test_guard.odin. Only test builds use it.
	test_guarded:                bool,
	library:                     dynlib.Library,
	instance:                    vulkan.Instance,
	physical_device:             vulkan.PhysicalDevice,
	device:                      vulkan.Device,
	compute_family:              u32,
	compute_has_graphics:        bool,
	transfer_family:             u32,
	queue:                       vulkan.Queue,
	transfer_queue:              vulkan.Queue,
	has_dedicated_transfer:      bool,
	command_pool:                vulkan.CommandPool,
	transfer_command_pool:       vulkan.CommandPool,
	transfer_acquire:            Timeline_Point,
	transfer_ring_owner:         vulkan.Semaphore,
	descriptor_pool:             vulkan.DescriptorPool,
	memory_properties:           vulkan.PhysicalDeviceMemoryProperties,
	// The part of the process-wide VRAM ledger that this context holds. ledger_mutex guards it.
	vram_allocated_bytes:        u64,
	timestamp_period_ns:         f32,
	compute_timestamp_bits:      u32,
	transfer_timestamp_bits:     u32,
	calibrated_timestamp:        vulkan.ProcGetCalibratedTimestampsKHR,
	cmd_push_descriptor_set:     vulkan.ProcCmdPushDescriptorSet,
	api_version:                 u32,
	caps:                        Device_Caps,
	last_result:                 vulkan.Result,
	device_lost:                 bool,
	submission_owner:            ^Compute_Context,
	wait_error:                  Vk_Error,
	last_submission_ns:          u64,
	submission_log:              Submission_Log,
	trace:                       Gpu_Trace,
	last_submission_label:       string,
	last_submission_layer:       Maybe(int),
	last_submission_phase:       Maybe(Submission_Phase),
	low_priority:                bool,
	on_submit_timeout:           proc(timeout_ns: u64) -> !,
	pipeline_cache:              vulkan.PipelineCache,
	pipeline_cache_hash:         u64,
	pipeline_cache_size:         int,
	pipeline_cache_path:         string,
	pipelines_created:           int,
	disk_cache_disabled:         bool,
	submit_guard:                Submit_Guard,
	gpu_trace:                   bool,
	gpu_sync_submits:            bool,
	gpu_sync_prefill:            bool,
	gpu_sync_dispatches:         bool,
	trace_file:                  ^os.File,
	trace_ring:                  [SUBMIT_TRACE_CAPACITY]Submit_Trace_Entry,
	trace_seq:                   u64,
	markers:                     Gpu_Markers,
}

SUBMIT_TRACE_CAPACITY :: 32

// Submit_Trace_Entry records one GPU queue submission for post-mortem crash
// diagnostics (enabled automatically in debug builds or via TERNSHIFT_GPU_TRACE=1).
Submit_Trace_Entry :: struct {
	seq:            u64,
	label:          string,
	phase:          Maybe(Submission_Phase),
	layer:          Maybe(int),
	dispatches:     u32,
	indirect_count: u32,
	workgroups:     u64,
	first_buf:      [64]u8,
	first_len:      u8,
	last_buf:       [64]u8,
	last_len:       u8,
	fence:          vulkan.Fence,
	submit_tick:    time.Tick,
	elapsed_ns:     u64,
	retired:        bool,
}

// Submit_Guard records per-submission fence latency when enabled (used by
// tests to catch overly long GPU submissions before they risk a ring timeout).
Submit_Guard :: struct {
	enabled:      bool,
	in_chain:     bool,
	fence:        vulkan.Fence,
	submit_start: time.Tick,
	submits:      u64,
	max_ns:       u64,
	max_label:    string,
}

// Queue_Kind selects which Vulkan queue family runs compute workloads.
// .Compute prefers a dedicated compute-only queue (without GRAPHICS) when
// available so workloads avoid competing with the desktop compositor, falling
// back to a universal graphics+compute queue if none exists. .Graphics prefers
// a universal graphics+compute queue.
Queue_Kind :: enum u8 {
	Compute,
	Graphics,
}

@(private)
default_queue_kind: Queue_Kind = .Compute

// set_default_queue_kind updates the process-wide default queue preference
// used when Init_Options.queue_kind is nil.
set_default_queue_kind :: proc(kind: Queue_Kind) {
	default_queue_kind = kind
}

// queue_kind_parse parses a CLI `--vk-queue` value.
queue_kind_parse :: proc(value: string) -> (kind: Queue_Kind, ok: bool) {
	switch value {
	case "compute":
		return .Compute, true
	case "graphics":
		return .Graphics, true
	}
	return .Compute, false
}

// Init_Options is the optional policy a caller asks the context for. The zero
// value creates an ordinary context using the default queue kind (.Compute).
Init_Options :: struct {
	// low_priority requests a low global queue priority through
	// VK_KHR_global_priority or VK_EXT_global_priority when the family lists LOW.
	low_priority: bool,
	// queue_kind overrides the process-wide default queue preference when set.
	queue_kind: Maybe(Queue_Kind),
	on_submit_timeout: proc(timeout_ns: u64) -> !,
}

// Creates a headless Vulkan compute context on the best discrete GPU available
// with default options. Every failure releases whatever was already created, so a
// failed init leaves the context zeroed and destroyable.
vk_init :: proc(ctx: ^Compute_Context) -> Vk_Error {
	return vk_init_with_options(ctx, {})
}

// Creates a headless Vulkan compute context with explicit options. Every failure
// releases whatever was already created, so a failed init leaves the context
// zeroed and destroyable.
vk_init_with_options :: proc(ctx: ^Compute_Context, options: Init_Options) -> Vk_Error {
	tracy.zone("vk.init")
	ensure(ctx != nil, "context must not be nil")
	if ctx.instance != nil {
		return .None
	}
	ctx.low_priority = options.low_priority
	ctx.on_submit_timeout = options.on_submit_timeout
	trace_env, trace_ok := os.lookup_env("TERNSHIFT_GPU_TRACE", context.temp_allocator)
	ctx.gpu_trace = ODIN_DEBUG && !tracy.ENABLED || (trace_ok && trace_env == "1")
	times_env, times_ok := os.lookup_env("TERNSHIFT_GPU_SUBMISSION_TIMES", context.temp_allocator)
	ctx.submission_log.timed = ODIN_TEST || times_ok && times_env == "1"
	sync_env, sync_ok := os.lookup_env("TERNSHIFT_GPU_SYNC_SUBMITS", context.temp_allocator)
	ctx.gpu_sync_submits = sync_ok && sync_env == "1"
	sync_prefill_env, sync_prefill_ok := os.lookup_env("TERNSHIFT_GPU_SYNC_PREFILL", context.temp_allocator)
	ctx.gpu_sync_prefill = sync_prefill_ok && sync_prefill_env == "1"
	sync_disp_env, sync_disp_ok := os.lookup_env("TERNSHIFT_VK_SYNC_DISPATCHES", context.temp_allocator)
	ctx.gpu_sync_dispatches = sync_disp_ok && sync_disp_env == "1"
	if ctx.gpu_sync_submits {
		ctx.gpu_trace = true
	}
	if trace_path, path_ok := os.lookup_env("TERNSHIFT_TRACE_FILE", context.temp_allocator); path_ok && len(trace_path) > 0 {
		if f, open_err := os.open(trace_path, {.Write, .Create, .Append}); open_err == nil {
			ctx.trace_file = f
			ctx.gpu_trace = true
		}
	}
	if ctx.gpu_trace {
		trace_logf(
			ctx,
			"Vulkan GPU trace enabled (flight_recorder=%d, sync_submits=%v, sync_prefill=%v, sync_dispatches=%v)",
			SUBMIT_TRACE_CAPACITY, ctx.gpu_sync_submits, ctx.gpu_sync_prefill, ctx.gpu_sync_dispatches,
		)
	}

	library, loaded := dynlib.load_library(vulkan_library_name())
	if !loaded {
		return .Loader_Unavailable
	}
	ctx.library = library
	test_guard_enter()
	ctx.test_guarded = true

	get_instance_proc_addr, found := dynlib.symbol_address(library, "vkGetInstanceProcAddr")
	if !found {
		vk_destroy(ctx)
		return .Proc_Unavailable
	}
	vulkan.load_proc_addresses_global(get_instance_proc_addr)
	if vulkan.CreateInstance == nil {
		vk_destroy(ctx)
		return .Proc_Unavailable
	}

	if err := create_instance(ctx); err != .None {
		vk_destroy(ctx)
		return err
	}

	queue_kind := options.queue_kind.? or_else default_queue_kind
	choice, choice_err := pick_physical_device(ctx, queue_kind)
	if choice_err != .None {
		vk_destroy(ctx)
		return choice_err
	}
	if no_xfer_env, no_xfer_ok := os.lookup_env("TERNSHIFT_VK_NO_TRANSFER_QUEUE", context.temp_allocator); no_xfer_ok && no_xfer_env == "1" {
		choice.has_dedicated_transfer = false
		choice.transfer_family = choice.compute_family
		choice.transfer_timestamp_bits = choice.compute_timestamp_bits
	}
	ctx.physical_device = choice.physical_device
	ctx.compute_family = choice.compute_family
	ctx.compute_has_graphics = choice.compute_has_graphics
	ctx.transfer_family = choice.transfer_family
	ctx.has_dedicated_transfer = choice.has_dedicated_transfer
	query_caps(ctx, choice)

	if err := create_device(ctx, choice, options.low_priority); err != .None {
		vk_destroy(ctx)
		return err
	}
	ctx.submission_log.slots = make(map[vulkan.CommandBuffer]Submission_Slot)
	ctx.submission_log.spare = make([dynamic]Timestamp_Queries)
	ctx.submission_log.open = make(map[u64]Submission_Batch)
	if err := create_pools(ctx); err != .None {
		vk_destroy(ctx)
		return err
	}
	if err := create_pipeline_cache(ctx); err != .None {
		vk_destroy(ctx)
		return err
	}
	if err := gpu_markers_init(ctx); err != .None {
		vk_destroy(ctx)
		return err
	}
	queue_kind_label := ctx.compute_has_graphics ? "graphics+compute" : "compute"
	fmt.eprintfln("Vulkan queues: compute family %d (%s, %d timestamp bits), transfer family %d (%d timestamp bits), has_dedicated_transfer=%v",
		ctx.compute_family, queue_kind_label, ctx.compute_timestamp_bits, ctx.transfer_family, ctx.transfer_timestamp_bits, ctx.has_dedicated_transfer)
	return .None
}

// Releases every Vulkan object the context owns and unloads the loader. Safe to
// call on a zeroed or already destroyed context. The pipeline cache is written
// back to disk first when it changed. Failed submission waits leave possibly
// pending objects untouched for process exit.
vk_destroy :: proc(ctx: ^Compute_Context) -> Vk_Error {
	if ctx == nil {
		return .None
	}
	guarded := ctx.test_guarded
	ctx.test_guarded = false
	defer if guarded {
		test_guard_leave()
	}
	if ctx.trace_file != nil {
		_ = os.flush(ctx.trace_file)
		_ = os.close(ctx.trace_file)
		ctx.trace_file = nil
	}
	if ctx.device != nil {
		if submission_wait_failed(ctx) {
			return submission_owner(ctx).wait_error
		}
		if ctx.queue != nil && !submission_owner(ctx).device_lost {
			if err := wait_queued_work(ctx, "device drain", include_transfer = true); err != .None && err != .Device_Lost {
				return err
			}
		}
		if ctx.descriptor_pool != 0 {
			vulkan.DestroyDescriptorPool(ctx.device, ctx.descriptor_pool, nil)
		}
		if ctx.transfer_command_pool != 0 {
			vulkan.DestroyCommandPool(ctx.device, ctx.transfer_command_pool, nil)
		}
		if ctx.command_pool != 0 {
			vulkan.DestroyCommandPool(ctx.device, ctx.command_pool, nil)
		}
		submission_log_destroy(ctx)
		gpu_trace_destroy(ctx)
		gpu_markers_destroy(ctx)
		if !submission_owner(ctx).device_lost {
			save_pipeline_cache(ctx)
		}
		if ctx.pipeline_cache != 0 {
			vulkan.DestroyPipelineCache(ctx.device, ctx.pipeline_cache, nil)
		}
		vulkan.DestroyDevice(ctx.device, nil)
	}
	if ctx.instance != nil {
		vulkan.DestroyInstance(ctx.instance, nil)
	}
	if ctx.library != nil {
		dynlib.unload_library(ctx.library)
	}
	if len(ctx.pipeline_cache_path) > 0 {
		delete(ctx.pipeline_cache_path)
	}
	ctx^ = {}
	return .None
}

// Returns the borrowed device name, e.g. "AMD Radeon RX 580 (RADV POLARIS10)".
device_name :: proc(ctx: ^Compute_Context) -> string {
	return fixed_string(ctx.caps.name[:])
}

when tracy.ENABLED {
	device_pci_ids :: proc(ctx: ^Compute_Context) -> (vendor_id, device_id: u32) {
		return ctx.caps.vendor_id, ctx.caps.device_id
	}
}

// Queries heap sizes and current budget/usage for this device.
//
// The optional extension reports per-heap budgets; without it each heap's budget
// falls back to its total size and usage reads zero.
query_memory_budget :: proc(ctx: ^Compute_Context) -> Gpu_Memory_Budget {
	budget := Gpu_Memory_Budget{}
	if ctx.physical_device == nil {
		return budget
	}

	budget_properties := vulkan.PhysicalDeviceMemoryBudgetPropertiesEXT {
		sType = .PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
	}
	properties_2 := vulkan.PhysicalDeviceMemoryProperties2 {
		sType = .PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
	}
	if ctx.caps.memory_budget_supported {
		properties_2.pNext = &budget_properties
	}
	vulkan.GetPhysicalDeviceMemoryProperties2(ctx.physical_device, &properties_2)

	memory_properties := properties_2.memoryProperties
	heap_count := int(memory_properties.memoryHeapCount)
	if heap_count > len(budget.heaps) {
		heap_count = len(budget.heaps)
	}
	budget.heap_count = heap_count
	for index in 0 ..< heap_count {
		heap := &budget.heaps[index]
		heap.size_bytes = u64(memory_properties.memoryHeaps[index].size)
		heap.device_local = .DEVICE_LOCAL in memory_properties.memoryHeaps[index].flags
		if ctx.caps.memory_budget_supported {
			heap.budget_bytes = u64(budget_properties.heapBudget[index])
			heap.usage_bytes = u64(budget_properties.heapUsage[index])
		} else {
			heap.budget_bytes = heap.size_bytes
		}

		budget.total_size_bytes += heap.size_bytes
		budget.total_budget_bytes += heap.budget_bytes
		budget.total_usage_bytes += heap.usage_bytes
		if heap.device_local {
			budget.device_local_size_bytes += heap.size_bytes
			budget.device_local_budget_bytes += heap.budget_bytes
			budget.device_local_usage_bytes += heap.usage_bytes
		}
	}
	return budget
}

// Loader name for the platform's Vulkan shared library.
@(private)
vulkan_library_name :: proc() -> string {
	when ODIN_OS == .Windows {
		return "vulkan-1.dll"
	} else when ODIN_OS == .Darwin {
		return "libvulkan.1.dylib"
	} else {
		return "libvulkan.so.1"
	}
}

// Borrows a NUL-terminated byte buffer as a string. The result points into
// `buffer` and must not outlive it.
@(private)
fixed_string :: proc(buffer: []u8) -> string {
	length := 0
	for length < len(buffer) && buffer[length] != 0 {
		length += 1
	}
	return strings.string_from_ptr(raw_data(buffer), length)
}

@(private)
create_instance :: proc(ctx: ^Compute_Context) -> Vk_Error {
	if vulkan.EnumerateInstanceVersion == nil {
		return .API_Version_Unsupported
	}
	loader_version: u32
	ctx.last_result = vulkan.EnumerateInstanceVersion(&loader_version)
	if ctx.last_result != .SUCCESS {
		return .Instance_Create_Failed
	}
	if !supports_required_api_version(loader_version) {
		return .API_Version_Unsupported
	}

	APPLICATION_NAME :: "ternshift"
	app_info := vulkan.ApplicationInfo {
		sType              = .APPLICATION_INFO,
		pApplicationName   = APPLICATION_NAME,
		applicationVersion = vulkan.MAKE_VERSION(0, 1, 0),
		pEngineName        = APPLICATION_NAME,
		engineVersion      = vulkan.MAKE_VERSION(0, 1, 0),
		apiVersion         = min(loader_version, vulkan.API_VERSION_1_4),
	}
	create_info := vulkan.InstanceCreateInfo {
		sType            = .INSTANCE_CREATE_INFO,
		pApplicationInfo = &app_info,
	}
	when ODIN_DEBUG && !tracy.ENABLED {
		// The validation layer shows the names that this extension gives to objects.
		debug_utils: cstring = vulkan.EXT_DEBUG_UTILS_EXTENSION_NAME
		if instance_extension_available(debug_utils) {
			create_info.enabledExtensionCount = 1
			create_info.ppEnabledExtensionNames = &debug_utils
		}
	}
	result := vulkan.CreateInstance(&create_info, nil, &ctx.instance)
	ctx.last_result = result
	if result != .SUCCESS {
		ctx.instance = nil
		return .Instance_Create_Failed
	}
	ctx.api_version = app_info.apiVersion
	vulkan.load_proc_addresses_instance(ctx.instance)
	return .None
}

@(private)
instance_extension_available :: proc(name: cstring) -> bool {
	count: u32
	if vulkan.EnumerateInstanceExtensionProperties(nil, &count, nil) != .SUCCESS {
		return false
	}
	properties := make([]vulkan.ExtensionProperties, count, context.temp_allocator)
	if vulkan.EnumerateInstanceExtensionProperties(nil, &count, raw_data(properties)) != .SUCCESS {
		return false
	}
	for &property in properties[:count] {
		if fixed_string(property.extensionName[:]) == string(name) {
			return true
		}
	}
	return false
}

@(private)
supports_required_api_version :: proc(version: u32) -> bool {
	return vulkan.API_VERSION_VARIANT(version) == 0 && version >= vulkan.API_VERSION_1_2
}

@(private)
Device_Choice :: struct {
	physical_device:        vulkan.PhysicalDevice,
	compute_sparse:         bool,
	compute_family:         u32,
	compute_has_graphics:   bool,
	transfer_family:        u32,
	has_dedicated_transfer: bool,
	compute_timestamp_bits: u32,
	transfer_timestamp_bits: u32,
}

// Picks the best physical device: a discrete GPU with a timestamp-capable
// compute queue wins over anything else.
@(private)
pick_physical_device :: proc(ctx: ^Compute_Context, queue_kind: Queue_Kind = .Compute) -> (Device_Choice, Vk_Error) {
	count: u32 = MAX_PHYSICAL_DEVICES
	devices: [MAX_PHYSICAL_DEVICES]vulkan.PhysicalDevice
	result := vulkan.EnumeratePhysicalDevices(ctx.instance, &count, raw_data(devices[:]))
	ctx.last_result = result
	if (result != .SUCCESS && result != .INCOMPLETE) || count == 0 {
		return {}, .No_Physical_Device
	}

	best: Device_Choice
	best_score := -1
	for index in 0 ..< int(count) {
		choice, score, ok := device_candidate(devices[index], queue_kind)
		if ok && score > best_score {
			best = choice
			best_score = score
		}
	}
	if best_score < 0 {
		return {}, .Device_Unsupported
	}
	return best, .None
}

@(private)
device_candidate :: proc(
	physical_device: vulkan.PhysicalDevice,
	queue_kind: Queue_Kind = .Compute,
) -> (choice: Device_Choice, score: int, ok: bool) {
	properties: vulkan.PhysicalDeviceProperties
	vulkan.GetPhysicalDeviceProperties(physical_device, &properties)
	if !supports_required_api_version(properties.apiVersion) {
		return {}, 0, false
	}

	family_count: u32 = MAX_QUEUE_FAMILIES
	families: [MAX_QUEUE_FAMILIES]vulkan.QueueFamilyProperties
	vulkan.GetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, raw_data(families[:]))
	if family_count > MAX_QUEUE_FAMILIES {
		family_count = MAX_QUEUE_FAMILIES
	}

	prefer_async := queue_kind == .Compute
	if queue_kind == .Compute {
		if raw, found := os.lookup_env("TERNSHIFT_VK_ASYNC_COMPUTE", context.temp_allocator); found {
			switch raw {
			case "0":
				prefer_async = false
			case "1":
				prefer_async = true
			}
		}
	}

	compute_family := ~u32(0)
	compute_sparse := false
	compute_has_graphics := false
	compute_score := -1
	transfer_family := ~u32(0)
	has_transfer_only := false
	compute_timestamp_bits, transfer_timestamp_bits: u32
	for index in 0 ..< family_count {
		family := families[index]
		if family.queueCount == 0 {
			continue
		}
		flags := family.queueFlags
		if family_score := compute_family_score(family, prefer_async); family_score > compute_score {
			compute_score = family_score
			compute_family = index
			compute_has_graphics = .GRAPHICS in flags
			compute_sparse = .SPARSE_BINDING in flags
			compute_timestamp_bits = family.timestampValidBits
		}
		if .TRANSFER in flags && !has_transfer_only && .GRAPHICS not_in flags && .COMPUTE not_in flags {
			has_transfer_only = true
			transfer_family = index
			transfer_timestamp_bits = family.timestampValidBits
		}
	}
	if compute_score < 0 {
		return {}, 0, false
	}

	score = device_type_score(properties.deviceType)
	if compute_timestamp_bits > 0 {
		score += 5
	}

	choice = Device_Choice {
		physical_device        = physical_device,
		compute_family         = compute_family,
		compute_sparse         = compute_sparse,
		compute_has_graphics   = compute_has_graphics,
		transfer_family        = has_transfer_only ? transfer_family : compute_family,
		has_dedicated_transfer = has_transfer_only,
		compute_timestamp_bits = compute_timestamp_bits,
		transfer_timestamp_bits = has_transfer_only ? transfer_timestamp_bits : compute_timestamp_bits,
	}
	return choice, score, true
}

@(private)
compute_family_score :: proc(family: vulkan.QueueFamilyProperties, prefer_async: bool = true) -> int {
	if family.queueCount == 0 || .COMPUTE not_in family.queueFlags {
		return -1
	}
	// Prefer a dedicated compute-only queue by default so inference does not
	// compete with the desktop compositor on the primary graphics queue.
	// Callers can select .Graphics (`--vk-queue graphics`) to prefer the
	// universal (graphics+compute) queue instead.
	queue_bonus := 0
	if prefer_async {
		queue_bonus = .GRAPHICS not_in family.queueFlags ? 2 : 0
	} else {
		queue_bonus = .GRAPHICS in family.queueFlags ? 2 : 0
	}
	return 1 + (family.timestampValidBits > 0 ? 4 : 0) + queue_bonus
}

// Higher is better; a discrete GPU always beats an integrated one.
@(private)
device_type_score :: proc(device_type: vulkan.PhysicalDeviceType) -> int {
	switch device_type {
	case .DISCRETE_GPU:
		return 100
	case .INTEGRATED_GPU:
		return 50
	case .VIRTUAL_GPU:
		return 40
	case .CPU:
		return 10
	case .OTHER:
		return 0
	}
	return 0
}

@(private)
query_caps :: proc(ctx: ^Compute_Context, choice: Device_Choice) {
	physical := ctx.physical_device
	core_properties: vulkan.PhysicalDeviceProperties
	vulkan.GetPhysicalDeviceProperties(physical, &core_properties)
	effective_version := min(ctx.api_version, core_properties.apiVersion)
	core_13 := effective_version >= vulkan.API_VERSION_1_3
	core_14 := effective_version >= vulkan.API_VERSION_1_4

	has_subgroup_control := core_13 ||
		device_extension_supported(physical, vulkan.EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)
	has_dot_product := core_13 ||
		device_extension_supported(physical, vulkan.KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)
	has_push_descriptor_ext := !core_14 &&
		device_extension_supported(physical, vulkan.KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)
	has_cooperative_matrix := device_extension_supported(physical, vulkan.KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)
	has_conditional_rendering := device_extension_supported(physical, vulkan.EXT_CONDITIONAL_RENDERING_EXTENSION_NAME)

	float_controls := vulkan.PhysicalDeviceFloatControlsProperties {
		sType = .PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES,
	}
	subgroup_properties := vulkan.PhysicalDeviceSubgroupProperties {
		sType = .PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
		pNext = &float_controls,
	}
	subgroup_control_properties := vulkan.PhysicalDeviceSubgroupSizeControlProperties {
		sType = .PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
	}
	dot_product_properties := vulkan.PhysicalDeviceShaderIntegerDotProductProperties {
		sType = .PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES,
	}
	push_descriptor_properties := vulkan.PhysicalDevicePushDescriptorProperties {
		sType = .PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES,
	}
	cooperative_matrix_properties := vulkan.PhysicalDeviceCooperativeMatrixPropertiesKHR {
		sType = .PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
	}
	if has_subgroup_control {
		subgroup_control_properties.pNext = subgroup_properties.pNext
		subgroup_properties.pNext = &subgroup_control_properties
	}
	if has_dot_product {
		dot_product_properties.pNext = subgroup_properties.pNext
		subgroup_properties.pNext = &dot_product_properties
	}
	if core_14 || has_push_descriptor_ext {
		push_descriptor_properties.pNext = subgroup_properties.pNext
		subgroup_properties.pNext = &push_descriptor_properties
	}
	if has_cooperative_matrix {
		cooperative_matrix_properties.pNext = subgroup_properties.pNext
		subgroup_properties.pNext = &cooperative_matrix_properties
	}

	properties_2 := vulkan.PhysicalDeviceProperties2 {
		sType = .PHYSICAL_DEVICE_PROPERTIES_2,
		pNext = &subgroup_properties,
	}
	vulkan.GetPhysicalDeviceProperties2(physical, &properties_2)

	features_11 := vulkan.PhysicalDeviceVulkan11Features {
		sType = .PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
	}
	features_12 := vulkan.PhysicalDeviceVulkan12Features {
		sType = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		pNext = &features_11,
	}
	features_2 := vulkan.PhysicalDeviceFeatures2 {
		sType = .PHYSICAL_DEVICE_FEATURES_2,
		pNext = &features_12,
	}
	features_14 := vulkan.PhysicalDeviceVulkan14Features {
		sType = .PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
	}
	subgroup_control_features := vulkan.PhysicalDeviceSubgroupSizeControlFeatures {
		sType = .PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
	}
	dot_product_features := vulkan.PhysicalDeviceShaderIntegerDotProductFeatures {
		sType = .PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
	}
	zero_init_wg_features := vulkan.PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures {
		sType = .PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES,
	}
	maintenance4_features := vulkan.PhysicalDeviceMaintenance4Features {
		sType = .PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
	}
	cooperative_matrix_features := vulkan.PhysicalDeviceCooperativeMatrixFeaturesKHR {
		sType = .PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
	}
	conditional_features := vulkan.PhysicalDeviceConditionalRenderingFeaturesEXT {
		sType = .PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
	}
	if has_subgroup_control {
		subgroup_control_features.pNext = features_2.pNext
		features_2.pNext = &subgroup_control_features
	}
	if has_dot_product {
		dot_product_features.pNext = features_2.pNext
		features_2.pNext = &dot_product_features
	}
	if core_13 {
		zero_init_wg_features.pNext = features_2.pNext
		maintenance4_features.pNext = &zero_init_wg_features
		features_2.pNext = &maintenance4_features
	}
	expect_assume := vulkan.PhysicalDeviceShaderExpectAssumeFeatures {
		sType = .PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES,
	}
	if core_14 {
		features_14.pNext = features_2.pNext
		features_2.pNext = &features_14
	} else if device_extension_supported(physical, vulkan.KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME) {
		expect_assume.pNext = features_2.pNext
		features_2.pNext = &expect_assume
	}
	if has_cooperative_matrix {
		cooperative_matrix_features.pNext = features_2.pNext
		features_2.pNext = &cooperative_matrix_features
	}
	if has_conditional_rendering {
		conditional_features.pNext = features_2.pNext
		features_2.pNext = &conditional_features
	}
	vulkan.GetPhysicalDeviceFeatures2(physical, &features_2)
	ctx.caps.sparse_buffers = choice.compute_sparse && bool(features_2.features.sparseBinding) &&
		bool(features_2.features.sparseResidencyBuffer)

	memory := vulkan.PhysicalDeviceMemoryProperties2 {
		sType = .PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
	}
	vulkan.GetPhysicalDeviceMemoryProperties2(physical, &memory)
	ctx.memory_properties = memory.memoryProperties
	ctx.caps.memory_properties = memory.memoryProperties
	ctx.caps.device_local_host_visible_bytes = device_local_host_visible_bytes(&memory.memoryProperties)

	properties := properties_2.properties
	ctx.caps.name = properties.deviceName
	ctx.caps.api_version = properties.apiVersion
	ctx.caps.effective_api_version = effective_version
	ctx.caps.driver_version = properties.driverVersion
	ctx.caps.vendor_id = properties.vendorID
	ctx.caps.device_id = properties.deviceID
	ctx.caps.device_type = properties.deviceType
	ctx.caps.max_compute_workgroup_invocations = properties.limits.maxComputeWorkGroupInvocations
	ctx.caps.max_compute_workgroup_size = properties.limits.maxComputeWorkGroupSize
	ctx.caps.max_compute_workgroup_count = properties.limits.maxComputeWorkGroupCount
	ctx.caps.max_compute_shared_memory_size = properties.limits.maxComputeSharedMemorySize
	ctx.caps.max_push_constants_size = properties.limits.maxPushConstantsSize
	ctx.caps.max_per_stage_storage_buffers = properties.limits.maxPerStageDescriptorStorageBuffers
	ctx.caps.max_descriptor_set_storage_buffers = properties.limits.maxDescriptorSetStorageBuffers
	ctx.caps.max_storage_buffer_range = properties.limits.maxStorageBufferRange
	ctx.caps.min_storage_buffer_offset_alignment = u64(properties.limits.minStorageBufferOffsetAlignment)
	ctx.timestamp_period_ns = properties.limits.timestampPeriod
	ctx.compute_timestamp_bits = choice.compute_timestamp_bits
	ctx.transfer_timestamp_bits = choice.transfer_timestamp_bits
	ctx.caps.timestamp_supported = choice.compute_timestamp_bits > 0
	ctx.caps.timestamp_period_ns = properties.limits.timestampPeriod
	ctx.caps.timestamp_valid_bits = choice.compute_timestamp_bits
	ctx.caps.subgroup_size = subgroup_properties.subgroupSize
	ctx.caps.subgroup_supported_stages = subgroup_properties.supportedStages
	ctx.caps.subgroup_supported_operations = subgroup_properties.supportedOperations
	ctx.caps.min_subgroup_size = subgroup_properties.subgroupSize
	ctx.caps.max_subgroup_size = subgroup_properties.subgroupSize

	ctx.caps.subgroup_size_control = bool(subgroup_control_features.subgroupSizeControl)
	ctx.caps.compute_full_subgroups = bool(subgroup_control_features.computeFullSubgroups)
	if ctx.caps.subgroup_size_control {
		ctx.caps.min_subgroup_size = subgroup_control_properties.minSubgroupSize
		ctx.caps.max_subgroup_size = subgroup_control_properties.maxSubgroupSize
		ctx.caps.max_compute_workgroup_subgroups = subgroup_control_properties.maxComputeWorkgroupSubgroups
		ctx.caps.required_subgroup_size_stages = subgroup_control_properties.requiredSubgroupSizeStages
	}
	ctx.caps.shader_integer_dot_product = bool(dot_product_features.shaderIntegerDotProduct)
	ctx.caps.integer_dot_product_4x8_signed_accelerated = bool(dot_product_properties.integerDotProduct4x8BitPackedSignedAccelerated)
	ctx.caps.integer_dot_product_4x8_mixed_signedness_accelerated = bool(dot_product_properties.integerDotProduct4x8BitPackedMixedSignednessAccelerated)
	ctx.caps.integer_dot_product_8bit_signed_accelerated = bool(dot_product_properties.integerDotProduct8BitSignedAccelerated)
	ctx.caps.integer_dot_product_16bit_signed_accelerated = bool(dot_product_properties.integerDotProduct16BitSignedAccelerated)
	ctx.caps.shader_zero_initialize_workgroup_memory = bool(zero_init_wg_features.shaderZeroInitializeWorkgroupMemory)
	ctx.caps.maintenance4 = bool(maintenance4_features.maintenance4)
	ctx.caps.shader_subgroup_rotate = bool(features_14.shaderSubgroupRotate)
	ctx.caps.shader_subgroup_rotate_clustered = bool(features_14.shaderSubgroupRotateClustered)
	ctx.caps.shader_float_controls2 = bool(features_14.shaderFloatControls2)
	ctx.caps.shader_expect_assume = bool(features_14.shaderExpectAssume) || bool(expect_assume.shaderExpectAssume)
	ctx.caps.shader_signed_zero_inf_nan_preserve_float32 = bool(float_controls.shaderSignedZeroInfNanPreserveFloat32)
	ctx.caps.maintenance5 = bool(features_14.maintenance5)
	ctx.caps.maintenance6 = bool(features_14.maintenance6)
	ctx.caps.max_push_descriptors = push_descriptor_properties.maxPushDescriptors
	ctx.caps.push_descriptor = ctx.caps.max_push_descriptors > 0 && (has_push_descriptor_ext || bool(features_14.pushDescriptor))
	ctx.caps.global_priority_query = bool(features_14.globalPriorityQuery)

	ctx.caps.subgroup_broadcast_dynamic_id = bool(features_12.subgroupBroadcastDynamicId)
	ctx.caps.timeline_semaphore = bool(features_12.timelineSemaphore)
	ctx.caps.host_query_reset = bool(features_12.hostQueryReset)
	ctx.caps.shader_float16 = bool(features_12.shaderFloat16)
	ctx.caps.shader_int8 = bool(features_12.shaderInt8)
	ctx.caps.scalar_block_layout = bool(features_12.scalarBlockLayout)
	ctx.caps.variable_pointers = bool(features_11.variablePointers)
	ctx.caps.variable_pointers_storage_buffer = bool(features_11.variablePointersStorageBuffer)
	ctx.caps.storage_buffer_16bit_access = bool(features_11.storageBuffer16BitAccess)
	ctx.caps.cooperative_matrix_compute =
		bool(cooperative_matrix_features.cooperativeMatrix) &&
		.COMPUTE in cooperative_matrix_properties.cooperativeMatrixSupportedStages
	if ctx.caps.cooperative_matrix_compute && vulkan.GetPhysicalDeviceCooperativeMatrixPropertiesKHR != nil {
		count: u32
		if vulkan.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(physical, &count, nil) == .SUCCESS {
			ctx.caps.cooperative_matrix_shape_count = count
		}
	}
	ctx.caps.memory_budget_supported = device_extension_supported(
		ctx.physical_device,
		vulkan.EXT_MEMORY_BUDGET_EXTENSION_NAME,
	)
	ctx.caps.conditional_rendering = has_conditional_rendering && bool(conditional_features.conditionalRendering)
	when tracy.ENABLED {
		if device_extension_supported(physical, vulkan.KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) {
			executable := vulkan.PhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
				sType = .PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
			}
			query := vulkan.PhysicalDeviceFeatures2 {
				sType = .PHYSICAL_DEVICE_FEATURES_2,
				pNext = &executable,
			}
			vulkan.GetPhysicalDeviceFeatures2(physical, &query)
			ctx.trace.pipeline_executable_info = bool(executable.pipelineExecutableInfo)
		}
	}
}

@(private)
device_local_host_visible_bytes :: proc(memory: ^vulkan.PhysicalDeviceMemoryProperties) -> u64 {
	heaps: bit_set[0 ..< vulkan.MAX_MEMORY_HEAPS; u32]
	for memory_type in memory.memoryTypes[:memory.memoryTypeCount] {
		if (vulkan.MemoryPropertyFlags{.DEVICE_LOCAL, .HOST_VISIBLE}) <= memory_type.propertyFlags {
			heaps += {int(memory_type.heapIndex)}
		}
	}
	total: u64
	for heap in heaps {
		total += u64(memory.memoryHeaps[heap].size)
	}
	return total
}

@(private)
device_extension_supported :: proc(physical_device: vulkan.PhysicalDevice, name: string) -> bool {
	for {
		count: u32
		if vulkan.EnumerateDeviceExtensionProperties(physical_device, nil, &count, nil) != .SUCCESS || count == 0 {
			return false
		}
		properties, alloc_err := make([]vulkan.ExtensionProperties, int(count), context.allocator)
		if alloc_err != nil {
			return false
		}
		defer delete(properties, context.allocator)

		result := vulkan.EnumerateDeviceExtensionProperties(physical_device, nil, &count, raw_data(properties))
		if result == .INCOMPLETE {
			continue
		}
		if result == .SUCCESS {
			for &property in properties[:count] {
				if fixed_string(property.extensionName[:]) == name {
					return true
				}
			}
		}
		return false
	}
}

@(private)
query_low_priorities :: proc(physical: vulkan.PhysicalDevice) -> (supports_low: [MAX_QUEUE_FAMILIES]bool) {
	families: [MAX_QUEUE_FAMILIES]vulkan.QueueFamilyProperties2
	priorities: [MAX_QUEUE_FAMILIES]vulkan.QueueFamilyGlobalPriorityProperties
	for &family, index in families {
		priorities[index].sType = .QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES
		family = {sType = .QUEUE_FAMILY_PROPERTIES_2, pNext = &priorities[index]}
	}
	count := u32(len(families))
	vulkan.GetPhysicalDeviceQueueFamilyProperties2(physical, &count, raw_data(families[:]))
	for &priority, index in priorities[:count] {
		for level in priority.priorities[:min(priority.priorityCount, len(priority.priorities))] {
			supports_low[index] |= level == .LOW
		}
	}
	return
}

@(private)
create_device :: proc(ctx: ^Compute_Context, choice: Device_Choice, low_priority: bool) -> Vk_Error {
	priority: f32 = 1.0
	queue_infos: [2]vulkan.DeviceQueueCreateInfo
	queue_count := 0
	queue_infos[queue_count] = vulkan.DeviceQueueCreateInfo {
		sType            = .DEVICE_QUEUE_CREATE_INFO,
		queueFamilyIndex = choice.compute_family,
		queueCount       = 1,
		pQueuePriorities = &priority,
	}
	queue_count += 1
	if choice.has_dedicated_transfer {
		queue_infos[queue_count] = vulkan.DeviceQueueCreateInfo {
			sType            = .DEVICE_QUEUE_CREATE_INFO,
			queueFamilyIndex = choice.transfer_family,
			queueCount       = 1,
			pQueuePriorities = &priority,
		}
		queue_count += 1
	}

	core_13 := ctx.caps.effective_api_version >= vulkan.API_VERSION_1_3
	core_14 := ctx.caps.effective_api_version >= vulkan.API_VERSION_1_4

	extension_names: [12]cstring
	extension_count := 0
	if gpu_markers_wanted(ctx) {
		extension_names[extension_count] = vulkan.AMD_BUFFER_MARKER_EXTENSION_NAME
		extension_count += 1
	}
	if ctx.caps.memory_budget_supported {
		extension_names[extension_count] = vulkan.EXT_MEMORY_BUDGET_EXTENSION_NAME
		extension_count += 1
	}
	when tracy.ENABLED {
		if ctx.trace.pipeline_executable_info {
			extension_names[extension_count] = vulkan.KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
			extension_count += 1
		}
	}
	calibrated_extension: cstring
	switch {
	case device_extension_supported(ctx.physical_device, vulkan.KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME):
		calibrated_extension = vulkan.KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME
	case device_extension_supported(ctx.physical_device, vulkan.EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME):
		calibrated_extension = vulkan.EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME
	}
	if calibrated_extension != nil {
		extension_names[extension_count] = calibrated_extension
		extension_count += 1
	}

	features := vulkan.PhysicalDeviceVulkan12Features {
		sType                      = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		subgroupBroadcastDynamicId = b32(ctx.caps.subgroup_broadcast_dynamic_id),
		timelineSemaphore          = b32(ctx.caps.timeline_semaphore),
		hostQueryReset             = b32(ctx.caps.host_query_reset),
		scalarBlockLayout          = b32(ctx.caps.scalar_block_layout),
		shaderInt8                 = b32(ctx.caps.shader_int8),
		shaderFloat16              = b32(ctx.caps.shader_float16),
	}
	features_11 := vulkan.PhysicalDeviceVulkan11Features {
		sType                         = .PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
		storageBuffer16BitAccess      = b32(ctx.caps.storage_buffer_16bit_access),
		variablePointersStorageBuffer = b32(ctx.caps.variable_pointers_storage_buffer),
		variablePointers              = b32(ctx.caps.variable_pointers),
	}
	features_11.pNext = features.pNext
	features.pNext = &features_11
	executable_features: Pipeline_Executable_Features
	when tracy.ENABLED {
		if ctx.trace.pipeline_executable_info {
			executable_features.sType = .PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR
			executable_features.pipelineExecutableInfo = true
			executable_features.pNext = features_11.pNext
			features_11.pNext = &executable_features
		}
	} else {
		_ = executable_features
	}

	subgroup_control := vulkan.PhysicalDeviceSubgroupSizeControlFeatures {
		sType                = .PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
		subgroupSizeControl  = b32(ctx.caps.subgroup_size_control),
		computeFullSubgroups = b32(ctx.caps.compute_full_subgroups),
	}
	zero_init_wg := vulkan.PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures {
		sType                               = .PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES,
		shaderZeroInitializeWorkgroupMemory = b32(ctx.caps.shader_zero_initialize_workgroup_memory),
	}
	maintenance4_features := vulkan.PhysicalDeviceMaintenance4Features {
		sType        = .PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
		maintenance4 = b32(ctx.caps.maintenance4),
	}
	dot_product_features := vulkan.PhysicalDeviceShaderIntegerDotProductFeatures {
		sType                   = .PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
		shaderIntegerDotProduct = true,
	}
	if ctx.caps.subgroup_size_control || ctx.caps.compute_full_subgroups {
		subgroup_control.pNext = features.pNext
		features.pNext = &subgroup_control
		if !core_13 {
			extension_names[extension_count] = vulkan.EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
			extension_count += 1
		}
	}
	if ctx.caps.shader_integer_dot_product {
		dot_product_features.pNext = features.pNext
		features.pNext = &dot_product_features
		if !core_13 {
			extension_names[extension_count] = vulkan.KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
			extension_count += 1
		}
	}
	if core_13 {
		zero_init_wg.pNext = features.pNext
		maintenance4_features.pNext = &zero_init_wg
		features.pNext = &maintenance4_features
	}

	features_14 := vulkan.PhysicalDeviceVulkan14Features {
		sType                         = .PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
		shaderSubgroupRotate          = b32(ctx.caps.shader_subgroup_rotate),
		shaderSubgroupRotateClustered = b32(ctx.caps.shader_subgroup_rotate_clustered),
		shaderFloatControls2          = b32(ctx.caps.shader_float_controls2),
		shaderExpectAssume            = b32(ctx.caps.shader_expect_assume),
		maintenance5                  = b32(ctx.caps.maintenance5),
		maintenance6                  = b32(ctx.caps.maintenance6),
		pushDescriptor                = b32(ctx.caps.push_descriptor),
	}
	if core_14 {
		features_14.pNext = features.pNext
		features.pNext = &features_14
	} else if ctx.caps.push_descriptor {
		extension_names[extension_count] = vulkan.KHR_PUSH_DESCRIPTOR_EXTENSION_NAME
		extension_count += 1
	}

	expect_assume := vulkan.PhysicalDeviceShaderExpectAssumeFeatures {
		sType              = .PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES,
		shaderExpectAssume = true,
	}
	if !core_14 && ctx.caps.shader_expect_assume {
		expect_assume.pNext = features.pNext
		features.pNext = &expect_assume
		extension_names[extension_count] = vulkan.KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME
		extension_count += 1
	}
	conditional_features := vulkan.PhysicalDeviceConditionalRenderingFeaturesEXT {
		sType                = .PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
		conditionalRendering = true,
	}
	if ctx.caps.conditional_rendering {
		conditional_features.pNext = features.pNext
		features.pNext = &conditional_features
		extension_names[extension_count] = vulkan.EXT_CONDITIONAL_RENDERING_EXTENSION_NAME
		extension_count += 1
	}

	queue_priority_info := vulkan.DeviceQueueGlobalPriorityCreateInfo {
		sType          = .DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO,
		globalPriority = .LOW,
	}
	priority_features := vulkan.PhysicalDeviceGlobalPriorityQueryFeatures {
		sType = .PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES,
	}
	base_extension_count := extension_count
	requested_low := false
	if low_priority {
		supports_low: [MAX_QUEUE_FAMILIES]bool
		priority_extension: cstring
		if core_14 {
			if ctx.caps.global_priority_query {
				supports_low = query_low_priorities(ctx.physical_device)
			}
		} else {
			switch {
			case device_extension_supported(ctx.physical_device, vulkan.KHR_GLOBAL_PRIORITY_EXTENSION_NAME):
				priority_extension = vulkan.KHR_GLOBAL_PRIORITY_EXTENSION_NAME
			case device_extension_supported(ctx.physical_device, vulkan.EXT_GLOBAL_PRIORITY_EXTENSION_NAME) &&
			     device_extension_supported(ctx.physical_device, vulkan.EXT_GLOBAL_PRIORITY_QUERY_EXTENSION_NAME):
				priority_extension = vulkan.EXT_GLOBAL_PRIORITY_EXTENSION_NAME
			}
			if priority_extension != nil {
				supported := vulkan.PhysicalDeviceFeatures2 {
					sType = .PHYSICAL_DEVICE_FEATURES_2,
					pNext = &priority_features,
				}
				vulkan.GetPhysicalDeviceFeatures2(ctx.physical_device, &supported)
				if priority_features.globalPriorityQuery {
					supports_low = query_low_priorities(ctx.physical_device)
				}
			}
		}
		for &info in queue_infos[:queue_count] {
			if supports_low[info.queueFamilyIndex] {
				info.pNext = &queue_priority_info
				requested_low = true
			} else {
				fmt.eprintfln("Vulkan queue family %d does not advertise LOW global priority", info.queueFamilyIndex)
			}
		}
		if requested_low {
			if core_14 {
				features_14.globalPriorityQuery = true
			} else {
				priority_features.pNext = features.pNext
				features.pNext = &priority_features
				extension_names[extension_count] = priority_extension
				extension_count += 1
				if priority_extension == vulkan.EXT_GLOBAL_PRIORITY_EXTENSION_NAME {
					extension_names[extension_count] = vulkan.EXT_GLOBAL_PRIORITY_QUERY_EXTENSION_NAME
					extension_count += 1
				}
			}
		}
	}

	core_features := vulkan.PhysicalDeviceFeatures {
		sparseBinding         = b32(ctx.caps.sparse_buffers),
		sparseResidencyBuffer = b32(ctx.caps.sparse_buffers),
	}
	create_info := vulkan.DeviceCreateInfo {
		sType                   = .DEVICE_CREATE_INFO,
		pNext                   = &features,
		queueCreateInfoCount    = u32(queue_count),
		pQueueCreateInfos       = &queue_infos[0],
		enabledExtensionCount   = u32(extension_count),
		ppEnabledExtensionNames = &extension_names[0],
		pEnabledFeatures        = &core_features,
	}
	result := vulkan.CreateDevice(ctx.physical_device, &create_info, nil, &ctx.device)
	ctx.last_result = result
	if result != .SUCCESS && requested_low {
		for &info in queue_infos[:queue_count] {
			if info.pNext != nil {
				fmt.eprintfln("Vulkan queue family %d dropped LOW global priority after vkCreateDevice returned %v",
					info.queueFamilyIndex, result)
				info.pNext = nil
			}
		}
		if core_14 {
			features_14.globalPriorityQuery = false
		} else {
			create_info.enabledExtensionCount = u32(base_extension_count)
			features.pNext = priority_features.pNext
		}
		result = vulkan.CreateDevice(ctx.physical_device, &create_info, nil, &ctx.device)
		ctx.last_result = result
	}
	if result != .SUCCESS {
		ctx.device = nil
		return .Device_Create_Failed
	}
	vulkan.load_proc_addresses_device(ctx.device)
	switch calibrated_extension {
	case vulkan.KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME:
		ctx.calibrated_timestamp = vulkan.GetCalibratedTimestampsKHR
	case vulkan.EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME:
		ctx.calibrated_timestamp = vulkan.GetCalibratedTimestampsEXT
	}
	if ctx.caps.push_descriptor {
		if core_14 {
			ctx.cmd_push_descriptor_set = vulkan.CmdPushDescriptorSet
		} else {
			ctx.cmd_push_descriptor_set = vulkan.CmdPushDescriptorSetKHR
		}
		ctx.caps.push_descriptor = ctx.cmd_push_descriptor_set != nil
	}

	vulkan.GetDeviceQueue(ctx.device, choice.compute_family, 0, &ctx.queue)
	if choice.has_dedicated_transfer {
		vulkan.GetDeviceQueue(ctx.device, choice.transfer_family, 0, &ctx.transfer_queue)
	} else {
		ctx.transfer_queue = ctx.queue
	}

	return .None
}

@(private)
create_pools :: proc(ctx: ^Compute_Context) -> Vk_Error {
	command_pool_info := vulkan.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.RESET_COMMAND_BUFFER},
		queueFamilyIndex = ctx.compute_family,
	}
	result := vulkan.CreateCommandPool(ctx.device, &command_pool_info, nil, &ctx.command_pool)
	ctx.last_result = result
	if result != .SUCCESS {
		return .Command_Pool_Create_Failed
	}

	if ctx.has_dedicated_transfer {
		transfer_pool_info := vulkan.CommandPoolCreateInfo {
			sType            = .COMMAND_POOL_CREATE_INFO,
			flags            = {.RESET_COMMAND_BUFFER},
			queueFamilyIndex = ctx.transfer_family,
		}
		result = vulkan.CreateCommandPool(ctx.device, &transfer_pool_info, nil, &ctx.transfer_command_pool)
		ctx.last_result = result
		if result != .SUCCESS {
			return .Command_Pool_Create_Failed
		}
	}

	pool_sizes := [2]vulkan.DescriptorPoolSize {
		{type = .STORAGE_BUFFER, descriptorCount = DESCRIPTOR_POOL_STORAGE_BUFFERS},
		{type = .UNIFORM_BUFFER, descriptorCount = DESCRIPTOR_POOL_UNIFORM_BUFFERS},
	}
	descriptor_pool_info := vulkan.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		flags         = {.FREE_DESCRIPTOR_SET},
		maxSets       = DESCRIPTOR_POOL_MAX_SETS,
		poolSizeCount = u32(len(pool_sizes)),
		pPoolSizes    = &pool_sizes[0],
	}
	result = vulkan.CreateDescriptorPool(ctx.device, &descriptor_pool_info, nil, &ctx.descriptor_pool)
	ctx.last_result = result
	if result != .SUCCESS {
		return .Descriptor_Pool_Create_Failed
	}
	return .None
}
