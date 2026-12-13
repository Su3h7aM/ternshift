package vk

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "vendor:vulkan"

// Largest cache file read at init. A bigger file is ignored, and the next save
// replaces it with the driver's current cache.
PIPELINE_CACHE_MAX_BYTES :: 64 << 20

// Setting this environment variable to "1" keeps the pipeline cache in memory.
PIPELINE_CACHE_DISABLE_ENV :: "TERNSHIFT_NO_DISK_CACHE"

// Creates the device's VkPipelineCache, seeded from the cache file for this GPU
// and driver when one is readable. Unreadable or rejected data starts empty.
@(private)
create_pipeline_cache :: proc(ctx: ^Compute_Context) -> Vk_Error {
	if disabled, found := os.lookup_env(PIPELINE_CACHE_DISABLE_ENV, context.temp_allocator); found && disabled == "1" {
		ctx.disk_cache_disabled = true
		return create_pipeline_cache_object(ctx, nil)
	}
	path, path_ok := pipeline_cache_file_path(ctx)
	if !path_ok {
		return create_pipeline_cache_object(ctx, nil)
	}
	ctx.pipeline_cache_path = path

	initial, read_ok := read_pipeline_cache_file(path)
	if !read_ok {
		return create_pipeline_cache_object(ctx, nil)
	}
	defer delete(initial)
	ctx.pipeline_cache_size = len(initial)
	ctx.pipeline_cache_hash = fnv1a_64(initial)
	if create_pipeline_cache_object(ctx, initial) == .None {
		return .None
	}
	// The driver rejected the stored bytes. Start empty; the save step replaces them.
	ctx.pipeline_cache_size = 0
	ctx.pipeline_cache_hash = 0
	return create_pipeline_cache_object(ctx, nil)
}

// Writes the cache back only when pipelines were built this run and the driver's
// bytes differ from what was loaded, so an unchanged cache is never rewritten.
// IO failures are ignored: an unwritable cache directory must not fail teardown.
@(private)
save_pipeline_cache :: proc(ctx: ^Compute_Context) {
	if ctx.pipeline_cache == 0 || ctx.disk_cache_disabled || ctx.pipelines_created == 0 || len(ctx.pipeline_cache_path) == 0 {
		return
	}
	size: int
	result := vulkan.GetPipelineCacheData(ctx.device, ctx.pipeline_cache, &size, nil)
	if result != .SUCCESS || size <= 0 {
		return
	}
	buffer, alloc_err := make([]u8, size)
	if alloc_err != nil {
		return
	}
	defer delete(buffer)
	result = vulkan.GetPipelineCacheData(ctx.device, ctx.pipeline_cache, &size, raw_data(buffer))
	if result != .SUCCESS || size <= 0 || size > len(buffer) {
		return
	}
	data := buffer[:size]
	if size == ctx.pipeline_cache_size && fnv1a_64(data) == ctx.pipeline_cache_hash {
		return
	}
	write_pipeline_cache_file(ctx.pipeline_cache_path, data)
}

// Creates the VkPipelineCache object, seeded with `initial` (which may be empty).
@(private)
create_pipeline_cache_object :: proc(ctx: ^Compute_Context, initial: []u8) -> Vk_Error {
	create_info := vulkan.PipelineCacheCreateInfo {
		sType           = .PIPELINE_CACHE_CREATE_INFO,
		initialDataSize = len(initial),
		pInitialData    = rawptr(raw_data(initial)),
	}
	result := vulkan.CreatePipelineCache(ctx.device, &create_info, nil, &ctx.pipeline_cache)
	ctx.last_result = result
	if result != .SUCCESS {
		ctx.pipeline_cache = 0
		return .Pipeline_Create_Failed
	}
	return .None
}

// Returns `$XDG_CACHE_HOME/ternshift/vk-pipelines-<vendor>-<device>-<driver>.bin`,
// falling back to `$HOME/.cache` when XDG_CACHE_HOME is unset or empty. The
// result is allocated with context.allocator and owned by the caller.
@(private)
pipeline_cache_file_path :: proc(ctx: ^Compute_Context) -> (path: string, ok: bool) {
	root, root_found := os.lookup_env("XDG_CACHE_HOME", context.temp_allocator)
	if !root_found || root == "" {
		home, home_found := os.lookup_env("HOME", context.temp_allocator)
		if !home_found || home == "" {
			return "", false
		}
		cache_home, home_err := filepath.join({home, ".cache"}, context.temp_allocator)
		if home_err != nil {
			return "", false
		}
		root = cache_home
	}
	name := fmt.tprintf(
		"vk-pipelines-%04x-%04x-%08x.bin",
		ctx.caps.vendor_id,
		ctx.caps.device_id,
		ctx.caps.driver_version,
	)
	joined, join_err := filepath.join({root, "ternshift", name}, context.allocator)
	if join_err != nil {
		return "", false
	}
	return joined, true
}

// Reads a cache file no larger than PIPELINE_CACHE_MAX_BYTES. The bytes are
// owned by the caller.
@(private)
read_pipeline_cache_file :: proc(path: string, allocator := context.allocator, checksum := false) -> (data: []u8, ok: bool) {
	file, open_err := os.open(path, {.Read})
	if open_err != nil {
		return nil, false
	}
	defer os.close(file)
	size, size_err := os.file_size(file)
	if size_err != nil || size <= 0 || size > PIPELINE_CACHE_MAX_BYTES {
		return nil, false
	}
	expected: [1]u64
	if checksum {
		header := slice.to_bytes(expected[:])
		count, err := os.read(file, header)
		if err != nil || count != len(header) || size <= size_of(expected) {
			return nil, false
		}
		size -= size_of(expected)
	}
	buffer, alloc_err := make([]u8, int(size), allocator)
	if alloc_err != nil {
		return nil, false
	}
	read_count, read_err := os.read(file, buffer)
	if read_err != nil || read_count != len(buffer) || (checksum && fnv1a_64(buffer) != expected[0]) {
		delete(buffer, allocator)
		return nil, false
	}
	return buffer, true
}

// Writes `data` to a temporary file beside `path`, syncs it and renames it over
// `path`, so a reader never sees a partial cache. On failure the old file stays.
@(private)
write_pipeline_cache_file :: proc(path: string, data: []u8, checksum := false) {
	_ = os.make_directory_all(filepath.dir(path))
	file, open_err := os.create_temp_file(filepath.dir(path), "ternshift-*")
	if open_err != nil {
		return
	}
	temp_path := strings.clone(os.name(file), context.temp_allocator)
	if checksum {
		hash := [1]u64{fnv1a_64(data)}
		count, err := os.write(file, slice.to_bytes(hash[:]))
		if err != nil || count != size_of(hash) {
			os.close(file)
			os.remove(temp_path)
			return
		}
	}
	written, write_err := os.write(file, data)
	sync_err := os.sync(file)
	close_err := os.close(file)
	if write_err != nil || written != len(data) || sync_err != nil || close_err != nil || os.rename(temp_path, path) != nil {
		_ = os.remove(temp_path)
	}
}

// 64-bit FNV-1a, used to detect whether the driver's cache changed.
@(private)
fnv1a_64 :: proc "contextless" (data: []u8) -> u64 {
	hash := u64(0xcbf2_9ce4_8422_2325)
	for value in data {
		hash ~= u64(value)
		hash *= 0x0000_0100_0000_01b3
	}
	return hash
}
