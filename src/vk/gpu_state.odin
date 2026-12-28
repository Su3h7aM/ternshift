package vk

@(require) import "core:fmt"
@(require) import "core:os"
@(require) import "core:strconv"
@(require) import "core:strings"
@(require) import "core:sync"
@(require) import "core:time"
@(require) import "vendor:vulkan"
@(require) import "../tracy"

// The hwmon state of the card that the Vulkan device uses. The files are read
// at most one time each second, at a token or submission point outside the
// submission locks.

when tracy.ENABLED {
	@(private)
	GPU_STATE_BYTES :: 512

	@(private)
	GPU_STATE_PERIOD_NS :: i64(1_000_000_000)

	@(private)
	Gpu_State :: struct {
		attempted: bool,
		ready:     bool,
		hwmon:     [GPU_STATE_BYTES]u8,
		hwmon_len: int,
		last_ns:   i64,
	}

	@(private)
	gpu_state: Gpu_State

	@(private)
	gpu_state_hex_file :: proc(path: string) -> (value: u64, ok: bool) {
		file, open_err := os.open(path)
		if open_err != nil {
			return 0, false
		}
		defer os.close(file)
		buffer: [64]u8
		count, read_err := os.read(file, buffer[:])
		if read_err != nil || count <= 0 {
			return 0, false
		}
		digits := 0
		for index in 0 ..< count {
			char := buffer[index]
			digit: u64
			switch {
			case char >= '0' && char <= '9':
				digit = u64(char-'0')
			case char >= 'a' && char <= 'f':
				digit = u64(char-'a')+10
			case char >= 'A' && char <= 'F':
				digit = u64(char-'A')+10
			case char == 'x' || char == 'X':
				continue
			case:
				if digits > 0 {
					return value, true
				}
				continue
			}
			digits += 1
			value = value*16+digit
		}
		return value, digits > 0
	}

	@(private)
	gpu_state_read :: proc(path: string) -> (value: f64, ok: bool) {
		file, open_err := os.open(path)
		if open_err != nil {
			return 0, false
		}
		defer os.close(file)
		buffer: [64]u8
		count, read_err := os.read(file, buffer[:])
		if read_err != nil || count <= 0 {
			return 0, false
		}
		text := strings.trim_space(string(buffer[:count]))
		if text == "" {
			return 0, false
		}
		parsed, parsed_ok := strconv.parse_f64(text)
		return parsed, parsed_ok
	}

	@(private)
	gpu_state_find_hwmon :: proc(device_dir: string, out: []u8) -> (path: string, ok: bool) {
		root_buffer: [GPU_STATE_BYTES + 16]u8
		root := fmt.bprintf(root_buffer[:], "%s/hwmon", device_dir)
		entries, dir_err := os.read_all_directory_by_path(root, context.allocator)
		if dir_err != nil {
			return "", false
		}
		defer {
			for entry in entries {
				os.file_info_delete(entry, context.allocator)
			}
			delete(entries, context.allocator)
		}
		for entry in entries {
			if !strings.has_prefix(entry.name, "hwmon") {
				continue
			}
			built := fmt.bprintf(out, "%s/%s", root, entry.name)
			if len(built) > 0 {
				return built, true
			}
		}
		return "", false
	}

	@(private)
	gpu_state_pci_dir :: proc(ctx: ^Compute_Context, out: []u8) -> (path: string, ok: bool) {
		info := vulkan.PhysicalDevicePCIBusInfoPropertiesEXT {
			sType = .PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
		}
		properties := vulkan.PhysicalDeviceProperties2 {
			sType = .PHYSICAL_DEVICE_PROPERTIES_2,
			pNext = &info,
		}
		vulkan.GetPhysicalDeviceProperties2(ctx.physical_device, &properties)
		if info.pciDomain == 0 && info.pciBus == 0 && info.pciDevice == 0 && info.pciFunction == 0 {
			return "", false
		}
		built := fmt.bprintf(out, "/sys/bus/pci/devices/%04x:%02x:%02x.%x", info.pciDomain, info.pciBus, info.pciDevice, info.pciFunction)
		if !os.exists(built) {
			return "", false
		}
		return built, true
	}

	@(private)
	gpu_state_card_dir :: proc(ctx: ^Compute_Context, out: []u8) -> (path: string, ok: bool) {
		entries, dir_err := os.read_all_directory_by_path("/sys/class/drm", context.allocator)
		if dir_err != nil {
			return "", false
		}
		defer {
			for entry in entries {
				os.file_info_delete(entry, context.allocator)
			}
			delete(entries, context.allocator)
		}
		scratch: [256]u8
		hex_buffer: [256]u8
		vendor_id, device_id := device_pci_ids(ctx)
		matches := 0
		for entry in entries {
			if !strings.has_prefix(entry.name, "card") || len(entry.name) <= 4 || entry.name[4] < '0' || entry.name[4] > '9' {
				continue
			}
			device_dir := fmt.bprintf(scratch[:], "/sys/class/drm/%s/device", entry.name)
			vendor, vendor_ok := gpu_state_hex_file(fmt.bprintf(hex_buffer[:], "%s/vendor", device_dir))
			device, device_ok := gpu_state_hex_file(fmt.bprintf(hex_buffer[:], "%s/device", device_dir))
			if !vendor_ok || !device_ok || u32(vendor) != vendor_id || u32(device) != device_id {
				continue
			}
			matches += 1
			if matches > 1 {
				return "", false
			}
			copy(out, transmute([]u8)device_dir)
			path = string(out[:len(device_dir)])
			ok = true
		}
		return path, ok && matches == 1
	}
}

@(disabled = !tracy.ENABLED)
gpu_state_configure :: proc(ctx: ^Compute_Context) {
	when tracy.ENABLED {
		if ctx == nil || ctx.physical_device == nil || gpu_state.attempted {
			return
		}
		gpu_state.attempted = true
		device_buffer: [256]u8
		device_dir: string
		device_ok: bool
		if device_extension_supported(ctx.physical_device, vulkan.EXT_PCI_BUS_INFO_EXTENSION_NAME) {
			device_dir, device_ok = gpu_state_pci_dir(ctx, device_buffer[:])
		}
		if !device_ok {
			device_dir, device_ok = gpu_state_card_dir(ctx, device_buffer[:])
		}
		if !device_ok {
			return
		}
		hwmon_dir, hwmon_ok := gpu_state_find_hwmon(device_dir, gpu_state.hwmon[:])
		if !hwmon_ok || len(hwmon_dir) > len(gpu_state.hwmon) {
			return
		}
		gpu_state.hwmon_len = len(hwmon_dir)
		gpu_state.ready = true
	}
}

@(disabled = !tracy.ENABLED)
gpu_state_sample :: proc(ctx: ^Compute_Context = nil) {
	when tracy.ENABLED {
		if !tracy.connected() {
			return
		}
		if !gpu_state.attempted {
			gpu_state_configure(ctx)
		}
		if !gpu_state.ready {
			return
		}
		now := time.tick_now()._nsec
		last := sync.atomic_load(&gpu_state.last_ns)
		if last != 0 && now-last < GPU_STATE_PERIOD_NS {
			return
		}
		if _, first := sync.atomic_compare_exchange_strong(&gpu_state.last_ns, last, now); !first {
			return
		}
		dir := string(gpu_state.hwmon[:gpu_state.hwmon_len])
		path: [GPU_STATE_BYTES + 32]u8
		if value, ok := gpu_state_read(fmt.bprintf(path[:], "%s/freq1_input", dir)); ok && value > 0 {
			tracy.plot("gpu.clock_mhz", value/1e6)
		}
		if value, ok := gpu_state_read(fmt.bprintf(path[:], "%s/freq2_input", dir)); ok && value > 0 {
			tracy.plot("gpu.mem_clock_mhz", value/1e6)
		}
		if value, ok := gpu_state_read(fmt.bprintf(path[:], "%s/temp1_input", dir)); ok {
			tracy.plot("gpu.temp_c", value/1e3)
		}
		if power, power_ok := gpu_state_read(fmt.bprintf(path[:], "%s/power1_average", dir)); power_ok {
			tracy.plot("gpu.power_w", power/1e6)
		} else if power_input, input_ok := gpu_state_read(fmt.bprintf(path[:], "%s/power1_input", dir)); input_ok {
			tracy.plot("gpu.power_w", power_input/1e6)
		}
	}
}
