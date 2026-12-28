package model

import gguf "../gguf"
import tracy "../tracy"
@(require) import vk "../vk"

@(private, disabled = !tracy.ENABLED)
trace_read_bytes :: proc(bytes: u64) {
	when tracy.ENABLED {
		vk.trace_read_bytes(bytes)
	}
}

@(private, disabled = !tracy.ENABLED)
trace_host_copy_bytes :: proc(bytes: u64) {
	when tracy.ENABLED {
		vk.trace_host_copy_bytes(bytes)
	}
}

// Gives a load zone the size of the file that it maps. The pages of the file are
// read later, when the engine reads or uploads the weights.
@(private, disabled = !tracy.ENABLED)
trace_file_bytes :: proc(zone: tracy.Zone, file: ^gguf.File) {
	when tracy.ENABLED {
		if file != nil {
			bytes: u64
			for shard in file.shards {
				bytes += u64(shard.size)
			}
			tracy.zone_bytes(zone, bytes)
		}
	}
}
