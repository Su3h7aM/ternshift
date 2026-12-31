package main

import "core:fmt"
import "core:time"
import gguf "./gguf"

// command_convert converts a FITQ 2.0 safetensors folder into a GGUF v3 file.
command_convert :: proc(args: []string) {
	options := options_parse(args, []string{"out", "skip-vision", "skip-tables", "alignment", "name"})
	defer options_destroy(&options)
	if len(options.positional) != 1 {
		fail("usage: ternshift convert <fitq2-dir> --out <model.gguf> [--skip-vision] [--skip-tables] [--alignment 32] [--name <name>]")
	}
	model_dir := options.positional[0]
	out_path := option_string(&options, "out", "")
	if out_path == "" {
		fail("convert requires --out <model.gguf>")
	}
	alignment := option_u64(&options, "alignment", gguf.DEFAULT_ALIGNMENT)
	opts := gguf.Fitq_Convert_Options{
		skip_vision = option_flag(&options, "skip-vision"),
		skip_tables = option_flag(&options, "skip-tables"),
		alignment   = alignment,
		name        = option_string(&options, "name", ""),
	}

	started := time.tick_now()
	res, err := gguf.fitq_convert_to_gguf(model_dir, out_path, opts)
	if err != .None {
		if err == .Missing_Shard {
			fail("convert failed: a required shard is missing; --skip-tables skips only role table shards")
		}
		fail(fmt.tprintf("convert failed: %v", err))
	}
	elapsed := time.duration_seconds(time.tick_diff(started, time.tick_now()))
	fmt.printfln(
		"wrote %s: %d tensors, %d kvs, %d MiB payload, %d MiB file (%.2fs)",
		out_path,
		res.tensor_count,
		res.kv_count,
		res.payload_bytes >> 20,
		res.file_bytes >> 20,
		elapsed,
	)
	if res.needs_ngram {
		fmt.println("note: the output needs --ngram <file>")
	}
}
