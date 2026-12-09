// ternshift runs LFM3 and Qwen4 models on the CPU or on a Vulkan device: a GGUF
// model in, tokens and logits out.
//
// Every subcommand takes the model path first, then keyword options. The
// reporting subcommands (`run`, `perplexity`, `bench`) write throughput and
// memory numbers to stderr and keep stdout for the token stream.
package main

import "core:fmt"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:testing"
import model "./model"

// VERSION is the reported CLI version.
VERSION :: "0.2.0"

// PREFILL_CHUNK bounds one prompt-processing batch on the CPU. It also caps
// `cpu.Scratch` rows, which keeps the quantization workspace at a few tens of
// MiB while still giving the batched matrix products enough rows to amortize a
// weight sweep. A balanced Vulkan run slices prefill below this so one
// non-preemptible dispatch cannot starve the compositor.
PREFILL_CHUNK :: 512

// FULL_CTX is the decode budget when a command does not measure a context.
DEFAULT_CTX :: 2048

main :: proc() {
	args := os.args
	if len(args) < 2 {
		usage(os.stderr)
		os.exit(1)
	}
	command := args[1]
	rest := args[2:]
	switch command {
	case "inspect":
		command_inspect(rest)
	case "tokenize":
		command_tokenize(rest)
	case "run":
		command_run(rest)
	case "dump-logits":
		command_dump_logits(rest)
	case "perplexity":
		command_perplexity(rest)
	case "bench":
		command_bench(rest)
	case "quant-bench":
		os.exit(cmd_quant_bench(rest))
	case "help", "--help", "-h":
		usage(os.stdout)
	case "version", "--version":
		fmt.printfln("ternshift %s", VERSION)
	case:
		fmt.eprintfln("ternshift: unknown command %q", command)
		usage(os.stderr)
		os.exit(1)
	}
}

// usage writes the command summary to `stream`.
usage :: proc(stream: ^os.File) {
	fmt.fprintf(
		stream,
		`ternshift %s - LFM3 and Qwen4 inference on the CPU or Vulkan

usage:
  ternshift inspect <model.gguf>
  ternshift tokenize <model.gguf> <text>
  ternshift run <model.gguf> --prompt <text> [--max-tokens 64] [--temp 0]
      [--top-k 50] [--top-p 1.0] [--repeat-penalty 1.0] [--seed 1]
      [--threads N] [--ctx 2048] [--device auto] [--profile balanced]
      [--profile-vk] [--chat [--system <text>]]
  ternshift dump-logits <model.gguf> --tokens <id1,id2,...> --out <logits.bin>
      [--threads N] [--device auto] [--profile balanced] [--profile-vk]
  ternshift perplexity <model.gguf> --file <corpus.txt> [--ctx 512] [--chunks 3]
      [--threads N] [--device auto] [--profile performance] [--profile-vk]
  ternshift bench <model.gguf> [--pp 512] [--tg 128] [--threads N] [--reps 3]
      [--device auto] [--profile performance] [--profile-vk]
  ternshift quant-bench [--device auto|vk|cpu] [--threads N] [--iters 20]
      [--shape-rows 4096] [--shape-cols 2048] [--expert-rows 512]
      [--profile balanced] [--json]

models:
  The GGUF general.architecture picks the engine. LFM3 runs on the CPU or the
  whole-model Vulkan executor. Qwen4 (35B-A3B) runs through the hybrid CPU+Vulkan
  MoE executor in run, bench, dump-logits and perplexity; pass the first shard of a split
  model (<name>-00001-of-00002.gguf) and the sibling shards open with it.

options:
  --device auto|vk|cpu picks the backend. auto uses Vulkan when it initializes
      and falls back to the CPU; vk fails instead of falling back.
  --profile balanced|performance picks how the run coexists with the machine.
      balanced (default) uses every physical core but asks for SCHED_BATCH at
      nice +5, low I/O priority, a low Vulkan queue priority and short prefill
      submissions, so a browser and the compositor stay responsive.
      performance takes the machine for the run; benchmarks use it.
  --threads N sets the worker count; the default is every physical core.
  --profile-vk prints a per-op GPU timing table for the Vulkan backend.
  quant-bench needs no model file: it synthesizes every weight format in
      memory and prints a per-device table plus a quant recipe for this
      machine. --json emits the same measurements as JSON.
  --chat wraps --prompt as one ChatML user turn and opens the assistant turn;
      --system <text> adds a system turn before it. Generation stops at
      <|im_end|> or EOS. The template is hardcoded: one turn, no history, no
      Jinja, and no control over Qwen4 thinking blocks.
  --temp 0 selects greedy sampling and disables every other filter.
  --ctx is the decode budget; prompt and generated tokens must fit inside it.
`,
		VERSION,
	)
}

// MAX_THREADS bounds an explicit --threads. The pool creates one OS thread per
// worker, so a typo must fail before anything is allocated.
MAX_THREADS :: 1024

// OPTION_FLAGS names the options that take no value: their presence alone
// means true, and an explicit `=0`/`=false` turns them off.
OPTION_FLAGS :: []string{"profile-vk", "chat"}

// Options is a parsed command line: the positional arguments in order and the
// named `--key value` pairs. A flag is stored with the value "1".
Options :: struct {
	positional: [dynamic]string,
	named:      map[string]string,
	allocator:  mem.Allocator,
}

// options_parse splits `args` into positional arguments and `--name value` (or
// `--name=value`) pairs. Every named option must appear in `allowed`, so a typo
// fails instead of silently falling back to a default.
options_parse :: proc(args: []string, allowed: []string) -> Options {
	options := Options {
		allocator = context.allocator,
	}
	options.positional = make([dynamic]string, context.allocator)
	options.named = make(map[string]string, context.allocator)

	index := 0
	for index < len(args) {
		argument := args[index]
		index += 1
		if !strings.has_prefix(argument, "--") {
			append(&options.positional, argument)
			continue
		}
		name := argument[2:]
		value := ""
		has_value := false
		if separator := strings.index_byte(name, '='); separator >= 0 {
			value = name[separator + 1:]
			name = name[:separator]
			has_value = true
		}
		if !slice.contains(allowed, name) {
			fail(fmt.tprintf("unknown option --%s", name))
		}
		if slice.contains(OPTION_FLAGS, name) {
			if !has_value {
				value = "1"
			} else {
				value = option_bool_value(name, value)
			}
		} else if !has_value {
			if index >= len(args) {
				fail(fmt.tprintf("option --%s needs a value", name))
			}
			value = args[index]
			index += 1
		}
		options.named[name] = value
	}
	return options
}

// options_destroy releases the parser storage.
options_destroy :: proc(options: ^Options) {
	delete(options.positional)
	delete(options.named)
	options^ = {}
}

// option_string returns the value of `name`, or `fallback` when absent.
option_string :: proc(options: ^Options, name, fallback: string) -> string {
	value, found := options.named[name]
	if !found {
		return fallback
	}
	return value
}

// option_bool_value normalizes the explicit value of a no-value flag. `--chat`
// alone is true; `--chat=1`, `=true`, `=yes` and `=on` are true while
// `--chat=0`, `=false`, `=no` and `=off` are false. Anything else fails, so a
// typo cannot silently switch a mode on.
@(private = "file")
option_bool_value :: proc(name, value: string) -> string {
	switch {
	case value == "1", strings.equal_fold(value, "true"), strings.equal_fold(value, "yes"), strings.equal_fold(value, "on"):
		return "1"
	case value == "0", strings.equal_fold(value, "false"), strings.equal_fold(value, "no"), strings.equal_fold(value, "off"):
		return "0"
	}
	fail(fmt.tprintf("option --%s needs 1/0, true/false, yes/no or on/off, got %q", name, value))
}

// option_flag reports whether a no-value flag such as `--profile-vk` was given.
// An explicit `=0` or `=false` turns it off.
option_flag :: proc(options: ^Options, name: string) -> bool {
	value, found := options.named[name]
	return found && value != "0"
}

// option_int returns an integer option, or `fallback` when absent.
option_int :: proc(options: ^Options, name: string, fallback: int) -> int {
	value, found := options.named[name]
	if !found {
		return fallback
	}
	parsed, ok := strconv.parse_int(value)
	if !ok {
		fail(fmt.tprintf("option --%s needs an integer, got %q", name, value))
	}
	return parsed
}

// option_f32 returns a floating point option, or `fallback` when absent.
option_f32 :: proc(options: ^Options, name: string, fallback: f32) -> f32 {
	value, found := options.named[name]
	if !found {
		return fallback
	}
	parsed, ok := strconv.parse_f32(value)
	if !ok {
		fail(fmt.tprintf("option --%s needs a number, got %q", name, value))
	}
	return parsed
}

// option_u64 returns an unsigned option, or `fallback` when absent.
option_u64 :: proc(options: ^Options, name: string, fallback: u64) -> u64 {
	value, found := options.named[name]
	if !found {
		return fallback
	}
	parsed, ok := strconv.parse_u64(value)
	if !ok {
		fail(fmt.tprintf("option --%s needs an unsigned integer, got %q", name, value))
	}
	return parsed
}

// threads_in_range reports whether an explicit worker count can be handed to a
// thread pool.
threads_in_range :: proc(threads: int) -> bool {
	return threads >= 0 && threads <= MAX_THREADS
}

// option_threads reads --threads and rejects a count outside the pool's bounds.
// Zero means the execution profile's own count (every physical core).
option_threads :: proc(options: ^Options) -> int {
	threads := option_int(options, "threads", 0)
	if !threads_in_range(threads) {
		fail(fmt.tprintf("option --threads must be between 0 and %d, got %d", MAX_THREADS, threads))
	}
	return threads
}

// model_path takes the first positional argument as the model file.
model_path :: proc(options: ^Options) -> string {
	if len(options.positional) == 0 {
		fail("this command needs a GGUF model path")
	}
	return options.positional[0]
}

// fail reports a usage or runtime error and exits with status 1.
fail :: proc(message: string) -> ! {
	fmt.eprintfln("ternshift: %s", message)
	os.exit(1)
}

@(test)
options_split_positional_and_named :: proc(t: ^testing.T) {
	allowed := []string{"prompt", "max-tokens", "temp"}
	options := options_parse(
		[]string{"model.gguf", "--prompt", "ola mundo", "--max-tokens=8", "--temp", "0.5"},
		allowed,
	)
	defer options_destroy(&options)

	testing.expect_value(t, len(options.positional), 1)
	testing.expect_value(t, options.positional[0], "model.gguf")
	testing.expect_value(t, option_string(&options, "prompt", ""), "ola mundo")
	testing.expect_value(t, option_int(&options, "max-tokens", 64), 8)
	testing.expect_value(t, option_int(&options, "threads", 8), 8)
	testing.expect(t, option_f32(&options, "temp", 1) == 0.5)
}

@(test)
options_flag_takes_no_value :: proc(t: ^testing.T) {
	allowed := []string{"device", "profile-vk"}
	options := options_parse([]string{"model.gguf", "--profile-vk", "--device", "vk"}, allowed)
	defer options_destroy(&options)

	testing.expect_value(t, len(options.positional), 1)
	testing.expect(t, option_flag(&options, "profile-vk"))
	testing.expect_value(t, option_string(&options, "device", "auto"), "vk")
}

@(test)
options_flag_explicit_value_is_parsed_as_a_bool :: proc(t: ^testing.T) {
	allowed := []string{"chat", "profile-vk"}
	cases := [?]struct {
		args: []string,
		chat: bool,
		vk:   bool,
	}{
		{[]string{"--chat"}, true, false},
		{[]string{"--chat=1"}, true, false},
		{[]string{"--chat=0", "--profile-vk"}, false, true},
		{[]string{"--chat=false", "--profile-vk=0"}, false, false},
		{[]string{"--chat=TRUE", "--profile-vk=on"}, true, true},
	}
	for c in cases {
		options := options_parse(c.args, allowed)
		defer options_destroy(&options)
		testing.expect_value(t, option_flag(&options, "chat"), c.chat)
		testing.expect_value(t, option_flag(&options, "profile-vk"), c.vk)
	}

	testing.expect_value(t, option_bool_value("chat", "no"), "0")
	testing.expect_value(t, option_bool_value("chat", "Yes"), "1")
}

@(test)
threads_option_rejects_out_of_range_counts :: proc(t: ^testing.T) {
	testing.expect(t, threads_in_range(0), "zero means the profile's own count")
	testing.expect(t, threads_in_range(1))
	testing.expect(t, threads_in_range(MAX_THREADS))
	testing.expect(t, !threads_in_range(-1), "a negative worker count is invalid")
	testing.expect(t, !threads_in_range(MAX_THREADS + 1), "a huge worker count is a typo")

	options := options_parse([]string{"model.gguf", "--threads", "6"}, []string{"threads"})
	defer options_destroy(&options)
	testing.expect_value(t, option_threads(&options), 6)
}

@(test)
options_keep_repeated_positional_order :: proc(t: ^testing.T) {
	options := options_parse([]string{"a", "--temp", "0", "b"}, []string{"temp"})
	defer options_destroy(&options)
	testing.expect_value(t, len(options.positional), 2)
	testing.expect_value(t, options.positional[0], "a")
	testing.expect_value(t, options.positional[1], "b")
}

@(test)
options_profile_defaults_to_balanced :: proc(t: ^testing.T) {
	options := options_parse([]string{"model.gguf"}, []string{"profile"})
	defer options_destroy(&options)
	testing.expect_value(t, option_profile(&options), model.Execution_Profile.Balanced)

	options.named["profile"] = "performance"
	testing.expect_value(t, option_profile(&options), model.Execution_Profile.Performance)

	options.named["profile"] = "balanced"
	testing.expect_value(t, option_profile(&options), model.Execution_Profile.Balanced)
}

@(test)
options_quant_bench_accepts_its_documented_set :: proc(t: ^testing.T) {
	// The usage line promises these options; parsing them with the exact
	// QUANT_BENCH_OPTIONS set fails on any drift between the two.
	options := options_parse(
		[]string{
			"--device",
			"cpu",
			"--threads",
			"4",
			"--iters",
			"3",
			"--shape-rows",
			"512",
			"--shape-cols",
			"1024",
			"--expert-rows",
			"64",
			"--profile",
			"performance",
		},
		QUANT_BENCH_OPTIONS,
	)
	defer options_destroy(&options)

	testing.expect_value(t, len(options.positional), 0)
	testing.expect_value(t, option_device(&options), Device.Cpu)
	testing.expect_value(t, option_profile(&options), model.Execution_Profile.Performance)
	testing.expect_value(t, option_int(&options, "threads", 0), 4)
	testing.expect_value(t, option_int(&options, "iters", 20), 3)
	testing.expect_value(t, option_int(&options, "shape-rows", 4096), 512)
	testing.expect_value(t, option_int(&options, "shape-cols", 2048), 1024)
	testing.expect_value(t, option_int(&options, "expert-rows", 512), 64)
}

@(test)
session_prefill_chunk_slices_only_balanced_vulkan :: proc(t: ^testing.T) {
	cpu := Session{gpu_submit_tokens = model.BALANCED_GPU_SUBMIT_TOKENS}
	testing.expect_value(t, session_prefill_chunk(&cpu), PREFILL_CHUNK)

	engine := new(Lfm3_Vk_Engine)
	defer free(engine)
	vk_session := Session{engine = engine, gpu_submit_tokens = model.BALANCED_GPU_SUBMIT_TOKENS}
	testing.expect_value(t, session_prefill_chunk(&vk_session), model.BALANCED_GPU_SUBMIT_TOKENS)

	vk_session.gpu_submit_tokens = 0
	testing.expect_value(t, session_prefill_chunk(&vk_session), PREFILL_CHUNK)
}
