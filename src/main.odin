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
import model "./model"
@(require) import "tracy"
import "vk"

// VERSION is the release date, YY.MM.DD, with a letter for a second release on the
// same day. `mise run version` sets it.
VERSION :: "26.12.29"

// PREFILL_CHUNK bounds one prompt-processing batch on the CPU. It also caps
// `cpu.Scratch` rows, which keeps the quantization workspace at a few tens of
// MiB while still giving the batched matrix products enough rows to amortize a
// weight sweep. A Vulkan run slices prefill below this so one
// non-preemptible dispatch cannot starve the compositor.
PREFILL_CHUNK :: 512

// FULL_CTX is the decode budget when a command does not measure a context.
DEFAULT_CTX :: 2048

main :: proc() {
	when tracy.ENABLED {
		tracy.thread_name("main")
	}
	args := os.args
	if len(args) < 2 {
		usage(os.stderr)
		os.exit(1)
	}
	command := args[1]
	rest := args[2:]
	if accuracy_argument_given(rest) && !command_accepts_accuracy(command) {
		fail(fmt.tprintf("--accuracy is not valid for %s", command))
	}
	if vk_queue_argument_given(rest) && !command_accepts_vk_queue(command) {
		fail(fmt.tprintf("--vk-queue is not valid for %s", command))
	}
	when tracy.ENABLED && ODIN_OS == .Linux {
		if command == "tier-bench" {
			tracy.exit(cmd_tier_bench(rest))
		}
	}
	switch command {
	case "devices":
		if len(rest) != 0 {
			fail("usage: ternshift devices")
		}
		ctx: vk.Compute_Context
		if err := vk.vk_init(&ctx); err != .None {
			fail(vk.vk_error_string(err))
		}
		defer vk.vk_destroy(&ctx)
		vk.print_device_caps(&ctx, os.stdout)
	case "inspect":
		command_inspect(rest)
	case "convert":
		command_convert(rest)
	case "tokenize":
		command_tokenize(rest)
	case "run":
		command_run(rest)
	case "speak":
		command_speak(rest)
	case "serve":
		command_serve(rest)
	case "infer-batch":
		command_infer_batch(rest)
	case "dump-logits":
		command_dump_logits(rest)
	case "perplexity":
		command_perplexity(rest)
	case "bench":
		tracy.exit(command_bench(rest))
	case "help", "--help", "-h":
		usage(os.stdout)
	case "version", "--version":
		fmt.printfln("ternshift %s", VERSION)
	case:
		fmt.eprintfln("ternshift: unknown command %q", command)
		usage(os.stderr)
		os.exit(1)
	}
	tracy.end(0)
}

// usage writes the command summary to `stream`.
usage :: proc(stream: ^os.File) {
	fmt.fprintf(
		stream,
		`ternshift %s - LFM3, Qwen4 and Inkling2 inference

usage:
  ternshift devices
  ternshift inspect <model.gguf> [--ngram <file.gguf>]
  ternshift convert <fitq2-dir> --out <model.gguf> [--skip-vision] [--skip-tables]
      [--alignment 32] [--name <name>]
  ternshift tokenize <model.gguf> <text> [--ngram <file.gguf>]
  ternshift speak <model.gguf> --prompt <text> --out <file.wav> --mmproj <path>
      [--voice female|male] [--lang en] [--mixed] [--seed 42] [--max-tokens 150]
      [--system <text>] [--threads N] [--ctx 2048] [--device auto]
      LFM3-Audio text-to-speech: renders the model's TTS prompt (or with
      --mixed an interleaved text+audio response, printing text to stdout) and
      writes 24 kHz mono PCM16 WAV to --out. Needs --mmproj; the backbone runs
      on Vulkan when available (--device auto) or the CPU.
  ternshift run <model.gguf> --prompt <text> [--max-tokens 64] [--temp 0]
      [--lora <adapter.gguf>]
      [--ngram <file.gguf>] [--mmproj <path>] [--image <path>]...
      Repeat --image in prompt order. Images require Qwen4, Inkling-2 or LFM3-VL and --mmproj.
      [--audio <file.wav>]...  LFM3-Audio clips (needs --mmproj; Vulkan or CPU);
      each <|audio|> in the prompt takes one clip, else they go in front.
      [--top-k 50] [--top-p 1.0] [--repeat-penalty 1.0] [--seed 1]
      [--threads N] [--ctx 2048] [--device auto] [--prio low]
      [--accuracy exact|fast] [--mtp N] [--draft N | --draft-model <path> [--draft-steps N | --draft-tree N]] [--chat [--system <text>]]
      [--freeze-residency]
      [--slab-limit N]
      [--token-ids <path>]  Write generated token IDs, including any stop token, as JSON
  ternshift serve <model.gguf> [--host 127.0.0.1] [--port 9931] [--ctx 8192]
      [--alias <name>] [--api-key <key>] [--lora <adapter.gguf>]
      [--ngram <file.gguf>] [--mmproj <path>]
      --mmproj enables Qwen4, Inkling-2 or LFM3-VL chat images from inline data:image/ URLs.
      [--temp 0.8] [--top-k 40] [--top-p 0.95] [--repeat-penalty 1.0] [--seed N]
      [--threads N] [--device auto] [--prio low] [--accuracy exact|fast]
      [--kv-cache-ram-mib N] [--kv-cache-disk-mib N]
      [--slab-limit N] [--mtp N] [--draft N | --draft-model <path> [--draft-tree N]] [--spec-gate / --no-spec-gate]
      [--adaptive-depth] [--reserve-mtp] [--mtp-active N] [--mtp-resident N]
      --mtp/--draft/--draft-model arm verified speculation (Qwen4 MTP / n-gram,
      LFM3-DFlash2) for both greedy and sampled requests.
      Serve the OpenAI chat and completion APIs over HTTP (see serve below).
  ternshift serve --models-dir <dir> [--models-preset <file.ini>] [--models-max 1]
      [--no-models-autoload] [--host 127.0.0.1] [--port 9931] [--api-key <key>]
      Router: list the models of a directory, start each on demand as its own
      instance and forward requests to the model they name (see serve below).
      Every other serve option is passed on to the instances.
  ternshift infer-batch <model.gguf> --file <requests.jsonl> [--ctx 2048]
      [--ngram <file.gguf>] [--threads N] [--device auto] [--prio low]
      [--accuracy exact|fast] [--draft N]
      Score single-token continuations or generate greedily for each JSONL request.
  ternshift dump-logits <model.gguf> --tokens <id1,id2,...> --out <logits.bin>
      [--ngram <file.gguf>]
      [--threads N] [--device auto] [--prio low]
      [--accuracy exact|fast]
  ternshift perplexity <model.gguf> --file <corpus.txt> [--ctx 512] [--chunks 3]
      [--ngram <file.gguf>]
      [--threads N] [--device auto] [--prio high]
      [--accuracy exact|fast]
      [--freeze-residency] [--save-logits <ref.bin> | --kld <ref.bin>]
      --save-logits stores each scored row's top-64 log-probs as a reference;
      --kld scores this run against one: KLD mean/p99/max, top-1 agreement,
      non-finite rows. Same --ctx, --chunks and corpus as the reference.
  ternshift bench <model.gguf> [--pp 512] [--tg 128] [--threads N] [--reps 3]
      [--ngram <file.gguf>]
      [--file <corpus.txt>] [--slab-limit N]
      [--device auto] [--prio high] [--accuracy exact|fast]
      [--mtp N] [--draft N | --draft-model <path> [--draft-steps N | --draft-tree N]]
      [--spec-gate=off] [--adaptive-depth] [--reserve-mtp]
      [--freeze-residency] [--mtp-resident N] [--mtp-active N]
  ternshift bench --quants [--formats LIST] [--device auto|vk|cpu] [--threads N]
      [--iters 20] [--shape-rows 4096] [--shape-cols 2048] [--expert-rows 512]
      [--prio high] [--json]

models:
  The GGUF general.architecture picks the engine. LFM3 runs on the CPU or the
  whole-model Vulkan executor. Qwen4 (35B-A3B) runs through the hybrid CPU+Vulkan
  MoE executor in run, bench, dump-logits and perplexity; pass the first shard of a split
  model (<name>-00001-of-00002.gguf) and the sibling shards open with it.
  Inkling2 and Inkling2 Loop support --device auto, --device vk and --device cpu.
      The CPU cache and rollback buffers are limited to 8 GiB per model.
  --draft-model <path> uses an Inkling2 DSpark DFlash GGUF (greedy CPU or
      Vulkan in run and bench) or an LFM3-DFlash2 GGUF (greedy and sampled
      tree speculation on CPU or Vulkan in run, Vulkan in serve).
      Incompatible with --draft and --mtp.
      Bench reports accepted/drafted tokens and acceptance per timed repetition.
  --draft-tree N sizes the LFM3-DFlash2 draft tree per round (1..%d,
      default %d). Requires --draft-model.
  --draft-steps N caps each --draft-model round at N drafted tokens (1..7,
      default 7). The draft block still runs whole, so the N tokens are the
      first N of the full draft; the trunk verifies N+1 tokens, which routes
      fewer unique MoE experts per layer.

options:
  --lora <adapter.gguf> applies one GGUF LoRA adapter (general.type=adapter,
      adapter.type=lora) to an LFM3 or Qwen4 model on the selected CPU or
      Vulkan backend. CPU adapters accept every operand dtype with an exact
      dense F32 decoder, including F32, F16, BF16, Q4_K and Q8_0. Vulkan
      adapters accept F32, F16, BF16, Q4_K and Q8_0 operands (quantized rows
      must contain whole device blocks) and need VK_KHR_push_descriptor.
      LFM3 supports output.weight and its attention, dense FFN and ShortConv
      projection mappings. Vulkan Qwen4 supports 23 dense per-block targets
      (attn_qkv_gate/ssm_beta_alpha/ssm_out on recurrent blocks; attn_q/k/v/
      attn_output/indexer.q_proj/indexer.k_proj on attention blocks; ple_key/
      ple_value; ffn_gate/up/down_shexp; router ffn_gate_inp; and HC
      hc_attn/ffn_down, _inject, _down_inject and _up), canonical rank-3 routed
      experts (ffn_gate/up/down_exps on trunk blocks), output.weight,
      output_hc_down/up, and the three MTP head projections (nextn.eh_proj,
      nextn.hc_head_down/up) when the base declares an MTP draft block. It
      needs the GPU dense trunk (and the GPU shared expert on blocks with
      shared-expert targets), and rejects the shared-expert gate, packed or
      non-canonical routed-expert layouts, norms, convolutions, state
      parameters, embeddings, conflicting split/fused HC targets and other
      MTP-block targets. Invalid targets, executor modes or GPU operands fail
      without falling back from Vulkan to the CPU. run keeps it for the
      process lifetime. serve also exposes GET, POST and DELETE
      /lora-adapters to list, load/replace ({{"path":"...","scale":1.0}}) or
      unload the adapter on the current backend between prompts; scale must be
      finite and positive, a failed load/replacement/unload keeps the old
      adapter, backend and cached state, and a successful swap quiesces Vulkan,
      drops pre-recorded decode/verify slots and invalidates KV/prefix/
      checkpoint state.
  --ngram <file.gguf> supplies the second shard of a two-shard Qwen4 model
      explicitly. Pass the trunk as the model path. The two paths can have
      independent names and live in different directories.
      Example: ternshift inspect ./trunk.gguf --ngram ./tables/ngram.gguf
  --device auto|vk|cpu picks the backend. auto uses Vulkan when it initializes
      and falls back to the CPU; vk fails instead of falling back.
  --vk-queue compute|graphics picks which Vulkan queue family runs compute.
      compute (default) prefers a dedicated compute-only queue when available
      so workloads avoid competing with the desktop compositor, falling back
      to a universal graphics+compute queue if none exists. graphics prefers
      a universal graphics+compute queue.
  --prio low|high picks who goes first when other programs want the machine.
      low (default) asks for SCHED_BATCH at nice +5, low I/O priority, a low
      Vulkan queue priority and short GPU submissions, so a browser and the
      compositor stay responsive. high keeps the default priorities and uses
      longer submissions; it is the default of the benchmark commands. The
      memory use and all other behavior are the same.
  --accuracy exact|fast picks how the Qwen4 hybrid executor routes tokens.
      exact (default) uses F32 gate weights. fast uses Q8_0 gate weights in
      Vulkan decode, prefill and speculative decoding when the tables fit in
      VRAM, and Q8_0 host routing otherwise. Q8_0 tables are about one quarter
      the size of F32 tables and may change the selected experts. Other models
      and the CPU backend ignore this option.
      TERNSHIFT_QWEN4_GPU_ROUTER=0 forces the hybrid router onto the host.
  --threads N sets the worker count; the default is every physical core.
  --vram-limit-mib N simulates total VRAM before the reserves and caps
    device-local allocations. --ram-limit-mib N limits the available RAM
    estimate, not process RSS. Both default to 0 (no simulation) for
    run, dump-logits, perplexity and bench.
  --cache-type-k <type> and --cache-type-v <type> set key and value cache
      precision independently for run (including chat), serve, infer-batch,
      dump-logits, perplexity and bench. Types are case-insensitive.
      LFM3 supports f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1 and iq4_nl
      on both backends (defaults: f32 on the CPU, f16 on Vulkan); block types
      need a head size that is a multiple of 32. Qwen4 supports only f16.
      Inkling2 supports f16 (default), f32, q8_0 and q4_0 on Vulkan and
      only f32 on CPU. Block types require head sizes divisible by 32.
  --kv-ram keeps the Qwen4 Vulkan KV cache in system memory and gives its VRAM
      to the experts, for long contexts. The commands with --cache-type-k take
      it. The GPU then reads the cache through the PCIe bus, which makes the
      attention slower. The answers do not change. Off by default.
  --kv-cache-ram-mib N and --kv-cache-disk-mib N (serve, Qwen4 on Vulkan) set
      how much RAM (default 2048) and disk (default 16384) keep the state of
      past prompts. A prompt that starts like a saved one loads that part, also
      after a restart of the server, and reads only the rest. 0 turns a tier
      off. The files are in ~/.cache/ternshift/kv. They contain the tokens of
      the prompts, and only your user can read them.
      TERNSHIFT_NO_DISK_CACHE=1 also turns the disk tier off.
  --slab-limit N caps the Qwen4 Vulkan expert cache at N slabs.
      The default (0) lets the engine choose the size automatically.
  --freeze-residency stops Qwen4 expert promotions after prefill so repeated
      runs give the same tokens (with TERNSHIFT_NO_DISK_CACHE=1).
  --mtp N|auto opts into speculative decoding predicting up to N draft tokens
      per step (1..%d, 0 disables; "auto" starts at 4 and grows only after
      measured probe rounds confirm a gain) for Qwen4 Vulkan run, bench, and
      serve. "auto" cannot be combined with --spec-gate=off or --adaptive-depth.
  --draft N verifies up to N prompt-lookup draft tokens per step
      (1..%d, 0 disables) for greedy LFM3 Vulkan run and bench; on Qwen4 bench
      it enables the block's n-gram drafter (1..4, combine with --mtp).
  --spec-gate=off disables the adaptive speculative depth governor in bench
      and run, fixing each round at the requested --mtp/--draft/--draft-tree
      size. It cannot be combined with --mtp auto.
  --adaptive-depth opts into a simpler MTP depth controller driven by the last
      verification's rejection position (1..max, grows on a full accept). It
      cannot be combined with --mtp auto.
  --reserve-mtp reserves the MTP drafter's VRAM in bench so plain or n-gram
      runs use the same Qwen4 expert slab budget as --mtp.
  --mtp-resident N and --mtp-active N (bench, experimental) size the Qwen4
      drafter's GPU bank (default 64) and active count (default model top-k,
      normally 8). Lower active counts approximate routing using only the bank.
      Pass the same --mtp-resident to plain/ngram runs when comparing.
  bench --quants compares every weight format the engine supports on the CPU
      and on Vulkan, with no model file. It synthesizes weights in memory,
      prints speed, bits per weight, the path that ran, and the reason when a
      device cannot run a format, then recommends formats for this machine.
      It measures speed and size, not quality. --formats takes a comma-separated
      list of format names to measure fewer formats. --json emits the same
      measurements as JSON.
  --chat wraps --prompt as one ChatML user turn and opens the assistant turn;
      --system <text> adds a system turn before it. Generation stops at
      <|im_end|> or EOS. The template is hardcoded: one turn, no history, no
      Jinja, and no control over Qwen4 thinking blocks.
  serve answers POST /v1/chat/completions and /v1/completions (streaming
      with "stream": true), GET /v1/models, /health and /props, as llama.cpp's
      server does. The chat template is the model family's own (Qwen4 or
      LFM3), rendered natively; thinking is returned as reasoning_content and
      <tool_call> blocks as tool_calls. Requests run one at a time; a prompt
      that extends the previous one reuses its cached state. --temp, --top-k,
      --top-p, --repeat-penalty and --seed are defaults a request can
      override. --api-key (or TERNSHIFT_API_KEY) requires
      "Authorization: Bearer <key>". --alias names the model in responses.
  serve without a model file is llama.cpp's router mode. GET /models lists
      the models and their status (unloaded, loading, loaded); POST
      /models/load and /models/unload (?wait=1) take {{"model": "<id>"}}; GET
      /models/sse streams status changes. A chat or completion request names
      its model in "model" and loads it when needed (?autoload=false refuses
      instead); GET /props?model=<id> reaches an instance. --models-max
      (default 1) is how many models stay loaded: the least recently used
      idle one is unloaded to make room. A model is a .gguf file found under
      --models-dir (searched recursively; a split model is its first shard;
      a lone *ngram*.gguf next to a lone model is its --ngram table), or a
      [section] of --models-preset (an INI file whose keys are serve options,
      [*] for all models, plus load-on-startup, stop-timeout and model).
  serve logs one line per finished request to stderr with the prompt and
      generation speed; responses carry the same numbers in usage and timings.
  --temp 0 selects greedy sampling and disables every other filter.
  --ctx is the decode budget; prompt and generated tokens must fit inside it.
`,
		VERSION,
		model.DFLASH2_MAX_TREE_NODES,
		model.DFLASH2_DEFAULT_TREE_NODES,
		model.QWEN4_VK_SPEC_MAX_DRAFT_MTP,
		model.LFM3_VK_SPEC_MAX_M - 1,
	)
}

// MAX_THREADS bounds an explicit --threads. The pool creates one OS thread per
// worker, so a typo must fail before anything is allocated.
MAX_THREADS :: 1024

// OPTION_FLAGS names the options that take no value: their presence alone
// means true, and an explicit `=0`/`=false` turns them off.
OPTION_FLAGS :: []string{"all", "chat", "mixed", "no-models-autoload", "skip-vision", "skip-tables", FREEZE_RESIDENCY_OPTION, SPEC_GATE_OPTION, ADAPTIVE_DEPTH_OPTION, RESERVE_MTP_OPTION, KV_RAM_OPTION, "quants", "json"}

NGRAM_OPTION :: "ngram"
SPEC_GATE_OPTION :: "spec-gate"
ADAPTIVE_DEPTH_OPTION :: "adaptive-depth"
RESERVE_MTP_OPTION :: "reserve-mtp"

// KV_RAM_OPTION keeps the Qwen4 K and V caches in system memory.
KV_RAM_OPTION :: "kv-ram"

// ACCURACY_OPTION is the process-wide accuracy switch. It selects engine
// behaviour rather than a command argument, so `options_parse` accepts it for
// every subcommand and the session opener reads the parsed selection.
ACCURACY_OPTION :: "accuracy"

// VK_QUEUE_OPTION selects the Vulkan compute queue preference process-wide.
VK_QUEUE_OPTION :: "vk-queue"

// GLOBAL_OPTIONS are accepted by every subcommand and do not have to be
// repeated in a command's own `allowed` list.
GLOBAL_OPTIONS :: []string{ACCURACY_OPTION, VK_QUEUE_OPTION}

// command_accepts_vk_queue reports whether a subcommand initializes Vulkan.
@(private)
command_accepts_vk_queue :: proc(command: string) -> bool {
	switch command {
	case "run", "speak", "serve", "infer-batch", "dump-logits", "perplexity", "bench":
		return true
	}
	return false
}

// vk_queue_argument_given reports whether `args` contains --vk-queue.
@(private)
vk_queue_argument_given :: proc(args: []string) -> bool {
	for argument in args {
		if argument == "--" + VK_QUEUE_OPTION || strings.has_prefix(argument, "--" + VK_QUEUE_OPTION + "=") {
			return true
		}
	}
	return false
}

// command_accepts_accuracy reports whether a subcommand opens a model session
// that can honor --accuracy. `chat` is a run mode, not a subcommand of its own.
@(private)
command_accepts_accuracy :: proc(command: string) -> bool {
	switch command {
	case "run", "speak", "serve", "infer-batch", "dump-logits", "perplexity", "bench":
		return true
	}
	return false
}

// accuracy_argument_given reports whether `args` contains the accuracy option.
// It runs before dispatch so an unsupported command rejects the option instead
// of silently accepting it through the global allow-list.
@(private)
accuracy_argument_given :: proc(args: []string) -> bool {
	for argument in args {
		if argument == "--" + ACCURACY_OPTION || strings.has_prefix(argument, "--" + ACCURACY_OPTION + "=") {
			return true
		}
	}
	return false
}

// Options is a parsed command line: the positional arguments in order and the
// named `--key value` pairs. A flag is stored with the value "1".
Options :: struct {
	positional: [dynamic]string,
	images:     [dynamic]string,
	audios:     [dynamic]string,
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
		if !slice.contains(allowed, name) && !slice.contains(GLOBAL_OPTIONS, name) {
			fail(fmt.tprintf("unknown option --%s", name))
		}
		if slice.contains(OPTION_FLAGS, name) {
			if !has_value {
				value = "1"
			} else {
				value = option_bool_value(name, value)
			}
		} else if !has_value {
			path_option := name == NGRAM_OPTION || name == "lora" || name == "mmproj" || name == "image" || name == "audio"
			if index >= len(args) || (path_option && strings.has_prefix(args[index], "--")) {
				fail(fmt.tprintf("option --%s needs a value", name))
			}
			value = args[index]
			index += 1
		}
		if name == "image" {
			if value == "" {
				fail("option --image needs a path")
			}
			append(&options.images, value)
			continue
		}
		if name == "audio" {
			if value == "" {
				fail("option --audio needs a path")
			}
			append(&options.audios, value)
			continue
		}
		if name == NGRAM_OPTION || name == "lora" || name == "mmproj" {
			if value == "" {
				fail(fmt.tprintf("option --%s needs a GGUF path", name))
			}
			if name in options.named {
				fail(fmt.tprintf("option --%s may only be given once", name))
			}
		}
		options.named[name] = value
	}
	if len(options.images) > 0 && "mmproj" not_in options.named {
		fail("--image requires --mmproj <path>")
	}
	if len(options.audios) > 0 && "mmproj" not_in options.named {
		fail("--audio requires --mmproj <path>")
	}
	if len(options.audios) > 0 && len(options.images) > 0 {
		fail("--audio and --image cannot be combined")
	}
	// The CLI runs one command per process, so the accuracy selection is applied
	// here once instead of being threaded through every subcommand and session
	// opener. An absent option resets it to the exact router.
	accuracy := Accuracy.Exact
	if value, found := options.named[ACCURACY_OPTION]; found {
		parsed, known := accuracy_parse(value)
		if !known {
			fail(fmt.tprintf("option --accuracy needs exact or fast, got %q", value))
		}
		accuracy = parsed
	}
	cli_accuracy = accuracy
	queue_kind := vk.Queue_Kind.Compute
	if value, found := options.named[VK_QUEUE_OPTION]; found {
		parsed, known := vk.queue_kind_parse(value)
		if !known {
			fail(fmt.tprintf("option --vk-queue needs compute or graphics, got %q", value))
		}
		queue_kind = parsed
	}
	vk.set_default_queue_kind(queue_kind)
	return options
}

// options_destroy releases the parser storage.
options_destroy :: proc(options: ^Options) {
	delete(options.positional)
	delete(options.images)
	delete(options.audios)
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
@(private)
option_bool_value :: proc(name, value: string) -> string {
	switch {
	case value == "1", strings.equal_fold(value, "true"), strings.equal_fold(value, "yes"), strings.equal_fold(value, "on"):
		return "1"
	case value == "0", strings.equal_fold(value, "false"), strings.equal_fold(value, "no"), strings.equal_fold(value, "off"):
		return "0"
	}
	fail(fmt.tprintf("option --%s needs 1/0, true/false, yes/no or on/off, got %q", name, value))
}

// option_flag reports whether a no-value flag such as `--chat` was given.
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

VRAM_LIMIT_OPTION :: "vram-limit-mib"
RAM_LIMIT_OPTION :: "ram-limit-mib"

option_limit_bytes :: proc(options: ^Options, name: string) -> u64 {
	mib := option_int(options, name, 0)
	if mib < 0 || u64(mib) > max(u64) >> 20 {
		fail(fmt.tprintf("option --%s needs a non-negative MiB count that fits in bytes", name))
	}
	return u64(mib) << 20
}

option_slab_limit :: proc(options: ^Options) -> int {
	limit := option_int(options, "slab-limit", 0)
	if limit < 0 {
		fail("--slab-limit must be nonnegative")
	}
	return limit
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
// Zero means the default count (every physical core).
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
