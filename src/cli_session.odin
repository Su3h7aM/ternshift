package main

import "base:runtime"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:testing"
import "core:time"
import cpu "./cpu"
import decision "./decision"
import gguf "./gguf"
import mmproj "./mmproj"
import model "./model"
import quant "./quant"
import tensor "./tensor"
import tokenizer "./tokenizer"
import vk "./vk"

// Device names the backend a command asks for. `Auto` takes Vulkan when the
// device initializes and falls back to the CPU otherwise; `Vk` and `Cpu` never
// fall back.
Device :: enum u8 {
	Auto,
	Vk,
	Cpu,
}

// Session_Options holds the session-wide options of `run` and `batch`.
// `draft_steps` (--draft-steps, 1 ..< DFLASH_BLOCK) caps the DSpark draft of
// each round; zero drafts the whole block (DFLASH_BLOCK-1 tokens).
// `draft_tree` (--draft-tree, 1 ..= DFLASH2_MAX_TREE_NODES) sizes the
// LFM3-DFlash2 draft tree per round; zero selects DFLASH2_DEFAULT_TREE_NODES.
Session_Options :: struct {
	serve_mode: bool,
	vram_limit_bytes, ram_limit_bytes: u64,
	mmproj_path: string,
	lora_path: string,
	cache_type_k, cache_type_v: quant.KV_Cache_Type,
	draft_steps: int,
	draft_tree: int,
	// allow_decision opens non-causal LFM3 decision models; generative commands
	// leave it false and reject them.
	allow_decision: bool,
}

// DRAFT_STEPS_OPTION caps the DSpark (--draft-model) draft length per round.
DRAFT_STEPS_OPTION :: "draft-steps"

// DRAFT_TREE_OPTION sizes the LFM3-DFlash2 (--draft-model) tree per round.
DRAFT_TREE_OPTION :: "draft-tree"

@(private)
session_options :: proc(options: ^Options) -> Session_Options {
	result: Session_Options
	result.vram_limit_bytes = option_limit_bytes(options, VRAM_LIMIT_OPTION)
	result.ram_limit_bytes = option_limit_bytes(options, RAM_LIMIT_OPTION)
	result.mmproj_path = option_string(options, "mmproj", "")
	result.lora_path = option_string(options, "lora", "")
	for name in ([]string{"cache-type-k", "cache-type-v"}) {
		if value, given := options.named[name]; given {
			dtype, ok := quant.parse_kv_cache_type(value)
			if !ok {
				fail(fmt.tprintf("option --%s got %q, supported types are %s", name, value, quant.KV_CACHE_TYPES))
			}
			if name == "cache-type-k" {
				result.cache_type_k = dtype
			} else {
				result.cache_type_v = dtype
			}
		}
	}
	if value, given := options.named[DRAFT_STEPS_OPTION]; given {
		steps, ok := strconv.parse_int(value)
		if !ok || steps < 1 || steps >= model.DFLASH_BLOCK {
			fail(fmt.tprintf("option --%s must be between 1 and %d, got %q", DRAFT_STEPS_OPTION, model.DFLASH_BLOCK-1, value))
		}
		if "draft-model" not_in options.named {
			fail(fmt.tprintf("--%s needs --draft-model", DRAFT_STEPS_OPTION))
		}
		result.draft_steps = steps
	}
	if value, given := options.named[DRAFT_TREE_OPTION]; given {
		nodes, ok := strconv.parse_int(value)
		if !ok || nodes < 1 || nodes > model.DFLASH2_MAX_TREE_NODES {
			fail(fmt.tprintf("option --%s must be between 1 and %d, got %q", DRAFT_TREE_OPTION, model.DFLASH2_MAX_TREE_NODES, value))
		}
		if "draft-model" not_in options.named {
			fail(fmt.tprintf("--%s needs --draft-model", DRAFT_TREE_OPTION))
		}
		result.draft_tree = nodes
	}
	return result
}

// cache_types_error names why `arch` cannot run the requested KV cache types, or
// returns "" when it can. LFM3 runs every type on the CPU and on Vulkan;
// Qwen4 runs every type on Vulkan and f16 on the CPU, which its CPU engine checks.
@(private)
cache_types_error :: proc(arch: Model_Arch, options: Session_Options) -> string {
	if arch == .Inkling2 {
		for dtype in ([2]quant.KV_Cache_Type{options.cache_type_k, options.cache_type_v}) {
			if model.inkling2_vk_cache_type(dtype) == .Auto {
				return "Inkling2 supports f16, f32, q8_0 and q4_0 KV caches on Vulkan and f32 on CPU"
			}
		}
	}
	return ""
}

// Accuracy selects how a Qwen4 session runs its MoE router. `Exact` keeps the
// F32 gate projection; `Fast` keeps a Q8_0 copy of every block's gate table and
// routes with it, which cuts that table's DDR4 traffic about 4x. Quantization
// can change the selected experts, so `Exact` is the default.
Accuracy :: enum u8 {
	Exact,
	Fast,
}

// accuracy_parse maps the `--accuracy` value. It is strict so a typo cannot
// silently select the approximate router.
accuracy_parse :: proc(value: string) -> (accuracy: Accuracy, ok: bool) {
	switch value {
	case "exact":
		return .Exact, true
	case "fast":
		return .Fast, true
	}
	return .Exact, false
}

// cli_accuracy is the selection `options_parse` read for the running command.
// The CLI handles one command per process, so `open_session` reads it here
// instead of every subcommand threading another argument through.
@(private)
cli_accuracy: Accuracy = .Exact
cli_prefetch_router_q8: bool

// option_device reads --device. An unknown name fails before anything loads.
option_device :: proc(options: ^Options) -> Device {
	value := option_string(options, "device", "auto")
	switch value {
	case "auto":
		return .Auto
	case "vk":
		return .Vk
	case "cpu":
		return .Cpu
	}
	fail(fmt.tprintf("option --device needs auto, vk or cpu, got %q", value))
}

// option_profile reads --profile. `balanced` is the default: the run cooperates
// with the compositor and other applications. `performance` takes the machine and
// is what every benchmark uses, so a benchmark command passes it as `fallback`.
option_profile :: proc(options: ^Options, fallback := "balanced") -> model.Execution_Profile {
	value := option_string(options, "profile", fallback)
	switch value {
	case "balanced":
		return .Balanced
	case "performance":
		return .Performance
	}
	fail(fmt.tprintf("option --profile needs balanced or performance, got %q", value))
}

// Model_Arch selects the weight loader and the forward pass a session runs.
// The GGUF's `general.architecture` string decides it, so one model path may be
// either family and callers never choose by hand.
Model_Arch :: enum u8 {
	Lfm3,
	Qwen4,
	Inkling2,
}

// model_arch_from_architecture maps `general.architecture` to the engine
// family. The Qwen4 loader accepts the whole qwen family by prefix, so the
// dispatcher does the same; anything else is rejected before a weight is read.
model_arch_from_architecture :: proc(architecture: string) -> (arch: Model_Arch, ok: bool) {
	switch {
	case architecture == model.INKLING2_ARCHITECTURE || architecture == model.INKLING2_LOOP_ARCHITECTURE:
		return .Inkling2, true
	case architecture == model.LFM3_ARCHITECTURE:
		return .Lfm3, true
	case strings.has_prefix(architecture, model.QWEN4_ARCHITECTURE_PREFIX):
		return .Qwen4, true
	}
	return .Lfm3, false
}

@(private)
open_cli_model :: proc(path, ngram_path: string) -> (file: ^gguf.File, failure: string) {
	open_err: gguf.Error
	if ngram_path == "" {
		file, open_err = gguf.open(path, .Auto)
		if open_err != .None {
			return nil, fmt.tprintf("cannot open %q: %v", path, open_err)
		}
		return file, ""
	}

	file, open_err = gguf.open_split_with_companion(path, ngram_path, model.QWEN4_PLE_TABLE_NAME, .Auto)
	if open_err != .None {
		detail := fmt.tprintf("%v", open_err)
		#partial switch open_err {
		case .Shard_Mismatch:
			detail = "expected GGUF shards with split.no 0 and 1, split.count 2 and compatible version, alignment, architecture and tensor counts"
		case .Invalid_Companion_Tensor:
			detail = "the two-dimensional per_layer_token_embd.weight tensor must appear only in the second shard, as its sole tensor"
		}
		return nil, fmt.tprintf("cannot open trunk %q with --ngram %q: %s", path, ngram_path, detail)
	}
	defer if failure != "" {
		gguf.close(file)
		file = nil
	}
	architecture, _ := gguf.get_string(file, "general.architecture")
	arch, known := model_arch_from_architecture(architecture)
	if !known || arch != .Qwen4 {
		return file, fmt.tprintf("--ngram requires a Qwen4 trunk, got architecture %q in %q", architecture, path)
	}
	table, _ := gguf.find_tensor(file, model.QWEN4_PLE_TABLE_NAME)
	width, has_width := gguf.get_u64(file, fmt.tprintf("%s.embedding_length_per_layer_input", architecture))
	if !has_width || width != table.dims[0] {
		return file, fmt.tprintf("--ngram %q: %s width %d does not match the PLE embedding length in %q",
			ngram_path, table.name, table.dims[0], path)
	}
	offset_key := fmt.tprintf("%s.ple.head_offsets", architecture)
	vocab_key := fmt.tprintf("%s.ple.head_vocab_sizes", architecture)
	_, has_offsets := gguf.get_value(file, offset_key)
	_, has_vocabs := gguf.get_value(file, vocab_key)
	if has_offsets || has_vocabs {
		offsets, offsets_ok := gguf.get_u64_array(file, offset_key)
		vocabs, vocabs_ok := gguf.get_u64_array(file, vocab_key)
		if !offsets_ok || !vocabs_ok || len(offsets) == 0 || len(offsets) != len(vocabs) {
			return file, fmt.tprintf("--ngram %q: invalid PLE head offsets or vocabulary sizes in %q", ngram_path, path)
		}
		rows := table.dims[1]
		for offset, index in offsets {
			if offset >= rows || vocabs[index] == 0 || vocabs[index] > rows - offset {
				return file, fmt.tprintf("--ngram %q: %s lacks rows for PLE head %d in %q", ngram_path, table.name, index, path)
			}
		}
	}
	return file, ""
}

// Lfm3_Cpu_Engine is the host forward pass: KV caches and convolution histories,
// the quantized activation workspace and the worker pool.
Lfm3_Cpu_Engine :: struct {
	decision: model.Decision_Workspace,
	state:   model.LFM3_State,
	scratch: cpu.Scratch,
	pool:    tensor.Thread_Pool,
}

// lfm3_generative_gate_error names why a non-causal LFM3 decision model cannot
// run through the generative commands, or returns "" for a causal model.
lfm3_generative_gate_error :: proc(cfg: ^model.LFM3_Config, path: string) -> string {
	if cfg == nil || cfg.causal {
		return ""
	}
	kind := cfg.decision_type != "" ? cfg.decision_type : "causal=false"
	return fmt.tprintf(
		"%s is a non-causal LFM3 decision model (%s); generative inference commands only run causal LFM3 files",
		path,
		kind,
	)
}

// Lfm3_Vk_Engine is the device-resident LFM3 executor. Weights, activations and
// the KV cache live in VRAM; the host keeps only the logits mirror.
Lfm3_Vk_Engine :: struct {
	exec:   model.LFM3_Vk_Executor,
	vision: model.Vision_Vk,
	// LFM3-Audio speech generator and codec, initialized once per session so
	// requests do not re-upload the ~150 MB of weights and rebuild pipelines.
	speech:       model.LFM3A_Vk_Engine,
	speech_ready: bool,
	depth:        mmproj.LFM3A_Depth,
	depth_ready:  bool,
	// CPU workers for the --mmproj encoder; started only with a projector.
	pool:     tensor.Thread_Pool,
	has_pool: bool,
}

// Qwen4_Cpu_Engine is the Qwen4 host forward pass: KV/GDN caches, the per-layer
// embedding cache, the activation arena and the worker pool.
Qwen4_Cpu_Engine :: struct {
	state:   model.Qwen4_State,
	scratch: cpu.Scratch,
	pool:    tensor.Thread_Pool,
}

// Qwen4_Vk_Engine is the Qwen4 hybrid executor: every MoE block is split between
// device-resident expert slabs and the CPU tier, and with a supported device the
// dense trunk also lives in VRAM. The host state stays authoritative for its
// caches and the logits.
Qwen4_Vk_Engine :: struct {
	exec:    model.Qwen4_Vk_Hybrid_Executor,
	state:   model.Qwen4_State,
	scratch: cpu.Scratch,
	pool:    tensor.Thread_Pool,
	// Heat profile warm-start (zero when disk cache is disabled). Owned
	// by the engine; `profile_path` is deleted on close.
	profile:      model.Residency_Profile,
	profile_path: string,
}

Inkling2_Vk_Engine :: model.Inkling2_Vk_Engine

// Engine is the backend a session runs on. A nil engine means nothing is open.
// Each variant is heap allocated so the thread pool and the executor keep one
// address for their whole life.
Engine :: union {
	^model.Inkling2_State,
	^Inkling2_Vk_Engine,
	^Lfm3_Cpu_Engine,
	^Lfm3_Vk_Engine,
	^Qwen4_Cpu_Engine,
	^Qwen4_Vk_Engine,
}

// Session is one loaded model plus everything a command needs to run it: the
// mapped GGUF, the weight views, the tokenizer and the engine that runs the
// forward pass.
//
// `arch` names which weight field is live: `weights` for LFM3, `qwen4` for
// Qwen4. The CPU weight views borrow `file`, so the file must stay open until
// the engine is gone; `close_session` tears the parts down in the reverse order
// of `open_session`.
//
// `ctx` is the effective decode budget: the requested positions clamped to the
// model context and used for every engine allocation. Commands validate prompt,
// decode and scoring positions against it, not against their own option, so a
// request larger than the model can never walk past the allocated caches.
Session :: struct {
	vram_limited: bool,
	file:              ^gguf.File,
	arch:              Model_Arch,
	weights:           model.LFM3_Weights,
	qwen4:             model.Qwen4_Weights,
	inkling2:          model.Inkling2_Weights,
	draft_file:        ^gguf.File,
	draft_weights:     model.DFlash_Weights,
	dflash:            model.DFlash_State,
	has_projector:     bool,
	projector:         mmproj.Projector,
	tokenizer:         tokenizer.Tokenizer,
	engine:            Engine,
	// lora is the active adapter owned by the session; the weight tables borrow it.
	lora:              ^model.LoRA_Adapter,
	exec_profile:      model.Execution_Profile,
	cpu_threads:       int,
	cache_type_k:      quant.KV_Cache_Type,
	cache_type_v:      quant.KV_Cache_Type,
	ctx:                 int,
	draft_steps:         int,
	// spec/spec_weights hold the Qwen4 speculative-decode state the serve
	// path builds when asked for --mtp/--draft; nil elsewhere. The spec
	// borrows the engine and must be destroyed before it.
	spec:                ^model.Qwen4_Vk_Spec_State,
	spec_weights:        ^model.Qwen4_Mtp_Weights,
	// lfm_spec is the LFM3 prompt-lookup state the serve path builds for
	// --draft; nil elsewhere. Same lifetime rule as `spec`.
	lfm_spec:            ^model.LFM3_Vk_Spec_State,
	lfm_spec_stats:      model.Spec_Stats,
	// lfm_dflash2 is the LFM3-DFlash2 tree-speculation state built for
	// --draft-model on LFM3 Vulkan; nil elsewhere. Same lifetime rule as `spec`.
	lfm_dflash2:         ^model.LFM3_Vk_DFlash2_State,
	lfm_cpu_dflash2:     ^model.LFM3_Cpu_DFlash2_State,
	load_seconds:        f64,
	mmproj_load_seconds: f64,
	metrics:             ^Run_Metrics,
}

// open_session loads `path` and sizes the decode budget to `max_seq` positions
// clamped to the model context and stored as `session.ctx` with `threads` CPU
// worker threads; zero means the execution profile's thread count (all physical
// cores). `device` picks the backend and `exec_profile` selects the
// Balanced/Performance policy, which also decides the Vulkan queue priority and
// prefill submission slicing. `vk_profile` turns on GPU timestamps for the
// Vulkan backend.
// `score_batch` (0 by default) sizes the Vulkan all-rows logits scorer that
// `session_forward_all_logits` needs; perplexity passes its scored-token count
// and every other command leaves it at zero so no scorer memory is allocated.
//
// The GGUF's `general.architecture` picks the model family: LFM3 runs on the CPU
// or the device-resident Vulkan executor, Qwen4 on its hybrid CPU+Vulkan driver
// (or the pure host forward pass when `device` is `Cpu`). A split model is
// opened from its first shard path; `gguf.open` maps the sibling shards.
//
// The session is heap allocated because `tensor.Thread_Pool` stores a pointer to
// itself. On failure the partly built session is destroyed here, nothing stays
// allocated, and the result is nil with ok false after a diagnostic.
open_session :: proc(
	path: string,
	max_seq: int,
	threads: int,
	device: Device,
	exec_profile: model.Execution_Profile,
	vk_profile: bool,
	score_batch: int = 0,
	cache_before_load: ^Maybe(u64) = nil,
	qwen4_mtp: bool = false,
	qwen4_mtp_reserve: bool = false,
	qwen4_mtp_resident: int = 0,
	qwen4_slab_limit: int = 0,
	ngram_path: string = "",
	options: Session_Options = {},
	draft_path: string = "",
) -> (
	session: ^Session,
	ok: bool,
) {
	load_started := time.tick_now()
	created, allocation_err := new(Session)
	if allocation_err != nil {
		fmt.eprintfln("ternshift: cannot allocate the session: %v", allocation_err)
		return nil, false
	}
	session = created
	opened := false
	defer if !opened {
		destroy_session(created)
		session = nil
	}

	snap := model.os_profile_limit_snapshot(model.linux_resource_snapshot_probe(), options.vram_limit_bytes, options.ram_limit_bytes)
	resources := model.os_profile_compute_budget(
		exec_profile,
		snap,
		explicit_threads = threads,
	)
	if options.vram_limit_bytes > 0 || options.ram_limit_bytes > 0 {
		fmt.eprintfln("ternshift: profile budgets: VRAM %d MiB, RAM %d MiB", resources.vram_budget_bytes >> 20, resources.ram_budget_bytes >> 20)
	}
	// Profile budgets reserve headroom for transient allocations. Only an
	// explicit limit caps the entire ledger, including those allocations.
	if options.vram_limit_bytes > 0 {
		session.vram_limited = true
		vk.set_vram_limit(max(resources.vram_budget_bytes, 1))
	}
	// The CPU and I/O policy acts on the calling thread, so apply it before any
	// worker starts and the pool inherits it.
	_ = model.os_profile_apply_scheduling(exec_profile)
	session.exec_profile = exec_profile
	session.cpu_threads = resources.threads
	session.cache_type_k = options.cache_type_k
	session.cache_type_v = options.cache_type_v

	file, open_failure := open_cli_model(path, ngram_path)
	if open_failure != "" {
		fmt.eprintfln("ternshift: %s", open_failure)
		return nil, false
	}
	session.file = file
	if cache_before_load != nil {
		cache_before_load^ = metrics_page_cache(file)
	}

	architecture, architecture_found := gguf.get_string(file, "general.architecture")
	if !architecture_found {
		fmt.eprintfln("ternshift: %s has no general.architecture metadata", path)
		return nil, false
	}
	arch, known_arch := model_arch_from_architecture(architecture)
	if !known_arch {
		fmt.eprintfln("ternshift: %s uses the unsupported architecture %q", path, architecture)
		return nil, false
	}
	session.arch = arch
	if options.lora_path != "" && arch != .Lfm3 && arch != .Qwen4 {
		fmt.eprintfln("ternshift: --lora supports LFM3 and Qwen4 models only")
		return nil, false
	}
	selected_device := device
	if draft_path != "" && arch != .Inkling2 && arch != .Lfm3 {
		fmt.eprintln("ternshift: --draft-model requires an Inkling2 or LFM3 target")
		return nil, false
	}
	if options.mmproj_path != "" && arch != .Qwen4 && arch != .Inkling2 && arch != .Lfm3 {
		fmt.eprintln("ternshift: --mmproj requires a Qwen4, Inkling-2 or LFM3 model")
		return nil, false
	}
	if message := cache_types_error(arch, options); message != "" {
		fmt.eprintfln("ternshift: %s", message)
		return nil, false
	}
	if qwen4_slab_limit > 0 && (arch != .Qwen4 || selected_device == .Cpu) {
		fmt.eprintfln("ternshift: --slab-limit requires Qwen4 on Vulkan")
		return nil, false
	}
	if qwen4_mtp && arch != .Qwen4 {
		fmt.eprintfln("ternshift: --mtp requires a Qwen4 model")
		return nil, false
	}

	switch arch {
	case .Inkling2:
		weights, failure := model.inkling2_weights_load(file)
		if failure != "" {
			fmt.eprintfln("ternshift: %s: %s", path, failure)
			return nil, false
		}
		session.inkling2 = weights
		if !open_session_projector(session, options.mmproj_path, weights.cfg.width) {
			return nil, false
		}
		session.ctx = clamp_positions(max_seq, weights.cfg.context_length)
		decision := model.inkling2_backend_select(backend_request(selected_device), &session.inkling2, nil, options.cache_type_k, options.cache_type_v)
		if decision.backend == .None {
			fmt.eprintln("ternshift: unsupported Inkling2 geometry or KV types (CPU requires f32, block caches need head sizes divisible by 32)")
			return nil, false
		}
		draft_weights: ^model.DFlash_Weights
		if draft_path != "" {
			session.draft_file, failure = open_cli_model(draft_path, "")
			if failure == "" {
				target_tokens, _ := gguf.get_string_array(file, "tokenizer.ggml.tokens")
				session.draft_weights, failure = model.dflash_weights_load(session.draft_file, &session.inkling2, target_tokens)
			}
			if failure != "" {
				fmt.eprintfln("ternshift: --draft-model: %s", failure)
				return nil, false
			}
			draft_weights = &session.draft_weights
			session.draft_steps = options.draft_steps
		}
		state: ^model.Inkling2_State
		if decision.backend == .Vulkan {
			engine := new(Inkling2_Vk_Engine)
			err := model.inkling2_vk_init(engine, &session.inkling2, session.ctx, qwen4_vk_vram_budget_for(resources),
				resources.gpu.low_priority, resources.threads, session_watchdog(options), options.cache_type_k, options.cache_type_v, draft_weights)
			if err == .None {
				session.engine = engine
				state = &engine.host
			} else {
				free(engine)
				fmt.eprintfln("ternshift: Inkling2 Vulkan unavailable (%s)", vk.vk_error_string(err))
				if selected_device == .Vk || decision.cpu.count != 0 {
					return nil, false
				}
			}
		}
		if state == nil {
			state = new(model.Inkling2_State)
			if state == nil || !model.inkling2_state_init(state, &session.inkling2, session.ctx, resources.threads) {
				free(state)
				fmt.eprintfln("ternshift: cannot allocate Inkling2 CPU state, reduce --ctx (8 GiB cache limit)")
				return nil, false
			}
			session.engine = state
		}
		if draft_weights != nil {
			vk_engine, on_gpu := session.engine.(^Inkling2_Vk_Engine)
			if on_gpu && vk_engine.dflash_ready {
				session.dflash.weights = draft_weights
				session.dflash.target = state
				state.draft = &session.dflash
			} else {
				if on_gpu {
					taps := session.draft_weights.target_layers
					if len(taps) > len(vk_engine.tap_visits) {
						fmt.eprintln("ternshift: Inkling2 Vulkan supports up to four DFlash taps")
						return nil, false
					}
					for &visit, index in vk_engine.tap_visits {
						visit = index < len(taps) ? int(taps[index]) : -1
					}
				}
				if !model.dflash_state_init(&session.dflash, &session.draft_weights, state) {
					fmt.eprintln("ternshift: cannot allocate DFlash state, check --ctx")
					return nil, false
				}
			}
		}
	case .Lfm3:
		weights, weights_err := model.lfm3_weights_load(file)
		if weights_err != .None {
			fmt.eprintfln("ternshift: %s is not a usable LFM3 file: %s", path, model.lfm3_error_string(weights_err))
			return nil, false
		}
		session.weights = weights
		if gate_error := lfm3_generative_gate_error(&weights.cfg, path); gate_error != "" && !options.allow_decision {
			fmt.eprintfln("ternshift: %s", gate_error)
			return nil, false
		}
		positions := clamp_positions(max_seq, session.weights.cfg.context_length)
		session.ctx = positions
		if !open_session_projector(session, options.mmproj_path, session.weights.cfg.embedding_length) {
			return nil, false
		}

		// Check the stored weights against both backends before committing any GPU
		// memory, so a quantization without a Vulkan kernel is named and runs on
		// the CPU unchanged instead of failing deep inside the upload.
		request := backend_request(selected_device)
		decision := model.lfm3_backend_select(&session.weights, request)
		note := model.backend_decision_string(decision, request)
		if decision.backend == .None {
			hint := "; --device auto or --device cpu runs it on the CPU" if selected_device == .Vk && decision.cpu.count == 0 else ""
			fmt.eprintfln("ternshift: %s: %s%s", device_option_name(selected_device), note, hint)
			return nil, false
		}
		if decision.fallback {
			fmt.eprintfln("ternshift: Vulkan skipped: %s", note)
		}
		if decision.backend == .Cpu {
			if !open_cpu_engine(session, positions, resources.threads, options) {
				return nil, false
			}
		} else if vk_err := open_vk_engine(session, positions, vk_profile, score_batch, resources.gpu.low_priority, options); vk_err != .None {
			if selected_device == .Vk {
				fmt.eprintfln("ternshift: --device vk needs a Vulkan compute device: %s", model.lfm3_vk_error_string(vk_err))
				return nil, false
			}
			fmt.eprintfln("ternshift: Vulkan unavailable (%s), using the CPU", model.lfm3_vk_error_string(vk_err))
			if !open_cpu_engine(session, positions, resources.threads, options) {
				return nil, false
			}
		} else if vk_engine, on_vk := session.engine.(^Lfm3_Vk_Engine);
		   on_vk && session.has_projector && session.projector.vision.projector_type == .LFM3VL &&
		   session.projector.lfm3vl.blocks != nil {
			if vision_err := model.vision_vk_init(&vk_engine.vision, &vk_engine.exec.ctx, &session.projector); vision_err != .None {
				fmt.eprintfln("ternshift: Vulkan vision encoder unavailable (%s), using the CPU", model.vision_vk_error_string(vision_err))
			}
		}
		if draft_path != "" {
			draft_file, draft_open_failure := open_cli_model(draft_path, "")
			if draft_open_failure != "" {
				fmt.eprintfln("ternshift: --draft-model: %s", draft_open_failure)
				return nil, false
			}
			if !model.dflash2_is_dflash2_gguf(draft_file) {
				gguf.close(draft_file)
				fmt.eprintfln("ternshift: --draft-model: %s is not an LFM3-DFlash2 GGUF", draft_path)
				return nil, false
			}
			session.draft_file = draft_file
			tree_nodes := options.draft_tree > 0 ? options.draft_tree : model.DFLASH2_DEFAULT_TREE_NODES
			df_failure: string
			if engine, on_cpu := session.engine.(^Lfm3_Cpu_Engine); on_cpu {
				session.lfm_cpu_dflash2 = new(model.LFM3_Cpu_DFlash2_State)
				df_failure = model.lfm3_cpu_dflash2_init(
					session.lfm_cpu_dflash2, &session.weights, &engine.state, &engine.scratch,
					&engine.pool, draft_file, tree_nodes,
				)
			} else {
				vk_engine := session.engine.(^Lfm3_Vk_Engine)
				session.lfm_dflash2 = new(model.LFM3_Vk_DFlash2_State)
				df_failure = model.lfm3_vk_dflash2_init(
					session.lfm_dflash2, &vk_engine.exec, &session.weights, draft_file, positions, tree_nodes,
				)
			}
			if df_failure != "" {
				fmt.eprintfln("ternshift: --draft-model: %s", df_failure)
				return nil, false
			}
		}
	case .Qwen4:
		weights, weights_err := model.qwen4_weights_load(file, {mtp = .Skip})
		if weights_err != .None {
			fmt.eprintfln("ternshift: %s is not a usable Qwen4 file: %s", path, model.qwen4_error_string(weights_err))
			return nil, false
		}
		session.qwen4 = weights
		if !open_session_projector(session, options.mmproj_path, weights.cfg.embedding_length) {
			return nil, false
		}
		positions := clamp_positions(max_seq, session.qwen4.cfg.context_length)
		session.ctx = positions
		mtp_reserve: u64
		if qwen4_mtp || qwen4_mtp_reserve {
			mtp_weights, mtp_err := model.qwen4_mtp_weights_load(file, session.qwen4.cfg)
			if mtp_err != .None {
				fmt.eprintfln("ternshift: --mtp cannot map the drafter: %s", model.qwen4_error_string(mtp_err))
				return nil, false
			}
			resident := qwen4_mtp_resident > 0 ? qwen4_mtp_resident : model.QWEN4_MTP_GPU_DEFAULT_RESIDENT
			reserve, reserve_err := model.qwen4_mtp_vk_shared_reserve_bytes(&mtp_weights, positions, resident, qwen4_vk_vram_budget_for(resources))
			if reserve_err != .None {
				fmt.eprintfln("ternshift: --mtp cannot size the drafter: %s", model.qwen4_mtp_vk_error_string(reserve_err))
				return nil, false
			}
			mtp_reserve = reserve
		}

		if selected_device == .Cpu {
			if failure := open_qwen4_cpu_engine(session, positions, resources.threads, resources.ram_budget_bytes); failure != "" {
				fmt.eprintfln("ternshift: %s", failure)
				return nil, false
			}
		} else if failure := open_qwen4_vk_engine(
			session,
			positions,
			resources.threads,
			qwen4_vk_vram_budget_for(resources),
			resources.ram_budget_bytes,
			vk_profile,
			resources.gpu.low_priority,
			mtp_reserve,
			qwen4_slab_limit,
			options.serve_mode,
		); failure != "" {
			if selected_device == .Vk || qwen4_mtp || qwen4_slab_limit > 0 {
				route := "--slab-limit" if qwen4_slab_limit > 0 else "--device vk"
				fmt.eprintfln("ternshift: %s needs a Vulkan compute device: %s", "--mtp" if qwen4_mtp else route, failure)
				return nil, false
			}
			fmt.eprintfln("ternshift: Vulkan unavailable (%s), using the CPU for Qwen4", failure)
			if fallback := open_qwen4_cpu_engine(session, positions, resources.threads, resources.ram_budget_bytes); fallback != "" {
				fmt.eprintfln("ternshift: %s", fallback)
				return nil, false
			}
		}
	}
	if options.lora_path != "" {
		if failure := session_set_lora(session, options.lora_path, startup = true); failure != "" {
			fmt.eprintfln("ternshift: cannot load --lora %s: %s", options.lora_path, failure)
			delete(failure, runtime.heap_allocator())
			return nil, false
		}
	}
	if vk_profile && !session_on_gpu(session) {
		fmt.eprintfln("ternshift: --profile-vk needs the Vulkan backend; ignored on the CPU")
	}

	loaded, tokenizer_err := model.load_tokenizer(file)
	if tokenizer_err != .None {
		fmt.eprintfln("ternshift: cannot build the tokenizer: %v", tokenizer_err)
		return nil, false
	}
	session.tokenizer = loaded
	if session.has_projector {
		#partial switch engine in session.engine {
		case ^Qwen4_Cpu_Engine:
			session.projector.pool = &engine.pool
		case ^Lfm3_Cpu_Engine:
			session.projector.pool = &engine.pool
		case ^Lfm3_Vk_Engine:
			if pool_err := tensor.thread_pool_init(&engine.pool, session.cpu_threads); pool_err != .None {
				fmt.eprintfln("ternshift: cannot start %d encoder threads: %v", session.cpu_threads, pool_err)
				return nil, false
			}
			engine.has_pool = true
			session.projector.pool = &engine.pool
		case ^Qwen4_Vk_Engine:
			session.projector.pool = &engine.pool
		case ^model.Inkling2_State:
			session.projector.pool = &engine.pool
		case ^Inkling2_Vk_Engine:
			session.projector.pool = &engine.host.pool
		}
	}
	session.load_seconds = seconds_since(load_started)
	opened = true
	return session, true
}

@(private)
open_session_projector :: proc(session: ^Session, path: string, width: int) -> bool {
	if path == "" {
		return true
	}
	started := time.tick_now()
	projector, err := mmproj.open(path)
	if err != .None {
		fmt.eprintfln("ternshift: cannot open --mmproj %s: %v", path, err)
		return false
	}
	session.mmproj_load_seconds = seconds_since(started)
	session.projector = projector
	session.has_projector = true
	vision := projector.vision
	if session.arch == .Lfm3 {
		// LFM3 takes an audio encoder (LFM3-Audio) or a vision encoder (LFM3-VL);
		// every encoder the file carries must project to the model width.
		has_audio := .Audio in projector.modalities && projector.audio.projector_type == .LFM3A
		has_vision := .Vision in projector.modalities && vision.projector_type == .LFM3VL
		if !has_audio && !has_vision {
			fmt.eprintln("ternshift: --mmproj needs an lfm3a audio or lfm3vl vision encoder for Lfm3")
			return false
		}
		if has_audio && projector.audio.projection_dim != width {
			fmt.eprintfln("ternshift: --mmproj audio projection dimension %d differs from model embedding width %d", projector.audio.projection_dim, width)
			return false
		}
		if has_vision && vision.projection_dim != width {
			fmt.eprintfln("ternshift: --mmproj projection dimension %d differs from model embedding width %d", vision.projection_dim, width)
			return false
		}
		return true
	}
	if .Vision not_in projector.modalities ||
	   (session.arch == .Inkling2 && vision.projector_type != .Inkling2V) ||
	   (session.arch == .Qwen4 && (vision.projector_type != .Qwen3VL_Merger ||
	    vision.deepstack_layers != 0 || projector.qwen3vl.blocks == nil)) {
		fmt.eprintfln("ternshift: --mmproj needs a compatible vision encoder for %v", session.arch)
		return false
	}
	if vision.projection_dim != width {
		fmt.eprintfln("ternshift: --mmproj projection dimension %d differs from model embedding width %d", vision.projection_dim, width)
		return false
	}
	return true
}

// backend_request maps the CLI device choice onto the backend selection request.
@(private)
backend_request :: proc(device: Device) -> model.Backend_Request {
	switch device {
	case .Auto:
		return .Auto
	case .Vk:
		return .Vulkan
	case .Cpu:
		return .Cpu
	}
	return .Auto
}

// device_option_name is the `--device` spelling of `device`, for diagnostics.
@(private)
device_option_name :: proc(device: Device) -> string {
	switch device {
	case .Auto:
		return "--device auto"
	case .Vk:
		return "--device vk"
	case .Cpu:
		return "--device cpu"
	}
	return "--device"
}

// clamp_positions turns `max_seq` into a decode budget inside the model context.
// Zero and negative values mean the whole context.
@(private)
clamp_positions :: proc(max_seq, context_length: int) -> int {
	if max_seq <= 0 || max_seq > context_length {
		return context_length
	}
	return max_seq
}

// QWEN4_HYBRID_MIN_EXPLICIT_VRAM_BYTES is the smallest non-zero budget the Qwen4
// hybrid executor accepts as an explicit plan.
QWEN4_HYBRID_MIN_EXPLICIT_VRAM_BYTES :: u64(1)

// qwen4_vk_vram_budget_for maps the OS budget to the hybrid executor option.
// The executor reads a zero `vram_total_bytes` as "no caller budget, detect the
// device heap", so an unknown reading (no sysfs VRAM counter) passes zero and
// lets the executor measure the card itself. A measured zero is different: the
// card has no free VRAM left, and passing zero would make the executor plan
// again for a budget the OS already refused, so it becomes the smallest
// explicit plan instead.
qwen4_vk_vram_budget_for :: proc(resources: model.Resource_Budget) -> u64 {
	if !resources.vram_known {
		return 0
	}
	if resources.vram_budget_bytes == 0 {
		return QWEN4_HYBRID_MIN_EXPLICIT_VRAM_BYTES
	}
	return resources.vram_budget_bytes
}

// open_cpu_engine allocates the host forward pass for a budget of `budget`
// positions. The engine is attached to the session first, so a failure part way
// through is cleaned up by `close_session`.
@(private)
open_cpu_engine :: proc(session: ^Session, budget, threads: int, options: Session_Options) -> bool {
	engine, allocation_err := new(Lfm3_Cpu_Engine)
	if allocation_err != nil {
		fmt.eprintfln("ternshift: cannot allocate the CPU engine: %v", allocation_err)
		return false
	}
	session.engine = engine

	cfg := &session.weights.cfg
	state, state_err := model.lfm3_state_init(cfg, budget, options.cache_type_k, options.cache_type_v)
	if state_err == .Invalid_Argument {
		fmt.eprintfln("ternshift: block KV cache formats require head dimensions divisible by 32")
		return false
	}
	if state_err != .None {
		fmt.eprintfln("ternshift: cannot allocate the inference state: %v", state_err)
		return false
	}
	engine.state = state

	// The forward pass multiplies full-precision activations, so the quantized
	// activation workspace stays at one row: it is part of the kernel API, not a
	// buffer this model reads.
	max_cols := max(cfg.feed_forward_length, 3*cfg.embedding_length)
	scratch_err := cpu.scratch_init(&engine.scratch, max_cols, 1)
	if scratch_err != .None {
		fmt.eprintfln("ternshift: cannot allocate the kernel workspace: %v", scratch_err)
		return false
	}

	pool_err := tensor.thread_pool_init(&engine.pool, threads)
	if pool_err != .None {
		fmt.eprintfln("ternshift: cannot start %d threads: %v", threads, pool_err)
		return false
	}
	return true
}

// DECISION_MAX_READOUTS is the upstream cap on readout positions per decision
// set (llama.cpp keeps logits for at most 256 positions).
DECISION_MAX_READOUTS :: decision.MAX_POSITIONS

// open_vk_engine uploads the model to a Vulkan device sized for `budget`
// positions. `score_batch` enables the all-rows scorer used by perplexity; the
// prefill depth is lifted to at least `score_batch` so a scored batch is never
// clamped below what the caller asked for. `low_priority` asks the driver for a
// low queue priority. On failure nothing is attached to the session, and the
// caller decides whether to fall back.
@(private)
open_vk_engine :: proc(
	session: ^Session,
	budget: int,
	profile: bool,
	score_batch_in: int,
	low_priority: bool,
	options: Session_Options,
) -> model.LFM3_Vk_Error {
	score_batch := score_batch_in
	engine, allocation_err := new(Lfm3_Vk_Engine)
	if allocation_err != nil {
		return .Out_Of_Memory
	}
	// A non-causal decision set runs in one prefill pass of up to `budget`
	// positions (serve caps sets at the context) and reads at most
	// DECISION_MAX_READOUTS rows through the scorer.
	max_batch := max(model.LFM3_VK_MAX_BATCH, score_batch)
	tree_nodes := options.draft_tree > 0 ? options.draft_tree : model.DFLASH2_DEFAULT_TREE_NODES
	max_batch = max(max_batch, tree_nodes + 1)
	if !session.weights.cfg.causal {
		score_batch = max(score_batch, DECISION_MAX_READOUTS)
		max_batch = max(max_batch, budget, score_batch)
	}
	err := model.lfm3_vk_init(
		&engine.exec,
		&session.weights,
		model.LFM3_Vk_Options{
			max_seq      = budget,
			max_batch    = max_batch,
			profile      = profile,
			low_priority = low_priority,
			score_batch  = score_batch,
			cache_type_k = options.cache_type_k,
			cache_type_v = options.cache_type_v,
			on_submit_timeout = session_watchdog(options),
		},
	)
	if err != .None {
		free(engine)
		return err
	}
	if session.has_projector && .Audio in session.projector.modalities &&
	   session.projector.audio.projector_type == .LFM3A {
		if audio_err := model.lfm3a_vk_init_audio(&engine.exec, &session.projector); audio_err != .None {
			model.lfm3_vk_destroy(&engine.exec)
			free(engine)
			return audio_err
		}
	}
	session.engine = engine
	return .None
}

// open_qwen4_cpu_engine allocates the pure host Qwen4 forward pass for a budget
// of `budget` positions. It returns an empty string on success; on failure every
// part already allocated is released and the message names the stage.
@(private)
open_qwen4_cpu_engine :: proc(session: ^Session, budget, threads: int, ram_budget_bytes: u64 = 0) -> (failure: string) {
	for dtype in ([2]quant.KV_Cache_Type{session.cache_type_k, session.cache_type_v}) {
		if dtype != .Auto && dtype != .F16 {
			return "the Qwen4 CPU engine supports only the f16 KV cache"
		}
	}
	engine, allocation_err := new(Qwen4_Cpu_Engine)
	if allocation_err != nil {
		return fmt.tprintf("cannot allocate the Qwen4 CPU engine: %v", allocation_err)
	}
	state, state_err := model.qwen4_state_init(&session.qwen4, budget, model.ple_cold_cache_bytes_for(ram_budget_bytes))
	if state_err != .None {
		free(engine)
		return fmt.tprintf("cannot allocate the Qwen4 inference state: %s", model.qwen4_error_string(state_err))
	}
	engine.state = state

	if scratch_err := cpu.scratch_init(&engine.scratch, state.hidden); scratch_err != nil {
		model.qwen4_state_destroy(&engine.state)
		free(engine)
		return fmt.tprintf("cannot allocate the Qwen4 kernel workspace: %v", scratch_err)
	}
	if pool_err := tensor.thread_pool_init(&engine.pool, threads); pool_err != .None {
		cpu.scratch_destroy(&engine.scratch)
		model.qwen4_state_destroy(&engine.state)
		free(engine)
		return fmt.tprintf("cannot start %d threads: %v", threads, pool_err)
	}
	session.engine = engine
	return ""
}

// qwen4_vk_exec_options maps the runtime resource profile onto the Qwen4
// Vulkan executor options. `low_priority` comes straight from
// `model.os_profile_compute_budget`, so a Balanced run keeps the driver's low
// queue priority instead of silently taking the default. `accuracy` decides
// whether the router uses Q8_0 gate weights. The residency fields are
// left empty here and filled in by the caller once the heat profile is loaded.
@(private)
qwen4_vk_exec_options :: proc(
	vram_budget_bytes: u64,
	threads: int,
	profile: bool,
	low_priority: bool,
	accuracy: Accuracy = .Exact,
) -> model.Qwen4_Vk_Hybrid_Options {
	return {
		vram_total_bytes = vram_budget_bytes,
		cpu_threads = threads,
		low_priority = low_priority,
		profile = profile,
		quantized_router = accuracy == .Fast,
	}
}

// open_qwen4_vk_engine uploads the dense trunk and the routed-expert slabs to a
// Vulkan device and keeps the host side of the hybrid driver (state, kernel
// workspace and pool) beside it. `profile` turns on the executor's wall-clock
// stage counters. `vram_budget_bytes` is already mapped by
// `qwen4_vk_vram_budget_for`. `low_priority` asks the driver for a low global
// queue priority, which is what a Balanced run needs to keep the desktop
// responsive. It returns an empty string on success; on failure every part
// already acquired is released and the message names the stage, including the
// Vulkan failure behind a generic executor error.
@(private)
open_qwen4_vk_engine :: proc(
	session: ^Session,
	budget: int,
	threads: int,
	vram_budget_bytes: u64,
	ram_budget_bytes: u64,
	profile: bool,
	low_priority: bool,
	mtp_reserve: u64,
	slab_limit: int,
	serve_mode: bool,
) -> (failure: string) {
	engine, allocation_err := new(Qwen4_Vk_Engine)
	if allocation_err != nil {
		return fmt.tprintf("cannot allocate the Qwen4 Vulkan engine: %v", allocation_err)
	}
	state, state_err := model.qwen4_state_init(&session.qwen4, budget, model.ple_cold_cache_bytes_for(ram_budget_bytes))
	if state_err != .None {
		free(engine)
		return fmt.tprintf("cannot allocate the Qwen4 inference state: %s", model.qwen4_error_string(state_err))
	}
	engine.state = state

	if scratch_err := cpu.scratch_init(&engine.scratch, state.hidden); scratch_err != nil {
		model.qwen4_state_destroy(&engine.state)
		free(engine)
		return fmt.tprintf("cannot allocate the Qwen4 kernel workspace: %v", scratch_err)
	}
	if pool_err := tensor.thread_pool_init(&engine.pool, threads); pool_err != .None {
		cpu.scratch_destroy(&engine.scratch)
		model.qwen4_state_destroy(&engine.state)
		free(engine)
		return fmt.tprintf("cannot start %d threads: %v", threads, pool_err)
	}

	if !model.residency_profile_disk_cache_disabled() {
		cfg := &session.qwen4.cfg
		load_err: model.Residency_Profile_Error
		engine.profile, engine.profile_path, load_err = model.residency_profile_open_for_model(
			session.file, cfg.trunk_block_count, cfg.expert_count,
		)
		if load_err != .None && load_err != .Not_Found {
			fmt.eprintfln("ternshift: expert heat profile %q rejected (%v), starting cold", engine.profile_path, load_err)
		}
	}
	options := qwen4_vk_exec_options(vram_budget_bytes, threads, profile, low_priority, cli_accuracy)
	options.prefetch_router_q8 = cli_prefetch_router_q8 && mtp_reserve == 0
	options.max_seq = state.max_seq
	options.reserved_vram_bytes = mtp_reserve
	options.slab_limit = slab_limit
	options.dynamic_vram = true
	options.cache_type_k = session.cache_type_k
	options.cache_type_v = session.cache_type_v
	options.vram_reserve = model.os_profile_vram_reserve(low_priority ? .Balanced : .Performance)
	options.on_submit_timeout = session_watchdog(Session_Options{serve_mode = serve_mode})
	options.residency_profile = len(engine.profile.scores) > 0 ? &engine.profile : nil
	options.profile_path = engine.profile_path
	exec_err := model.qwen4_vk_hybrid_init(&engine.exec, &session.qwen4, options)
	if exec_err != .None {
		failure = model.qwen4_vk_hybrid_error_string(exec_err)
		if exec_err == .Unsupported_Weights {
			// Name the expert dtype when that is the cause; geometry limits keep
			// the generic message.
			if check := model.qwen4_vk_expert_check(&session.qwen4); check.count > 0 {
				failure = fmt.tprintf("%s: %s", failure, model.backend_vulkan_blocked_string(check))
			}
		}
		if exec_err == .Context_Exceeds_VRAM {
			failure = fmt.tprintf("%s (requested context: %d tokens)", failure, budget)
		}
		if exec_err == .Vulkan {
			if vk_err := model.qwen4_vk_hybrid_last_vk_error(&engine.exec); vk_err != .None {
				failure = fmt.tprintf("%s (%s)", failure, vk.vk_error_string(vk_err))
			}
		}
		tensor.thread_pool_destroy(&engine.pool)
		cpu.scratch_destroy(&engine.scratch)
		model.qwen4_state_destroy(&engine.state)
		model.residency_profile_destroy(&engine.profile)
		delete(engine.profile_path)
		free(engine)
		return
	}
	session.engine = engine
	return ""
}

// destroy_session releases every buffer of a session and frees the session
// itself.
destroy_session :: proc(session: ^Session) {
	if session == nil {
		return
	}
	close_session(session)
	free(session)
}

// close_session releases every buffer of a session, leaving a zero value behind.
// A nil session and a second call are no-ops.
close_session :: proc(session: ^Session) {
	if session == nil {
		return
	}
	if session.vram_limited {
		vk.set_vram_limit(0)
	}
	// The spec state borrows the engine's executor and the MTP weights
	// mapping, so it dies before both.
	if session.spec != nil {
		model.qwen4_vk_spec_destroy(session.spec)
		free(session.spec)
		session.spec = nil
	}
	if session.spec_weights != nil {
		model.qwen4_mtp_weights_destroy(session.spec_weights)
		free(session.spec_weights)
		session.spec_weights = nil
	}
	if session.lfm_spec != nil {
		model.lfm3_vk_spec_destroy(session.lfm_spec)
		free(session.lfm_spec)
		session.lfm_spec = nil
	}
	if session.lfm_cpu_dflash2 != nil {
		model.lfm3_cpu_dflash2_destroy(session.lfm_cpu_dflash2)
		free(session.lfm_cpu_dflash2)
		session.lfm_cpu_dflash2 = nil
	}
	if session.lfm_dflash2 != nil {
		model.lfm3_vk_dflash2_destroy(session.lfm_dflash2)
		free(session.lfm_dflash2)
		session.lfm_dflash2 = nil
	}
	tokenizer.destroy(&session.tokenizer)
	if session.arch == .Inkling2 {
		if session.dflash.target != nil {
			model.dflash_state_destroy(&session.dflash)
		}
		model.dflash_weights_destroy(&session.draft_weights)
		gguf.close(session.draft_file)
	} else if session.arch == .Lfm3 && session.draft_file != nil {
		gguf.close(session.draft_file)
		session.draft_file = nil
	}
	// The speech engine borrows the projector and the Vulkan context, so engine
	// teardown precedes closing the projector.
	session_destroy_engine(session)
	if session.has_projector {
		mmproj.close(&session.projector)
	}
	switch session.arch {
	case .Inkling2:
		model.inkling2_weights_destroy(&session.inkling2)
	case .Qwen4:
		model.qwen4_weights_destroy(&session.qwen4)
	case .Lfm3:
		model.lfm3_weights_destroy(&session.weights)
	}
	model.lora_destroy(session.lora)
	gguf.close(session.file)
	session^ = {}
}

// session_destroy_engine releases whichever engine is attached and leaves
// `session.engine` nil. Speech and depth engines that borrow the projector and
// Vulkan context are torn down before the main executor.
@(private)
session_destroy_engine :: proc(session: ^Session) {
	switch engine in session.engine {
	case ^Inkling2_Vk_Engine:
		model.inkling2_vk_destroy(engine)
		free(engine)
	case ^model.Inkling2_State:
		model.inkling2_state_destroy(engine)
		free(engine)
	case ^Lfm3_Cpu_Engine:
		tensor.thread_pool_destroy(&engine.pool)
		model.decision_workspace_destroy(&engine.decision)
		cpu.scratch_destroy(&engine.scratch)
		model.lfm3_state_destroy(&engine.state)
		free(engine)
	case ^Lfm3_Vk_Engine:
		if engine.speech_ready {
			model.lfm3a_vk_destroy(&engine.speech)
		}
		if engine.depth_ready {
			mmproj.lfm3a_depth_destroy(&engine.depth)
		}
		if engine.has_pool {
			tensor.thread_pool_destroy(&engine.pool)
		}
		model.vision_vk_destroy(&engine.vision)
		model.lfm3_vk_destroy(&engine.exec)
		free(engine)
	case ^Qwen4_Cpu_Engine:
		tensor.thread_pool_destroy(&engine.pool)
		cpu.scratch_destroy(&engine.scratch)
		model.qwen4_state_destroy(&engine.state)
		free(engine)
	case ^Qwen4_Vk_Engine:
		model.qwen4_vk_hybrid_destroy(&engine.exec)
		model.residency_profile_destroy(&engine.profile)
		delete(engine.profile_path)
		tensor.thread_pool_destroy(&engine.pool)
		cpu.scratch_destroy(&engine.scratch)
		model.qwen4_state_destroy(&engine.state)
		free(engine)
	}
	session.engine = nil
}

session_set_lora :: proc(session: ^Session, path: string, scale: f32 = 1, startup := false) -> (failure: string) {
	heap := runtime.heap_allocator()
	adapter: ^model.LoRA_Adapter
	if path != "" {
		if session.arch == .Inkling2 {
			return strings.clone("LoRA adapters require an LFM3 or Qwen4 session", heap)
		}
		if !model.lora_scale_is_valid(scale) {
			return strings.clone("LoRA scale must be finite and positive", heap)
		}
		adapter, failure = model.lora_load(path, session.file, heap)
		if failure != "" {
			return failure
		}
		adapter.user_scale = scale
	}
	switch engine in session.engine {
	case ^Lfm3_Vk_Engine:
		failure = model.lfm3_vk_set_lora(&engine.exec, adapter, heap)
	case ^Qwen4_Vk_Engine:
		failure = model.qwen4_vk_hybrid_set_lora(&engine.exec, adapter, heap)
	case ^Lfm3_Cpu_Engine, ^Qwen4_Cpu_Engine:
	case ^Inkling2_Vk_Engine, ^model.Inkling2_State, nil:
		if adapter != nil {
			failure = strings.clone("LoRA adapters need an active model engine", heap)
		}
	}
	if failure != "" {
		model.lora_destroy(adapter)
		return failure
	}
	old := session.lora
	session.lora = adapter
	switch session.arch {
	case .Lfm3:
		session.weights.lora = adapter
	case .Qwen4:
		session.qwen4.lora = adapter
	case .Inkling2:
	}
	if !startup {
		session_reset(session)
	}
	model.lora_destroy(old)
	return ""
}

// session_on_gpu reports whether the session runs any stage on the Vulkan device.
session_on_gpu :: proc(session: ^Session) -> bool {
	switch engine in session.engine {
	case ^Lfm3_Cpu_Engine, ^Qwen4_Cpu_Engine, ^model.Inkling2_State:
		return false
	case ^Lfm3_Vk_Engine, ^Qwen4_Vk_Engine, ^Inkling2_Vk_Engine:
		return true
	}
	return false
}

// session_device_name is the backend label reports print.
session_device_name :: proc(session: ^Session) -> string {
	return session_on_gpu(session) ? "vk" : "cpu"
}

// session_profile_name is the execution profile label reports print.
session_profile_name :: proc(session: ^Session) -> string {
	switch session.exec_profile {
	case .Balanced:
		return "balanced"
	case .Performance:
		return "performance"
	}
	return "balanced"
}

session_submission_failure :: proc(session: ^Session) -> string {
	status: vk.Vk_Error
	#partial switch engine in session.engine {
	case ^Lfm3_Vk_Engine:
		status = vk.submission_status(&engine.exec.ctx)
		if status == .None && engine.exec.submission_failed {
			return model.lfm3_vk_error_string(.Submit_Failed)
		}
	case ^Qwen4_Vk_Engine:
		status = vk.submission_status(&engine.exec.ctx)
	}
	return status == .None ? "" : vk.vk_error_string(status)
}

// session_prefill_chunk is the caller's batch size. Vulkan executors may split
// the batch further according to the model work and device grid limits.
session_prefill_chunk :: proc(session: ^Session) -> int {
	// The Qwen4 Vulkan executor sizes its own chunks; a larger batch lets each
	// routed expert see more rows per grouped GEMM.
	if session != nil {
		if _, ok := session.engine.(^Inkling2_Vk_Engine); ok {
			return model.INKLING2_VK_PREFILL_CHUNK
		}
		if engine, ok := session.engine.(^Qwen4_Vk_Engine); ok {
			return model.qwen4_vk_hybrid_prefill_chunk(&engine.exec)
		}
	}
	return PREFILL_CHUNK
}

// session_reset clears every cache and history so the engine can serve a fresh
// sequence.
session_reset :: proc(session: ^Session) {
	switch engine in session.engine {
	case ^Inkling2_Vk_Engine:
		inkling2_vk_check(model.inkling2_vk_reset(engine))
	case ^model.Inkling2_State:
		model.inkling2_state_reset(engine)
	case ^Lfm3_Cpu_Engine:
		model.lfm3_state_reset(&engine.state)
	case ^Lfm3_Vk_Engine:
		vk_check(model.lfm3_vk_reset(&engine.exec), "state reset")
	case ^Qwen4_Cpu_Engine:
		model.qwen4_state_reset(&engine.state)
	case ^Qwen4_Vk_Engine:
		qwen4_vk_check(model.qwen4_vk_hybrid_wait_pending(&engine.exec), "state reset")
		qwen4_vk_check(model.qwen4_vk_hybrid_drain_promotions(&engine.exec), "state reset")
		model.qwen4_state_reset(&engine.state)
	}
}

inkling2_vk_check :: proc(err: vk.Vk_Error) {
	if err != .None {
		fail(fmt.tprintf("Inkling2 Vulkan execution failed (%s)", vk.vk_error_string(err)))
	}
}

// session_dflash_round runs one DSpark round: it drafts at most
// session.draft_steps tokens after `anchor` and writes the accepted ones and
// the trunk's next token to `output`.
session_dflash_round :: proc(session: ^Session, anchor: i32, output, stops: []i32) -> int {
	steps := session.draft_steps > 0 ? session.draft_steps : model.DFLASH_BLOCK-1
	capped := output[:min(len(output), steps+1)]
	if engine, gpu := session.engine.(^Inkling2_Vk_Engine); gpu {
		written, err := model.inkling2_vk_dflash_round(engine, anchor, capped, stops)
		inkling2_vk_check(err)
		return written
	}
	return model.dflash_round(&session.inkling2, &session.dflash, anchor, capped, stops)
}

session_forward_multimodal :: proc(session: ^Session, input: model.Multimodal_Input, compute_logits := true) -> ([]f32, bool) {
	#partial switch engine in session.engine {
	case ^model.Inkling2_State:
		return model.inkling2_forward_multimodal(&session.inkling2, engine, input, compute_logits)
	case ^Inkling2_Vk_Engine:
		logits, err := model.inkling2_vk_forward_multimodal(engine, input, compute_logits)
		return logits, err == .None
	case ^Lfm3_Cpu_Engine:
		return model.lfm3_forward_multimodal(&session.weights, &engine.state, &engine.scratch, &engine.pool, input, compute_logits)
	case ^Lfm3_Vk_Engine:
		// Every multimodal prompt follows a session reset, so it starts at 0.
		logits, err := model.lfm3_vk_forward_multimodal(&engine.exec, input, 0, compute_logits)
		return logits, err == .None
	case ^Qwen4_Cpu_Engine:
		return model.qwen4_forward_multimodal(&session.qwen4, &engine.state, &engine.scratch, &engine.pool, input, compute_logits)
	case ^Qwen4_Vk_Engine:
		logits, err := model.qwen4_vk_hybrid_forward_multimodal(
			&session.qwen4, &engine.state, &engine.scratch, &engine.pool, &engine.exec, input, compute_logits,
		)
		return logits, err == .None
	}
	return nil, false
}

// session_forward_tokens runs `tokens` starting at `start_pos`, optionally
// returning the logits of the last token. The result borrows engine storage and
// stays valid until the next forward call.
session_forward_tokens :: proc(
	session: ^Session,
	tokens: []i32,
	start_pos: int,
	compute_last_logits: bool,
) -> []f32 {
	switch engine in session.engine {
	case ^Inkling2_Vk_Engine:
		logits, err := model.inkling2_vk_forward(engine, tokens, start_pos, compute_last_logits)
		inkling2_vk_check(err)
		return logits
	case ^model.Inkling2_State:
		logits, ok := model.inkling2_forward(&session.inkling2, engine, tokens, start_pos, compute_last_logits)
		if !ok {
			fail("Inkling2 token or position outside the session bounds")
		}
		return logits
	case ^Lfm3_Cpu_Engine:
		return model.lfm3_forward_batch(
			w = &session.weights,
			state = &engine.state,
			scratch = &engine.scratch,
			pool = &engine.pool,
			token_ids = tokens,
			start_pos = start_pos,
			compute_last_logits = compute_last_logits,
		)
	case ^Lfm3_Vk_Engine:
		logits, err := session_lfm3_batch(engine, tokens, start_pos, compute_last_logits)
		vk_check(err, "prefill")
		return logits
	case ^Qwen4_Cpu_Engine:
		logits, ok := model.qwen4_forward_tokens(
			&session.qwen4,
			&engine.state,
			&engine.scratch,
			&engine.pool,
			tokens,
			start_pos,
			compute_last_logits,
		)
		if !ok {
			fail("A Qwen4 router logit is not finite during prefill.")
		}
		return logits
	case ^Qwen4_Vk_Engine:
		if len(tokens) > 1 {
			logits, err := model.qwen4_vk_hybrid_forward_batch(
				&session.qwen4,
				&engine.state,
				&engine.scratch,
				&engine.pool,
				&engine.exec,
				tokens,
				start_pos,
				compute_logits = compute_last_logits,
			)
			qwen4_vk_check(err, "prefill", &engine.exec)
			return logits
		}
		logits, err := model.qwen4_vk_hybrid_forward_tokens(
			&session.qwen4,
			&engine.state,
			&engine.scratch,
			&engine.pool,
			&engine.exec,
			tokens,
			start_pos,
			compute_last_logits,
		)
		qwen4_vk_check(err, "prefill", &engine.exec)
		return logits
	}
	return nil
}

session_lfm3_batch :: proc(engine: ^Lfm3_Vk_Engine, tokens: []i32, position: int, compute_logits: bool) -> ([]f32, model.LFM3_Vk_Error) {
	ids := slice.reinterpret([]u32, tokens)
	return model.lfm3_vk_forward_batch(&engine.exec, ids, position, compute_logits)
}

// session_forward_token runs one token at `position` and returns its full logits.
session_forward_token :: proc(session: ^Session, token: i32, position: int) -> []f32 {
	switch engine in session.engine {
	case ^model.Inkling2_State, ^Inkling2_Vk_Engine:
		return session_forward_tokens(session, []i32{token}, position, true)
	case ^Lfm3_Cpu_Engine:
		return model.lfm3_forward_token(
			&session.weights,
			&engine.state,
			&engine.scratch,
			&engine.pool,
			token,
			position,
			true,
		)
	case ^Lfm3_Vk_Engine:
		ids := [1]u32{u32(token)}
		logits, err := model.lfm3_vk_forward_batch(&engine.exec, ids[:], position, true)
		vk_check(err, "decode")
		return logits
	case ^Qwen4_Cpu_Engine:
		logits, ok := model.qwen4_forward_token(
			&session.qwen4,
			&engine.state,
			&engine.scratch,
			&engine.pool,
			token,
			position,
			true,
		)
		if !ok {
			fail("A Qwen4 router logit is not finite during decode.")
		}
		return logits
	case ^Qwen4_Vk_Engine:
		logits, err := model.qwen4_vk_hybrid_forward_token(
			&session.qwen4,
			&engine.state,
			&engine.scratch,
			&engine.pool,
			&engine.exec,
			token,
			position,
			true,
		)
		qwen4_vk_check(err, "decode", &engine.exec)
		return logits
	}
	return nil
}

// session_greedy_token runs one token at `position` and returns the greedy choice
// for the next one. The LFM3 and Qwen4 Vulkan paths reduce the logits on the
// device and download only the per-workgroup candidates; every other engine takes the
// argmax of the returned logits.
session_greedy_token :: proc(session: ^Session, token: i32, position: int) -> i32 {
	if engine, on_gpu := session.engine.(^Inkling2_Vk_Engine); on_gpu {
		next, err := model.inkling2_vk_greedy(engine, token, position)
		inkling2_vk_check(err)
		return next
	}
	if engine, on_gpu := session.engine.(^Lfm3_Vk_Engine); on_gpu {
		index, err := model.lfm3_vk_forward_token_argmax(&engine.exec, u32(token), position)
		vk_check(err, "decode")
		return i32(index)
	}
	if engine, on_gpu := session.engine.(^Qwen4_Vk_Engine); on_gpu {
		next, err := model.qwen4_vk_hybrid_forward_token_argmax(
			&session.qwen4,
			&engine.state,
			&engine.scratch,
			&engine.pool,
			&engine.exec,
			token,
			position,
		)
		qwen4_vk_check(err, "decode", &engine.exec)
		return next
	}
	return argmax_token(session_forward_token(session, token, position))
}

// session_forward_all_logits writes one row of logits per token of `tokens` into
// `out`, which must hold len(tokens) * vocab floats. LFM3's Vulkan executor uses
// its configured scorer depth; Qwen4's hybrid prefill projects every row into
// its batch logits buffer.
session_forward_all_logits :: proc(session: ^Session, tokens: []i32, start_pos: int, out: []f32) {
	switch engine in session.engine {
	case ^Inkling2_Vk_Engine:
		_, err := model.inkling2_vk_forward(engine, tokens, start_pos, all = out)
		inkling2_vk_check(err)
	case ^model.Inkling2_State:
		if _, ok := model.inkling2_forward(&session.inkling2, engine, tokens, start_pos, all = out); !ok {
			fail("invalid Inkling2 scoring batch")
		}
	case ^Lfm3_Cpu_Engine:
		_ = model.lfm3_forward_batch_logits(
			w = &session.weights,
			state = &engine.state,
			scratch = &engine.scratch,
			pool = &engine.pool,
			token_ids = tokens,
			start_pos = start_pos,
			out = out,
		)
	case ^Lfm3_Vk_Engine:
		vocab := session.weights.cfg.vocab_size
		if engine.exec.score_batch <= 0 {
			for token, index in tokens {
				logits := session_forward_token(session, token, start_pos + index)
				copy(out[index*vocab:(index + 1)*vocab], logits)
			}
		} else {
			ids := make([]u32, len(tokens))
			defer delete(ids)
			for token, index in tokens {
				ids[index] = u32(token)
			}
			offset := 0
			for offset < len(tokens) {
				taken := min(engine.exec.score_batch, len(tokens) - offset)
				vk_check(
					model.lfm3_vk_forward_batch_logits(
						&engine.exec,
						ids[offset:offset + taken],
						start_pos + offset,
						out[offset*vocab:(offset + taken)*vocab],
					),
					"perplexity scoring",
				)
				offset += taken
			}
		}
	case ^Qwen4_Cpu_Engine:
		vocab := session.qwen4.cfg.vocab_size
		for token, index in tokens {
			logits, ok := model.qwen4_forward_token(
				&session.qwen4,
				&engine.state,
				&engine.scratch,
				&engine.pool,
				token,
				start_pos+index,
			)
			if !ok {
				fail("A Qwen4 router logit is not finite during perplexity scoring.")
			}
			copy(out[index*vocab:(index+1)*vocab], logits)
		}
	case ^Qwen4_Vk_Engine:
		_, err := model.qwen4_vk_hybrid_forward_batch(
			&session.qwen4,
			&engine.state,
			&engine.scratch,
			&engine.pool,
			&engine.exec,
			tokens,
			start_pos,
			all_logits = out,
		)
		qwen4_vk_check(err, "perplexity scoring", &engine.exec)
	}
}

// session_profile_set turns GPU timestamps on or off for the Vulkan backend. Turning
// them on clears the accumulated timings; turning them off keeps what was recorded
// so it can still be printed. It does nothing on the CPU.
session_profile_set :: proc(session: ^Session, enabled: bool) {
	switch engine in session.engine {
	case ^Lfm3_Vk_Engine:
		if enabled {
			model.lfm3_vk_profile_reset(&engine.exec)
		}
		model.lfm3_vk_profile_enable(&engine.exec, enabled)
	case ^Qwen4_Vk_Engine:
		if enabled {
			model.qwen4_vk_hybrid_profile_reset(&engine.exec)
		}
		engine.exec.profile_enabled = enabled
	case ^Lfm3_Cpu_Engine, ^Qwen4_Cpu_Engine, ^model.Inkling2_State, ^Inkling2_Vk_Engine:
	}
}

// session_print_profile writes the per-op GPU timing table to stderr. Times are
// averaged over the forwards recorded since the last reset.
session_print_profile :: proc(session: ^Session) {
	switch engine in session.engine {
	case ^Lfm3_Vk_Engine:
		lfm3_print_profile(engine)
	case ^Qwen4_Vk_Engine:
		qwen4_print_profile(engine)
	case ^Lfm3_Cpu_Engine, ^Qwen4_Cpu_Engine, ^model.Inkling2_State, ^Inkling2_Vk_Engine:
	}
}

// lfm3_print_profile writes the LFM3 per-op table.
@(private)
lfm3_print_profile :: proc(engine: ^Lfm3_Vk_Engine) {
	profile := &engine.exec.profile
	if profile.forwards == 0 {
		fmt.eprintfln("vk profile: no GPU timestamps were recorded (timestamp queries unavailable?)")
		return
	}

	total: u64 = 0
	for ns in profile.ns {
		total += ns
	}
	forwards := f64(profile.forwards)
	fmt.eprintfln(
		"vk profile: %d forwards, GPU %.3f ms per forward",
		profile.forwards,
		f64(total)/forwards/1e6,
	)
	fmt.eprintfln("  %-12s %10s %12s %14s %8s", "op", "dispatches", "total ms", "us/forward", "share")
	for index in 0 ..< model.LFM3_VK_OP_COUNT {
		op := model.LFM3_Vk_Op(index)
		if profile.calls[op] == 0 {
			continue
		}
		share := total > 0 ? f64(profile.ns[op])/f64(total)*100 : 0
		fmt.eprintfln(
			"  %-12s %10d %12.3f %14.1f %7.1f%%",
			model.lfm3_vk_op_name(op),
			profile.calls[op],
			f64(profile.ns[op])/1e6,
			f64(profile.ns[op])/forwards/1e3,
			share,
		)
	}
}

// qwen4_print_profile writes the Qwen4 hybrid stage table. Stages overlap (the
// CPU expert tier runs beside the GPU submission), so the rows are wall-clock
// spans, not a partition of the forward.
@(private)
qwen4_print_profile :: proc(engine: ^Qwen4_Vk_Engine) {
	profile := model.qwen4_vk_hybrid_profile(&engine.exec)
	if profile.forwards == 0 {
		fmt.eprintfln("vk profile: no Qwen4 forwards were recorded since the last reset")
		return
	}
	forwards := f64(profile.forwards)
	fmt.eprintfln(
		"vk profile: %d forwards, %.3f ms per forward",
		profile.forwards,
		f64(profile.total_ns)/forwards/1e6,
	)
	fmt.eprintfln("  %-14s %12s %14s", "stage", "total ms", "us/forward")
	stages := [?]struct {
		name: string,
		ns:   u64,
	}{
		{"route", profile.route_ns},
		{"upload", profile.upload_ns},
		{"gpu experts", profile.gpu_experts_ns},
		{"cpu experts", profile.cpu_experts_ns},
		{"wait", profile.wait_ns},
		{"combine", profile.combine_ns},
		{"trunk", profile.trunk_ns},
		{"moe", profile.moe_ns},
		{"head", profile.head_ns},
		{"logits", profile.logits_ns},
	}
	for stage in stages {
		if stage.ns == 0 {
			continue
		}
		fmt.eprintfln(
			"  %-14s %12.3f %14.1f",
			stage.name,
			f64(stage.ns)/1e6,
			f64(stage.ns)/forwards/1e3,
		)
	}
	counters := model.qwen4_vk_hybrid_counters(&engine.exec)
	fmt.eprintfln(
		"  experts: %d gpu, %d cpu on the last step; %d uploads",
		counters.last_gpu_experts,
		counters.last_cpu_experts,
		counters.uploads,
	)
	fmt.eprintfln(
		"  totals: %d gpu experts, %d cpu experts, %d expert dispatches, %d batched blocks; %d resident slabs",
		counters.gpu_experts,
		counters.cpu_experts,
		counters.expert_dispatches,
		counters.batched_blocks,
		counters.resident_slabs,
	)
}

// session_vocab_size is the vocabulary width the sampler and the scoring
// buffers of a command must size themselves to.
session_vocab_size :: proc(session: ^Session) -> int {
	switch session.arch {
	case .Inkling2:
		return session.inkling2.cfg.n_vocab_unpadded
	case .Lfm3:
		return session.weights.cfg.vocab_size
	case .Qwen4:
		return session.qwen4.cfg.vocab_size
	}
	return 0
}

// qwen4_vk_check turns a hybrid executor failure into a CLI failure with the
// stage that hit it.
@(private)
qwen4_vk_check :: proc(err: model.Qwen4_Vk_Hybrid_Error, stage: string, executor: ^model.Qwen4_Vk_Hybrid_Executor = nil) {
	if err == .None {
		return
	}
	if err == .Vulkan && executor != nil {
		fail(fmt.tprintf("Qwen4 %s failed: %s (%s)", stage, model.qwen4_vk_hybrid_error_string(err), vk.vk_error_string(executor.last_vk_error)))
	}
	fail(fmt.tprintf("Qwen4 %s failed: %s", stage, model.qwen4_vk_hybrid_error_string(err)))
}

@(private)
session_watchdog :: proc(options: Session_Options) -> (callback: proc(timeout_ns: u64) -> !) {
	if options.serve_mode {
		return nil
	}
	return fail_gpu_watchdog
}

@(private)
fail_gpu_watchdog :: proc(timeout_ns: u64) -> ! {
	fail(fmt.tprintf("Vulkan submission did not signal its fence within %.1f seconds. Exiting with GPU work pending.", f64(timeout_ns) / 1e9))
}

// vk_check turns a Vulkan executor failure into a CLI failure with the stage that
// hit it.
@(private)
vk_check :: proc(err: model.LFM3_Vk_Error, stage: string) {
	if err != .None {
		fail(fmt.tprintf("Vulkan %s failed: %s", stage, model.lfm3_vk_error_string(err)))
	}
}

// argmax_token picks the highest logit, the greedy choice a temperature of zero
// makes.
@(private)
argmax_token :: proc(logits: []f32) -> i32 {
	if len(logits) == 0 {
		return -1
	}
	best := 0
	for logit, index in logits {
		if logit > logits[best] {
			best = index
		}
	}
	return i32(best)
}

// vram_used_bytes reads the VRAM in use from the first DRM card that exposes the
// amdgpu counter. It reports false when no card does, for example on the CPU.
vram_used_bytes :: proc() -> (bytes: u64, ok: bool) {
	for card in 0 ..< 16 {
		path := fmt.tprintf("/sys/class/drm/card%d/device/mem_info_vram_used", card)
		data, read_err := os.read_entire_file(path, context.allocator)
		if read_err != nil {
			continue
		}
		value, parsed := strconv.parse_u64(strings.trim_space(string(data)))
		delete(data, context.allocator)
		if parsed {
			return value, true
		}
	}
	return 0, false
}

// peak_rss_mib reports the process resident-set high-water mark in MiB, read from
// /proc/self/status. A platform without that file reports zero.
@(private)
peak_rss_mib :: proc() -> f64 {
	data, read_err := os.read_entire_file("/proc/self/status", context.allocator)
	if read_err != nil {
		return 0
	}
	defer delete(data, context.allocator)

	text := string(data)
	label := "VmHWM:"
	index := strings.index(text, label)
	if index < 0 {
		return 0
	}
	rest := text[index + len(label):]
	first, last := -1, -1
	for byte, position in rest {
		digit := byte >= '0' && byte <= '9'
		if digit && first < 0 {
			first = position
		}
		if !digit && first >= 0 {
			last = position
			break
		}
	}
	if first < 0 {
		return 0
	}
	if last < 0 {
		last = len(rest)
	}
	kibibytes, ok := strconv.parse_f64(rest[first:last])
	if !ok {
		return 0
	}
	return kibibytes/1024.0
}

// report_stats writes the throughput and memory block every timing command
// shares.
@(private)
report_stats :: proc(
	label: string,
	pp_tokens: int,
	pp_seconds: f64,
	tg_tokens: int,
	tg_seconds: f64,
	ttft_seconds: f64,
) {
	pp_rate := pp_seconds > 0 ? f64(pp_tokens)/pp_seconds : 0
	tg_rate := tg_seconds > 0 ? f64(tg_tokens)/tg_seconds : 0
	fmt.eprintfln(
		"%s: pp%d %.2f tok/s | tg%d %.2f tok/s | TTFT %.1f ms | Peak RSS %.0f MiB",
		label,
		pp_tokens,
		pp_rate,
		tg_tokens,
		tg_rate,
		ttft_seconds*1000.0,
		peak_rss_mib(),
	)
}

// file_stem is the model file name without directories, used in report labels.
@(private)
file_stem :: proc(path: string) -> string {
	return filepath.base(path)
}

// seconds_since converts a stopwatch reading to seconds.
@(private)
seconds_since :: proc(started: time.Tick) -> f64 {
	return time.duration_seconds(time.tick_since(started))
}

@(test)
model_arch_follows_the_gguf_architecture :: proc(t: ^testing.T) {
	arch, ok := model_arch_from_architecture(model.LFM3_ARCHITECTURE)
	testing.expect(t, ok, "lfm3 must be a known architecture")
	testing.expect_value(t, arch, Model_Arch.Lfm3)

	for name in ([]string{"inkling2", "inkling2_loop"}) {
		arch, ok = model_arch_from_architecture(name)
		testing.expect(t, ok && arch == .Inkling2)
	}

	arch, ok = model_arch_from_architecture("qwen4")
	testing.expect(t, ok, "qwen4 must be a known architecture")
	testing.expect_value(t, arch, Model_Arch.Qwen4)

	// The Qwen4 loader accepts the family prefix, so dispatch must too.
	arch, ok = model_arch_from_architecture("qwen3next")
	testing.expect(t, ok)
	testing.expect_value(t, arch, Model_Arch.Qwen4)

	_, ok = model_arch_from_architecture("llama")
	testing.expect(t, !ok, "an unknown architecture must be rejected")
}

@(test)
inkling2_cpu_session_vocabulary :: proc(t: ^testing.T) {
	session := Session{arch = .Inkling2}
	session.inkling2.cfg.n_vocab_padded = 201024
	session.inkling2.cfg.n_vocab_unpadded = 200058
	testing.expect_value(t, session_vocab_size(&session), 200058)
	testing.expect(t, model.inkling2_backend_select(.Auto).backend == .Cpu)
	testing.expect(t, model.inkling2_backend_select(.Cpu).backend == .Cpu)
	testing.expect(t, model.inkling2_backend_select(.Vulkan).backend == .None)
	testing.expect(t, cache_types_error(.Inkling2, {cache_type_k = .F16, cache_type_v = .Q4_0}) == "")
	testing.expect(t, cache_types_error(.Inkling2, {cache_type_v = .BF16}) != "")
}

@(test)
session_resource_limits :: proc(t: ^testing.T) {
	allowed := []string{VRAM_LIMIT_OPTION, RAM_LIMIT_OPTION}
	options := options_parse([]string{"--vram-limit-mib", "4096", "--ram-limit-mib=8192"}, allowed)
	defer options_destroy(&options)
	limits := session_options(&options)
	testing.expect_value(t, limits.vram_limit_bytes, u64(4) << 30)
	testing.expect_value(t, limits.ram_limit_bytes, u64(8) << 30)
	defaults := options_parse([]string{"--ram-limit-mib", "0"}, allowed)
	defer options_destroy(&defaults)
	testing.expect_value(t, session_options(&defaults).vram_limit_bytes, u64(0))
	testing.expect_value(t, session_options(&defaults).ram_limit_bytes, u64(0))
}

@(test)
clamp_positions_keeps_the_budget_inside_the_context :: proc(t: ^testing.T) {
	testing.expect_value(t, clamp_positions(0, 2048), 2048)
	testing.expect_value(t, clamp_positions(-4, 2048), 2048)
	testing.expect_value(t, clamp_positions(512, 2048), 512)
	testing.expect_value(t, clamp_positions(4096, 2048), 2048)
}

@(test)
qwen4_vk_budget_comes_from_os_profile :: proc(t: ^testing.T) {
	// An idle 8 GiB card under the Balanced profile yields the 6.5 GiB
	// total-use ceiling as the budget the hybrid init must receive, which is the
	// known-safe value, not the 4600 MiB device cap it used before plumbing.
	snap := model.Linux_Resource_Snapshot {
		mem_total_bytes     = u64(16) << 30,
		mem_available_bytes = u64(12) << 30,
		vram_total_bytes    = u64(8) << 30,
		vram_used_bytes     = 0,
		physical_cores      = 8,
		logical_cores       = 16,
	}
	budget := model.os_profile_compute_budget(.Balanced, snap)
	ceiling := u64(8) << 30 - model.BALANCED_VRAM_MARGIN_BYTES - model.BALANCED_VRAM_SLACK_BYTES
	testing.expect_value(t, budget.vram_budget_bytes, ceiling)
	testing.expect(t, budget.vram_budget_bytes > model.QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES,
		"OS budget must exceed the old 4600 MiB cap")

	// And the layout derived from that budget sizes more slabs than the cap.
	before := model.residency_layout_for({
		dense_vram_bytes  = 2_500 << 20,
		kv_ssm_vram_bytes = 256 << 20,
		expert_slab_bytes = 1_900_000,
		total_experts     = 40 * 256,
		vram_budget_bytes = model.QWEN4_VK_HYBRID_DEFAULT_VRAM_BUDGET_BYTES,
	})
	after := model.residency_layout_for({
		dense_vram_bytes  = 2_500 << 20,
		kv_ssm_vram_bytes = 256 << 20,
		expert_slab_bytes = 1_900_000,
		total_experts     = 40 * 256,
		vram_budget_bytes = budget.vram_budget_bytes,
	})
	testing.expect(t, after.total_slabs > before.total_slabs, "larger budget must fit more slabs")
}

@(test)
qwen4_vk_budget_separates_unknown_vram_from_a_full_card :: proc(t: ^testing.T) {
	unknown := model.Resource_Budget{vram_budget_bytes = 0, vram_known = false}
	testing.expect_value(t, qwen4_vk_vram_budget_for(unknown), u64(0))

	full := model.Resource_Budget{vram_budget_bytes = 0, vram_known = true}
	testing.expect(
		t,
		qwen4_vk_vram_budget_for(full) == QWEN4_HYBRID_MIN_EXPLICIT_VRAM_BYTES,
		"a measured empty card must not fall back to auto-detection",
	)

	sized := model.Resource_Budget{vram_budget_bytes = u64(7) << 30, vram_known = true}
	testing.expect_value(t, qwen4_vk_vram_budget_for(sized), u64(7) << 30)
}

@(test)
qwen4_sessions_label_their_backend_and_vocabulary :: proc(t: ^testing.T) {
	gpu := new(Qwen4_Vk_Engine)
	defer free(gpu)
	session := Session {
		arch   = .Qwen4,
		qwen4  = {cfg = {vocab_size = 248_320}},
		engine = gpu,
	}
	testing.expect_value(t, session_device_name(&session), "vk")
	testing.expect(t, session_on_gpu(&session))
	testing.expect_value(t, session_vocab_size(&session), 248_320)
	testing.expect_value(t, session_prefill_chunk(&session), model.qwen4_vk_hybrid_prefill_chunk(&gpu.exec))

	cpu := new(Qwen4_Cpu_Engine)
	defer free(cpu)
	session.engine = cpu
	testing.expect_value(t, session_device_name(&session), "cpu")
	testing.expect(t, !session_on_gpu(&session))
}
