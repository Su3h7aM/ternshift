package main

@(require) import "core:fmt"
@(require) import "core:path/filepath"
@(require) import "core:strconv"
@(require) import "core:strings"
@(require) import gguf "./gguf"
@(require) import model "./model"
@(require) import tensor "./tensor"
@(require) import tracy "./tracy"
@(require) import vk "./vk"

when tracy.ENABLED {
	@(private)
	run_trace_add :: proc(text: ^strings.Builder, key, value: string) {
		if value == "" {
			return
		}
		strings.write_byte(text, ' ')
		strings.write_string(text, key)
		strings.write_byte(text, '=')
		for index in 0 ..< len(value) {
			char := value[index]
			if char == ' ' || char == '\t' || char == '\n' || char == '\r' {
				char = '_'
			}
			strings.write_byte(text, char)
		}
	}

	@(private)
	run_trace_quant :: proc(file: ^gguf.File) -> string {
		weights: map[gguf.GGML_Type]u64
		defer delete(weights)
		for item in file.tensors {
			// The n-gram table is larger than the model and has its own type.
			if item.name == model.QWEN4_PLE_TABLE_NAME {
				continue
			}
			weights[item.type] += item.nbytes
		}
		best: gguf.GGML_Type
		best_bytes: u64
		for kind, bytes in weights {
			if bytes > best_bytes {
				best = kind
				best_bytes = bytes
			}
		}
		if best_bytes > 0 {
			if dtype, ok := model.dtype_from_ggml(best); ok {
				return tensor.dtype_name(dtype)
			}
		}
		return ""
	}

	@(private)
	run_trace_option_int :: proc(options: ^Options, name: string) -> int {
		if raw, found := options.named[name]; found {
			if value, ok := strconv.parse_int(raw); ok {
				return value
			}
		}
		return 0
	}
}

@(disabled = !tracy.ENABLED)
run_info :: proc(
	session: ^Session,
	options: ^Options,
	params: ^model.Sampler_Params = nil,
	seed_set := true,
) {
	when tracy.ENABLED {
		if session == nil || session.file == nil || options == nil {
			return
		}
		ctx := session_vk_context(session)
		vk.gpu_state_configure(ctx)
		buffer: [2048]u8
		text := strings.builder_from_bytes(buffer[:])
		strings.write_string(&text, "run.info")

		architecture, architecture_found := gguf.get_string(session.file, "general.architecture")
		if !architecture_found || architecture == "" {
			switch session.arch {
			case .Lfm3:
				architecture = "lfm3"
			case .Qwen4:
				architecture = "qwen4"
			case .Inkling2:
				architecture = "inkling2"
			}
		}
		run_trace_add(&text, "arch", architecture)
		run_trace_add(&text, "name", filepath.base(session.file.path))
		run_trace_add(&text, "quant", run_trace_quant(session.file))

		model_bytes: u64
		for shard in session.file.shards {
			model_bytes += shard.size
		}
		if model_bytes > 0 {
			fmt.sbprintf(&text, " model_bytes=%d", model_bytes)
		}
		if ctx == nil {
			run_trace_add(&text, "device", "cpu")
		} else {
			run_trace_add(&text, "device", vk.device_name(ctx) != "" ? vk.device_name(ctx) : "vk")
		}
		fmt.sbprintf(&text, " threads=%d", session.cpu_threads)
		fmt.sbprintf(&text, " ctx=%d", session.ctx)
		if chunk := session_prefill_chunk(session); chunk > 0 {
			fmt.sbprintf(&text, " chunk=%d", chunk)
		}

		spec := ""
		depth := 0
		draft_path, has_draft_path := options.named["draft-model"]
		if has_draft_path && draft_path != "" {
			#partial switch session.arch {
			case .Lfm3:
				spec = "dflash2"
				depth = model.DFLASH2_DEFAULT_TREE_NODES
				if value := run_trace_option_int(options, DRAFT_TREE_OPTION); value > 0 {
					depth = value
				}
			case .Inkling2:
				spec = "dspark"
				depth = model.DFLASH_BLOCK - 1
				if value := run_trace_option_int(options, DRAFT_STEPS_OPTION); value > 0 {
					depth = value
				}
			}
		} else {
			mtp := run_trace_option_int(options, "mtp")
			drafts := run_trace_option_int(options, "draft")
			if mtp > 0 {
				spec = "mtp"
				depth = mtp
			}
			if drafts > 0 {
				spec = spec == "" ? "ngram" : "mtp+ngram"
				depth = max(depth, drafts)
			}
		}
		run_trace_add(&text, "spec", spec)
		if depth > 0 {
			fmt.sbprintf(&text, " depth=%d", depth)
		}

		if session_on_gpu(session) {
			gpu_layers := 0
			switch session.arch {
			case .Lfm3:
				gpu_layers = session.weights.cfg.block_count
			case .Qwen4:
				gpu_layers = session.qwen4.cfg.trunk_block_count
			case .Inkling2:
				gpu_layers = len(session.inkling2.layers)
			}
			fmt.sbprintf(&text, " gpu_layers=%d", gpu_layers)
		}
		#partial switch engine in session.engine {
		case ^Qwen4_Vk_Engine:
			expert_bytes: u64
			for buffer in engine.exec.slab_pool {
				expert_bytes += buffer.size
			}
			if engine.exec.fitq_vk != nil {
				for buffer in engine.exec.fitq_vk.pool.arena_chunks {
					expert_bytes += buffer.size
				}
			}
			fmt.sbprintf(&text, " expert_cache_bytes=%d", expert_bytes)
		case ^Inkling2_Vk_Engine:
			fmt.sbprintf(&text, " expert_cache_bytes=%d", engine.expert_bytes)
		}

		if params != nil {
			fmt.sbprintf(&text, " temp=%g", f64(params.temp))
			fmt.sbprintf(&text, " top_k=%d", int(params.top_k))
			if seed_set {
				fmt.sbprintf(&text, " seed=%d", params.seed)
			}
		}

		build_buffer: [512]u8
		build := strings.builder_from_bytes(build_buffer[:])
		strings.write_string(&build, VERSION)
		if BUILD_COMMIT != "" {
			strings.write_byte(&build, '@')
			strings.write_string(&build, BUILD_COMMIT)
		}
		if BUILD_GIT_DIRTY {
			strings.write_string(&build, "-dirty")
		}
		if BUILD_FLAGS != "" {
			strings.write_byte(&build, ':')
			strings.write_string(&build, BUILD_FLAGS)
		}
		run_trace_add(&text, "build", strings.to_string(build))

		tracy.message(strings.to_string(text))
	}
}

@(disabled = !tracy.ENABLED)
run_prompt :: proc(ids: []i32) {
	when tracy.ENABLED {
		if len(ids) == 0 {
			return
		}
		buffer: [96]u8
		tracy.message(fmt.bprintf(buffer[:], "run.prompt tokens=%d hash=%016x", len(ids), quality_tokens_hash(ids)))
	}
}
