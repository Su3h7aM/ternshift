package model

import cpu "../cpu"
import gguf "../gguf"
import tensor "../tensor"
import tokenizer "../tokenizer"
import vk "../vk"
import "core:fmt"
import "core:hash"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:testing"
import modeldir "../modeldir"
import "core:time"

@(test)
test_qwen4_spec_decode_matrix :: proc(t: ^testing.T) {
	if !qwen4_vk_spec_full_enabled() {
		return
	}

	DECODE :: #config(QWEN4_SPEC_BENCH_DECODE, 128)
	#assert(DECODE > 0)
	variant := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_VARIANT", context.temp_allocator)
	mode := Execution_Profile.Balanced
	if profile, found := os.lookup_env("TERNSHIFT_TEST_QWEN4_SPEC_PROFILE", context.allocator); found {
		defer delete(profile)
		switch profile {
		case "", "balanced":
		case "performance":
			mode = .Performance
		case:
			testing.expectf(t, false, "unknown speculative benchmark profile %q", profile)
			return
		}
	}
	desktop := desktop_probe_open(mode)
	defer if desktop != nil {
		os.close(desktop)
	}
	configs := [?]struct {label: string, depth, active, shortlist: int, min_p: f32, ngram, gate: bool}{
		{"ngram-k4", 0, 0, 0, 0, true, true},
		{"mtp-k1", 1, 2, 16384, 0, false, false},
		{"mtp-k2", 2, 2, 16384, 0, false, false},
		{"mtp-k3", 3, 2, 16384, 0, false, false},
		{"mtp-k4", 4, 2, 16384, 0, false, false},
		{"mtp-k4-top1", 4, 1, 16384, 0, false, false},
		{"mtp-k4-top4", 4, 4, 16384, 0, false, false},
		{"mtp-k4-top8", 4, 8, 16384, 0, false, false},
		{"mtp-k4-short32768", 4, 8, 32768, 0, false, false},
		{"mtp-k4-full", 4, 8, 0, 0, false, false},
		{"mtp-k4-minp50", 4, 8, 16384, 0.5, false, false},
		{"mtp-k4-hybrid", 4, 8, 16384, 0.5, true, false},
		{"mtp-k3-gated", 3, 8, 16384, 0.5, true, true},
	}
	variants := strings.split(variant, ",", context.temp_allocator)
	plain_only := variant == "plain"
	for selected in variants {
		if variant == "" || plain_only {
			break
		}
		known := false
		for config in configs {
			known = known || config.label == selected
		}
		if !testing.expectf(t, known, "unknown speculative benchmark variant %q", selected) {
			return
		}
	}
	freeze := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_FREEZE_L1", context.temp_allocator) == "1"
	require_heat := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_SEED_HEAT", context.temp_allocator) == "1"
	slab_limit: int
	if limit := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_SLAB_LIMIT", context.temp_allocator); limit != "" {
		parsed, valid := strconv.parse_int(limit)
		if !testing.expectf(t, valid && parsed >= 0, "invalid expert slab limit %q", limit) {
			return
		}
		slab_limit = parsed
	}
	case_filter := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_CASE", context.temp_allocator)
	contexts := [?]int{128, 512, 1024, 8192}
	context_sizes := contexts[2:]
	if selection, found := os.lookup_env("TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT", context.allocator); found {
		defer delete(selection)
		switch selection {
		case "", "all":
		case "128":
			context_sizes = contexts[:1]
		case "512":
			context_sizes = contexts[1:2]
		case "1024":
			context_sizes = contexts[2:3]
		case "8192":
			context_sizes = contexts[3:]
		case:
			testing.expectf(t, false, "unknown speculative benchmark context %q", selection)
			return
		}
	}
	max_context := context_sizes[len(context_sizes)-1]
	max_seq := max_context + DECODE
	path := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_MODEL", context.temp_allocator)
	if path == "" {
		path = modeldir.resolve(QWEN4_FULL_MODEL_REL)
	}
	ngram := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_NGRAM", context.temp_allocator)
	file: ^gguf.File
	open_err: gguf.Error
	if ngram == "" {
		file, open_err = gguf.open(path, .Auto)
	} else {
		file, open_err = gguf.open_split_with_companion(path, ngram, QWEN4_PLE_TABLE_NAME, .Auto)
	}
	if !testing.expectf(t, open_err == .None, "open model: %v", open_err) {
		return
	}
	defer gguf.close(file)
	weights, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, load_err == .None, "load trunk: %v", load_err) {
		return
	}
	defer qwen4_weights_destroy(&weights)
	mtp_weights: Qwen4_Mtp_Weights
	if !plain_only {
		mtp_err: Qwen4_Error
		mtp_weights, mtp_err = qwen4_mtp_weights_load(file, weights.cfg)
		if !testing.expectf(t, mtp_err == .None, "load MTP: %v", mtp_err) {
			return
		}
	}
	defer qwen4_mtp_weights_destroy(&mtp_weights)
	tok, tokenizer_err := load_tokenizer(file)
	if !testing.expectf(t, tokenizer_err == .None, "load tokenizer: %v", tokenizer_err) {
		return
	}
	defer tokenizer.destroy(&tok)

	notes, notes_err := os.read_entire_file("docs/qwen4_mtp_spec.md", context.allocator)
	if !testing.expectf(t, notes_err == nil, "read context fixture: %v", notes_err) {
		return
	}
	defer delete(notes)
	source, source_err := os.read_entire_file("src/model/qwen4_mtp_vk.odin", context.allocator)
	if !testing.expectf(t, source_err == nil, "read context fixture: %v", source_err) {
		return
	}
	defer delete(source)
	background := fmt.aprintf("Reference notes:\n%s\n\nReference implementation:\n%s", string(notes), string(source))
	defer delete(background)
	corpus_file := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_PROMPT_FILE", context.temp_allocator)
	corpus_text: []u8
	defer delete(corpus_text)
	if corpus_file != "" {
		corpus_err: os.Error
		corpus_text, corpus_err = os.read_entire_file(corpus_file, context.allocator)
		if !testing.expectf(t, corpus_err == nil, "read benchmark prompt %q: %v", corpus_file, corpus_err) {
			return
		}
	}
	background_ids, background_err := tokenizer.encode(&tok, string(corpus_text) if corpus_file != "" else background, true)
	if !testing.expectf(t, background_err == .None && len(background_ids) >= max_context, "encode context fixture: %v, got %d tokens, want at least %d", background_err, len(background_ids), max_context) {
		return
	}
	defer delete(background_ids)

	state, state_err := qwen4_state_init(&weights, max_seq)
	if !testing.expectf(t, state_err == .None, "state init: %v", state_err) {
		return
	}
	defer qwen4_state_destroy(&state)
	scratch: cpu.Scratch
	if !testing.expect(t, cpu.scratch_init(&scratch, state.hidden) == nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	budget := os_profile_compute_budget(mode, linux_resource_snapshot_probe())
	pool: tensor.Thread_Pool
	if !testing.expect(t, tensor.thread_pool_init(&pool, max(1, budget.threads)) == .None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	executor: Qwen4_Vk_Hybrid_Executor
	timeout :: proc(timeout_ns: u64) -> ! {
		fmt.eprintfln("[qwen4-spec] aborting after fence timeout (%v ns)", timeout_ns)
		os.exit(1)
	}
	resident_experts := QWEN4_MTP_GPU_DEFAULT_RESIDENT
	if env_res, ok := os.lookup_env("TERNSHIFT_TEST_QWEN4_SPEC_RESIDENT", context.allocator); ok {
		defer delete(env_res)
		if parsed, parse_ok := strconv.parse_int(env_res); parse_ok && parsed > 0 {
			resident_experts = parsed
		}
	}
	reserve: u64
	if !plain_only {
		reserve_err: Qwen4_Mtp_Vk_Error
		reserve, reserve_err = qwen4_mtp_vk_shared_reserve_bytes(&mtp_weights, max_seq+1, resident_experts)
		if !testing.expect_value(t, reserve_err, Qwen4_Mtp_Vk_Error.None) {
			return
		}
	}
	profile_verify := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_PROFILE_VERIFY", context.temp_allocator) == "1"
	profile_shaders := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_PROFILE_SHADERS", context.temp_allocator) == "1"
	check_quality := os.get_env("TERNSHIFT_TEST_QWEN4_SPEC_QUALITY", context.temp_allocator) == "1"
	options := Qwen4_Vk_Hybrid_Options {
		max_seq = max_seq,
		vram_total_bytes = max(1, budget.vram_budget_bytes) if budget.vram_known else 0,
		reserved_vram_bytes = max(reserve, 256 << 20),
		cpu_threads = max(1, budget.threads),
		slab_limit = slab_limit,
		low_priority = budget.gpu.low_priority,
		profile = profile_verify,
		on_submit_timeout = timeout,
	}
	heat: Residency_Profile
	heat_path: string
	defer residency_profile_destroy(&heat)
	defer delete(heat_path)
	heat_err := Residency_Profile_Error.Not_Found
	if !residency_profile_disk_cache_disabled() {
		heat, heat_path, heat_err = residency_profile_open_for_model(file, weights.cfg.trunk_block_count, weights.cfg.expert_count)
		if heat_err == .None {
			options.residency_profile = &heat
		} else if heat_err != .Not_Found {
			fmt.eprintfln("[qwen4-spec] expert heat profile %q rejected (%v), starting cold", heat_path, heat_err)
		}
	}
	if require_heat && !testing.expectf(t, heat_err == .None, "cannot seed expert heat from %q: %v", heat_path, heat_err) {
		return
	}
	init_err := qwen4_vk_hybrid_init(&executor, &weights, options)
	if !testing.expectf(t, init_err == .None, "init executor: %v (%v)", init_err, executor.last_vk_error) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	seeded_slabs := executor.residency.used_slabs
	if require_heat && !testing.expectf(t, seeded_slabs > 0, "expert heat profile %q populated no slabs", heat_path) {
		return
	}
	if !testing.expect(t, executor.trunk_enabled, "matrix requires the GPU trunk") {
		return
	}
	warmup_stamp := desktop_probe_stamp(desktop)
	if warm_err := qwen4_vk_hybrid_warmup(&executor); !testing.expect_value(t, warm_err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	desktop_probe_phase(desktop, "executor warmup", warmup_stamp)

	prefix, prompt_snapshot: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&prefix, &executor, &state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy(&prefix)
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&prompt_snapshot, &executor, &state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy(&prompt_snapshot)
	spec: Qwen4_Vk_Spec_State
	vram_before := qwen4_vk_hybrid_vram_used_bytes(&executor.ctx)
	if !plain_only {
		spec_err := qwen4_vk_spec_init(
			&spec, &executor, &state, &mtp_weights, {
				enable_mtp = true, enable_ngram = true, max_draft_mtp = 4, mtp_shortlist_capacity = 32768,
				mtp_gpu = {resident_experts = resident_experts, persist_heat = true},
			}, &pool,
		)
		if !testing.expectf(t, spec_err == .None, "init spec: %v (%v)", spec_err, spec.last_mtp_err) {
			return
		}
	}
	defer qwen4_vk_spec_destroy(&spec)
	shortlist := spec.shortlist
	defer spec.shortlist = shortlist
	mtp_bytes := spec.mtp.vram_device_bytes + spec.mtp.vram_host_bytes
	fmt.printf(
		"[qwen4-spec] %v, context capacity %d, freeze after warmup %v, seeded %d/%d slabs, reserve %.1f MiB, block-40 %d experts (%.1f MiB), MTP %.1f MiB (%.1f slabs), driver delta %.1f MiB, shared head %v\n",
		mode, max_seq, freeze, seeded_slabs, len(executor.slabs), f64(options.reserved_vram_bytes)/(1<<20),
		spec.mtp.gpu.bank.count, f64(spec.mtp.gpu.bank.bytes)/(1<<20),
		f64(mtp_bytes)/(1<<20), f64(mtp_bytes)/f64(executor.slab_stride),
		(f64(qwen4_vk_hybrid_vram_used_bytes(&executor.ctx))-f64(vram_before))/(1<<20),
		spec.shared_output,
	)

	cases := []struct{ name, suffix: string } {
		{"code", "\n\nWrite a Python function that merges overlapping intervals in sorted order. Include a docstring and a usage example.\n```python\n"},
		{"prose", "\n\nWrite the opening of a short story about a lighthouse keeper who receives a letter written in their own hand, dated forty years earlier.\n"},
		{"chat", "\n\nUser: I missed the last train home and have a bike with me. What practical options should I check first?\nAssistant:"},
	}
	if corpus_file != "" {
		cases = {{name = "corpus"}}
	}
	known_case := case_filter == ""
	for prompt_case in cases {
		known_case = known_case || case_filter == prompt_case.name
	}
	if !testing.expectf(t, known_case, "unknown speculative benchmark case %q", case_filter) {
		return
	}
	for context_size in context_sizes {
		qwen4_vk_hybrid_set_freeze_promotions(&executor, false)
		qwen4_state_reset(&state)
		prefix_len := context_size - 96
		prefix_ids := background_ids[:prefix_len]
		fmt.printf("[qwen4-spec] prefill prefix for %d tokens\n", context_size)
		prefix_stamp := desktop_probe_stamp(desktop)
		_, prefix_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prefix_ids, 0, false)
		if !testing.expect_value(t, prefix_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		if prefix_stamp > 0 {
			desktop_probe_phase(desktop, fmt.tprintf("%d shared prefix prefill", context_size), prefix_stamp)
		}
		if err := qwen4_vk_hybrid_snapshot_save(&executor, &state, &prefix); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		prefix_hidden := slice.clone(state.res_hc)
		defer delete(prefix_hidden)
		for prompt_case in cases {
			if case_filter != "" && case_filter != prompt_case.name {
				continue
			}
			qwen4_vk_hybrid_set_freeze_promotions(&executor, false)
			suffix, suffix_err := tokenizer.encode(&tok, prompt_case.suffix, false)
			if !testing.expectf(t, suffix_err == .None && len(suffix) <= 96, "encode %s: %v", prompt_case.name, suffix_err) {
				return
			}
			defer delete(suffix)
			prompt := make([]i32, context_size)
			defer delete(prompt)
			copy(prompt, background_ids[:context_size-len(suffix)])
			copy(prompt[context_size-len(suffix):], suffix)
			if err := qwen4_vk_hybrid_snapshot_restore(&executor, &state, &prefix); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			if spec.mtp_ready && !testing.expect(t, qwen4_mtp_vk_rewind(&spec.mtp, prefix_len-1)) {
				return
			}
			copy(state.res_hc, prefix_hidden)
			suffix_stamp := desktop_probe_stamp(desktop)
			logits, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt[prefix_len:], prefix_len)
			if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			if suffix_stamp > 0 {
				desktop_probe_phase(desktop, fmt.tprintf("%s %d suffix prefill", prompt_case.name, context_size), suffix_stamp)
			}
			seed := argmax(logits)
			if !testing.expect(t, seed >= 0) {
				return
			}
			if save_err := qwen4_vk_hybrid_snapshot_save(&executor, &state, &prompt_snapshot); !testing.expect_value(t, save_err, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			prompt_hidden := slice.clone(state.res_hc)
			defer delete(prompt_hidden)
			reference, got: [DECODE]i32
			rate, plain_hit_pct: f64
			for rep in 0 ..< 2 {
				if restore_err := qwen4_vk_hybrid_snapshot_restore(&executor, &state, &prompt_snapshot); !testing.expect_value(t, restore_err, Qwen4_Vk_Hybrid_Error.None) {
					return
				}
				copy(state.res_hc, prompt_hidden)
				token := seed
				executor.profile = {}
				executor.counters = {}
				plain_hits_before := executor.residency.expert_hits
				plain_misses_before := executor.residency.expert_misses
				plain_stamp := desktop_probe_stamp(desktop)
				plain_start := time.tick_now()
				for &next, index in reference {
					decoded, decode_err := qwen4_vk_hybrid_forward_token_argmax(
						&weights, &state, &scratch, &pool, &executor, token, context_size + index,
					)
					if !testing.expect_value(t, decode_err, Qwen4_Vk_Hybrid_Error.None) {
						return
					}
					next = decoded
					token = decoded
				}
				rate = f64(DECODE)/time.duration_seconds(time.tick_since(plain_start))
				if plain_stamp > 0 {
					phase := "plain decode" if rep > 0 else "plain warmup decode"
					desktop_probe_phase(desktop, fmt.tprintf("%s %d %s", prompt_case.name, context_size, phase), plain_stamp)
				}
				plain_hit_pct = qwen4_spec_bench_resident_pct(&executor.residency, plain_hits_before, plain_misses_before)
				if rep == 0 {
					qwen4_vk_hybrid_set_freeze_promotions(&executor, freeze)
					fmt.printf("[qwen4-spec] %s %d warmed placement %016x\n", prompt_case.name, context_size,
						hash.fnv64a(slice.to_bytes(executor.residency.slab_for_expert)))
				}
			}
			reference_hash := hash.fnv64a(transmute([]u8)reference[:])
			fmt.printf("[qwen4-spec] %s %d %s %.2f tok/s hash %016x, resident hits %.1f%%\n", prompt_case.name, context_size,
				"plain" if plain_only else "plain-matched-budget", rate, reference_hash, plain_hit_pct)
			plain_profile, plain_counters := executor.profile, executor.counters
			qwen4_state_reset(&state)
			prefill_stamp := desktop_probe_stamp(desktop)
			prefill_start := time.tick_now()
			_, prefill_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt, 0, true)
			prefill_elapsed := time.tick_since(prefill_start)
			if !testing.expect_value(t, prefill_err, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			if prefill_stamp > 0 {
				desktop_probe_phase(desktop, fmt.tprintf("%s %d full prefill", prompt_case.name, context_size), prefill_stamp)
			}
			fmt.printf(
				"[qwen4-spec] %s %d prefill %.2f tok/s, driver VRAM %.2f MiB, accounted %.2f MiB\n",
				prompt_case.name, context_size, f64(context_size)/time.duration_seconds(prefill_elapsed),
				f64(qwen4_vk_hybrid_vram_used_bytes(&executor.ctx))/(1<<20),
				f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor))/(1<<20),
			)
			if profile_verify {
				fmt.printf(
					"[qwen4-spec-prefill-paths] %s %d grouped_rows=%d slab_iq_gemm_rows=%d\n",
					prompt_case.name, context_size,
					executor.counters.prefill_grouped_rows-plain_counters.prefill_grouped_rows,
					executor.counters.prefill_slab_iq_gemm_rows-plain_counters.prefill_slab_iq_gemm_rows,
				)
				p := plain_profile
				c := plain_counters
				total_exp := c.gpu_experts + c.cpu_experts
				hit_pct := 100.0 * f64(c.gpu_experts) / f64(max(u64(1), total_exp))
				toks := f64(DECODE)
				fmt.printf(
					"[qwen4-spec-prof] %s plain toks=%d trunk=%.2fms route=%.2fms cpu_exp=%.2fms gpu_exp=%.2fms wait=%.2fms combine=%.2fms gpu_hits=%d cpu_misses=%d hit=%.1f%%\n",
					prompt_case.name, DECODE,
					f64(p.trunk_ns)/1e6/toks, f64(p.route_ns)/1e6/toks,
					f64(p.cpu_experts_ns)/1e6/toks, f64(p.gpu_experts_ns)/1e6/toks,
					f64(p.wait_ns)/1e6/toks, f64(p.combine_ns)/1e6/toks,
					c.gpu_experts, c.cpu_experts, hit_pct,
				)
			}
			if plain_only {
				continue
			}
			for config in configs {
				if (variant != "" && !slice.contains(variants, config.label)) ||
				   (config.depth > 0 && (config.active > spec.mtp.gpu.bank.count || config.active > spec.mtp.dims.top_k_experts)) {
					continue
				}
				spec.enable_ngram = config.ngram
				spec.enable_mtp = config.depth > 0
				spec.max_draft_mtp = max(1, config.depth)
				spec.mtp_min_p = config.min_p
				if spec.enable_mtp {
					spec.mtp.gpu.active = config.active
				}
				spec.shortlist = shortlist[:min(config.shortlist, len(shortlist))]
				spec.shortlist_dirty = true
				spec.gate.enabled = config.gate
				qwen4_mtp_vk_profile_reset(&spec.mtp)
				executor.profile = {}
				executor.counters = {}
				if restore_err := qwen4_vk_hybrid_snapshot_restore(&executor, &state, &prompt_snapshot); !testing.expect_value(t, restore_err, Qwen4_Vk_Hybrid_Error.None) {
					return
				}
				copy(state.res_hc, prompt_hidden)
				submissions, dispatches: vk.Latency_Histogram
				vk_metrics: vk.Metrics
				if profile_shaders {
					reserve_map(&vk_metrics.shaders, 64)
					vk_metrics.submissions = &submissions
					vk_metrics.dispatches = &dispatches
					vk_metrics.profile_shaders = true
					executor.ctx.metrics = &vk_metrics
				}
				hits_before := executor.residency.expert_hits
				misses_before := executor.residency.expert_misses
				decode_stamp := desktop_probe_stamp(desktop)
				start := time.now()
				count, stats, generation_err := qwen4_vk_generate_speculative(
					&spec, &state, &scratch, &pool, prompt, seed, context_size, got[:],
				)
				spec_rate := f64(count)/time.duration_seconds(time.since(start))
				if decode_stamp > 0 {
					desktop_probe_phase(desktop, fmt.tprintf("%s %d %s decode", prompt_case.name, context_size, config.label), decode_stamp)
				}
				step_metrics: vk.Step_Metrics
				if profile_shaders {
					step_metrics = vk.metrics_stop_step(&executor.ctx)
					executor.ctx.metrics = nil
				}
				defer if profile_shaders {
					vk.metrics_destroy(&executor.ctx, &vk_metrics)
				}
				if !testing.expectf(t, generation_err == .None && count == DECODE, "decode: %v (hybrid=%v mtp=%v), emitted %d", generation_err, spec.last_hybrid_err, spec.last_mtp_err, count) {
					return
				}
				if !testing.expectf(t, (!spec.enable_mtp || stats.mtp_drafted > 0) &&
					spec.mtp.profile.fences == u64(stats.mtp_drafted) && spec.mtp.profile.routed_ns == 0,
					"%s ran %d fences and %d ns of CPU experts for %d MTP drafts",
					config.label, spec.mtp.profile.fences, spec.mtp.profile.routed_ns, stats.mtp_drafted) {
					return
				}
				rounds := f64(max(1, stats.mtp_steps+stats.ngram_steps))
				fmt.printf(
					"[qwen4-spec] %s %d %s %.2f tok/s (%.2fx matched budget) hash %016x, accepted %d/%d by position %v/%v, paused %d, %.3f ms/draft (%d fences), %.3f ms/verify, %.3f ms/commit, %.3f ms/step, resident hits %.1f%%, driver VRAM %.2f MiB, accounted %.2f MiB\n",
					prompt_case.name, context_size, config.label, spec_rate, spec_rate/rate,
					hash.fnv64a(transmute([]u8)got[:]), stats.core.accepted, stats.core.drafted, stats.mtp_accepted_at, stats.mtp_proposed_at, stats.paused_steps,
					f64(stats.draft_ns)/1e6/f64(max(1, stats.mtp_drafted)), spec.mtp.profile.fences,
					f64(stats.verify_ns)/1e6/rounds,
					f64(stats.rollback_ns)/1e6/rounds,
					f64(count)*1000/spec_rate/f64(max(1, stats.core.steps)),
					qwen4_spec_bench_resident_pct(&executor.residency, hits_before, misses_before),
					f64(qwen4_vk_hybrid_vram_used_bytes(&executor.ctx))/(1<<20),
					f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor))/(1<<20),
				)
				if profile_verify {
					p := executor.profile
					c := executor.counters
					total_exp := c.gpu_experts + c.cpu_experts
					hit_pct := 100.0 * f64(c.gpu_experts) / f64(max(u64(1), total_exp))
					fmt.printf(
						"[qwen4-spec-prof] %s %s rounds=%d trunk=%.2fms route=%.2fms cpu_exp=%.2fms gpu_exp=%.2fms wait=%.2fms combine=%.2fms gpu_hits=%d cpu_misses=%d hit=%.1f%% dispatches/rd=%.1f\n",
						prompt_case.name, config.label, stats.mtp_steps+stats.ngram_steps,
						f64(p.trunk_ns)/1e6/rounds, f64(p.route_ns)/1e6/rounds,
						f64(p.cpu_experts_ns)/1e6/rounds, f64(p.gpu_experts_ns)/1e6/rounds,
						f64(p.wait_ns)/1e6/rounds, f64(p.combine_ns)/1e6/rounds,
						c.gpu_experts, c.cpu_experts, hit_pct,
						f64(c.expert_dispatches)/rounds,
					)
				}
				if profile_shaders {
					fmt.printf(
						"[qwen4-spec-vk] %s %s rounds=%.0f busy=%.2fms gap=%.2fms (max=%.2fms) idle_cpu=%.2fms submits=%.1f fences=%.1f timed_disp=%.0f untimed=%.0f\n",
						prompt_case.name, config.label, rounds,
						f64(step_metrics.gpu_busy_ns)/1e6/rounds,
						f64(step_metrics.compute_gap_ns)/1e6/rounds,
						f64(step_metrics.max_compute_gap_ns)/1e6,
						f64(step_metrics.gpu_idle_for_cpu_ns)/1e6/rounds,
						f64(step_metrics.submits)/rounds,
						f64(step_metrics.fence_waits)/rounds,
						f64(step_metrics.timed_dispatches)/rounds,
						f64(step_metrics.untimed_dispatches)/rounds,
					)
					Shader_Row :: struct {name: string, timing: vk.Shader_Timing}
					rows := make([dynamic]Shader_Row, 0, len(vk_metrics.shaders), context.temp_allocator)
					for name, timing in vk_metrics.shaders {
						append(&rows, Shader_Row{name, timing})
					}
					slice.sort_by(rows[:], proc(a, b: Shader_Row) -> bool {
						return a.timing.duration_ns > b.timing.duration_ns
					})
					for row in rows {
						ms := f64(row.timing.duration_ns)/1e6/rounds
						mb := f64(row.timing.read_bytes)/1e6/rounds
						gbs := (mb / ms) if ms > 0 else 0
						fmt.printf(
							"[qwen4-spec-shader] %-34s %6.2f ms/rd (%5.1f disp/rd, %7.1f MB/rd, %6.1f GB/s)\n",
							row.name, ms, f64(row.timing.samples)/rounds, mb, gbs,
						)
					}
				}
			}
			if check_quality && !qwen4_spec_quality_case(t, &spec, &scratch, &pool, prompt_case.name, prompt, 4) {
				return
			}
			if check_quality && !qwen4_spec_check_mtp_rollback(t, &spec, &scratch, &pool, prompt) {
				return
			}
			if check_quality && !qwen4_spec_check_mtp_stop(t, &spec, &scratch, &pool, prompt) {
				return
			}
		}
	}
}

@(private = "file")
qwen4_spec_check_mtp_stop :: proc(
	t: ^testing.T, spec: ^Qwen4_Vk_Spec_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool, prompt: []i32,
) -> bool {
	state := spec.state
	executor := spec.executor
	was_frozen := executor.freeze_promotions
	qwen4_vk_hybrid_set_freeze_promotions(executor, true)
	defer qwen4_vk_hybrid_set_freeze_promotions(executor, was_frozen)
	stop_pos := -1
	stop, next: i32
	spec.enable_ngram = false
	spec.enable_mtp = true
	spec.gate.enabled = false
	spec.mtp_min_p = 0
	spec.max_draft_mtp = 2
	for repeat in ([2]bool{false, true}) {
		qwen4_state_reset(state)
		logits, err := qwen4_vk_hybrid_forward_batch(executor.weights, state, scratch, pool, executor, prompt, 0)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return false
		}
		current := argmax(logits)
		if !testing.expect_value(t, qwen4_vk_spec_begin(spec, prompt, current), Qwen4_Vk_Spec_Error.None) {
			return false
		}
		for state.pos < state.max_seq-2 {
			pos := state.pos
			stops: []i32
			if repeat && pos == stop_pos {
				stops = []i32{stop}
			}
			out: [3]i32
			count, round_err := qwen4_vk_spec_round(spec, scratch, pool, current, out[:], stops)
			if !testing.expect_value(t, round_err, Qwen4_Vk_Spec_Error.None) {
				return false
			}
			if stops != nil {
				if !testing.expect(t, count == 1 && out[0] == stop && state.pos == pos+1 &&
					spec.mtp.pos+spec.catchup_count == state.pos-1) {
					return false
				}
				_, resume_err := qwen4_vk_spec_round(spec, scratch, pool, stop, out[:], nil)
				return testing.expect_value(t, resume_err, Qwen4_Vk_Spec_Error.None) &&
					testing.expect_value(t, out[0], next)
			}
			if !repeat && count >= 2 {
				stop_pos, stop, next = pos, out[0], out[1]
				break
			}
			current = out[count-1]
		}
	}
	return testing.expect(t, false, "could not replay an accepted stop draft")
}

@(private = "file")
qwen4_spec_check_mtp_rollback :: proc(
	t: ^testing.T, spec: ^Qwen4_Vk_Spec_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool, prompt: []i32,
) -> bool {
	executor := spec.executor
	was_frozen := executor.freeze_promotions
	qwen4_vk_hybrid_set_freeze_promotions(executor, true)
	defer qwen4_vk_hybrid_set_freeze_promotions(executor, was_frozen)
	state := spec.state
	weights := executor.weights
	embedding := weights.token_embd
	prefix := prompt[:8]
	shortlist := [?]u32{17, 41, 392, 1023}
	hidden_rows := make([]f32, 5*spec.hidden)
	defer delete(hidden_rows)
	reference := make([]f32, spec.vocab)
	defer delete(reference)
	for kept in 1 ..= 4 {
		draft_reference: [len(shortlist)]f32
		for replay in ([2]bool{false, true}) {
			qwen4_state_reset(state)
			_, prefill_err := qwen4_vk_hybrid_forward_batch(weights, state, scratch, pool, executor, prefix, 0)
			if !testing.expect_value(t, prefill_err, Qwen4_Vk_Hybrid_Error.None) {
				return false
			}
			inputs: [4]i32
			copy(inputs[:], prompt[8:12])
			if replay {
				copy(inputs[kept:], prompt[20:][:4-kept])
			}
			if !testing.expect_value(t, qwen4_vk_spec_begin(spec, prefix, inputs[0]), Qwen4_Vk_Spec_Error.None) {
				return false
			}
			base := spec.mtp.pos
			copy(hidden_rows, spec.h_seed)
			if replay {
				_, _, draft_err := qwen4_vk_spec_draft_mtp(spec, pool, inputs[0], 3)
				if !testing.expect_value(t, draft_err, Qwen4_Vk_Spec_Error.None) {
					return false
				}
			}
			_, err := qwen4_vk_hybrid_verify_batch(executor, state, inputs[:], nil, hidden_rows[spec.hidden:], scratch, pool, &spec.snap)
			if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) ||
			   !testing.expect_value(t, qwen4_vk_hybrid_commit_or_rollback(executor, state, &spec.snap, len(prefix), kept, inputs[:], scratch, pool), Qwen4_Vk_Hybrid_Error.None) {
				return false
			}
			prev := prefix[len(prefix)-1] if kept == 1 else inputs[kept-2]
			testing.expect_value(t, state.ple.history, [2]i32{prev, inputs[kept-1]})
			testing.expect_value(t, state.pos, len(prefix)+kept)
			catchup_h: []f32
			catchup_tokens: []i32
			if replay {
				if !testing.expect(t, qwen4_mtp_vk_rewind(&spec.mtp, base+1)) {
					return false
				}
				catchup_h = hidden_rows[spec.hidden:][:spec.hidden*(kept-1)]
				catchup_tokens = inputs[1:kept]
			} else if !testing.expect_value(t, qwen4_mtp_vk_append_kv_host(&spec.mtp, hidden_rows, inputs[:kept], embedding, base), Qwen4_Mtp_Vk_Error.None) {
				return false
			}
			next := prompt[12]
			cpu.embed_row(embedding.data, embedding.dtype, int(next), spec.width, spec.embed_buf)
			logits: [len(shortlist)]f32
			_, step_err := qwen4_mtp_vk_run_step(&spec.mtp, pool, state.res_hc, spec.embed_buf, shortlist[:], logits[:], nil, false, nil, catchup_h, catchup_tokens, embedding)
			if !testing.expect_value(t, step_err, Qwen4_Mtp_Vk_Error.None) {
				return false
			}
			testing.expect_value(t, spec.mtp.pos, state.pos)
			target, target_err := qwen4_vk_hybrid_forward_token(weights, state, scratch, pool, executor, next, state.pos)
			if !testing.expect_value(t, target_err, Qwen4_Vk_Hybrid_Error.None) {
				return false
			}
			if replay {
				testing.expect(t, qwen4_vk_hybrid_batch_max_diff(draft_reference[:], logits[:]) <= 1e-5)
				testing.expect(t, qwen4_vk_hybrid_batch_max_diff(reference, target) <= 1e-5)
			} else {
				draft_reference = logits
				copy(reference, target)
			}
		}
	}
	return true
}

@(private = "file")
qwen4_spec_bench_resident_pct :: proc(residency: ^Residency_Manager, hits_before, misses_before: u64) -> f64 {
	hits := residency.expert_hits-hits_before
	misses := residency.expert_misses-misses_before
	return 100*f64(hits)/f64(max(1, hits+misses))
}
