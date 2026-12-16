package main

import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"
import gguf "./gguf"
import model "./model"
import vk "./vk"

METRICS_DEFAULT_WINDOW :: 1000
BUILD_COMMIT :: #config(TERNSHIFT_BUILD_COMMIT, "")
BUILD_FLAGS :: #config(TERNSHIFT_BUILD_FLAGS, "")
BUILD_GIT_DIRTY :: #config(TERNSHIFT_BUILD_GIT_DIRTY, false)

Metrics_Options :: struct {
	enabled: bool,
	json_path: string,
	window: int,
	profile_shaders: bool,
}

Metrics_Phase :: enum {
	Prefill,
	Decode,
}

Expert_Metrics :: struct {
	cpu_ns: u64,
	promotion_bytes: u64,
	gpu_assignments: u64,
	cpu_assignments: u64,
	resident_hits: u64,
	resident_misses: u64,
}

Inference_Metrics :: struct {
	tokens: int,
	wall_ns: u64,
	vulkan: vk.Step_Metrics,
	experts: Expert_Metrics,
}

Metrics_Step :: struct {
	phase: string,
	ctx_start: int,
	start_ns: u64,
	wall_ms_per_token: f64,
	metrics: Inference_Metrics,
}

Metrics_Window :: struct {
	phase: string,
	ctx_start: int,
	ctx_end: int,
	tokens: int,
	wall_ns: u64,
	tokens_per_second: f64,
}

Phase_Metrics :: struct {
	totals: Inference_Metrics,
	submissions: vk.Latency_Histogram,
	dispatches: vk.Latency_Histogram,
	window: Metrics_Window,
}

Run_Metrics :: struct {
	options: Metrics_Options,
	ctx: ^vk.Compute_Context,
	vulkan: vk.Metrics,
	origin: time.Tick,
	phase: [Metrics_Phase]Phase_Metrics,
	prefill_shader_timings: map[string]vk.Shader_Timing,
	windows: [dynamic]Metrics_Window,
	steps: [dynamic]Metrics_Step,
	gpu_clocks_start: Gpu_Clocks,
}

Metrics_Latency :: struct {
	samples: u64,
	p99_ms: Maybe(f64),
	max_ms: Maybe(f64),
}

Responsiveness_Metrics :: struct {
	submission: Metrics_Latency,
	dispatch: Metrics_Latency,
	recorded_submissions: u64,
	untimed_dispatches: u64,
	slow_submissions: u64,
	slow_submission_ms: f64,
	max_fence_wait_ms: Maybe(f64),
	slow_fence_waits: u64,
	slow_fence_wait_ms: f64,
}

Phase_Summary :: struct {
	totals: Inference_Metrics,
	wall_ms_per_token: f64,
	tokens_per_second: f64,
	gpu_busy_ms_per_token: f64,
	gpu_busy_pct: f64,
	expert_mb_per_token: f64,
	compute_gap_ms_per_token: Maybe(f64),
	max_compute_gap_ms: Maybe(f64),
	fence_wait_ms_per_token: f64,
	submits_per_token: f64,
	fence_waits_per_token: f64,
	cpu_expert_ms_per_token: f64,
	gpu_idle_for_cpu_ms_per_token: Maybe(f64),
	gpu_expert_hit_rate: Maybe(f64),
	gpu_expert_assignment_rate: Maybe(f64),
	submission: Metrics_Latency,
	dispatch: Metrics_Latency,
}

Shader_Summary :: struct {
	name: string,
	samples: u64,
	ms_per_token: f64,
	read_bytes_per_token: Maybe(f64),
	read_gb_per_second: Maybe(f64),
}

Gpu_Clocks :: struct {
	core_mhz: Maybe(u64),
	memory_mhz: Maybe(u64),
}

Trace_Event :: struct {
	name: string,
	cat: string,
	ph: string,
	pid: int,
	tid: int,
	ts: f64,
	dur: f64,
	args: struct {
		ctx_start: int,
		tokens: int,
	},
}

Benchmark_Rates :: struct {
	prefill_tok_s:              []f64,
	decode_tok_s:               []f64,
	ttft_ms:                    []f64,
	gpu_expert_hit_rate:        []Maybe(f64),
	gpu_expert_assignment_rate: []Maybe(f64),
}

Metrics_Report :: struct {
	schema_version: int,
	command: string,
	git_commit: string,
	git_dirty: bool,
	build_flags: string,
	profile: string,
	device: string,
	accuracy: string,
	cpu_threads: int,
	model_path: string,
	model_size_bytes: u64,
	page_cache_before_load_bytes: Maybe(u64),
	page_cache_at_capture_bytes: Maybe(u64),
	gpu_clocks_start: Gpu_Clocks,
	gpu_clocks_end: Gpu_Clocks,
	ctx: int,
	prompt_tokens: int,
	window_tokens: int,
	responsiveness: Responsiveness_Metrics,
	benchmark_repetitions: Maybe(Benchmark_Rates),
	prefill: Phase_Summary,
	decode: Phase_Summary,
	prefill_shaders: []Shader_Summary,
	decode_shaders: []Shader_Summary,
	windows: []Metrics_Window,
	steps: []Metrics_Step,
	trace_events: []Trace_Event `json:"traceEvents"`,
}

metrics_options :: proc(options: ^Options, profile: bool) -> Metrics_Options {
	path, has_path := options.named["metrics-json"]
	window := option_int(options, "metrics-window", METRICS_DEFAULT_WINDOW)
	if has_path && path == "" {
		fail("--metrics-json needs a path")
	}
	if window <= 0 {
		fail("--metrics-window must be positive")
	}
	return {profile || has_path || option_flag(options, "metrics"), path, window, profile}
}

metrics_attach :: proc(capture: ^Run_Metrics, session: ^Session, options: Metrics_Options) {
	if !options.enabled {
		return
	}
	capture.options = options
	switch engine in session.engine {
	case ^Inkling2_Vk_Engine:
		capture.ctx = &engine.ctx
	case ^Lfm3_Vk_Engine:
		capture.ctx = &engine.exec.ctx
	case ^Qwen4_Vk_Engine:
		capture.ctx = &engine.exec.ctx
	case ^Lfm3_Cpu_Engine, ^Qwen4_Cpu_Engine, ^model.Inkling2_State:
	}
	if capture.ctx != nil {
		if options.profile_shaders {
			capture.vulkan.shaders = make(map[string]vk.Shader_Timing, 32)
			capture.prefill_shader_timings = make(map[string]vk.Shader_Timing, 32)
		}
		capture.ctx.metrics = &capture.vulkan
		if options.json_path != "" {
			capture.gpu_clocks_start = metrics_gpu_clocks(capture.ctx)
		}
	}
	session.metrics = capture
	capture.origin = time.tick_now()
}

metrics_cleanup :: proc(capture: ^Run_Metrics) {
	delete(capture.steps)
	delete(capture.windows)
	delete(capture.prefill_shader_timings)
}

metrics_phase_name :: proc(phase: Metrics_Phase) -> string {
	return phase == .Prefill ? "prefill" : "decode"
}

metrics_experts :: proc(session: ^Session) -> Expert_Metrics {
	if engine, ok := session.engine.(^Inkling2_Vk_Engine); ok {
		return {
			resident_hits = engine.resident_hits, resident_misses = engine.total_routes-engine.resident_hits,
			gpu_assignments = engine.total_routes,
		}
	}
	if engine, hybrid := session.engine.(^Qwen4_Vk_Engine); hybrid {
		exec := &engine.exec
		return {
			cpu_ns = exec.profile.cpu_experts_ns,
			promotion_bytes = exec.counters.upload_bytes,
			gpu_assignments = exec.counters.gpu_experts,
			cpu_assignments = exec.counters.cpu_experts,
			resident_hits = exec.residency.expert_hits,
			resident_misses = exec.residency.expert_misses,
		}
	}
	return {}
}

metrics_expert_delta :: proc(counts, start: Expert_Metrics) -> Expert_Metrics {
	return {
		cpu_ns = counts.cpu_ns - start.cpu_ns,
		promotion_bytes = counts.promotion_bytes - start.promotion_bytes,
		gpu_assignments = counts.gpu_assignments - start.gpu_assignments,
		cpu_assignments = counts.cpu_assignments - start.cpu_assignments,
		resident_hits = counts.resident_hits - start.resident_hits,
		resident_misses = counts.resident_misses - start.resident_misses,
	}
}

metrics_expert_rate :: proc(hits, misses: u64) -> Maybe(f64) {
	if total := hits + misses; total > 0 {
		return f64(hits)/f64(total)
	}
	return nil
}

Metrics_Step_Start :: struct {
	tick: time.Tick,
	experts: Expert_Metrics,
}

metrics_step_begin :: #force_inline proc(session: ^Session, phase: Metrics_Phase) -> Metrics_Step_Start {
	capture := session.metrics
	if capture == nil {
		return {}
	}
	capture.vulkan.submissions = &capture.phase[phase].submissions
	capture.vulkan.dispatches = &capture.phase[phase].dispatches
	capture.vulkan.profile_shaders = capture.vulkan.shaders != nil
	if phase == .Prefill {
		capture.vulkan.shaders, capture.prefill_shader_timings = capture.prefill_shader_timings, capture.vulkan.shaders
	}
	return {time.tick_now(), metrics_experts(session)}
}

metrics_step_end :: proc(session: ^Session, phase: Metrics_Phase, start: Metrics_Step_Start, position, tokens: int) {
	capture := session.metrics
	if capture == nil {
		return
	}
	wall := u64(time.tick_since(start.tick))
	counts := metrics_experts(session)
	step := Inference_Metrics {
		tokens = tokens,
		wall_ns = wall,
		experts = metrics_expert_delta(counts, start.experts),
	}
	if capture.ctx != nil {
		step.vulkan = vk.metrics_stop_step(capture.ctx)
	}
	if phase == .Prefill {
		capture.vulkan.shaders, capture.prefill_shader_timings = capture.prefill_shader_timings, capture.vulkan.shaders
	}
	metrics_add_step(capture, phase, position, u64(time.tick_diff(capture.origin, start.tick)), step)
}

metrics_add_step :: proc(capture: ^Run_Metrics, phase: Metrics_Phase, position: int, start_ns: u64, step: Inference_Metrics) {
	stats := &capture.phase[phase]
	totals := &stats.totals
	totals.tokens += step.tokens
	totals.wall_ns += step.wall_ns
	totals.vulkan.submits += step.vulkan.submits
	totals.vulkan.fence_waits += step.vulkan.fence_waits
	totals.vulkan.fence_wait_ns += step.vulkan.fence_wait_ns
	totals.vulkan.max_fence_wait_ns = max(totals.vulkan.max_fence_wait_ns, step.vulkan.max_fence_wait_ns)
	totals.vulkan.slow_fence_waits += step.vulkan.slow_fence_waits
	totals.vulkan.gpu_busy_ns += step.vulkan.gpu_busy_ns
	totals.vulkan.recorded_submissions += step.vulkan.recorded_submissions
	totals.vulkan.timed_submissions += step.vulkan.timed_submissions
	totals.vulkan.timed_dispatches += step.vulkan.timed_dispatches
	totals.vulkan.untimed_dispatches += step.vulkan.untimed_dispatches
	totals.vulkan.max_submission_ns = max(totals.vulkan.max_submission_ns, step.vulkan.max_submission_ns)
	totals.vulkan.max_dispatch_ns = max(totals.vulkan.max_dispatch_ns, step.vulkan.max_dispatch_ns)
	totals.vulkan.slow_submissions += step.vulkan.slow_submissions
	totals.vulkan.compute_gap_ns += step.vulkan.compute_gap_ns
	totals.vulkan.max_compute_gap_ns = max(totals.vulkan.max_compute_gap_ns, step.vulkan.max_compute_gap_ns)
	totals.vulkan.compute_gap_samples += step.vulkan.compute_gap_samples
	totals.vulkan.compute_timeline_missing += step.vulkan.compute_timeline_missing
	totals.vulkan.gpu_idle_for_cpu_ns += step.vulkan.gpu_idle_for_cpu_ns
	totals.vulkan.gpu_idle_cpu_samples += step.vulkan.gpu_idle_cpu_samples
	totals.vulkan.gpu_idle_cpu_missing += step.vulkan.gpu_idle_cpu_missing
	totals.vulkan.expert_stream_bytes += step.vulkan.expert_stream_bytes
	totals.experts.cpu_ns += step.experts.cpu_ns
	totals.experts.promotion_bytes += step.experts.promotion_bytes
	totals.experts.gpu_assignments += step.experts.gpu_assignments
	totals.experts.cpu_assignments += step.experts.cpu_assignments
	totals.experts.resident_hits += step.experts.resident_hits
	totals.experts.resident_misses += step.experts.resident_misses
	if capture.options.json_path != "" {
		append(&capture.steps, Metrics_Step {
			phase = metrics_phase_name(phase),
			ctx_start = position,
			start_ns = start_ns,
			wall_ms_per_token = f64(step.wall_ns)/1e6/f64(step.tokens),
			metrics = step,
		})
	}

	window := &stats.window
	if window.tokens == 0 {
		window.phase = metrics_phase_name(phase)
		window.ctx_start = position
	}
	window.ctx_end = position + step.tokens
	window.tokens += step.tokens
	window.wall_ns += step.wall_ns
	if window.tokens >= capture.options.window {
		metrics_flush_window(capture, phase)
	}
}

metrics_flush_window :: proc(capture: ^Run_Metrics, phase: Metrics_Phase) {
	window := &capture.phase[phase].window
	if window.tokens > 0 {
		window.tokens_per_second = metrics_rate(window.tokens, window.wall_ns)
		append(&capture.windows, window^)
		window^ = {}
	}
}

metrics_rate :: proc(tokens: int, ns: u64) -> f64 {
	return ns == 0 ? 0 : f64(tokens)*1e9/f64(ns)
}

metrics_latency :: proc(histogram: ^vk.Latency_Histogram) -> Metrics_Latency {
	if histogram.count == 0 {
		return {}
	}
	return {
		samples = histogram.count,
		p99_ms = f64(vk.latency_p99_ns(histogram))/1e6,
		max_ms = f64(histogram.max_ns)/1e6,
	}
}

metrics_phase_summary :: proc(stats: ^Phase_Metrics) -> Phase_Summary {
	totals := stats.totals
	per_token := 1/f64(max(1, totals.tokens))
	timing := totals.vulkan
	experts := totals.experts
	report := Phase_Summary {
		totals = totals,
		wall_ms_per_token = f64(totals.wall_ns)*per_token/1e6,
		tokens_per_second = metrics_rate(totals.tokens, totals.wall_ns),
		gpu_busy_ms_per_token = f64(timing.gpu_busy_ns)*per_token/1e6,
		gpu_busy_pct = totals.wall_ns > 0 ? f64(timing.gpu_busy_ns)*100.0/f64(totals.wall_ns) : 0,
		expert_mb_per_token = f64(timing.expert_stream_bytes)*per_token/1e6,
		fence_wait_ms_per_token = f64(timing.fence_wait_ns)*per_token/1e6,
		submits_per_token = f64(timing.submits)*per_token,
		fence_waits_per_token = f64(timing.fence_waits)*per_token,
		cpu_expert_ms_per_token = f64(experts.cpu_ns)*per_token/1e6,
		submission = metrics_latency(&stats.submissions),
		dispatch = metrics_latency(&stats.dispatches),
	}
	if timing.compute_gap_samples > 0 && timing.compute_timeline_missing == 0 {
		report.compute_gap_ms_per_token = f64(timing.compute_gap_ns)*per_token/1e6
		report.max_compute_gap_ms = f64(timing.max_compute_gap_ns)/1e6
	}
	if timing.gpu_idle_cpu_samples > 0 && timing.gpu_idle_cpu_missing == 0 {
		report.gpu_idle_for_cpu_ms_per_token = f64(timing.gpu_idle_for_cpu_ns)*per_token/1e6
	}
	report.gpu_expert_hit_rate = metrics_expert_rate(experts.resident_hits, experts.resident_misses)
	report.gpu_expert_assignment_rate = metrics_expert_rate(experts.gpu_assignments, experts.cpu_assignments)
	return report
}

metrics_responsiveness :: proc(prefill, decode: ^Phase_Metrics) -> Responsiveness_Metrics {
	submissions := prefill.submissions
	vk.latency_merge(&submissions, &decode.submissions)
	dispatches := prefill.dispatches
	vk.latency_merge(&dispatches, &decode.dispatches)
	prefill_counts := prefill.totals.vulkan
	decode_counts := decode.totals.vulkan
	report := Responsiveness_Metrics {
		submission = metrics_latency(&submissions),
		dispatch = metrics_latency(&dispatches),
		recorded_submissions = prefill_counts.recorded_submissions + decode_counts.recorded_submissions,
		untimed_dispatches = prefill_counts.untimed_dispatches + decode_counts.untimed_dispatches,
		slow_submissions = prefill_counts.slow_submissions + decode_counts.slow_submissions,
		slow_submission_ms = f64(vk.SLOW_SUBMISSION_NS)/1e6,
		slow_fence_waits = prefill_counts.slow_fence_waits + decode_counts.slow_fence_waits,
		slow_fence_wait_ms = f64(vk.SLOW_FENCE_WAIT_NS)/1e6,
	}
	if prefill_counts.fence_waits + decode_counts.fence_waits > 0 {
		report.max_fence_wait_ms = f64(max(prefill_counts.max_fence_wait_ns, decode_counts.max_fence_wait_ns))/1e6
	}
	return report
}

metrics_print_latency :: proc(kind: string, latency: Metrics_Latency) {
	if maximum, ok := latency.max_ms.(f64); ok {
		fmt.eprintfln("  %s   max %.3f ms   p99 %.3f ms   %d samples", kind, maximum, latency.p99_ms.(f64), latency.samples)
	} else {
		fmt.eprintfln("  %s   timestamps unavailable", kind)
	}
}

metrics_print_phase :: proc(name: string, report: Phase_Summary) {
	counts := report.totals.vulkan
	fmt.eprintfln("metrics %s (%d tokens)   %.3f wall ms/token   %.2f tok/s",
		name, report.totals.tokens, report.wall_ms_per_token, report.tokens_per_second)
	if counts.submits > 0 {
		metrics_print_latency("single submission", report.submission)
		metrics_print_latency("single dispatch", report.dispatch)
		fmt.eprintfln("  GPU %.3f timestamped ms/token (%.1f%% busy)   %.2f submits/token   %.2f fence waits/token   %.3f fence ms/token",
			report.gpu_busy_ms_per_token, report.gpu_busy_pct, report.submits_per_token, report.fence_waits_per_token, report.fence_wait_ms_per_token)
		if counts.expert_stream_bytes > 0 {
			fmt.eprintfln("  expert PCIe stream %.3f MB/token (%.1f MB total)",
				report.expert_mb_per_token, f64(counts.expert_stream_bytes)/1e6)
		}
	}
	if counts.timed_submissions < counts.recorded_submissions || counts.untimed_dispatches > 0 {
		fmt.eprintfln("  missing timestamps for %d submissions and %d dispatches",
			counts.recorded_submissions-counts.timed_submissions, counts.untimed_dispatches)
	}
	if gap, ok := report.compute_gap_ms_per_token.(f64); ok {
		fmt.eprintfln("  compute queue gaps %.3f ms/token   max %.3f ms   %d intervals",
			gap, report.max_compute_gap_ms.(f64), counts.compute_gap_samples)
	}
	if hit, ok := report.gpu_expert_hit_rate.(f64); ok {
		placement, _ := report.gpu_expert_assignment_rate.(f64)
		idle := "n/a"
		if value, measured := report.gpu_idle_for_cpu_ms_per_token.(f64); measured {
			idle = fmt.tprintf("%.3f ms/token", value)
		}
		fmt.eprintfln("  experts %.1f%% resident hits   %.1f%% GPU assignments   %d promotion bytes   CPU %.3f ms/token   GPU idle for CPU %s",
			hit*100, placement*100, report.totals.experts.promotion_bytes, report.cpu_expert_ms_per_token, idle)
	}
}

metrics_shader_summary :: proc(shaders: map[string]vk.Shader_Timing, tokens: int) -> []Shader_Summary {
	if len(shaders) == 0 || tokens == 0 {
		return nil
	}
	rows := make([]Shader_Summary, len(shaders))
	index := 0
	for name, timing in shaders {
		row := &rows[index]
		row.name = name
		row.samples = timing.samples
		row.ms_per_token = f64(timing.duration_ns)/f64(tokens)/1e6
		if timing.read_samples == timing.samples {
			row.read_bytes_per_token = f64(timing.read_bytes)/f64(tokens)
			if timing.duration_ns > 0 {
				row.read_gb_per_second = f64(timing.read_bytes)/f64(timing.duration_ns)
			}
		}
		index += 1
	}
	slice.sort_by(rows, proc(left, right: Shader_Summary) -> bool {
		if left.ms_per_token == right.ms_per_token {
			return left.name < right.name
		}
		return left.ms_per_token > right.ms_per_token
	})
	return rows
}

metrics_finish :: proc(
	session: ^Session,
	command: string,
	prompt_tokens: int,
	cache_before, cache_at_capture: Maybe(u64),
	repetitions: Maybe(Benchmark_Rates) = nil,
) {
	capture := session.metrics
	if capture == nil {
		return
	}
	clocks_end := Gpu_Clocks{}
	if capture.options.json_path != "" && capture.ctx != nil {
		clocks_end = metrics_gpu_clocks(capture.ctx)
	}
	for phase in Metrics_Phase {
		metrics_flush_window(capture, phase)
	}
	prefill := metrics_phase_summary(&capture.phase[.Prefill])
	decode := metrics_phase_summary(&capture.phase[.Decode])
	shaders := metrics_shader_summary(capture.vulkan.shaders, decode.totals.tokens)
	defer delete(shaders)
	prefill_shaders := metrics_shader_summary(capture.prefill_shader_timings, prefill.totals.tokens)
	defer delete(prefill_shaders)
	responsiveness := metrics_responsiveness(&capture.phase[.Prefill], &capture.phase[.Decode])
	if capture.ctx != nil {
		fmt.eprintfln("metrics GPU responsiveness")
		metrics_print_latency("single submission", responsiveness.submission)
		metrics_print_latency("single dispatch", responsiveness.dispatch)
		warning := responsiveness.slow_submissions > 0 ? "   WARNING" : ""
		fmt.eprintfln("  submissions over %.0f ms   %d%s", responsiveness.slow_submission_ms, responsiveness.slow_submissions, warning)
		if max_wait, measured := responsiveness.max_fence_wait_ms.(f64); measured {
			fmt.eprintfln("  single fence wait   max %.3f ms   %d waits over %.0f ms",
				max_wait, responsiveness.slow_fence_waits, responsiveness.slow_fence_wait_ms)
		}
		ceiling_ms := f64(vk.submit_policy(capture.ctx.low_priority).ceiling_ns)/1e6
		fmt.eprintfln("  submission duration bins (ms, upper bounds) %v, then overflow", vk.SUBMISSION_HISTOGRAM_LIMITS_MS)
		for &histogram, phase in capture.vulkan.submission_phases {
			fmt.eprintfln("  %-10s bins %v   max %.3f ms   %d over %.0f ms   %d host estimates",
				vk.submission_phase_label(phase), histogram.bins, f64(histogram.max_ns)/1e6, histogram.over_ceiling, ceiling_ms,
				histogram.host_samples)
		}
		for chunk, index in capture.vulkan.prefill_chunks {
			fmt.eprintfln("  prefill chunk %d   %d rows   %d vkQueueSubmit calls   max submission %.3f ms%s",
				index+1, chunk.rows, chunk.submits, f64(chunk.max_submission_ns)/1e6, chunk.shrank ? "   budget shrank" : "")
		}
	}
	metrics_print_phase("prefill", prefill)
	metrics_print_phase("decode", decode)
	metrics_print_shaders("prefill shader", prefill_shaders)
	metrics_print_shaders("decode shader", shaders)
	for window in capture.windows {
		fmt.eprintfln("  %s ctx [%d,%d)   %.2f tok/s", window.phase, window.ctx_start, window.ctx_end, window.tokens_per_second)
	}
	if capture.options.json_path == "" {
		return
	}
	trace := make([]Trace_Event, len(capture.steps))
	defer delete(trace)
	for step, index in capture.steps {
		trace[index] = {
			name = step.phase,
			cat = "inference",
			ph = "X",
			pid = 1,
			tid = 1,
			ts = f64(step.start_ns)/1e3,
			dur = f64(step.metrics.wall_ns)/1e3,
			args = {step.ctx_start, step.metrics.tokens},
		}
	}
	size: u64
	for shard in session.file.shards {
		size += shard.size
	}
	report := Metrics_Report {
		schema_version = 1,
		command = command,
		git_commit = BUILD_COMMIT,
		git_dirty = BUILD_GIT_DIRTY,
		build_flags = BUILD_FLAGS,
		profile = session_profile_name(session),
		device = session_device_name(session),
		accuracy = cli_accuracy == .Fast ? "fast" : "exact",
		cpu_threads = session.cpu_threads,
		model_path = session.file.path,
		model_size_bytes = size,
		page_cache_before_load_bytes = cache_before,
		page_cache_at_capture_bytes = cache_at_capture,
		gpu_clocks_start = capture.gpu_clocks_start,
		gpu_clocks_end = clocks_end,
		ctx = session.ctx,
		prompt_tokens = prompt_tokens,
		window_tokens = capture.options.window,
		responsiveness = responsiveness,
		benchmark_repetitions = repetitions,
		prefill = prefill,
		decode = decode,
		prefill_shaders = prefill_shaders,
		decode_shaders = shaders,
		windows = capture.windows[:],
		steps = capture.steps[:],
		trace_events = trace,
	}
	data, marshal_err := json.marshal(report, {pretty = true})
	if marshal_err != nil {
		fail(fmt.tprintf("cannot encode metrics: %v", marshal_err))
	}
	defer delete(data)
	if err := os.write_entire_file(capture.options.json_path, data); err != nil {
		fail(fmt.tprintf("cannot write metrics to %q: %v", capture.options.json_path, err))
	}
}

metrics_page_cache :: proc(file: ^gguf.File) -> Maybe(u64) {
	when ODIN_OS == .Linux {
		command := make([dynamic]string, 0, 6 + len(file.shards))
		defer delete(command)
		append(&command, "fincore", "--bytes", "--noheadings", "--output", "RES", "--")
		for shard in file.shards {
			append(&command, shard.path)
		}
		state, stdout, stderr, err := os.process_exec({command = command[:]}, context.allocator)
		defer delete(stdout)
		defer delete(stderr)
		if err != nil || !state.success {
			return nil
		}
		fields := strings.fields(string(stdout))
		defer delete(fields)
		if len(fields) != len(file.shards) {
			return nil
		}
		total: u64
		for field, index in fields {
			resident, ok := strconv.parse_u64(field)
			if !ok {
				return nil
			}
			total += min(resident, file.shards[index].size)
		}
		return total
	}
	return nil
}

metrics_sysfs_int :: proc(path: string) -> Maybe(u64) {
	bytes, err := os.read_entire_file(path, context.allocator)
	if err != nil {
		return nil
	}
	defer delete(bytes)
	value, ok := strconv.parse_u64(strings.trim_space(string(bytes)))
	return ok ? Maybe(u64)(value) : nil
}

metrics_active_clock :: proc(path: string) -> Maybe(u64) {
	bytes, err := os.read_entire_file(path, context.allocator)
	if err != nil {
		return nil
	}
	defer delete(bytes)
	text := string(bytes)
	for line in strings.split_lines_iterator(&text) {
		if !strings.has_suffix(strings.trim_space(line), "*") {
			continue
		}
		fields := strings.fields(line)
		defer delete(fields)
		if len(fields) >= 3 && strings.has_suffix(fields[1], "Mhz") {
			value, ok := strconv.parse_u64(fields[1][:len(fields[1])-3])
			if ok {
				return value
			}
		}
	}
	return nil
}

metrics_gpu_clocks :: proc(ctx: ^vk.Compute_Context) -> Gpu_Clocks {
	match := -1
	for card in 0 ..< 16 {
		base := fmt.tprintf("/sys/class/drm/card%d/device", card)
		vendor, known_vendor := metrics_sysfs_int(fmt.tprintf("%s/vendor", base)).(u64)
		device, known_device := metrics_sysfs_int(fmt.tprintf("%s/device", base)).(u64)
		if known_vendor && known_device && vendor == u64(ctx.caps.vendor_id) && device == u64(ctx.caps.device_id) {
			if match >= 0 {
				return {}
			}
			match = card
		}
	}
	if match < 0 {
		return {}
	}
	return {
		core_mhz = metrics_active_clock(fmt.tprintf("/sys/class/drm/card%d/device/pp_dpm_sclk", match)),
		memory_mhz = metrics_active_clock(fmt.tprintf("/sys/class/drm/card%d/device/pp_dpm_mclk", match)),
	}
}

// metrics_print_shaders prints one per-shader timing table, longest first.
@(private)
metrics_print_shaders :: proc(title: string, rows: []Shader_Summary) {
	if len(rows) == 0 {
		return
	}
	fmt.eprintfln("  %-42s %12s %12s %12s", title, "ms/token", "read MB/token", "read GB/s")
	for row in rows {
		bytes, has_bytes := row.read_bytes_per_token.(f64)
		gb_per_s, has_rate := row.read_gb_per_second.(f64)
		if has_bytes && has_rate {
			fmt.eprintfln("  %-42s %12.3f %13.3f %12.2f", row.name, row.ms_per_token, bytes/1e6, gb_per_s)
		} else {
			fmt.eprintfln("  %-42s %12.3f", row.name, row.ms_per_token)
		}
	}
}
