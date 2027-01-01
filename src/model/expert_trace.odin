package model

// The expert plots of a trace. One sample holds the change of each counter
// since the sample before it, thus an expert is counted one time.
//
// The first plot of a sample is `moe.tokens` (decode and verify rounds) or
// `moe.prefill_tokens` (prefill chunks): the rows of the sample. The reader
// uses it to group the other plots.

@(require) import "core:fmt"
@(require) import "core:time"
@(require) import "../tensor"
import "../tracy"

when tracy.ENABLED {
	@(private)
	Expert_Trace :: struct {
		hits, misses, promotions, evictions, cpu_experts: u64,
		ple_hits, ple_misses: u64,
		evicted_read: time.Tick,
	}
} else {
	@(private)
	Expert_Trace :: struct {}
}

when tracy.ENABLED {
	// tier_trace_rate is the hit share of one sample, or 0 with no routes.
	@(private = "file")
	tier_trace_rate :: proc(hits, misses: f64) -> f64 {
		total := hits + misses
		return hits / total if total > 0 else 0
	}

	// The change of a counter. A counter that starts again gives its value.
	@(private = "file")
	expert_delta :: proc(last: ^u64, now: u64) -> f64 {
		change := now >= last^ ? now - last^ : now
		last^ = now
		return f64(change)
	}
}

// The size of the expert cache after its first fill: the experts in it, all
// experts, and the VRAM budget and reserve that gave the size.
@(private, disabled = !tracy.ENABLED)
expert_trace_cache :: proc(bytes, budget, reserve: u64, resident, experts: int) {
	text: [160]u8
	tracy.message(fmt.bprintf(text[:], "expert.cache bytes=%d budget=%d reserve=%d resident=%d experts=%d", bytes, budget, reserve, resident, experts))
}

@(private, disabled = !tracy.ENABLED)
qwen4_trace_experts :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, rows: int, prefill: bool) {
	when tracy.ENABLED {
		if prefill {
			tracy.plot("moe.prefill_tokens", f64(rows))
		} else {
			tracy.plot("moe.tokens", f64(rows))
		}
		last := &executor.expert_trace
		manager := &executor.residency
		hits, misses, promotions, cpu_experts := manager.expert_hits, manager.expert_misses, manager.promotions, executor.counters.cpu_experts
		if executor.fitq_vk != nil {
			// The FITQ cache counts its routes itself. The shared prefill path
			// uses the counters of the residency manager and the executor.
			cache := &executor.fitq_vk.pool
			hits += cache.hits
			misses += cache.misses
			promotions += cache.promotions
			cpu_experts += cache.cpu_misses
		}
		hits_delta := expert_delta(&last.hits, hits)
		misses_delta := expert_delta(&last.misses, misses)
		tracy.plot("moe.hits", hits_delta)
		tracy.plot("moe.misses", misses_delta)
		tracy.plot("moe.promotions", expert_delta(&last.promotions, promotions))
		tracy.plot("moe.evictions", expert_delta(&last.evictions, manager.evictions))
		tracy.plot("moe.cpu_experts", expert_delta(&last.cpu_experts, cpu_experts))
		tracy.plot("tier.vram_hit_rate", tier_trace_rate(hits_delta, misses_delta))
		if cache := executor.ple_cache; cache != nil {
			ple_hits := expert_delta(&last.ple_hits, cache.hits)
			ple_misses := expert_delta(&last.ple_misses, cache.misses)
			tracy.plot("tier.ple_hit_rate", tier_trace_rate(ple_hits, ple_misses))
		}
		if time.tick_since(last.evicted_read) >= 100*time.Millisecond {
			last.evicted_read = time.tick_now()
			tracy.plot("mem.vram_evicted_bytes", f64(qwen4_vram_evicted_bytes(&executor.vram_follow)))
		}
		if executor.batch != nil && executor.batch.verify_graph.stats_pending {
			graph := &executor.batch.verify_graph
			tracy.plot("moe.verify_cpu_experts", f64(graph.stats_cpu_experts))
			tracy.plot("moe.verify_gpu_experts", f64(graph.stats_gpu_experts))
			tracy.plot("moe.verify_cpu_slots", f64(graph.stats_cpu_slots))
			tracy.plot("moe.verify_gpu_slots", f64(graph.stats_gpu_slots))
			tracy.plot("moe.verify_cpu_ms", f64(graph.stats_cpu_ns)/1e6)
			tracy.plot("moe.verify_layers", f64(graph.stats_layers))
			graph.stats_pending = false
		}
		tensor.pool_trace_sample()
	}
}

when tracy.ENABLED {
	// The routes of the chunks. The counters of the engine have only the decode
	// visits, and bench prints them.
	@(private)
	ink_trace_chunk_routes, ink_trace_chunk_hits: u64
}

// Inkling2 counts the routes of its decode visits and its prefill and verify
// chunks.
@(private, disabled = !tracy.ENABLED)
ink_vk_trace_experts :: proc(engine: ^Inkling2_Vk_Engine, rows: int, prefill: bool) {
	when tracy.ENABLED {
		last := &engine.expert_trace
		hits := expert_delta(&last.hits, engine.resident_hits + ink_trace_chunk_hits)
		misses := expert_delta(&last.misses, engine.total_routes - engine.resident_hits + ink_trace_chunk_routes - ink_trace_chunk_hits)
		if prefill {
			tracy.plot("moe.prefill_tokens", f64(rows))
		} else {
			tracy.plot("moe.tokens", f64(rows))
		}
		tracy.plot("moe.hits", hits)
		tracy.plot("moe.misses", misses)
		tracy.plot("moe.promotions", expert_delta(&last.promotions, engine.expert_fills))
		tracy.plot("moe.evictions", expert_delta(&last.evictions, engine.expert_evictions))
		tensor.pool_trace_sample()
	}
}
