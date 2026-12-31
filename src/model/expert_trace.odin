package model

// The expert plots of a trace. One sample holds the change of each counter
// since the sample before it, thus an expert is counted one time.
//
// The first plot of a sample is `moe.tokens` (decode and verify rounds) or
// `moe.prefill_tokens` (prefill chunks): the rows of the sample. The reader
// uses it to group the other plots.

@(require) import "../tensor"
import "../tracy"

when tracy.ENABLED {
	@(private)
	Expert_Trace :: struct {
		hits, misses, promotions, evictions, cpu_experts: u64,
	}
} else {
	@(private)
	Expert_Trace :: struct {}
}

when tracy.ENABLED {
	// The change of a counter. A counter that starts again gives its value.
	@(private = "file")
	expert_delta :: proc(last: ^u64, now: u64) -> f64 {
		change := now >= last^ ? now - last^ : now
		last^ = now
		return f64(change)
	}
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
		tracy.plot("moe.hits", expert_delta(&last.hits, manager.expert_hits))
		tracy.plot("moe.misses", expert_delta(&last.misses, manager.expert_misses))
		tracy.plot("moe.promotions", expert_delta(&last.promotions, manager.promotions))
		tracy.plot("moe.evictions", expert_delta(&last.evictions, manager.evictions))
		tracy.plot("moe.cpu_experts", expert_delta(&last.cpu_experts, executor.counters.cpu_experts))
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
