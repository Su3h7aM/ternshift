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
		ready_hits, late, wrong, bytes:                   u64,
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
		prefetch := &executor.router_prefetch
		if prefetch.enabled {
			wrong := expert_delta(&last.wrong, prefetch.stats.wrong)
			// A token scores one prefetch at most, thus the slab of the target
			// is the slab of the wrong prediction.
			wasted := wrong > 0 ? wrong * f64(qwen4_layer_slab(executor, prefetch.target).slab_stride) : 0
			tracy.plot("prefetch.ready_hits", expert_delta(&last.ready_hits, prefetch.stats.ready_hits))
			tracy.plot("prefetch.late", expert_delta(&last.late, prefetch.stats.late))
			tracy.plot("prefetch.wrong", wrong)
			tracy.plot("prefetch.bytes", expert_delta(&last.bytes, prefetch.stats.bytes))
			tracy.plot("prefetch.wrong_bytes", wasted)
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
