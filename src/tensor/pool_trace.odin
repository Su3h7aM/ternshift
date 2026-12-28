package tensor

@(require) import "core:sync"
import "../tracy"

// The dispatches that ran on the caller because the pool was in use.
@(private)
pool_inline_fallbacks: u64

@(private)
pool_inline_sampled: u64

// pool_trace_sample plots the inline fallbacks since the sample before it.
@(disabled = !tracy.ENABLED)
pool_trace_sample :: proc() {
	when tracy.ENABLED {
		total := sync.atomic_load_explicit(&pool_inline_fallbacks, .Relaxed)
		tracy.plot("pool.inline_fallbacks", f64(total - sync.atomic_exchange_explicit(&pool_inline_sampled, total, .Relaxed)))
	}
}
