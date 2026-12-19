package model

import "../cpu"
import "../tensor"

@(private)
Decision_Set :: struct {
	scopes:  []i32,
	history: []f32,
	taps:    []f32,
}

Decision_Workspace :: struct {
	batch: Batch,
	conv:  []f32,
	count: int,
}

decision_workspace_destroy :: proc(work: ^Decision_Workspace) {
	delete(work.conv, work.batch.allocator)
	batch_destroy(&work.batch)
	work^ = {}
}

lfm3_decision_forward :: proc(
	weights: ^LFM3_Weights,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	tokens, scopes, readout_positions: []i32,
	embed_spans: []Embedding_Span = nil,
	allocator := context.allocator,
	workspace: ^Decision_Workspace = nil,
) -> (logits: []f32, ok: bool) {
	cfg := &weights.cfg
	count := len(tokens)
	readouts := len(readout_positions)
	if cfg.causal || count == 0 || count > cfg.context_length || len(scopes) != count ||
	   readouts == 0 || readouts > count {
		return nil, false
	}
	for token in tokens {
		if token < 0 || int(token) >= weights.token_embd.rows {
			return nil, false
		}
	}
	for position in readout_positions {
		if position < 0 || int(position) >= count {
			return nil, false
		}
	}
	span_end := 0
	for span in embed_spans {
		if cfg.embedding_length <= 0 || span.start < span_end || span.count <= 0 ||
		   span.start > count-span.count || span.device_buffer != nil ||
		   len(span.rows)%cfg.embedding_length != 0 ||
		   len(span.rows)/cfg.embedding_length != span.count {
			return nil, false
		}
		span_end = span.start+span.count
	}
	local: Decision_Workspace
	work := workspace
	if work == nil {
		work = &local
	}
	defer if workspace == nil {
		decision_workspace_destroy(work)
	}
	width := cfg.embedding_length
	tap_count := width*cfg.shortconv_l_cache
	if work.count != count {
		decision_workspace_destroy(work)
		owner := scratch.allocator if workspace != nil else allocator
		batch, batch_err := batch_make(cfg, count, owner)
		if batch_err != nil {
			return nil, false
		}
		conv, conv_err := make([]f32, 2*tap_count-width, owner)
		if conv_err != nil {
			batch_destroy(&batch)
			return nil, false
		}
		work^ = {batch, conv, count}
	}
	batch, conv := &work.batch, work.conv
	set := Decision_Set{scopes, conv[tap_count:], conv[:tap_count]}
	_, err := forward_pass(
		weights, nil, scratch, pool, tokens, 0, &batch.rows, .None,
		batch_scratch = &batch.scratch, embed_spans = embed_spans, decision = &set,
	)
	if err != .None {
		return nil, false
	}
	hidden := batch.rows.h[:readouts*width]
	for position, index in readout_positions {
		copy(hidden[index*width:][:width], batch.rows.x[int(position)*width:][:width])
	}
	norm, norm_ok := float_vector(weights.output_norm)
	if !norm_ok {
		return nil, false
	}
	rows_norm(pool, hidden, hidden, norm, cfg.rms_epsilon, readouts, width)
	output, alloc_err := make([]f32, readouts*weights.output.rows, allocator)
	if alloc_err != nil {
		return nil, false
	}
	kernels := Kernels{readouts == 1 ? scratch : &batch.scratch, pool, readouts, weights.lora}
	if project(&kernels, output, hidden, weights.output) != .None {
		delete(output, allocator)
		return nil, false
	}
	return output, true
}
