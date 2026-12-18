package model

import "core:math"
import "core:testing"
import "../cpu"
import "../gguf"
import "../modeldir"
import "../tensor"
import "../tokenizer"

@(test)
lfm3_decision_mask :: proc(t: ^testing.T) {
	zeros: [4]f32
	values := [4]f32{1, 3, 5, 9}
	scopes := [4]i32{0, 1, 2, 1}
	output: [4]f32
	cfg := cpu.attention_config(1, 1, 1)
	cpu.gqa_attention_cached_f32(output[:], zeros[:], zeros[:], values[:], 1, 0, 4, cfg, nil, scopes[:])
	expect_slices_close(t, "shared and private scopes", output[:], []f32{4.5, 13.0/3, 3, 13.0/3}, 1e-6)
	cfg.swa_window = 2
	cpu.gqa_attention_cached_f32(output[:], zeros[:], zeros[:], values[:], 1, 0, 4, cfg, nil, scopes[:])
	expect_slices_close(t, "causal SWA", output[:], []f32{1, 2, 4, 7}, 0)
}

@(test)
lfm3_decision_readouts :: proc(t: ^testing.T) {
	model: Synthetic_Model
	if !synthetic_open(t, &model) {
		return
	}
	defer synthetic_close(&model)
	weights := &model.weights
	tokens := SYNTHETIC_TOKENS
	scopes := []i32{0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2}
	positions := []i32{11, 6}
	weights.cfg.causal = true
	_, accepted := lfm3_decision_forward(weights, &model.scratch, &model.pool, tokens[:], scopes, positions)
	testing.expect(t, !accepted)
	weights.cfg.causal = false
	batch, batch_err := batch_make(&weights.cfg, len(tokens))
	if !testing.expect(t, batch_err == nil) {
		return
	}
	defer batch_destroy(&batch)
	history: [6*SYNTHETIC_EMBEDDING]f32
	taps: [7*SYNTHETIC_EMBEDDING]f32
	set := Decision_Set{scopes, history[:], taps[:]}
	all := make([]f32, len(tokens)*SYNTHETIC_VOCAB)
	defer delete(all)
	_, err := forward_pass(
		weights, nil, &model.scratch, &model.pool, tokens[:], 0, &batch.rows, .All,
		all_logits = all, batch_scratch = &batch.scratch, decision = &set,
	)
	testing.expect(t, err == .None)
	for pass in 0..<2 {
		if pass == 1 {
			other, ok := lfm3_decision_forward(weights, &model.scratch, &model.pool, tokens[3:], scopes[3:], []i32{0})
			testing.expect(t, ok)
			delete(other)
		}
		got, ok := lfm3_decision_forward(weights, &model.scratch, &model.pool, tokens[:], scopes, positions)
		if !testing.expect(t, ok) {
			return
		}
		defer delete(got)
		testing.expect_value(t, len(got), len(positions)*SYNTHETIC_VOCAB)
		for position, index in positions {
			expect_slices_close(t, "readout", got[index*SYNTHETIC_VOCAB:][:SYNTHETIC_VOCAB],
			                    all[int(position)*SYNTHETIC_VOCAB:][:SYNTHETIC_VOCAB], 0)
		}
	}
}

@(private)
decision_test_probs :: proc(
	t: ^testing.T,
	tok: ^tokenizer.Tokenizer,
	row: []f32,
	temperature: f32,
	labels: [][]string,
	want: []f32,
	tolerance: f32 = 1e-3,
) {
	scores: [3]f32
	peak := -math.INF_F32
	for group, index in labels {
		score := -math.INF_F32
		for label in group {
			ids, err := tokenizer.encode(tok, label, false)
			defer delete(ids)
			testing.expect(t, err == .None)
			if len(ids) == 1 {
				score = max(score, row[ids[0]])
			}
		}
		scores[index] = score
		peak = max(peak, score)
	}
	total: f32
	for index in 0..<len(labels) {
		scores[index] = math.exp_f32((scores[index]-peak)/temperature)
		total += scores[index]
	}
	for expected, index in want {
		prob := scores[index]/total
		testing.expectf(t, abs(prob-expected) < tolerance, "%v: got %.8f, want %.8f", labels[index], prob, expected)
	}
}

// decision_test_prompt packs the §5 billing message with its three
// questions (refund noul, team choice, urgency score) into one d1 set.
@(private)
decision_test_prompt :: proc(t: ^testing.T, tok: ^tokenizer.Tokenizer) -> (tokens, scopes, positions: [dynamic]i32) {
	TAIL :: "<|im_end|>\n<|im_start|>assistant\n<think></think>"
	parts := []string{
		"<|startoftext|><|im_start|>user\nI was charged twice this month, please refund one of them.\n\n\nQUESTION:\n",
		"Is the customer asking for a refund?\n\nReply with yes or no only." + TAIL,
		"QUESTION:\nWhich team should handle this?\n\nOptions:\nA Charges, refunds, invoices\nB App or site faults\nC Suspected unauthorised use\n\nReply with the option code only." + TAIL,
		"QUESTION:\nHow urgent is this?\n\n0 Can wait\n1 Today\n2 Blocking the customer now\n\nReply with a single digit 0-2 only." + TAIL,
	}
	for part, scope in parts {
		ids, err := tokenizer.encode(tok, part, true)
		defer delete(ids)
		testing.expect(t, err == .None)
		append(&tokens, ..ids)
		for _ in ids {
			append(&scopes, i32(scope))
		}
		if scope > 0 {
			append(&positions, i32(len(tokens)-1))
		}
	}
	testing.expect_value(t, len(tokens), 126)
	testing.expect_value(t, positions[0], i32(40))
	return
}

// decision_test_goldens checks the readout rows of the first `count`
// questions of decision_test_prompt against the §5 goldens.
@(private)
decision_test_goldens :: proc(t: ^testing.T, tok: ^tokenizer.Tokenizer, cfg: ^LFM3_Config, rows: []f32, count: int) {
	noul := [][]string{{"yes", "Yes", "YES"}, {"no", "No", "NO"}}
	width := cfg.vocab_size
	refund: f32 = count == 1 ? 0.9974581 : 0.9976622
	decision_test_probs(t, tok, rows[:width], cfg.decision_temperature_noul, noul, []f32{refund})
	if count == 3 {
		decision_test_probs(t, tok, rows[width:][:width], cfg.decision_temperature_choice,
		                    [][]string{{"A", " A"}, {"B", " B"}, {"C", " C"}}, []f32{0.9786772, 0.00929686, 0.01202597})
		decision_test_probs(t, tok, rows[2*width:], cfg.decision_temperature_score,
		                    [][]string{{"0"}, {"1"}, {"2"}}, []f32{0.879428, 0.1128816, 0.0076904}, 0.0025)
	}
}

@(test)
lfm3_decision_golden :: proc(t: ^testing.T) {
	path := modeldir.d1_path()
	if path == "" {
		return
	}
	file, open_err := gguf.open(path, .Mmap)
	if !testing.expect(t, open_err == .None) {
		return
	}
	defer gguf.close(file)
	weights, load_err := lfm3_weights_load(file)
	if !testing.expect(t, load_err == .None) {
		return
	}
	defer lfm3_weights_destroy(&weights)
	tok, tok_err := load_tokenizer(file)
	if !testing.expect(t, tok_err == .None) {
		return
	}
	defer tokenizer.destroy(&tok)
	pool: tensor.Thread_Pool
	if !testing.expect(t, tensor.thread_pool_init(&pool, 8) == .None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	cfg := &weights.cfg
	scratch: cpu.Scratch
	if !testing.expect(t, cpu.scratch_init(&scratch, max(cfg.feed_forward_length, 3*cfg.embedding_length), 1) == nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	tokens, scopes, positions := decision_test_prompt(t, &tok)
	defer delete(tokens)
	defer delete(scopes)
	defer delete(positions)
	for count in ([]int{1, 3}) {
		end := positions[count-1]+1
		rows, ok := lfm3_decision_forward(&weights, &scratch, &pool, tokens[:end], scopes[:end], positions[:count])
		if !testing.expect(t, ok) {
			return
		}
		defer delete(rows)
		decision_test_goldens(t, &tok, cfg, rows, count)
	}
}
