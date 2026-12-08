# Committed baseline fixtures

The small half of the llama.cpp reference run described in
[`docs/baseline_metrics.md`](../../docs/baseline_metrics.md). The quality tests in
`src/model` read these directly; the saved logits they describe are too large for
git and live in the cache directory instead.

| File | Content |
|---|---|
| `ppl_corpus.txt` | 1728-word / 10,344-byte corpus the perplexity baselines score |
| `tokens.txt` | prompt token ids per model, including the `--no-parse-special` variant |
| `logits_summary.txt` | one block per saved-logits fixture: vocab, argmax, top-5, prompt ids |
| `prompts/` | the canonical `c1`, `c2` and `p1`..`p5` prompts, no trailing newline |

`tools/gen_baselines.sh` regenerates all of it, including the saved logits in
`${TERNSHIFT_BASELINES:-$XDG_CACHE_HOME/ternshift/baselines}`. The prompts and the
corpus are inputs; `tokens.txt` and `logits_summary.txt` are outputs, so copy the
regenerated copies back here when their numbers change.
