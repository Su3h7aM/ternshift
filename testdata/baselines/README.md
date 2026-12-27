# Committed baseline fixtures

The small half of the llama.cpp reference run that `scripts/baselines`
regenerates. The quality tests in
`src/model` read these directly; the saved logits they describe are too large for
git and live in the cache directory instead.

| File | Content | License / source | SHA-256 |
|---|---|---|---|
| `ppl_corpus.txt` | 1728-word / 10,344-byte corpus the perplexity baselines score | MIT (original text written for this repository) | `8313f9f6e0a083d3a34866422b96554018c98c802b682e6d6a1d56080833111a` |
| `tokens.txt` | prompt token ids per model, including the `--no-parse-special` variant | MIT; numeric output of llama.cpp b13735 (fd36a77cf), no expressive content | `170c94ffb8365d5a32f837ce1561a60facff668978f1b1ed96ed2713ca98b060` |
| `logits_summary.txt` | one block per saved-logits fixture: vocab, argmax, top-5, prompt ids | MIT; numeric output of llama.cpp b13735 (fd36a77cf), no expressive content | `85c4ba223521f4aab60e78f406996712db66b5004cff9a93d63806cf9261e0b1` |
| `prompts/c1.txt` | canonical `c1` prompt, no trailing newline | MIT (original text written for this repository) | `04b3b090ea7ad1062a1b52bc72f0f22369aa611b1155782d9a088dab0b74bf12` |
| `prompts/c2.txt` | canonical `c2` prompt, no trailing newline | MIT (original text written for this repository) | `5c3d9a73529aa65b3ad0671de2cd46c82b1f5f65f9cb36de2f0397e74449ee03` |
| `prompts/p1.txt` | prompt p1 | MIT (original text) | `04b3b090ea7ad1062a1b52bc72f0f22369aa611b1155782d9a088dab0b74bf12` |
| `prompts/p2.txt` | prompt p2 | MIT (original text) | `414f694d276c916988fa6bd16520a0c71c90721f6724c297bfaabd72f24b2225` |
| `prompts/p3.txt` | prompt p3 | MIT (original text) | `78385b50762a718ba5b16785acd3d94c75eb1c6ebb65dca615a8920789e74aa3` |
| `prompts/p4.txt` | prompt p4 | MIT (original text) | `54018bdf1f605efce9dc350ed75357e7701d0ce384e730e03359beb04c0836e0` |
| `prompts/p5.txt` | prompt p5 | MIT (original text) | `b07c76d64e2640ba5ca7bcba746c9d5d628d07da2c770471f83d5411b56d57ac` |

`scripts/baselines` regenerates all of it, including the saved logits in
`${TERNSHIFT_BASELINES:-$XDG_CACHE_HOME/ternshift/baselines}` against
llama.cpp b13735 (fd36a77cf). The prompts and the corpus are inputs; `tokens.txt` and
`logits_summary.txt` are outputs: a full run copies them back here and updates
their hashes above.
