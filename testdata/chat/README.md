# Chat template fixtures

`cases.json` and the `*_*.txt` renderings are original test data written for
this repository and covered by its MIT license. `render_golden.py` regenerates
the renderings.

The three reference Jinja templates are copied from the model GGUFs' own
`tokenizer.chat_template` metadata and keep their upstream licenses:

| File | Source | License | SHA-256 |
|---|---|---|---|
| `qwen4.jinja` | Qwen/Qwen4-35B-A3B, https://huggingface.co/Qwen/Qwen4-35B-A3B | Apache-2.0, https://www.apache.org/licenses/LICENSE-2.0 | `fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f` |
| `lfm3.jinja` | LiquidAI LFM3 chat template shipped in the GGUF, https://huggingface.co/LiquidAI/LFM3-1.7B | LFM Open License v1.0, https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE | `f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818` |
| `inkling2.jinja` | Inkling-2 GGUF, https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GGUF | Apache-2.0, https://www.apache.org/licenses/LICENSE-2.0 | `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc` |

The renderings are short functional prompt strings produced by those templates.
