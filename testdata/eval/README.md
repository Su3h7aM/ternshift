# Task evaluation fixtures (suite v2)

`scripts/eval` scores 346 fixed items (320 multiple-choice + 24 compiled code
tasks + 1 nested JSON tool-call + 1 8K needle) in the full suite, and 69 items
in `--quick`. Multiple-choice items return exact full-vocabulary pre-sampling
log-probabilities for every option in a single prefill pass (no decode loop),
so reports include both accuracy and `mean_logprob` of the correct option.

## Groups, sources, licenses and time budget

Estimated wall time assumes 330 tok/s prefill and 40 tok/s decode on an RX 580.

| Group | Full | Quick | Options / Type | Source | License | Pinned revision | Contamination | Est. min (full / quick) |
|---|---:|---:|---|---|---|---|---|---:|
| `enem` | 48 | 12 | 5-opt MCQ (PT) | [maritaca-ai/enem](https://huggingface.co/datasets/maritaca-ai/enem) (downloaded at run time) | Apache-2.0 | `b2a7257356b0` | medium | 0.8 / 0.2 |
| `poscomp` | 32 | 6 | 5-opt MCQ (PT) | [maritaca-ai/poscomp](https://huggingface.co/datasets/maritaca-ai/poscomp) (`poscomp.jsonl`) | CC-BY-4.0 | `9bdc9e19274f` | medium | 0.4 / 0.1 |
| `supergpqa` | 120 | 20 | 10-opt MCQ (EN, hard) | [m-a-p/SuperGPQA](https://huggingface.co/datasets/m-a-p/SuperGPQA) (`supergpqa.jsonl`) | ODC-BY | `4430d4458112` | low | 1.5 / 0.25 |
| `mmlu-pro` | 80 | 16 | 10-opt MCQ (EN) | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (`mmlu-pro.jsonl`) | MIT | `b189ec765aa7` | medium | 1.0 / 0.20 |
| `systems-mc` | 40 | 8 | 5-opt MCQ (EN) | Original (`systems-mc.jsonl`): Vulkan/GPU, Linux kernel, concurrency, asm/SIMD | MIT | repo | none | 0.6 / 0.12 |
| `code-odin` | 10 | 2 | Compiled Odin tests | Original (`code-tasks.jsonl`): slices, `defer`, `or_return`, unions, `bit_set`, `#soa`, allocators, `matrix`, parametric, ring buffer | MIT | repo | none | 1.2 / 0.25 |
| `code-c` | 8 | 2 | Compiled C11 tests | Original (`code-tasks.jsonl`): align, ULEB128, CRC32, UTF-8, Morton, arena, lock-free SPSC, fp16→fp32 | MIT | repo | none | 0.9 / 0.2 |
| `code-go` | 6 | 2 | Compiled Go tests | Original (`code-tasks.jsonl`): intervals, LRU, bounded worker pool, generic ring, CRC frame codec, bitset | MIT | repo | none | 0.9 / 0.2 |
| `tool-call` | 1 | 1 | Nested JSON check | Original (in `scripts/lib/eval.jq`) | MIT | repo | none | 0.05 / 0.05 |
| `needle-8k` | 1 | 0 | 8K context lookup | Original (in `scripts/lib/eval.jq`) | MIT | repo | none | 0.5 / 0.0 |
| **Total** | **346** | **69** | | | | | | **~7.9 / ~1.6** |

`Idavidrein/gpqa` was skipped because it requires accepting gated terms on
Hugging Face. `McEval` and `HumanEval-X` Go tasks were skipped because their
test harnesses require `github.com/stretchr/testify/assert` (external network
dependency). Python/JavaScript tasks and the old trivial arithmetic/factual
items were removed.

## Attribution and SHA-256

- `poscomp.jsonl`: Almeida et al., *PoETa v2: Toward More Robust Evaluation of
  Large Language Models in Portuguese*, IEEE Access 13 (2025).
  SHA-256: `f173bed78b345216df23e0f3d3705be2b735a8af03ec6ca7810ea53d6c03260d`.
- `enem` (downloaded to `build/eval-data/enem/<rev>/`): Pires et al.
  (arXiv 2311.14169) and Nunes et al. (arXiv 2303.17003). Verified at run time.
- `supergpqa.jsonl`: 120 `difficulty == "hard"`, 10-option items (`<= 1100`
  chars) selected by `SHA256("ternshift-task-eval-v2:" + id)` across CS (25),
  engineering (25), math (25), physics (25), and other sciences/logic (20) from
  `SuperGPQA-all.jsonl` (upstream SHA-256 prefix: `28b998e70205`).
  SHA-256: `9c86c2b7ec4158eaf0fc71a2bebd8cac84dad06bf0688d92f25ba0862adb1c11`.
- `mmlu-pro.jsonl`: 80 10-option items (`<= 1100` chars) selected by
  `SHA256("ternshift-task-eval-v2:" + id)` across CS (15), engineering (15),
  math (15), physics (15), law (10), and economics (10).
  SHA-256: `f04efcc443d071a8b9e7c1a25caad53db0813f92f38f9d7aadcc9b072e272730`.
- `systems-mc.jsonl`: 40 original 5-option items with balanced answer positions
  (`A:7, B:7, C:11, D:6, E:9`).
  SHA-256: `127963a503eb8b9234d5dd5c7bf7c24e107b229955c2851406b14d31d20a97aa`.
- `code-tasks.jsonl`: 24 original code tasks (Odin, C11, Go) verified in the
  bubblewrap sandbox (reference passes, wrong solution fails).
  SHA-256: `c1e6d40fb5e7208e87ae8196448457b28906231293cc1da43c25295b3c1cf533`.
- `selection.json`: ENEM and POSCOMP stratum IDs.
  SHA-256: `60a94ebb33638c66ab48ec4d5250990113358f69d885c8727d9ca9405eef556d`.

## Statistical sensitivity

With 320 paired multiple-choice items at 80% power (`alpha = 0.05`, two-sided):

- **Accuracy (McNemar)**: assuming 10–15% discordant pairs between two close
  quantizations of the same model, the smallest detectable net difference is
  about **4.9–6.1 percentage points** (down from 10–18 pp with 80 items).
- **Mean log-probability of the correct option** (continuous paired metric):
  assuming paired SD `0.3–0.6` nats, the paired SE is `0.017–0.034` nats and
  the smallest detectable difference is about **0.05–0.09 nats**.

With `--reference`, `scripts/eval` prints the exact McNemar p-value, 95%
percentile bootstrap CI (2,000 resamples, fixed seed) for both accuracy and
mean log-probability deltas, and explicitly labels each result as `significant`
or `not significant`.
