# Task evaluations

Run the suite on Linux with Bubblewrap, Python 3.10 or newer, and PyArrow. The Python grader also needs `/usr/bin/python3` and working unprivileged user namespaces.

```sh
mise run shaders
mise run build-release
python3 -m venv build/eval-venv
build/eval-venv/bin/python -m pip install pyarrow
export TERNSHIFT_EVAL_PYTHON="$PWD/build/eval-venv/bin/python"

mise run eval -- /path/to/lfm3.gguf --output build/lfm3-reference.json
mise run eval -- /path/to/lfm3.gguf --reference build/lfm3-reference.json --output build/lfm3-current.json
mise run eval -- /path/to/qwen4-first-shard.gguf --ngram /path/to/ngram.gguf --output build/qwen4-reference.json
```

`--quick` runs 22 items for a smoke check. Use `--offline` after the first download. The runner fetches only pinned JSONL and Parquet files and checks their hashes. It keeps those files under `build/eval-data/`. `--binary` selects another checkout's build of `ternshift` with `infer-batch` support. `--accuracy exact|fast` and `--threads` are available for controlled comparisons. Runs use Vulkan Performance and include model load, inference and grading in wall time. Use the same model, threads, page cache and expert residency when comparing build times.

The default run has 87 items. The optional `--needle-32k` adds one Qwen4 item in a separate session. Start with the default suite for the 15-minute Qwen4 budget. The RX 580 planning estimates were 1–3 minutes for LFM3 and 5–10 minutes for Qwen4.

## Tasks

| Task | Full | Quick | Scoring |
|---|---:|---:|---|
| Maritaca AI ENEM 2022–2024 | 48 | 12 | Highest conditional log probability of A–E |
| Maritaca AI POSCOMP 2022–2023 | 32 | 6 | Highest conditional log probability of A–E |
| Arithmetic | 2 | 1 | Exact normalized number |
| Portuguese and English factual QA | 2 | 1 | Normalized name with documented variants in the grader |
| JSON tool call | 1 | 1 | Strict JSON object and expected arguments |
| Python function | 1 | 1 | Six input/output cases in a sandboxed subprocess |
| 8K needle retrieval | 1 | 0 | Exact normalized code from a record ⅜ into the prompt |

Exam choices use the same prefill row. `infer-batch` verifies that appending each answer letter preserves the prompt tokenization and adds exactly one distinct token. It reports each continuation's log probability under the full vocabulary softmax conditioned on the prompt. This follows [lm-evaluation-harness's likelihood-based multiple-choice format](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md). Generation uses single-step greedy decoding, short token limits and the explicit empty thinking block from both models' chat templates. The JSON case tests a defined text representation of a tool call. The Python subprocess receives the generated code and test inputs. The runner checks returned values against expected outputs on the host. Bubblewrap isolates the PID, user and network namespaces and mounts the Python runtime read-only. Resource limits and a three-second wall timeout bound execution.

The fixed [item IDs](../testdata/eval_selection.json) cover four ENEM domains from each year and three POSCOMP subject areas from each year. Selection ranks eligible IDs by `SHA256("ternshift-task-eval-v1:" + item_id)`. Eligibility requires a valid label, a question and five nonempty options within 2,200 combined characters. For ENEM, use question ranges 11–45, 46–90, 91–135 and 136–180. Select four text items per stratum, except that each natural sciences group replaces its fourth item with the first fully described image item from the accessible exam. For POSCOMP, use the image-free items with matching subject tags and letter-prefixed options. Select 5 mathematics, 6 computer fundamentals and 5 technology items per year. Quick mode uses the first ID in each stratum. The subset uses domain and reasoning coverage as proxies for difficulty. [tinyBenchmarks](https://arxiv.org/abs/2402.14992) uses model response panels to estimate item difficulty and discrimination. This suite has no response panel for its pinned exams and reports accuracy on the selected items directly.

## Sources and licenses

| Maritaca AI dataset | License and use |
|---|---|
| [ENEM](https://huggingface.co/datasets/maritaca-ai/enem) | Apache 2.0. The accessible exam supplies image descriptions. Cite Pires et al., [Evaluating GPT-4's Vision Capabilities on Brazilian University Admission Exams](https://arxiv.org/abs/2311.14169), and Nunes et al., [Evaluating GPT-3.5 and GPT-4 Models on Brazilian University Admission Exams](https://arxiv.org/abs/2303.17003). |
| [POSCOMP](https://huggingface.co/datasets/maritaca-ai/poscomp) | CC BY 4.0. Published by Almeida et al. in *PoETa v2: Toward More Robust Evaluation of Large Language Models in Portuguese*, IEEE Access 13, 214180–214200 (2025). |
| [BoolQ Portuguese](https://huggingface.co/datasets/maritaca-ai/boolq_pt) | The translation has no declared data license. [Upstream BoolQ](https://huggingface.co/datasets/google/boolq) declares CC BY-SA 3.0. Outside this subset. |
| [SST-2 Portuguese](https://huggingface.co/datasets/maritaca-ai/sst2_pt) | The translation has no declared data license. [Upstream GLUE](https://huggingface.co/datasets/nyu-mll/glue) labels its license `other`. Outside this subset. |
| [IMDb Portuguese](https://huggingface.co/datasets/maritaca-ai/imdb_pt) | The translation has no declared data license. [Upstream IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) labels its license `other`. Outside this subset. |
| [AG News Portuguese](https://huggingface.co/datasets/maritaca-ai/ag_news_pt) | The loader's Apache 2.0 header applies to the code. It describes the corpus as supplied for non-commercial use. [Upstream AG News](https://huggingface.co/datasets/fancyzhx/ag_news) labels the data license `unknown`. Outside this subset. |
| [OAB Bench](https://huggingface.co/datasets/maritaca-ai/oab-bench) | Apache 2.0. Its free-form legal writing requires a judge and is outside this subset. |

## Reading the results

The JSON report includes model and build metadata, item scores, prompt and generation token counts, and timings. The console shows per-task accuracy and time, the pooled exam score, and the overall score. `--reference` checks item identities and prompt/grading fingerprints before inference. The report lists right→wrong and wrong→right IDs and calculates the two-sided exact McNemar p-value for all shared items and for exams alone. The console summarizes total flips and the net accuracy change.

For the 80 exam items, an exact McNemar power calculation at two-sided α = 0.05 gives 80% power for roughly **10, 15 or 18 percentage points** of net accuracy change if 10%, 20% or 30% of paired answers are expected to flip, respectively. This assumes independent items and calculates power over the binomial distribution of discordant pairs, then the direction of each discordance. The short generation tasks and individual subject scores are smoke signals. Small pooled changes are also inconclusive at this sample size. Use matching item-level flips to investigate quality alongside corpus PPL, KLD and top-1 agreement from `ternshift perplexity --save-logits/--kld` on builds that provide those options.

## Batch inference format

`ternshift infer-batch model.gguf --file requests.jsonl --ctx 2048` opens one model session and resets sequence state between requests. Write one object per line with `id`, `prompt` and either `choices` or `max_tokens`. Prompts are already rendered and can contain special tokens. Choices are literal single-token continuations. Generation stops at EOS, `<|im_end|>` or the specified limit. Standard output is JSONL with a session metadata record followed by one result per request in input order.
