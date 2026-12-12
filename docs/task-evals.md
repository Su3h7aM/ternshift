# Task evaluations

The runner is a shell script (`scripts/eval`) that needs `jq`, `curl` and `sha256sum`. Grading the generated Python also needs Bubblewrap, `/usr/bin/python3` and working unprivileged user namespaces; the candidate code is the only thing that ever runs under Python. `mise run eval` builds the release binary first.

```sh
mise run eval /path/to/lfm3.gguf --output build/lfm3-reference.json
mise run eval /path/to/lfm3.gguf --reference build/lfm3-reference.json --output build/lfm3-current.json
mise run eval /path/to/qwen4-first-shard.gguf --ngram /path/to/ngram.gguf --output build/qwen4-reference.json
```

Options: `--quick` (22 items), `--needle-32k` (adds the 32K needle item, Qwen4 only), `--reference result.json`, `--engine ternshift|llamacpp`, `--accuracy exact|fast`, `--threads N`, `--offline`. `scripts/eval --self-test` checks the grading and statistics logic without a model.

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

The fixed [item IDs](../testdata/eval/selection.json) cover four ENEM domains from each year and three POSCOMP subject areas from each year. Selection ranks eligible IDs by `SHA256("ternshift-task-eval-v1:" + item_id)`. Eligibility requires a valid label, a question and five nonempty options within 2,200 combined characters. For ENEM, use question ranges 11–45, 46–90, 91–135 and 136–180. Select four text items per stratum, except that each natural sciences group replaces its fourth item with the first fully described image item from the accessible exam. For POSCOMP, use the image-free items with matching subject tags and letter-prefixed options. Select 5 mathematics, 6 computer fundamentals and 5 technology items per year. Quick mode uses the first ID in each stratum. The subset uses domain and reasoning coverage as proxies for difficulty. [tinyBenchmarks](https://arxiv.org/abs/2402.14992) uses model response panels to estimate item difficulty and discrimination. This suite has no response panel for its pinned exams and reports accuracy on the selected items directly.

## Sources and licenses

| Maritaca AI dataset | License and use |
|---|---|
| [ENEM](https://huggingface.co/datasets/maritaca-ai/enem) | Apache 2.0. The accessible exam supplies image descriptions. Cite Pires et al., [Evaluating GPT-4's Vision Capabilities on Brazilian University Admission Exams](https://arxiv.org/abs/2311.14169), and Nunes et al., [Evaluating GPT-3.5 and GPT-4 Models on Brazilian University Admission Exams](https://arxiv.org/abs/2303.17003). |
| [POSCOMP](https://huggingface.co/datasets/maritaca-ai/poscomp) | CC BY 4.0. The 32 selected items are copied to `testdata/eval/poscomp.jsonl` from the pinned revision `9bdc9e19` (source file SHA-256 `0b60b092…`). Published by Almeida et al. in *PoETa v2: Toward More Robust Evaluation of Large Language Models in Portuguese*, IEEE Access 13, 214180–214200 (2025). |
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

## llama.cpp comparison

Use the Vulkan build of `llama-server`. The December 11 comparison used `5825fefbc`, built on the evaluation host in `/path/to/llama.cpp/build/bin`. Set `LD_LIBRARY_PATH` if the binaries were moved after linking and still look for their shared libraries in the original build directory.

```sh
llama_bin=/path/to/llama.cpp/build/bin
export LD_LIBRARY_PATH="$llama_bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mise run eval /path/to/lfm3.gguf --engine llamacpp \
  --llama-server "$llama_bin/llama-server" \
  --offline --reference build/lfm3-reference.json --output build/lfm3-llama.json
mise run eval /path/to/qwen4-first-shard.gguf --engine llamacpp \
  --llama-server "$llama_bin/llama-server" \
  --llama-cpu-moe 36 --ngram /path/to/ngram.gguf \
  --offline --reference build/qwen4-reference.json --output build/qwen4-llama.json
```

The adapter sends the same rendered ChatML, verifies each answer letter appends one token, and takes the raw first-token log probabilities from `/completion`. The server normalizes over the full vocabulary before returning the top 256 entries. If an answer is missing, the adapter repeats the prompt with a full-vocabulary response and records the retry. Generation uses temperature zero, seed 1 and the same token budgets. Prompt-cache reuse, context shifting, and multi-request batching are disabled.

Both engines use the model weights as stored. The llama.cpp comparison uses eight threads, Vulkan layer offload, flash attention off, and `-b 64 -ub 64` for every prompt, including the needle. Qwen4 uses `-ncmoe 36` and the same Q8_0 PLE shard via `--ple`. Keep `-b 64 -ub 64`, use stock clocks and voltage on an idle machine, and check the kernel log for GPU resets before and after each run.

### Perplexity

Use the first 65,536 bytes of `$TERNSHIFT_BENCH_DIR/prompts/corpus.txt`, decoded as UTF-8, and omit the line containing `<|` so literal chat-control tokens do not affect the comparison. The resulting 65,258-byte corpus has SHA-256 `3594e462f19f90dc1cee93071a385742b51f83ec4f5b58ca9802c01d5bdd05d4`. For each model, the first 6,144 token IDs match between engines. Both score 3,069 next tokens in the second halves of three 2,048-token windows.

```sh
head -c 65536 $TERNSHIFT_BENCH_DIR/prompts/corpus.txt | sed '/<|/d' > "$corpus"
build/ternshift perplexity "$model" --file "$corpus" --chunks 3 --ctx 2048 \
  --profile performance --device vk --threads 8
"$llama_bin/llama-perplexity" -m "$model" -f "$corpus" \
  --chunks 3 --no-escape -c 2048 -dev Vulkan0 -ngl 99 -fit off -fa off \
  -b 64 -ub 64 -t 8 -tb 8 --no-warmup
```

For Qwen4, append `--ngram "$ple"` to ternshift and `-ncmoe 36 --ple "$ple"` to llama.cpp.

### RX 580 results, December 11, 2026

Ternshift `d05c8d5` used `-o:speed -microarch:native -no-bounds-check`, the Performance profile and `TERNSHIFT_NO_DISK_CACHE=1`. The llama.cpp `5825fefbc` build used Release, native CPU instructions and Vulkan. Both used eight threads on an idle Ryzen 7 5700X with the RX 580 at the fixed 1340 MHz / 1080 mV profile. Model files started cold by `fincore`. Full-suite context capacity was 9,216. Task wall time includes model loading and grading.

The throughput probe uses the same raw prompt and identical prompt token IDs within each model, context capacity 2,048, greedy decoding and a cap of 65 generated tokens. The prompts are `$TERNSHIFT_BENCH_DIR/prompts/prompt-lfm-1024.txt` and `prompt-gsq-1024.txt`. Rates come from the native `ternshift run` and `llama-completion` timing summaries in one uninstrumented run per engine. Decode timing covers 64 steps after the first token. Both rates exclude model loading. The probe pairs started at 50–53 °C in `high` DPM mode, with the same 1340 MHz / 1080 mV core setting. The rates describe these configurations, including the llama.cpp microbatch cap and each engine's Qwen4 expert placement.

#### LFM3 1.7B BR Q4_K_S

| Measure | ternshift | llama.cpp |
|---|---:|---:|
| ENEM | 24/48 | 24/48 |
| POSCOMP | 13/32 | 14/32 |
| Agent tasks | 3/6 | 3/6 |
| 8K needle | 1/1 | 1/1 |
| Total | 41/87 | 42/87 |
| Task wall time | 30.2 s | 41.8 s |
| PPL | 28.7052 | 28.7205 |
| Prefill, 1,012 tokens | 1,142.34 tok/s | 793.76 tok/s |
| Decode, 64 steps | 130.34 tok/s | 123.30 tok/s |

The 8K prompt was 8,177 tokens in both engines. The sole flip from ternshift to llama.cpp was `poscomp/POSCOMP_2023_8`, wrong→right. The exam delta was +1.25 percentage points and the exact McNemar p-value was 1.00 on exams and on the full suite. The PPL difference was +0.05% on this corpus.

#### Qwen4 35B-A3B GSQ-RCO IQ3_XXS

| Measure | ternshift | llama.cpp |
|---|---:|---:|
| ENEM | 38/48 | 39/48 |
| POSCOMP | 25/32 | 25/32 |
| Agent tasks | 4/6 | 3/6 |
| 8K needle | 1/1 | 1/1 |
| Total | 68/87 | 68/87 |
| Task wall time | 187.2 s | 570.9 s |
| PPL | 6.1107 | 6.1501 |
| Prefill, 1,030 tokens | 81.91 tok/s | 47.78 tok/s |
| Decode, 64 steps | 32.31 tok/s | 18.21 tok/s |

The 8K prompt was 8,178 tokens in both engines. The optional 32K probe was outside this comparison's GPU window. The PPL difference was +0.64% on this corpus. The host reported `high` DPM mode for the llama.cpp PPL run and `manual` for the ternshift run, with the same 1340 MHz / 1080 mV core setting.

Going from ternshift to llama.cpp, `enem/2022/questao_140` and `tool-call/1` flipped right→wrong. The tool-call arguments were correct inside a Markdown fence, which fails the strict JSON grader. `enem/2023/questao_99` and `enem/2023/questao_108` flipped wrong→right. The exam delta was +1.25 percentage points and the overall delta was zero. Both exact McNemar p-values were 1.00.

Neither model's exam delta clears the suite's noise floor. The 80 exam items have about 80% power to detect a 15 percentage-point difference at 20% paired discordance. The PPL values describe this corpus, and the per-task scores describe these fixed items.
