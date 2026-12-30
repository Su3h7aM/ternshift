# Benchmarks

Comparison of Ternshift, llama.cpp and strata-gfx803 on one Radeon RX 580 (8 GB).
Measured on 2026-12-30. Most values are one measurement: read small differences as noise.

## System

| Part | Value |
|---|---|
| GPU | Radeon RX 580 8 GB, PCIe 8 GT/s x16 |
| GPU settings | core up to 1340 MHz at 1090 mV, memory 2000 MHz at 975 mV, power cap 145 W |
| CPU, RAM | Ryzen 7 5700X (8 cores), 32 GB |
| Software | CachyOS, Linux 7.4.0-6, Mesa 26.3.3 (RADV) |

## Engines and settings

| Engine | Version | Settings | KV cache |
|---|---|---|---|
| Ternshift | 26.12.28 (`06f8b20e`) | `--device vk --prio high --threads 8` | f16 |
| llama.cpp | `2f90a7aab` (Vulkan) | `--moe-cache-fit` | f16 |
| strata-gfx803 | 0.7.0 (Strata 0.2.45) | performance mode, resident experts, `--prefill 4096` | int8 |

- Qwen4: `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS` with the BF16 n-gram table, the same file for all engines.
- LFM3: `LFM3-1.7B-QAD-Q4_0` with the `LFM3-1.7B-DFlash2-Q4_0` draft. strata-gfx803 does not run LFM3.
- The draft length is the same for all engines: MTP 3 and DFlash2 7.
- strata-gfx803 cannot run this Qwen4 file without MTP. Its KV cache is int8, which uses less memory than f16.
- strata-gfx803 started with an empty expert table and learned it during the run. At 120K it used `--kv-resident 16384`.
- **Cold** is the first start, with empty caches. **Warm** is a restart that reuses the caches of this run.

## Speed

Each cell is prompt speed / answer speed in tok/s. Each request generates 256 tokens at temperature 0.

### Qwen4 35B

| Prompt, mode | Ternshift | llama.cpp | strata-gfx803 |
|---|---:|---:|---:|
| 1.5K, plain, cold | 169 / 40 | 194 / 25 | - |
| 1.5K, plain, warm | 441 / 41 | 273 / 26 | - |
| 1.5K, MTP 3, cold | 167 / 47 | 161 / 24 | 19 / 22 |
| 1.5K, MTP 3, warm | 430 / 47 | 239 / 25 | 245 / 23 |
| 32K, plain | 377 / 37 | 252 / 21 | - |
| 32K, MTP 3 | 369 / 53 | 221 / 20 | 236 / 15 |
| 120K, plain | 378 / 33 | 197 / 13 | - |
| 120K, MTP 3 | 365 / 46 | 134 / 12 | 331 / 21 |

Time for a full request, in seconds:

| Prompt, mode | Ternshift | llama.cpp | strata-gfx803 |
|---|---:|---:|---:|
| 32K, MTP 3 | 94 | 160 | 156 |
| 120K, MTP 3 | 336 | 917 | 377 |

The long prompts are source text with a code near the start. The request asks for the code and a summary.
All engines returned the code in all completed long runs.

### LFM3 1.7B

| Prompt, mode | Ternshift | llama.cpp |
|---|---:|---:|
| 1.5K, plain, warm | 1077 / 151 | 951 / 125 |
| 1.5K, DFlash2 7, warm | 1033 / 281 | 922 / 88 |
| 32K, plain | 732 / 112 | 608 / 100 |
| 32K, DFlash2 7 | 711 / 98 | 583 / 45 |
| 120K | no answer | not finished |

At 120K, Ternshift gave no answer in three attempts of 14 to 24 minutes, with and without DFlash2.
The cause is not known. llama.cpp was at 99% of the prompt after 7.2 minutes (282 tok/s), when the time limit stopped it.

### Code task with an 80K prompt

One coding request per engine: 81K tokens (Odin and Jujutsu skills, source files of this repository and a task),
768 generated tokens, thinking on. Sampling: temperature 0.9, top-k 40, top-p 0.95, repeat penalty 1.05.
All engines used MTP 3, an 8-bit KV cache (q8_0, or int8 for strata-gfx803), a context of 90112 and the caches
that they made earlier in this benchmark. The speed of code generation changes with the output, because of MTP.

| Engine | Prompt tok/s | Answer tok/s | Full request (s) |
|---|---:|---:|---:|
| Ternshift | 392 | 52 | 221 |
| strata-gfx803 | 347 | 20 | 273 |
| llama.cpp | 219 | 22 | 404 |

## Memory and load time

Memory at the end of the request. VRAM is for the whole card, with about 0.5 GiB of desktop.
RAM is the "used" value of the system. It does not include mapped model files, which Ternshift and llama.cpp use.
Thus the RAM values do not compare directly with strata-gfx803, which holds experts in locked RAM.

| Qwen4, MTP 3 | Ternshift | llama.cpp | strata-gfx803 |
|---|---:|---:|---:|
| VRAM at 32K / 120K (GiB) | 7.2 / 7.2 | 7.2 / 7.2 | 8.0 / 8.0 |
| RAM at 32K / 120K (GiB) | 5.5 / 5.8 | 6.5 / 5.9 | 15.6 / 16.7 |
| Load, cold / warm (s) | 9 / 2 | 13 / 7 | 16 / 15 |

## Quality

87 questions (48 ENEM, 32 POSCOMP, 7 short tasks), thinking off, one pass, the same chat request for all engines.
Sampling: temperature 0.9, top-k 40, top-p 0.95, repeat penalty 1.05, seed 1.
This test finds large losses only. A difference of a few questions is noise.

| Correct answers | Ternshift | llama.cpp | strata-gfx803 |
|---|---:|---:|---:|
| Qwen4, total (87) | 67 | 64 | 68 |
| Qwen4, ENEM (48) | 37 | 37 | 37 |
| Qwen4, POSCOMP (32) | 24 | 22 | 25 |
| Qwen4, short tasks (7) | 6 | 5 | 6 |
| LFM3, total (87) | 35 | 32 | - |

Qwen4 used MTP 3. For LFM3, Ternshift used DFlash2 7 and llama.cpp used no draft.
Many LFM3 answers had no readable letter (29 and 39), so LFM3 values only compare the two engines.

### Same text, token by token

Perplexity (PPL) on the second half of 3 windows of 512 tokens (765 scored tokens), plain decode, f16 KV cache.
Lower PPL is better. KL divergence and top-1 agreement compare Ternshift with llama.cpp as the reference.
strata-gfx803 has no tool for these values.

| Model | PPL Ternshift | PPL llama.cpp | KL mean / p99 (nats per token) | Same top-1 token |
|---|---:|---:|---:|---:|
| Qwen4 | 3.26 | 3.26 | 0.0052 / 0.056 | 98.0% |
| LFM3 | 13.86 | 13.86 | 0.000002 / 0.000014 | 99.9% |

On this text, Ternshift gives almost the same probabilities as llama.cpp. The sample is small.

## Draft length

Short prompt, answer speed in tok/s, from the settings test before the run.

| Draft | Ternshift | llama.cpp |
|---|---:|---:|
| Qwen4 MTP 1 / 2 / 3 | 48 / 47 / 54 | 30 / 30 / 26 |
| LFM3 DFlash2 3 / 7 / 15 | 153 / 282 / 263 | 130 / 86 / 39 |

llama.cpp is faster with Qwen4 MTP 1 and LFM3 DFlash2 3 than with the lengths of the tables above.
DFlash2 is not identical: Ternshift sizes a token tree, llama.cpp a token sequence.

## Not measured

- 8-bit KV cache, except in the code task.
- Quality with thinking on.
- MTP 1 and DFlash2 3 on long prompts.
- llama.cpp answers to the questions with the LFM3 draft.

To compare Ternshift with llama.cpp on your machine, run `mise run versus`.
