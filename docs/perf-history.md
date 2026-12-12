# Performance history

Quick matrix (`mise run bench-main`), steady-state automatic residency (shared
warm-up-trained profile, page cache warmed), Performance profile,
median of reps, tok/s. Numbers only — no machine-local paths.

| date | commit | lfm3 2K prefill | lfm3 plain | lfm3 draft4 decode (acc, per round) | qwen4 2K prefill | qwen4 plain | qwen4 mtp2 decode (acc, per round) | qwen4 mtp3 decode (acc, per round) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-12-12 | f4a3f7d59df0 | 1130.0 | 134.9 | 133.5 (40%, 0.0) | 337.3 | 35.8 | 35.8 (44%, 0.4) | 35.6 (45%, 0.5) |
