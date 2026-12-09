# Why Qwen4 MTP decode is slower than plain decode

W19-A audit. I read the code at `main` `0b2f0c0`, with read-only checks of `su3h7am/w19m-mtp-gpu` (`986eead`, plus the W19-M `4e3a513` numbers relayed by the orchestrator). Nothing ran on the GPU. Every number comes from one of three places: W19-M's measurements, the `96eddb6` battery metrics in `~/.local/state/ternshift/2026-12-09-stock-voltage/battery-96eddb6/w18t-ctx*-profile-integrated.metrics.json`, or byte counts computed from the GGUF headers.

## Summary

The engine has no single fundamental flaw. Four separate causes stack up:

1. **Verify reads every dense weight once per token, not once per batch.** All dense trunk matrices in this GGUF are Q8_0 or BF16. For M ≤ 5 the batch path uses a batched matrix kernel only for Q4_K, Q5_K and Q6_K. Everything else falls back to a per-token GEMV loop, by design, to stay bit-exact with M=1. Each extra verify token therefore re-reads about 1.95 GB of dense weights, roughly 10 ms.
2. **Verify runs routed GPU experts one bucket at a time, through shared single-token scratch.** Most buckets hold one entry, and gate/up are IQ4_XS, which has no GEMV-M. Each expert becomes about 4 dispatches, 4 copies and several barriers, all serialized. Plain decode runs every resident expert of a layer in a 3-phase batched shader.
3. **Commit replays tokens.** When a window is partially accepted, every accepted token after the first goes through the full `forward_token` again, at about 57 ms each. That is the 15.6, 29.8 and 42.2 ms commit cost at K = 2, 3, 4.
4. **The physical floor: CPU-tier expert bytes scale with M.** Only about 35% of routed expert evaluations hit VRAM slabs. The other 208 per token stream about 393 MB from DRAM on the CPU. A window of M tokens touches about M times as many distinct experts. This part of verify cannot be flat on this machine. Only the dense and head bytes, 2.37 GB, about 12 ms, amortize across the batch.

Causes 1 to 3 are engine bugs or design choices and are fixable. Cause 4 is the limit. Fixing 1 to 3 should bring K=3 verify (M=4) from about 145–168 ms down to about 50–60 ms. Even at that floor, the measured acceptance gives only about 1.2–1.4× over plain decode. 2× is out of reach unless expert residency or acceptance rises a lot.

## Bytes per token (GGUF `UD-Q4_K_S`)

| Part | Bytes per forward | Where it runs |
|---|---:|---|
| Dense trunk, blocks 0–39 (Q8_0 projections, BF16 PLE and indexer, F32 norms and routers) | 2.016 GB (≈1.95 GB on GPU, since the router runs as a Q8_0 copy) | GPU |
| Head: `output.weight` Q6_K plus the HC head mixer | 0.422 GB | GPU |
| One routed expert: gate and up IQ4_XS, down Q5_K | 1.887 MB | slab or CPU |
| 320 routed evaluations (40 layers × top-8) | 604 MB | about 35% GPU, 65% CPU |

From the battery at `96eddb6` (ctx 1920 and 10860, profiled):
- 208–216 CPU expert assignments per token.
- `cpu_expert_ms_per_token` 14.9–15.8, which is 393 MB / 15 ms ≈ **26 GB/s** effective CPU streaming.
- `gpu_expert_assignment_rate` 0.33–0.35.
- 81 submits and 41 fences per token.
- `compute_gap_ms_per_token` 25.9–27.4, of which `gpu_idle_for_cpu_ms_per_token` is 9.7–10.3.

## Q1: why verify cost grows with M

The measured M=1..5 times are 59.5, 100.0, 122.8, 145.5 and 176.2 ms. Each extra token adds 23–31 ms. The jump from M=1 to M=2 is 41 ms, because M=1 uses the decode path and M ≥ 2 uses the batch path.

### 1a. Dense GEMVs run per token (about 10 ms per extra token)

- `qwen4_vk_hybrid_batch_use_batched_mat` (`src/model/qwen4_vk_hybrid_batch.odin:1808`) uses GEMV-M only when `qwen4_vk_hybrid_batch_gemv_m_capable` is true. That function returns false for `.F32, .BF16, .Q8_0, .IQ4_XS` (`:1744`). The comment at `:1805` gives the reason: "Keeping small-M Q8_0/BF16/IQ4_XS on per-token GEMV makes M=2..5 bit-exact with M=1".
- When the batched kernel is unavailable, `qwen4_vk_hybrid_batch_project` (`:1846`, loop at `:1862`) runs, for each token: a copy into the single-token buffer, then a GEMV, then a copy out. The single-token buffers are shared, so the tokens serialize behind transfer and compute barriers.
- These per-token loops cover GDN QKV/gate, beta/alpha and ssm_out (`record_gdn` `:2014`); QSA q/k/v/o and the indexer; the shared expert (`record_shared` `:2864`); the HC pre-mix down/inject (`:1972`) and up projections; and the router (`record_route`, per-token loop `:2850`).
- `shaders/` has `lfm3_gemv_m_q{4,5,6}_k.comp`, which `lfm3_vk_gemv_m_parity_test.odin` checks to be bitwise equal to GEMV at M=1..5. There is no `gemv_m_q8_0`, `gemv_m_bf16` or `gemv_m_iq4_xs`. Because the Q*_K variants already prove bitwise equality, the exactness argument does not require the per-token fallback.
- Cost: (M−1) × 1.95 GB at about 197 GB/s (the measured best GEMV rate) ≈ **9.9 ms per extra token**, plus the per-token copy and barrier chains.

### 1b. Routed GPU experts run per bucket (about 5–12 ms per extra token)

- In Verify, `qwen4_vk_hybrid_batch_moe` records each resident bucket with `qwen4_vk_hybrid_batch_record_gpu_bucket` (loop around `:3150`; body `:2573`).
- Each bucket gets a gather copy, then the expert projections, then a scatter copy (`:2649`, `:2672`).
- Count-1 buckets, the usual case since consecutive tokens share few experts, take the single-token path (`:2614`): copy into `executor.buffers.input`, GEMV gate, GEMV up, barrier, SwiGLU, barrier, GEMV down, copy out of `expert_outputs`. That is about 4 dispatches, 4 copies and 4 or more barriers per expert, all strictly serialized through shared scratch.
- Buckets of 2 to 5 entries still miss GEMV-M, because gate/up are IQ4_XS.
- Plain decode instead calls `qwen4_vk_hybrid_record_gpu_experts_batched` (`src/model/qwen4_vk_hybrid.odin:1594`, chosen at `:1719`). It runs `qwen4_moe_batched_gate_up_swiglu.comp` and `qwen4_moe_batched_down.comp` over every resident expert of a layer in 3 phases with 2 barriers.
- At M=5 with about 35% residency, that is about 14 resident entries per layer, 560 serialized expert sequences and several thousand barriers per verify. Each sequence moves 1.9 MB, about 10 µs of bandwidth, but costs tens of µs in dispatch and barrier drain on Polaris. W19-M's notes point at the same spot ("per-bucket gathers, GEMVs and scatters").

### 1c. CPU-tier experts (about 9–15 ms per extra token; physical)

- On `main`, the Verify branch runs `qwen4_moe_cpu_run_decode` once per token in router-slot order (`:3185`–`:3220`).
- W19-M (`986eead`) replaces this with `qwen4_moe_cpu_run_buckets` over per-(token, slot) partials. Each distinct missed expert is read once per window, and the fold order is kept. That is the right fix.
- Distinct experts still grow almost linearly with M. Each one is 1.887 MB from DRAM at 26 GB/s today, or about 40 GB/s with a DRAM-bound kernel.
- This is the only part of verify cost that is inherent on this hardware.

### 1d. Per-layer synchronization doubles in verify

- `run_chunk` (`:3395`) does two fenced round trips per layer:
  1. Dense submit, then `cmd_wait_reuse` (`:3527`/`:3530`).
  2. Host copies the FFN rows and routes, builds the buckets, records and submits the experts, runs the CPU tier, then waits again (`:3314`).
- That is 81 submits and **81 fences** per verify, against 81 and 41 for decode.
- The next layer's dense command buffer is recorded only after that second wait. Recording, including all the per-token loops above, sits on the critical path while the GPU is idle.
- Plain decode records the combine and the next dense block into one submission while the experts run (`qwen4_vk_hybrid.odin:2458`–`2522`).

### QSA and GDN are not the cause

- GDN windows of M ≤ 5 run in one `qwen4_gdn_trunk.comp` dispatch per layer, with the recurrent tile kept in shared memory (`:2104`).
- QSA uses `qwen4_qsa_batch.comp` over the window.
- The snap-after-first split runs the GDN shader twice per layer and copies 2 MiB (`:2047`). Over 30 layers that is roughly 0.5 ms.

## Q2: why the draft was not about 1/40 of a token

- The earlier draft cost 49–58 ms, of which `cpu_moe` was 47–56 ms. Block 40's 8 routed experts (Q5_K, 2.16 MB each) ran on the CPU.
- The trunk never touches block-40 experts, so they are cold in both the page cache and the residency heat. The 31.8 GiB model is mmap-backed on a host with about 22 GiB available, so those reads went to disk.
- W19-M's GPU expert bank now does a draft in 1.5 ms, which matches the 57.5 MB active block-40 bytes (≈0.3 ms) plus one fence and host prep. **This is fixed.**
- With 1.5 ms drafts, drafting no longer matters. Verify and commit are the whole problem.

## Q3: flaws that also hurt plain decode

1. **A host round trip on every layer (41 fences per token).** Each layer does: read back the FFN row and GPU route ids (`qwen4_vk_hybrid.odin:2524`–`2529`), plan routes and residency on the host (`moe_begin` `:1942`), record and submit the experts, run the CPU misses, copy the partial, record the combine and next dense block, submit and wait (`:2037`). The profiled compute gap is 26 ms per token. Only about 10 ms of that is the GPU waiting on CPU experts. The other **≈16 ms per token is host latency**: readback, planning, command recording and fence wake-up, about 0.4 ms per layer. Profiling inflates it, but it is the largest fixable cost in plain decode. The same structure is doubled in verify (1d).
2. **Low expert residency.** At 33–35% GPU assignment, the CPU tier is about 15 ms per token, at 26 GB/s against roughly 40 GB/s possible for DDR4-3200 dual channel. More slabs, or a faster CPU kernel, help plain decode and verify alike.
3. **GPU kernel efficiency is unknown.** Profiled GPU busy is 36 ms per token, while the byte floor is 2.37 + 0.21 GB ≈ 13 ms at 197 GB/s. Timestamps add barriers, so the true unprofiled figure is probably closer to 15–20 ms. The per-shader rows (`decode_shaders`) were empty in the battery. Ranking them, as `docs/qwen4-decode-roofline.md` step 4 describes, is still pending and is the only GPU run worth asking for.
4. Everything is recorded every token. The per-layer command buffers have static descriptors and could be pre-recorded once for each (layer, M) pair, which takes recording off the critical path in both decode and verify.

## Q4: roofline and ranked fixes

### What verify should cost

Assumptions: dense and head read once (2.37 GB at 197 GB/s ≈ 12 ms); about 20% expert overlap between window tokens; 35% residency; fences at about 50 µs × 41.

| M | Dense + head | GPU experts | CPU experts @ 40 GB/s (@ 26) | Sync | Floor | Measured |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12 ms | 1 ms | 10 ms (15) | 2 ms | **≈ 25 ms** (decode) | 43–57 ms |
| 2 | 12 ms | 2 ms | 18 ms (28) | 2 ms | **≈ 34 ms** | 100–118 ms |
| 4 | 12.5 ms | 3 ms | 30 ms (46) | 2 ms | **≈ 48 ms** (63 at 26 GB/s) | 145–168 ms |
| 5 | 12.5 ms | 4 ms | 37 ms (57) | 2 ms | **≈ 56 ms** | 176–190 ms |

These floors assume the GPU and CPU experts overlap fully within a layer. Dense work cannot overlap the CPU tier, because layer L+1 depends on layer L.

The measured times are about 3× the floor. Per extra token, the excess over the floor is about 10 ms from per-token dense reads, 5–12 ms from per-bucket experts, and a few ms from doubled fences and recording.

### Ranked fixes

| # | Fix | Where | Expected gain |
|---|---|---|---|
| 1 | Keep the verify state per position instead of replaying. In the GDN trunk, write the recurrent and conv state after each window token into M slots (the snap-after-first copy at `:2047`, done for every token; 2 MiB per layer per slot). Alternatively, keep each token's k/v/β/g and re-advance the state from the post-token-0 image with a GDN-only kernel (about 63 MB read and written, ≈0.6 ms). Do the same for the PLE conv history. Take `res_hc` from `h_rows[a]`, which verify already reads back for every row (`res_read_plan` `:432`). KV and indexer cells beyond the prefix are already overwritten. Commit then becomes one restore copy, with no `qwen4_vk_hybrid_replay_tokens` (`:4293`, `:4382`, `:4393`). | batch GDN record, `commit_or_rollback` | Commit 15.6/29.8/42.2 → **≈1 ms** at K=2/3/4. Saves 15–41 ms per round. |
| 2 | Add `gemv_m_q8_0`, `gemv_m_bf16` and `gemv_m_iq4_xs`, built on the GEMV lane split so they are bitwise equal to GEMV, like the Q*_K versions. Extend `gemv_m_capable` (`:1744`, `:1777`). That removes the per-token loops in `batch_project`, premix, shared expert and router. | shaders, `:1728`–`:1876` | **≈10 ms per extra token**: about 10 ms at M=2 and 40 ms at M=5. |
| 3 | Verify experts through the decode batched shaders, extended with a per-entry input-row index (`qwen4_moe_batched_*`). One gate/up/SwiGLU dispatch and one down dispatch over all resident (token, expert) entries per layer, with no gather or scatter. The order matches decode exactly. | `batch_moe` `:3150`, `record_gpu_experts_batched` | **≈5–12 ms per extra token**, about 20–45 ms at M=5. |
| 4 | Land W19-M's grouped CPU buckets for verify (per-slot partials, distinct expert read once). | `986eead` | Unique-miss bytes only. A few ms at M ≥ 3. |
| 5 | Put verify on the decode structure: record the combine and next dense block into one submission and drop the separate dense fence. That is 41 fences instead of 81. Pre-record per-(layer, M) command buffers. | `run_chunk` `:3395` | ≈4–8 ms per verify. Pre-recording also helps plain decode. |
| 6 | Cut the per-layer host round trip in plain decode: GPU-side residency lookup (slab table on the device), indirect dispatch for resident experts, and read back only the compact CPU miss list. | `moe_begin`, `route_plan` | Up to ≈10 ms per token in plain decode (part of the 16 ms host gap). It helps verify equally. |
| 7 | Make the CPU expert kernel DRAM-bound (26 → about 40 GB/s), and spend VRAM on slabs rather than an oversized snapshot. | `qwen4_moe_cpu_fast.odin` | ≈5 ms per token in decode, ≈M × 5 ms in verify. |
| 8 | Policy: draft at most K=2 until fixes 1–3 land. Acceptance by position (53/27/13/5%) means each draft at position 3 or later costs about 25 ms of verify for about 0.1 tokens. | spec gate | Stops the losses at K=3–4 right away. |

### Projected speedup with measured acceptance (K=4 positions 53/27/13/5%; K=1 60%)

The plain baseline is 43 ms (23.24 tok/s, Performance). The decode host overhead (fix 6) is left as it is, so verify keeps the same per-forward overhead as decode:

| K | Verify after fixes 1–5 | Round (draft + verify + commit) | Tokens per round | tok/s | vs plain |
|---:|---:|---:|---:|---:|---:|
| 1 | ≈ 43 + 12 = 55 ms | 57 ms | 1.60 | 28 | 1.21× |
| 2 | ≈ 43 + 22 = 65 ms | 69 ms | 1.80 | 26 | 1.13× |
| 3 | ≈ 43 + 32 = 75 ms | 80 ms | 1.93 | 24 | 1.04× |

Each extra token is costed at about 10–12 ms of union CPU expert bytes at 26 GB/s. Deeper drafts lose because CPU expert bytes do not amortize.

With fix 6 and fix 7 as well (decode ≈ 30 ms), K=1 projects to about 1.25×.

2× needs one of two things: about 2 accepted drafts per round, or VRAM residency well above 35%, so that most expert bytes come from the GPU and amortize like the dense weights.

## GPU runs

None were needed for these conclusions. One run would confirm 1a and 1b directly: a `--profile-vk` capture of `verify_batch` at M=1 and M=5 with per-shader rows, counting dispatches and barriers per layer. Ask for `LOCK gpu` only once fix 2 or 3 is ready to measure.
