# Pending work (2027-01-01)

Open work that is not in `su3h7am/fitq2-gguf-kernels`. Numbers are for Qwen4-35B-A3B FITQ2 2.75bpw on an RX 580 (8 GB).

## Faults

- **Start can fail** with "allocations exceed the VRAM budget". Seen while other processes held VRAM; not confirmed as the only cause. Seen also in a start directly after `kill -9` of another `serve`; the same start worked later, with the VRAM free.
- The Vulkan validation layer reports possible `hc_fused.spv` synchronization hazards in MTP prefill. Not examined.
- MTP prefill at 2049 tokens was not run again after the fix, and `ab`, `eval` and `versus` were not run on the final branch.
- **The engine does not see a cgroup memory limit**: it reads `/proc/meminfo`.
- The machine went down at about 13:56 under GPU load. Cause unknown (possibly power). A compute ring timeout occurred at 03:09 the same day.

## In the branch, not yet measured on the model

- Learned cache (profile v4): hit rate in a session and after a restart, and the effect with 4 GB of VRAM. Old builds reject a v4 profile.
- PLE prefetch: `qwen4.ple_wait` and tier rows before and after, plain decode and `--mtp 5`.
- GPU idle by CPU zone (`trace --report FILE idle`): new traces of plain and MTP decode.

## Not merged

| Branch | Content | Why not merged |
|---|---|---|
| `su3h7am/sampled-gpu-readback` | GPU selection of the sampled logits | Gain inside the noise; check if step times get steadier |
| `su3h7am/dflash2-targets` | DFlash2 on Qwen4 and Inkling2 | Paused: no speed gain yet |

## Next steps

- Decide Linux or own cache for experts in RAM. No test yet. First add to Tracy: wait for expert reads, faults per read, resident share, SSD bytes. Then compare: Linux alone, Linux with advice and locks, own cache with direct reads; at 31 GB and 8 GB of RAM.
- Choose VRAM and RAM use from the measured gain. One run each, prompt 2048, decode: 8+31 GB 41.7 tok/s, 4+31 GB 28.9, 8+8 GB 33.8, 4+8 GB 16.5 (33 of 63 ms per token is CPU experts).
- GPU idle in decode is 17% (plain) and 20% (MTP 2). Ideas: run CPU misses on the worker thread in verify, fewer pool dispatches per layer, move residency accounting off the critical path.
- MTP with 5 or more drafts: host stalls (CPU experts, PLE reads) more than GEMM time.
- HC mixer: a 512-thread up pass only for M=1, and an 8-row down pass.
