# Pending work (2027-01-01)

Open work that is not in `su3h7am/fitq2-gguf-kernels`. Numbers are for Qwen4-35B-A3B FITQ2 2.75bpw on an RX 580 (8 GB).

## Faults

- **MTP prefill fails** ("failed to populate Qwen4 MTP KV during trunk prefill"): 12 of 12 runs at 2048 tokens with `TERNSHIFT_NO_DISK_CACHE=1`. The first batched FITQ projection (`fc_embedding`, 64 rows) returns an error that its caller replaces with `.Vulkan`.
- **Start can fail** with "allocations exceed the VRAM budget". Seen while other processes held VRAM; not confirmed as the only cause.
- **The engine does not see a cgroup memory limit**: it reads `/proc/meminfo`.
- The machine went down at about 13:56 under GPU load. Cause unknown (possibly power). A compute ring timeout occurred at 03:09 the same day.

## In the branch, not yet measured on the model

- Learned cache (profile v4): hit rate in a session and after a restart, and the effect with 4 GB of VRAM. Old builds reject a v4 profile.
- PLE prefetch: `qwen4.ple_wait` and tier rows before and after, plain decode and `--mtp 5`.
- GPU idle by CPU zone (`trace --report FILE idle`): new traces of plain and MTP decode.

## Not merged

| Branch | Content | Why not merged |
|---|---|---|
| `su3h7am/fitq-hc-mixer` | Bytes and FLOPs of the HC mixer in the trace | The Tracy capture test fails with this commit |
| `su3h7am/vk-dispatch-occupancy` | 1024-lane small dispatches | 2 to 2.7 times faster in microbenchmarks, no gain on the model |
| `su3h7am/sampled-gpu-readback` | GPU selection of the sampled logits | Gain inside the noise; check if step times get steadier |

## Next steps

- Decide Linux or own cache for experts in RAM. No test yet. First add to Tracy: wait for expert reads, faults per read, resident share, SSD bytes. Then compare: Linux alone, Linux with advice and locks, own cache with direct reads; at 31 GB and 8 GB of RAM.
- Choose VRAM and RAM use from the measured gain. One run each, prompt 2048, decode: 8+31 GB 41.7 tok/s, 4+31 GB 28.9, 8+8 GB 33.8, 4+8 GB 16.5 (33 of 63 ms per token is CPU experts).
- GPU idle in decode is 17% (plain) and 20% (MTP 2). Ideas: run CPU misses on the worker thread in verify, fewer pool dispatches per layer, move residency accounting off the critical path.
- MTP with 5 or more drafts: host stalls (CPU experts, PLE reads) more than GEMM time.
- HC mixer: a 512-thread up pass only for M=1, and an 8-row down pass.
