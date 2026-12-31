---
name: debug
description: Find faults in Ternshift with LLDB (Odin code and core dumps), the Vulkan validation layer (missing barriers, races, wrong API use), RADV hang reports and UMR (AMD GPU state). Use for a crash, a panic, a wrong or unstable result, a GPU hang or timeout, VK_ERROR_DEVICE_LOST, or after a change of barriers, queues or buffer lifetimes.
---

# Debug: LLDB, Vulkan validation, RADV and UMR

`mise run debug` starts each tool with the correct options. This file tells you which one to use and the traps. For speed, use Tracy (`mise run trace`). For compiler output of a shader, use the skill `shader-debug`.

## Rules

- Reproduce first, with the smallest input: one test with `--filter`, or `run` with few tokens. Save the output in a file and search in it.
- Mark each statement as **seen** (stack, error ID, register) or **inferred**. A tool with no output is not proof: make sure that it can find the fault.
- Change one thing at a time. When you know the cause, write a test that fails without the fix.
- Do not debug with prints when a breakpoint or a validation error gives the answer. Do not commit a debug print.

## Router

| Symptom | First command | Then |
| --- | --- | --- |
| Panic, bounds check, SIGSEGV, SIGILL | `mise run debug lldb -- run MODEL ...` | read the first frame in `src/`; Odin puts the failed value in `message` |
| Crash that already occurred | `mise run debug lldb --core [PID]` (`coredumpctl list`) | build again with `--debug` when the binary is a release |
| Crash in a test | `mise run debug lldb --test model --filter NAME` | |
| Program does not end | `lldb -p PID --batch -o "thread backtrace all"` | look for two locks in opposite order, or a wait for a fence |
| Memory error, use after free | `mise run test PACKAGE --asan --filter NAME` | LLDB on the address in the report |
| Result changes between runs, or wrong only on the GPU | `mise run debug vulkan --test vk --filter NAME` | `--shaders` for buffer bounds and shared memory |
| Vulkan error, device lost | `mise run debug vulkan -- run MODEL ...` | |
| GPU hang or fence timeout | read the `gpu.hang:` lines: they name the dispatch | `mise run debug hang -- ...`, then UMR |
| Wrong numbers, no error | compare each layer with the CPU path or a parity test | skill `shader-debug` |
| Slow, no fault | not here: `mise run trace` | skill `shader-profile` |

## LLDB with Odin

- The formatters come with the compiler (`base/runtime/odin_debugger.py`): strings, slices, maps, unions, `any`.
- With no terminal the command runs in batch and prints all stacks after a crash. Give more commands with `-c`:
  `mise run debug lldb -c "breakpoint set -f qwen4_vk_fitq_pool.odin -l 660" -c run -c "frame variable" -c bt -- run MODEL ...`
- Set a breakpoint by file and line, or by name with a regular expression: `breakpoint set -r pool_drain`. The full names contain the package and `::`.
- Use `frame variable a.b[3]`. `expression` reads C++, not Odin.
- A variable shows random data before the line that declares it. This is not memory corruption.
- Data race: `watchpoint set variable x` stops at the next write (hardware, 4 watchpoints, 8 bytes each).
- `--release` has no bounds checks and no lines. Its stack gives only the procedure. Use the debug build to find the line.

## Vulkan validation

- `VUID-*` is a certain error: the API was used incorrectly, although the RX 580 can accept it. Correct it.
- `SYNC-HAZARD-*` is a possible conflict. The task prints the kernel and the binding: a missing barrier, or a false alarm. The layer sees the bound range and all accesses that the shader contains, not those that this dispatch makes. Read the two dispatches before you decide. Known false alarms:
  - kernels of one group that write different parts of one buffer (`fitq_gemv_*_batch`, binding 21: one part for each expert);
  - kernels with an `operation` or `inject` parameter (`attn_qsa*`, `gdn_decode`, `hc_premix_*`): another operation of the shader makes the access.
- Compare the list before and after your change: a new line is the interesting one. The layer stops after 10 reports of one kind for each Vulkan instance, thus use `--filter`.
- It finds a conflict only in commands that run. Use a test that records the same path as the fault. It does not see what the CPU reads and writes in mapped memory: examine these by reading.
- To make sure that it sees your path, remove the barrier for one run: it must report it. Then restore the barrier.
- The debug build gives each pipeline the name of its shader. `--shaders` adds checks of buffer bounds.
- It is slow and changes the timing. Never measure speed with it. Different timing can also show a fault that is hidden in a normal run.

## GPU hang

1. `gpu.hang:` lines name the dispatch, its layer and those around it (`TERNSHIFT_GPU_TRACE=1` in a release build).
2. `mise run debug hang -- ...`: RADV writes `~/radv_dumps_<pid>_<time>`. Read `trace.log` (after "last trace point that was reached"), `pipeline.log` (program counters in the shader) and `vm_fault.log` (page fault). This mode adds synchronization: if the hang goes away, a missing barrier is probable. Use the validation layer.
3. UMR, while the GPU hangs: `mise run debug umr rings`, then `umr waves NAME` and `umr ring NAME`. The program counter of a wave shows the instruction where it waits.

UMR needs root, and only the user can give it. Ask before you use it.
- `waves --halt` stops all GPU work, also the desktop. UMR must end normally to start it again. If it did not, run the same command again.
- Reading vector registers of a wave needs GFX9 or later. An RX 580 (GFX8) gives scalar registers and state only.
- After a hang the kernel can reset the GPU in some seconds. Read the state before that, or read the RADV report.
- Do not run `umr` in a loop, and never write registers (`-w`, `-vw`).

## Sources

- Mesa, [Debugging GPU hangs with RADV](https://docs.mesa3d.org/drivers/amd/hang-debugging.html) and [environment variables](https://docs.mesa3d.org/envvars.html)
- [UMR documentation](https://umr.readthedocs.io/en/main/wave_status.html)
- Khronos, [synchronization validation](https://github.com/KhronosGroup/Vulkan-ValidationLayers/blob/main/docs/syncval_usage.md)
- Odin, [`base/runtime/odin_debugger.py`](https://github.com/odin-lang/Odin/blob/master/base/runtime/odin_debugger.py)
- The skill `leanrea` for the form: a router, few calls, evidence for each statement
