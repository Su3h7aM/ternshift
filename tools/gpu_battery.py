#!/usr/bin/env python3
"""Run the locked Polaris GPU battery from the integrated ternshift tree.

Build with `mise run build-release && mise run shaders` before `--execute`.
Run `--prepare-validation` on integrated main to build the A/B captures.
Without `--execute` the script only prints the planned cases. Set STRATA_COMMAND
to a JSON argv array containing a prepared Qwen4 launcher and its fixed model
arguments. The script supplies short prompt IDs and greedy decode arguments.
The launcher must exec the GPU process, keep it in its process group, or use
{pidfile} in its argv to write the GPU process's host PID (e.g. podman --pidfile).
{out} expands to the output directory for bind mounting the prompt token file.
"""

import argparse
from array import array
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "testdata/baselines"
CORPUS = FIXTURES / "ppl_corpus.txt"
HOME = Path.home()
MIB = 1024**2
STOP_PATTERN = re.compile(
    r"ring\b.*\btimeout|SMU|failed ret is 65535|fence wait.*exceeded 2 s"
    r"|VK_ERROR_DEVICE_LOST|GPU STOP[^\n]*|GPU reset begin|Fence fallback timer expired",
    re.IGNORECASE,
)
WAIT_CHANNEL = re.compile(r"dma_fence|drm_syncobj.*wait|(?:amdgpu|kfd).*fence")
TEST_FAILURE = re.compile(r"^\[ERROR\]\s+---.*?\.odin:\d+:.*$", re.M)
TEST_BUG = re.compile(r"\b(?:NaN|nonfinite|non-finite|invalid quality metrics)\b|AddressSanitizer:", re.I)
RATE_PATTERN = re.compile(r"pp(\d+) ([\d.]+).*?tg(\d+) ([\d.]+)")
AB_BASE = "0ef1237"
AB_CANDIDATE = "96eddb6"
ROOFLINE_COUNTERS = "8058d9b"
QWEN_PERFORMANCE = ["--device", "vk", "--profile", "performance", "--accuracy", "exact", "--threads", "8"]
HEAT_PROMPTS = {
    "train-math": "Explain the monotone chain convex hull algorithm. Work a coordinate example and derive its complexity.",
    "train-science": "Explain ocean stratification through a northern winter and compare sea ice with lake ice.",
    "go": ("Implement a Go package that merges sorted event streams from several goroutines. "
           "Include context cancellation, a heap-based merge, backpressure, and example tests."),
    "prose": ("Write the opening chapter of a quiet mystery about an archivist sorting water-damaged letters "
              "in a coastal town. Include dialogue and describe the room through the character’s actions."),
}


class StopBattery(RuntimeError):
    pass


@dataclass
class Case:
    name: str
    model: Path
    command: list[str]
    kind: str = "bench"
    tokens: int = 0
    env: dict[str, str | None] | None = None
    cwd: Path = ROOT
    cache_policy: str = "cold"
    timeout: float | None = None


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def integer(path):
    value = read(path)
    return int(value) if value.isdigit() else None


def mem_available():
    match = re.search(r"^MemAvailable:\s+(\d+)", read(Path("/proc/meminfo")), re.M)
    return int(match[1]) * 1024


def shards(model):
    if "-00001-of-" in model.name:
        return sorted(model.parent.glob(model.name.split("-00001-of-")[0] + "-?????-of-?????.gguf"))
    return [model]


def cache_state(model, evict=False):
    paths = shards(model)
    if evict:
        for path in paths:
            with path.open("rb") as stream:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    rows = output("fincore", "-b", "-n", "-o", "RES,SIZE,FILE", *paths)
    return [
        {"path": filename, "resident_bytes": int(resident), "file_bytes": int(size)}
        for resident, size, filename in (line.split(maxsplit=2) for line in rows.splitlines())
    ]


def process_tree(pid):
    pending = [pid]
    seen = set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        for task in (Path("/proc") / str(pid) / "task").glob("*"):
            pending.extend(int(child) for child in read(task / "children").split())
            schedstat = read(task / "schedstat").split()
            yield int(task.name), read(task / "wchan"), schedstat[0] if schedstat else None


def kill_process(process, gpu_pid):
    if gpu_pid is not None:
        try:
            os.kill(gpu_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            print(f"could not signal GPU process {gpu_pid}", file=sys.stderr, flush=True)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class GPU:
    def __init__(self, device, directory):
        self.device = device
        self.hwmon = next(device.glob("hwmon/hwmon*"), device)
        self.kernel_log = (directory / "kernel.log").open("wb")
        self.journal = subprocess.Popen(
            ["journalctl", "-k", "-f", "-n", "0", "--no-pager", "-o", "cat"],
            stdout=subprocess.PIPE,
            stderr=self.kernel_log,
        )
        os.set_blocking(self.journal.stdout.fileno(), False)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.journal.stdout, selectors.EVENT_READ)
        self.pending = b""

    def close(self):
        self.selector.close()
        self.journal.terminate()
        self.journal.wait(timeout=5)
        self.journal.stdout.close()
        self.kernel_log.close()

    def check_kernel(self):
        if self.journal.poll() is not None:
            raise StopBattery("kernel log follower exited")
        while self.selector.select(timeout=0):
            chunk = os.read(self.journal.stdout.fileno(), 65536)
            if not chunk:
                raise StopBattery("kernel log stream closed")
            self.kernel_log.write(chunk)
            self.kernel_log.flush()
            self.pending += chunk
            *lines, self.pending = self.pending.split(b"\n")
            for line in lines:
                message = line.decode(errors="replace")
                if STOP_PATTERN.search(message):
                    raise StopBattery(message)

    def sample(self):
        self.check_kernel()
        clocks = [integer(self.hwmon / name) for name in ("freq1_input", "freq2_input")]
        active = [re.search(r"(\d+)\s*MHz\s*\*", read(self.device / name), re.I)
                  for name in ("pp_dpm_sclk", "pp_dpm_mclk")]
        dpm = [int(match[1]) if match else None for match in active]
        for current, state in zip(clocks, dpm):
            if current == 0 or state == 0 or (current is not None and current >= 2**32 - 10000):
                raise StopBattery(f"GPU clock telemetry lost (hwmon Hz {clocks}, DPM MHz {dpm})")
            if current is None and state is None:
                raise StopBattery("GPU clock telemetry unavailable")
        return {
            "monotonic_s": time.monotonic(),
            "vram_bytes": integer(self.device / "mem_info_vram_used"),
            "gtt_bytes": integer(self.device / "mem_info_gtt_used"),
            "gpu_busy_percent": integer(self.device / "gpu_busy_percent"),
            "core_hz": clocks[0] if clocks[0] is not None else dpm[0] * 10**6,
            "memory_hz": clocks[1] if clocks[1] is not None else dpm[1] * 10**6,
            "power_uw": integer(self.hwmon / "power1_input"),
            "mem_available_bytes": mem_available(),
        }


def check_fences(pid, wait_started, now):
    current = {}
    for tid, wchan, runtime in process_tree(pid):
        if WAIT_CHANNEL.search(wchan):
            old_channel, old_runtime, started = wait_started.get(tid, ("", None, now))
            if old_channel != wchan or old_runtime != runtime:
                started = now
            current[tid] = (wchan, runtime, started)
            if now - started > 2:
                raise StopBattery(f"thread {tid} sampled in {wchan} for more than 2 seconds")
    return current


def rss_high_water(pid):
    match = re.search(r"^VmHWM:\s+(\d+)", read(Path(f"/proc/{pid}/status")), re.M)
    return int(match[1]) / 1024 if match else 0


def idle_sample(gpu):
    def counts():
        columns = Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
        values = [int(field) for field in columns]
        return sum(values), values[3]

    before, idle_before = counts()
    gpu_samples = []
    for index in range(11):
        sample = gpu.sample()
        gpu_samples.append(sample["gpu_busy_percent"])
        if index < 10:
            time.sleep(0.1)
    after, idle_after = counts()
    return 100 * (idle_after - idle_before) / (after - before), gpu_samples


def case_run(case, directory, gpu, args):
    prefix = directory / case.name
    pidfile = prefix.with_suffix(".pid")
    command = [part.replace("{pidfile}", str(pidfile)).replace("{out}", str(directory))
               for part in case.command]
    result = {"case": case.name, "kind": case.kind, "command": command}
    result["cache_before"] = cache_state(case.model, evict=case.cache_policy == "cold")
    idle_windows = []
    for _ in range(10):
        idle, samples = idle_sample(gpu)
        busy = [sample for sample in samples if sample is not None]
        median_busy = statistics.median(busy) if busy else None
        idle_windows.append({"cpu_idle_percent": idle, "gpu_busy_percent": samples, "gpu_busy_median": median_busy})
        if idle >= args.min_idle and (median_busy or 0) <= 10:
            break
    result["idle_windows"] = idle_windows
    result["cpu_idle_before_percent"] = idle
    result["gpu_busy_before_median"] = median_busy
    result["desktop"] = output("ps", "-eo", "comm,pcpu,rss", "--sort=-pcpu").splitlines()[:24]
    before = gpu.sample()
    result["system_before"] = before
    if idle < args.min_idle or (median_busy or 0) > 10:
        result["stop"] = (f"background load before {case.name}: CPU idle "
                          f"{idle:.1f}%, median GPU busy {median_busy}%")
        prefix.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
        raise StopBattery(result["stop"])
    print(case.name, flush=True)
    with (
        prefix.with_suffix(".out").open("wb") as stdout,
        prefix.with_suffix(".err").open("wb") as stderr,
        prefix.with_suffix(".err").open("rb") as guard_log,
        prefix.with_suffix(".telemetry.jsonl").open("w", buffering=1) as trace,
    ):
        environment = dict(os.environ, TERNSHIFT_NO_DISK_CACHE="1", TERNSHIFT_SHADER_DIR=str(ROOT / "build/shaders"))
        environment.update(case.env or {})
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=case.cwd, start_new_session=True,
                                   env={key: value for key, value in environment.items() if value is not None})
        wait_started = {}
        samples = []
        peak_vram = before["vram_bytes"] or 0
        low_ram = before["mem_available_bytes"]
        joules = 0.0
        previous = None
        reaped = False
        gpu_pid = None
        peak_rss = 0
        try:
            while True:
                gpu_pid = integer(pidfile) or gpu_pid
                sample = gpu.sample()
                peak_rss = max(peak_rss, rss_high_water(gpu_pid or process.pid))
                trace.write(json.dumps(sample) + "\n")
                samples.append(sample)
                peak_vram = max(peak_vram, sample["vram_bytes"] or 0)
                low_ram = min(low_ram, sample["mem_available_bytes"])
                if previous and sample["power_uw"] is not None and previous["power_uw"] is not None:
                    joules += (sample["power_uw"] + previous["power_uw"]) / 2e6 * (
                        sample["monotonic_s"] - previous["monotonic_s"]
                    )
                previous = sample
                new_errors = guard_log.read().decode(errors="replace")
                match = STOP_PATTERN.search(new_errors)
                if match:
                    raise StopBattery(f"{case.name}: {match[0]} in engine stderr")
                if case.kind in ("focused", "gate") and (
                    bug := next((line for line in TEST_FAILURE.findall(new_errors) if TEST_BUG.search(line)), None)
                ):
                    raise StopBattery(f"{case.name}: {bug}")
                wait_started = check_fences(gpu_pid or process.pid, wait_started, sample["monotonic_s"])
                pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                if pid:
                    reaped = True
                    process.returncode = os.waitstatus_to_exitcode(status)
                    if gpu_pid is None:
                        peak_rss = max(peak_rss, usage.ru_maxrss / 1024)
                    result["returncode"] = process.returncode
                    break
                timeout = case.timeout or args.timeout
                if sample["monotonic_s"] - before["monotonic_s"] > timeout:
                    raise StopBattery(f"{case.name} exceeded {timeout} seconds")
                time.sleep(0.1)
        except BaseException as error:
            if not reaped:
                kill_process(process, gpu_pid)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    result["kill_pending"] = True
            result["stop"] = str(error) or "interrupted"
            raise
        finally:
            elapsed = samples[-1]["monotonic_s"] - samples[0]["monotonic_s"] if samples else 0
            result.update(
                peak_rss_mib=peak_rss or None,
                peak_vram_mib=peak_vram / MIB,
                vram_delta_mib=(peak_vram - (before["vram_bytes"] or 0)) / MIB,
                system_ram_increase_mib=(before["mem_available_bytes"] - low_ram) / MIB,
                elapsed_s=elapsed,
                energy_joules=joules if elapsed and all(row["power_uw"] is not None for row in samples) else None,
            )
            result["mean_power_w"] = result["energy_joules"] / elapsed if result["energy_joules"] is not None else None
            prefix.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    result["cache_after"] = cache_state(case.model)
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    diagnostic_failure = (
        case.kind in ("focused", "gate") and result["returncode"] == 1
        and TEST_FAILURE.search(read(prefix.with_suffix(".err")))
    )
    if result["returncode"] in (124, 125) or (result["returncode"] and not diagnostic_failure
                                             and not case.name.startswith(("strata-", "llama-"))):
        raise StopBattery(f"{case.name} exited {result['returncode']}; see {prefix}.err")
    return result


def summary(case, directory, result):
    prefix = directory / case.name
    text = read(prefix.with_suffix(".out")) + "\n" + read(prefix.with_suffix(".err"))
    rows = []
    if result["returncode"]:
        return
    if case.kind == "llama-bench":
        rows = [(row["n_prompt"], row["n_gen"], row["avg_ts"], row["stddev_ts"])
                for row in json.loads(read(prefix.with_suffix(".out")))]
    elif match := RATE_PATTERN.search(text):
        result.update(pp_tokens=int(match[1]), pp_ts=float(match[2]), tg_tokens=int(match[3]), tg_ts=float(match[4]))
        if case.kind == "bench":
            spreads = re.search(r"pp\d+ [\d.]+ \+/- ([\d.]+).*tg\d+ [\d.]+ \+/- ([\d.]+)", text)
            if spreads:
                result.update(pp_sd=float(spreads[1]), tg_sd=float(spreads[2]))
    elif case.kind in ("strata", "llama-paired"):
        if case.kind == "strata":
            pattern = r"{}\s+(\d+) tokens in [\d.]+ ms\s*->\s*([\d.]+) tok/s"
        else:
            pattern = r"{}\s*=\s*[\d.]+ ms\s*/\s*(\d+).*?([\d.]+) tokens per second"
        for phase, name in zip(("pp", "tg"), ("prefill", "decode") if case.kind == "strata"
                               else ("prompt eval time", r"(?<!prompt )eval time")):
            match = re.search(pattern.format(name), text)
            if match:
                result.update({phase + "_tokens": int(match[1]), phase + "_ts": float(match[2])})
    if match := re.search(r"(?:PPL |Final estimate:\s*PPL\s*=\s*)([\d.]+)", text):
        result["ppl"] = float(match[1])
    if case.kind == "strata-parity":
        tokens = re.search(r"^output\s*:\s+(\d+)", text, re.M)
        if tokens:
            result["argmax"] = int(tokens[1])
    if match := re.search(r"^battery slabs (\d+)$", text, re.M):
        result["expert_slabs"] = int(match[1])
    if match := re.search(r"^pp\d+ .*?\bDecode resident hits ([\d.]+)%", text, re.M):
        result["decode_hit_pct"] = float(match[1])
    elif match := re.search(r"^\s*R4 expert-cache hits\s+(\d+) of (\d+)", text, re.M):
        if int(match[2]) > 0:
            result["decode_hit_pct"] = 100 * int(match[1]) / int(match[2])
    result["llama_bench_rows"] = rows
    if result["energy_joules"] is not None and case.tokens:
        actual = result.get("pp_tokens", 0) + result.get("tg_tokens", 0)
        if case.kind == "bench":
            actual *= 4
        elif case.kind in ("tern-paired", "llama-paired") and actual:
            actual += 1
        elif case.kind == "strata" and actual:
            actual += 1
        if actual:
            result["whole_run_joules_per_token"] = result["energy_joules"] / actual
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


def score_logits(path):
    logits = array("f")
    logits.frombytes(path.read_bytes())
    if not logits or not all(map(math.isfinite, logits)):
        raise StopBattery(f"invalid logits in {path}")
    first, second = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)[:2]
    return {"argmax": first, "margin": logits[first] - logits[second], "vocab": len(logits)}


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise StopBattery(f"expected one instrumentation anchor in {path}: {old!r}")
    path.write_text(text.replace(old, new))


def instrument_source(source):
    infer = source / "src/cli_infer.odin"
    replace_once(infer, "\tlogits := prefill_tokens(session, prompt_ids, 0)", """
\tbattery_logits := os.get_env("TERNSHIFT_BATTERY_LOGITS", context.allocator)
\tdefer delete(battery_logits)
\tbattery_ids := os.get_env("TERNSHIFT_BATTERY_IDS", context.allocator)
\tdefer delete(battery_ids)
\tbattery_fixed_length := os.get_env("TERNSHIFT_BATTERY_FIXED_LENGTH", context.temp_allocator) == "1"
\tlogits := prefill_tokens(session, prompt_ids, 0)
\tif battery_logits != "" {
\t\tbattery_write(battery_logits, "-prefill.bin", slice.reinterpret([]u8, logits))
\t}""".lstrip("\n"))
    replace_once(infer, "\tdevice_greedy := greedy_on_device(session, params)",
                 '\tdevice_greedy := battery_logits == "" && greedy_on_device(session, params)')
    replace_once(infer, "\t\tif next == session.tokenizer.config.eos_id || (chat && next == im_end) {",
                 "\t\tif !battery_fixed_length && (next == session.tokenizer.config.eos_id || (chat && next == im_end)) {")
    replace_once(infer, "\t\t\tlogits = session_forward_token(session, next, position)", """
\t\t\tlogits = session_forward_token(session, next, position)
\t\t\tif generated == 1 && battery_logits != "" {
\t\t\t\tbattery_write(battery_logits, "-first.bin", slice.reinterpret([]u8, logits))
\t\t\t}""".lstrip("\n"))
    replace_once(infer, "\tgeneration_seconds := seconds_since(tg_started)", """
\tgeneration_seconds := seconds_since(tg_started)
\tif battery_ids != "" {
\t\tbattery_write(battery_ids, ".ids", slice.reinterpret([]u8, history[len(prompt_ids):]))
\t}""".lstrip("\n"))
    text = infer.read_text()
    infer.write_text(text + """

battery_write :: proc(prefix, extension: string, data: []u8) {
\tif err := os.write_entire_file(fmt.tprintf("%s%s", prefix, extension), data); err != nil {
\t\tfail(fmt.tprintf("battery: cannot write capture: %v", err))
\t}
}
""")
    session = source / "src/cli_session.odin"
    replace_once(session, "\toptions.profile_path = prof_path", """
\toptions.profile_path = prof_path
\tbattery_slabs := os.get_env("TERNSHIFT_BATTERY_SLABS", context.temp_allocator)
\tif battery_slabs != "" {
\t\toptions.slab_limit = 1500
\t}""".lstrip("\n"))
    text = session.read_text()
    text, changed = re.subn(r"(\texec_err := model\.\w+_hybrid_init\(&engine.exec, &session.qwen4, options\)\n)",
                          r'\1\tif exec_err == .None && battery_slabs != "" {\n'
                          r'\t\tfmt.eprintfln("battery slabs %d", len(engine.exec.slabs))\n\t}\n', text)
    if changed != 1:
        raise StopBattery(f"could not instrument Qwen4 slab count in {session}")
    session.write_text(text)
    vk = source / "src/vk/metrics.odin"
    replace_once(vk, "\tduration_ns: u64,\n\tread_bytes: u64,", "\tduration_ns: u64,\n\tmax_ns: u64,\n\tread_bytes: u64,")
    metrics_test = source / "src/cli_metrics_test.odin"
    replace_once(metrics_test, "{4, 8_000_000, 64_000_000, 4}", "{4, 8_000_000, 0, 64_000_000, 4}")
    replace_once(metrics_test, "{2, 2_000_000, 128, 1}", "{2, 2_000_000, 0, 128, 1}")
    replace_once(vk, "\t\t\t\ttiming.duration_ns += dispatch_ns",
                 "\t\t\t\ttiming.duration_ns += dispatch_ns\n\t\t\t\ttiming.max_ns = max(timing.max_ns, dispatch_ns)")
    metrics = source / "src/cli_metrics.odin"
    replace_once(metrics, "Shader_Summary :: struct {", "Shader_Summary :: struct {\n\tmax_dispatch_ms: f64,")
    replace_once(metrics, "\t\trow.ms_per_token = f64(timing.duration_ns)/f64(tokens)/1e6",
                 "\t\trow.ms_per_token = f64(timing.duration_ns)/f64(tokens)/1e6\n\t\trow.max_dispatch_ms = f64(timing.max_ns)/1e6")
    instrument_perplexity(source)
    for path in (source / "src/model").glob("*.odin"):
        text = path.read_text()
        match = re.search(r"(?m)^\w+_hybrid_record_qsa :: proc\(.*?^\}", text, re.S | re.M)
        if match:
            qsa = match[0]
            needle = next((line for line in qsa.splitlines() if "vk.cmd_dispatch(command, grid" in line), None)
            if needle is None or qsa.count(needle) != 1:
                raise StopBattery(f"cannot attribute QSA dispatches in {path}")
            operation = "grid.operation" if "grid.operation" in qsa else "operation"
            named = f"""
\t\tsaved_name := command.profile_name
\t\tswitch {operation} {{
\t\tcase 3: command.profile_name = "qwen4_qsa_rank"
\t\tcase 7: command.profile_name = "qwen4_qsa_sort"
\t\tcase 8: command.profile_name = "qwen4_qsa_cutoff"
\t\tcase 9: command.profile_name = "qwen4_qsa_emit"
\t\tcase:
\t\t}}
{needle}
\t\tcommand.profile_name = saved_name""".lstrip("\n")
            path.write_text(text[:match.start()] + qsa.replace(needle, named) + text[match.end():])
            break
    else:
        raise StopBattery("cannot find QSA instrumentation target")

    for path in (source / "src/model").glob("*hybrid_batch.odin"):
        text = path.read_text()
        if "slot := &batch.expert_submits[slot_index]" not in text:
            continue
        for slot in ("slot", "&slot"):
            anchor = f"vk.cmd_wait_reuse(&executor.ctx, {slot})"
            if text.count(anchor) != 1:
                raise StopBattery(f"cannot attribute staging fence in {path}: {slot}")
            text = text.replace(anchor, f"battery_wait_staging(&executor.ctx, {slot})")
        for library in ("fmt", "time"):
            declaration = f'import "core:{library}"'
            if declaration not in text:
                text = re.sub(r"(?m)^(package \w+)$", rf"\1\n\n{declaration}", text, count=1)
        path.write_text(text + """

battery_wait_staging :: proc(ctx: ^vk.Compute_Context, slot: ^vk.Command_Resources) -> vk.Vk_Error {
\tif ctx.metrics == nil || !slot.in_flight {
\t\treturn vk.cmd_wait_reuse(ctx, slot)
\t}
\tstarted := time.tick_now()
\terr := vk.cmd_wait_reuse(ctx, slot)
\tfmt.eprintfln("battery staging fence %d ns", u64(time.tick_since(started)))
\treturn err
}
""")
        break


def instrument_perplexity(source):
    bench = source / "src/cli_bench.odin"
    replace_once(bench, 'import "core:os"', 'import "core:os"\nimport "core:slice"')
    replace_once(bench, "\tdefer delete(out)\n\n\tfor chunk in 0 ..< wanted {", """
\tdefer delete(out)
\tcapture := os.get_env("TERNSHIFT_BATTERY_PPL_WRITE", context.allocator)
\tdefer delete(capture)
\treference := os.get_env("TERNSHIFT_BATTERY_PPL_REFERENCE", context.allocator)
\tdefer delete(reference)

\tfor chunk in 0 ..< wanted {""".lstrip("\n"))
    anchor = "\t\tsession_forward_all_logits(session, ids[base + context_only:base + ctx], context_only, out)"
    replace_once(bench, anchor, anchor + """
\t\tif capture != "" || reference != "" {
\t\t\tbattery_ppl_chunk(capture, reference, chunk, out[:evaluated*vocab], vocab)
\t\t}""")
    with bench.open("a") as stream:
        stream.write("""

battery_ppl_chunk :: proc(capture, reference: string, chunk: int, logits: []f32, vocab: int) {
\tfor value in logits {
\t\tif math.is_nan(value) || math.is_inf(value) {
\t\t\tfail("battery PPL produced nonfinite logits")
\t\t}
\t}
\tif capture != "" {
\t\tbattery_write(capture, fmt.tprintf("-%d.bin", chunk), slice.reinterpret([]u8, logits))
\t\treturn
\t}
\tdata, err := os.read_entire_file(fmt.tprintf("%s-%d.bin", reference, chunk), context.allocator)
\tif err != nil || len(data) != len(logits)*size_of(f32) {
\t\tfail("battery PPL reference logits missing or wrong size")
\t}
\tdefer delete(data)
\tplain := slice.reinterpret([]f32, data)
\tdivergence: f64
\tagreement := 0
\tfor start := 0; start < len(logits); start += vocab {
\t\tleft, right := plain[start:][:vocab], logits[start:][:vocab]
\t\tleft_top, right_top := 0, 0
\t\tfor value, index in left {
\t\t\tif value > left[left_top] {
\t\t\t\tleft_top = index
\t\t\t}
\t\t\tif right[index] > right[right_top] {
\t\t\t\tright_top = index
\t\t\t}
\t\t}
\t\tagreement += int(left_top == right_top)
\t\tleft_max, right_max := f64(left[left_top]), f64(right[right_top])
\t\tweight, right_weight, weighted_delta: f64
\t\tfor value, index in left {
\t\t\tleft_shift := f64(value) - left_max
\t\t\tright_shift := f64(right[index]) - right_max
\t\t\tprobability := math.exp(left_shift)
\t\t\tweight += probability
\t\t\tright_weight += math.exp(right_shift)
\t\t\tweighted_delta += probability*(left_shift - right_shift)
\t\t}
\t\tdivergence += weighted_delta/weight + math.ln(right_weight/weight)
\t}
\tfmt.eprintfln("battery quality chunk %d kld_sum %.9g top1 %d/%d", chunk, divergence, agreement, len(logits)/vocab)
}
""")


def instrument_mtp_test(source):
    package = source / "src/model"
    test = package / "qwen4_spec_bench_test.odin"
    replace_once(test, "\t\t\t\tspec_rate := f64(count)/time.duration_seconds(time.since(start))",
                 "\t\t\t\tspec_rate := f64(count)/time.duration_seconds(time.since(start))\n"
                 '\t\t\t\tfmt.printf("[qwen4-spec] %s %d %s rollback %d calls %.3f ms\\n",'
                 " prompt_case.name, context_size, config.label, battery_rollback_calls,"
                 " f64(battery_rollback_ns)/1e6)\n"
                 "\t\t\t\tbattery_rollback_calls, battery_rollback_ns = 0, 0")
    for path in package.glob("*.odin"):
        text = path.read_text()
        start = re.search(r"(?m)^\w+_hybrid_commit_or_rollback :: proc\(.*?^\}", text, re.S | re.M)
        if start:
            function = start[0]
            anchor = "\tif snap.pos == base_pos+1 {"
            if function.count(anchor) != 1:
                raise StopBattery(f"cannot time rollback in {path}")
            timing = """
\tbattery_rollback_start := time.tick_now()
\tdefer {
\t\tbattery_rollback_calls += 1
\t\tbattery_rollback_ns += u64(time.tick_since(battery_rollback_start))
\t}
""".lstrip("\n")
            text = (text[:start.start()] + function.replace(anchor, timing + anchor)
                    + text[start.end():] + "\n\nbattery_rollback_calls, battery_rollback_ns: u64\n")
            if 'import "core:time"' not in text:
                text = text.replace('import "core:slice"', 'import "core:slice"\nimport "core:time"', 1)
            path.write_text(text)
            return
    raise StopBattery("cannot find MTP rollback instrumentation target")


def prepare_validation(directory, dry_run):
    for variant, revision in (("reference", AB_BASE), ("integrated", AB_CANDIDATE)):
        source = directory / variant
        if dry_run:
            print(f"{variant}: archive {revision}, add capture-only probes, build release and shaders in {source}")
            continue
        source.mkdir(parents=True)
        archive = subprocess.check_output(["git", "archive", revision], cwd=ROOT)
        subprocess.run(["tar", "-x", "-C", source], input=archive, check=True)
        if variant == "reference":
            patch = subprocess.check_output(["git", "show", "--format=", ROOFLINE_COUNTERS, "--", "src"], cwd=ROOT)
            result = subprocess.run(["git", "apply", "--reject", "-"], input=patch, cwd=source)
            rejects = list(source.rglob("*.rej"))
            if result.returncode != 1 or len(rejects) != 1:
                raise StopBattery("unexpected baseline roofline instrumentation patch result")
            reject = rejects[0]
            replace_once(reject.with_suffix(""), '\t\tvk.cmd_dispatch(command, grid[0], grid[1], grid[2])\n\t\tvk.cmd_barrier_compute(command)\n\t}\n',
                         '\t\tvk.cmd_dispatch(command, grid[0], grid[1], grid[2], read_bytes[operation])\n\t\tvk.cmd_barrier_compute(command)\n\t}\n')
            reject.unlink()
        instrument_source(source)
        if variant == "integrated":
            instrument_mtp_test(source)
        commit = output("git", "-C", ROOT, "rev-parse", revision)
        flags = ["-o:speed", "-microarch:native", "-no-bounds-check"]
        (source / "build").mkdir()
        guard = source / "tools/guard_vk_fences.py"
        if not guard.exists():
            guard.parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / "tools/guard_vk_fences.py", guard)
        overlay = output(sys.executable, guard, source / "build/vk-guard")
        mise_file = source / "mise.toml"
        text = mise_file.read_text()
        text = text.replace('flags="-debug ', f'flags="-overlay:{overlay} -debug ')
        mise_file.write_text(text)
        subprocess.run(["mise", "exec", "--", "odin", "build", "src", "-out:build/ternshift", *flags,
                        f"-overlay:{overlay}",
                        f"-define:TERNSHIFT_BUILD_COMMIT={commit}", "-define:TERNSHIFT_BUILD_GIT_DIRTY=true",
                        "-define:TERNSHIFT_BUILD_FLAGS=" + " ".join(flags)], cwd=source, check=True)
        subprocess.run(["mise", "run", "shaders"], cwd=source, check=True)
        (source / "battery-revision").write_text(commit + "\n")


def exact_prompt(binary, model, source, target):
    text = source * (1 + target // max(1, len(source) // 4))
    low, high = 1, min(len(text), 125000)
    while low <= high:
        middle = (low + high) // 2
        prompt = text[:middle]
        count = int(output(binary, "tokenize", model, prompt).partition(":")[0])
        if count == target:
            return prompt
        if count > target:
            high = middle - 1
        else:
            low = middle + 1
    raise StopBattery(f"could not create an exact {target}-token prompt")


def focused_case(args, name, package, suffixes, env=None, timeout=None, flags=()):
    source = args.validation_build / "integrated"
    patterns = []
    if args.execute:
        for path in sorted((source / package).glob("*_test.odin")):
            patterns.extend(re.findall(r"^(\w+) :: proc\(t: \^testing\.T\)", path.read_text(), re.M))
    selected = []
    for suffix in suffixes:
        matching = [test for test in patterns if test.endswith(suffix)] if args.execute else [suffix]
        if len(matching) != 1:
            raise StopBattery(f"could not resolve focused test {suffix}: {matching}")
        selected.append(f"{Path(package).name}.{matching[0]}")
    return Case(name, args.qwen, [
        "mise", "exec", "--", "odin", "test", package, "-o:speed", "-microarch:native",
        "-define:ODIN_TEST_THREADS=1", "-define:ODIN_TEST_FAIL_ON_BAD_MEMORY=true",
        "-define:ODIN_TEST_NAMES=" + ",".join(selected), *flags,
        f"-overlay:{source / 'build/vk-guard/overlay.json'}",
    ], "focused", env={"TERNSHIFT_SHADER_DIR": str(source / "build/shaders"), **(env or {})},
                cwd=source, timeout=timeout)


def ab_case(args, variant, label, command, env=None, cache_policy="cold"):
    source = args.validation_build / variant
    environment = {"TERNSHIFT_SHADER_DIR": str(source / "build/shaders"), **(env or {})}
    return Case(f"{label}-{variant}", args.qwen, [
        str(source / "build/ternshift"), command[0], str(args.qwen), *command[1:],
    ], "validation", env=environment, cwd=source, cache_policy=cache_policy)


def profile_summary(data):
    out = {}
    for phase in ("prefill", "decode"):
        raw = data[phase]
        counts = raw["totals"]["vulkan"]
        out[phase] = {
            "submission_p99_ms": raw["submission"]["p99_ms"], "submission_max_ms": raw["submission"]["max_ms"],
            "over_8ms": counts["slow_submissions"], "fence_max_ms": counts["max_fence_wait_ns"] / 1e6,
            "dispatches": counts["timed_dispatches"], "submissions": counts["submits"], "fences": counts["fence_waits"],
            "missing_submission_timings": counts["recorded_submissions"] - counts["timed_submissions"],
            "busy_ms_per_token": raw["gpu_busy_ms_per_token"], "gap_ms_per_token": raw.get("compute_gap_ms_per_token"),
            "max_gap_ms": raw.get("max_compute_gap_ms"), "expert_wait_ms_per_token": raw["gpu_idle_for_cpu_ms_per_token"],
        }
    rows = []
    for shader in data["decode_shaders"] or []:
        operand_bytes = shader["read_bytes_per_token"]
        rows.append({**shader, "above_roofline_ms_per_token": (
            shader["ms_per_token"] - operand_bytes / 256e6 if operand_bytes is not None else None
        )})
    out["decode_shaders"] = sorted(
        rows, key=lambda row: row["above_roofline_ms_per_token"] or 0, reverse=True,
    )
    qsa = [row for row in rows if "qsa" in row["name"].lower()]
    out["max_qsa_dispatch_ms"] = max((row["max_dispatch_ms"] for row in qsa), default=None)
    rank = [row for row in qsa if any(tag in row["name"] for tag in ("rank", "sort", "cutoff", "emit"))]
    out["qsa_rank_ms_per_token"] = sum(row["ms_per_token"] for row in rank) if rank else None
    return out


def metrics_case(args, directory, variant, label, command, env=None, cache_policy="cold"):
    label_with_variant = f"{label}-{variant}"
    metrics = directory / f"{label_with_variant}.metrics.json"
    return ab_case(args, variant, label, [*command, "--metrics-json", str(metrics)], env, cache_policy)


def case_metrics(directory, case):
    return json.loads((directory / f"{case.name}.metrics.json").read_text())


def logits_parity(reference, candidate):
    left, right = array("f"), array("f")
    left.frombytes(reference.read_bytes())
    right.frombytes(candidate.read_bytes())
    if not left or len(left) != len(right) or not all(map(math.isfinite, left)) or not all(map(math.isfinite, right)):
        raise StopBattery(f"invalid A/B logits: {reference.name}, {candidate.name}")
    cosine = math.fsum(a * b for a, b in zip(left, right)) / (
        math.sqrt(math.fsum(a * a for a in left)) * math.sqrt(math.fsum(b * b for b in right))
    )
    left_top, right_top = max(range(len(left)), key=left.__getitem__), max(range(len(right)), key=right.__getitem__)
    left_peak, right_peak = left[left_top], right[right_top]
    left_weights = [math.exp(value - left_peak) for value in left]
    left_norm = math.fsum(left_weights)
    right_norm = math.fsum(math.exp(value - right_peak) for value in right)
    weighted_delta = math.fsum(weight * ((base - left_peak) - (test - right_peak))
                               for base, test, weight in zip(left, right, left_weights))
    return {"cosine": cosine, "argmax_matches": left_top == right_top,
            "kld_nats": max(0.0, weighted_delta / left_norm + math.log(right_norm / left_norm))}


def compare_ids(left, right):
    first, second = left.read_bytes(), right.read_bytes()
    first_ids, second_ids = array("i"), array("i")
    first_ids.frombytes(first)
    second_ids.frombytes(second)
    if not first_ids or not second_ids or min(first_ids) < 0 or min(second_ids) < 0:
        raise StopBattery(f"invalid generated token IDs: {left.name}, {right.name}")
    common = min(len(first_ids), len(second_ids))
    matches = sum(base == test for base, test in zip(first_ids, second_ids))
    result = {
        "reference_sha256": hashlib.sha256(first).hexdigest(), "integrated_sha256": hashlib.sha256(second).hexdigest(),
        "reference_ids": len(first_ids), "integrated_ids": len(second_ids),
        "greedy_ids_agree": matches, "greedy_ids_compared": common,
    }
    if first != second:
        result["first_difference"] = next((index for index, pair in enumerate(zip(first_ids, second_ids))
                                           if pair[0] != pair[1]), common)
    return result


def ppl_comparison(log):
    match = re.search(r"^PPL (\S+) \+/- \S+ \((\d+) tokens,", log, re.M)
    if not match:
        raise StopBattery("missing PPL result")
    ppl, tokens = float(match[1]), int(match[2])
    if not math.isfinite(ppl) or ppl < 1 or tokens != 765:
        raise StopBattery(f"invalid PPL {ppl} over {tokens} tokens")
    return ppl


def validation(args, directory, checks):
    source = args.validation_build / "integrated"
    prompt_source = args.long_prompt.read_text() if args.long_prompt else CORPUS.read_text()
    variants = ("reference", "integrated")
    fixed = {"TERNSHIFT_BATTERY_SLABS": "1500", "TERNSHIFT_BATTERY_FIXED_LENGTH": "1"}

    def record(label, evidence):
        if args.execute:
            checks[label] = evidence
            (directory / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")

    for model_name, model in (("qwen4", args.qwen), ("lfm3", args.lfm)):
        for accuracy in (("exact", "fast") if model_name == "qwen4" else ("exact",)):
            label = f"quality-{model_name}-{accuracy}"
            capture = directory / label
            rates = {}
            for variant, option in zip(variants, ("WRITE", "REFERENCE")):
                build = args.validation_build / variant
                case = Case(f"{label}-{variant}", model, [
                    str(build / "build/ternshift"), "perplexity", str(model), "--device", "vk",
                    "--profile", "performance", "--accuracy", accuracy, "--threads", "8",
                    "--file", str(CORPUS), "--ctx", "512", "--chunks", "3",
                ], "ppl", env={f"TERNSHIFT_BATTERY_PPL_{option}": str(capture),
                               "TERNSHIFT_SHADER_DIR": str(build / "build/shaders")}, cwd=build)
                yield case
                if args.execute:
                    rates[variant] = ppl_comparison(case_logs(directory, case))
            if args.execute:
                rows = re.findall(r"^battery quality chunk (\d+) kld_sum (\S+) top1 (\d+)/(\d+)$",
                                  case_logs(directory, case), re.M)
                counts = sum(int(row[3]) for row in rows)
                kld = math.fsum(float(row[1]) for row in rows) / counts if counts else math.nan
                if [row[0] for row in rows] != ["0", "1", "2"] or counts != 765 or not math.isfinite(kld) or kld < -1e-8:
                    raise StopBattery(f"{label}: invalid teacher-forced quality data")
                ratio = rates["integrated"] / rates["reference"]
                record(label, {"ppl": rates, "ppl_change_percent": 100 * (ratio - 1),
                               "kld_nats_per_token": max(0.0, kld), "top1_agree": sum(int(row[2]) for row in rows),
                               "tokens": counts, "passed": ratio <= 1.05})
                if ratio > 1.05:
                    raise StopBattery(f"{label}: PPL increased {100 * (ratio - 1):.2f}%")

    synthetic = ("hybrid_batch_matches_sequential", "hybrid_gdn_decode_parity", "hybrid_gpu_router_parity")
    for kv, f32 in (("f16", "false"), ("fp32", "true")):
        yield focused_case(args, f"w17p-w18b-qsa-parity-{kv}", "src/model",
                           (*synthetic, "hybrid_batch_qsa_interleaved_and_idx_copy"),
                           flags=(f"-define:QWEN4_VK_F32_KV={f32}",))
    yield focused_case(args, "w18g-w18t-shader-parity", "src/vk", (
        "qwen4_hc_inject_norm_matches_separate_dispatches_bitwise", "qwen4_qsa_batch_long_pool_rank_matches_cpu",
    ))
    verifier_case = focused_case(args, "w17p-real-model-prefill-verify", "src/model", ("prefill_verify_profiles_full",),
                                 {"TERNSHIFT_TEST_QWEN4_BATCH_FULL": "1"})
    yield verifier_case
    if args.execute:
        rows = re.findall(
            r"^\[qwen4-spec\] (.*?) teacher-forced M=(\d+): PPL (\S+) -> (\S+) \([^)]*\),"
            r" KL\(plain \|\| verify\) (\S+) nats/token, top-1 (\d+)/(\d+)$",
            case_logs(directory, verifier_case), re.M,
        )
        quality = []
        for label, width, plain, verified, kld, matching, count in rows:
            plain, verified, kld = map(float, (plain, verified, kld))
            if not all(map(math.isfinite, (plain, verified, kld))) or min(plain, verified) < 1:
                raise StopBattery(f"{label}: invalid speculative quality metrics")
            quality.append({"case": label, "window": int(width), "plain_ppl": plain, "verify_ppl": verified,
                            "kld_nats_per_token": kld, "top1_agree": int(matching), "tokens": int(count),
                            "ppl_change_percent": 100 * (verified / plain - 1)})
        record(verifier_case.name, {"quality": quality})
        if any(row["ppl_change_percent"] > 5.0 for row in quality):
            raise StopBattery("speculative verification increased teacher-forced PPL by more than 5%")
    for context in (1024, 8192):
        case = focused_case(args, f"w18m-spec-matrix-{context}", "src/model", ("test_qwen4_spec_decode_matrix",),
                            {"TERNSHIFT_TEST_QWEN4_SPEC_FULL": "1", "TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT": str(context)})
        yield case
        if args.execute:
            text = case_logs(directory, case)
            rows = re.findall(r"^\[qwen4-spec\] (?:code|prose|chat) \d+ .+$", text, re.M)
            record(case.name, {"complete": len(rows) == 33, "rows": rows})
    chat_ids = []
    for mode in ("plain", "mtp"):
        prefix = directory / f"w18m-chat-{mode}"
        case = ab_case(args, "integrated", prefix.name, [
            "run", *QWEN_PERFORMANCE, "--chat", "--temp", "0", "--ctx", "512", "--max-tokens", "33",
            "--prompt", HEAT_PROMPTS["go"], "--metrics", *(["--mtp"] if mode == "mtp" else []),
        ], {"TERNSHIFT_BATTERY_IDS": str(prefix), "TERNSHIFT_BATTERY_SLABS": "1500"})
        yield case
        chat_ids.append(prefix.with_suffix(".ids"))
    if args.execute:
        record("w18m-chatml-greedy", compare_ids(*chat_ids))

    prompt512 = (exact_prompt(source / "build/ternshift", args.qwen, prompt_source, 512)
                 if args.execute else "<512-token prompt>")
    roofline_ids = []
    for variant in variants:
        prefix = directory / f"w18g-greedy-{variant}"
        case = ab_case(args, variant, "w18g-greedy", [
            "run", *QWEN_PERFORMANCE, "--ctx", "768", "--temp", "0", "--max-tokens", "129", "--prompt", prompt512,
        ], {**fixed, "TERNSHIFT_BATTERY_IDS": str(prefix)})
        yield case
        roofline_ids.append(prefix.with_suffix(".ids"))
    if args.execute:
        record("w18g-greedy", compare_ids(*roofline_ids))

    for length in (1920, 10860, 32000):
        prompt = (exact_prompt(source / "build/ternshift", args.qwen, prompt_source, length)
                  if args.execute else f"<{length}-token prompt>")
        prefixes = []
        captures = {}
        label = f"w18t-ctx{length}"
        for variant in variants:
            prefix = directory / f"{label}-{variant}"
            prefixes.append(prefix)
            env = {**fixed, "TERNSHIFT_BATTERY_IDS": str(prefix)}
            command = ["run", *QWEN_PERFORMANCE, "--ctx", str(length + 105), "--max-tokens", "105",
                       "--temp", "0", "--prompt", prompt]
            yield ab_case(args, variant, label, command, env)
        if args.execute:
            record(f"{label}-greedy", compare_ids(*(prefix.with_suffix(".ids") for prefix in prefixes)))
        for variant, prefix in zip(variants, prefixes):
            case = metrics_case(args, directory, variant, f"{label}-profile", [*command, "--profile-vk"],
                                {**fixed, "TERNSHIFT_BATTERY_LOGITS": str(prefix)})
            yield case
            if args.execute:
                captures[variant] = profile_summary(case_metrics(directory, case))
        if args.execute:
            for suffix in ("-prefill.bin", "-first.bin"):
                stats = logits_parity(*(Path(f"{prefix}{suffix}") for prefix in prefixes))
                record(f"{label}{suffix}", stats)
            record(f"{label}-profile", captures)

    for profile in ("balanced", "performance"):
        for variant in variants:
            case = metrics_case(args, directory, variant, f"w17p-w18b-{profile}", [
                "bench", "--device", "vk", "--profile", profile, "--accuracy", "exact", "--threads", "8",
                "--pp", "512", "--tg", "128", "--reps", "3", "--profile-vk",
            ], {"TERNSHIFT_BATTERY_SLABS": "1500"})
            yield case
            if args.execute:
                data = case_metrics(directory, case)
                stats = profile_summary(data)
                waits = [int(value) / 1e6 for value in re.findall(
                    r"^battery staging fence (\d+) ns$", case_logs(directory, case), re.M,
                )]
                stats["staging_ring_fence"] = {
                    "count": len(waits), "max_ms": max(waits, default=None),
                    "p99_ms": sorted(waits)[math.ceil(len(waits) * 0.99) - 1] if waits else None,
                    "over_8ms": sum(wait > 8 for wait in waits),
                }
                stats["warm_pp_tok_s"] = statistics.mean(data["benchmark_repetitions"]["prefill_tok_s"])
                stats["warm_tg_tok_s"] = statistics.mean(data["benchmark_repetitions"]["decode_tok_s"])
                if variant == "integrated" and profile == "balanced":
                    stats["passed"] = stats["warm_pp_tok_s"] >= 130 and all(
                        stats[phase]["submission_max_ms"] is not None
                        and stats[phase]["submission_max_ms"] < 8
                        and stats[phase]["over_8ms"] == 0 and stats[phase]["missing_submission_timings"] == 0
                        for phase in ("prefill", "decode")
                    )
                record(case.name, stats)

    for variant in variants:
        case = metrics_case(args, directory, variant, "w18g-profile", [
            "run", *QWEN_PERFORMANCE, "--ctx", "768", "--temp", "0", "--max-tokens", "129",
            "--prompt", prompt512, "--profile-vk",
        ], fixed)
        yield case
        if args.execute:
            record(case.name, profile_summary(case_metrics(directory, case)))

    seeds = {variant: directory / f"heat-seed-{variant}" for variant in variants}
    for variant, seed in seeds.items():
        env = {**fixed, "XDG_CACHE_HOME": str(seed), "TERNSHIFT_NO_DISK_CACHE": None}
        for training in ("train-math", "train-science"):
            yield ab_case(args, variant, f"w17h-{training}", [
                "run", *QWEN_PERFORMANCE, "--chat", "--ctx", "512", "--temp", "0", "--max-tokens", "129",
                "--prompt", HEAT_PROMPTS[training],
            ], env, "warm")
        if args.execute and not list(seed.rglob("*.tsprof")):
            raise StopBattery(f"no training residency profile in {seed}")
    for holdout in ("go", "prose"):
        for cache in ("cold", "warm"):
            runs = {}
            for variant in variants if holdout == "go" else variants[::-1]:
                label = f"w17h-{holdout}-{cache}"
                heat = directory / f"{label}-{variant}-cache"
                if args.execute and cache == "warm":
                    shutil.copytree(seeds[variant], heat)
                case = metrics_case(args, directory, variant, label, [
                    "run", *QWEN_PERFORMANCE, "--chat", "--ctx", "512", "--temp", "0", "--max-tokens", "193",
                    "--prompt", HEAT_PROMPTS[holdout],
                ], {**fixed, "XDG_CACHE_HOME": str(heat), "TERNSHIFT_NO_DISK_CACHE": None}, "warm")
                yield case
                if args.execute:
                    runs[variant] = json.loads((directory / f"{case.name}.json").read_text())
            if args.execute:
                before, after = runs["reference"], runs["integrated"]
                matched = before["expert_slabs"] == after["expert_slabs"] == 1500
                ratios = {key: after[key] / before[key] if before.get(key, 0) > 0 and key in after else None
                          for key in ("pp_ts", "tg_ts")}
                evidence = {"matched_1500_slabs": matched, "ratio": ratios, "runs": runs}
                if cache == "warm":
                    evidence["passed"] = matched and None not in ratios.values() and (
                        0.97 <= ratios["pp_ts"] <= 1.03 and ratios["tg_ts"] >= 1
                    )
                record(label, evidence)


def case_logs(directory, case):
    return read(directory / f"{case.name}.out") + "\n" + read(directory / f"{case.name}.err")


def battery(args, directory):
    tern = str(args.ternshift)
    llama = args.llama
    tcommon = ["--device", "vk", "--profile", "performance", "--threads", "8"]
    corpus = str(CORPUS)
    unavailable = {"strata-lfm3": "LFM3 has no documented Strata engine path",
                   "strata-ppl": "no equivalent Strata PPL frontend in this battery"}
    if not args.strata:
        unavailable["strata-qwen4"] = "set STRATA_COMMAND after preparing the gfx803 Qwen4 pack and launcher"
    if args.execute:
        (directory / "unavailable.json").write_text(json.dumps(unavailable, indent=2) + "\n")
    strata_greedy = ["--spec", "2", "--suffix-draft", "0", "--temperature", "0", "--top-k", "1", "--top-p", "1"]
    for model_name, model in (("lfm3", args.lfm), ("qwen4", args.qwen)):
        model_path = str(model)
        modes = ("exact",) if model_name == "lfm3" else ("exact", "fast")
        offload = ["-ngl", "99"] + (["-ncmoe", "36"] if model_name == "qwen4" else [])
        lcommon = ["-m", model_path, "-t", "8", "-fa", "off", "-lm", "mmap", *offload]
        for prompt_length, generation in ([(512, 128)] if model_name == "lfm3" else [(128, 64), (512, 128)]):
            size = f"pp{prompt_length}-tg{generation}"
            context = str(math.ceil((prompt_length + generation + 1) / 256) * 256)
            prompt = (exact_prompt(tern, model, CORPUS.read_text(), prompt_length)
                      if args.execute else f"<{prompt_length}-token corpus prefix>")
            prompt_path = directory / f"{model_name}-{size}.prompt.txt"
            ids_path = directory / f"{model_name}-{size}.tokens.txt"
            if args.execute:
                count, _, ids = output(tern, "tokenize", model_path, prompt).partition(":")
                if int(count) != prompt_length:
                    raise StopBattery(f"{model_name} prompt tokenized to {count}, wanted {prompt_length}")
                llama_ids = json.loads(output(llama / "llama-tokenize", "-m", model_path,
                                              "--no-bos", "--ids", "--prompt", prompt))
                if llama_ids != list(map(int, ids.split())):
                    raise StopBattery(f"tokenizers disagree on {model_name} {size}")
                prompt_path.write_text(prompt)
                ids_path.write_text(ids.strip() + "\n")
            yield Case(f"llama-{model_name}-{size}-native", model, [
                str(llama / "llama-bench"), *lcommon, "-p", str(prompt_length), "-n", str(generation),
                "-b", "512", "-ub", "512", "-r", "3", "-o", "json",
            ], "llama-bench")
            for mode in modes:
                yield Case(f"tern-{model_name}-{mode}-{size}-native", model, [
                    tern, "bench", model_path, *tcommon, "--accuracy", mode, "--pp", str(prompt_length),
                    "--tg", str(generation), "--reps", "3", "--file", str(prompt_path),
                ], tokens=4 * (prompt_length + generation))
            for rep in range(1, 4):
                for mode in modes:
                    yield Case(f"tern-{model_name}-{mode}-{size}-paired-r{rep}", model, [
                        tern, "run", model_path, *tcommon, "--accuracy", mode, "--ctx", context,
                        "--prompt", prompt, "--max-tokens", str(generation + 1), "--temp", "0", "--repeat-penalty", "1",
                    ], "tern-paired", prompt_length + generation)
                yield Case(f"llama-{model_name}-{size}-paired-r{rep}", model, [
                    str(llama / "llama-completion"), *lcommon, "-fit", "off", "-c", context,
                    "-n", str(generation + 1), "-b", "512", "-ub", "512", "--no-conversation",
                    "--no-display-prompt", "--no-context-shift", "--no-escape", "--temp", "0",
                    "--repeat-penalty", "1", "--presence-penalty", "0", "--frequency-penalty", "0",
                    "--perf", "--prompt", prompt,
                ], "llama-paired", prompt_length + generation)
                if model_name == "qwen4" and args.strata:
                    yield Case(f"strata-{model_name}-{size}-paired-r{rep}", model, [
                        *args.strata, "--max-context", context, *strata_greedy,
                        "--prefill", str(min(128, prompt_length)), "--tokens-file", str(ids_path),
                        "--max-new", str(generation + 1), "--stats",
                    ], "strata", prompt_length + generation)
        prompt_file = FIXTURES / "prompts/c2.txt"
        logits_dir = directory / f"llama-{model_name}-logits"
        parity_ids = directory / f"{model_name}-parity.tokens.txt"
        text = prompt_file.read_text().rstrip("\n")
        if args.execute:
            logits_dir.mkdir(exist_ok=True)
            _, _, ids = output(tern, "tokenize", model_path, text).partition(":")
            parity_ids.write_text(ids.strip() + "\n")
        else:
            ids = "PROMPT_IDS_FROM_TOKENIZER"
        yield Case(f"llama-{model_name}-parity", model, [
            str(llama / "llama-debug"), *lcommon, "-fit", "off", "-c", "512", "-n", "1",
            "-f", str(prompt_file), "--save-logits", "--logits-output-dir", str(logits_dir),
        ], "parity")
        if model_name == "qwen4" and args.strata:
            yield Case("strata-qwen4-parity", model, [
                *args.strata, "--max-context", "512", *strata_greedy,
                "--prefill", "128", "--tokens-file", str(parity_ids), "--max-new", "1",
            ], "strata-parity")
        yield Case(f"llama-{model_name}-ppl", model, [
            str(llama / "llama-perplexity"), *lcommon, "-fit", "off", "-c", "512",
            "--chunks", "3", "-b", "512", "-ub", "512", "-f", corpus,
        ], "ppl")
        for mode in modes:
            yield Case(f"tern-{model_name}-{mode}-parity", model, [
                tern, "dump-logits", model_path, *tcommon, "--accuracy", mode,
                "--tokens", ",".join(ids.split()), "--out", str(directory / f"tern-{model_name}-{mode}.logits.bin"),
            ], "parity")
            yield Case(f"tern-{model_name}-{mode}-ppl", model, [
                tern, "perplexity", model_path, *tcommon, "--accuracy", mode,
                "--file", corpus, "--ctx", "512", "--chunks", "3",
            ], "ppl")
            yield Case(f"tern-{model_name}-{mode}-metrics", model, [
                tern, "bench", model_path, *tcommon, "--accuracy", mode,
                "--pp", "512", "--tg", "128", "--reps", "1",
                "--metrics-json", str(directory / f"tern-{model_name}-{mode}.metrics.json"),
            ], "metrics")
        if args.long_prompt:
            prompt = args.long_prompt.read_text()
            generation = 1200
            if model_name == "lfm3" and args.execute:
                count = int(output(tern, "tokenize", model_path, prompt).partition(":")[0])
                generation = 16000 - count
                if not 1000 <= generation <= 8000:
                    raise StopBattery(f"unexpected LFM3 long prompt count: {count}")
            for mode in modes:
                yield Case(f"tern-{model_name}-{mode}-long", model, [
                    tern, "run", model_path, *tcommon, "--accuracy", mode, "--temp", "0",
                    "--repeat-penalty", "1", "--prompt", prompt, "--max-tokens", str(generation + 1),
                    "--ctx", "16384" if model_name == "lfm3" else "12288", "--metrics-window", "1000",
                    "--metrics-json", str(directory / f"tern-{model_name}-{mode}-long.metrics.json"),
                ], "metrics")
    if args.qwen_spec_test:
        yield Case("tern-qwen4-mtp-parity", args.qwen, [str(args.qwen_spec_test)], "parity",
                   env={"TERNSHIFT_TEST_QWEN4_SPEC_FULL": "1", "TERNSHIFT_TEST_QWEN4_SPEC_CONTEXT": "1024"})


def report(directory):
    parity = {}
    for path in sorted(directory.glob("*.logits.bin")):
        try:
            parity[path.name] = score_logits(path)
        except (StopBattery, ValueError) as error:
            parity[path.name] = {"error": str(error)}
    for path in sorted(directory.glob("llama-*-logits/*.bin")):
        if not path.name.endswith("-tokens.bin"):
            try:
                parity[path.parent.name] = score_logits(path)
            except (StopBattery, ValueError) as error:
                parity[path.parent.name] = {"error": str(error)}
    rows = []
    for path in sorted(directory.glob("*.json")):
        if ".metrics." in path.name:
            continue
        row = json.loads(path.read_text())
        if "case" in row:
            rows.append(row)
            if row.get("kind") == "strata-parity" and "argmax" in row:
                parity[row["case"]] = {"argmax": row["argmax"]}
    for name, row in parity.items():
        model = "qwen4" if "qwen4" in name else "lfm3"
        reference = parity.get(f"llama-{model}-logits")
        if reference is not None and "argmax" in reference and "argmax" in row:
            row["matches_llama_argmax"] = row["argmax"] == reference["argmax"]
    (directory / "parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    groups = {}
    for row in rows:
        key = re.sub(r"-r\d+$", "", row["case"])
        groups.setdefault(key, []).append(row)
    columns = ("Case", "PP tokens", "TG tokens", "PP tok/s", "TG tok/s", "Decode hit %", "PPL", "Peak VRAM MiB", "Peak RSS MiB",
               "System RAM Δ MiB", "Mean GPU W", "Whole-run J/token", "Status")
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]

    def cell(samples, key, aggregate=statistics.mean):
        values = [sample[key] for sample in samples if sample.get(key) is not None]
        if not values:
            return "—"
        value = f"{aggregate(values):.2f}"
        if key in ("pp_ts", "tg_ts"):
            sd = statistics.stdev(values) if len(values) > 1 else samples[0].get(key.replace("_ts", "_sd"))
            return f"{value} ± {sd:.2f}" if sd is not None else value
        if key.endswith("_tokens"):
            return str(int(min(values))) if min(values) == max(values) else f"{min(values)}–{max(values)}"
        return value

    for key, group in groups.items():
        for group_row in group:
            for inventory in group_row.get("llama_bench_rows", []):
                pp, tg, average, spread = inventory
                phase = "pp" if pp else "tg"
                group_row.update({f"{phase}_ts": float(average), f"{phase}_sd": float(spread),
                                  f"{phase}_tokens": int(pp or tg)})
        values = [key, cell(group, "pp_tokens"), cell(group, "tg_tokens"), cell(group, "pp_ts"),
                  cell(group, "tg_ts"), cell(group, "decode_hit_pct"), cell(group, "ppl"),
                  cell(group, "peak_vram_mib", max), cell(group, "peak_rss_mib", max),
                  cell(group, "system_ram_increase_mib", max), cell(group, "mean_power_w"),
                  cell(group, "whole_run_joules_per_token"), "; ".join(
                      str(row.get("stop") or row.get("returncode", "incomplete")).replace("|", r"\|") for row in group
                  )]
        lines.append("| " + " | ".join(values) + " |")
    unavailable = directory / "unavailable.json"
    if unavailable.exists():
        for name, reason in json.loads(read(unavailable)).items():
            lines.append("| " + " | ".join([name] + ["—"] * (len(columns) - 2) + [reason]) + " |")
    lines += ["", "Ternshift bench and paired runs continue from the corpus prompt. Native llama-bench resets before decode.",
              "Strata includes the last prompt token in its decode timing.",
              "Whole-run energy includes model load, warmup where applicable, and desktop GPU draw.",
              "System RAM change includes model page cache and other processes. RSS is the process high-water mark."]
    if parity:
        lines += ["", "| Greedy fixture | Argmax | Margin | Matches llama.cpp |",
                  "|---|---:|---:|---|"]
        for name, row in parity.items():
            margin = f"{row['margin']:.6f}" if "margin" in row else "—"
            matched = row.get("matches_llama_argmax", row.get("error", "—"))
            lines.append(f"| {name} | {row.get('argmax', '—')} | {margin} | {matched} |")
    validation = directory / "validation.json"
    if validation.exists():
        gates = json.loads(read(validation))
        quality = {name: result for name, result in gates.items() if name.startswith("quality-")}
        if quality:
            lines += ["", "| Teacher-forced quality | Reference PPL | Candidate PPL | Change | KL nats/token | Top-1 |",
                      "|---|---:|---:|---:|---:|---:|"]
            for name, row in quality.items():
                lines.append(f"| {name} | {row['ppl']['reference']:.4f} | {row['ppl']['integrated']:.4f} | "
                             f"{row['ppl_change_percent']:+.2f}% | {row['kld_nats_per_token']:.6g} | "
                             f"{row['top1_agree']}/{row['tokens']} |")
        lines += ["", "| Integrated gate | Result |", "|---|---|"]
        for name, evidence in gates.items():
            if "passed" in evidence:
                lines.append(f"| {name} | {'PASS' if evidence['passed'] else 'FAIL'} |")
        lines += ["", "See `validation.json` for A/B measurements and branch-specific counters."]
    if stop := read(directory / "STOP"):
        lines += ["", f"Battery stopped: {stop.strip()}"]
    (directory / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--execute", action="store_true", help="requires orchestrator GO and an idle, stock-voltage GPU")
    parser.add_argument("--ternshift", type=Path)
    parser.add_argument("--llama", type=Path, default=HOME / "Projects/llama.cpp/build/bin")
    parser.add_argument("--lfm", type=Path, default=HOME / "Models/LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Q4_K_S.gguf")
    parser.add_argument("--qwen", type=Path, default=HOME / (
        "Models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
    ))
    parser.add_argument("--gpu", type=Path, default=Path("/sys/class/drm/card1/device"))
    parser.add_argument("--min-idle", type=float, default=85)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--long-prompt", type=Path, help="optional saved long prompt, ternshift only")
    parser.add_argument("--qwen-spec-test", type=Path, help="optional focused Odin MTP parity test executable")
    parser.add_argument("--validation-build", type=Path, default=ROOT / "build/gpu-battery-validation")
    parser.add_argument("--prepare-validation", action="store_true", help="build the two A/B trees using CPU only")
    parser.add_argument("--core-only", action="store_true", help="run the original three-engine baseline matrix only")
    args = parser.parse_args()
    args.strata = json.loads(os.environ.get("STRATA_COMMAND", "[]"))
    if not isinstance(args.strata, list) or not all(isinstance(item, str) for item in args.strata):
        parser.error("STRATA_COMMAND must be a JSON string array")
    args.validation_build = args.validation_build.resolve()
    integrated = args.validation_build / "integrated"
    if args.ternshift is None:
        args.ternshift = (ROOT if args.core_only else integrated) / "build/ternshift"
    if args.prepare_validation:
        prepare_validation(args.validation_build, dry_run=not args.execute)
        return 0
    if args.out is None:
        parser.error("--out is required for the battery")
    directory = args.out.resolve()
    checks = {}

    def cases():
        if not args.core_only:
            yield from validation(args, directory, checks)
        external = []
        for case in battery(args, directory):
            if case.name.startswith("tern-"):
                if not args.core_only:
                    case.cwd = integrated
                    case.env = {"TERNSHIFT_SHADER_DIR": str(integrated / "build/shaders"), **(case.env or {})}
                yield case
            else:
                external.append(case)
        yield from sorted(external, key=lambda case: not case.name.startswith("strata-"))
        if not args.core_only:
            for task in ("test", "test-asan"):
                yield Case(f"full-{task}", args.qwen, ["mise", "run", task], "gate", timeout=3600, cwd=integrated,
                           env={"VK_ICD_FILENAMES": None, "VK_DRIVER_FILES": None,
                                "TERNSHIFT_SHADER_DIR": str(integrated / "build/shaders")})

    if not args.execute:
        for case in cases():
            print(case.name, json.dumps(case.command), json.dumps(case.env or {}))
        return 0
    if not args.core_only:
        for variant, revision in (("reference", AB_BASE), ("integrated", AB_CANDIDATE)):
            source = args.validation_build / variant
            expected = output("git", "-C", ROOT, "rev-parse", revision)
            if read(source / "battery-revision") != expected or not (source / "build/ternshift").is_file():
                parser.error(f"prepare the {variant} A/B build for {expected} using --prepare-validation --execute")
    missing = [path for path in (args.ternshift, args.lfm, *shards(args.qwen), *[
        args.llama / name for name in ("llama-bench", "llama-completion", "llama-debug", "llama-perplexity", "llama-tokenize")
    ], *([args.qwen_spec_test] if args.qwen_spec_test else [])) if not path.is_file()]
    if len(shards(args.qwen)) < 2 and "-00001-of-" in args.qwen.name:
        parser.error("Qwen4 is missing its sibling shard")
    if missing:
        parser.error("missing inputs: " + ", ".join(map(str, missing)))
    if not output("journalctl", "-k", "-n", "1", "--no-pager"):
        parser.error("kernel log is unavailable")
    directory.mkdir(parents=True)
    (directory / "host.json").write_text(json.dumps({
        "revision": output("git", "-C", ROOT, "rev-parse", "HEAD" if args.core_only else AB_CANDIDATE),
        "llama_path": str(args.llama),
        "ternshift_profile": "performance", "ternshift_flags": "-o:speed -microarch:native -no-bounds-check",
        "overdrive_table": read(args.gpu / "pp_od_clk_voltage"),
        "power_profile": read(args.gpu / "power_dpm_force_performance_level"),
        "strata_prefix": args.strata, "kernel": os.uname().release,
    }, indent=2) + "\n")
    gpu = GPU(args.gpu, directory)
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        gpu.sample()
        for case in cases():
            result = case_run(case, directory, gpu, args)
            if case.kind == "focused" and re.search(r"skipp(?:ed|ing)|no tests (?:to run|found)", case_logs(directory, case), re.I):
                raise StopBattery(f"focused GPU test {case.name} skipped")
            summary(case, directory, result)
    except (StopBattery, OSError, subprocess.CalledProcessError, KeyboardInterrupt, KeyError, ValueError) as error:
        message = str(error) or "interrupted"
        (directory / "STOP").write_text(message + "\n")
        print(f"STOP: {message}", flush=True)
        return 1
    finally:
        gpu.close()
        report(directory)
    print(directory / "summary.md")
    failures = [name for name, evidence in checks.items() if evidence.get("passed") is False]
    if failures:
        print("Performance gates failed: " + ", ".join(failures), file=sys.stderr)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
