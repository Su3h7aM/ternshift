#!/usr/bin/env python3
"""Run the locked Polaris GPU battery from the integrated ternshift tree.

Build with `mise run build-release && mise run shaders` before `--execute`.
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
import json
import math
import os
from pathlib import Path
import re
import selectors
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
    r"|VK_ERROR_DEVICE_LOST|GPU reset begin|Fence fallback timer expired",
    re.IGNORECASE,
)
WAIT_CHANNEL = re.compile(r"dma_fence|drm_syncobj.*wait|(?:amdgpu|kfd).*fence")
RATE_PATTERN = re.compile(r"pp(\d+) ([\d.]+).*?tg(\d+) ([\d.]+)")


class StopBattery(RuntimeError):
    pass


@dataclass
class Case:
    name: str
    model: Path
    command: list[str]
    kind: str = "bench"
    tokens: int = 0
    env: dict[str, str] | None = None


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


def cpu_idle():
    def counts():
        columns = Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
        values = [int(field) for field in columns]
        return sum(values), values[3]

    before, idle_before = counts()
    time.sleep(1)
    after, idle_after = counts()
    return 100 * (idle_after - idle_before) / (after - before)


def case_run(case, directory, gpu, args):
    prefix = directory / case.name
    pidfile = prefix.with_suffix(".pid")
    command = [part.replace("{pidfile}", str(pidfile)).replace("{out}", str(directory))
               for part in case.command]
    result = {"case": case.name, "kind": case.kind, "command": command}
    result["cache_before"] = cache_state(case.model, evict=True)
    result["cpu_idle_before_percent"] = cpu_idle()
    result["desktop"] = output("ps", "-eo", "comm,pcpu,rss", "--sort=-pcpu").splitlines()[:24]
    before = gpu.sample()
    result["system_before"] = before
    if result["cpu_idle_before_percent"] < args.min_idle or (before["gpu_busy_percent"] or 0) > 10:
        result["stop"] = (f"background load before {case.name}: CPU idle "
                          f"{result['cpu_idle_before_percent']:.1f}%, GPU busy {before['gpu_busy_percent']}%")
        prefix.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
        raise StopBattery(result["stop"])
    print(case.name, flush=True)
    with (
        prefix.with_suffix(".out").open("wb") as stdout,
        prefix.with_suffix(".err").open("wb") as stderr,
        prefix.with_suffix(".err").open("rb") as guard_log,
        prefix.with_suffix(".telemetry.jsonl").open("w", buffering=1) as trace,
    ):
        process = subprocess.Popen(
            command, stdout=stdout, stderr=stderr, cwd=ROOT, start_new_session=True,
            env=dict(os.environ, TERNSHIFT_NO_DISK_CACHE="1", TERNSHIFT_SHADER_DIR=str(ROOT / "build/shaders"))
            | (case.env or {}),
        )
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
                wait_started = check_fences(gpu_pid or process.pid, wait_started, sample["monotonic_s"])
                pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                if pid:
                    reaped = True
                    process.returncode = os.waitstatus_to_exitcode(status)
                    if gpu_pid is None:
                        peak_rss = max(peak_rss, usage.ru_maxrss / 1024)
                    result["returncode"] = process.returncode
                    break
                if sample["monotonic_s"] - before["monotonic_s"] > args.timeout:
                    raise StopBattery(f"{case.name} exceeded {args.timeout} seconds")
                time.sleep(0.1)
        except BaseException as error:
            if not reaped:
                kill_process(process, gpu_pid)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    result["kill_pending"] = True
            result["stop"] = str(error)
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
    if result["returncode"]:
        raise StopBattery(f"{case.name} exited {result['returncode']}; see {prefix}.err")
    return result


def summary(case, directory, result):
    prefix = directory / case.name
    text = read(prefix.with_suffix(".out")) + "\n" + read(prefix.with_suffix(".err"))
    rows = []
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
    strata_greedy = ["--spec", "0", "--suffix-draft", "0", "--temperature", "0", "--top-k", "1", "--top-p", "1"]
    for model_name, model in (("lfm3", args.lfm), ("qwen4", args.qwen)):
        model_path = str(model)
        modes = ("exact",) if model_name == "lfm3" else ("exact", "fast")
        offload = ["-ngl", "99"] + (["-ncmoe", "36"] if model_name == "qwen4" else [])
        lcommon = ["-m", model_path, "-t", "8", "-fa", "off", "-lm", "mmap", *offload]
        for prompt_length, generation in ([(512, 128)] if model_name == "lfm3" else [(128, 64), (512, 128)]):
            size = f"pp{prompt_length}-tg{generation}"
            context = str(math.ceil((prompt_length + generation + 1) / 256) * 256)
            prompt = "x" + " x" * (prompt_length - 1)
            ids_path = directory / f"{model_name}-{size}.tokens.txt"
            if args.execute:
                count, _, ids = output(tern, "tokenize", model_path, prompt).partition(":")
                if int(count) != prompt_length:
                    raise StopBattery(f"{model_name} prompt tokenized to {count}, wanted {prompt_length}")
                llama_ids = json.loads(output(llama / "llama-tokenize", "-m", model_path,
                                              "--no-bos", "--ids", "--prompt", prompt))
                if llama_ids != list(map(int, ids.split())):
                    raise StopBattery(f"tokenizers disagree on {model_name} {size}")
                ids_path.write_text(ids.strip() + "\n")
            yield Case(f"llama-{model_name}-{size}-native", model, [
                str(llama / "llama-bench"), *lcommon, "-p", str(prompt_length), "-n", str(generation),
                "-b", "512", "-ub", "512", "-r", "3", "-o", "json",
            ], "llama-bench")
            for mode in modes:
                yield Case(f"tern-{model_name}-{mode}-{size}-native", model, [
                    tern, "bench", model_path, *tcommon, "--accuracy", mode, "--pp", str(prompt_length),
                    "--tg", str(generation), "--reps", "3",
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
                        "--max-new", str(generation + 1),
                    ], "strata", prompt_length + generation)
        prompt_file = FIXTURES / "prompts/c2.txt"
        logits_dir = directory / f"llama-{model_name}-logits"
        parity_ids = directory / f"{model_name}-parity.tokens.txt"
        text = prompt_file.read_text().rstrip("\n")
        if args.execute:
            logits_dir.mkdir()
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
    columns = ("Case", "PP tokens", "TG tokens", "PP tok/s", "TG tok/s", "PPL", "Peak VRAM MiB", "Peak RSS MiB",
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
                  cell(group, "tg_ts"), cell(group, "ppl"),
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
    lines += ["", "Native benches reset before decode. Paired runs retain the prompt.",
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
    (directory / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="requires orchestrator GO and an idle, stock-voltage GPU")
    parser.add_argument("--ternshift", type=Path, default=ROOT / "build/ternshift")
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
    args = parser.parse_args()
    args.strata = json.loads(os.environ.get("STRATA_COMMAND", "[]"))
    if not isinstance(args.strata, list) or not all(isinstance(item, str) for item in args.strata):
        parser.error("STRATA_COMMAND must be a JSON string array")
    directory = args.out.resolve()
    if not args.execute:
        for case in battery(args, directory):
            print(case.name, json.dumps(case.command))
        return 0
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
        "revision": output("git", "-C", ROOT, "rev-parse", "HEAD"),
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
        for case in battery(args, directory):
            result = case_run(case, directory, gpu, args)
            summary(case, directory, result)
    except (StopBattery, OSError, subprocess.CalledProcessError, KeyboardInterrupt) as error:
        message = str(error) or "interrupted"
        (directory / "STOP").write_text(message + "\n")
        print(f"STOP: {message}", flush=True)
        return 1
    finally:
        gpu.close()
        report(directory)
    print(directory / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
