#!/usr/bin/env python3
"""Per-shader gfx803 (Polaris/Ellesmere) ISA stats via Radeon GPU Analyzer.

Compiles shaders/ (glslc, same variants as `mise run shaders`) if missing or
stale, runs RGA 2.5 offline (`-s vk-spv-offline -c Ellesmere`, which is
gfx803) on every .spv, and parses VGPR/SGPR/LDS/scratch/spills plus ISA
s_waitcnt/branch counts. No GPU is touched: RGA offline uses AMD's
amdllpc compiler, not a device.

Compare mode (default) checks tools/shader_isa_baseline.json and exits
nonzero on regression: any spills, occupancy (waves/SIMD) drop, VGPR +8,
or s_waitcnt vmcnt(0) up >25%. `--update` rewrites the baseline.
"""

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "tools" / "shader_isa_baseline.json"
BUILD_DIR = ROOT / "build" / "shaders"
HOT_PREFIXES = ("qwen4_gemv", "gemv_m", "qwen4_moe", "qwen4_qsa", "qwen4_gdn", "lfm3_")
ASIC = "Ellesmere"  # RGA name for gfx803 (RX 580 / Polaris 10)
MAX_WAVES_PER_SIMD = 10  # GCN (gfx803) per SIMD unit
VGPR_FILE = 256
SGPR_FILE = 104
LDS_PER_CU = 64 * 1024
SIMDS_PER_CU = 4
VGPR_REGRESSION = 8
WAITCNT0_UP_PCT = 25.0

RGA_INSTALL_HINT = """no usable RGA found. Install Radeon GPU Analyzer 2.5 (last with
Polaris/gfx803 offline support; newer RGA dropped gfx8xx) user-local:
  curl -sL https://github.com/GPUOpen-Tools/radeon_gpu_analyzer/releases/download/2.5/rga-linux-2.5.tgz | tar xz -C ~/.local/rga2.5 --strip-components=0
  ln -sf ~/.local/rga2.5/rga-2.5.0.80/rga ~/.local/bin/rga-gfx803
or set RGA=/path/to/rga. (Plain `rga` on PATH is often ripgrep-all, skipped.)"""


def find_rga():
    cands = []
    if os.environ.get("RGA"):
        cands.append(Path(os.environ["RGA"]))
    for name in ("rga-gfx803", "rga"):
        found = shutil.which(name)
        if found:
            cands.append(Path(found))
    cands.append(Path.home() / ".local" / "bin" / "rga-gfx803")
    cands += sorted(Path(p) for p in glob.glob(str(Path.home() / ".local" / "rga*" / "rga-*" / "rga")))
    seen = set()
    for cand in cands:
        cand = str(cand)
        if cand in seen or not Path(cand).exists():
            continue
        seen.add(cand)
        try:
            out = subprocess.run([cand, "-s", "vk-spv-offline", "-l"], capture_output=True,
                                 text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        listing = out.stdout + out.stderr
        if ASIC in listing:
            return cand
    return None


def ensure_shaders(no_build=False):
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    def build_one(src: Path, out: Path, extra):
        if no_build and out.exists():
            return
        if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
            return
        cmd = ["glslc", "--target-env=vulkan1.2", "-O", *extra, str(src), "-o", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"glslc failed for {src.name}: {r.stderr.strip()[:300]}")

    jobs = []
    for src in sorted((ROOT / "shaders").glob("*.comp")):
        text = src.read_text(errors="replace")
        jobs.append((src, BUILD_DIR / (src.stem + ".spv"), []))
        if re.search(r"^#ifndef TERNSHIFT_PORTABLE", text, re.M):
            jobs.append((src, BUILD_DIR / (src.stem + "_portable.spv"), ["-DTERNSHIFT_PORTABLE"]))
            jobs.append((src, BUILD_DIR / (src.stem + "_subgroup.spv"),
                         ["-DTERNSHIFT_PORTABLE", "-DTERNSHIFT_NATIVE_SUBGROUP"]))
        if src.name == "qwen4_moe_route.comp":
            jobs.append((src, BUILD_DIR / "qwen4_moe_route_batch.spv", ["-DQWEN4_BATCH_ROUTER"]))
    errs = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in [ex.submit(build_one, *j) for j in jobs]:
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 - report all failures
                errs.append(str(e))
    if errs:
        for e in errs:
            print(f"error: {e}", file=sys.stderr)
        raise SystemExit(1)
    return sorted(BUILD_DIR.glob("*.spv"))


def local_size(spv: Path):
    """(x, y, z) from OpExecutionMode LocalSize, parsed from the SPIR-V words."""
    try:
        words = Path(spv).read_bytes()[20:]
        vals = [int.from_bytes(words[i:i + 4], "little") for i in range(0, len(words) - 3, 4)]
    except OSError:
        return (0, 0, 0)
    off = 0
    while off < len(vals):
        first = vals[off]
        count, op = first >> 16, first & 0xFFFF
        if count == 0 or count > len(vals) - off:
            break
        if op == 16 and count == 6 and vals[off + 2] == 17:  # OpExecutionMode, LocalSize=17
            return (vals[off + 3], vals[off + 4], vals[off + 5])
        off += count
    return (0, 0, 0)


def ceil_to(v, g):
    return max(g, -(-v // g) * g) if v > 0 else 0


def spirv_words(spv: Path):
    try:
        data = Path(spv).read_bytes()
    except OSError:
        return []
    return [int.from_bytes(data[i:i + 4], "little") for i in range(20, len(data) - 3, 4)]


def shared_bytes(spv: Path):
    """Bytes of Workgroup-storage variables, from SPIR-V types.

    RGA 2.5 reports USED_LDS_BYTES=0 for Vulkan SPIR-V, so compute this
    from OpTypeArray / scalar / vector element sizes instead.
    """
    vals = spirv_words(spv)
    consts, type_size, type_elem, array_len = {}, {}, {}, {}
    workgroup_vars = []  # pointern types used by OpVariable Workgroup
    OP_CONSTANT, OP_TYPE_INT, OP_TYPE_FLOAT = 43, 21, 22
    OP_TYPE_VECTOR, OP_TYPE_ARRAY, OP_TYPE_STRUCT = 23, 28, 30
    OP_TYPE_POINTER, OP_VARIABLE = 32, 59
    WORKGROUP_STORAGE = 4
    off = 0
    while off < len(vals):
        first = vals[off]
        count, op = first >> 16, first & 0xFFFF
        if count == 0 or count > len(vals) - off:
            break
        w = vals[off:off + count]
        if op == OP_CONSTANT and len(w) >= 4:
            consts[w[2]] = w[3] if len(w) == 4 else (w[3] | (w[4] << 32) if len(w) > 4 else 0)
        elif op == OP_TYPE_INT and len(w) >= 4:
            type_size[w[1]] = max(1, w[2] // 8)
        elif op == OP_TYPE_FLOAT and len(w) >= 3:
            type_size[w[1]] = max(1, w[2] // 8)
        elif op == OP_TYPE_VECTOR and len(w) >= 4 and w[2] in type_size:
            type_size[w[1]] = type_size[w[2]] * w[3]
        elif op == OP_TYPE_ARRAY and len(w) >= 4:
            type_elem[w[1]] = w[2]
            array_len[w[1]] = consts.get(w[3])
        elif op == OP_TYPE_STRUCT and len(w) >= 3:
            if all(m in type_size for m in w[2:]):
                type_size[w[1]] = sum(type_size[m] for m in w[2:])
            type_elem[w[1]] = w[2] if len(w) > 2 else None
        elif op == OP_TYPE_POINTER and len(w) >= 4:
            type_elem[w[1]] = w[3]  # pointee
        elif op == OP_VARIABLE and len(w) >= 4 and w[3] == WORKGROUP_STORAGE:
            workgroup_vars.append(w[1])  # pointer type id (result type)
        off += count

    def size_of(tid, depth=0):
        if depth > 8 or tid not in type_elem and tid not in type_size and tid not in array_len:
            return type_size.get(tid, 0)
        if tid in array_len and array_len[tid] is not None:
            return size_of(type_elem[tid], depth + 1) * array_len[tid]
        return type_size.get(tid, 0)

    total = 0
    for ptr in workgroup_vars:
        pointee = type_elem.get(ptr)
        if pointee is not None:
            total += size_of(pointee)
    return total


def waves_per_simd(vgpr, sgpr, lds_bytes):
    """Estimated resident waves/SIMD on gfx803 (lower bound).

    Limits: VGPR file (256, granularity 4), SGPR file (104, granularity 8),
    LDS per SIMD (64 KiB CU / 4 SIMDs), hard cap 10. The LDS term treats
    LDS as per-wave; workgroups with several waves share one LDS
    allocation, so LDS-bound entries are underestimated (clamped to >=1
    when the workgroup fits a CU at all). Use for regression direction,
    not absolute occupancy.
    """
    limits = [MAX_WAVES_PER_SIMD]
    if vgpr > 0:
        limits.append(VGPR_FILE // ceil_to(vgpr, 4))
    if sgpr > 0:
        limits.append(SGPR_FILE // ceil_to(sgpr, 8))
    if lds_bytes > 0:
        limits.append(max(1, (LDS_PER_CU // SIMDS_PER_CU) // lds_bytes) if lds_bytes <= LDS_PER_CU else 0)
    return max(0, min(limits))


def limiting_factor(vgpr, sgpr, lds_bytes):
    cands = [(MAX_WAVES_PER_SIMD, "cap")]
    if vgpr > 0:
        cands.append((VGPR_FILE // ceil_to(vgpr, 4), "vgpr"))
    if sgpr > 0:
        cands.append((SGPR_FILE // ceil_to(sgpr, 8), "sgpr"))
    if lds_bytes > 0:
        cands.append((max(1, (LDS_PER_CU // SIMDS_PER_CU) // lds_bytes), "lds"))
    return min(cands)[1]


LABEL_RE = re.compile(r"^\s*(label_[0-9A-Fa-f]+):")
INSTR_RE = re.compile(r"^\s+\S+.*//\s*[0-9A-Fa-f: ]+$")
BRANCH_RE = re.compile(r"\b(s_cbranch_\w+|s_branch)\s+(label_[0-9A-Fa-f]+)")
WAITCNT0_RE = re.compile(r"\bs_waitcnt\b[^/]*\bvmcnt\(0\)")
WAITCNT_RE = re.compile(r"\bs_waitcnt\b")


def parse_isa(path: Path):
    lines = path.read_text(errors="replace").splitlines()
    labels = {}
    instr = branches = wait_total = wait0 = spill_mem = 0
    wait0_idx = []
    loop_ranges = []
    for i, line in enumerate(lines):
        m = LABEL_RE.match(line)
        if m:
            labels[m.group(1)] = i
        if INSTR_RE.match(line):
            instr += 1
            if WAITCNT_RE.search(line):
                wait_total += 1
            if WAITCNT0_RE.search(line):
                wait0 += 1
                wait0_idx.append(i)
            if "scratch_" in line.split("//")[0]:
                spill_mem += 1
        b = BRANCH_RE.search(line)
        if b:
            branches += 1
            target = labels.get(b.group(2))
            if target is not None and target < i:  # backward branch => loop body
                loop_ranges.append((target, i))
    wait0_in_loop = sum(1 for i in wait0_idx if any(a <= i <= b for a, b in loop_ranges))
    return {
        "instructions": instr,
        "branches": branches,
        "s_waitcnt_total": wait_total,
        "s_waitcnt_vmcnt0": wait0,
        "s_waitcnt_vmcnt0_in_loop": wait0_in_loop,
        "scratch_mem_instructions": spill_mem,
    }


def to_int(v):
    try:
        return int(float(str(v).strip()))
    except (TypeError, ValueError):
        return 0


def analyze_one(args):
    rga, spv = args
    name = spv.stem
    wx, wy, wz = local_size(spv)
    shared = shared_bytes(spv)
    with tempfile.TemporaryDirectory(prefix="shader_isa_") as td:
        td = Path(td)
        isa_arg = td / "isa.txt"
        stats_arg = td / "stats.csv"
        r = subprocess.run([rga, "-s", "vk-spv-offline", "-c", ASIC,
                            "--isa", str(isa_arg), "-a", str(stats_arg),
                            "--comp", str(spv.resolve())],
                           capture_output=True, text=True, timeout=120)
        isa_files = sorted(td.glob("*_isa_comp.txt")) or ([isa_arg] if isa_arg.exists() else [])
        stats_files = sorted(td.glob("*_stats_comp.csv")) or ([stats_arg] if stats_arg.exists() else [])
        if r.returncode != 0 or not isa_files or not stats_files:
            tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
            return name, None, f"RGA failed ({r.returncode}): {' | '.join(tail)[:300]}"
        with open(stats_files[0], newline="") as f:
            rows = [row for row in csv.reader(f) if row]
        if len(rows) < 2:
            return name, None, "RGA stats csv empty"
        header, values = rows[0], rows[1]
        stats = dict(zip(header, values))
        vgpr = to_int(stats.get("USED_VGPRs"))
        sgpr = to_int(stats.get("USED_SGPRs"))
        lds = shared if shared else to_int(stats.get("USED_LDS_BYTES"))
        entry = {
            "vgpr": vgpr,
            "sgpr": sgpr,
            "lds_bytes": lds,
            "scratch_bytes": to_int(stats.get("SCRATCH_MEM")),
            "vgpr_spills": to_int(stats.get("VGPR_SPILLS")),
            "sgpr_spills": to_int(stats.get("SGPR_SPILLS")),
            "isa_size_bytes": to_int(stats.get("ISA_SIZE")),
            "workgroup": [wx, wy, wz],
            "workgroup_waves": -(-(wx * wy * wz) // 64) if wx else 0,
            "limiting": limiting_factor(vgpr, sgpr, lds),
            "waves_per_simd": waves_per_simd(vgpr, sgpr, lds),
            "max_waves_per_simd": MAX_WAVES_PER_SIMD,
            "occupancy_pct": round(100.0 * waves_per_simd(vgpr, sgpr, lds) / MAX_WAVES_PER_SIMD, 1),
            **parse_isa(isa_files[0]),
        }
        entry["spills"] = entry["vgpr_spills"] + entry["sgpr_spills"]
        return name, entry, None


def is_hot(name):
    return any(name.startswith(p) for p in HOT_PREFIXES)


def print_table(results):
    def key(item):
        name, e = item
        return (0 if is_hot(name) else 1, -e["spills"], e["waves_per_simd"],
                -e["s_waitcnt_vmcnt0_in_loop"], name)

    print(f"{'shader':<46} {'hot':<3} {'vgpr':>4} {'sgpr':>4} {'lds':>6} {'scr':>5} "
          f"{'spill':>5} {'waves':>5} {'instr':>5} {'wait0':>5} {'loop0':>5} {'br':>3}")
    for name, e in sorted(results.items(), key=key):
        print(f"{name:<46} {'*' if is_hot(name) else '':<3} {e['vgpr']:>4} {e['sgpr']:>4} "
              f"{e['lds_bytes']:>6} {e['scratch_bytes']:>5} {e['spills']:>5} "
              f"{e['waves_per_simd']:>5} {e['instructions']:>5} {e['s_waitcnt_vmcnt0']:>5} "
              f"{e['s_waitcnt_vmcnt0_in_loop']:>5} {e['branches']:>3}")


def compare(results, baseline):
    regressions, warnings = [], []
    base_shaders = baseline.get("shaders", {})
    for name in sorted(results):
        cur, base = results[name], base_shaders.get(name)
        flags = []
        if cur["spills"] > 0 or cur["scratch_bytes"] > 0:
            flags.append(f"spills={cur['spills']} scratch={cur['scratch_bytes']}B")
        if base is None:
            warnings.append(f"{name}: not in baseline (new shader)")
            if flags:
                regressions.append(f"{name}: {'; '.join(flags)}")
            continue
        if cur["waves_per_simd"] < base.get("waves_per_simd", 0):
            flags.append(f"occupancy waves/SIMD {base.get('waves_per_simd')}->{cur['waves_per_simd']}")
        if cur["vgpr"] - base.get("vgpr", 0) >= VGPR_REGRESSION:
            flags.append(f"VGPR {base.get('vgpr')}->{cur['vgpr']} (+{cur['vgpr'] - base['vgpr']})")
        b0, c0 = base.get("s_waitcnt_vmcnt0", 0), cur["s_waitcnt_vmcnt0"]
        if c0 > b0 and (b0 == 0 or c0 > b0 * (1 + WAITCNT0_UP_PCT / 100.0)):
            flags.append(f"s_waitcnt vmcnt(0) {b0}->{c0}")
        if flags:
            regressions.append(f"{name}: {'; '.join(flags)}")
    for name in sorted(set(base_shaders) - set(results)):
        warnings.append(f"{name}: in baseline but not built (removed?)")
    return regressions, warnings


def worst_five(results):
    def rank(item):
        name, e = item
        return (-e["spills"], e["waves_per_simd"], -e["s_waitcnt_vmcnt0_in_loop"],
                -e["s_waitcnt_vmcnt0"], name)

    return sorted(results.items(), key=rank)[:5]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--update", action="store_true", help="rewrite tools/shader_isa_baseline.json")
    ap.add_argument("--no-build", action="store_true", help="use existing build/shaders/*.spv as-is")
    ap.add_argument("--shader", help="only analyze shaders whose name contains this substring")
    ap.add_argument("--json", help="also write full current stats JSON to this path")
    args = ap.parse_args(argv)

    rga = find_rga()
    if not rga:
        print(f"error: {RGA_INSTALL_HINT}", file=sys.stderr)
        return 2
    spvs = ensure_shaders(no_build=args.no_build)
    if args.shader:
        spvs = [s for s in spvs if args.shader in s.stem]
    if not spvs:
        print("error: no .spv shaders found", file=sys.stderr)
        return 2
    print(f"tool: {rga} (offline, asic={ASIC} = gfx803); {len(spvs)} shaders")

    results, errors = {}, []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for name, entry, err in ex.map(analyze_one, [(rga, s) for s in spvs]):
            if err:
                errors.append(f"{name}: {err}")
            else:
                results[name] = entry
    print_table(results)
    for e in errors:
        print(f"FAIL {e}", file=sys.stderr)

    print("\nworst 5 (spills, low waves/SIMD, vmcnt(0) in loops):")
    for i, (name, e) in enumerate(worst_five(results), 1):
        print(f"  {i}. {name}: waves={e['waves_per_simd']} vgpr={e['vgpr']} "
              f"spills={e['spills']} wait0={e['s_waitcnt_vmcnt0']} loop0={e['s_waitcnt_vmcnt0_in_loop']}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"tool": "rga-2.5 vk-spv-offline Ellesmere(gfx803)", "shaders": results},
            indent=1, sort_keys=True) + "\n")

    if args.update:
        payload = {
            "tool": "rga-2.5 vk-spv-offline Ellesmere(gfx803)",
            "asic": "gfx803",
            "note": "waves_per_simd is an estimate; see docs/shader_isa.md",
            "shaders": results,
        }
        BASELINE.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
        print(f"\nbaseline rewritten: {BASELINE} ({len(results)} shaders)")
        if errors:
            print(f"{len(errors)} shader(s) failed; baseline omits them", file=sys.stderr)
            return 1
        return 0

    if not BASELINE.exists():
        print(f"error: no baseline at {BASELINE}; run with --update first", file=sys.stderr)
        return 2
    baseline = json.loads(BASELINE.read_text())
    regressions, warnings = compare(results, baseline)
    for w in warnings:
        print(f"warn: {w}")
    if errors:
        regressions += errors
    if regressions:
        print(f"\nREGRESSIONS ({len(regressions)}):")
        for r in regressions:
            print(f"  {r}")
        print("fix the shader, or if intentional: python3 tools/shader_isa.py --update")
        return 1
    print(f"\nOK: no regressions vs baseline ({len(results)} shaders, {len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
