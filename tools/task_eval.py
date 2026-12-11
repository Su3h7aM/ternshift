"""Run fixed task evaluations against ternshift's batched inference CLI."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from math import comb, isfinite
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter
import unicodedata
from urllib.request import urlopen

if __package__:
    from .llama_task_eval import run_llama_batch
else:
    from llama_task_eval import run_llama_batch


ROOT = Path(__file__).resolve().parent.parent
SELECTION = ROOT / "testdata/eval_selection.json"
HF = "https://huggingface.co/datasets/maritaca-ai"
SOURCES = {
    "enem": ("b2a7257356b0f56b740d57f23f8a575542ff6c0c", {
        "2022.jsonl": "ed53b9262a8a77e422d73d9fdc84500ab9c6aa8491fbed23e78900854c882e44",
        "2023.jsonl": "69a585bac0c671dffc3b2052d4b1a583942dd991bb53d4fb5835aaaece8100d1",
        "2024.jsonl": "1c546297ebfffac0780a98b92bd9aeba01b84f3c15ad93d666fe90dc560dbfb3",
    }),
    "poscomp": ("9bdc9e19274f6f8dc80df7e0d58c2108be130f7f", {
        "data/train-00000-of-00001.parquet": "0b60b0920dc81985d4394e9216596d10f7d17db938a0795ca0a2376c1cb3f751",
    }),
}
LETTERS = "ABCDE"
SUITE_VERSION = 1
SANDBOX_TIMEOUT = 3
SANDBOX_OUTPUT_LIMIT = 4096


@dataclass(frozen=True)
class Item:
    id: str
    task: str
    question: str
    expected: object
    max_tokens: int = 0

    def request(self):
        prompt = f"<|im_start|>user\n{self.question}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        if self.max_tokens:
            return {"id": self.id, "prompt": prompt, "max_tokens": self.max_tokens}
        return {"id": self.id, "prompt": prompt + "\nResposta:", "choices": [" " + label for label in LETTERS]}


def dataset_files(cache, dataset, offline):
    revision, files = SOURCES[dataset]
    for remote_path, expected_sha in files.items():
        path = cache / dataset / revision / Path(remote_path).name
        if not path.exists():
            if offline:
                raise ValueError(f"Missing cached dataset file {path}")
            url = f"{HF}/{dataset}/resolve/{revision}/{remote_path}"
            with urlopen(url, timeout=30) as response:
                payload = response.read(4 * 1024 * 1024 + 1)
            if hashlib.sha256(payload).hexdigest() != expected_sha:
                raise ValueError(f"Unexpected content hash for {url}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temporary:
                download = Path(temporary) / path.name
                download.write_bytes(payload)
                download.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f"Unexpected content hash for {path}")
        yield path


def enem_text(row):
    descriptions = iter(row["description"])
    texts = [row["question"], *row["alternatives"]]
    if sum(text.count("[[placeholder]]") for text in texts) != len(row["description"]):
        return None
    return [re.sub(r"\[\[placeholder\]\]", lambda _: next(descriptions), text) for text in texts]


def choice_item(dataset, item_id, texts, expected):
    if len(texts) != 6 or not all(text.strip() for text in texts) or expected not in list(LETTERS):
        raise ValueError(f"Invalid selected item {item_id}")
    if any(re.search(r"<\||</?think>", text) for text in texts):
        raise ValueError(f"Unexpected chat delimiter in {item_id}")
    question, *choices = texts
    options = "\n".join(f"{label}) {choice.strip()}" for label, choice in zip(LETTERS, choices))
    return Item(item_id, dataset, f"Responda somente com a letra da alternativa correta.\n\n{question.strip()}\n\n{options}",
                expected)


def multiple_choice_items(cache, offline, quick):
    selection = json.loads(SELECTION.read_text())
    enem = {}
    for path in dataset_files(cache, "enem", offline):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            enem[f"enem/{row['exam']}/{row['id']}"] = row
    poscomp_path, = dataset_files(cache, "poscomp", offline)
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise ValueError("Install PyArrow for POSCOMP or set TERNSHIFT_EVAL_PYTHON to a Python with PyArrow") from error
    columns = ["id", "question", "alternatives", "answer"]
    poscomp = {row["id"]: row for row in parquet.read_table(poscomp_path, columns=columns).to_pylist()}

    for group in selection["enem"].values():
        for item_id in (group[:1] if quick else group):
            row = enem[item_id]
            texts = enem_text(row)
            if texts is None:
                raise ValueError(f"Cannot render image descriptions for {item_id}")
            yield choice_item("enem", item_id, texts, row["label"])
    for group in selection["poscomp"].values():
        for item_id in (group[:1] if quick else group):
            row = poscomp[item_id]
            choices = [text.removeprefix(f"{label}) ") for label, text in zip(LETTERS, row["alternatives"], strict=True)]
            yield choice_item("poscomp", f"poscomp/{item_id}", [row["question"], *choices], row["answer"])


def needle_item(size, rows):
    def letters(number):
        return " ".join(chr(ord("a") + (number // 26**position) % 26) for position in (2, 1, 0))

    records = [(letters(index * 271 + 132), letters(index * 463 + 183)) for index in range(rows)]
    key, answer = records[rows * 3 // 8]
    entries = "\n".join(f"record {record_key}: code {code}" for record_key, code in records)
    question = (f'Read the catalog below and look up the code for record "{key}".\n\n{entries}\n\n'
                f'What is the code for record "{key}"? Return only the three code letters separated by spaces.')
    return Item(f"needle/{size}", f"needle-{size}", question, [answer], 20)


def generation_items(quick):
    yield Item("arithmetic/1", "arithmetic", "Calcule 47 × 19 − 38. Responda apenas com o número.", ["855"], 12)
    yield Item("factual/pt", "factual", "Qual é a capital da Austrália? Responda apenas com o nome da cidade.",
               ["Camberra", "Canberra"], 12)
    if not quick:
        yield Item("arithmetic/2", "arithmetic", "What is (144 − 36) ÷ 9 + 17 × 3? Answer with only the number.",
                   ["63"], 12)
        yield Item("factual/en", "factual", "Which chemical element has the symbol W? Answer with its name only.",
                   ["tungsten", "wolfram"], 12)
    yield Item("tool-call/1", "tool-call",
               'Return only a JSON object with keys "name" and "arguments". Call the tool "lookup_weather" '
               'for the city "Recife" in "celsius". The arguments object has keys "city" and "unit".',
               {"name": "lookup_weather", "arguments": {"city": "Recife", "unit": "celsius"}}, 48)
    yield Item("python/1", "python",
               "Write only Python code for stable_unique(items). Given a list of integers, return a list of the "
               "distinct integers in order of first appearance. Do not print anything.", None, 96)
    if not quick:
        yield needle_item("8k", 813)


SANDBOX_WORKER = """
import json
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
resource.setrlimit(resource.RLIMIT_AS, (128 << 20, 128 << 20))
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
source, cases = json.load(sys.stdin)
namespace = {}
exec(compile(source, '<candidate>', 'exec'), namespace)
function = namespace['stable_unique']
json.dump([function(case) for case in cases], sys.stdout)
"""
PYTHON_CASES = [[], [0], [3, 2, 3, 1, 2], [1, 1, 1], [-2, 1, -2, 0, 1, 0], [5, 4, 3, 2, 1]]
PYTHON_EXPECTED = [list(dict.fromkeys(case)) for case in PYTHON_CASES]


def sandbox_command():
    bwrap = shutil.which("bwrap")
    if not bwrap or not Path("/usr/bin/python3").is_file():
        raise ValueError("Python grading requires Linux bubblewrap and /usr/bin/python3")
    return [
        bwrap, "--unshare-all", "--unshare-user", "--disable-userns", "--cap-drop", "ALL", "--die-with-parent",
        "--clearenv", "--ro-bind", "/usr/bin/python3", "/usr/bin/python3",
        "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind-try", "/usr/lib64", "/usr/lib64",
        "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
        "--chdir", "/", "--remount-ro", "/", "/usr/bin/python3", "-I", "-B", "-S", "-c", SANDBOX_WORKER,
    ]


def grade_python(text, sandbox):
    fenced = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```", text.strip(), re.DOTALL)
    code = fenced[1] if fenced else text
    with TemporaryFile() as stdout:
        try:
            process = subprocess.run(sandbox, input=json.dumps([code, PYTHON_CASES]).encode(), stdout=stdout,
                                     stderr=subprocess.DEVNULL, timeout=SANDBOX_TIMEOUT, check=False)
            if process.returncode:
                return False
            stdout.seek(0)
            actual = json.loads(stdout.read(SANDBOX_OUTPUT_LIMIT))
            return json.dumps(actual) == json.dumps(PYTHON_EXPECTED)
        except (subprocess.TimeoutExpired, ValueError):
            return False


def json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


def normalized(text):
    return unicodedata.normalize("NFKC", text).strip().casefold().removesuffix(".")


def grade(item, response, sandbox):
    if not item.max_tokens:
        scores = response["logprobs"]
        if len(scores) != len(LETTERS) or not all(isfinite(score) for score in scores):
            raise ValueError(f"Invalid scores for {item.id}")
        prediction = max(zip(LETTERS, scores), key=lambda choice: choice[1])[0]
        return prediction, prediction == item.expected
    text = response["text"].strip()
    if item.task == "python":
        return text, grade_python(text, sandbox)
    if item.task == "tool-call":
        try:
            return text, json.loads(text, object_pairs_hook=json_object) == item.expected
        except ValueError:
            return text, False
    return text, normalized(text) in [normalized(answer) for answer in item.expected]


def run_batch(args, items, ctx):
    command = [args.binary, "infer-batch", str(args.model.resolve()), "--ctx", str(ctx), "--device", "vk",
               "--profile", "performance", "--accuracy", args.accuracy]
    if args.ngram:
        command.extend(["--ngram", str(args.ngram.resolve())])
    if args.threads:
        command.extend(["--threads", str(args.threads)])
    with TemporaryDirectory(prefix="ternshift-eval-") as directory:
        requests = Path(directory) / "requests.jsonl"
        requests.write_text("".join(json.dumps(item.request(), ensure_ascii=False) + "\n" for item in items),
                            encoding="utf-8")
        started = perf_counter()
        result = subprocess.run([*command, "--file", str(requests)], cwd=ROOT, stdout=subprocess.PIPE,
                                encoding="utf-8", check=True)
        elapsed = perf_counter() - started
    header, *responses = [json.loads(line) for line in result.stdout.split("\n") if line]
    if [row["id"] for row in responses] != [item.id for item in items]:
        raise ValueError("Engine returned a different item list")
    header["wall_seconds"] = elapsed
    return header, responses


def check_needle_size(item, response):
    if item.task.startswith("needle-"):
        target = int(item.task.removeprefix("needle-").removesuffix("k")) * 1024
        actual = response["prompt_tokens"]
        if not target * 0.98 <= actual <= target * 1.02:
            raise ValueError(f"{item.id} prompt tokenized to {actual} tokens, expected about {target}")


def fingerprint(item):
    case = json.dumps([item.request(), item.expected], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(case.encode()).hexdigest()


def match_reference(cases, reference):
    previous = {item["id"]: item for item in reference["items"]}
    if previous.keys() != cases.keys() or len(previous) != len(reference["items"]):
        raise ValueError("Reference must contain the same item IDs. Match --quick and --needle-32k.")
    for item_id, digest in cases.items():
        before = previous[item_id]
        if digest != before["case_sha256"] or type(before["correct"]) is not bool:
            raise ValueError(f"Invalid or mismatched reference item {item_id}")
    return previous


def paired_diff(items, previous):
    losses, gains = [], []
    for item in items:
        before = previous[item["id"]]
        if item["correct"] and not before["correct"]:
            gains.append(item["id"])
        if before["correct"] and not item["correct"]:
            losses.append(item["id"])
    count = len(losses) + len(gains)
    tail = sum(comb(count, flips) for flips in range(min(len(losses), len(gains)) + 1))
    pvalue = min(1.0, 2 * tail / 2**count)
    return {"right_to_wrong": losses, "wrong_to_right": gains,
            "delta": (len(gains) - len(losses)) / len(items), "mcnemar_p": pvalue}


def summarize(items):
    groups = defaultdict(list)
    for item in items:
        groups[item["task"]].append(item)
    groups["exams"] = groups["enem"] + groups["poscomp"]
    groups["total"] = items
    summary = {}
    for task, rows in groups.items():
        correct = sum(row["correct"] for row in rows)
        summary[task] = {"correct": correct, "items": len(rows), "accuracy": correct / len(rows),
                         "seconds": sum(row["seconds"] for row in rows)}
    return summary


def run(args):
    started = perf_counter()
    if args.engine == "llamacpp" and args.accuracy != "exact":
        raise ValueError("--accuracy fast is a ternshift-only option")
    if args.llama_cpu_moe < 0 or (args.llama_cpu_moe and args.engine == "ternshift"):
        raise ValueError("--llama-cpu-moe requires a nonnegative layer count and --engine llamacpp")
    if args.quick and args.needle_32k:
        raise ValueError("--needle-32k requires the full suite")
    if args.needle_32k:
        inspected = subprocess.run(
            [args.binary, "inspect", str(args.model.resolve()), *(["--ngram", str(args.ngram.resolve())] if args.ngram else [])],
            cwd=ROOT, encoding="utf-8", stdout=subprocess.PIPE, check=True,
        )
        if not re.search(r"^architecture:\s+qwen4(?:exp)?$", inspected.stdout, re.MULTILINE):
            raise ValueError("--needle-32k requires Qwen4")
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    if reference is not None and reference["suite_version"] != SUITE_VERSION:
        raise ValueError("Reference uses a different suite version")
    items = [*multiple_choice_items(args.data_dir, args.offline, args.quick), *generation_items(args.quick)]
    extra = [needle_item("32k", 3272)] if args.needle_32k else []
    cases = {item.id: fingerprint(item) for item in items + extra}
    if len(cases) != len(items) + len(extra):
        raise ValueError("Duplicate IDs in selected evaluation items")
    previous = match_reference(cases, reference) if reference is not None else None
    sandbox = sandbox_command()
    if not grade_python("def stable_unique(items):\n    return list(dict.fromkeys(items))", sandbox):
        raise ValueError("Bubblewrap sandbox probe failed")

    report = {"suite_version": SUITE_VERSION, "engine": args.engine,
              "source_revisions": {name: source[0] for name, source in SOURCES.items()},
              "model": str(args.model.resolve()),
              "ngram": str(args.ngram.resolve()) if args.ngram else None, "accuracy": args.accuracy,
              "quick": args.quick, "needle_32k": args.needle_32k, "batches": [], "items": []}
    batches = [(items, 2048 if args.quick else 9216)]
    if extra:
        batches.append((extra, 36864))
    engine_batch = run_llama_batch if args.engine == "llamacpp" else run_batch
    for batch, ctx in batches:
        header, responses = engine_batch(args, batch, ctx)
        report["batches"].append(header)
        for item, response in zip(batch, responses, strict=True):
            check_needle_size(item, response)
            prediction, correct = grade(item, response, sandbox)
            report["items"].append({
                **response, "task": item.task, "prediction": prediction, "correct": correct,
                "case_sha256": cases[item.id],
            })
    report["summary"] = summarize(report["items"])
    if previous is not None:
        report["paired_diff"] = paired_diff(report["items"], previous)
        exams = [item for item in report["items"] if item["task"] in SOURCES]
        report["paired_diff"]["exams"] = paired_diff(exams, previous)
    report["wall_seconds"] = perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        output = Path(temporary) / args.output.name
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        output.replace(args.output)

    for name, score in report["summary"].items():
        print(f"{name:12} {score['correct']:3}/{score['items']:<3}  {score['accuracy']:6.1%}  {score['seconds']:7.2f}s")
    print(f"Wall time {report['wall_seconds']:.1f}s · {args.output}")
    if diff := report.get("paired_diff"):
        print(f"Paired {diff['delta']:+.1%} · {len(diff['right_to_wrong'])} right→wrong · "
              f"{len(diff['wrong_to_right'])} wrong→right · exact p={diff['mcnemar_p']:.3g} · item IDs in JSON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--engine", choices=["ternshift", "llamacpp"], default="ternshift")
    parser.add_argument("--llama-server", type=lambda path: str(Path(path).resolve()),
                        default=str(Path.home() / "Projects/llama.cpp/build/bin/llama-server"))
    parser.add_argument("--llama-cpu-moe", type=int, default=0, metavar="N",
                        help="keep experts from the first N layers on the CPU (36 for Qwen4)")
    parser.add_argument("--ngram", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--needle-32k", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "build/eval-result.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "build/eval-data")
    parser.add_argument("--binary", type=lambda path: str(Path(path).resolve()), default=str(ROOT / "build/ternshift"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--accuracy", choices=["exact", "fast"], default="exact")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"eval: {error}\n")


if __name__ == "__main__":
    main()
