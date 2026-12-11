"""llama.cpp server adapter for the task evaluation runner."""

import json
from math import isfinite
import re
import socket
import subprocess
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


TOP_LOGPROBS = 256
MICROBATCH = 64
SEED = 1


def model_arguments(args, ctx):
    threads = str(args.threads or 8)
    command = [
        "-m", str(args.model.resolve()), "-c", str(ctx), "-t", threads, "-tb", threads,
        "-dev", "Vulkan0", "-ngl", "99", "-fit", "off", "-fa", "off",
        "-b", str(MICROBATCH), "-ub", str(MICROBATCH), "--no-warmup",
    ]
    if args.ngram:
        command.extend(["--ple", str(args.ngram.resolve())])
    if args.llama_cpu_moe:
        command.extend(["-ncmoe", str(args.llama_cpu_moe)])
    return command


def wait_ready(api, server):
    deadline = perf_counter() + 180
    while perf_counter() < deadline and server.poll() is None:
        try:
            if api("/health", timeout=1)["status"] == "ok":
                return
        except HTTPError as error:
            if error.code != 503:
                raise
        except (URLError, TimeoutError):
            pass
        sleep(0.2)
    raise ValueError(f"llama-server did not become ready (exit status {server.poll()})")


def tokenize(api, text):
    return api("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]


def choice_token_ids(api, prompt, prefix, choices):
    targets = []
    for choice in choices:
        joint = tokenize(api, prompt + choice)
        if len(joint) != len(prefix) + 1 or joint[:-1] != prefix or joint[-1] in targets:
            raise ValueError(f"llama-server choice {choice!r} must append one distinct token without changing the prefix")
        targets.append(joint[-1])
    return targets


def choice_logprobs(api, payload, targets, vocab):
    def fetch(limit):
        response = api("/completion", {**payload, "n_predict": 1, "n_probs": limit, "post_sampling_probs": False})
        if response["truncated"] or response["tokens_evaluated"] != len(payload["prompt"]):
            raise ValueError("llama-server changed the scoring prompt")
        row, = response["completion_probabilities"]
        return {entry["id"]: entry["logprob"] for entry in row["top_logprobs"]}

    limit = min(TOP_LOGPROBS, vocab)
    scores = fetch(limit)
    retry = limit < vocab and any(target not in scores for target in targets)
    if retry:
        scores = fetch(vocab)
    values = [scores.get(target) for target in targets]
    if not all(isinstance(value, (int, float)) and isfinite(value) for value in values):
        raise ValueError("llama-server did not return a finite pre-sampling log probability for each choice")
    return values, retry


def run_request(api, request, ctx, vocab):
    started = perf_counter()
    prompt = request["prompt"]
    prefix = tokenize(api, prompt)
    max_tokens = request.get("max_tokens", 1)
    if not prefix or len(prefix) + max_tokens > ctx:
        raise ValueError(f"{request['id']}: prompt and output need {len(prefix) + max_tokens} tokens, context holds {ctx}")
    payload = {
        "prompt": prefix, "cache_prompt": False, "temperature": 0, "samplers": ["temperature"],
        "seed": SEED, "stop": ["<|im_end|>"],
    }
    result = {"id": request["id"], "prompt_tokens": len(prefix), "generated_tokens": 0, "text": "", "logprobs": []}
    if "choices" in request:
        targets = choice_token_ids(api, prompt, prefix, request["choices"])
        result["logprobs"], result["logprob_retry"] = choice_logprobs(api, payload, targets, vocab)
    else:
        response = api("/completion", {**payload, "n_predict": max_tokens})
        if response["truncated"] or response["tokens_evaluated"] != len(prefix):
            raise ValueError(f"{request['id']}: llama-server changed the generation prompt")
        result["text"] = response["content"]
        result["generated_tokens"] = response["tokens_predicted"]
    result["seconds"] = perf_counter() - started
    return result


def run_llama_batch(args, items, ctx):
    with socket.socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    opener = build_opener(ProxyHandler({}))
    base_url = f"http://127.0.0.1:{port}"

    def api(endpoint, payload=None, timeout=900):
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(base_url + endpoint, data=data, headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=timeout) as response:
            return json.load(response)

    version = subprocess.check_output([args.llama_server, "--version"], stderr=subprocess.STDOUT, text=True).strip()
    commit = re.search(r"\bcommit ([0-9a-f]+)\b", version)
    command = [
        args.llama_server, *model_arguments(args, ctx), "--host", "127.0.0.1", "--port", str(port),
        "--parallel", "1", "--no-cont-batching", "--no-context-shift", "--ctx-checkpoints", "0",
        "--cache-ram", "0", "--no-ui",
    ]
    started = perf_counter()
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    try:
        wait_ready(api, server)
        model, = api("/v1/models")["data"]
        metadata = model["meta"]
        load_seconds = perf_counter() - started
        responses = [run_request(api, item.request(), metadata["n_ctx"], metadata["n_vocab"]) for item in items]
    except BaseException:
        server.kill()
        server.wait(timeout=2)
        raise
    else:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=2)
            raise
    return {
        "model_name": model["id"], "ctx": metadata["n_ctx"], "device": "vk", "profile": "performance",
        "threads": args.threads or 8, "build_commit": commit[1] if commit else None, "version": version,
        "command": command, "seed": SEED, "load_seconds": load_seconds, "wall_seconds": perf_counter() - started,
    }, responses
