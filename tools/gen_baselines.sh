#!/usr/bin/env bash
# Regenerate the llama.cpp reference fixtures the quality tests compare against.
#
# The large artifacts (saved logits, ~0.5 MiB per LFM3 fixture and 1 MiB per
# Qwen4 fixture) never live in git. They land in the cache directory the tests
# read, resolved exactly like src/model/quality_fixtures_test.odin does it:
#
#	TERNSHIFT_BASELINES                  explicit directory
#	$XDG_CACHE_HOME/ternshift/baselines  XDG cache
#	$HOME/.cache/ternshift/baselines     XDG fallback
#
# The small artifacts are committed under testdata/baselines/ (prompts, corpus,
# token ids, logits summary) and the script copies them into the cache root as
# well, so a single directory holds everything a fixture run needs.
#
# Flags are pinned to what docs/baseline_metrics.md records: `-fa off`
# everywhere, `-t 8`, `-c 512`, one saved row per logits fixture (`-n 1`), and
# prompts without a trailing newline. Qwen4 is the 31.82 GiB MoE model run as the
# measured hybrid (`-ngl 99 -ncmoe 36`), which needs the GPU and about 22 GiB of
# RAM: take the machine lock before running the qwen half.
#
# Usage: tools/gen_baselines.sh [all|lfm3|qwen]
#
# Environment:
#   TERNSHIFT_BASELINES        output directory (default: XDG cache)
#   TERNSHIFT_LLAMA_BIN        llama.cpp build/bin (default: ~/Projects/llama.cpp/build/bin)
#   TERNSHIFT_LFM3_MODELS      directory holding the two LFM3 GGUFs
#   TERNSHIFT_QWEN4_MODEL      Qwen4 shard 1 GGUF
#   TERNSHIFT_BASELINE_THREADS CPU threads for the reference runs (default: 8)
#
# Text outputs (tokens.txt, logits_summary.txt) are regenerated in the cache
# root and copied into testdata/baselines/ after a complete `all` run.

set -euo pipefail

MODE=${1:-all}
case "$MODE" in
all | lfm3 | qwen) ;;
-h | --help)
	awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
	exit 0
	;;
*)
	echo "gen_baselines: unknown mode '$MODE' (expected all, lfm3 or qwen)" >&2
	exit 2
	;;
esac

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
TESTDATA=$REPO_ROOT/testdata/baselines

ROOT=${TERNSHIFT_BASELINES:-}
if [[ $ROOT != /* ]]; then
	if [[ ${XDG_CACHE_HOME:-} == /* ]]; then
		ROOT=$XDG_CACHE_HOME/ternshift/baselines
	elif [[ ${HOME:-} == /* ]]; then
		ROOT=$HOME/.cache/ternshift/baselines
	else
		ROOT=/tmp/ternshift/baselines
	fi
fi
LLAMA_BIN=${TERNSHIFT_LLAMA_BIN:-${HOME:-}/Projects/llama.cpp/build/bin}
LFM3_MODELS=${TERNSHIFT_LFM3_MODELS:-${HOME:-}/Models/LFM3-1.7B-BR-GGUF}
QWEN4_MODEL=${TERNSHIFT_QWEN4_MODEL:-${HOME:-}/Models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf}
THREADS=${TERNSHIFT_BASELINE_THREADS:-8}

CTX=512
PPL_CHUNKS=3
PPL_BATCH=512

LFM3_Q4KS=$LFM3_MODELS/LFM3-1.7B-BR-Q4_K_S.gguf
LFM3_POLARIS=$LFM3_MODELS/LFM3-1.7B-BR-Polaris-4K.gguf

Q4KS_STEM=llamacpp-LFM3-1.7B-BR-Q4_K_S
POLARIS_STEM=llamacpp-LFM3-1.7B-BR-Polaris-4K
QWEN4_STEM=llamacpp-Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002

die() {
	echo "gen_baselines: $*" >&2
	exit 1
}

need_bin() {
	[ -x "$LLAMA_BIN/$1" ] || die "missing $LLAMA_BIN/$1; set TERNSHIFT_LLAMA_BIN to a llama.cpp build/bin"
}

need_file() {
	[ -f "$1" ] || die "missing $1"
}

want_lfm3=1
want_qwen=1
case "$MODE" in
lfm3) want_qwen=0 ;;
qwen) want_lfm3=0 ;;
esac

need_bin llama-debug
need_bin llama-tokenize
need_bin llama-perplexity
need_file "$TESTDATA/ppl_corpus.txt"
for prompt in c1 c2 p1 p2 p3 p4 p5; do
	need_file "$TESTDATA/prompts/$prompt.txt"
done
if [ "$want_lfm3" = 1 ]; then
	need_file "$LFM3_Q4KS"
	need_file "$LFM3_POLARIS"
fi
if [ "$want_qwen" = 1 ]; then
	need_file "$QWEN4_MODEL"
fi

mkdir -p "$ROOT/logits" "$ROOT/ppl" "$ROOT/prompts"
cp -f "$TESTDATA"/prompts/*.txt "$ROOT/prompts/"
cp -f "$TESTDATA/ppl_corpus.txt" "$ROOT/ppl_corpus.txt"

LLAMA_VERSION=$("$LLAMA_BIN/llama-tokenize" --version 2>&1 | head -1)

echo "gen_baselines: mode $MODE, fixtures in $ROOT"
echo "gen_baselines: llama.cpp: $LLAMA_VERSION"

# save_logits <tag> <stem> <model> <prompt> <flags...>
#
# One row per fixture: `-n 1` after the prompt is what the tests load. The tag
# is the directory name the tests expect.
save_logits() {
	local tag=$1 stem=$2 model=$3 prompt=$4
	shift 4
	local dir=$ROOT/logits/$tag
	mkdir -p "$dir"
	echo "gen_baselines: logits $tag"
	# shellcheck disable=SC2086
	"$LLAMA_BIN/llama-debug" \
		-m "$model" -f "$TESTDATA/prompts/$prompt.txt" \
		-n 1 -t "$THREADS" -c "$CTX" -fa off "$@" \
		--save-logits --logits-output-dir "$dir" \
		> "$dir/stdout.log" 2>&1 || die "llama-debug failed for $tag, see $dir/stdout.log"
	[ -f "$dir/$stem.bin" ] || die "llama-debug wrote no logits for $tag"
	[ -f "$dir/$stem-tokens.bin" ] || die "llama-debug wrote no tokens for $tag"
}

# score_ppl <tag> <model> <flags...>
score_ppl() {
	local tag=$1 model=$2
	shift 2
	local out=$ROOT/ppl/$tag
	echo "gen_baselines: perplexity $tag"
	# shellcheck disable=SC2086
	"$LLAMA_BIN/llama-perplexity" \
		-m "$model" -f "$ROOT/ppl_corpus.txt" \
		-c "$CTX" --chunks "$PPL_CHUNKS" -b "$PPL_BATCH" -ub "$PPL_BATCH" \
		-t "$THREADS" -fa off "$@" \
		> "$out.out" 2>&1 || die "llama-perplexity failed for $tag, see $out.out"
	grep -E "Final estimate" "$out.out" | tail -1 | sed "s/^/gen_baselines: $tag /"
}

write_tokens() {
	local tokens=$ROOT/tokens.txt
	echo "gen_baselines: token ids"
	{
		echo "TOKEN IDS -- llama-tokenize: $LLAMA_VERSION"
		echo "prompt files: testdata/baselines/prompts/p{1..5}.txt (p5 parsed as special tokens by default)"
		echo
	} > "$tokens"
	# token_ids <label> <model> <extra flags...>
	token_ids() {
		local label=$1 model=$2
		shift 2
		echo "== $label ==" >> "$tokens"
		for prompt in p1 p2 p3 p4 p5; do
			local line
			line=$("$LLAMA_BIN/llama-tokenize" -m "$model" -f "$TESTDATA/prompts/$prompt.txt" \
				--ids --show-count -t "$THREADS" "$@" 2>/dev/null | grep -oE '\[[0-9, ]+\]' | tail -1)
			[ -n "$line" ] || die "llama-tokenize produced no ids for $label $prompt"
			local count
			count=$(echo "$line" | tr -cd ',' | wc -c)
			echo "  $prompt ($((count + 1)) tok): $line" >> "$tokens"
		done
		local raw
		raw=$("$LLAMA_BIN/llama-tokenize" -m "$model" -f "$TESTDATA/prompts/p5.txt" \
			--ids --show-count --no-parse-special -t "$THREADS" "$@" 2>/dev/null | grep -oE '\[[0-9, ]+\]' | tail -1)
		[ -n "$raw" ] || die "llama-tokenize produced no raw ids for $label"
		local raw_count
		raw_count=$(echo "$raw" | tr -cd ',' | wc -c)
		echo "  p5 --no-parse-special ($((raw_count + 1)) tok): $raw" >> "$tokens"
		echo >> "$tokens"
	}
	if [ -f "$LFM3_Q4KS" ]; then
		token_ids "LFM3-1.7B-BR-Q4_K_S" "$LFM3_Q4KS"
	fi
	if [ -f "$LFM3_POLARIS" ]; then
		token_ids "LFM3-1.7B-BR-Polaris-4K" "$LFM3_POLARIS"
	fi
	if [ -f "$QWEN4_MODEL" ]; then
		token_ids "Qwen4-35B-A3B UD-Q4_K_S" "$QWEN4_MODEL"
	fi
}

if [ "$want_lfm3" = 1 ]; then
	save_logits lfm3_q4ks_c1 "$Q4KS_STEM" "$LFM3_Q4KS" c1 -ngl 0
	save_logits lfm3_q4ks_c2 "$Q4KS_STEM" "$LFM3_Q4KS" c2 -ngl 0
	save_logits lfm3_polaris_c1 "$POLARIS_STEM" "$LFM3_POLARIS" c1 -ngl 0
	save_logits lfm3_polaris_c2 "$POLARIS_STEM" "$LFM3_POLARIS" c2 -ngl 0

	score_ppl lfm3_q4ks "$LFM3_Q4KS" -ngl 0
	score_ppl lfm3_polaris "$LFM3_POLARIS" -ngl 0
fi

if [ "$want_qwen" = 1 ]; then
	save_logits qwen_hybrid_c1 "$QWEN4_STEM" "$QWEN4_MODEL" c1 -ngl 99 -ncmoe 36
	save_logits qwen_hybrid_c2 "$QWEN4_STEM" "$QWEN4_MODEL" c2 -ngl 99 -ncmoe 36

	score_ppl qwen_hybrid "$QWEN4_MODEL" -ngl 99 -ncmoe 36
fi

write_tokens
# The summary is derived from the saved rows, so it always matches what the tests
# load. python3 only reads the fixture files here; it never touches the models.
echo "gen_baselines: logits summary"
python3 - "$ROOT" <<'PY'
import os, struct, sys

root = sys.argv[1]
logits_root = os.path.join(root, "logits")
lines = [
    "Saved-logits reference summary, one row per fixture directory.",
    "Recorded with llama-debug --save-logits, -fa off, -n 1, -c 512, prompts without a trailing newline.",
    f"root: {logits_root}",
    "",
]
for tag in sorted(os.listdir(logits_root)):
    directory = os.path.join(logits_root, tag)
    if not os.path.isdir(directory):
        continue
    stem = None
    for name in os.listdir(directory):
        if name.endswith(".bin") and not name.endswith("-tokens.bin"):
            stem = name[:-len(".bin")]
            break
    if stem is None:
        continue
    with open(os.path.join(directory, stem + ".bin"), "rb") as f:
        raw = f.read()
    logits = struct.unpack(f"<{len(raw) // 4}f", raw)
    with open(os.path.join(directory, stem + "-tokens.bin"), "rb") as f:
        prompt = struct.unpack(f"<{os.path.getsize(os.path.join(directory, stem + '-tokens.bin')) // 4}I", f.read())
    ranked = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
    top = [(i, logits[i]) for i in ranked[:5]]
    gap = logits[ranked[0]] - logits[ranked[1]]
    lines += [
        f"=== {tag}",
        f"  vocab           = {len(logits)}",
        f"  prompt_tokens   = {len(prompt)}",
        f"  last_prompt_id  = {prompt[-1]}",
        f"  argmax          = {ranked[0]}  logit {logits[ranked[0]]:.4f}",
        f"  top1_minus_top2 = {gap:.4f}",
        f"  top5            = [{', '.join(f'({i}, {v:.4f})' for i, v in top)}]",
        f"  logits          = {stem}.bin",
        f"  ids             = [{', '.join(str(i) for i in prompt)}]",
        "",
    ]
with open(os.path.join(root, "logits_summary.txt"), "w") as f:
    f.write("\n".join(lines))
print(f"gen_baselines: wrote {os.path.join(root, 'logits_summary.txt')}")
PY

echo
if [ "$MODE" = all ]; then
	cp -f "$ROOT/tokens.txt" "$TESTDATA/tokens.txt"
	cp -f "$ROOT/logits_summary.txt" "$TESTDATA/logits_summary.txt"
fi
echo "gen_baselines: done. Fixtures in $ROOT"
echo "gen_baselines: tests read $ROOT/logits and the committed corpus in $TESTDATA"
