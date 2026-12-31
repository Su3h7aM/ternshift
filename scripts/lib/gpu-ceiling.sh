#!/usr/bin/env bash
# Fail if one GPU submission of a real model runs for longer than the ceiling. A long
# submission can hang the GPU and the desktop of the user. Models that are not present
# are skipped. It reads the engine and not a Tracy trace: a safety check must measure the
# release binary, and a trace adds timestamps to each command buffer. Called by `scripts/test --models`. `--self-test` checks the comparison
# and runs no model.
set -euo pipefail
cd "$(dirname "$0")/../.."

# The ceiling in whole nanoseconds. It fails if MS is not a positive number.
limit_of() { # MS
	[[ $1 =~ ^([0-9]{1,6})(\.([0-9]{1,6}))?$ ]] || return 1
	local fraction=${BASH_REMATCH[3]:-}000000
	local limit=$((10#${BASH_REMATCH[1]} * 1000000 + 10#${fraction:0:6}))
	((limit > 0)) && echo "$limit"
}

# Prints why a report line does not prove that all submissions are below the limit.
# It succeeds only if the line has all its numbers and they are good.
verdict() { # LIMIT_NS LINE
	if ! [[ $2 =~ ^gpu\ submissions:\ max_ms=[0-9.]+\ max_ns=([0-9]{1,18})\ samples=([0-9]{1,18})\ unsampled=([0-9]{1,18})\  ]]; then
		echo "no usable report line"
		return 1
	fi
	local longest=$((10#${BASH_REMATCH[1]})) samples=$((10#${BASH_REMATCH[2]})) unsampled=$((10#${BASH_REMATCH[3]}))
	if ((samples == 0 || longest == 0)); then
		echo "no GPU timestamps"
	elif ((longest > $1)); then
		echo "a submission took $longest ns, the ceiling is $1 ns"
	elif ((unsampled != 0)); then
		echo "$unsampled submissions have no GPU duration, thus they can be longer than the ceiling"
	else
		return 0
	fi
	return 1
}

self_test() {
	local value limit
	for value in "" 0 0.0 -1 1e3 abc "100 " .5 100.; do
		if limit_of "$value" >/dev/null; then echo "gpu-ceiling: accepted the ceiling '$value'" >&2; exit 1; fi
	done
	limit=$(limit_of 100)
	[ "$limit" = 100000000 ] && [ "$(limit_of 0.5)" = 500000 ] || { echo "gpu-ceiling: wrong limit" >&2; exit 1; }
	line() { echo "gpu submissions: max_ms=100.000 max_ns=$1 samples=$2 unsampled=$3 label=split phase=split layer=1"; }
	verdict "$limit" "$(line 100000000 5 0)" >/dev/null || { echo "gpu-ceiling: refused a good line" >&2; exit 1; }
	for value in "$(line 100000400 5 0)" "$(line 5 5 1)" "$(line 0 0 0)" "$(line 0 5 0)" "$(line x 5 0)" "$(line "" 5 0)" "" \
		"gpu submissions: max_ms=1.000 samples=5 unsampled=0 label=split"; do
		if verdict "$limit" "$value" >/dev/null; then echo "gpu-ceiling: accepted '$value'" >&2; exit 1; fi
	done
	echo "gpu-ceiling: self-test passed"
}

if [ "${1:-}" = --self-test ]; then self_test; exit 0; fi
limit_ns=$(limit_of "${TERNSHIFT_GPU_CEILING_MS-100}") || {
	echo "gpu-ceiling: TERNSHIFT_GPU_CEILING_MS must be a positive number of milliseconds with at most 6 decimals" >&2
	exit 2
}
scripts/build --release >/dev/null
report=$(mktemp)
trap 'rm -f -- "$report"' EXIT
failed=0 measured=0
measure() { # NAME MODEL OPTIONS...
	local name=$1 model=$2 line reason
	shift 2
	if [ ! -f "$model" ]; then echo "gpu-ceiling: $name: skipped, no $model"; return; fi
	# High priority records the longest submissions. The line covers the model
	# load, the warm-up and the timed runs, with the submissions of normal use.
	if ! TERNSHIFT_GPU_SUBMISSION_TIMES=1 build/ternshift bench "$model" --device vk --prio high --pp 4096 --tg 32 --reps 1 \
		"$@" >"$report" 2>&1; then
		echo "gpu-ceiling: $name: bench failed" >&2
		tail -5 "$report" >&2
		failed=1
	else
		line=$(grep '^gpu submissions: ' "$report" | tail -1 || :)
		if reason=$(verdict "$limit_ns" "$line"); then
			echo "gpu-ceiling: $name: passed ($line)"
			measured=$((measured + 1))
		else
			echo "gpu-ceiling: $name: ${reason:-the check failed} ($line)" >&2
			failed=1
		fi
	fi
	scripts/lib/gpu-health.sh || { echo "gpu-ceiling: $name: the GPU reported a fault" >&2; exit 1; }
}
measure LFM3 "$(scripts/models path Lfm3)"
measure Qwen4 "$(scripts/models path Qwen4)" --ngram "$(scripts/models path Qwen4_Ngram)"
measure Inkling2 "$(scripts/models path Inkling2)"
if ((!measured && !failed)); then echo "gpu-ceiling: no model present, nothing was measured"; fi
exit "$failed"
