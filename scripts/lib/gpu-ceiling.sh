#!/usr/bin/env bash
# Fail if one GPU submission of a real model runs for longer than the ceiling. A long
# submission can hang the GPU and the desktop of the user. Models that are not present
# are skipped. Called by `scripts/test --models`.
set -euo pipefail
cd "$(dirname "$0")/../.."
ceiling_ms=${TERNSHIFT_GPU_CEILING_MS:-100}
scripts/build >/dev/null
report=$(mktemp)
trap 'rm -f -- "$report"' EXIT
failed=0 measured=0
measure() { # NAME MODEL OPTIONS...
	local name=$1 model=$2 longest
	shift 2
	if [ ! -f "$model" ]; then echo "gpu-ceiling: $name: skipped, no $model"; return; fi
	# The performance profile records the longest submissions.
	if ! build/ternshift bench "$model" --device vk --profile performance --pp 4096 --tg 32 --reps 1 \
		--metrics --metrics-json "$report" "$@" >"$report.log" 2>&1; then
		echo "gpu-ceiling: $name: bench failed" >&2
		tail -5 "$report.log" >&2
		failed=1
	else
		longest=$(jq -r '.responsiveness.submission | select(.samples > 0) | .max_ms' "$report")
		if [ -z "$longest" ]; then
			echo "gpu-ceiling: $name: no GPU timestamps" >&2
			failed=1
		elif jq -en "$longest > $ceiling_ms" >/dev/null; then
			echo "gpu-ceiling: $name: a submission took $longest ms, the ceiling is $ceiling_ms ms" >&2
			failed=1
		else
			echo "gpu-ceiling: $name: longest submission $longest ms"
			measured=$((measured + 1))
		fi
	fi
	rm -f -- "$report.log"
	scripts/lib/gpu-health.sh || { echo "gpu-ceiling: $name: the GPU reported a fault" >&2; exit 1; }
}
measure LFM3 "$(scripts/models path Lfm3)"
measure Qwen4 "$(scripts/models path Qwen4)" --ngram "$(scripts/models path Qwen4_Ngram)"
measure Inkling2 "$(scripts/models path Inkling2)"
if ((!measured && !failed)); then echo "gpu-ceiling: no model present, nothing was measured"; fi
exit "$failed"
