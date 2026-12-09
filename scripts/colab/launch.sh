#!/usr/bin/env bash
# Local launcher: archives this checkout, rents a Colab GPU, uploads archive +
# run.sh, executes, streams output, releases the runtime.
#
# Usage: launch.sh [SELECTOR] [MODEL] [--gpu T4|L4] [--keep-session NAME]
#   SELECTOR  src/vk | src/model | src | all | <test-name-filter>   (default all)
#   MODEL     none | lfm3 | qwen4                                   (default none)
#             qwen4 forces --gpu L4 (T4 has only 12 GiB RAM; Qwen4 needs ~22 GiB)
# Env: SESSION (default ternshift-w19c), COLAB_AUTH (--auth value, default adc-free)
#
# One line, cheapest GPU, full vk+model tests with LFM3 present:
#   bash scripts/colab/launch.sh all lfm3 --gpu T4
set -euo pipefail
cd "$(dirname "$0")/../.."

selector=all; model=none; gpu=T4; keep_session=""; reuse=0
for a in "$@"; do
	case "$a" in
	--gpu) echo "--gpu needs a value (use --gpu=T4)" >&2; exit 2 ;;
	--gpu=*) gpu=${a#--gpu=} ;;
	--keep-session=*) keep_session=${a#--keep-session=} reuse=1 ;;
	--reuse) reuse=1 ;;
	none | lfm3 | qwen4) model=$a ;;
	*) selector=$a ;;
	esac
done
if [ "$model" = qwen4 ] && [ "$gpu" = T4 ]; then
	echo "qwen4 on T4: 12 GiB RAM too small -> using L4" >&2; gpu=L4
fi
session=${SESSION:-ternshift-w19c}
[ -n "$keep_session" ] && session=$keep_session

archive=$(mktemp /tmp/ternshift-src.XXXXXX.tar.gz)
git archive --format=tar.gz -o "$archive" HEAD
echo "archive=$archive selector=$selector model=$model gpu=$gpu session=$session"

cleanup() {
	if [ -z "$keep_session" ]; then colab stop -s "$session" >/dev/null 2>&1 || true; fi
	rm -f "$archive"
}
trap cleanup EXIT

if [ "$reuse" = 0 ]; then colab new -s "$session" --gpu "$gpu"; fi
colab upload "$archive" /content/source.tar.gz -s "$session"
colab upload scripts/colab/run.sh /content/run.sh -s "$session"
# colab exec runs a python file and does NOT stream subprocess stdout, nor
# propagate sys.exit codes. Driver tees child output to /content/result.log,
# prints it (kernel stdout DOES stream), and encodes rc in a RESULT_RC line.
cat > /tmp/colab_driver.py <<PY
import subprocess, sys
with open("/content/result.log", "wb") as f:
    r = subprocess.run(["bash", "/content/run.sh", "/content/source.tar.gz", "$selector", "$model"], stdout=f, stderr=subprocess.STDOUT)
print(open("/content/result.log").read(), flush=True)
print(f"RESULT_RC={r.returncode}", flush=True)
PY
start=$(date +%s)
set +e
colab exec -f /tmp/colab_driver.py -s "$session" --timeout 0 | tee /tmp/colab-exec.out
rc=${PIPESTATUS[0]}
set -e
result_rc=$(sed -n 's/.*RESULT_RC=\([0-9-]*\).*/\1/p' /tmp/colab-exec.out | tail -1)
[ -n "$result_rc" ] || result_rc=$rc
echo "COLAB_ELAPSED_S=$(( $(date +%s) - start )) RC=$result_rc"
exit "$result_rc"
