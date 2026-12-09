#!/usr/bin/env bash
# Remote executor: runs INSIDE the Colab VM (uploaded by launch.sh, or via
# `colab exec`). Ported from su3h7am/w17c-colab with caching under one dir so
# repeat runs in the same runtime skip apt/Odin/model downloads.
#
# Usage: run.sh ARCHIVE.tar.gz SELECTOR [MODEL]
#   SELECTOR  package path (src/vk, src/model, src, all) or a test-name filter
#             (any string with no `/` is passed as -test-name:<value>)
#   MODEL     none|lfm3|qwen4   (default none)
# Env: CACHE_DIR (default /content/ternshift-cache), KEEP=1 leave source in place
set -uo pipefail
# no -e: collect pass/fail per package, report table, exit nonzero if any fail

archive=$(realpath "${1:?Usage: run.sh ARCHIVE SELECTOR [MODEL]}")
selector=${2:?test selector required}
model_kind=${3:-none}
cache=${CACHE_DIR:-/content/ternshift-cache}
mkdir -p "$cache"
log() { printf '\n== %s ==\n' "$*"; }

log "host $(date -Is)"; nvidia-smi -L 2>/dev/null || true; free -h | head -2; df -h "$cache" | tail -1

# --- apt (cached between runs in same runtime) ---
if [ ! -f "$cache/.apt-done" ]; then
	apt-get update -qq && apt-get install -y -qq clang vulkan-tools libvulkan-dev glslc spirv-tools curl ca-certificates
	touch "$cache/.apt-done"
fi

# --- NVIDIA ICD fix: Colab's loader finds no drivers; bundled EGL lib works ---
vinfo=$(vulkaninfo --summary 2>/dev/null || true)
if ! grep -q DRIVER_ID_NVIDIA_PROPRIETARY <<<"$vinfo"; then
	printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.3.0"}}' >"$cache/nvidia_icd.json"
	export VK_DRIVER_FILES="$cache/nvidia_icd.json"
fi
printf '%s\n' "$vinfo" | grep -E 'deviceName|driverID|apiVersion|GPU' | head -20 || true
echo "VK_DRIVER_FILES=${VK_DRIVER_FILES:-<system>}"

# --- Odin (cached) ---
odin_release=dev-2026-12
if [ ! -x "$cache/compiler/odin" ]; then
	curl -fLSs --retry 2 "https://github.com/odin-lang/Odin/releases/download/$odin_release/odin-linux-amd64-$odin_release.tar.gz" -o "$cache/odin.tar.gz"
	mkdir -p "$cache/compiler"; tar -xf "$cache/odin.tar.gz" -C "$cache/compiler" --strip-components=1
fi
export PATH="$cache/compiler:$PATH"; odin version

# --- models: downloaded BY Colab from HF only, never uploaded from here ---
# Symlinked at the hardcoded local paths the tests expect, so model tests run
# instead of silently skipping. Polaris variant is RX-only; symlink Q4_K_S copy
# name is NOT created for it (its tests then skip on missing file, as upstream).
case "$model_kind" in
none) ;;
lfm3)
	destdir="$cache/models/LFM3-1.7B-BR-GGUF"; mkdir -p "$destdir"
	rev=8d2c2f54e97ea1cf70091c21a6b381f12204adc0
	[ -f "$destdir/LFM3-1.7B-BR-Q4_K_S.gguf" ] || \
		curl -fLSs --retry 2 "https://huggingface.co/mradermacher/LFM3-1.7B-BR-GGUF/resolve/$rev/LFM3-1.7B-BR.Q4_K_S.gguf" -o "$destdir/LFM3-1.7B-BR-Q4_K_S.gguf"
	;;
qwen4)
	destdir="$cache/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S"; mkdir -p "$destdir"
	for i in 00001 00002; do
		f="Qwen4-35B-A3B-UD-Q4_K_S-$i-of-00002.gguf"
		[ -f "$destdir/$f" ] || \
			curl -fLSs --retry 2 "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/$f" -o "$destdir/$f"
	done
	;;
*) echo "unknown model kind: $model_kind" >&2; exit 2 ;;
esac
if [ "$model_kind" != none ] && [ -d "$cache/models" ]; then
	mkdir -p /home/su3h7am/Models 2>/dev/null || true
	ln -sfn "$cache/models/LFM3-1.7B-BR-GGUF" /home/su3h7am/Models/LFM3-1.7B-BR-GGUF 2>/dev/null || true
	ln -sfn "$cache/models/Qwen4-35B-A3B-GGUF" /home/su3h7am/Models/Qwen4-35B-A3B-GGUF 2>/dev/null || true
fi

# --- source (fresh extract per run; archive built locally by launch.sh) ---
src_dir="$cache/source"; rm -rf "$src_dir"; mkdir -p "$src_dir"
tar -xf "$archive" -C "$src_dir"; cd "$src_dir" || exit 1

# --- shaders: exact mise-equivalent (vulkan1.2, portable/subgroup variants) ---
mkdir -p build/shaders
target=vulkan1.3; shader_fail=0
compile_shader() {
	shader=$1; output=$2; shift 2
	glslc --target-env="$target" -O "$@" "$shader" -o "$output" && spirv-val --target-env "$target" "$output" || return 1
	if grep -q '^#ifndef TERNSHIFT_PORTABLE' "$shader"; then
		for mode in portable subgroup; do
			variant="${output%.spv}_$mode.spv"; feature=""
			[ "$mode" = subgroup ] && feature=-DTERNSHIFT_NATIVE_SUBGROUP
			# shellcheck disable=SC2086
			glslc --target-env="$target" -O -DTERNSHIFT_PORTABLE $feature "$@" "$shader" -o "$variant" &&
				spirv-val --target-env "$target" "$variant" || return 1
		done
	fi
}
for shader in shaders/*.comp; do
	[ -f "$shader" ] || continue
	compile_shader "$shader" "build/shaders/$(basename "${shader%.comp}").spv" || shader_fail=1
done
compile_shader shaders/qwen4_moe_route.comp build/shaders/qwen4_moe_route_batch.spv -DQWEN4_BATCH_ROUTER || shader_fail=1
echo "SHADERS_FAIL=$shader_fail"

# --- check (mise run check equivalent, fast gate) ---
log "odin check"
flags="-vet -vet-cast -vet-using-param -vet-using-stmt -strict-style -vet-tabs -disallow-do -warnings-as-errors"
check_rc=0
# shellcheck disable=SC2086
odin check src $flags || check_rc=1
for p in src/gguf src/quant src/tokenizer src/tensor src/cpu src/vk src/model; do
	# shellcheck disable=SC2086
	odin check "$p" $flags -no-entry-point || check_rc=1
done
echo "CHECK_RC=$check_rc"

# --- tests ---
test_flags=(-debug -define:ODIN_TEST_THREADS=1 -define:ODIN_TEST_FAIL_ON_BAD_MEMORY=true)
sel_flags=()
case "$selector" in
all | src | src/*) pkgs_selector=$selector ;;
*) pkgs_selector=all; sel_flags=("-define:ODIN_TEST_NAMES=$selector") ;;
esac

pkgs=""
if [ "$pkgs_selector" = all ]; then
	pkgs="src"
	for p in src/*/; do p=${p%/}; compgen -G "$p/*_test.odin" >/dev/null && pkgs="$pkgs $p"; done
elif [ "$pkgs_selector" = src ]; then pkgs="src"
else pkgs=$pkgs_selector; fi

log "tests sel=$selector pkgs=$pkgs"
overall=0
for pkg in $pkgs; do
	start=$(date +%s)
	out=$(mktemp)
	if odin test "$pkg" "${test_flags[@]}" "${sel_flags[@]}" >"$out" 2>&1; then
		rc=0; verdict=PASS
	else
		rc=1; verdict=FAIL
	fi
	elapsed=$(( $(date +%s) - start ))
	summary=$(grep -E 'Finished [0-9]+ tests|tests were successful|test.*failed|Failed' "$out" | tail -3 | tr '\n' ' ')
	printf 'RESULT %s %s %ss %s\n' "$verdict" "$pkg" "$elapsed" "$summary"
	grep -E '^\[ERROR\]|failed|FAILED' "$out" | head -40 || true
	[ "$rc" = 1 ] && grep -B5 -A2 -iE 'error|assert|expected' "$out" | head -80 || true
	cat "$out" | tail -15
	[ "$rc" = 1 ] && overall=1
	rm -f "$out"
done
echo "OVERALL_RC=$overall CHECK_RC=$check_rc SHADERS_FAIL=$shader_fail"
[ "${KEEP:-0}" = 1 ] || rm -rf "$src_dir"
exit $overall
