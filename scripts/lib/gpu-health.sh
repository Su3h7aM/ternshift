#!/usr/bin/env bash
# Portable, non-blocking GPU health preflight check.
# Executable standalone or sourced (provides gpu_health_check).
#
# Environment:
#   TERNSHIFT_SKIP_GPU_CHECK=1    skip all checks and succeed immediately
#   TERNSHIFT_GPU_PROBE_TIMEOUT   seconds to wait for vulkaninfo (default: 5)

_gpu_health_is_software_icd() {
	local icd_list=${VK_DRIVER_FILES:-${VK_ICD_FILENAMES:-}}
	[ -n "$icd_list" ] || return 1

	local old_ifs=$IFS entry base found=0
	IFS=':'
	for entry in $icd_list; do
		[ -n "$entry" ] || continue
		found=1
		base=${entry##*/}
		base=$(printf '%s' "$base" | tr '[:upper:]' '[:lower:]')
		case "$base" in
		*lvp* | *lavapipe* | *swiftshader*) ;;
		*)
			IFS=$old_ifs
			return 1
			;;
		esac
	done
	IFS=$old_ifs
	[ "$found" -eq 1 ]
}

_gpu_health_check_drm() {
	local dump card
	for dump in /sys/class/drm/card*/device/devcoredump/data; do
		[ -e "$dump" ] || continue
		card=${dump#/sys/class/drm/}
		card=${card%%/*}
		echo "gpu-health: devcoredump found for $card ($dump) — GPU driver has crashed or reset; reboot or recover the GPU driver, or pass --no-gpu-check / TERNSHIFT_SKIP_GPU_CHECK=1 for CPU-only runs" >&2
		return 1
	done

	if command -v ps >/dev/null 2>&1; then
		local stuck
		stuck=$(ps -eo pid,stat,wchan:40,comm 2>/dev/null | awk '
			NR > 1 && $2 ~ /D/ && $3 ~ /^(amdgpu_|radeon_|drm_|i915_|xe_|nouveau_|nvidia_)/ {
				print
			}
		' || true)
		if [ -n "$stuck" ]; then
			echo "gpu-health: process stuck in uninterruptible sleep (D state) inside a GPU driver:" >&2
			printf '%s\n' "$stuck" >&2
			echo "gpu-health: GPU appears wedged/unresponsive; reboot or recover the GPU driver, or pass --no-gpu-check / TERNSHIFT_SKIP_GPU_CHECK=1 for CPU-only runs" >&2
			return 1
		fi
	fi

	return 0
}

_gpu_health_probe_vulkan() {
	command -v vulkaninfo >/dev/null 2>&1 || return 0

	local timeout=${TERNSHIFT_GPU_PROBE_TIMEOUT:-5}
	case "$timeout" in
	'' | *[!0-9]* | 0)
		echo "gpu-health: TERNSHIFT_GPU_PROBE_TIMEOUT must be a positive integer (got '$timeout')" >&2
		return 1
		;;
	esac

	local rc_file err_file probe_pid elapsed=0 max_ticks=$((timeout * 10))
	rc_file=$(mktemp) || return 1
	err_file=$(mktemp) || { rm -f "$rc_file"; return 1; }

	# Detach stdin/stdout/stderr and close extra inherited FDs (e.g. pipes or lock FDs)
	# so a child stuck in kernel D state can never block callers.
	bash -c '
		err_file=$1
		rc_file=$2
		if [ -d /proc/self/fd ]; then
			for fd_path in /proc/self/fd/*; do
				fd=${fd_path##*/}
				case "$fd" in
				0 | 1 | 2 | 255) ;;
				*[!0-9]*) ;;
				*) eval "exec ${fd}>&-" 2>/dev/null || true ;;
				esac
			done
		fi
		vulkaninfo --summary </dev/null >/dev/null 2>"$err_file"
		rc=$?
		printf "%d\n" "$rc" >"$rc_file.tmp" && mv -f "$rc_file.tmp" "$rc_file"
	' _ "$err_file" "$rc_file" </dev/null >/dev/null 2>&1 &
	probe_pid=$!

	while [ ! -s "$rc_file" ] && [ "$elapsed" -lt "$max_ticks" ]; do
		if ! kill -0 "$probe_pid" 2>/dev/null; then
			break
		fi
		sleep 0.1
		elapsed=$((elapsed + 1))
	done

	if [ ! -s "$rc_file" ]; then
		# Best-effort kill; DO NOT wait — a kernel D-state child cannot be reaped until reboot.
		if command -v pkill >/dev/null 2>&1; then
			pkill -9 -P "$probe_pid" 2>/dev/null || true
		fi
		kill -9 "$probe_pid" 2>/dev/null || true
		rm -f "$rc_file" "$rc_file.tmp" "$err_file"
		if [ "$elapsed" -ge "$max_ticks" ]; then
			echo "gpu-health: Vulkan probe timed out after ${timeout}s — GPU appears wedged/unresponsive; reboot or recover the GPU driver, or pass --no-gpu-check / TERNSHIFT_SKIP_GPU_CHECK=1 for CPU-only runs" >&2
		else
			echo "gpu-health: Vulkan probe exited unexpectedly without a status — GPU appears wedged/unresponsive; reboot or recover the GPU driver, or pass --no-gpu-check / TERNSHIFT_SKIP_GPU_CHECK=1 for CPU-only runs" >&2
		fi
		return 1
	fi

	local rc brief_err
	rc=$(cat "$rc_file")
	wait "$probe_pid" 2>/dev/null || true
	if [ "$rc" != 0 ]; then
		brief_err=$(head -n 5 "$err_file" 2>/dev/null | tr '\n' ' ' | sed 's/[[:space:]]*$//')
		rm -f "$rc_file" "$rc_file.tmp" "$err_file"
		echo "gpu-health: vulkaninfo --summary failed (exit $rc)${brief_err:+: $brief_err}" >&2
		return 1
	fi

	rm -f "$rc_file" "$rc_file.tmp" "$err_file"
	return 0
}

gpu_health_check() {
	if [ "${TERNSHIFT_SKIP_GPU_CHECK:-0}" = 1 ]; then
		return 0
	fi

	if ! _gpu_health_is_software_icd; then
		_gpu_health_check_drm || return 1
	fi

	_gpu_health_probe_vulkan
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
	set -euo pipefail
	gpu_health_check
fi
