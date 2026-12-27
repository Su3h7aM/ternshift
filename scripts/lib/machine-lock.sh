#!/usr/bin/env bash
# One heavy run at a time: a second benchmark, evaluation or model test would
# distort both results and can exhaust VRAM. Sourced by the tasks that time or
# load real models. The kernel drops the lock when the holder exits.

machine_lock() { # TASK: exits 75 when another task holds the machine
	[ -z "${TERNSHIFT_MACHINE_LOCK_HELD:-}" ] || return 0 # a parent task holds it
	local file
	file=${XDG_RUNTIME_DIR:-${TMPDIR:-/tmp}}/ternshift-machine-$(id -u).lock
	exec {TERNSHIFT_MACHINE_LOCK_FD}<>"$file"
	if ! flock -n "$TERNSHIFT_MACHINE_LOCK_FD"; then
		echo "$1: the machine is busy with: $(cat "$file"). Do not poll; run this again when that task is done." >&2
		exit 75
	fi
	printf '%s (pid %s, since %s)\n' "$1" "$$" "$(date +%H:%M)" >"$file"
	export TERNSHIFT_MACHINE_LOCK_HELD=1
}
