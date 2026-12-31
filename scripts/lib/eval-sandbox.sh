# shellcheck shell=bash
# Sandboxed compile-and-test runner for untrusted Odin, C, and Go code tasks.
# Every compilation and execution happens inside bubblewrap with no network,
# no access to $HOME, read-only toolchain mounts, and resource limits.

SANDBOX_TIMEOUT=${SANDBOX_TIMEOUT:-10}

# Extract code from optional markdown fences (```odin / ```c / ```go / ```).
extract_code() {
	jq -rn -L "$LIB" --arg t "$1" '
		include "eval";
		($t | pystrip) as $x
		| (try ($x | capture("(?s)```(?:odin|c|go|golang)?\\s*\\n(?<c>.*?)\\n```").c) catch null) // $x'
}

sandbox_odin_dir() {
	local bin
	bin=$(command -v odin 2>/dev/null || true)
	[ -n "$bin" ] || return 1
	bin=$(readlink -f "$bin")
	dirname "$bin"
}

sandbox_tools_available() {
	command -v bwrap >/dev/null 2>&1 &&
		command -v gcc >/dev/null 2>&1 &&
		[ -x /usr/lib/go/bin/go ] &&
		sandbox_odin_dir >/dev/null
}

# sandbox_run_code LANG CANDIDATE_CODE HARNESS_TEMPLATE -> 0 iff compile+test passes in bwrap.
sandbox_run_code() {
	local lang=$1 code=$2 harness=$3 work cmd status=1
	work=$(mktemp -d "${TMPDIR:-/tmp}/ternshift-sbx-XXXXXX")
	chmod 755 "$work"

	case "$lang" in
	c)
		printf '%s\n' "$code" >"$work/solution.c"
		printf '%s\n' "$harness" >"$work/test.c"
		timeout "$SANDBOX_TIMEOUT" bwrap \
			--unshare-all --unshare-user --disable-userns --cap-drop ALL --die-with-parent --clearenv \
			--ro-bind /usr/bin /usr/bin \
			--ro-bind /usr/lib /usr/lib \
			--ro-bind-try /usr/lib64 /usr/lib64 \
			--ro-bind /usr/include /usr/include \
			--ro-bind-try /lib /lib \
			--ro-bind-try /lib64 /lib64 \
			--bind "$work" /work \
			--proc /proc --dev /dev \
			--setenv PATH /usr/bin:/bin \
			--setenv TMPDIR /work \
			--chdir /work \
			/usr/bin/sh -c 'ulimit -c 0 -f 65536 -t 5 && /usr/bin/gcc -std=c11 -O2 -Wall -Wextra -Werror -pthread /work/solution.c /work/test.c -lm -o /work/a.out && ulimit -v 262144 -u 32 && /work/a.out' \
			>/dev/null 2>&1 && status=0
		;;
	go)
		mkdir -p "$work/cache" "$work/gopath" "$work/tmp"
		printf 'module evaltask\n\ngo 1.21\n' >"$work/go.mod"
		printf '%s\n' "$code" >"$work/solution.go"
		printf '%s\n' "$harness" >"$work/solution_test.go"
		timeout "$SANDBOX_TIMEOUT" bwrap \
			--unshare-all --unshare-user --disable-userns --cap-drop ALL --die-with-parent --clearenv \
			--ro-bind /usr/bin /usr/bin \
			--ro-bind /usr/lib /usr/lib \
			--ro-bind-try /usr/lib64 /usr/lib64 \
			--ro-bind-try /lib /lib \
			--ro-bind-try /lib64 /lib64 \
			--bind "$work" /work \
			--proc /proc --dev /dev \
			--setenv PATH /usr/lib/go/bin:/usr/bin:/bin \
			--setenv GOROOT /usr/lib/go \
			--setenv GOPATH /work/gopath \
			--setenv GOCACHE /work/cache \
			--setenv HOME /work \
			--setenv TMPDIR /work/tmp \
			--setenv CGO_ENABLED 0 \
			--setenv GOPROXY off \
			--setenv GOFLAGS -mod=readonly \
			--chdir /work \
			/usr/bin/sh -c 'ulimit -c 0 -f 65536 -t 8 && /usr/lib/go/bin/go test -count=1 -timeout 3s .' \
			>/dev/null 2>&1 && status=0
		;;
	odin)
		local odin_dir
		odin_dir=$(sandbox_odin_dir) || { rm -rf "$work"; return 1; }
		mkdir -p "$work/pkg"
		printf '%s\n' "$code" >"$work/pkg/solution.odin"
		printf '%s\n' "$harness" >"$work/pkg/solution_test.odin"
		timeout "$SANDBOX_TIMEOUT" bwrap \
			--unshare-all --unshare-user --disable-userns --cap-drop ALL --die-with-parent --clearenv \
			--ro-bind /usr/bin /usr/bin \
			--ro-bind /usr/lib /usr/lib \
			--ro-bind-try /usr/lib64 /usr/lib64 \
			--ro-bind-try /lib /lib \
			--ro-bind-try /lib64 /lib64 \
			--ro-bind "$odin_dir" /opt/odin \
			--bind "$work" /work \
			--proc /proc --dev /dev \
			--setenv PATH /opt/odin:/usr/bin:/bin \
			--setenv ODIN_ROOT /opt/odin \
			--setenv TMPDIR /work \
			--setenv HOME /work \
			--chdir /work \
			/usr/bin/sh -c 'ulimit -c 0 -f 65536 -t 8 && /opt/odin/odin test /work/pkg -out:/work/test.bin -define:ODIN_TEST_THREADS=1' \
			>/dev/null 2>&1 && status=0
		;;
	*)
		status=1
		;;
	esac

	rm -rf "$work"
	return "$status"
}
