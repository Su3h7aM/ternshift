#!/usr/bin/env bash
# Runner of scripts/ab. scripts/speed uses its cooling and parsing helpers.
# Sourced, not executed: the entry scripts parse flags, set the AB_* globals
# below, then call ab_execute. Statistics live in scripts/lib/ab.jq.

# AB_QUICK (true/false), AB_REPS, AB_DECODE_TOKENS, AB_THREADS,
# AB_COOL_TARGET_C, AB_COOL_TIMEOUT_S, AB_TIMEOUT_S, AB_BUILD_TIMEOUT_S,
# AB_OUT, AB_LFM, AB_QWEN, AB_NGRAM.
# ARM_NAMES / ARM_BINS / ARM_SHADERS / ARM_LABELS: indexed arrays per arm.
# ARM_TRACY_BINS: the Tracy build of each arm, empty when the arm has none.

AB_LIB=${AB_LIB:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
AB_ROOT=${AB_ROOT:-$(cd "$AB_LIB/../.." && pwd)}
AB_BUILD_FLAGS="-o:speed -lto:thin -microarch:native -no-bounds-check"
# "Disabling VM faults because of PRT request" is not a fault: amdgpu may log it
# when a process binds a sparse buffer.
AB_FAULT_RE='ring[^[:cntrl:]]*timeout|ring buffer overflow|gpu reset|device lost|did not signal its fence|VK_ERROR_DEVICE_LOST|amdgpu[^[:cntrl:]]*(fault detected|vm fault \(|protection_fault|page fault|timeout|reset)'

ab_die() { echo "ab: $*" >&2; exit 1; }

# ---- case matrix ---------------------------------------------------------
# ab_cases_json QUICK REPS RESIDENCY_MODE -> JSON array of cases.
# RESIDENCY_MODE=frozen gives Qwen4 the frozen map and LFM3 automatic;
# =auto gives Qwen4 steady-state automatic residency (auto-shared:
# shared warm-up-trained profile) and LFM3 automatic.
ab_cases_json() {
	local quick=$1 reps=$2 mode=$3
	local plain_sizes spec_sizes
	if [ "$quick" = true ]; then plain_sizes="2048"; spec_sizes="2048";
	else plain_sizes="2048 8192 32768"; spec_sizes="2048 8192"; fi
	jq -cn --argjson reps "$reps" --arg mode "$mode" \
		--arg plain "$plain_sizes" --arg spec "$spec_sizes" '
		def size_label: {"1024": "1K", "2048": "2K", "8192": "8K", "32768": "32K"}[tostring];
		def ctx: (. + 256) * 5 / 4 | floor + 512;
		def residency_of($model):
			if $mode == "frozen" and $model == "qwen4" then "frozen"
			elif $mode == "auto" and $model == "qwen4" then "auto-shared"
			else "auto" end;
		def case($model; $n; $mode_name; $label):
			{n: $n, size: ($n | size_label), ctx: ($n | ctx), model: $model, mode: $mode_name,
			 mode_label: $label, residency: residency_of($model), reps: $reps, informational: false,
			 key: "\($model) \(($n | size_label)) \($label) \(residency_of($model))"};
		[ ($plain | split(" ") | map(tonumber)) as $ps
		  | ($spec | split(" ") | map(tonumber)) as $ss
		  | ( $ps[] | case("lfm3"; .; "plain"; "plain") ),
		    ( $ss[] | case("lfm3"; .; "draft4"; "--draft 4") ),
		    ( $ps[] | case("qwen4"; .; "plain"; "plain") ),
		    ( $ss[] | case("qwen4"; .; "mtp2"; "--mtp 2") ),
		    ( $ss[] | case("qwen4"; .; "mtp3"; "--mtp 3") ) ]';
}

ab_auto_case_json() {
	jq -cn '{n: 2048, size: "2K", ctx: 3392, model: "qwen4", mode: "plain", mode_label: "plain",
	         residency: "auto", reps: 1, informational: true,
	         key: "qwen4 2K plain auto"}';
}

ab_render_plan() { # QUICK REPS DECODE_TOKENS THREADS REFERENCE_LABEL CANDIDATE_LABEL MODEL_LABELS...
	local quick=$1 reps=$2 decode=$3 threads=$4 ref=$5 cand=$6; shift 6
	local cases_json
	cases_json=$(ab_cases_json "$quick" "$reps" frozen)
	{
		echo "ternshift A/B plan ($([ "$quick" = true ] && echo quick || echo full)): high priority, $AB_BUILD_FLAGS, $threads threads"
		echo "reference: $ref"
		echo "candidate: $cand"
		echo "models: $*"
		echo "protocol: warm page cache for all shards; cool GPU edge to <=60 C before each timed run; alternate arm order per rep; radeontop -i 1 per run; kernel-log watchdog aborts on faults; $decode timed decode tokens per run (greedy, temp 0, seed 1, no chat template)"
		echo "Each arm reuses its own warm driver, Mesa and Vulkan pipeline caches."
		echo "qwen4 residency: restore the same reference profile before each frozen run and verify slab maps per timed pair (--freeze-residency). Each arm also runs once with automatic residency (informational)."
		printf '%-44s %-6s %-10s %s\n' "case" "ctx" "reps/arm" "timed runs"
	} 
	local legs=2
	local total=0
	while IFS=$'\t' read -r label ctx reps; do
		local runs=$((reps * legs)); total=$((total + runs))
		printf '%-44s %-6s %-10s %s\n' "$label" "$ctx" "$reps" "$runs"
	done < <(jq -r '.[] | [.key, .ctx, .reps] | @tsv' <<<"$cases_json")
	local profile_runs=0
	profile_runs=$((2 * legs)); total=$((total + profile_runs))
	printf '%-44s %-6s %-10s %s\n' "trace breakdown (2K, per model)" "" "1" "$profile_runs"
	printf '%-44s %-6s %-10s %s\n' "qwen4 2K plain auto" "3392" "1" "2"; total=$((total + 2))
	echo "total timed runs: $total (plus warmups and the residency seed run)"
}

# ---- discovery -------------------------------------------------------------
ab_find_edge_temp() { # ROOT=/sys/class/drm -> temp input path or empty
	local root=${1:-/sys/class/drm} hwmon name f label input
	for hwmon in "$root"/card*/device/hwmon/hwmon*; do
		[ -f "$hwmon/name" ] || continue
		name=$(cat "$hwmon/name" 2>/dev/null) || continue
		[ "$name" = amdgpu ] || continue
		for f in "$hwmon"/temp*_label; do
			[ -f "$f" ] || continue
			label=$(cat "$f" 2>/dev/null)
			input=${f%_label}_input
			[ -f "$input" ] || continue
			if [ "$label" = edge ]; then printf '%s\n' "$input"; return 0; fi
		done
	done
	return 0
}

ab_temp_c() { # PATH -> integer milli/1000 or empty
	[ -n "${1:-}" ] && [ -f "$1" ] || return 0
	local v; v=$(cat "$1" 2>/dev/null) || return 0
	awk -v v="$v" 'BEGIN { printf "%d", v / 1000 }' 2>/dev/null
}

ab_max_dpm_ghz() {
	[ -r "$1" ] || return 0
	LC_ALL=C awk '
		$1 ~ /^[0-9]+:$/ && tolower($2) ~ /^[0-9]+mhz$/ && $2 + 0 > peak { peak = $2 + 0 }
		END { if (peak > 0) print peak / 1000 }
	' "$1" 2>/dev/null || return 0
}

ab_read_clocks() {
	AB_SET_SCLK=; AB_SET_MCLK=
	[ -f "$1" ] || return 0
	local device_dir=${1%/hwmon/*}
	AB_SET_SCLK=$(ab_max_dpm_ghz "$device_dir/pp_dpm_sclk")
	AB_SET_MCLK=$(ab_max_dpm_ghz "$device_dir/pp_dpm_mclk")
}

ab_shards() { # MODEL -> shard paths, one per line
	case "$1" in
	*-00001-of-*.gguf)
		local pre=${1%%-00001-of-*}
		for f in "$pre"-?????-of-?????.gguf; do [ -f "$f" ] && printf '%s\n' "$f"; done ;;
	*) printf '%s\n' "$1" ;;
	esac
}

ab_pinned_model() { # KEY of testdata/models.tsv -> path, empty when it is not downloaded
	local path
	path=$("$AB_ROOT/scripts/models" path "$1")
	[ ! -f "$path" ] || printf '%s\n' "$path"
}

# Protocol prompts are committed under testdata/ab/, regenerated from files
# tracked in this repo only (scripts/ab --regen-prompts): concatenated
# src/**/*.odin then docs/*.md + AGENTS.md/README.md in sorted order, lines
# matching the forbidden pattern dropped, cut to the nominal byte budget.
# Key by model: lfm3 -> lfm, qwen4 -> gsq.
AB_PROMPT_FORBIDDEN='/ho''me/|\.t''3/|\.loc''al/|inci''dent|ternshift''-bench'

ab_regen_prompts() {
	local bytes_lfm3_1024=4421 bytes_lfm3_2048=7323 bytes_lfm3_8192=26862 bytes_lfm3_32768=106585
	local bytes_qwen4_1024=4554 bytes_qwen4_2048=6649 bytes_qwen4_8192=23412 bytes_qwen4_32768=100423
	local corpus; corpus=$(mktemp)
	(cd "$AB_ROOT" && git ls-files 'src/**/*.odin' 'docs/*.md' 'AGENTS.md' 'README.md' | LC_ALL=C sort) |
		while IFS= read -r f; do
			[ -f "$AB_ROOT/$f" ] || continue
			printf '\n===== FILE: %s =====\n' "$f"
			grep -vE "$AB_PROMPT_FORBIDDEN" "$AB_ROOT/$f" || true
		done >"$corpus"
	local total; total=$(stat -c%s "$corpus")
	local key model n bytes
	for spec in "lfm3 lfm 1024 $bytes_lfm3_1024" "lfm3 lfm 2048 $bytes_lfm3_2048" \
		"lfm3 lfm 8192 $bytes_lfm3_8192" "lfm3 lfm 32768 $bytes_lfm3_32768" \
		"qwen4 gsq 1024 $bytes_qwen4_1024" "qwen4 gsq 2048 $bytes_qwen4_2048" \
		"qwen4 gsq 8192 $bytes_qwen4_8192" "qwen4 gsq 32768 $bytes_qwen4_32768"; do
		set -- $spec; model=$1; key=$2; n=$3; bytes=$4
		[ "$total" -ge "$bytes" ] || { echo "ab: tracked corpus ($total bytes) too small for prompt $key-$n ($bytes)" >&2; return 1; }
		head -c "$bytes" "$corpus" >"$AB_ROOT/testdata/ab/prompt-$key-$n.txt"
		echo "prompt-$key-$n.txt: $bytes bytes"
	done
	rm -f "$corpus"
}

ab_check_prompts() {
	if grep -rnE "$AB_PROMPT_FORBIDDEN" "$AB_ROOT"/testdata/ab/prompt-*.txt; then
		echo "ab: forbidden pattern in committed prompts" >&2; return 1
	fi
	return 0
}
ab_prompt_file() { # OUT MODEL NOMINAL -> committed prompt path
	local model=$2 n=$3 key
	case "$model" in
	lfm3) key=lfm ;;
	qwen4) key=gsq ;;
	*) key=$model ;;
	esac
	local file=$AB_ROOT/testdata/ab/prompt-$key-$n.txt
	[ -f "$file" ] || { AB_FAULT="missing protocol prompt $file"; return 1; }
	printf '%s\n' "$file"
}

# ---- parsing ---------------------------------------------------------------
ab_parse_rate() { # ERRFILE -> jq object or null
	local f=$1
	jq -cn --rawfile text "$f" '
		($text | capture("run \\[vk\\]: pp(?<pp>[0-9]+) (?<pps>[0-9.]+) tok/s \\| tg(?<tg>[0-9]+) (?<tgs>[0-9.]+) tok/s \\| TTFT (?<ttft>[0-9.]+) ms \\| Peak RSS (?<rss>[0-9]+) MiB")
		 | if . == null then null else
		     {prompt_tokens: (.pp | tonumber), prefill_tok_s: (.pps | tonumber),
		      decode_tokens: (.tg | tonumber), decode_tok_s: (.tgs | tonumber),
		      ttft_ms: (.ttft | tonumber), peak_rss_mib: (.rss | tonumber)} end) // null' 2>/dev/null || echo null
}

ab_parse_acceptance() { # TEXTFILE MODE -> jq object or null
	local f=$1 mode=$2
	case "$mode" in
	mtp2 | mtp3)
		jq -cn --rawfile text "$f" '
			($text | capture("MTP: (?<a>[0-9]+)/(?<d>[0-9]+) drafts accepted, (?<p>[0-9]+) paused steps") // null) as $m
			| if $m == null then null else
			    (($text | capture("(drafts accepted, [0-9]+ skipped, |MTP rounds: )(?<r>[0-9]+) rounds") | (.r | tonumber)) // 0) as $rounds
			    | {accepted: ($m.a | tonumber), drafted: ($m.d | tonumber),
			       paused_steps: ($m.p | tonumber), rounds: $rounds,
			       acceptance_rate: (if ($m.d | tonumber) > 0 then ($m.a | tonumber) / ($m.d | tonumber) else null end),
			       accepted_per_round: (if $rounds > 0 then ($m.a | tonumber) / $rounds else null end)} end' 2>/dev/null || echo null ;;
	draft4)
		jq -cn --rawfile text "$f" '
			($text | capture("Prompt lookup: (?<a>[0-9]+)/(?<d>[0-9]+) drafts accepted \\((?<pct>[0-9.]+)%\\), (?<s>[0-9]+) steps, (?<tps>[0-9.]+) tokens/step") // null)
			| if . == null then null else
			    {accepted: (.a | tonumber), drafted: (.d | tonumber), rounds: (.s | tonumber),
			     acceptance_rate: (if (.d | tonumber) > 0 then (.a | tonumber) / (.d | tonumber) else null end),
			     accepted_per_round: ((.tps | tonumber) - 1)} end' 2>/dev/null || echo null ;;
	*) echo null ;;
	esac
}

ab_parse_residency() { # TEXTFILE -> {slabs,map} or null
	jq -cn --rawfile text "$1" '
		($text | capture("residency frozen: slabs (?<s>[0-9]+), map (?<m>[0-9a-f]{16})") // null)
		| if . == null then null else {slabs: (.s | tonumber), map: .m} end' 2>/dev/null || echo null
}

ab_parse_radeontop() { # LOGFILE SET_SCLK SET_MCLK [MAX_TEMP_C COOL_TARGET_C] -> summary json or null
	local f=$1
	[ -s "$f" ] || { echo null; return 0; }
	local samples
	samples=$(sed -nE 's/.*gpu ([0-9.]+)%.*vram [0-9.]+% ([0-9.]+)mb.*mclk [0-9.]+% ([0-9.]+)ghz, sclk [0-9.]+% ([0-9.]+)ghz.*/\1 \2 \3 \4/p' "$f" |
		jq -Rn '[inputs | select(length > 0) | split(" ") | {gpu_busy_pct: (.[0] | tonumber), vram_mb: (.[1] | tonumber), mclk_ghz: (.[2] | tonumber), sclk_ghz: (.[3] | tonumber)}]')
	jq -cn -L "$AB_LIB" --argjson samples "$samples" --argjson sclk "${2:-null}" --argjson mclk "${3:-null}" \
		--argjson max_temp "${4:-null}" --argjson cool_target "${5:-null}" '
		include "ab";
		$samples | ab_radeontop_summary($sclk; $mclk; $max_temp; $cool_target)' 2>/dev/null || echo null
}

# ---- watchdog ----------------------------------------------------------------
AB_KERNEL_LOG=
AB_JOURNAL_PID=
AB_KERNEL_OFFSET=0

ab_guard_start() {
	AB_KERNEL_LOG=$AB_OUT/kernel.log
	: >"$AB_KERNEL_LOG"
	if command -v journalctl >/dev/null 2>&1; then
		journalctl -k -f -n 0 --no-pager -o cat >>"$AB_KERNEL_LOG" 2>/dev/null &
		AB_JOURNAL_PID=$!
	else
		AB_JOURNAL_PID=
	fi
}

ab_guard_stop() {
	[ -n "$AB_JOURNAL_PID" ] && kill "$AB_JOURNAL_PID" 2>/dev/null
	wait "$AB_JOURNAL_PID" 2>/dev/null
	AB_JOURNAL_PID=
}

# ab_check_kernel -> returns 1 (and sets AB_FAULT) on a fault line.
ab_check_kernel() {
	AB_FAULT=
	[ -n "$AB_JOURNAL_PID" ] || return 0
	kill -0 "$AB_JOURNAL_PID" 2>/dev/null || { AB_FAULT="kernel log follower exited"; return 1; }
	local total line
	total=$(wc -l <"$AB_KERNEL_LOG" 2>/dev/null || echo 0)
	if [ "$total" -gt "$AB_KERNEL_OFFSET" ]; then
		line=$(tail -n +"$((AB_KERNEL_OFFSET + 1))" "$AB_KERNEL_LOG" | grep -iE "$AB_FAULT_RE" | head -n1 || true)
		AB_KERNEL_OFFSET=$total
		if [ -n "$line" ]; then AB_FAULT=$line; return 1; fi
	fi
	return 0
}

ab_wait_cool() { # -> prints start temp or empty; returns 1 on timeout/fault
	local started=$SECONDS
	while true; do
		ab_check_kernel || return 1
		local t; t=$(ab_temp_c "$AB_TEMP_PATH")
		if [ -z "$t" ] || [ "$t" -le "$AB_COOL_TARGET_C" ]; then printf '%s' "$t"; return 0; fi
		if [ $((SECONDS - started)) -ge "$AB_COOL_TIMEOUT_S" ]; then
			AB_FAULT="GPU edge temperature ${t}C did not reach ${AB_COOL_TARGET_C}C within ${AB_COOL_TIMEOUT_S}s"
			return 1
		fi
		sleep 2
	done
}

# ---- arms ---------------------------------------------------------------------
# A binary from before `--prio` has the same setting as `--profile performance`.
ab_high_priority() { # BIN -> options
	if [[ $("$1" --help 2>&1) == *'--prio '* ]]; then echo --prio high; else echo --profile performance; fi
}

ab_git_commit() { git -C "$AB_ROOT" rev-parse --verify "${1}^{commit}" 2>/dev/null; }

# ab_resolve_arm NAME REV BIN SHADERS BUILDS_DIR -> sets ARM_BIN ARM_SHADERS ARM_LABEL
ab_resolve_arm() {
	local name=$1 rev=$2 bin=$3 sh=$4 builds=$5
	if [ -n "$bin" ] || [ -n "$sh" ]; then
		[ -n "$bin" ] && [ -n "$sh" ] || ab_die "--$name-bin and --$name-shaders must be given together"
		[ -f "$bin" ] || ab_die "missing binary for arm $name: $bin"
		[ -d "$sh" ] || ab_die "missing shader dir for arm $name: $sh"
		ARM_BIN=$bin; ARM_SHADER=$sh; ARM_LABEL="$name (prebuilt $(basename "$bin"))"
		return 0
	fi
	local commit dest
	commit=$(ab_git_commit "$rev") || ab_die "cannot resolve revision $rev"
	dest=$builds/$commit
	ARM_BIN=$dest/build/ternshift; ARM_SHADER=$dest/build/shaders
	ARM_LABEL="$name ${commit:0:12}"
	if [ -f "$dest/.ab-built" ] && [ "$(cat "$dest/.ab-built")" = "$commit" ] && [ -f "$ARM_BIN" ] && [ -d "$ARM_SHADER" ]; then
		return 0
	fi
	echo "building ${commit:0:12} in $dest (shaders + release)" >&2
	rm -rf "$dest"; mkdir -p "$dest"
	git -C "$AB_ROOT" archive "$commit" | tar -x -C "$dest" || ab_die "cannot unpack $commit"
	(cd "$dest" && timeout "$AB_BUILD_TIMEOUT_S" mise run shaders) || ab_die "shader build failed for $commit"
	(cd "$dest" && mkdir -p build && timeout "$AB_BUILD_TIMEOUT_S" odin build src -out:build/ternshift -o:speed -lto:thin -microarch:"$(. "$AB_ROOT/scripts/lib/microarch.sh"; native_microarch)" -no-bounds-check \
		"-define:TERNSHIFT_BUILD_COMMIT=$commit" "-define:TERNSHIFT_BUILD_GIT_DIRTY=false" \
		"-define:TERNSHIFT_BUILD_FLAGS=$AB_BUILD_FLAGS") || ab_die "release build failed for $commit"
	printf '%s\n' "$commit" >"$dest/.ab-built"
}

# ab_resolve_tracy BIN -> sets ARM_TRACY. Only an arm that ab built from a commit
# with src/tracy gets a Tracy build; it uses the client library of this checkout.
ab_resolve_tracy() {
	local dest=${1%/build/ternshift}
	ARM_TRACY=
	[ -f "$dest/.ab-built" ] && [ -d "$dest/src/tracy" ] || return 0
	ARM_TRACY=$dest/build/ternshift-tracy
	[ ! -x "$ARM_TRACY" ] || return 0
	"$AB_ROOT/scripts/tracy-lib" >&2 || ab_die "cannot build the Tracy tools"
	ln -sfn "$AB_ROOT/build/tracy" "$dest/build/tracy"
	local commit; commit=$(cat "$dest/.ab-built")
	(cd "$dest" && timeout "$AB_BUILD_TIMEOUT_S" odin build src -out:build/ternshift-tracy -o:speed -lto:thin -microarch:"$(. "$AB_ROOT/scripts/lib/microarch.sh"; native_microarch)" -no-bounds-check \
		-define:TERNSHIFT_TRACY=true "-define:TERNSHIFT_BUILD_COMMIT=$commit" "-define:TERNSHIFT_BUILD_GIT_DIRTY=false" \
		"-define:TERNSHIFT_BUILD_FLAGS=$AB_BUILD_FLAGS") || ab_die "Tracy build failed for $commit"
}

# ---- one engine run -------------------------------------------------------------
ab_prepare_output() {
	local path
	mkdir -p "$AB_OUT" || return 1
	for path in builds runs kernel.log ab-result.json ab-report.md; do
		if [ -e "$AB_OUT/$path" ] || [ -L "$AB_OUT/$path" ]; then
			AB_OUT=$(mktemp -d "$AB_OUT/run.XXXXXXXX") || return 1
			break
		fi
	done
	AB_CACHE_ROOT=$(mktemp -d "$AB_OUT/cache.XXXXXXXX") || return 1
}

ab_arm_cache() { # ARM RESIDENCY
	local home=${AB_CACHE_ROOT:?}/$1
	local profiles=$home/ternshift/profiles
	rm -rf "$profiles" || return 1
	mkdir -p "$profiles" || return 1
	if [ "$2" = frozen ]; then
		cp "$AB_SEED_PROFILE" "$profiles/" || return 1
	fi
	printf '%s\n' "$home"
}

# ab_run_once ARM_INDEX CASE_JSON TAG TIMED PROFILE DECODE_TOKENS COOLDOWN [RECORD_FILE]
ab_run_once() {
	local arm_i=$1 case_json=$2 tag=$3 timed=$4 profile=$5 decode=$6 cooldown=$7 profile_reps=1
	local arm=${ARM_NAMES[$arm_i]} bin=${ARM_BINS[$arm_i]} shaders=${ARM_SHADERS[$arm_i]}
	local model nominal mode residency ctx key size mode_label
	model=$(jq -r .model <<<"$case_json"); nominal=$(jq -r .n <<<"$case_json")
	mode=$(jq -r .mode <<<"$case_json"); residency=$(jq -r .residency <<<"$case_json")
	key=$(jq -r .key <<<"$case_json"); size=$(jq -r .size <<<"$case_json")
	mode_label=$(jq -r .mode_label <<<"$case_json")
	ctx=$(jq -r .ctx <<<"$case_json")
	AB_COUNTER=$((AB_COUNTER + 1))
	local stem; stem=$(printf '%03d-%s' "$AB_COUNTER" "$tag")
	mkdir -p "$AB_OUT/runs"
	local temp_start=
	if [ "$cooldown" = true ]; then
		temp_start=$(ab_wait_cool) || return 1
	else
		temp_start=$(ab_temp_c "$AB_TEMP_PATH")
	fi
	local prompt_file prompt
	prompt_file=$(ab_prompt_file "$AB_OUT" "$model" "$nominal")
	prompt=$(cat "$prompt_file")
	local model_path=$AB_LFM; [ "$model" = qwen4 ] && model_path=$AB_QWEN
	local -a cmd=("$bin" run "$model_path" --device vk $(ab_high_priority "$bin")
		--threads "$AB_THREADS" --ctx "$ctx" --prompt "$prompt" --temp 0 --seed 1
		--max-tokens $((decode + 1)))
	case "$mode" in
	mtp2) cmd+=(--mtp 2) ;;
	mtp3) cmd+=(--mtp 3) ;;
	draft4) cmd+=(--draft 4) ;;
	esac
	if [ "$model" = qwen4 ] && [ -n "$AB_NGRAM" ]; then cmd+=(--ngram "$AB_NGRAM"); fi
	if [ "$model" = qwen4 ] && [ "$residency" = frozen ]; then cmd+=(--freeze-residency); fi
	local cache_home
	local -a envs=("TERNSHIFT_SHADER_DIR=$shaders")
	cache_home=$(ab_arm_cache "$arm" "$residency") || { AB_FAULT="cannot prepare cache for $arm"; return 1; }
	envs+=("MESA_SHADER_CACHE_DIR=$cache_home")
	envs+=("XDG_CACHE_HOME=$cache_home")
	if [ "$profile" = true ]; then
		envs+=("TERNSHIFT_TRACE_BIN=${ARM_TRACY_BINS[$arm_i]}" TRACE_SUMMARY=0)
		# bench has the zones bench.prefill and bench.decode, which leave out the load and the warm-up.
		cmd=("$bin" bench "$model_path" --device vk --threads "$AB_THREADS"
			--file "$prompt_file" --pp "$nominal" --tg "$decode" --reps "$profile_reps")
		if [ "$model" = qwen4 ] && [ -n "$AB_NGRAM" ]; then cmd+=(--ngram "$AB_NGRAM"); fi
		if [ "$model" = qwen4 ] && [ "$residency" = frozen ]; then cmd+=(--freeze-residency); fi
		cmd=(env -u MISE_ORIGINAL_CWD -u MISE_TASK_NAME "$AB_ROOT/scripts/trace" -o "$AB_OUT/runs/$stem.tracy" -- "${cmd[@]:1}")
	fi
	local radeontop_log=$AB_OUT/runs/$stem.radeontop.log top_pid=
	rm -f "$radeontop_log"
	if [ "$timed" = true ] && command -v radeontop >/dev/null 2>&1; then
		radeontop -d "$radeontop_log" -i 1 >/dev/null 2>&1 &
		top_pid=$!
	fi
	local started=$SECONDS
	(cd "$AB_ROOT" && env -u TERNSHIFT_NO_DISK_CACHE -u TERNSHIFT_FREEZE_RESIDENCY "${envs[@]}" "${cmd[@]}" \
		>"$AB_OUT/runs/$stem.out" 2>"$AB_OUT/runs/$stem.err") &
	local child=$!
	local rc=0
	while kill -0 "$child" 2>/dev/null; do
		ab_check_kernel || { AB_FAULT=${AB_FAULT:-kernel fault}; kill "$child" 2>/dev/null; break; }
		if [ $((SECONDS - started)) -gt "$AB_TIMEOUT_S" ]; then
			AB_FAULT="$stem exceeded ${AB_TIMEOUT_S}s"; kill "$child" 2>/dev/null; break
		fi
		sleep 1
	done
	wait "$child" 2>/dev/null; rc=$?
	[ -n "$top_pid" ] && { kill "$top_pid" 2>/dev/null; wait "$top_pid" 2>/dev/null; }
	local temp_end; temp_end=$(ab_temp_c "$AB_TEMP_PATH")
	local max_temp=$temp_start
	if [ -n "$temp_end" ]; then
		if [ -z "$max_temp" ] || [ "$temp_end" -gt "$max_temp" ]; then max_temp=$temp_end; fi
	fi
	local accepted=true throttled=false
	local gpu_json=null
	if [ -s "$radeontop_log" ]; then
		gpu_json=$(ab_parse_radeontop "$radeontop_log" "$AB_SET_SCLK" "$AB_SET_MCLK" "$max_temp" "$AB_COOL_TARGET_C")
		throttled=$(jq -r '.throttled // false' <<<"$gpu_json")
	fi
	local rates acceptance residency_json
	rates=$(ab_parse_rate "$AB_OUT/runs/$stem.err")
	local kernels_json=null trace_error=
	if [ "$profile" = true ]; then
		local summaries
		if summaries=$("$AB_ROOT/scripts/trace" --report "$AB_OUT/runs/$stem.tracy" summary --json \
			--within bench.prefill --within bench.decode) &&
			trace_error=$(jq -rs -L "$AB_LIB" 'include "ab"; ab_trace_error' <<<"$summaries"); then
			[ -n "$trace_error" ] || kernels_json=$(jq -cs -L "$AB_LIB" --argjson prefill "$((nominal * profile_reps))" \
				--argjson decode "$((decode * profile_reps))" 'include "ab";
				{prefill: (.[0] | ab_kernel_map($prefill)), decode: (.[1] | ab_kernel_map($decode))}' <<<"$summaries") ||
				trace_error="cannot make the kernel table"
		else
			trace_error="cannot read the trace"
		fi
	fi
	acceptance=$(ab_parse_acceptance "$AB_OUT/runs/$stem.err" "$mode")
	residency_json=$(ab_parse_residency "$AB_OUT/runs/$stem.err")
	jq -cn --arg case_key "$key" --arg model "$model" --argjson nominal "$nominal" \
		--arg size "$size" --arg mode "$mode" --arg mode_label "$mode_label" \
		--arg residency "$residency" --arg arm "$arm" --arg tag "$tag" \
		--argjson timed "$timed" --argjson instrumented "$profile" \
		--argjson accepted "$accepted" --argjson throttled "$throttled" \
		--arg temp_start "${temp_start:-}" --arg temp_end "${temp_end:-}" \
		--argjson rc "$rc" --argjson rates "$rates" --argjson acceptance "$acceptance" \
		--argjson residency_map "$residency_json" --argjson gpu "$gpu_json" \
		--argjson kernels "$kernels_json" --arg wall "$((SECONDS - started))" '
		{case_key: $case_key, model: $model, nominal: $nominal, size: $size, mode: $mode,
		 mode_label: $mode_label, residency: $residency, arm: $arm, tag: $tag, timed: $timed,
		 instrumented: $instrumented, accepted: $accepted, throttled: $throttled,
		 temp_start_c: (if $temp_start == "" then null else ($temp_start | tonumber) end),
		 temp_end_c: (if $temp_end == "" then null else ($temp_end | tonumber) end),
		 returncode: $rc, rates: $rates, acceptance: $acceptance,
		 residency_map: $residency_map, gpu: $gpu, kernels: $kernels,
		 wall_s: ($wall | tonumber)}' >>"${8:-$AB_OUT/runs/records.jsonl}" || { AB_FAULT="cannot write $stem record"; return 1; }
	if [ "$rc" != 0 ]; then AB_FAULT="$stem exited $rc (see runs/$stem.err)"; return 1; fi
	if [ -n "$trace_error" ]; then AB_FAULT="$stem: $trace_error"; return 1; fi
	if grep -qiE "$AB_FAULT_RE" "$AB_OUT/runs/$stem.err"; then
		AB_FAULT="$stem: GPU fault in engine output"; return 1
	fi
	local pp tg
	pp=$(jq -r '.prefill_tok_s // "?"' <<<"$rates"); tg=$(jq -r '.decode_tok_s // "?"' <<<"$rates")
	echo "$stem $arm $key: $pp pp / $tg tg tok/s (temp ${temp_start:-?}->${temp_end:-?} C)"
	return 0
}

ab_timed_attempts() {
	local case_json=$1 base=$2
	shift 2
	local pending=$AB_OUT/runs/pending.jsonl limit=1 attempt tag arm reason failed verify=false
	if [ "$#" = 2 ]; then limit=3; fi
	for ((attempt = 0; attempt <= limit; attempt++)); do
		tag=$base
		if ((attempt > 0)); then tag="$base-retry$attempt"; fi
		: >"$pending" || { AB_FAULT="cannot stage $tag"; return 1; }
		failed=false
		for arm in "$@"; do
			ab_run_once "$arm" "$case_json" "$tag" true false "$AB_DECODE_TOKENS" true "$pending" || { failed=true; break; }
		done
		reason=$(jq -sr -L "$AB_LIB" --argjson count "$#" --argjson verify "$verify" '
			include "ab";
			if length != $count then "incomplete run"
			elif any(.throttled) then "throttled"
			elif $verify and any(.gpu.throttled != false) then "missing clock data"
			elif any(.rates | ab_valid_rates | not) then "missing or invalid rates"
			elif $count == 2 and (ab_pair_matches | not) then "missing or different frozen maps"
			else "" end' "$pending") || { AB_FAULT="cannot verify $tag"; return 1; }
		if [ "$failed" = true ]; then reason=${AB_FAULT:-"$tag failed"}; AB_FAULT=$reason; fi
		jq -c --arg reason "$reason" 'if $reason == "" then . else .accepted = false | .rejection = $reason end' \
			"$pending" >>"$AB_OUT/runs/records.jsonl" || { AB_FAULT="cannot save $tag"; return 1; }
		rm -f "$pending"
		[ "$failed" = false ] || return 1
		[ -n "$reason" ] || return 0
		echo "  rejected $tag: $reason"
		if [ "$reason" = throttled ]; then verify=true; fi
		if [ "$#" = 2 ]; then set -- "$2" "$1"; fi
	done
	AB_FAULT="$base: $reason after $limit retries"
	return 1
}

ab_timed_case() { # CASE_JSON -> runs all reps for all arms, alternating order
	local case_json=$1
	local reps key; reps=$(jq -r .reps <<<"$case_json"); key=$(jq -r .key <<<"$case_json")
	local rep i order tag paired=false
	if [ "${#ARM_NAMES[@]}" = 2 ] && jq -e '.model == "qwen4" and .residency == "frozen"' <<<"$case_json" >/dev/null; then
		paired=true
	fi
	for ((rep = 1; rep <= reps; rep++)); do
		if [ $((rep % 2)) -eq 1 ]; then order=("${!ARM_NAMES[@]}")
		else order=(); for ((i = ${#ARM_NAMES[@]} - 1; i >= 0; i--)); do order+=("$i"); done; fi
		tag="$key r$rep"
		if [ "$paired" = true ]; then
			ab_timed_attempts "$case_json" "$tag" "${order[@]}" || return 1
		else
			for i in "${order[@]}"; do
				ab_timed_attempts "$case_json" "$tag" "$i" || return 1
			done
		fi
	done
	return 0
}

ab_warmups() { # CASES_JSON
	local cases_json=$1 seen=" " c model residency i warm_case
	while IFS=$'\t' read -r model residency; do
		case "$seen" in *" $model/$residency "*) continue ;; esac
		seen="$seen$model/$residency "
		warm_case=$(jq -cn --arg m "$model" --arg r "$residency" '
			{n: 1024, size: "1K", ctx: 1792, model: $m, mode: "plain", mode_label: "plain",
			 residency: $r, reps: 1, informational: false,
			 key: "\($m) 1K plain \($r)"}')
		for i in "${!ARM_NAMES[@]}"; do
			ab_run_once "$i" "$warm_case" "warmup $model $residency" false false 8 false || return 1
		done
	done < <(jq -r '.[] | [.model, .residency] | @tsv' <<<"$cases_json")
	return 0
}

ab_seed_residency() { # reference arm index
	local i=$1
	AB_COUNTER=$((AB_COUNTER + 1))
	local stem; stem=$(printf '%03d-residency-seed' "$AB_COUNTER")
	local seed_home=${AB_CACHE_ROOT:?}/residency-seed
	mkdir "$seed_home" || { AB_FAULT="cannot create seed cache"; return 1; }
	local prompt; prompt=$(cat "$(ab_prompt_file "$AB_OUT" qwen4 2048)")
	local -a cmd=("${ARM_BINS[$i]}" run "$AB_QWEN" --device vk $(ab_high_priority "${ARM_BINS[$i]}")
		--threads "$AB_THREADS" --ctx 3392 --prompt "$prompt" --temp 0 --seed 1
		--max-tokens $((AB_DECODE_TOKENS + 1)))
	[ -n "$AB_NGRAM" ] && cmd+=(--ngram "$AB_NGRAM")
	(cd "$AB_ROOT" && env -u TERNSHIFT_NO_DISK_CACHE -u TERNSHIFT_FREEZE_RESIDENCY \
		"TERNSHIFT_SHADER_DIR=${ARM_SHADERS[$i]}" "XDG_CACHE_HOME=$seed_home" \
		"MESA_SHADER_CACHE_DIR=$seed_home" \
		"${cmd[@]}" >"$AB_OUT/runs/$stem.out" 2>"$AB_OUT/runs/$stem.err") &
	local child=$! started=$SECONDS
	while kill -0 "$child" 2>/dev/null; do
		ab_check_kernel || { kill "$child" 2>/dev/null; break; }
		[ $((SECONDS - started)) -gt "$AB_TIMEOUT_S" ] && { AB_FAULT="residency seed run timed out"; kill "$child" 2>/dev/null; break; }
		sleep 1
	done
	wait "$child" 2>/dev/null; local rc=$?
	[ "$rc" = 0 ] || { AB_FAULT="residency seed run exited $rc (see runs/$stem.err)"; return 1; }
	local prof; prof=$(ls "$seed_home"/ternshift/profiles/*.tsprof 2>/dev/null | head -n1)
	[ -n "$prof" ] || { AB_FAULT="residency seed run produced no .tsprof profile"; return 1; }
	AB_SEED_PROFILE=$prof
	echo "residency seed: $(basename "$prof") ($(stat -c%s "$prof") bytes)"
	return 0
}

# ---- suite ----------------------------------------------------------------------
ab_execute() { # SUITE_LABEL REFERENCE_LABEL CANDIDATE_LABEL CASES_JSON SEED_NEEDED
	local suite=$1 ref_label=$2 cand_label=$3 cases_json=$4 seed=$5
	mkdir -p "$AB_OUT/runs"
	: >"$AB_OUT/runs/records.jsonl"
	AB_COUNTER=0; AB_FAULT=; AB_SEED_PROFILE=
	AB_TEMP_PATH=$(ab_find_edge_temp)
	ab_read_clocks "$AB_TEMP_PATH"
	local aborted= started=$SECONDS
	ab_guard_start
	# warm the page cache for every shard before any timed run
	{
		ab_shards "$AB_LFM"; ab_shards "$AB_QWEN"
		if [ -n "$AB_NGRAM" ]; then printf '%s\n' "$AB_NGRAM"; fi
	} |
		while IFS= read -r f; do cat "$f" >/dev/null 2>&1; done
	echo "page cache warmed for all shards"
	if [ "$seed" = true ]; then ab_seed_residency 0 || aborted=$AB_FAULT; fi
	if [ -z "$aborted" ]; then ab_warmups "$cases_json" || aborted=$AB_FAULT; fi
	local ci case_json
	if [ -z "$aborted" ]; then
		for ((ci = 0; ci < $(jq 'length' <<<"$cases_json"); ci++)); do
			case_json=$(jq -c ".[$ci]" <<<"$cases_json")
			ab_timed_case "$case_json" || { aborted=$AB_FAULT; break; }
		done
	fi
	# automatic-residency absolute number (informational, A/B only)
	if [ -z "$aborted" ]; then
		local auto; auto=$(ab_auto_case_json)
		ab_timed_case "$auto" || aborted=$AB_FAULT
	fi
	# per-kernel breakdown: one instrumented run per arm, 2K per model (A/B only)
	if [ -z "$aborted" ] && { [ -z "${ARM_TRACY_BINS[0]:-}" ] || [ -z "${ARM_TRACY_BINS[1]:-}" ]; }; then
		echo "kernel tables skipped: an arm has no Tracy build"
	elif [ -z "$aborted" ]; then
		local model residency pcase i
		for model in lfm3 qwen4; do
			residency=auto; [ "$model" = qwen4 ] && residency=frozen
			pcase=$(jq -cn --arg m "$model" --arg r "$residency" '
				{n: 2048, size: "2K", ctx: 3392, model: $m, mode: "plain", mode_label: "plain",
				 residency: $r, reps: 1, informational: false,
				 key: "\($m) 2K plain \($r)"}')
			for i in "${!ARM_NAMES[@]}"; do
				ab_run_once "$i" "$pcase" "$model trace" false true "$AB_DECODE_TOKENS" true || { aborted=$AB_FAULT; break 2; }
			done
		done
	fi
	ab_guard_stop
	# assemble results
	local all_cases=$cases_json
	all_cases=$(jq -c --argjson auto "[$(ab_auto_case_json)]" '. + $auto' <<<"$cases_json")
	if [ "$cand_label" = null ]; then cand_label=null; fi
	jq -n -L "$AB_LIB" --slurpfile records "$AB_OUT/runs/records.jsonl" --argjson cases "$all_cases" \
		--arg suite "$suite" --argjson reps "$AB_REPS" --argjson decode "$AB_DECODE_TOKENS" \
		--argjson threads "$AB_THREADS" --arg ref "$ref_label" --arg cand "$cand_label" \
		--arg aborted "${aborted:-null}" --arg generated "$(date -u +%FT%TZ)" '
		include "ab";
		{tool: "scripts/ab", suite: $suite,
		 build_flags: "-o:speed -lto:thin -microarch:native -no-bounds-check", prio: "high",
		 reps: $reps, decode_tokens: $decode, threads: $threads, generated_utc: $generated,
		 reference: {label: $ref},
		 candidate: (if $cand == "null" then null else {label: $cand} end),
		 comparisons: (if $cand == "null" then [] else ({cases: $cases} | ab_comparisons($records)) end),
		 reference_gpu: ($records | ab_gpu_summary("reference")),
		 candidate_gpu: ($records | ab_gpu_summary("candidate")),
		 residency: (if $cand == "null" then null else ($records | ab_residency) end),
		 kernels: (if $cand == "null" then {} else ab_kernel_diffs($records) end),
		 aborted: (if $aborted == "null" then null else $aborted end),
		 runs: $records}' >"$AB_OUT/ab-result.json"
	ab_render_report "$AB_OUT/ab-result.json" >"$AB_OUT/ab-report.md"
	echo "report: $AB_OUT/ab-report.md (wall $(( (SECONDS - started) / 60 )) min)"
	AB_RESULT_JSON=$AB_OUT/ab-result.json
	[ -z "$aborted" ] || return 2
	# exit 1 when any REGRESSION flag or a residency mismatch is present
	jq -e '
		([.comparisons[] | select(.regression and (.informational | not))] | length > 0)
		or ((.residency != null) and (.residency.reference.runs_with_map > 0) and (.residency.match | not))
	' "$AB_OUT/ab-result.json" >/dev/null && return 1
	return 0
}

# ---- markdown report -------------------------------------------------------------
ab_render_report() { # RESULT_JSON -> stdout
	local res=$1
	local ref cand suite reps decode threads aborted
	ref=$(jq -r .reference.label <<<"$(cat "$res")")
	cand=$(jq -r '.candidate.label // empty' "$res")
	suite=$(jq -r .suite "$res"); reps=$(jq -r .reps "$res")
	decode=$(jq -r .decode_tokens "$res"); threads=$(jq -r .threads "$res")
	aborted=$(jq -r '.aborted // empty' "$res")
	echo "# ternshift A/B — \`$ref\` vs \`$cand\`"
	echo
	echo "Suite: $suite | priority: high | build: \`-o:speed -lto:thin -microarch:native -no-bounds-check\` | reps: $reps | decode tokens/run: $decode | page cache: warmed (all shards read before timed runs)"
	echo "Prefill is read from the plain-mode runs; decode is labelled by mode. REGRESSION = candidate worse by more than max(2%, 2x pooled spread)."
	[ -n "$aborted" ] && echo && echo "**ABORTED:** $aborted"
	jq -r -L "$AB_LIB" '
		include "ab";
		([.comparisons[] | select(.reference_median)] 
		 | map(100 * ((.reference_spread + .candidate_spread) / 2) / .reference_median) | max // null) as $worst
		| if $worst != null then "Noise floor (worst pooled half-range spread): \($worst | ab_fmt(2))% of median. Spreads below are (max-min)/2 across reps." else empty end' "$res"
	echo
	echo "| case | metric | reference | candidate | Δ% | flag | acceptance (ref → cand) |"
	echo "|---|---|---:|---:|---:|---|---|"
	jq -r -L "$AB_LIB" '
		include "ab";
		def acc_text($c; $side):
		  ($c.acceptance[$side]) as $a
		  | if $a == null or $a.acceptance_rate == null then "—"
		    else ("\($a.acceptance_rate * 100 | ab_fmt(0))%"
		          + (if $a.accepted_per_round != null then ", \($a.accepted_per_round | ab_fmt(2))/round" else "" end)) end;
		.comparisons[] as $c
		| (if $c.regression and ($c.informational | not) then "REGRESSION"
		   elif $c.informational then "info" else "ok" end) as $flag
		| [ $c.key,
		    ($c.metric | sub("_tok_s$"; "")),
		    ("\($c.reference_median | ab_fmt(1)) ± \($c.reference_spread | ab_fmt(1))"),
		    ("\($c.candidate_median | ab_fmt(1)) ± \($c.candidate_spread | ab_fmt(1))"),
		    ($c.delta_pct | ab_fmt(1)),
		    $flag,
		    "\(acc_text($c; "reference")) → \(acc_text($c; "candidate"))" ]
		| "| " + join(" | ") + " |"' "$res"
	# GPU aggregates
	if jq -e '.reference_gpu or .candidate_gpu' "$res" >/dev/null; then
		echo
		echo "GPU (radeontop per timed run, arm aggregates):"
		echo "| arm | mean busy % | sclk min/mean GHz | mclk min/mean GHz | peak VRAM MiB |"
		echo "|---|---:|---:|---:|---:|"
		jq -r -L "$AB_LIB" '
			include "ab"; [["reference", .reference_gpu], ["candidate", .candidate_gpu]][] as [$name, $g]
			| select($g != null)
			| "| \($name) | \($g.mean_busy_pct | ab_fmt(1)) | \($g.sclk_min_ghz | ab_fmt(2))/\($g.sclk_mean_ghz | ab_fmt(2)) | \($g.mclk_min_ghz | ab_fmt(2))/\($g.mclk_mean_ghz | ab_fmt(2)) | \($g.peak_vram_mib | ab_fmt(0)) |"' "$res"
	fi
	# residency evidence
	if jq -e '(.residency.reference.runs_with_map // 0) > 0 or (.residency.candidate.runs_with_map // 0) > 0' "$res" >/dev/null; then
		echo
		echo "Qwen4 frozen residency (verified per accepted timed pair):"
		jq -r '
			.residency as $r
			| (["reference", "candidate"][] as $name
			   | "- \($name): \((if ($r[$name].maps | length) == 0 then "no map line seen" else ($r[$name].maps | map("\(.[0]) slabs, map \(.[1])") | join("; ")) end)) (\($r[$name].runs_with_map) runs)"),
			  "- arms identical: \(if $r.match then "yes" else "**NO — comparison invalid**" end)"' "$res"
	fi
	# per-kernel tables
	local model phase
	for model in lfm3 qwen4; do
		for phase in prefill decode; do
			if jq -e ".kernels.$model.$phase | length > 0" "$res" >/dev/null 2>&1; then
				echo
				echo "Per-kernel $model $phase (ms/token, candidate - reference, instrumented 2K run):"
				echo "| kernel | reference | candidate | Δ ms/token |"
				echo "|---|---:|---:|---:|"
				jq -r -L "$AB_LIB" --arg m "$model" --arg p "$phase" '
					include "ab";
					.kernels[$m][$p][]
					| "| \(.kernel) | \(.reference_ms_per_token | ab_fmt(3)) | \(.candidate_ms_per_token | ab_fmt(3)) | \(if .diff_ms_per_token == null then "new/removed" else (.diff_ms_per_token | ab_fmt(3)) end) |"' "$res"
			fi
		done
	done
	echo
	local verdict="no REGRESSION flags"
	jq -e '[.comparisons[] | select(.regression and (.informational | not))] | length > 0' "$res" >/dev/null && verdict="REGRESSION(S) present"
	echo "Verdict: $verdict."
}
