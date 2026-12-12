# shellcheck shell=bash
# llama.cpp server adapter for scripts/eval (bash + curl + jq). Sourced, not executed.
# `api ENDPOINT [JSON [TIMEOUT]]` talks to the server; the self-test replaces it with a stub.

LLAMA_TOP_LOGPROBS=256
LLAMA_MICROBATCH=64
LLAMA_SEED=1

api() {
	local endpoint=$1 payload=${2:-} timeout=${3:-900}
	if [ -n "$payload" ]; then
		curl -sS --fail --noproxy '*' -m "$timeout" -H 'Content-Type: application/json' -d "$payload" "$LLAMA_BASE$endpoint"
	else
		curl -sS --fail --noproxy '*' -m "$timeout" "$LLAMA_BASE$endpoint"
	fi
}

llama_tokenize() {
	api /tokenize "$(jq -cn --arg c "$1" '{content: $c, add_special: true, parse_special: true}')" | jq -c .tokens
}

# llama_choice_token_ids PROMPT PREFIX_JSON CHOICES_JSON -> JSON array of the one token each choice appends.
llama_choice_token_ids() {
	local prompt=$1 prefix=$2 choices=$3 targets='[]' choice joint
	while IFS= read -r choice; do
		joint=$(llama_tokenize "$prompt$choice")
		if ! jq -en --argjson j "$joint" --argjson p "$prefix" --argjson t "$targets" \
			'($j | length) == ($p | length) + 1 and $j[:-1] == $p and ($t | index([$j[-1]]) | not)' >/dev/null; then
			echo "llama-server choice '$choice' must append one distinct token without changing the prefix" >&2
			return 1
		fi
		targets=$(jq -cn --argjson j "$joint" --argjson t "$targets" '$t + [$j[-1]]')
	done < <(jq -r '.[]' <<<"$choices")
	echo "$targets"
}

# llama_choice_logprobs PAYLOAD_JSON TARGETS_JSON VOCAB -> {"logprobs": [...], "retry": bool}
llama_choice_logprobs() {
	local payload=$1 targets=$2 vocab=$3 limit scores retry=false
	llama_fetch_scores() {
		local response
		response=$(api /completion "$(jq -cn --argjson p "$payload" --argjson n "$1" '$p + {n_predict: 1, n_probs: $n, post_sampling_probs: false}')")
		jq -en --argjson r "$response" --argjson p "$payload" \
			'($r.truncated | not) and $r.tokens_evaluated == ($p.prompt | length)' >/dev/null || {
			echo "llama-server changed the scoring prompt" >&2
			return 1
		}
		jq -c '.completion_probabilities[0].top_logprobs | map({key: (.id | tostring), value: .logprob}) | from_entries' <<<"$response"
	}
	limit=$(jq -n --argjson v "$vocab" --argjson t "$LLAMA_TOP_LOGPROBS" '[$t, $v] | min')
	scores=$(llama_fetch_scores "$limit") || return 1
	if [ "$limit" -lt "$vocab" ] && jq -en --argjson s "$scores" --argjson t "$targets" 'any($t[]; $s[tostring] == null)' >/dev/null; then
		retry=true
		scores=$(llama_fetch_scores "$vocab") || return 1
	fi
	jq -cn --argjson s "$scores" --argjson t "$targets" --argjson retry "$retry" '
		[$t[] | $s[tostring]] as $v
		| if ($v | map(type == "number" and (isinfinite | not) and (isnan | not)) | all) then {logprobs: $v, retry: $retry}
		  else error("llama-server did not return a finite pre-sampling log probability for each choice") end'
}

# llama_run_request REQUEST_JSON CTX VOCAB -> result JSON (same fields as the ternshift infer-batch rows)
llama_run_request() {
	local request=$1 ctx=$2 vocab=$3 started id prompt prefix max_tokens payload result targets scored response
	started=$(date +%s.%N)
	id=$(jq -r .id <<<"$request")
	prompt=$(jq -r .prompt <<<"$request")
	prefix=$(llama_tokenize "$prompt")
	max_tokens=$(jq -r '.max_tokens // 1' <<<"$request")
	if ! jq -en --argjson p "$prefix" --argjson m "$max_tokens" --argjson c "$ctx" '($p | length) > 0 and ($p | length) + $m <= $c' >/dev/null; then
		echo "$id: prompt and output need $(jq -r 'length' <<<"$prefix") + $max_tokens tokens, context holds $ctx" >&2
		return 1
	fi
	payload=$(jq -cn --argjson p "$prefix" --argjson s "$LLAMA_SEED" \
		'{prompt: $p, cache_prompt: false, temperature: 0, samplers: ["temperature"], seed: $s, stop: ["<|im_end|>"]}')
	result=$(jq -cn --arg id "$id" --argjson n "$(jq length <<<"$prefix")" \
		'{id: $id, prompt_tokens: $n, generated_tokens: 0, text: "", logprobs: []}')
	if jq -e 'has("choices")' <<<"$request" >/dev/null; then
		targets=$(llama_choice_token_ids "$prompt" "$prefix" "$(jq -c .choices <<<"$request")") || return 1
		scored=$(llama_choice_logprobs "$payload" "$targets" "$vocab") || return 1
		result=$(jq -c --argjson s "$scored" '. + {logprobs: $s.logprobs, logprob_retry: $s.retry}' <<<"$result")
	else
		response=$(api /completion "$(jq -c --argjson m "$max_tokens" '. + {n_predict: $m}' <<<"$payload")")
		jq -en --argjson r "$response" --argjson p "$prefix" '($r.truncated | not) and $r.tokens_evaluated == ($p | length)' >/dev/null || {
			echo "$id: llama-server changed the generation prompt" >&2
			return 1
		}
		result=$(jq -c --argjson r "$response" '. + {text: $r.content, generated_tokens: $r.tokens_predicted}' <<<"$result")
	fi
	jq -c --argjson sec "$(awk -v a="$started" -v b="$(date +%s.%N)" 'BEGIN { printf "%.6f", b - a }')" '. + {seconds: $sec}' <<<"$result"
}

llama_port() {
	local port
	for _ in $(seq 1 50); do
		port=$((20000 + RANDOM % 20000))
		if ! (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
			echo "$port"
			return 0
		fi
	done
	return 1
}

llama_wait_ready() {
	local pid=$1 deadline=$((SECONDS + 180)) status
	while [ "$SECONDS" -lt "$deadline" ] && kill -0 "$pid" 2>/dev/null; do
		status=$(curl -s --noproxy '*' -m 1 "$LLAMA_BASE/health" 2>/dev/null | jq -r '.status? // empty' 2>/dev/null || true)
		[ "$status" = ok ] && return 0
		sleep 0.2
	done
	echo "llama-server did not become ready" >&2
	return 1
}

# run_llama_batch REQUESTS_FILE CTX -> prints header JSON line, then one result per request.
run_llama_batch() {
	local requests=$1 ctx=$2 port version commit threads started server_pid load_seconds model_json n_ctx n_vocab name
	threads=${THREADS:-8}
	port=$(llama_port) || return 1
	LLAMA_BASE="http://127.0.0.1:$port"
	version=$("$LLAMA_SERVER" --version 2>&1 | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//')
	commit=$(sed -n 's/.*\bcommit \([0-9a-f]\+\)\b.*/\1/p' <<<"$version" | head -n1)
	local -a cmd=("$LLAMA_SERVER" -m "$MODEL" -c "$ctx" -t "$threads" -tb "$threads" -dev Vulkan0 -ngl 99 -fit off -fa off
		-b "$LLAMA_MICROBATCH" -ub "$LLAMA_MICROBATCH" --no-warmup)
	[ -n "$NGRAM" ] && cmd+=(--ple "$NGRAM")
	[ "$LLAMA_CPU_MOE" -gt 0 ] && cmd+=(-ncmoe "$LLAMA_CPU_MOE")
	cmd+=(--host 127.0.0.1 --port "$port" --parallel 1 --no-cont-batching --no-context-shift --ctx-checkpoints 0 --cache-ram 0 --no-ui)
	started=$(date +%s.%N)
	"${cmd[@]}" >/dev/null &
	server_pid=$!
	trap 'kill "$server_pid" 2>/dev/null || true' EXIT
	llama_wait_ready "$server_pid" || return 1
	model_json=$(api /v1/models | jq -c '.data[0]')
	n_ctx=$(jq -r .meta.n_ctx <<<"$model_json")
	n_vocab=$(jq -r .meta.n_vocab <<<"$model_json")
	name=$(jq -r .id <<<"$model_json")
	load_seconds=$(awk -v a="$started" -v b="$(date +%s.%N)" 'BEGIN { printf "%.6f", b - a }')
	local results line
	results=$(mktemp)
	while IFS= read -r line; do
		llama_run_request "$line" "$n_ctx" "$n_vocab" >>"$results" || {
			kill "$server_pid" 2>/dev/null || true
			rm -f "$results"
			return 1
		}
	done <"$requests"
	kill "$server_pid" 2>/dev/null || true
	wait "$server_pid" 2>/dev/null || true
	trap - EXIT
	jq -cn --arg name "$name" --argjson ctx "$n_ctx" --argjson threads "$threads" --arg commit "$commit" --arg version "$version" \
		--argjson command "$(printf '%s\n' "${cmd[@]}" | jq -R . | jq -cs .)" --argjson seed "$LLAMA_SEED" --argjson load "$load_seconds" \
		--argjson wall "$(awk -v a="$started" -v b="$(date +%s.%N)" 'BEGIN { printf "%.6f", b - a }')" \
		'{model_name: $name, ctx: $ctx, device: "vk", profile: "performance", threads: $threads,
		  build_commit: (if $commit == "" then null else $commit end), version: $version, command: $command,
		  seed: $seed, load_seconds: $load, wall_seconds: $wall}'
	cat "$results"
	rm -f "$results"
}
