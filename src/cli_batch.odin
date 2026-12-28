package main

import "core:encoding/json"
import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"
import gguf "./gguf"
import model "./model"
import tokenizer "./tokenizer"

BUILD_COMMIT :: #config(TERNSHIFT_BUILD_COMMIT, "")
BUILD_FLAGS :: #config(TERNSHIFT_BUILD_FLAGS, "")
BUILD_GIT_DIRTY :: #config(TERNSHIFT_BUILD_GIT_DIRTY, false)

@(private)
Batch_Request :: struct {
	id:          string,
	prompt:      string,
	choices:     []string,
	max_tokens:  int,
}

@(private)
Batch_Result :: struct {
	id:                string,
	prompt_tokens:     int,
	generated_tokens:  int,
	drafted_tokens:    int `json:"drafted_tokens,omitempty"`,
	accepted_drafts:   int `json:"accepted_drafts,omitempty"`,
	text:              string,
	logprobs:          []f64,
	seconds:           f64,
}

command_infer_batch :: proc(args: []string) {
	options := options_parse(args, []string{"file", "ctx", "threads", "device", "profile", "draft", "draft-model", DRAFT_STEPS_OPTION, NGRAM_OPTION, "cache-type-k", "cache-type-v"})
	defer options_destroy(&options)
	path := model_path(&options)
	request_path := option_string(&options, "file", "")
	requested_ctx := option_int(&options, "ctx", DEFAULT_CTX)
	if request_path == "" || requested_ctx <= 0 {
		fail("infer-batch needs --file and a positive --ctx")
	}
	drafts, draft_failure := parse_draft_count(&options, "draft", model.LFM3_VK_SPEC_MAX_M - 1)
	if draft_failure != "" {
		fail(draft_failure)
	}
	draft_path, use_dflash := options.named["draft-model"]
	if use_dflash && (draft_path == "" || drafts > 0) {
		fail("--draft-model requires a path and cannot be combined with --draft")
	}
	input, read_err := os.read_entire_file(request_path, context.allocator)
	if read_err != nil {
		fail(fmt.tprintf("cannot read %s: %v", request_path, read_err))
	}
	defer delete(input)
	remaining := string(input)
	if strings.trim_space(remaining) == "" {
		fail("infer-batch needs at least one request")
	}

	started := time.tick_now()
	cache_before: Maybe(u64)
	session, opened := open_session(
		path, requested_ctx, option_threads(&options), option_device(&options), option_profile(&options), false,
		cache_before_load = &cache_before, ngram_path = option_string(&options, NGRAM_OPTION, ""),
		options = session_options(&options), draft_path = draft_path,
	)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)
	spec: model.LFM3_Vk_Spec_State
	defer model.lfm3_vk_spec_destroy(&spec)
	if drafts > 0 {
		engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
		if !on_gpu {
			fail("--draft requires the LFM3 Vulkan backend")
		}
		window := max(model.NGRAM_MIN_WINDOW, session.ctx)
		vk_check(model.lfm3_vk_spec_init(&spec, &engine.exec, window, drafts), "initialize prompt lookup")
	}
	architecture, _ := gguf.get_string(session.file, "general.architecture")
	name, _ := gguf.get_string(session.file, "general.name")
	template, template_ok := chat_template_of(session)
	end_token := chat_end_token(template) if template_ok else CHAT_IM_END
	im_end, has_im_end := session.tokenizer.special_ids[end_token]
	if !has_im_end {
		im_end = -1
	}
	write_batch_json(struct {
		model_name:        string,
		architecture:     string,
		ctx:              int,
		device:           string,
		profile:          string,
		threads:          int,
		build_commit:     string,
		build_flags:      string,
		build_dirty:      bool,
		draft:            int,
		page_cache_bytes: Maybe(u64),
		load_seconds:     f64,
	}{
		name, architecture, session.ctx, session_device_name(session), session_profile_name(session),
		session.cpu_threads, BUILD_COMMIT, BUILD_FLAGS, BUILD_GIT_DIRTY, drafts, cache_before, seconds_since(started),
	})
	free_all(context.temp_allocator)

	first := true
	for line in strings.split_lines_iterator(&remaining) {
		if strings.trim_space(line) == "" {
			continue
		}
		request: Batch_Request
		if err := json.unmarshal(transmute([]u8)line, &request, allocator = context.temp_allocator); err != nil {
			fail(fmt.tprintf("invalid infer-batch request: %v", err))
		}
		scoring := len(request.choices) > 0
		if request.id == "" || request.prompt == "" ||
		   (scoring && (len(request.choices) < 2 || request.max_tokens != 0)) ||
		   (!scoring && request.max_tokens <= 0) {
			fail("each request needs an id, a prompt and either at least two choices or positive max_tokens")
		}
		if !first {
			session_reset(session)
		}
		first = false
		run_batch_request(session, request, im_end, &spec)
		free_all(context.temp_allocator)
	}
}

@(private)
run_batch_request :: proc(session: ^Session, request: Batch_Request, im_end: i32, spec: ^model.LFM3_Vk_Spec_State) {
	started := time.tick_now()
	ids, encode_err := tokenizer.encode(&session.tokenizer, request.prompt, true, context.temp_allocator)
	if encode_err != .None || len(ids) == 0 {
		fail(fmt.tprintf("%s: cannot tokenize prompt", request.id))
	}
	if len(ids) > session.ctx || request.max_tokens > session.ctx - len(ids) {
		fail(fmt.tprintf("%s: %d prompt tokens plus %d generated tokens exceed context %d",
			request.id, len(ids), request.max_tokens, session.ctx))
	}

	result := Batch_Result{id = request.id, prompt_tokens = len(ids)}
	if len(request.choices) > 0 {
		targets := make([]i32, len(request.choices), context.temp_allocator)
		for choice, index in request.choices {
			full, err := tokenizer.encode(
				&session.tokenizer, fmt.tprintf("%s%s", request.prompt, choice), true, context.temp_allocator,
			)
			target, ok := batch_choice_token(ids, full)
			if err != .None || !ok {
				fail(fmt.tprintf("%s: choice %q must append one token without changing the prefix", request.id, choice))
			}
			for previous in targets[:index] {
				if target == previous {
					fail(fmt.tprintf("%s: choices must tokenize to distinct tokens", request.id))
				}
			}
			targets[index] = target
		}
		result.logprobs = make([]f64, len(targets), context.temp_allocator)
		logits := prefill_tokens(session, ids, 0)
		if !batch_choice_logprobs(logits, targets, result.logprobs) {
			fail(fmt.tprintf("%s: cannot score choices from invalid logits", request.id))
		}
	} else {
		generated := make([]i32, request.max_tokens, context.temp_allocator)
		logits := prefill_tokens(session, ids, 0)
		next := argmax_token(logits)
		eos := session.tokenizer.config.eos_id
		if session.dflash.target != nil {
			drafted, accepted := session.dflash.drafted, session.dflash.accepted
			if next < 0 || int(next) >= session_vocab_size(session) {
				fail(fmt.tprintf("%s: invalid greedy token at step 0", request.id))
			}
			generated[0] = next
			result.generated_tokens = 1
			for next != eos && next != im_end && result.generated_tokens < len(generated) {
				written := session_dflash_round(session, next, generated[result.generated_tokens:], []i32{eos, im_end})
				if written == 0 {
					fail("DFlash verification failed")
				}
				result.generated_tokens += written
				next = generated[result.generated_tokens-1]
			}
			result.drafted_tokens = session.dflash.drafted-drafted
			result.accepted_drafts = session.dflash.accepted-accepted
		} else if spec.ready {
			engine := session.engine.(^Lfm3_Vk_Engine)
			if next < 0 || int(next) >= session_vocab_size(session) {
				fail(fmt.tprintf("%s: invalid greedy token at step 0", request.id))
			}
			generated[0] = next
			result.generated_tokens = 1
			if next != eos && next != im_end && len(generated) > 1 {
				written, stats, err := model.lfm3_vk_generate_speculative(
					&engine.exec, spec, ids, next, len(ids), generated[1:], eos, im_end,
				)
				vk_check(err, "verify prompt lookup")
				result.generated_tokens += written
				result.drafted_tokens = stats.drafted
				result.accepted_drafts = stats.accepted
			}
		} else {
			for step in 0 ..< request.max_tokens {
				if next < 0 || int(next) >= session_vocab_size(session) {
					fail(fmt.tprintf("%s: invalid greedy token at step %d", request.id, step))
				}
				generated[step] = next
				result.generated_tokens += 1
				if next == im_end || next == eos {
					break
				}
				if step + 1 < request.max_tokens {
					next = session_greedy_token(session, next, len(ids) + step)
				}
			}
		}
		text_tokens := result.generated_tokens
		if generated[text_tokens - 1] == eos || generated[text_tokens - 1] == im_end {
			text_tokens -= 1
		}
		text, err := tokenizer.decode(&session.tokenizer, generated[:text_tokens], context.temp_allocator)
		if err != .None {
			fail(fmt.tprintf("%s: cannot decode generated tokens", request.id))
		}
		result.text = text
	}
	result.seconds = seconds_since(started)
	write_batch_json(result)
}

@(private)
batch_choice_token :: proc(prompt, joint: []i32) -> (i32, bool) {
	if len(joint) != len(prompt) + 1 || !slice.equal(prompt, joint[:len(prompt)]) {
		return 0, false
	}
	return joint[len(prompt)], true
}

@(private)
batch_choice_logprobs :: proc(logits: []f32, targets: []i32, logprobs: []f64) -> bool {
	anchor := targets[0]
	loss := model.cross_entropy_loss(logits, anchor)
	if math.is_nan(loss) || math.is_inf(loss) {
		return false
	}
	for target, index in targets {
		if target < 0 || int(target) >= len(logits) {
			return false
		}
		value := f64(logits[target]) - f64(logits[anchor]) - loss
		if math.is_nan(value) || math.is_inf(value) {
			return false
		}
		logprobs[index] = value
	}
	return true
}

@(private)
write_batch_json :: proc(value: any) {
	payload, err := json.marshal(value, allocator = context.temp_allocator)
	if err != nil {
		fail(fmt.tprintf("cannot encode infer-batch result: %v", err))
	}
	fmt.println(string(payload))
}

// page_cache_bytes is the part of the model file that is in the page cache.
page_cache_bytes :: proc(file: ^gguf.File) -> Maybe(u64) {
	when ODIN_OS == .Linux {
		command := make([dynamic]string, 0, 6 + len(file.shards))
		defer delete(command)
		append(&command, "fincore", "--bytes", "--noheadings", "--output", "RES", "--")
		for shard in file.shards {
			append(&command, shard.path)
		}
		state, stdout, stderr, err := os.process_exec({command = command[:]}, context.allocator)
		defer delete(stdout)
		defer delete(stderr)
		if err != nil || !state.success {
			return nil
		}
		fields := strings.fields(string(stdout))
		defer delete(fields)
		if len(fields) != len(file.shards) {
			return nil
		}
		total: u64
		for field, index in fields {
			resident, ok := strconv.parse_u64(field)
			if !ok {
				return nil
			}
			total += min(resident, file.shards[index].size)
		}
		return total
	}
	return nil
}
