package main

import "core:os"
import "core:strings"
import "core:testing"
import model "./model"
import "vk"

// Tests for the command-line parser and the session sizing helpers every
// subcommand builds on. Kept out of main.odin so that file stays the command
// surface alone.

@(test)
options_split_positional_and_named :: proc(t: ^testing.T) {
	allowed := []string{"prompt", "max-tokens", "temp"}
	options := options_parse(
		[]string{"model.gguf", "--prompt", "ola mundo", "--max-tokens=8", "--temp", "0.5"},
		allowed,
	)
	defer options_destroy(&options)

	testing.expect_value(t, len(options.positional), 1)
	testing.expect_value(t, options.positional[0], "model.gguf")
	testing.expect_value(t, option_string(&options, "prompt", ""), "ola mundo")
	testing.expect_value(t, option_int(&options, "max-tokens", 64), 8)
	testing.expect_value(t, option_int(&options, "threads", 8), 8)
	testing.expect(t, option_f32(&options, "temp", 1) == 0.5)
}

@(test)
options_flag_takes_no_value :: proc(t: ^testing.T) {
	allowed := []string{"device", "profile-vk"}
	options := options_parse([]string{"model.gguf", "--profile-vk", "--device", "vk"}, allowed)
	defer options_destroy(&options)

	testing.expect_value(t, len(options.positional), 1)
	testing.expect(t, option_flag(&options, "profile-vk"))
	testing.expect_value(t, option_string(&options, "device", "auto"), "vk")
}

@(test)
options_flag_explicit_value_is_parsed_as_a_bool :: proc(t: ^testing.T) {
	allowed := []string{"chat", "profile-vk"}
	cases := [?]struct {
		args: []string,
		chat: bool,
		vk:   bool,
	}{
		{[]string{"--chat"}, true, false},
		{[]string{"--chat=1"}, true, false},
		{[]string{"--chat=0", "--profile-vk"}, false, true},
		{[]string{"--chat=false", "--profile-vk=0"}, false, false},
		{[]string{"--chat=TRUE", "--profile-vk=on"}, true, true},
	}
	for c in cases {
		options := options_parse(c.args, allowed)
		defer options_destroy(&options)
		testing.expect_value(t, option_flag(&options, "chat"), c.chat)
		testing.expect_value(t, option_flag(&options, "profile-vk"), c.vk)
	}

	testing.expect_value(t, option_bool_value("chat", "no"), "0")
	testing.expect_value(t, option_bool_value("chat", "Yes"), "1")
}

@(test)
threads_option_rejects_out_of_range_counts :: proc(t: ^testing.T) {
	testing.expect(t, threads_in_range(0), "zero means the profile's own count")
	testing.expect(t, threads_in_range(1))
	testing.expect(t, threads_in_range(MAX_THREADS))
	testing.expect(t, !threads_in_range(-1), "a negative worker count is invalid")
	testing.expect(t, !threads_in_range(MAX_THREADS + 1), "a huge worker count is a typo")

	options := options_parse([]string{"model.gguf", "--threads", "6"}, []string{"threads"})
	defer options_destroy(&options)
	testing.expect_value(t, option_threads(&options), 6)
}

@(test)
options_profile_defaults_to_balanced :: proc(t: ^testing.T) {
	options := options_parse([]string{"model.gguf"}, []string{"profile"})
	defer options_destroy(&options)
	testing.expect_value(t, option_profile(&options), model.Execution_Profile.Balanced)

	options.named["profile"] = "performance"
	testing.expect_value(t, option_profile(&options), model.Execution_Profile.Performance)

	options.named["profile"] = "balanced"
	testing.expect_value(t, option_profile(&options), model.Execution_Profile.Balanced)
}

@(test)
options_quant_bench_accepts_its_documented_set :: proc(t: ^testing.T) {
	// The usage line promises these options; parsing them with the exact
	// QUANT_BENCH_OPTIONS set fails on any drift between the two.
	options := options_parse(
		[]string{
			"--device",
			"cpu",
			"--threads",
			"4",
			"--iters",
			"3",
			"--shape-rows",
			"512",
			"--shape-cols",
			"1024",
			"--expert-rows",
			"64",
			"--profile",
			"performance",
		},
		QUANT_BENCH_OPTIONS,
	)
	defer options_destroy(&options)

	testing.expect_value(t, len(options.positional), 0)
	testing.expect_value(t, option_device(&options), Device.Cpu)
	testing.expect_value(t, option_profile(&options), model.Execution_Profile.Performance)
	testing.expect_value(t, option_int(&options, "threads", 0), 4)
	testing.expect_value(t, option_int(&options, "iters", 20), 3)
	testing.expect_value(t, option_int(&options, "shape-rows", 4096), 512)
	testing.expect_value(t, option_int(&options, "shape-cols", 2048), 1024)
	testing.expect_value(t, option_int(&options, "expert-rows", 512), 64)
}

@(test)
session_prefill_chunk_leaves_row_sizing_to_vulkan :: proc(t: ^testing.T) {
	cpu: Session
	testing.expect_value(t, session_prefill_chunk(&cpu), PREFILL_CHUNK)

	engine := new(Lfm3_Vk_Engine)
	defer free(engine)
	vk_session := Session{engine = engine, exec_profile = .Balanced}
	testing.expect_value(t, session_prefill_chunk(&vk_session), PREFILL_CHUNK)

	vk_session.exec_profile = .Performance
	testing.expect_value(t, session_prefill_chunk(&vk_session), PREFILL_CHUNK)
}

@(test)
options_accuracy_accepts_exact_and_fast :: proc(t: ^testing.T) {
	defer {
		cli_accuracy = .Exact
	}

	exact := options_parse([]string{"model.gguf", "--accuracy", "exact"}, []string{})
	defer options_destroy(&exact)
	testing.expect_value(t, cli_accuracy, Accuracy.Exact)
	// `accuracy` is a global option, so a command does not have to list it.
	testing.expect_value(t, option_string(&exact, ACCURACY_OPTION, ""), "exact")

	fast := options_parse([]string{"model.gguf", "--accuracy=fast"}, []string{})
	defer options_destroy(&fast)
	testing.expect_value(t, cli_accuracy, Accuracy.Fast)

	// An absent option resets the process-wide selection to exact, so one
	// command cannot inherit the previous one's router.
	defaulted := options_parse([]string{"model.gguf"}, []string{})
	defer options_destroy(&defaulted)
	testing.expect_value(t, cli_accuracy, Accuracy.Exact)
}

@(test)
accuracy_parser_rejects_unknown_values :: proc(t: ^testing.T) {
	accuracy, ok := accuracy_parse("exact")
	testing.expect(t, ok)
	testing.expect_value(t, accuracy, Accuracy.Exact)

	accuracy, ok = accuracy_parse("fast")
	testing.expect(t, ok)
	testing.expect_value(t, accuracy, Accuracy.Fast)

	for value in ([]string{"", "FAST", "fastest", "0", "1"}) {
		_, known := accuracy_parse(value)
		testing.expectf(t, !known, "%q must not be accepted as an accuracy mode", value)
	}
}

@(test)
accuracy_is_limited_to_session_commands :: proc(t: ^testing.T) {
	for command in ([]string{"run", "dump-logits", "perplexity", "bench"}) {
		testing.expectf(t, command_accepts_accuracy(command), "%s opens a model session", command)
	}
	testing.expect(t, !command_accepts_accuracy("inspect"))
	testing.expect(t, !command_accepts_accuracy("quant-bench"))
	testing.expect(t, !command_accepts_accuracy("chat"), "chat is a run mode, not a subcommand")

	testing.expect(t, accuracy_argument_given([]string{"model.gguf", "--accuracy", "fast"}))
	testing.expect(t, accuracy_argument_given([]string{"--accuracy=fast"}))
	testing.expect(t, !accuracy_argument_given([]string{"model.gguf", "--profile", "performance"}))
}

@(test)
usage_help_formats_json_examples_and_lora_limits :: proc(t: ^testing.T) {
	file, file_err := os.create_temp_file("", "ternshift-help-*.txt")
	if !testing.expectf(t, file_err == nil, "create temp help file: %v", file_err) {
		return
	}
	path := strings.clone(os.name(file), context.temp_allocator)
	defer os.remove(path)

	usage(file)
	close_err := os.close(file)
	if !testing.expectf(t, close_err == nil, "close temp help file: %v", close_err) {
		return
	}
	raw, read_err := os.read_entire_file(path, context.temp_allocator)
	if !testing.expectf(t, read_err == nil, "read help: %v", read_err) {
		return
	}
	text := string(raw)
	testing.expect(t, !strings.contains(text, "%!("), "help contains a broken format marker")
	testing.expect(t, !strings.contains(text, "MISSING"), "help contains a broken format marker")
	testing.expect(t, strings.contains(text, `load/replace ({"path":"...","scale":1.0})`))
	testing.expect(t, strings.contains(text, `take {"model": "<id>"}`))
	testing.expect(t, strings.contains(text, "Vulkan Qwen4 supports 23 dense per-block targets"))
	testing.expect(t, strings.contains(text, "canonical rank-3 routed"))
	testing.expect(t, strings.contains(text, "nextn.hc_head_down/up"))
}

@(test)
options_vk_queue_defaults_to_compute_and_accepts_graphics :: proc(t: ^testing.T) {
	defer vk.set_default_queue_kind(.Compute)

	defaulted := options_parse([]string{"model.gguf"}, []string{})
	defer options_destroy(&defaulted)
	testing.expect_value(t, option_string(&defaulted, VK_QUEUE_OPTION, ""), "")

	graphics := options_parse([]string{"model.gguf", "--vk-queue", "graphics"}, []string{})
	defer options_destroy(&graphics)
	testing.expect_value(t, option_string(&graphics, VK_QUEUE_OPTION, ""), "graphics")

	compute := options_parse([]string{"model.gguf", "--vk-queue=compute"}, []string{})
	defer options_destroy(&compute)
	testing.expect_value(t, option_string(&compute, VK_QUEUE_OPTION, ""), "compute")

	testing.expect(t, command_accepts_vk_queue("serve"))
	testing.expect(t, command_accepts_vk_queue("quant-bench"))
	testing.expect(t, !command_accepts_vk_queue("devices"))
	testing.expect(t, !command_accepts_vk_queue("inspect"))
	testing.expect(t, vk_queue_argument_given([]string{"model.gguf", "--vk-queue", "graphics"}))
	testing.expect(t, vk_queue_argument_given([]string{"--vk-queue=compute"}))
	testing.expect(t, !vk_queue_argument_given([]string{"model.gguf", "--profile", "balanced"}))
}
