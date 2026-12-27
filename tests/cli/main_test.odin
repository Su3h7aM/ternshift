package main

import "core:testing"
import "vk"

// Tests for the command-line parser and the session sizing helpers every
// subcommand builds on. Kept out of main.odin so that file stays the command
// surface alone.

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
