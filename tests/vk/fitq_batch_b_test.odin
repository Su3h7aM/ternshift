package vk

import "core:testing"

@(test)
test_fitq_gemv_fq3p5_vk_parity :: proc(t: ^testing.T) {
	run_fitq_batch(t, {.FQ3P5}, {{32, 256, 128}, {64, 512, 128}, {16, 2048, 128}})
}

@(test)
test_fitq_gemv_fq4_vk_parity :: proc(t: ^testing.T) {
	run_fitq_batch(t, {.FQ4}, {{32, 256, 128}, {64, 512, 128}, {16, 2048, 128}})
}

@(test)
test_fitq_gemv_fq4p5_vk_parity :: proc(t: ^testing.T) {
	run_fitq_batch(t, {.FQ4P5}, {{32, 256, 128}, {64, 512, 128}, {16, 2048, 128}})
}
