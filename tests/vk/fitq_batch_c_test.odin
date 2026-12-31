package vk

import "core:testing"

@(test)
test_fitq_gemv_batch_c_vk_parity :: proc(t: ^testing.T) {
	run_fitq_batch(t, {.FQ5, .FQ5P5, .FQ6}, {{16, 128, 128}, {64, 512, 128}})
}
