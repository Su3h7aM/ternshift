package vk

import "core:testing"

@(test)
test_fitq_gemv_batch_d_vk_parity :: proc(t: ^testing.T) {
	run_fitq_batch(t, {.FQ1P5, .FQ1P25, .FQ1, .FQ0P75, .FQ0P5}, {{64, 512, 64}, {208, 2048, 128}})
}
