package model

import "core:testing"
import vk "../vk"

@(test)
test_qwen4_diagnostic_row :: proc(t: ^testing.T) {
	nan := transmute(f32)u32(0x7fc00000)
	inf := transmute(f32)u32(0xff800000)
	values := [?]f32{1, 2, 3, nan, inf, 4}
	buffer := vk.Buffer{mapped = &values[0], size = size_of(values)}
	testing.expect_value(t, qwen4_first_nonfinite(qwen4_diagnostic_row(&buffer, 0, 2)), -1)
	testing.expect_value(t, qwen4_first_nonfinite(qwen4_diagnostic_row(&buffer, 1, 2)), 1)
	testing.expect_value(t, qwen4_first_nonfinite(qwen4_diagnostic_row(&buffer, 2, 2)), 0)
	buffer.size -= 1
	testing.expect(t, qwen4_diagnostic_row(&buffer, 2, 2) == nil)
	testing.expect(t, qwen4_diagnostic_row(&buffer, -1, 2) == nil)
	testing.expect(t, qwen4_diagnostic_row(&buffer, 0, 0) == nil)
	buffer.mapped = nil
	testing.expect(t, qwen4_diagnostic_row(&buffer, 0, 2) == nil)
}

@(test)
test_qwen4_diagnostic_offset :: proc(t: ^testing.T) {
	offset, ok := qwen4_diagnostic_offset(40, 24, 16, 1)
	testing.expect(t, ok)
	testing.expect_value(t, offset, u64(24))
	_, ok = qwen4_diagnostic_offset(39, 24, 16, 1)
	testing.expect(t, !ok)
	_, ok = qwen4_diagnostic_offset(40, 8, 16, 0)
	testing.expect(t, !ok)
	_, ok = qwen4_diagnostic_offset(40, 24, 16, -1)
	testing.expect(t, !ok)
	_, ok = qwen4_diagnostic_offset(40, 1<<63, 16, 2)
	testing.expect(t, !ok)
}
