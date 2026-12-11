package modeldir

import "core:testing"

@(test)
test_join :: proc(t: ^testing.T) {
	testing.expect_value(t, join("", "a/b.gguf"), "")
	testing.expect_value(t, join("/models", "a/b.gguf"), "/models/a/b.gguf")
}
