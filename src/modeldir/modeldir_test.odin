package modeldir

import "core:strings"
import "core:testing"

@(test)
test_every_model_is_pinned :: proc(t: ^testing.T) {
	for m in Model {
		e, ok := entry(m)
		if !testing.expectf(t, ok, "%v has no valid row in testdata/models.tsv", m) {
			continue
		}
		testing.expectf(t, len(e.revision) == 40 && len(e.sha256) == 64 && e.bytes > 0, "%v is not pinned: %v", m, e)
		testing.expectf(t, strings.count(e.repo, "/") == 1 && strings.has_suffix(e.file, ".gguf"), "%v: %v", m, e)
	}
	// The header plus one row per Model: a row no test can name is dead.
	manifest := MANIFEST
	testing.expect_value(t, strings.count(manifest, "\n"), len(Model) + 1)
}

@(test)
test_root :: proc(t: ^testing.T) {
	testing.expect_value(t, root("/models", "/xdg", "/home/u"), "/models")
	testing.expect_value(t, root("", "/xdg", "/home/u"), "/xdg/ternshift/models")
	testing.expect_value(t, root("", "relative", "/home/u"), "/home/u/.local/share/ternshift/models")
	testing.expect_value(t, root("", "", ""), "")
}
