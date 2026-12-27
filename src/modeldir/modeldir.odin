// Package modeldir resolves the model files that integration tests read.
//
// Tests never name a path. They ask for a `Model`, and testdata/models.tsv says
// which file of which Hugging Face repository and revision that is. The same
// manifest drives `mise run models fetch`, so whoever clones the repository gets
// the exact bytes the reference values were measured on.
package modeldir

import "core:fmt"
import "core:os"
import "core:reflect"
import "core:strconv"
import "core:strings"

// ENV names the environment variable that holds the models root. Without it the
// root is `$XDG_DATA_HOME/ternshift/models`, as in scripts/models.
ENV :: "TERNSHIFT_MODEL_DIR"

// ENABLED turns the integration tests that load real models on. `mise run test
// --models` sets -define:TERNSHIFT_MODEL_TESTS=true; without it every such
// test skips before touching a model file.
ENABLED :: #config(TERNSHIFT_MODEL_TESTS, false)

// Model names a row of testdata/models.tsv by its key.
Model :: enum {
	Lfm3,
	Lfm3_DFlash2,
	Lfm3_Lora,
	Minico,
	D1,
	D1_Mmproj,
	Lfm3_Audio,
	Lfm3_Audio_Mmproj,
	Qwen4,
	Qwen4_Lora,
	Qwen4_Ngram,
	Inkling2,
	Inkling2_IQ2_S,
	Inkling2_DSpark,
}

@(private)
MANIFEST: string : #load("../../testdata/models.tsv", string)

// Entry is one manifest row. Its strings live in the executable.
Entry :: struct {
	group, repo, revision, file, sha256: string,
	bytes: i64,
}

// entry returns the manifest row of `m`.
entry :: proc(m: Model) -> (e: Entry, ok: bool) {
	key := reflect.enum_string(m)
	manifest := MANIFEST
	for line in strings.split_lines_iterator(&manifest) {
		row := line
		name := strings.split_iterator(&row, "\t") or_continue
		if name != key {
			continue
		}
		e.group = strings.split_iterator(&row, "\t") or_return
		e.repo = strings.split_iterator(&row, "\t") or_return
		e.revision = strings.split_iterator(&row, "\t") or_return
		e.file = strings.split_iterator(&row, "\t") or_return
		e.bytes = strconv.parse_i64(strings.split_iterator(&row, "\t") or_return) or_return
		e.sha256 = strings.split_iterator(&row, "\t") or_return
		return e, true
	}
	return {}, false
}

// root returns the models directory, or "" when nothing names one.
@(private)
root :: proc(model_dir, xdg_data_home, home: string) -> string {
	switch {
	case model_dir != "":
		return model_dir
	case strings.has_prefix(xdg_data_home, "/"):
		return fmt.tprintf("%s/ternshift/models", xdg_data_home)
	case strings.has_prefix(home, "/"):
		return fmt.tprintf("%s/.local/share/ternshift/models", home)
	}
	return ""
}

// path returns the file of `m`, or "" when model tests are off, the file is
// absent, or it is another version than the pinned one, whose reference values
// would not match. In each case it prints a one-line SKIPPED message, and "" is
// the caller's signal to skip. The result lives on the temp allocator.
path :: proc(m: Model) -> string {
	if !ENABLED {
		fmt.printfln("SKIPPED: %v: model tests are off; run `mise run test --models`", m)
		return ""
	}
	e, ok := entry(m)
	if !ok {
		fmt.printfln("SKIPPED: %v: not in testdata/models.tsv", m)
		return ""
	}
	dir := root(
		os.get_env(ENV, context.temp_allocator),
		os.get_env("XDG_DATA_HOME", context.temp_allocator),
		os.get_env("HOME", context.temp_allocator),
	)
	found := fmt.tprintf("%s/%s/%s", dir, e.repo, e.file)
	info, err := os.stat(found, context.temp_allocator)
	if err != nil {
		fmt.printfln("SKIPPED: %v: %s is missing; run `mise run models fetch %v`", m, found, m)
		return ""
	}
	if info.size != e.bytes {
		fmt.printfln("SKIPPED: %v: %s is not the pinned version (%d bytes, want %d)", m, found, info.size, e.bytes)
		return ""
	}
	return found
}
