// Package modeldir resolves the model files that integration tests read.
//
// Tests never hardcode a machine path. They name a file relative to the
// directory in the TERNSHIFT_MODEL_DIR environment variable, for example
// `LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Q4_K_S.gguf`, and skip when it is not there.
package modeldir

import "core:fmt"
import "core:os"

// ENV names the environment variable that holds the models root.
ENV :: "TERNSHIFT_MODEL_DIR"

// join builds `<root>/<relative>`. It returns "" when root is empty.
join :: proc(root, relative: string, allocator := context.temp_allocator) -> string {
	if root == "" {
		return ""
	}
	return fmt.aprintf("%s/%s", root, relative, allocator = allocator)
}

// resolve returns the path of `relative` under TERNSHIFT_MODEL_DIR, or "" when
// the variable is unset or the file is absent. In both cases it prints a
// one-line SKIPPED message, and "" is the caller's signal to skip. The result
// lives on the temp allocator.
resolve :: proc(relative: string) -> string {
	root := os.get_env(ENV, context.temp_allocator)
	if root == "" {
		fmt.printfln("SKIPPED: %s: set %s to the directory holding the model trees", relative, ENV)
		return ""
	}
	path := join(root, relative)
	if !os.exists(path) {
		fmt.printfln("SKIPPED: %s: not found under %s", relative, ENV)
		return ""
	}
	return path
}
