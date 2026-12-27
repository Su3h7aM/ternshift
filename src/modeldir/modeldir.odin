// Package modeldir resolves the model files that integration tests read.
//
// Tests never hardcode a machine path. They name a file relative to the
// directory in the TERNSHIFT_MODEL_DIR environment variable, for example
// `LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Q4_K_S.gguf`, and skip when it is not there.
package modeldir

import "core:fmt"
import "core:os"
import "core:strings"

// ENV names the environment variable that holds the models root.
ENV :: "TERNSHIFT_MODEL_DIR"

// ENABLED turns the integration tests that load real models on. `mise run test
// --models` sets -define:TERNSHIFT_MODEL_TESTS=true; without it every such
// test skips before touching a model file.
ENABLED :: #config(TERNSHIFT_MODEL_TESTS, false)

// join builds `<root>/<relative>`. It returns "" when root is empty.
join :: proc(root, relative: string, allocator := context.temp_allocator) -> string {
	if root == "" {
		return ""
	}
	return fmt.aprintf("%s/%s", root, relative, allocator = allocator)
}

// resolve returns the path of `relative` under TERNSHIFT_MODEL_DIR, or "" when
// model tests are off, the variable is unset or the file is absent. In each
// case it prints a one-line SKIPPED message, and "" is the caller's signal to
// skip. The result lives on the temp allocator.
resolve :: proc(relative: string) -> string {
	if !ENABLED {
		fmt.printfln("SKIPPED: %s: model tests are off; run `mise run test --models`", relative)
		return ""
	}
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

// INKLING2_RELS lists where an Inkling-2-Mini trunk may sit under
// TERNSHIFT_MODEL_DIR: the Hugging Face `owner/repo` tree first, then the bare
// repo directory.
INKLING2_RELS :: [2]string{
	"ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf",
	"Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf",
}

// INKLING2_IQ2_S_RELS lists where the smaller IQ2_S Inkling-2-Mini trunk may
// sit, in the same order as INKLING2_RELS.
INKLING2_IQ2_S_RELS :: [2]string{
	"ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
	"Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
}

// INKLING2_DSPARK_RELS lists where the Inkling-2-Mini DSpark (DFlash) draft
// may sit, in the same order as INKLING2_RELS.
INKLING2_DSPARK_RELS :: [2]string{
	"ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf",
	"Inkling-2-Mini-GSQ-RCO-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf",
}

// D1_RELS and D1_MMPROJ_RELS locate the d1-2B decision model and its LFM3-VL
// projector under TERNSHIFT_MODEL_DIR.
D1_RELS :: [1]string{
	"d1-2B-GGUF/d1-2B-Q4_K_M.gguf",
}

D1_MMPROJ_RELS :: [1]string{
	"d1-2B-GGUF/mmproj-d1-2B-Q8_0.gguf",
}

// LFM3_AUDIO_RELS and LFM3_AUDIO_MMPROJ_RELS locate the LFM3-Audio-2B model and
// its audio projector under TERNSHIFT_MODEL_DIR.
LFM3_AUDIO_RELS :: [1]string{
	"LFM3-Audio-2B-GGUF/LFM3-Audio-2B-Q4_K_S.gguf",
}

LFM3_AUDIO_MMPROJ_RELS :: [1]string{
	"LFM3-Audio-2B-GGUF/mmproj-LFM3-Audio-2B-Q8_0.gguf",
}

// resolve_first returns the first of `candidates` present under
// TERNSHIFT_MODEL_DIR, or "" after one SKIPPED line naming the first
// candidate, like `resolve`.
resolve_first :: proc(candidates: []string) -> string {
	if len(candidates) == 0 {
		return ""
	}
	if ENABLED {
		root := os.get_env(ENV, context.temp_allocator)
		for relative in candidates {
			if path := join(root, relative); path != "" && os.exists(path) {
				return path
			}
		}
	}
	return resolve(candidates[0])
}

// find returns the first file under TERNSHIFT_MODEL_DIR, at most `depth`
// directories down, whose name has this prefix and suffix. It returns "" after
// one SKIPPED line, like `resolve`.
find :: proc(prefix, suffix: string, depth: int) -> string {
	if ENABLED {
		if root := os.get_env(ENV, context.temp_allocator); root != "" {
			if found := scan(root, prefix, suffix, depth); found != "" {
				return found
			}
		}
	}
	return resolve(fmt.tprintf("%s*%s", prefix, suffix))
}

@(private)
scan :: proc(dir, prefix, suffix: string, depth: int) -> string {
	entries, err := os.read_all_directory_by_path(dir, context.temp_allocator)
	if err != nil {
		return ""
	}
	for entry in entries {
		if entry.type == .Regular && strings.has_prefix(entry.name, prefix) && strings.has_suffix(entry.name, suffix) {
			return join(dir, entry.name)
		}
	}
	if depth > 0 {
		for entry in entries {
			if entry.type == .Directory {
				if found := scan(entry.fullpath, prefix, suffix, depth-1); found != "" {
					return found
				}
			}
		}
	}
	return ""
}

// inkling2_path resolves the Inkling-2-Mini GSQ-RCO IQ3_XXS trunk, or "" to skip.
inkling2_path :: proc() -> string {
	rels := INKLING2_RELS
	return resolve_first(rels[:])
}

// inkling2_iq2_s_path resolves the Inkling-2-Mini GSQ-RCO IQ2_S trunk, or "" to skip.
inkling2_iq2_s_path :: proc() -> string {
	rels := INKLING2_IQ2_S_RELS
	return resolve_first(rels[:])
}

// inkling2_dspark_path resolves the Inkling-2-Mini DSpark Q8_0 draft, or "" to skip.
inkling2_dspark_path :: proc() -> string {
	rels := INKLING2_DSPARK_RELS
	return resolve_first(rels[:])
}

// d1_path resolves the d1-2B decision model, or "" to skip.
d1_path :: proc() -> string {
	rels := D1_RELS
	return resolve_first(rels[:])
}

// d1_mmproj_path resolves the d1-2B mmproj projector, or "" to skip.
d1_mmproj_path :: proc() -> string {
	rels := D1_MMPROJ_RELS
	return resolve_first(rels[:])
}

// lfm3_audio_path resolves the LFM3-Audio-2B model, or "" to skip.
lfm3_audio_path :: proc() -> string {
	rels := LFM3_AUDIO_RELS
	return resolve_first(rels[:])
}

// lfm3_audio_mmproj_path resolves the LFM3-Audio-2B mmproj projector, or "" to
// skip.
lfm3_audio_mmproj_path :: proc() -> string {
	rels := LFM3_AUDIO_MMPROJ_RELS
	return resolve_first(rels[:])
}
