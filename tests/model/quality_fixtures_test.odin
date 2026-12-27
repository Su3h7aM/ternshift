package model

import "core:fmt"
import "core:os"
import "core:strings"

// Quality fixtures are llama.cpp reference artifacts: saved logits, prompt token
// ids, the perplexity corpus and the logits summary.
//
// The large artifacts (0.5 to 1 MiB of saved logits per fixture) never live in
// git. They are read from a cache directory resolved in this order:
//
//  1. TERNSHIFT_BASELINES, an absolute directory
//  2. $XDG_CACHE_HOME/ternshift/baselines
//  3. $HOME/.cache/ternshift/baselines
//  4. /tmp/ternshift/baselines when no home directory is known
//
// The small artifacts (prompts, corpus, token ids, summary) are committed under
// testdata/baselines/. `scripts/baselines` rebuilds both halves.
//
// A quality test that cannot find its reference has to say so. A bare `return`
// leaves the gate green while nothing was compared, which is how the fixtures
// went missing in the first place, so every positional skip goes through
// quality_fixtures_skip.

// QUALITY_FIXTURES_ENV names the cache directory that overrides the default.
QUALITY_FIXTURES_ENV :: "TERNSHIFT_BASELINES"

// QUALITY_FIXTURES_TESTDATA is the committed half of the fixtures. `#directory`
// is resolved at compile time, so the path does not depend on the working
// directory the test binary is started from.
QUALITY_FIXTURES_TESTDATA :: #directory + "../../testdata/baselines"

// QUALITY_FIXTURES_FALLBACK_DIR is the last resort when neither the override,
// XDG_CACHE_HOME nor HOME names an absolute directory.
QUALITY_FIXTURES_FALLBACK_DIR :: "/tmp/ternshift/baselines"

// quality_fixtures_cache_root resolves a cache directory from the three inputs,
// the same way residency_profile_cache_dir does it for perf profiles. Relative
// paths are ignored, as the XDG spec requires.
quality_fixtures_cache_root :: proc(
	override, xdg_cache_home, home: string,
	allocator := context.allocator,
) -> string {
	if strings.has_prefix(override, "/") {
		return strings.clone(override, allocator)
	}
	if strings.has_prefix(xdg_cache_home, "/") {
		return fmt.aprintf("%s/ternshift/baselines", xdg_cache_home, allocator = allocator)
	}
	if strings.has_prefix(home, "/") {
		return fmt.aprintf("%s/.cache/ternshift/baselines", home, allocator = allocator)
	}
	return strings.clone(QUALITY_FIXTURES_FALLBACK_DIR, allocator)
}

// quality_fixtures_root is the resolved cache root, computed once per process.
quality_fixtures_root :: proc() -> string {
	@(static) root: string
	if root == "" {
		root = quality_fixtures_cache_root(
			os.get_env(QUALITY_FIXTURES_ENV, context.temp_allocator),
			os.get_env("XDG_CACHE_HOME", context.temp_allocator),
			os.get_env("HOME", context.temp_allocator),
		)
	}
	return root
}

// quality_fixtures_logits_dir holds one directory per saved-logits tag, as
// written by `llama-debug --save-logits --logits-output-dir`.
quality_fixtures_logits_dir :: proc() -> string {
	@(static) dir: string
	if dir == "" {
		dir = fmt.aprintf("%s/logits", quality_fixtures_root())
	}
	return dir
}

// quality_fixtures_dir joins the cache root with a subdirectory, such as the
// optional Qwen4 CPU-only logits mirror.
quality_fixtures_dir :: proc(name: string) -> string {
	return fmt.aprintf("%s/%s", quality_fixtures_root(), name)
}

// --- fixture resolution ----------------------------------------------------
