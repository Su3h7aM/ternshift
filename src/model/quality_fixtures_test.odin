package model

import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"

// Quality fixtures are llama.cpp reference artifacts: saved logits, prompt token
// ids, the perplexity corpus and the logits summary. docs/baseline_metrics.md
// records which number each one pins down.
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
// testdata/baselines/. `tools/gen_baselines.sh` rebuilds both halves.
//
// A quality test that cannot find its reference has to say so. A bare `return`
// leaves the gate green while nothing was compared, which is how the fixtures
// went missing in the first place, so every positional skip goes through
// quality_fixtures_skip.

// QUALITY_FIXTURES_ENV names the cache directory that overrides the default.
QUALITY_FIXTURES_ENV :: "TERNSHIFT_BASELINES"

// QUALITY_FIXTURES_REQUIRE_ENV turns fixture skips into failures, so a release
// gate can insist that the quality tests really ran.
QUALITY_FIXTURES_REQUIRE_ENV :: "TERNSHIFT_REQUIRE_FIXTURES"

// QUALITY_FIXTURES_HINT is the fix printed with every skip.
QUALITY_FIXTURES_HINT :: "run tools/gen_baselines.sh"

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

// quality_fixtures_skip reports a quality test that cannot run because a
// reference artifact is absent. The skip is one visible line naming the artifact
// and the fix; TERNSHIFT_REQUIRE_FIXTURES=1 turns it into a failure for a gate
// that must not accept a skip.
quality_fixtures_skip :: proc(t: ^testing.T, label, path: string) {
	message := fmt.tprintf(
		"SKIPPED: %s: fixture missing at %s; %s",
		label,
		path,
		QUALITY_FIXTURES_HINT,
	)
	if os.get_env(QUALITY_FIXTURES_REQUIRE_ENV, context.temp_allocator) == "1" {
		testing.expectf(t, false, "%s", message)
		return
	}
	fmt.printfln("%s", message)
}

// --- fixture resolution ----------------------------------------------------

@(test)
test_quality_fixtures_cache_root :: proc(t: ^testing.T) {
	Case :: struct {
		override:       string,
		xdg_cache_home: string,
		home:           string,
		want:           string,
	}
	cases := [?]Case {
		{"/mnt/baselines", "/xdg", "/home/u", "/mnt/baselines"},
		{"", "/xdg", "/home/u", "/xdg/ternshift/baselines"},
		{"relative/dir", "/xdg", "/home/u", "/xdg/ternshift/baselines"},
		{"/mnt/baselines", "relative/xdg", "", "/mnt/baselines"},
		{"", "", "/home/u", "/home/u/.cache/ternshift/baselines"},
		{"", "relative/xdg", "/home/u", "/home/u/.cache/ternshift/baselines"},
		{"", "", "", QUALITY_FIXTURES_FALLBACK_DIR},
	}
	for c in cases {
		got := quality_fixtures_cache_root(c.override, c.xdg_cache_home, c.home, context.temp_allocator)
		testing.expectf(
			t,
			got == c.want,
			"override %q xdg %q home %q resolved to %q, want %q",
			c.override,
			c.xdg_cache_home,
			c.home,
			got,
			c.want,
		)
	}
}

// test_quality_fixtures_committed checks the half of the fixtures that lives in
// git, so a fresh checkout fails here instead of skipping every quality test.
@(test)
test_quality_fixtures_committed :: proc(t: ^testing.T) {
	text := [?]string {
		"ppl_corpus.txt",
		"tokens.txt",
		"logits_summary.txt",
	}
	for name in text {
		path := fmt.tprintf("%s/%s", QUALITY_FIXTURES_TESTDATA, name)
		testing.expectf(t, os.exists(path), "committed fixture missing at %s", path)
	}
	prompts := [?]string{"c1.txt", "c2.txt", "p1.txt", "p2.txt", "p3.txt", "p4.txt", "p5.txt"}
	for prompt in prompts {
		path := fmt.tprintf("%s/prompts/%s", QUALITY_FIXTURES_TESTDATA, prompt)
		testing.expectf(t, os.exists(path), "committed prompt missing at %s", path)
	}
}

// test_quality_fixtures_resolved_root checks that the resolved root is the
// joined form the test files build their paths from, without asserting on the
// machine-specific directory itself.
@(test)
test_quality_fixtures_resolved_root :: proc(t: ^testing.T) {
	root := quality_fixtures_root()
	if !testing.expectf(t, len(root) > 0, "the fixture root must never be empty") {
		return
	}
	logits := quality_fixtures_logits_dir()
	testing.expectf(t, logits == fmt.tprintf("%s/logits", root), "logits dir %q does not join root %q", logits, root)
	expect := fmt.tprintf("%s/qwen4_cpu_reference", root)
	expect_value := quality_fixtures_dir("qwen4_cpu_reference")
	defer delete(expect_value)
	testing.expectf(t, expect_value == expect, "joined dir %q, want %q", expect_value, expect)
	repeat := quality_fixtures_dir("qwen4_cpu_reference")
	defer delete(repeat)
	testing.expectf(t, repeat == expect_value, "the joined dir must be stable across calls")
}
