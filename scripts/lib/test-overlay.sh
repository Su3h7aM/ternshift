#!/usr/bin/env bash
# Tests live in tests/, in the tree of src/ (tests/cli holds those of src itself).
# Odin compiles one directory as one package, and the tests read names that are
# private to a package. This writes the `odin -overlay` file that puts each test
# back beside its package, and prints the path of the file.
# Use: odin check src/cpu -no-entry-point -overlay:"$(scripts/lib/test-overlay.sh)"
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build
out=build/test-overlay.json
new=$(mktemp "$out.XXXXXX")
find tests -name '*_test.odin' | LC_ALL=C sort | awk '
	BEGIN { printf "{\"Replace\": {" }
	{
		source = $0
		sub(/^tests\//, "", source)
		sub(/^cli\//, "", source)
		printf "%s\n\t\"src/%s\": \"%s\"", (NR > 1 ? "," : ""), source, $0
	}
	END { print "\n}}" }' >"$new"
# Parallel runs share the file, so replace it in one step.
mv -f -- "$new" "$out"
echo "$out"
