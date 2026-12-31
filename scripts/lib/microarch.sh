# shellcheck shell=bash
# native_microarch prints the name of this CPU for `odin build -microarch:`, or `native`.
# With `native`, Odin writes each feature that the CPU does not have into the bitcode. A
# system linker with a newer LLVM than Odin does not know some of these names, and prints
# thousands of "is not a recognized feature" lines in an LTO build. A CPU name gives the
# same code without the list. The name is safe only when this machine has all its features
# (a virtual machine can hide some), so compare the macros that clang defines for the two.
native_microarch() {
	local name missing
	name=$(clang -march=native -### -c -x c /dev/null 2>&1 | sed -n 's/.*"-target-cpu" "\([^"]*\)".*/\1/p') || name=
	if [ -n "$name" ]; then
		missing=$(LC_ALL=C comm -13 \
			<(clang -march=native -dM -E -x c /dev/null 2>/dev/null | LC_ALL=C sort) \
			<(clang "-march=$name" -dM -E -x c /dev/null 2>/dev/null | LC_ALL=C sort)) || missing=unknown
		# Odin has its own list of names, which can be older than the list of clang.
		if [ -z "$missing" ] && odin build . -microarch:"?" 2>&1 | grep -qw -- "$name"; then
			printf '%s\n' "$name"
			return
		fi
	fi
	echo native
}
