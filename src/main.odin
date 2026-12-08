package main

import "core:fmt"
import "core:testing"

main :: proc() {
	fmt.println("ternshift v0.1.0")
	fmt.println("Usage: ternshift <command>")
	fmt.println("Commands: help, version, bench")
}

@(test)
bootstrap_test :: proc(t: ^testing.T) {
	testing.expect(t, true)
}
