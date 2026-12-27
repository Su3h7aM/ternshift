/*
Package shokado compiles Bento shader source into SPIR-V. It is the root
facade over the compiler packages and the place a new code generation target
plugs in.

Pipeline:

	bento source --compile_sbc--> .sbc modules --link_spirv--> SPIR-V

compile_sbc parses, checks and emits one Bento module and serializes the IR as
`.sbc` bytes (package sbc). Imports are read from `.sbc` bytes passed by the
caller or from `<dir>/<module>.sbc` files. A module is named after the stem of
its source name, and its IR module ID derives from that name, so independently
compiled modules link without clashes.

link_spirv runs the whole back half on a set of `.sbc` modules:

 1. sbc.decode each module.
 2. link.link_modules resolves imports across modules and specializes one entry
    point, binding `Feature_Override`s to the features it names.
 3. link.optimize (when `.Opt` is set) inlines, removes dead code and simplifies.
    Global DCE renumbers functions, so the entry is looked up again afterwards.
 4. link.lower_for_target rewrites the operations the target environment
    lacks, such as trinary min/max, integer dot products and dynamic indexing
    of aggregates.
 5. link.build_entry_interface collects the reflection of the entry:
    resources, push constants, specialization constants and capabilities.
 6. spirv.emit_module writes the module. The result is checked for the SPIR-V
    magic number.

Upstream: this is an Odin port of https://github.com/shokado/shokado (MIT, see
COPYRIGHT), taken from version 0.1.1-alpha, commit 6eceee0bb121. std.bento is the
upstream std/std.bento. Stay close to the design and language of the original: to
bring in a feature or fix, read it there, port it and update the commit above.

Every returned slice and string belongs to the caller's allocator. Diagnostics
are formatted text and may be non-empty on success.

Targets: `Target` selects the back end. SPIRV is the only one today. A new
back end (AIR, DXIL, GLSL or WGSL) is a sibling package that consumes the
same specialized and lowered IR plus `ir.Entry_Interface`, one more `Target`
member, and one more `link_<target>` procedure that shares the decode, link,
specialize, optimize and reflection steps. Target-neutral options (`entry`,
`export_name`, `features`, `locator`, `Gen_Flags` for math and optimization)
stay in `Link_Options`.
*/
package shokado
