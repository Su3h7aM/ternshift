/*
Package sbc provides a deterministic, versioned binary serializer for
ir.Module. It is the on-disk form of a shokado module: encode writes it,
decode reads it back, and neither exposes Odin struct layout, padding or
pointers.

Binary format, little-endian throughout. Modules without requirements use
schema 3. Schema 4 adds requirements to the end of the exports section.

Header (16 bytes): magic "SKDO", u32 schema version, u32 section count,
u32 reserved (zero).

Section directory: one entry per section: u32 tag, u32 offset, u32 length,
u32 reserved (zero). Offsets are absolute from the start of the file and
sections are laid out in directory order with no gaps other than the
directory itself. Decoders validate every offset and length against the
input size and require all required sections before decoding any of them.

Sections (tag numbers are stable):

  1  meta       u32 module id
  2  names      u32 count, then per name u32 byte length + bytes
  3  spans      u32 count, then per span u32 file name id, u32 start,
				u32 end, u32 line, u32 column. File id 0 means no file.
  4  types      u32 count, then per type one wire tag byte and a
				tag-specific payload (see format.odin for tag numbers).
  5  constants  u32 count, plus u32 feature-expression count and the
				expressions themselves, encoded before the constants so
				expression references validate in order.
  6  globals    u32 count, then globals, features and imports records.
  7  functions  u32 count, then per function its header, values, operands,
				instructions, blocks, block parameters and edges.
				The block region's u8 uniformity scope follows its continue block id.
  8  exports    u32 count, then exports and entry point records.
				Schema 4 appends a u32 count and one record per requirement.
				Each record holds a u8 target tag and four u32 ids for the
				target, boolean constant, clause text and source span.

Handles are 1-based and preserved exactly: the nth record in a section is
handle n, and 0 means "none". Decoding rebuilds the module by interning
through the ir package, so ids written by encode round-trip unchanged and
invalid references are rejected with Invalid_Reference.

Float constants are stored as raw integer lanes, so values such as -0.0
and NaN payloads round-trip bit-exactly. Encoding is deterministic: the
same module always produces the same bytes.

The module arena owns all decoded data; call ir.module_destroy on the
returned module to release it. Because an ir.Module's arena allocator
points into the module itself, decode allocates the module shell on the
allocator's heap and returns a copy of it; the shell (one Module struct,
reachable as the returned module's allocator data) stays allocated for
the module's lifetime. Freeing it after module_destroy is the caller's
option, not required for correctness.
 */
package sbc
