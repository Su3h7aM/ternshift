/*
Package gguf reads GGUF v2 and v3 model files into a parsed metadata and tensor
table, including split models and access to tensor payloads without mapping
them.

Layout
  - The header (magic, version, counts) is read with buffered sequential
    `pread`, so parsing never touches a tensor payload page, whether the shard
    is memory mapped or not.
  - `general.alignment` (default 32) aligns the payload of every shard, and each
    tensor `offset` is relative to that shard's own payload start.
  - Split models follow the `-NNNNN-of-MMMMM.gguf` convention; `split.no` is the
    zero based shard index and `split.count` the shard total. When present,
    `split.tensors.count` must equal the merged tensor total.
  - `open_split_with_companion` uses two supplied paths in shard order and
    validates their split metadata, the trunk tensor total, and the single
    tensor in the companion. The companion can have a different
    `split.tensors.count`, because one n-gram table serves every quantization
    of the trunk.
  - `open_metadata` opens only the first shard, also when the other shards or
    the companion are absent, for a caller that needs metadata and no tensors.

Ownership
The open procedures return a `File` that owns every shard mapping, file
descriptor, metadata string and tensor name. `close` releases all of it. Views
returned by `get_string`, `get_string_array`, `tensor_bytes` and the array
getters borrow the file and die with it.

Access modes
`.Mmap` maps a shard read-only and lazily (no `MAP_POPULATE`, and the kernel's
default readahead is kept). `.Cold_Fd` keeps the descriptor only, with no
mapping at all, reads through `pread` and disables readahead
(`POSIX_FADV_RANDOM`) because those reads are scattered. `.Auto` maps shard 0
and shards at or below 8 GiB, and opens larger shards cold, so a 20 GiB model
can be parsed inside a small RAM budget.

Platforms
Mapped mode requires a POSIX target (`linux`, `darwin`, the BSDs), which is what
`mmap_posix.odin` provides. The cold path uses only `os.read_at`, so a Windows
port needs nothing but a stub for the two mapping procedures.
*/
package gguf
