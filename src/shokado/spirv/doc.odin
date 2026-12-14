// Package spirv builds Vulkan SPIR-V modules from resolved Shokado IR.
// A Writer owns its sections and interned declarations until writer_destroy.
// The caller owns the independent word slice returned by assemble_module.
package spirv
