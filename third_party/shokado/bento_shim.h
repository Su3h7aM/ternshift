#ifndef TERNSHIFT_BENTO_SHIM_H
#define TERNSHIFT_BENTO_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Result buffer returned by ternshift_bento_* calls. Release with ternshift_bento_result_free.
typedef struct Ternshift_Bento_Result {
	int32_t  status;       // 0 = OK, non-zero = SKDStatus or negative wrapper error
	uint8_t* data;         // Output bytes (.sbc or SPIR-V binary) on success
	size_t   size;         // Output byte length
	char*    diagnostics;  // NUL-terminated compiler diagnostics (may be non-NULL even on OK)
} Ternshift_Bento_Result;

// Preloaded module bytecode passed to compile or link.
typedef struct Ternshift_Bento_Module_Bytes {
	const uint8_t* data;
	size_t         size;
} Ternshift_Bento_Module_Bytes;

// Feature field override: "<Feature>.<Field>=<Value>".
typedef struct Ternshift_Bento_Feature {
	const char* feature;
	const char* field;
	const char* value;
} Ternshift_Bento_Feature;

// Flags for SPIR-V generation matching Vulkan device capabilities.
typedef enum Ternshift_Bento_Gen_Flags {
	TERNSHIFT_BENTO_OPT                         = 1u << 0,
	TERNSHIFT_BENTO_MATH_CONTRACT               = 1u << 1,
	TERNSHIFT_BENTO_MATH_ALL                    = 1u << 2,
	TERNSHIFT_BENTO_VK_SCALAR_BLOCK_LAYOUT      = 1u << 3,
	TERNSHIFT_BENTO_VK_INTEGER_DOT_PRODUCT      = 1u << 4,
	TERNSHIFT_BENTO_VK_TRINARY_MINMAX           = 1u << 5,
	TERNSHIFT_BENTO_VK_SUBGROUP_ROTATE          = 1u << 6,
	TERNSHIFT_BENTO_VK_MIXED_FLOAT_DOT_PRODUCT  = 1u << 7,
	TERNSHIFT_BENTO_VK_ATOMIC_FLOAT             = 1u << 8,
	TERNSHIFT_BENTO_VK_SIGNED_ZERO_INF_NAN_PRESERVE = 1u << 9,
} Ternshift_Bento_Gen_Flags;

typedef struct Ternshift_Bento_Spirv_Options {
	const char*                    entry;        // Entry point name (NULL or "" -> "main")
	const char*                    environment;  // "vulkan1.2", "vulkan1.3", "vulkan1.4" (NULL -> "vulkan1.2")
	uint32_t                       flags;        // Bitmask of Ternshift_Bento_Gen_Flags
	const Ternshift_Bento_Feature* features;     // Optional feature instantiations
	size_t                         feature_count;
} Ternshift_Bento_Spirv_Options;

// Returns Shokado version string ("0.1.1-alpha").
const char* ternshift_bento_version(void);

// Compiles Bento source text into Shokado IR bytecode (.sbc).
// Imports are resolved first from `imports`, then as "<dir>/<module>.sbc" along `import_dirs`.
Ternshift_Bento_Result ternshift_bento_compile_sbc(
	const char*                         name,
	const char*                         source,
	size_t                              source_len,
	const Ternshift_Bento_Module_Bytes* imports,
	size_t                              import_count,
	const char* const*                  import_dirs,
	size_t                              import_dir_count);

// Links one or more .sbc modules, instantiates any feature overrides, optimizes, and generates SPIR-V.
Ternshift_Bento_Result ternshift_bento_link_spirv(
	const Ternshift_Bento_Module_Bytes*  modules,
	size_t                               module_count,
	const Ternshift_Bento_Spirv_Options* options);

// Releases memory owned by a Ternshift_Bento_Result and zeroes its fields.
void ternshift_bento_result_free(Ternshift_Bento_Result* result);

#ifdef __cplusplus
}
#endif

#endif
