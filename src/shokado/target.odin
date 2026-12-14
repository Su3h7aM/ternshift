package shokado

import "core:strconv"
import "core:strings"
import "link"

// Target selects the back end that link_spirv-style entry points generate for.
// More targets (AIR, DXIL, GLSL, WGSL) join as siblings of SPIRV.
Target :: enum u8 {
	SPIRV,
}

// Gen_Flag toggles optimization, default math policy and device features.
// The Vk_ flags state what the Vulkan device enables; lowering replaces each
// operation whose feature is absent.
Gen_Flag :: enum u32 {
	Opt,
	Math_Contract,
	Math_All,
	Vk_Scalar_Block_Layout,
	Vk_Integer_Dot_Product,
	Vk_Trinary_Minmax,
	Vk_Subgroup_Rotate,
	Vk_Mixed_Float_Dot_Product,
	Vk_Atomic_Float,
	Vk_Signed_Zero_Inf_Nan_Preserve,
	Vk_Float_Controls2,
	Vk_Maintenance4,
	Vk_Zero_Init_Workgroup_Memory,
	Vk_Expect_Assume,
}

Gen_Flags :: bit_set[Gen_Flag; u32]

// DEFAULT_FLAGS is what a build uses unless it says otherwise.
DEFAULT_FLAGS :: Gen_Flags{.Opt, .Math_Contract}

// Feature_Override binds one field of a feature. Module names the module that
// declares the feature and may be empty when the feature name is unambiguous
// among the inputs. Field is empty for a scalar or enum feature. The binding
// reaches every input module that uses the feature.
Feature_Override :: struct {
	module, feature, field, value: string,
}

// parse_feature_override reads "Feature.Field=Value" or
// "module::Feature.Field=Value". The strings alias text.
parse_feature_override :: proc(text: string) -> (override: Feature_Override, ok: bool) {
	equals := strings.index_byte(text, '=')
	if equals < 0 { return {}, false }
	key, value := text[:equals], text[equals + 1:]
	if separator := strings.index(key, "::"); separator >= 0 {
		override.module = key[:separator]
		key = key[separator + 2:]
		if override.module == "" { return {}, false }
	}
	if dot := strings.index_byte(key, '.'); dot >= 0 {
		override.feature, override.field = key[:dot], key[dot + 1:]
		if override.field == "" { return {}, false }
	} else {
		override.feature = key
	}
	if override.feature == "" { return {}, false }
	override.value = value
	return override, true
}

// Spirv_Options selects the Vulkan environment and device features.
// Environment is "vulkan1.2" (the default), "vulkan1.3" or "vulkan1.4".
Spirv_Options :: struct {
	environment: string,
	flags: Gen_Flags,
}

// Link_Options configures link_spirv. An empty entry selects the sole entry
// point of the linked modules. A zero locator places descriptors at set 0 and
// the declared binding.
Link_Options :: struct {
	target: Target,
	entry, export_name: string,
	environment: string,
	flags: Gen_Flags,
	features: []Feature_Override,
	locator: link.Binding_Locator,
}

// feature_value converts the text of an override into a linker value. "true"
// and "false" are booleans, integers and floats are numbers, and anything else
// names an enum member.
@(private)
feature_value :: proc(text: string) -> link.Feature_Value {
	switch text {
	case "true": return true
	case "false": return false
	}
	if number, ok := strconv.parse_i64(text); ok { return number }
	if number, ok := strconv.parse_u64(text); ok { return number }
	if strings.contains_any(text, ".eE") || strings.has_prefix(text, "-") {
		if number, ok := strconv.parse_f64(text); ok { return number }
	}
	return text
}
