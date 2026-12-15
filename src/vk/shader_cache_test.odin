package vk

import "core:slice"
import "core:testing"

@(test)
shader_features_merge_by_feature_and_field :: proc(t: ^testing.T) {
	recipe := "shader.sbc\n--entry=main\n--feature=attn_core::KvSpec.Key=F16\n--feature=Other.Key=true\n"
	features, err := shader_features(recipe, {
		{"attn_core::KvSpec", "Key", "Q8_0"},
		{"attn_core::KvSpec", "Value", "F16"},
		{"attn_core::KvSpec", "Value", "Q4_0"},
	})
	testing.expect_value(t, err, Vk_Error.None)
	testing.expect(t, slice.equal(features, []Bento_Feature{
		{"attn_core::KvSpec", "Key", "Q8_0"},
		{"Other", "Key", "true"},
		{"attn_core::KvSpec", "Value", "Q4_0"},
	}))
}

@(test)
shader_feature_digest_tracks_effective_settings :: proc(t: ^testing.T) {
	key := Bento_Feature{"attn_core::KvSpec", "Key", "Q8_0"}
	value := Bento_Feature{"attn_core::KvSpec", "Value", "Q4_0"}
	merged, err := shader_features("--feature=attn_core::KvSpec.Key=F16", {key, value})
	testing.expect_value(t, err, Vk_Error.None)
	digest := shader_feature_digest("recipe", merged)
	testing.expect_value(t, len(digest), 64)
	testing.expect_value(t, digest, shader_feature_digest("recipe", {value, key}))
	testing.expect(t, digest != shader_feature_digest("other", merged))
	testing.expect(t, digest != shader_feature_digest("recipe", {key}))
	value.value = "Q8_0"
	testing.expect(t, digest != shader_feature_digest("recipe", {key, value}))
}

@(test)
precompiled_shader_rejects_features :: proc(t: ^testing.T) {
	shader, err := load_shader("vec_add.spv", extra_features = {{"Mode", "Scale", "true"}})
	defer destroy_shader(&shader)
	testing.expect_value(t, err, Vk_Error.Shader_Features_Unsupported)
}
