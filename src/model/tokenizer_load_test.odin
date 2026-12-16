package model

import "core:testing"
import tokenizer "../tokenizer"

@(test)
tokenizer_pre_settings_maps_inkling2_to_the_gpt4o_split :: proc(t: ^testing.T) {
	kind, ignore_merges, ok := tokenizer_pre_settings("inkling2")
	testing.expect(t, ok)
	testing.expect(t, ignore_merges)
	testing.expect_value(t, kind, tokenizer.Pre_Type.Inkling2)
}
