package gguf

import "core:bytes"
import "core:testing"
import modeldir "../modeldir"

// Real models are found relative to TERNSHIFT_MODEL_DIR (see package modeldir).
// The integration tests return early, with a SKIPPED line, when one is missing.
@(private)
LFM3_MODEL_REL :: "LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Q4_K_S.gguf"

@(private)
QWEN_SPLIT_FIRST_REL :: "Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"

@(private)
QWEN_SPLIT_SECOND_REL :: "Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"

// QWEN_EXPERT_EMBED_BYTES is the encoded size of one IQ4_NL tensor of
// 128 x 160003584 elements: 32 elements per 18 byte block.
@(private)
QWEN_EXPERT_EMBED_BYTES :: u64(11520258048)

@(private)
any_non_zero :: proc(data: []u8) -> bool {
	for value in data {
		if value != 0 {
			return true
		}
	}
	return false
}

@(test)
test_lfm3_real_model :: proc(t: ^testing.T) {
	lfm3_model_path := modeldir.resolve(LFM3_MODEL_REL)
	if lfm3_model_path == "" {
		return
	}

	file, err := open(lfm3_model_path, .Cold_Fd)
	if !testing.expectf(t, err == .None, "open %s: %v", lfm3_model_path, err) {
		return
	}
	defer close(file)

	testing.expect_value(t, tensor_count(file), 287)
	testing.expect_value(t, shard_count(file), 1)
	testing.expect(t, !is_mapped(file, 0), "a cold open must not map anything")
	testing.expect_value(t, file.shards[0].data_offset % DEFAULT_ALIGNMENT, u64(0))

	architecture, architecture_ok := get_string(file, "general.architecture")
	testing.expect(t, architecture_ok)
	testing.expect_value(t, architecture, "lfm3")

	block_count, block_ok := get_u32(file, "lfm3.block_count")
	testing.expect(t, block_ok)
	testing.expect_value(t, block_count, u32(24))

	tokens, tokens_ok := get_string_array(file, "tokenizer.ggml.tokens")
	testing.expect(t, tokens_ok)
	testing.expect_value(t, len(tokens), 128000)

	embedding, found := find_tensor(file, "token_embd.weight")
	if !testing.expect(t, found) {
		return
	}
	testing.expect_value(t, embedding.type, GGML_Type.Q6_K)
	testing.expect_value(t, embedding.shard, u32(0))
	dims := tensor_dims(embedding)
	testing.expect_value(t, len(dims), 2)
	testing.expect_value(t, dims[0], u64(2048))
	testing.expect_value(t, dims[1], u64(128000))
	testing.expect_value(t, embedding.nbytes, u64(215040000))

	block := make([]u8, int(type_byte_size(embedding.type)))
	defer delete(block, context.allocator)
	copied, read_err := read_tensor_range(file, embedding, 0, block)
	testing.expect_value(t, read_err, Error.None)
	testing.expect_value(t, copied, len(block))
	testing.expect(t, any_non_zero(block), "a decoded block cannot be all zeroes")

	mapped, mapped_err := open(lfm3_model_path, .Mmap)
	if !testing.expectf(t, mapped_err == .None, "open mapped %s: %v", lfm3_model_path, mapped_err) {
		return
	}
	defer close(mapped)
	testing.expect(t, is_mapped(mapped, 0))

	mapped_embedding, mapped_found := find_tensor(mapped, "token_embd.weight")
	if !testing.expect(t, mapped_found) {
		return
	}
	view, view_ok := tensor_bytes(mapped, mapped_embedding)
	if testing.expect(t, view_ok) {
		testing.expect_value(t, u64(len(view)), mapped_embedding.nbytes)
		testing.expect(t, bytes.equal(view[:len(block)], block), "pread and mapping must agree")
	}
}

@(test)
test_qwen4_split_real_model :: proc(t: ^testing.T) {
	first_path := modeldir.resolve(QWEN_SPLIT_FIRST_REL)
	second_path := modeldir.resolve(QWEN_SPLIT_SECOND_REL)
	if first_path == "" || second_path == "" {
		return
	}

	file, err := open(first_path, .Cold_Fd)
	if !testing.expectf(t, err == .None, "open %s: %v", first_path, err) {
		return
	}
	defer close(file)

	testing.expect_value(t, shard_count(file), 2)
	testing.expect_value(t, tensor_count(file), 912)
	testing.expect_value(t, file.split_count, u32(2))
	testing.expect_value(t, file.shards[0].split_no, u32(0))
	testing.expect_value(t, file.shards[1].split_no, u32(1))
	testing.expect(t, !is_mapped(file, 0) && !is_mapped(file, 1), "a cold split must map nothing")

	block_count, block_ok := get_u32(file, "qwen4exp.block_count")
	testing.expect(t, block_ok)
	testing.expect_value(t, block_count, u32(41))

	tokens, tokens_ok := get_string_array(file, "tokenizer.ggml.tokens")
	testing.expect(t, tokens_ok)
	testing.expect_value(t, len(tokens), 248320)

	expert_embed, found := find_tensor(file, "per_layer_token_embd.weight")
	if !testing.expect(t, found) {
		return
	}
	testing.expect_value(t, expert_embed.shard, u32(1))
	testing.expect_value(t, expert_embed.type, GGML_Type.IQ4_NL)
	testing.expect_value(t, expert_embed.offset, u64(0))
	dims := tensor_dims(expert_embed)
	testing.expect_value(t, len(dims), 2)
	testing.expect_value(t, dims[0], u64(128))
	testing.expect_value(t, dims[1], u64(160003584))
	testing.expect_value(t, expert_embed.nbytes, QWEN_EXPERT_EMBED_BYTES)

	// The second shard holds only this tensor, so its payload must end the file.
	second_shard := &file.shards[1]
	testing.expect_value(
		t,
		second_shard.data_offset + expert_embed.offset + expert_embed.nbytes,
		second_shard.size,
	)

	block := make([]u8, int(type_byte_size(expert_embed.type)))
	defer delete(block, context.allocator)
	copied, read_err := read_tensor_range(file, expert_embed, 0, block)
	testing.expect_value(t, read_err, Error.None)
	testing.expect_value(t, copied, len(block))
	testing.expect(t, any_non_zero(block), "a first block read through pread cannot be all zeroes")

	tail := make([]u8, len(block))
	defer delete(tail, context.allocator)
	_, tail_err := read_tensor_range(file, expert_embed, expert_embed.nbytes - u64(len(tail)), tail)
	testing.expect_value(t, tail_err, Error.None)

	// .Auto maps shard 0 and keeps the 11.5 GiB shard a cold descriptor.
	auto_file, auto_err := open(first_path, .Auto)
	if !testing.expectf(t, auto_err == .None, "open auto %s: %v", first_path, auto_err) {
		return
	}
	defer close(auto_file)
	testing.expect_value(t, shard_count(auto_file), 2)
	testing.expect_value(t, tensor_count(auto_file), 912)
	testing.expect(t, is_mapped(auto_file, 0), "shard 0 is mapped under .Auto")
	testing.expect(t, !is_mapped(auto_file, 1), "an 11.5 GiB shard stays cold under .Auto")

	auto_embed, auto_found := find_tensor(auto_file, "per_layer_token_embd.weight")
	if !testing.expect(t, auto_found) {
		return
	}
	testing.expect_value(t, auto_embed.shard, u32(1))
	again := make([]u8, len(block))
	defer delete(again, context.allocator)
	again_copied, again_err := read_tensor_range(auto_file, auto_embed, 0, again)
	testing.expect_value(t, again_err, Error.None)
	testing.expect_value(t, again_copied, len(again))
	testing.expect(t, bytes.equal(again, block), "cold reads must not depend on shard 0 being mapped")

	_, auto_view_ok := tensor_bytes(auto_file, auto_embed)
	testing.expect(t, !auto_view_ok, "a cold shard has no tensor view")
}
