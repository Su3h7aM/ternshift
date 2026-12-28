package main

import "base:runtime"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:time"
import chat "./chat"
import mmproj "./mmproj"
import model "./model"
import tracy "./tracy"

Image_Source :: enum {
	File,
	Data_URI,
	// Raw is the bytes themselves: an audio clip uploaded or decoded by the caller.
	Raw,
}

encode_prompt_image :: proc(
	projector: ^mmproj.Projector, value: string, source: Image_Source,
) -> (encoded: mmproj.Encoded_Image, decode_seconds: f64, encode_seconds: f64, err: mmproj.Error) {
	context.allocator = runtime.heap_allocator()
	image: mmproj.Image_RGB
	{
		dz := tracy.zone("media.decode")
		when !tracy.ENABLED {
			_ = dz
		}
		decode_started := time.tick_now()
		switch source {
		case .File:
			image, err = mmproj.decode_image_file(value)
		case .Data_URI:
			image, err = mmproj.decode_data_uri(value)
		case .Raw:
			return {}, 0, 0, .Bad_Data_URI
		}
		decode_seconds = seconds_since(decode_started)
	}
	if err != .None {
		return {}, decode_seconds, 0, err
	}
	defer mmproj.image_destroy(&image)
	{
		ez := tracy.zone("media.encode")
		when !tracy.ENABLED {
			_ = ez
		}
		encode_started := time.tick_now()
		encoded, err = mmproj.encode_image(projector, image)
		when tracy.ENABLED {
			if err == .None {
				tracy.zone_text(ez, fmt.tprintf("tokens=%d", encoded.n_tokens))
			}
		}
		encode_seconds = seconds_since(encode_started)
	}
	return encoded, decode_seconds, encode_seconds, err
}

Image_Prompt :: struct {
	encoded:        []mmproj.Encoded_Image,
	input:          model.Multimodal_Input,
	image_tokens:   int,
	// audio_seconds is the length of the clips, before resampling.
	audio_seconds:  f64,
	decode_seconds: f64,
	encode_seconds: f64,
}

image_prompt_destroy :: proc(prompt: ^Image_Prompt) {
	for &image in prompt.encoded {
		mmproj.encoded_image_destroy(&image)
	}
	delete(prompt.encoded)
	multimodal_input_destroy(&prompt.input)
	prompt^ = {}
}

prepare_image_prompt :: proc(
	prompt: ^Image_Prompt, session: ^Session, tokens: []i32, images: []string, source: Image_Source,
) -> string {
	pad: i32
	switch session.arch {
	case .Inkling2:
		id, found := session.tokenizer.special_ids[chat.INKLING2_IMAGE_PAD]
		if !found {
			return "Inkling-2 images require the " + chat.INKLING2_IMAGE_PAD + " special token"
		}
		pad = id
	case .Qwen4:
		pad = i32(session.qwen4.cfg.ple.image_token_id)
	case .Lfm3:
		id, found := session.tokenizer.special_ids[chat.LFM3_IMAGE_MARKER]
		if !found {
			return "LFM3 images require the " + chat.LFM3_IMAGE_MARKER + " special token"
		}
		pad = id
	}
	if slice.count(tokens, pad) != len(images) {
		return "the number of image placeholders must match the number of images"
	}
	prompt.encoded = make([]mmproj.Encoded_Image, len(images))
	total := len(tokens)
	for value, index in images {
		image, dec_s, enc_s, err := encode_prompt_image(&session.projector, value, source)
		prompt.decode_seconds += dec_s
		prompt.encode_seconds += enc_s
		if err != .None {
			return fmt.tprintf("cannot decode or encode image %d: %v", index+1, err)
		}
		prompt.encoded[index] = image
		prompt.image_tokens += image.n_tokens
		total += image.n_tokens - 1
		if total > session.ctx {
			return fmt.tprintf("the image prompt needs at least %d positions but the context holds %d", total, session.ctx)
		}
	}
	input, failure := expand_image_prompt(tokens, pad, prompt.encoded, 0, session.arch)
	prompt.input = input
	return failure
}

multimodal_input_destroy :: proc(input: ^model.Multimodal_Input) {
	delete(input.tokens)
	delete(input.positions)
	delete(input.embed_spans)
	input^ = {}
}

expand_image_prompt :: proc(
	tokens: []i32, pad: i32, images: []mmproj.Encoded_Image, p0: int, arch: Model_Arch = .Qwen4,
) -> (model.Multimodal_Input, string) {
	if slice.count(tokens, pad) != len(images) {
		return {}, "the number of image placeholders must match the number of images"
	}
	total := len(tokens) - len(images)
	for image in images {
		if image.n_tokens <= 0 || image.n_tokens > max(int) - total ||
		   (arch == .Qwen4 && (image.grid_h <= 0 || image.grid_w <= 0 ||
		    image.n_tokens / image.grid_w != image.grid_h || image.n_tokens % image.grid_w != 0)) {
			return {}, "invalid image token grid"
		}
		total += image.n_tokens
	}
	input := model.Multimodal_Input {
		tokens = make([]u32, total),
		embed_spans = make([]model.Embedding_Span, len(images)),
	}
	grids: []model.Image_Grid
	if arch == .Qwen4 {
		input.positions = make([][4]int, total)
		grids = make([]model.Image_Grid, len(images))
	}
	defer delete(grids)
	cursor, index := 0, 0
	for token in tokens {
		if token != pad {
			input.tokens[cursor] = u32(token)
			cursor += 1
			continue
		}
		image := images[index]
		input.embed_spans[index] = {cursor, image.n_tokens, image.embeddings, nil, 0}
		if arch == .Qwen4 {
			grids[index] = {cursor, image.grid_h, image.grid_w}
		}
		slice.fill(input.tokens[cursor:][:image.n_tokens], u32(pad))
		cursor += image.n_tokens
		index += 1
	}
	if arch != .Qwen4 {
		return input, ""
	}
	next, ok := model.build_mrope_positions(input.positions, input.tokens, grids, p0)
	if !ok {
		multimodal_input_destroy(&input)
		return {}, "invalid image rotary positions"
	}
	input.next_rope_pos = next
	return input, ""
}

// LFM3A_SAMPLE_RATE is the rate the LFM3-Audio mel frontend expects.
LFM3A_SAMPLE_RATE :: 16000

// MAX_PROMPT_AUDIO_SECONDS bounds one clip, so a hostile or mistaken upload
// cannot keep the encoder busy for hours. The context size bounds the rest.
MAX_PROMPT_AUDIO_SECONDS :: 1800

// encode_prompt_audio decodes a WAV file (or, with `.Raw`, WAV bytes), resamples it to 16 kHz and runs the
// projector's audio encoder. The rows come back as an `Encoded_Image` with a
// `1 x n` grid so the prompt expansion treats a clip like an image span.
encode_prompt_audio :: proc(
	projector: ^mmproj.Projector, value: string, source := Image_Source.File,
) -> (encoded: mmproj.Encoded_Image, decode_seconds: f64, encode_seconds: f64, duration_seconds: f64, failure: string) {
	context.allocator = runtime.heap_allocator()
	data: []u8
	defer if source == .File {
		delete(data)
	}
	pcm: mmproj.Pcm
	defer mmproj.pcm_destroy(&pcm)
	samples: []f32
	resampled: []f32
	defer delete(resampled)
	{
		dz := tracy.zone("media.decode")
		when !tracy.ENABLED {
			_ = dz
		}
		decode_started := time.tick_now()
		data = transmute([]u8)value
		if source == .File {
			read, read_err := os.read_entire_file_from_path(value, context.allocator)
			if read_err != nil {
				return {}, 0, 0, 0, "cannot read the file"
			}
			data = read
		}
		wav_err: mmproj.Audio_Error
		pcm, wav_err = mmproj.decode_wav(data)
		if wav_err != .None {
			return {}, seconds_since(decode_started), 0, 0, fmt.tprintf("cannot decode the WAV: %v", wav_err)
		}
		duration_seconds = f64(len(pcm.samples)) / f64(max(pcm.sample_rate, 1))
		if duration_seconds > MAX_PROMPT_AUDIO_SECONDS {
			return {}, seconds_since(decode_started), 0, duration_seconds, fmt.tprintf("the audio is longer than %d seconds", MAX_PROMPT_AUDIO_SECONDS)
		}
		samples = pcm.samples
		if pcm.sample_rate != LFM3A_SAMPLE_RATE {
			rz := tracy.zone("media.resample")
			when !tracy.ENABLED {
				_ = rz
			}
			out, rs_err := mmproj.resample_sinc(pcm.samples, pcm.sample_rate, LFM3A_SAMPLE_RATE)
			if rs_err != .None {
				return {}, seconds_since(decode_started), 0, duration_seconds, fmt.tprintf("cannot resample the audio: %v", rs_err)
			}
			resampled = out
			samples = out
		}
		decode_seconds = seconds_since(decode_started)
	}
	{
		ez := tracy.zone("media.encode")
		when !tracy.ENABLED {
			_ = ez
		}
		encode_started := time.tick_now()
		audio, err := mmproj.encode_audio(projector, samples)
		when tracy.ENABLED {
			if err == .None {
				tracy.zone_text(ez, fmt.tprintf("tokens=%d", audio.n_tokens))
			}
		}
		encode_seconds = seconds_since(encode_started)
		if err != .None {
			return {}, decode_seconds, encode_seconds, duration_seconds, fmt.tprintf("cannot encode the audio: %v", err)
		}
		return mmproj.Encoded_Image{
			embeddings = audio.embeddings,
			n_tokens = audio.n_tokens,
			n_embd = audio.n_embd,
			grid_h = 1,
			grid_w = audio.n_tokens,
			n_pos = audio.n_tokens,
			allocator = audio.allocator,
		}, decode_seconds, encode_seconds, duration_seconds, ""
	}
}

// encode_prompt_audio_device runs the Vulkan audio encoder on a clip and
// leaves its projected rows in device memory. The returned token count expands
// the prompt span; `prompt.input.embed_spans[].rows` stays nil so the LFM3 VK
// multimodal overlay copies directly from the encoder's VRAM buffer.
encode_prompt_audio_device :: proc(
	session: ^Session, value: string, source := Image_Source.File, row_offset := 0,
) -> (n_tokens: int, decode_seconds: f64, encode_seconds: f64, duration_seconds: f64, failure: string) {
	context.allocator = runtime.heap_allocator()
	engine, is_vk := session.engine.(^Lfm3_Vk_Engine)
	if !is_vk || !model.lfm3a_vk_ready(&engine.exec) {
		return 0, 0, 0, 0, "audio device encoder is not initialized"
	}
	data: []u8
	defer if source == .File {
		delete(data)
	}
	pcm: mmproj.Pcm
	defer mmproj.pcm_destroy(&pcm)
	samples: []f32
	resampled: []f32
	defer delete(resampled)
	{
		dz := tracy.zone("media.decode")
		when !tracy.ENABLED {
			_ = dz
		}
		decode_started := time.tick_now()
		data = transmute([]u8)value
		if source == .File {
			read, read_err := os.read_entire_file_from_path(value, context.allocator)
			if read_err != nil {
				return 0, 0, 0, 0, "cannot read the file"
			}
			data = read
		}
		wav_err: mmproj.Audio_Error
		pcm, wav_err = mmproj.decode_wav(data)
		if wav_err != .None {
			return 0, seconds_since(decode_started), 0, 0, fmt.tprintf("cannot decode the WAV: %v", wav_err)
		}
		duration_seconds = f64(len(pcm.samples)) / f64(max(pcm.sample_rate, 1))
		if duration_seconds > MAX_PROMPT_AUDIO_SECONDS {
			return 0, seconds_since(decode_started), 0, duration_seconds, fmt.tprintf("the audio is longer than %d seconds", MAX_PROMPT_AUDIO_SECONDS)
		}
		samples = pcm.samples
		if pcm.sample_rate != LFM3A_SAMPLE_RATE {
			rz := tracy.zone("media.resample")
			when !tracy.ENABLED {
				_ = rz
			}
			out, rs_err := mmproj.resample_sinc(pcm.samples, pcm.sample_rate, LFM3A_SAMPLE_RATE)
			if rs_err != .None {
				return 0, seconds_since(decode_started), 0, duration_seconds, fmt.tprintf("cannot resample the audio: %v", rs_err)
			}
			resampled = out
			samples = out
		}
		decode_seconds = seconds_since(decode_started)
	}
	{
		ez := tracy.zone("media.encode")
		when !tracy.ENABLED {
			_ = ez
		}
		encode_started := time.tick_now()
		rows, err := model.lfm3a_vk_encode_audio_device(&engine.exec, &session.projector, samples, row_offset)
		when tracy.ENABLED {
			if err == .None {
				tracy.zone_text(ez, fmt.tprintf("tokens=%d", rows))
			}
		}
		encode_seconds = seconds_since(encode_started)
		if err != .None {
			return 0, decode_seconds, encode_seconds, duration_seconds, fmt.tprintf("cannot encode the audio on Vulkan: %s", model.lfm3_vk_error_string(err))
		}
		n_tokens = rows
	}
	return n_tokens, decode_seconds, encode_seconds, duration_seconds, ""
}

// session_has_audio reports whether the session runs an LFM3 model with an
// LFM3-Audio projector.
session_has_audio :: proc(session: ^Session) -> bool {
	return session.arch == .Lfm3 && session.has_projector && session.projector.lfm3a.blocks != nil
}

// prepare_audio_prompt replaces each `<|audio|>` token with the encoder rows
// of the matching clip. LFM3-Audio uses a bare span: no start or end markers,
// and the rows take ordinary consecutive positions.
prepare_audio_prompt :: proc(prompt: ^Image_Prompt, session: ^Session, tokens: []i32, paths: []string, source := Image_Source.File) -> string {
	if !session_has_audio(session) {
		return "--audio needs an LFM3 model with an lfm3a --mmproj"
	}
	pad, found := session.tokenizer.special_ids[chat.LFM3_AUDIO_MARKER]
	if !found {
		return "LFM3 audio requires the " + chat.LFM3_AUDIO_MARKER + " special token"
	}
	if slice.count(tokens, pad) != len(paths) {
		return "the number of audio placeholders must match the number of --audio clips"
	}
	prompt.encoded = make([]mmproj.Encoded_Image, len(paths))
	device_offsets := make([]int, len(paths), context.temp_allocator)
	total := len(tokens)
	device_encode := session.engine != nil && len(paths) > 0
	if device_encode {
		if engine, is_vk := session.engine.(^Lfm3_Vk_Engine); !is_vk || !model.lfm3a_vk_ready(&engine.exec) {
			device_encode = false
		}
	}
	device_row_offset := 0
	for path, index in paths {
		clip: mmproj.Encoded_Image
		dec_s, enc_s, duration: f64
		failure: string
		if device_encode {
			rows, d_s, e_s, dur, fail := encode_prompt_audio_device(session, path, source, device_row_offset)
			dec_s, enc_s, duration, failure = d_s, e_s, dur, fail
			if failure == "" {
				device_offsets[index] = device_row_offset
				device_row_offset += rows
				clip = mmproj.Encoded_Image{
					n_tokens = rows,
					n_embd   = session.projector.audio.projection_dim,
					grid_h   = 1,
					grid_w   = rows,
					n_pos    = rows,
					allocator = context.allocator,
				}
			}
		} else {
			clip, dec_s, enc_s, duration, failure = encode_prompt_audio(&session.projector, path, source)
		}
		prompt.audio_seconds += duration
		prompt.decode_seconds += dec_s
		prompt.encode_seconds += enc_s
		if failure != "" {
			if source == .Raw {
				return fmt.tprintf("audio %d: %s", index+1, failure)
			}
			return fmt.tprintf("audio %d (%s): %s", index+1, path, failure)
		}
		prompt.encoded[index] = clip
		prompt.image_tokens += clip.n_tokens
		total += clip.n_tokens - 1
		if total > session.ctx {
			return fmt.tprintf("the audio prompt needs at least %d positions but the context holds %d", total, session.ctx)
		}
	}
	input, failure := expand_image_prompt(tokens, pad, prompt.encoded, 0, .Lfm3)
	if failure == "" && device_encode && len(input.embed_spans) == len(paths) {
		if engine, is_vk := session.engine.(^Lfm3_Vk_Engine); is_vk {
			if buffer := model.lfm3a_vk_embedding_buffer(&engine.exec); buffer != nil {
				row_bytes := u64(session.projector.audio.projection_dim) * u64(size_of(f32))
				for &span, index in input.embed_spans {
					span.device_buffer = buffer
					span.device_offset = u64(device_offsets[index]) * row_bytes
				}
			}
		}
	}
	prompt.input = input
	return failure
}
