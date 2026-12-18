/*
Package mmproj loads external multimodal projector files (`mmproj*.gguf`) and
runs their encoders on the CPU.

Files
  - mel.odin: `lfm3_audio_mel` converts nonempty 16 kHz mono PCM to
    128 Slaney log-mel bands in caller storage indexed by
    `band * mel_frame_count(len(samples)) + frame`.
  - types.odin: configs, projector, image and result types, and `Error`.
  - loader.odin: `open`/`close`, `clip.*` metadata parsing and checked tensor
    views for the encoder weights.
  - audio.odin: WAV RIFF decoding (PCM 16/24/32, IEEE float 32 and
    WAVE_FORMAT_EXTENSIBLE, stereo averaged to mono), a torchaudio-compatible
    Hann-windowed sinc resampler to 16 kHz and PCM16 WAV encoding for TTS
    output.
  - image.odin: PNG/JPEG/BMP decoding through `core:image`, base64 data URIs,
    Qwen3-VL `smart_resize_dims` and a PIL-compatible bicubic resize.
  - vit_qwen3vl.odin: the `qwen3vl_merger` ViT (patch embed, interpolated
    learned position embedding, 2D NeoX RoPE, pre-norm blocks with full
    bidirectional attention) and its 2x2 spatial merger.
  - vit_inkling2v.odin: the `inkling2v` ViT: pad-to-`patch*merge`
    preprocessing (resize only above `max_pixels`), patch embed, CLS token,
    half-pixel bilinear position embedding, pre-LN, axial 2D RoPE (adjacent
    pairs), LayerScale blocks, 2x2 patch merge and a GELU MLP projector, as
    llama.cpp `tools/mtmd/models/inkling2v.cpp`.
  - vit_lfm3vl.odin: the `lfm3vl` ViT: optional `image_input_max_pixels`
    downscale, Qwen3-VL `smart_resize` (factor 32, at most 4096 merged
    tokens), raster-order patch embed, embedding RMSNorm, gated 3x3 depthwise
    conv blocks and GQA attention blocks with per-head RMSNorm and 2D vision
    RoPE (theta 1e6), SwiGLU MLPs, then a LayerNorm + 2x2 merge + GELU
    projector, as llama.cpp `tools/mtmd/models/lfm3vl.cpp`.

Metadata
The projector type is read from `clip.projector_type`, falling back to
`clip.vision.projector_type` and `clip.audio.projector_type`. A file may carry
a vision encoder, an audio encoder or both. Audio configs are parsed so audio
projectors can be inspected; encoding audio returns `.Unsupported_Encoder`.

Weights
Matrices stay in their stored format (F32, F16, BF16, Q8_0 or any other dtype
`cpu.mat_mul` supports) and are views into the GGUF mapping. Small vectors
(norms, biases) are decoded once to f32 at load; decoding is exact, so no value
changes. The position embedding table is decoded row by row while it is
interpolated.

Image decoding uses the pure-Odin `core:image` loaders instead of
`vendor:stb/image`, because the stb bindings need a prebuilt static library
that the Odin distribution does not ship for Linux.

Ownership
`open` returns a `Projector` that owns its `gguf.File` and decoded vectors;
`close` releases both. Weight views borrow the file. `Image_RGB` and
`Encoded_Image` own their buffers; release them with `image_destroy` and
`encoded_image_destroy`. `Pcm` owns its sample buffer; release it with
`pcm_destroy`; `decode_wav`, `resample_sinc` and `encode_wav_pcm16` take an
explicit allocator and leave nothing allocated on error.
*/
package mmproj
