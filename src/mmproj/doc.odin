/*
Package mmproj loads external multimodal projector files (`mmproj*.gguf`) and
runs their encoders on the CPU.

Files
  - mel.odin: `lfm3_audio_mel_pooled` / `lfm3_audio_mel` convert nonempty
    16 kHz mono PCM to 128 Slaney log-mel bands in caller storage indexed by
    `band * mel_frame_count(len(samples)) + frame`, using a lazily initialized
    SIMD real DFT table and spreading frames over the projector pool.
  - istft.odin: LFM3-Audio speech-output math: `lfm3a_fsq_dequant` /
    `lfm3a_fsq_frame` read the shared `[4, 2016]` FSQ level table,
    `lfm3a_polar_to_spectrum` converts codec log-magnitude/phase frames to a
    complex half-spectrum, `Istft` streams the centered Hann overlap-add
    inverse STFT (n_fft 1280, hop 320, head padding, tail flush) with an f32
    real inverse DFT (256-point radix-2 transforms and a radix-5 combine,
    precomputed twiddles) and SIMD windowing, and `lfm3a_istft` decodes
    frame-major polar frames to 24 kHz mono `Pcm`.
  - lfm3a_codec.odin: the `lfm3a_gen` LiquidCodec speech decoder: loads its
    100 tensors from the mmproj generation part, decodes 12 FSQ codes per
    80 ms frame frame-major through the 8-block 512-wide transformer
    (ShortConv 7-tap or sliding-window 30 gated GQA, sandwich post-norms,
    persistent per-layer state) to 1282-bin polar STFT frames, and runs
    `lfm3a_istft` for 24 kHz PCM or PCM16 WAV. `LFM3A_Codec_Stream`
    decodes one 80 ms frame at a time with persistent state, so streaming
    responses emit PCM as each frame is sampled.
  - types.odin: configs, projector, image and result types, and `Error`.
  - loader.odin: `open`/`close`, `clip.*` metadata parsing and checked tensor
    views for the encoder weights.
  - audio.odin: WAV RIFF decoding (PCM 16/24/32, IEEE float 32 and
    WAVE_FORMAT_EXTENSIBLE, stereo averaged to mono), a torchaudio-compatible
    Hann-windowed sinc resampler to 16 kHz and PCM16 raw/WAV encoding for TTS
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
    projector, as llama.cpp `tools/mtmd/models/lfm3vl.cpp`. Its shared
    preprocessing (`lfm3vl_prepare_patches`) also feeds the Vulkan encoder in
    `src/model/lfm3_vl_vk.odin`; the depthwise conv and attention bodies use
    the shared SIMD helpers in `src/cpu/vec.odin`.

Metadata
The projector type is read from `clip.projector_type`, falling back to
`clip.vision.projector_type` and `clip.audio.projector_type`. A file may carry
a vision encoder, an audio encoder or both. Audio configs are parsed so audio
projectors can be inspected; encoding audio returns `.Unsupported_Encoder`.

Debug timing
Setting `TERNSHIFT_ENCODER_PROFILE=1` makes `encode_image`/`encode_audio` print
per-stage millisecond timings to stderr (prepare, blocks, projector; mel and
downsampler stages for audio). The flag is off by default and does not change
encoder output.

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
`pcm_destroy`; `decode_wav`, `resample_sinc`, `encode_pcm16`, `encode_wav_pcm16` and `lfm3a_istft` take an
explicit allocator and leave nothing allocated on error.
*/
package mmproj
