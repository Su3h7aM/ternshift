# Audio test clips

`jfk.wav`: 11 s, 16 kHz mono PCM16, from John F. Kennedy's inaugural address
(20 January 1961, "And so my fellow Americans, ask not what your country can
do for you, ask what you can do for your country."). A work of the U.S.
federal government, in the public domain. The file is the `samples/jfk.wav`
clip from https://github.com/ggml-org/whisper.cpp (SHA-256
`59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`).

`lfm3a_tts_hidden0.f32`: 2048 little-endian f32, the post-norm hidden state
llama.cpp 2d69dd657e5e (`llama-tts --temp 0 --seed 42`, CPU, default settings)
hands the LFM3-Audio depthformer for its first frame. The input is the "tts"
template prompt for "Hello, how are you today?" (American English, female),
with LFM3-Audio-2B-Q4_K_S and mmproj-LFM3-Audio-2B-Q8_0 (SHA-256
`7be32bd75020b3ea9557f54f8d7e30f53aacb1b8dd8e9df486bd8f14e64a2e27`). It is
a derived numeric model output with no creative expression; dedicated to the
public domain under CC0 1.0. Used by `tests/mmproj/lfm3a_depth_test.odin` and
`tests/model/lfm3a_vk_test.odin`.
