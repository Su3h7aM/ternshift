# LFM3-Audio-2B support: implementation spec

Status: research spec, no engine code yet. Sources: the LiquidAI model
cards ([`LiquidAI/LFM3-Audio-2B`](https://huggingface.co/LiquidAI/LFM3-Audio-2B),
[`LiquidAI/LFM3-Audio-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF),
[`LiquidAI/LFM2-Audio-1.5B`](https://huggingface.co/LiquidAI/LFM2-Audio-1.5B)),
llama.cpp at commit `2d69dd657e5ef863759e435e42feed3bcbf01dff`
(https://github.com/ggml-org/llama.cpp), and a short CPU reference run of
that build. Tensor inventories below were read directly from the two GGUF
files (header parse); shapes are given as GGML `ne[]` (innermost first).

## 1. Files and GGUF inventory

Two files, both required for audio. The language model alone is a plain
text LFM3; the projector file (`general.architecture = clip`,
`general.type = mmproj`) carries *both* the audio-input encoder and the
whole speech-output stack. There is no third/vocoder file.

| File | Tensors | KV | Size (Q4_K_S / Q8_0 pair examined) |
|---|---|---|---|
| `LFM3-Audio-2B-Q4_K_S.gguf` | 287 | 44 | ~1.0 GB |
| `mmproj-LFM3-Audio-2B-Q8_0.gguf` | 319 | 40 | ~290 MB |

### 1.1 Language model: no new tensors

Geometry is exactly the text LFM3 ternshift already loads
(`src/model/lfm3_weights.odin`, `docs/lfm3_spec.md`): `lfm3`, 24 blocks,
`n_embd=2048`, `n_ff=7680`, 16 heads / 4 KV heads, head dim 128,
`context_length=128000` in metadata (model card says 32K usable),
ShortConv layers `0,1,3,5,…,23`, attention layers `2,4,…,22` with SWA at
`4,8,12,16,20` (window 256, RoPE bases 1e6 / 1e4, `rope_dim=128`,
`rope_freqs.weight` 64×F32). Tensor count is 287 — the exact count the
existing strict loader maps (`token_embd.weight` Q6_K `[2048,128000]`
tied output, `output_norm.weight`, per-layer norms/FFN/mixer). Weight
dtypes follow the Q4_K_S pattern in `docs/lfm3_spec.md` (embed Q6_K,
FFN gate/up Q4_K, down Q5_K on layers 0–2 then Q4_K, attention Q4_K
except first four `attn_v` Q5_K, norms/ShortConv kernel F32). **The
existing LFM3 loader and forward paths need no change for text-only use
of this file.**

What *is* new is tokenizer metadata:

- `tokenizer.chat_templates = ["tts", "asr"]` plus
  `tokenizer.chat_template.asr` and `tokenizer.chat_template.tts`
  (see §3.3), on top of the normal `tokenizer.chat_template`.
- Audio specials in the 128000-token vocab: `<|audio_start|>` 125012,
  `<|text_start|>` 125013, `<|text_end|>` 125014, `<|mixed_start|>`
  125015, `<|mixed_end|>` 125016, `<|audio|>` 125031 (input placeholder),
  `<|audio_out|>` 125032. (`bos` 124894 `<|startoftext|>`, `eos`
  124900 `<|im_end|>`, `pad` 124893, `add_bos_token=false`.)
- Sampling defaults in metadata: `temp=0, top_k=1, penalty_repeat=1.0`
  (greedy) for text; the speech-code sampling lives in the mmproj (§4).
- Languages (18): en ar da de el fi fr he it ja ko nl pl pt es sv tr zh;
  speech locales split en into American/British English.

The main chat template renders an `input_audio`/`audio`/`audio_url`
content part as the single literal `<|audio|>` and an `audio_out` part
as `<|audio_out|>`; images/video get their vision spans. So on the wire
the prompt contains **one** `<|audio|>` token per clip, which the
multimodal layer expands into N encoder embeddings (§3.2). This matches
ternshift's existing image expansion shape (one pad token → span).

### 1.2 mmproj metadata

Encoder (`clip.audio.*`, `projector_type=lfm3a`): `projection_dim=2048`
(= LLM `n_embd`), `embedding_length=768`, `feed_forward_length=1792`,
`block_count=17`, `attention.head_count=8`, `head_count_kv=4`,
`layer_norm_epsilon=1e-5`, `num_mel_bins=128`, `window_size=32`
(the encoder attention window). `clip.has_audio_encoder=true`.

Generation (`clip.gen.audio.*`, `projector_type=lfm3a_gen`):
`projection_dim=2048`, `embedding_length=1024`,
`feed_forward_length=2816`, `block_count=3` (depthformer layers),
`attention.head_count=32`, `head_count_kv=8`, epsilon 1e-5, and speech
sampling `temp=1.0, top_k=128, penalty_repeat=1.1, penalty_last_n=4096`.
`clip.has_gen_audio_encoder=true`. General sampling in this file is
greedy (`temp=0, top_k=1`).

### 1.3 mmproj tensors (319 = 176 encoder-side + 143 generation-side)

All matrices/biases below are Q8_0 except where marked F32; every
norm/bias vector is F32. GGML dims `ne[]`.

**Downsampler frontend (10 tensors, all F32)** — a 2-D conv stack over
`[time, freq, ch]` (`a.conv1d.<i>.weight/bias`, i ∈ {0,2,3,5,6}; indices
1 and 4 were activations in the original module numbering):

| Tensor | ne | Role in llama.cpp graph |
|---|---|---|
| `a.conv1d.0.weight/bias` | `[3,3,1,256]` / `[256]` | stride-2 conv, 1→256 ch |
| `a.conv1d.2.weight/bias` | `[3,3,1,256]` / `[256]` | depthwise stride-2 conv |
| `a.conv1d.3.weight/bias` | `[1,1,256,256]` / `[256]` | 1×1 conv |
| `a.conv1d.5.weight/bias` | `[3,3,1,256]` / `[256]` | depthwise stride-2 conv |
| `a.conv1d.6.weight/bias` | `[1,1,256,256]` / `[256]` | 1×1 conv |
| `a.pre_encode.out.weight/bias` | `[4096,768]` / `[768]` | flatten `[256ch × 16mel]` → `n_embd` |

**Encoder stack (157 tensors, 17 layers).** `n_embd=768`, `n_ff=1792`,
8 Q heads / 4 KV heads, head dim 96. Pattern mirrors the LLM but with
no post-norms and no attention gate:

- Conv (ShortConv) layers `0,1,3,4,6,7,9,10,12,13` — 8 tensors/layer:
  `a.blk.<i>.conv_pw1.weight` `[768,2304]` (in-proj to B,C,x),
  `conv_dw.weight` `[3,768]` F32 (3-tap depthwise kernel),
  `conv_pw2.weight` `[768,768]` (out-proj), `ffn_gate/up.weight`
  `[768,1792]`, `ffn_down.weight` `[1792,768]`, `ln1/ln2.weight` `[768]`.
- Attention layers `2,5,8,11,14,15,16` — 11 tensors/layer: the 8 above
  minus conv trio, plus `attn_q.weight` `[768,768]`,
  `attn_k/v.weight` `[768,384]`, `attn_out.weight` `[768,768]`,
  `attn_q_norm.weight`/`attn_k_norm.weight` `[96]`.
- `a.post_ln.weight` `[768]` F32 (final RMSNorm before projector).

**Projector (6 tensors)** — `mm.a.mlp.0.weight/bias` `[768]` F32 is a
LayerNorm (not a linear), `mm.a.mlp.1.weight` `[768,2048]` (→2048),
`mm.a.mlp.3.weight` `[2048,2048]` (→2048), biases F32. (Indices 0,1,3:
2 was the GELU.)

**Depthformer / MaskGIT head (43 tensors)** — `a.gen.code.blk.<0..2>.*`,
12/layer: `attn_gate.weight` `[1024,32]`, `attn_q.weight` `[1024,1024]`,
`attn_k/v.weight` `[1024,256]`, `attn_q_norm/k_norm.weight` `[32]`,
`attn_out.weight` `[1024,1024]`, `ffn_gate/up.weight` `[1024,2816]`,
`ffn_down.weight` `[2816,1024]`, `ln1/ln2.weight` `[1024]`
(32 heads, 8 KV heads, head dim 32). Plus: `embd.weight`
`[1024,2017,12]` Q8_0 (per-codebook token embedding, *tied* as the
logit head), `out_embd.weight` `[2048,24204]` Q8_0 (feedback embedding
into the LLM, 24204 = 2017×12), `proj_in.weight` `[2048,12288]` +
`proj_in.bias` `[12288]` (LLM hidden 2048 → 12 codebook positions ×1024),
`mask_embd` `[1024]`, `output_norm.weight` `[1024]`,
`head_norm.weight` `[1024,12]` F32 (per-codebook final RMSNorm).

**LiquidCodec decoder (100 tensors)** — the vocoder path *is* in this
mmproj; nothing else to download:

- FSQ front end: `a.gen.wav.quant.first.codebook.weight` `[4,2016]` F32
  (shared level table: 4 levels/codebook-dim, 2016 data codes),
  `quant.first.out_proj.weight` `[48,256]` + bias `[256]` F32
  (12 codebooks × 4 → 256), `a.gen.wav.tfm.in_proj.weight`
  `[256,512]` Q8_0 + bias.
- Transformer/conv stack `a.gen.wav.tfm.blk.<0..7>.*`, `n_embd=512`,
  `n_ff=2304`: conv layers `0,1,3,5,7` (10 tensors: `conv_pw1`
  `[512,1536]`, `conv_dw` `[7,512]` F32 — 7-tap, `conv_pw2` `[512,512]`,
  `ffn_*`, `ln1/ln2`, `attn_post_norm`, `ffn_post_norm` — the LFM3
  sandwich norms are present here); attention layers `2,4,6`
  (14 tensors: + `attn_q` `[512,512]`, `attn_k/v` `[512,128]`,
  `attn_q_norm/k_norm` `[64]`, `attn_gate` `[512,8]`, `attn_out`
  `[512,512]`; 8 heads / 2 KV heads, head dim 64).
- `a.gen.wav.tfm.output_norm.weight` `[512]`,
  `a.gen.wav.tfm.out_proj.weight` `[512,1282]` + bias `[1282]`:
  1282 = 2×641 polar-STFT bins (log-magnitude then phase, §4.3).

Note the mmproj is marked `general.size_label = 285M` — encoder plus
depthformer plus codec decoder together.

## 2. What ternshift has today (reuse map)

`src/mmproj/` loads `mmproj*.gguf` on CPU: `open`/`close`, metadata
parse (`loader.odin:parse_metadata`), checked tensor views
(`matrix_view`/`vector_f32`, weights stay in stored dtype, small
vectors decoded exactly to F32), and two vision encoders
(`qwen3vl_merger`, `inkling2v`). Relevant specifics:

- `Projector_Type` already has `LFM3A` mapped from `"lfm2a"/"lfm3a"`
  (`loader.odin:projector_type_from_name`), `Modality.Audio` and
  `.Gen_Audio` bit flags exist, and `Audio_Config` (`types.odin`)
  already parses `clip.audio.*` incl. `num_mel_bins`, `stack_factor`,
  eps. A file with audio but no supported encoder opens for inspection;
  `encode_image` returns `.Unsupported_Encoder`, and there is no
  `encode_audio` at all. **No LFM3A weights are loaded today** and the
  tensors above are rank-3/4 (`embd.weight`, `conv1d.*`) or 1-D biases
  the current `tensor_payload` matrix path does not accept as-is.
- Injection: `src/model/multimodal.odin` provides
  `Multimodal_Input{tokens, embed_spans, positions, next_rope_pos}` and
  `Embedding_Span{start,count,rows}` for Qwen4/Inkling2 (CPU + Vulkan
  hybrid). **LFM3 has no multimodal entry point**: `lfm3_forward_token`
  / `lfm3_forward_batch` (`src/model/lfm3_forward.odin`) always embed
  via `cpu.embed_row(w.token_embd…)` (line ~340) and return only
  logits — no hidden-state output. Audio-in needs an
  `lfm3_forward_multimodal` analogue (embed-span override in both CPU
  prefill/decode and, later, the Vulkan path `lfm3_vk.odin`), and
  audio-out additionally needs the *pre-head* hidden state
  (post-`output_norm`, the 2048-vector llama.cpp feeds the depthformer).
- Prompt plumbing: `src/cli_multimodal.odin:expand_image_prompt` turns
  pad tokens into repeated tokens + embed spans and is arch-gated
  (`prepare_image_prompt` rejects `.Lfm3` outright);
  `src/cli_session.odin:open_session_projector` rejects `--mmproj`
  unless arch is Qwen4/Inkling2 and vision is present. Both gates and
  the arch check need widening for an audio projector.
- Chat/serve: `src/chat/request.odin` accepts only `text` and
  `image_url` content parts (`Content_Part_Kind` = Text/Image_Data_URI);
  `src/chat/template.odin` renders images only for Qwen4/Inkling2 and
  errors for LFM3. `src/cli_serve.odin` routes only
  `/v1/chat/completions`, `/v1/completions`, `/v1/models`, health — no
  transcriptions, speech, or realtime websocket. There is no WAV/PCM
  decoding, resampling, or FFT/mel code anywhere in `src/`; the CPU
  package has matmul, RMSNorm, SiLU/SwiGLU, ShortConv and attention
  building blocks reusable for the encoder stack.
- Tests: `src/modeldir/modeldir.odin` resolves files under
  `TERNSHIFT_MODEL_DIR` (gated by `mise run test --models`); add
  `LFM3_AUDIO_RELS` there following the Inkling2 candidates pattern.

Reference project note: https://github.com/spelabs-ai/tstt is a C99
STT engine for NVIDIA Parakeet/Cohere Transcribe models (own `.tstt`
format, CTC/TDT decoders, 16 kHz WAV in, no LLM). It implements no
LFM3-Audio path and shares no code or weights with this task; its only
transferable lessons are generic (strict WAV validation at load,
deterministic threading), already covered by the plan below.

## 3. Audio input (encoder): exact recipe

llama.cpp references (paths in that repo): graph
`tools/mtmd/models/lfm3a.cpp` (`mtmd_graph_lfm3a::build`,
`list_lfm3a_state_slots`), loader/hparams in
`tools/mtmd/mtmd-model.cpp` (case `PROJECTOR_TYPE_LFM3A`, ~line 1379;
tensor loading ~line 4354), mel frontend
`tools/mtmd/mtmd-audio.cpp` (`mtmd_audio_preprocessor_lfm3a::initialize/
process`, `log_mel_spectrogram`, `mtmd_audio_cache::fill_*`), token
span assembly in `tools/mtmd/mtmd.cpp` (`init_audio`, ~line 1512;
`aud_beg/aud_end` use ~lines 2270/2400), streaming variant
`mtmd_audio_stream_lfm3a` in the same file (~line 5850).

This is **not** a conformer/FastConformer. It is a causal LFM stack:
2-D conv downsampler → 17 pre-norm LFM blocks (ShortConv or sliding-
window attention, SwiGLU FFN) → MLP projector. Fully causal, so
chunked/streaming encoding is native (state = downsampler left
columns, ShortConv taps, SWA K/V window, position counter).

### 3.1 Mel frontend

From `mtmd_model` hparams for `lfm3a` (hardcoded, not in GGUF):
sample rate **16000**, `n_fft=400`, window length **400** (25 ms),
hop **160** (10 ms → 100 mel fps), `n_mel=128` (from
`clip.audio.num_mel_bins`), chunk length 0 (no fixed padding).

`mtmd_audio_preprocessor_lfm3a`:

1. Right-pad the sample buffer with zeros to
   `n_padded = win` if `n ≤ win`, else
   `n + (hop − (n − win) % hop) % hop`, so no sample is dropped by the
   last frame. No centering/reflection padding (`no_padding=true`).
2. Per frame: periodic Hann window
   `w[i] = 0.5(1 − cos(2πi/400))`, FFT-400 (400 = 2⁴·5², non-power-of-2;
   llama.cpp uses its own radix FFT with a sin/cos table — a new Odin
   FFT must handle 400, or use a direct DFT at this size),
   power spectrum `|X|²` over 201 bins.
3. Mel filterbank: Slaney scale (librosa default), `fmin=0`,
   `fmax=8000`, Slaney area normalization, triangular filters
   (`fill_mel_filterbank_matrix` defaults).
4. `log10(max(energy, 1e-12))` per bin (config `mel_floor=1e-12`),
   then **`(v + 4) / 4`** applied to every value. No per-feature
   normalization, no clamping (the Whisper-style branch is skipped
   because `no_padding` is set).
5. Frame count: `n_len = (n_padded − 400)/160 + 1`.

Input to the graph is `[n_frames, 128, 1]` (time × mel). Offline
clips longer than 3000 mel frames (30 s, `mtmd_graph_lfm3a::max_frames`)
are encoded in pieces joined at the multiple-of-8 row boundary
(`encode_audio_pieces` in `mtmd-subcontext.cpp`).

### 3.2 Encoder graph (`mtmd_graph_lfm3a::build`)

Downsampler (each `conv_down` prepends the 1-column left state,
zero-pads 1 column on the right, stride (2,2), adds bias):

1. `conv1d.0` (3×3, 1→256, stride 2) → SiLU. Time ÷2, mel 128→64.
2. `conv1d.2` depthwise stride-2 → `conv1d.3` 1×1 → SiLU. Mel 64→32.
3. `conv1d.5` depthwise stride-2 → `conv1d.6` 1×1 → SiLU. Mel 32→16.
4. Flatten `[256 × 16 = 4096]` per time step, transpose →
   `pre_encode.out` [4096→768] + bias.

Rate: 3 stride-2 stages = **8× time downsampling**; 100 mel fps →
**12.5 encoder rows/s = one LLM position per 80 ms**. (Output row
count = `n_output_tokens` of the graph; for whole clips it is
`ceil`-equivalent via the left-column/right-pad convention — replicate
the conv padding exactly rather than assuming `frames/8`.)

Stack (×17, pre-norm, residual, RMSNorm eps 1e-5, no biases):

- `ln1` → mixer → residual → `ln2` → SwiGLU (`silu(gate)·up` →
  down) → residual. No post-norms, **no attention gate** (unlike the
  LLM/depthformer/codec attention blocks).
- ShortConv layers: `conv_pw1` → split B|C|x (each 768) →
  `B ⊙ x` → causal depthwise conv, kernel `conv_dw` 3 taps
  (2 columns of history state) → `⊙ C` → `conv_pw2`. This is the same
  idiom as `docs/lfm3_spec.md` ShortConv with `l_cache=3`.
- Attention layers: Q `[768,768]`, K/V `[768,384]`; per-head RMSNorm
  on Q/K (head dim 96) *before* RoPE; NEOX RoPE, **theta 1e6**, full
  head-dim rotation (`ggml_rope_ext(..., d_head, NEOX, …)` with no
  freq-factor tensor — i.e. all 96 dims rotate, unlike the LLM's
  partial 64/128); **sliding window 32** (`clip.audio.window_size`,
  `attn_window_size`; prefix state = 31 past K/V positions,
  causal mask over `[cached window | chunk]`); scale
  `1/sqrt(96)` via the generic attention builder.

Projector: `post_ln` RMSNorm → LayerNorm(`mm.a.mlp.0`, eps 1e-5 —
note: plain LayerNorm with weight+bias, the only non-RMS norm) →
Linear `mm.a.mlp.1` → **GELU-erf** → Linear `mm.a.mlp.3` → rows of
2048. Output: `ceil`-ish `n_frames/8` rows × 2048.

Streaming state (`list_lfm3a_state_slots`, all F32): `pos` counter;
downsampler left columns `ds0` [128], `ds1` [64×256], `ds2` [32×256];
per conv layer `conv_<i>` [2,768]; per attention layer `k_<i>/v_<i>`
[384,31]. Zero state ≡ encoding from clip start. This is phase-2
material (§5); phase 1 can run the whole clip with zero state in
chunks of ≤3000 mel frames, carrying this state between chunks
exactly as llama.cpp does (it always builds the streaming graph).

### 3.3 Prompt integration, templates, tokens

- Chat template renders an audio part as one `<|audio|>` (125031).
  In `mtmd.cpp:init_audio`, `PROJECTOR_TYPE_LFM3A` sets `aud_beg/
  aud_end` **empty** when there is no vision tower (LFM3-Audio), so the
  span is *bare*: the single `<|audio|>` token is replaced by the N
  encoder rows, with no start/end marker tokens. (LFM3-Omni instead
  wraps audio in the vision span.) Positions are ordinary sequential
  LLM positions; ternshift's `build_mrope_positions` is not needed —
  audio rows just consume consecutive positions like text in the
  no-positions `Multimodal_Input` form.
- ASR template (`tokenizer.chat_template.asr`, used by
  `/v1/audio/transcriptions` via `server_chat_get_asr_prompt`):
  `<|startoftext|>` (bos_token, although `add_bos_token=false` for
  normal tokenization the template emits it) +
  `<|im_start|>system\nPerform live ASR.<|im_end|>\n` +
  (`<|im_start|>assistant\n` if generation prompt). Note: no audio
  placeholder in the template text itself — the server inserts the
  audio chunk into the prompt programmatically. For ternshift: build
  the token sequence directly [bos, im_start, system…, im_end,
  im_start, assistant] + expanded audio span + decode.
- General audio chat: normal LFM3 chat template with the user turn
  containing `<|audio|>` (plus any text parts), system prompt free.
  The model answers in text (echo/transcription behaviour) unless the
  system prompt asks for speech (§4.2).
- Live ASR (streaming): `mtmd_audio_stream_lfm3a` with the ASR prompt;
  12 audio rows per chunk (96 mel frames = 0.96 s), up to 48 text
  tokens per chunk, chunk closes on `<|text_end|>`/`<|mixed_end|>`;
  sequence resets at 15 s soft / 30 s hard rows boundary logic. This
  is the `/v1/realtime?intent=transcription` path — phase 3 (§5).

## 4. Audio output (speech generation)

Everything needed is in the provided mmproj (§1.3): depthformer
(MaskGIT parallel code prediction) + LiquidCodec decoder + host ISTFT.
No extra assets, no separate vocoder file. llama.cpp references:
graph `tools/mtmd/models/lfm3a-gen.cpp`
(`mtmd_graph_lfm3a_gen::build_gen_code/build_gen_wav`), loader/hparams
`mtmd-model.cpp` case `PROJECTOR_TYPE_LFM3A_GEN` (~line 1097, tensor
load ~line 2986), orchestration `lfm3a_gen_audio_pipeline` in
`tools/mtmd/mtmd-helper-gen.cpp` (~line 1929),
`mtmd_gen_wav_lfm3a` (ISTFT) in `tools/mtmd/mtmd.cpp` (~line 3684).

### 4.1 Codes: shape and meaning

One **frame** = 80 ms of speech = **12 codes**, one per codebook,
values `0..2015` data, `2016` = end-of-audio (EOS) in every codebook.
Frame rate 12.5 fps matches the encoder row rate. Sampling per frame
is the MaskGIT loop in `lfm3a_gen_audio_pipeline::sample_frame`:

1. Shuffle codebook order (seeded RNG).
2. Three depthformer passes revealing **4 codebooks each**
   (schedule `{4,4,4}`): each pass scores the still-masked codebooks,
   applies repetition penalty, samples one code per picked codebook.
3. If any sampled code is EOS (2016): whole frame is EOS → audio ends.
4. Final pass with all codes known returns only the **feedback
   embedding**: sum over codebooks of `out_embd[code, cb]` rows
   (2048-vector), which is fed back into the LLM as the next position's
   embedding (instead of a token embedding). That position's LLM
   output hidden state conditions the next frame.

### 4.2 Depthformer (`GEN_CODE`)

Input per codebook position (12 positions, bidirectional, positions
0..11, NEOX RoPE theta 1e6, **no causal mask, no KV cache**):
`proj_in(h)` reshaped `[1024,12]` + (revealed ? `embd[code,cb]` :
`mask_embd`), masked term zeroed by the reveal mask. Three pre-norm
LFM blocks like the LLM's (RMSNorm, **gated attention**: per-head
`sigmoid(attn_gate@x)` scalar × head output, q/k RMSNorm head-dim 32,
sandwich norms absent — only `ln1/ln2`), FFN SwiGLU 2816.
Heads: final RMSNorm `output_norm`, then per-codebook RMSNorm
`head_norm` `[1024,12]`, logits = tied `embd.weight` matmul →
`[2017,12]` (row-major per codebook in llama.cpp's output layout).

Sampling (speech codes; from mmproj KV, which the loader reads over
its built-in defaults temp 0.4 / top-k 0 / rep 1.2 / window 64):
**temp 1.0, top_k 128, repetition_penalty 1.1 over last 4096 frames**
(per-codebook CTRL penalty over that codebook's history; a code's
logit is divided by 1.1 if positive, multiplied if negative).
`llama-tts` exposes only temperature override; top-k semantics in
llama.cpp's sampler: keep codes scoring ≥ k-th best (ties included).
Match the model card values above for golden parity.

### 4.3 Codec decoder (`GEN_WAV`) and ISTFT

Per frame (streaming, `n_frames_max=1` per graph call in llama.cpp;
state slots in `list_lfm3a_gen_state_slots`: `pos`, conv taps
`[6,512]`, SWA K/V window 29):

1. FSQ decode: `quant.first.codebook[code]` (4-vector per codebook,
   shared table) → concat 12×4=48 → `quant.first.out_proj` → 256 →
   `tfm.in_proj` → `[512,1]`.
2. Nearest-repeat ×6 (`wav_frame_stack=6`, STFT frames per codec
   frame) → 6 positions per frame.
3. Eight LFM blocks (`n_embd=512`, eps 1e-5, RoPE theta 1e6):
   pre-norm + sandwich post-norms (`attn_post_norm`, `ffn_post_norm`
   after residual adds, as in `build_lfm_layer`); conv layers
   ShortConv with **7-tap** kernel (`l_cache=7`, same idiom as the
   LLM); attention layers GQA 8 heads/2 KV, head dim 64, q/k RMSNorm,
   per-head sigmoid gate, **sliding window 30** (`wav_tfm_swa=30`,
   causal mask over `[cached 29 | chunk]`), positions continuing
   across calls.
4. `output_norm` → `tfm.out_proj` → `[1282, n_pos]`: first 641 =
   log-magnitude, next 641 = phase (`exp(mag)·e^{i·phase}` per bin).
5. Host ISTFT (`mtmd_gen_wav_lfm3a`): STFT params **24 kHz,
   n_fft 1280, hop 320** (75 fps; 6 per codec frame ✓), Hann window,
   overlap-add. Flush trims `(1280−320)/2 = 480` tail samples.
   Output: 24 kHz mono float PCM (×1920 samples per codec frame
   before overlap/trim accounting).

### 4.4 Interleaved text+audio generation state machine

`lfm3a_gen_audio_pipeline` (`tools/mtmd/mtmd-helper-gen.cpp`). Modes
keyed by control tokens `<|audio_start|>` 125012, `<|mixed_start|>`
125015, `<|text_end|>` 125014, `<|im_end|>`. Each “slot” is one LLM
position: either a sampled text token (embedded normally) or one
audio frame (embedded by the feedback vector). Block counters:
**6 text slots ↔ 12 audio slots** (`n_text_block`, `n_audio_block`)
in mixed mode; the switching token itself does not decrement.

- **TTS (offline)**: prompt from the `tts` chat template (§4.5) ends
  with `<|audio_start|>`; mode=AUDIO. Every step: take LLM hidden
  state (post-norm 2048) → depthformer frame → if EOS stop, else
  decode WAV → feed feedback embedding back. Text token sampling is
  never used except that `<|im_end|>`/`<|text_end|>` from the LLM in
  text modes ends generation. Fresh (non-continued) prompts not
  ending in `<|audio_start|>` are rejected for pure TTS.
- **Mixed (voice chat)**: continued conversation; server appends
  `<|mixed_start|>` (or `<|audio_start|>` for audio-only) to the
  prompt. LLM samples text tokens in text blocks; block expiry flips
  to audio blocks (frames from hidden states); `<|text_end|>` sets
  `text_done` → audio runs to EOS frame, codec tail flushes, mode
  returns to TEXT. Pure-text requests bias `<|audio_start|>`/
  `<|mixed_start|>` to −∞.
- Model behaviour cue (observed upstream): the system instruction
  `Respond with interleaved text and audio.` selects the mixed
  behaviour; without it the model tends to echo/transcribe the input
  (ASR-like). Treat this as prompt content, not a code path.

### 4.5 TTS template and voices

`tokenizer.chat_template.tts` (llama.cpp
`mtmd_helper_gen_audio` renders it via the model's named templates):
languages map (`en`→American English, `en-gb`→British English, plus
the 18 codes) and voice (`female` default, `male`; anything else →
female for this model — voices are *named in the prompt*, there are
no voice embedding rows; speaker-reference files are ignored with a
warning):

```
<|startoftext|><|im_start|>system
Perform TTS in <Language> using a <female|male> voice.<|im_end|>
<|im_start|>user
<user text><|im_end|>
<|im_start|>assistant
<|audio_start|>
```

### 4.6 Server surface in llama.cpp (for parity planning)

- `POST /v1/chat/completions` with `input_audio` parts (base64 data
  URL, raw base64, URL, or local path; format sniffed) — converted in
  `server-common.cpp`/`server-decision.cpp`; template emits
  `<|audio|>`.
- `POST /v1/audio/transcriptions` (+`/audio/transcriptions`):
  multipart or JSON; converted to a chat request whose prompt is
  rendered from the `asr` template (`convert_transcriptions_to_chatcmpl`,
  `server-chat.cpp`), response type `TASK_RESPONSE_TYPE_OAI_ASR`.
- `POST /tts`, `POST /v1/audio/speech`: TTS via the gen-audio
  pipeline; `--tts-lang/--tts-voice` server flags or per-request;
  `voice: {id: male}` object form also accepted upstream.
- `WS /v1/realtime`: OpenAI-realtime-shaped. Two intents —
  `?intent=transcription` (live ASR over `mtmd_audio_stream_lfm3a`,
  `conversation.item.input_audio_transcription.delta/completed`) and
  conversation (append `input_audio_buffer.append` PCM16 base64 at a
  declared rate 8–192 kHz, server resamples; `response.create`;
  events `response.output_text.delta`, `response.output_audio.delta`
  (base64 PCM16 at the output rate from `session.created`),
  `response.done`). Session fields: `instructions`,
  `output_modalities` (`text`/`audio`), `audio.input.format
  {type: audio/pcm, rate}`, `audio.output {voice, language}`,
  `max_output_tokens`. This is the surface a browser voice page uses;
  ternshift phase 3 (§5) should match the event names, not the page.

## 5. Proposed ternshift plan

Ordering principle: audio-in → text first (one encoder, existing LLM
paths), serve second, audio-out last (new sampling/decoding machinery
+ hidden-state plumbing). Each phase is independently shippable.

### Phase 1 — audio-in → text on CPU (ASR + audio chat)

New files in `src/mmproj/` (package doc updated in `doc.odin`):

- `audio.odin`: WAV decode (PCM16/float32, mono or stereo→mono,
  any rate), resample to 16 kHz, and base64/`input_audio` disentangling
  kept at the chat layer. Resampler: windowed-sinc (Hann) matching
  llama.cpp's `audio_resample_sinc` option closely enough that goldens
  hold at 16 kHz-native inputs exactly and at other rates within
  tolerance; keep a simple linear path only behind tests. Also PCM16
  encode for later output reuse. Types: `Audio_PCM{samples []f32
  (16 kHz mono), sample_rate, allocator}`, `Encoded_Audio` mirroring
  `Encoded_Image{embeddings, n_tokens, n_embd}` (2048-wide rows).
- `mel.odin`: Hann-400, FFT-400 (implement mixed-radix 400=16·25 or a
  direct DFT — 201 bins × 400 mults × 100 fps is acceptable on CPU
  for v1; measure before optimizing), Slaney filterbank (compute at
  load, 128×201), `log10(max(·,1e-12))`, `(v+4)/4`, right-pad rule,
  frame count above. Unit-testable against llama.cpp's
  `log_mel_spectrogram.json` dump format (its `DEBUG` path writes
  exactly that) on the committed test WAV.
- `lfm3a.odin` (+ `lfm3a_test.odin`): `LFM3A_Weights` structs for
  downsampler convs (rank-4 F32 tensors — new loader helpers
  `tensor4_f32`/`conv2d` views alongside `matrix_view`), 17 encoder
  layers (conv/attn variants mirroring `Qwen3VL_Block` style), post-ln,
  and the LayerNorm+GELU-erf MLP projector (`mm.a.mlp.0` is a norm —
  load by shape, not by index assumption). `load_lfm3a` in
  `loader.odin` hooked from `open_file` when
  `audio.projector_type == .LFM3A`; `Projector` gains an `lfm3a` field
  + destroy path; errors reuse `.Bad_Metadata/.Missing_Tensor/
  .Bad_Tensor_Shape/.Unsupported_Dtype` and `encode_audio` returns
  `.Unsupported_Encoder` for other families (symmetric to images).
  Encoder forward reuses `cpu.mat_mul` (Q8_0/F32 stay as stored),
  `cpu.rms_norm[_heads]`, `cpu.silu`/SwiGLU, `cpu.shortconv` kernels,
  and a new `cpu.gelu_erf`; attention is a small local sliding-window
  implementation (window 32, NEOX RoPE theta 1e6, full-dim) over the
  whole clip in phase 1 (streaming state deferred; chunk clips at
  3000 mel frames carrying the §3.2 state — implement the state
  struct from the start even if only used at chunk joins).
- In `src/model/`: `lfm3_forward_multimodal` (+ token variant) in a
  new `lfm3_multimodal.odin`, modelled on `qwen4_forward_multimodal`:
  validate spans with `valid_embedding_spans(input, 2048)`, embed rows
  from spans instead of `token_embd` in `forward_pass` (thread an
  optional spans slice through, mirroring Qwen4's `resolve_embed_row`
  use in `qwen4_embed_token`), sequential positions (no M-RoPE).
  Vulkan (`lfm3_vk.odin`) embed override is phase 1b: until it lands,
  audio prompts on the Vulkan session must error explicitly rather
  than silently embed `<|audio|>` as text.
- `src/modeldir/modeldir.odin`: `LFM3_AUDIO_RELS` for the two files.
- CLI: widen `open_session_projector` to accept
  `.Audio in modalities && projector_type == .LFM3A` for `.Lfm3` arch
  (projection_dim must equal 2048); add `--audio <path>` to chat/infer
  mirroring `--image` (`prepare_audio_prompt` in `cli_multimodal.odin`
  beside `prepare_image_prompt`, using `expand_audio_prompt` —
  same span-expansion pattern, pad token = `<|audio|>` id 125031
  looked up from the tokenizer specials, not hardcoded).

### Phase 2 — serve: input_audio + transcriptions

- `src/chat/request.odin`: new `Content_Part_Kind.Audio_Data` (base64
  payload + format string), parsed from
  `{"type":"input_audio","input_audio":{data,format}}` (accept `url`
  only if it is a data URI, matching the image rule). `message.text`
  joining excludes audio, as today for images.
- `src/chat/template.odin`: LFM3 renderer emits literal `<|audio|>`
  per audio part and appends the payload to a new `Prompt.audios
  []string` (parallel to `Prompt.images`); reject audio for
  Qwen4/Inkling2 templates with a clear error. ASR mode: add a
  template option (asr) rendering §3.3's token sequence directly.
- `src/cli_serve.odin`: accept audio parts when the session projector
  is LFM3A (decode base64 → WAV/PCM via `mmproj` audio helpers →
  `encode_audio` → `Embedding_Span`s → `lfm3_forward_multimodal` CPU
  path); route `POST /v1/audio/transcriptions` (and short alias):
  parse multipart `file` (and JSON `input_audio` fallback like
  upstream), build ASR prompt from the uploaded audio, greedy/sample
  per request fields, respond OpenAI transcription shape
  (`{text, language?, duration?}` — keep to upstream fields we can
  fill honestly). Multipart parsing: reuse the existing HTTP server's
  file handling if present, else minimal boundary parser in
  `src/chat/`; do not add a dependency.
- Output modalities stay text-only in this phase; `audio` output
  requests get a 400/501 with a message, not silent text-only success.

### Phase 3 — audio-out (TTS + mixed + realtime), CPU first

- `src/mmproj/lfm3a_gen.odin`: load depthformer + codec tensors
  (rank-3 `embd.weight` needs a strided 3-D view helper; `head_norm`
  [1024,12] per-codebook norms; codec conv/attn layers reuse phase-1
  block machinery plus sandwich norms and the per-head sigmoid gate —
  note the LLM's gated attention already exists in
  `lfm3_forward.odin`, reuse its shape).
- Hidden-state plumbing: add `lfm3_forward_*_hidden` variants (CPU
  first) returning the post-`output_norm` 2048-vector for the last
  position, and an embedding-input decode step (feed a raw 2048 row
  as a position) — both are small surgery on `forward_pass` rows.
  Vulkan equivalents only after the CPU path is golden.
- `src/mmproj/mel.odin` counterpart: ISTFT (n_fft 1280, hop 320, Hann,
  overlap-add, 480-sample tail trim) + WAV16 writer (reuse phase-1
  `audio.odin` PCM helpers; write 24 kHz WAV).
- Generation driver (new `src/model/lfm3a_gen.odin` or `src/mmproj/`
  — decide by ownership: driver needs LLM calls, so `src/model/`):
  implement `lfm3a_gen_audio_pipeline` state machine faithfully:
  modes TEXT/AUDIO/MIXED, 6↔12 block counters, `<|text_end|>` →
  `text_done`, EOS-frame detection, MaskGIT `{4,4,4}` schedule with
  seeded shuffle, speech sampling (temp/top-k-ties/rep-penalty per
  §4.2, defaults read from mmproj `clip.gen.audio.sampling.*`), text
  sampling settings independent (request/server sampling for text
  slots). RNG: seedable (`seed` field exists in chat sampling);
  default seed must be explicit in tests (llama.cpp seeds from
  `std::mt19937` + request seed) — goldens pin the seed.
- Serve: `POST /v1/audio/speech` + `/tts` (TTS template §4.5,
  `voice` string or `{id}`, `language`), chat completions with
  `output_modalities`/audio-out fields returning streamed
  `response.output_audio.delta`-equivalent chunks as SSE audio deltas
  is **not** OpenAI chat shape — upstream instead streams via
  `/v1/realtime`; keep chat text-only and put audio-out behind
  `/v1/audio/speech` and realtime. `WS /v1/realtime`: implement the
  OpenAI-shaped subset exercised by clients: `session.created/
  updated`, `input_audio_buffer.append/commit/clear`,
  `conversation.item.create`, `response.create/cancel`,
  `response.output_text.delta`, `response.output_audio.delta`,
  `response.done`, plus `?intent=transcription` live ASR with
  `conversation.item.input_audio_transcription.*`. ternshift's HTTP
  server is HTTP/1.1 — websocket upgrade support must be scoped as
  its own work item before this endpoint; transcript-only realtime
  (no audio-out) can precede it via the streaming encoder state from
  phase 1. This is the largest phase; split into 3a (TTS/speech
  endpoint), 3b (realtime conversation), 3c (live-ASR intent).

### Phase 4 (only if measured) — Vulkan encoder/depthformer/codec

Encoder is 176 tensors but small (768-wide, ≤3000-position windows,
window 32 attention); depthformer is 12 positions/call; codec is
512-wide streaming. On CPU these are minor next to LLM prefill for
typical clips. Promote to Vulkan only with `mise run ab` evidence
(per AGENTS.md shared-kernel rule, prefer extending existing
`lfm3_vk` GEMV/attention parts over new shaders). The embed-span
override in the Vulkan LLM path (phase 1b) is the prerequisite
either way.

### Tests

Unit (no model, `mise run test`):

- mel: filterbank spot values (Slaney edges) and a golden frame from
  the committed stub WAV (silence → known log values; impulse);
  `(v+4)/4` and right-pad frame counts for lengths 0/1/399/400/401/1600.
- WAV decode: PCM16/float32, stereo, 8 kHz/44.1 kHz → 16 kHz mono
  (length + DC/sine RMS tolerances), truncated/corrupt headers error.
- resampler: sine sweep amplitude preserved, no NaN at edges.
- encoder loader rejects: wrong projector type, truncated layers,
  `mm.a.mlp.0` treated as norm (shape assert), rank-4 conv shapes.
- chat request/template: `input_audio` part → `<|audio|>` literal +
  `Prompt.audios`; audio in Qwen4/Inkling2 template errors; ASR
  template token sequence exact.
- gen driver (phase 3): mode state machine with stubbed depthformer
  (block flips at 6/12, `<|text_end|>` handling, EOS frame ends TTS,
  text-only bias), MaskGIT schedule order with fixed seed, rep-penalty
  sign rule (§4.2), ISTFT round-trip (polar frame of a sine → PCM
  ≈ sine, tail trim 480).
- `expand_audio_prompt` span arithmetic (placeholder count ≡ span
  count, context overflow error) mirroring `cli_multimodal_test`.

Model tests (`mise run test --models`, `TERNSHIFT_MODEL_DIR`, files
via new `LFM3_AUDIO_RELS`, committed test WAV in `testdata/`):

- loader: both files open; encoder tensor shapes/counts (157+10+3+6),
  gen counts (43+100) in phase 3.
- encoder parity: mel stats (mean/min/max per bin over the stub WAV)
  and encoder output rows vs golden stats from §6 (row count,
  per-row mean/absmax within tolerance — CPU float, Q8_0 weights are
  exact reads, so tolerances can be tight, ~1e-3 relative).
- end-to-end ASR: stub WAV → `lfm3_forward_multimodal` → greedy decode
  → transcript equals golden text (exact at temp 0).
- end-to-end audio chat: spoken question stub → text answer contains
  expected keywords (looser than ASR; keep the stub short).
- phase 3: TTS stub text → WAV at 24 kHz, duration ≈ frames×80 ms,
  non-silent RMS; mixed-mode stub → text + audio both produced;
  seed-pinned codes equal golden codes for first N frames.

Test WAV proposal: one short LibriSpeech utterance — download
`test-clean` from https://www.openslr.org/12/ (OpenSLR SLR12,
CC BY 4.0), extract a single ~3–5 s file (e.g. speaker 8463), convert
to 16 kHz mono PCM16 with `ffmpeg -ar 16000 -ac 1`, commit as
`testdata/lfm3_audio_stub.wav` with its transcript in a sidecar
comment in the test. LibriVox-sourced, attribution CC BY 4.0 — fine
for a public repo. (Do not commit files of unknown license from
other projects' test corpora.)

## 6. Reference-output (golden) recipe with llama.cpp

All commands CPU-only (`-ngl 0 --no-mmproj-offload`), temp 0 for text.
Golden run already captured this way (6 s of speech, 16 kHz):
transcript began “The New York Times from July 21st, 1969. This isn't
just newsprint and ink. This is the moment when humanity's oldest.”
(truncated by the 6 s cut).

```sh
# ASR / audio chat (clip → text)
llama-mtmd-cli \
  -m LFM3-Audio-2B-Q4_K_S.gguf -mm mmproj-LFM3-Audio-2B-Q8_0.gguf \
  --audio testdata/lfm3_audio_stub.wav \
  -p "Transcribe the audio to text." \
  -n 64 --temp 0 -ngl 0 --no-mmproj-offload

# TTS (text → speech), upstream documented form
llama-tts \
  -m LFM3-Audio-2B-Q4_K_S.gguf -mm mmproj-LFM3-Audio-2B-Q8_0.gguf \
  -p "Hello world" --tts-voice male --tts-lang en \
  -o golden_tts.wav -ngl 0 --no-mmproj-offload

# Server shapes worth mirroring
llama-server -m LFM3-Audio-2B-Q4_K_S.gguf -mm mmproj-LFM3-Audio-2B-Q8_0.gguf \
  -c 16384 --temp 0 --host 127.0.0.1 --port 8095
curl -F file=@testdata/lfm3_audio_stub.wav \
  localhost:8095/v1/audio/transcriptions
curl -X POST localhost:8095/v1/audio/speech -d \
  '{"input":"Hello world","voice":"male","response_format":"wav"}' -o out.wav
```

Intermediate goldens (mel / encoder rows): llama.cpp has no CLI dump
flag for these; the graph exposes named taps (`downsample.conv`,
`downsample.out`, `projected`, per-layer `operator_norm` etc. via
`cb(...)` in `lfm3a.cpp`) usable through an eval callback in a
throwaway build, and `log_mel_spectrogram` writes
`log_mel_spectrogram.json` under its internal `DEBUG` flag. Cheapest
reliable goldens: (1) transcript text above, (2) encoder row count +
row statistics recomputed in the test harness from a callback dump,
(3) TTS WAV duration/RMS + seed-pinned first-frame codes. Record
llama.cpp commit next to each golden.

## 7. Open questions

1. **Mel floor**: config sets `mel_floor=1e-12` ("log10 floor of -12")
   but the per-frame helper hardcodes `log10(max(sum, 1e-10))` in one
   path — verify which the parallel `mtmd_audio_log_mel` uses for
   `lfm3a` before freezing goldens; silence-heavy stubs may expose it.
2. **Resampler parity**: llama.cpp's sinc resampler
   (`audio_resample_sinc`, default?) vs a ternshift windowed-sinc —
   goldens at non-16 kHz rates will differ slightly; decide tolerance
   vs bit-parity requirement at implementation time.
3. **Context**: GGUF says 128000, model card says 32K usable. Audio is
   cheap (12.5 rows/s → 1 h ≈ 45k rows); cap by session ctx as today
   and let overflow surface as the existing context error.
4. **Realtime over HTTP/1.1**: ternshift's server has no websocket
   upgrade today; scoping that (framing, per-connection task) may
   reorder phase 3b after 3a more than the audio work itself.
5. **Vulkan embed spans for LFM3**: CPU-first is fine for correctness;
   whether `lfm3_vk` gets span support in phase 1b or phase 4 depends
   on measured prefill share of encoder+embedding on the target GPU.
6. **Sampling seed semantics** for speech codes: llama.cpp seeds a
   private `mt19937` from the request seed; reproducing exact codes
   requires matching shuffle+sampling draw order, or accepting
   statistical (duration/RMS) goldens for TTS instead of code equality.
