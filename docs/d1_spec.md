# d1-2B decision model: implementation spec

Status: research only, no engine code yet. Sources: the d1-2B-GGUF model card
(<https://huggingface.co/LiquidAI/d1-2B-GGUF>), <https://huggingface.co/LiquidAI/d1-2B>,
llama.cpp at commit `2d69dd657` (post b13415; GGUF support since b11960),
<https://github.com/spelabs-ai/tstt> (checked: it is a speech-to-text engine, no d1 code;
only its loader-validation discipline is a useful reference).

d1-2B is Liquid AI's decision model built on LFM3-VL-2B: it answers typed
`noul`/`choice`/`score` (and typed `number`/`box`/`boxes`) questions over a state
(text/JSON), pictures or a video, in one forward pass, without generating tokens.
llama.cpp serves it at `POST /v1/systemone`
(`tools/server/server-context.cpp:model_routes::post_systemone`,
`tools/server/server-decision.{h,cpp}`).

## 1. Files: metadata and tensors

Measured files: `d1-2B-Q4_K_M.gguf` (287 tensors, 45 KV entries) and
`mmproj-d1-2B-Q8_0.gguf` (139 tensors, 31 KV entries), GGUF version 3 each.

### 1.1 Main model metadata

Architecture keys are identical to the LFM3 files ternshift already loads
(`src/model/lfm3_weights.odin`, `docs/lfm3_spec.md`): `general.architecture="lfm3"`,
24 blocks, `n_embd=2048`, `n_ff=7680`, 16 heads, head dim 128, `head_count_kv`
13x ShortConv (`0,1,3,5,...,23`) and 11x attention (`2,4,...,22` with KV heads 4),
SWA layers `4,8,12,16,20` (window 256, RoPE base 1e4), full-attention RoPE base
1e6 with the 64-entry `rope_freqs.weight` partial-RoPE vector, `l_cache=7`,
context 128000, vocab 128000, tied output embedding, tokenizer `gpt2`/`lfm2`
pre-tokenizer, `add_bos_token=false`, BOS 124894, EOS 124900.

New keys versus a generative LFM3 file, and what ternshift's loader does today:

| Key | Value | ternshift today |
|---|---|---|
| `lfm3.attention.causal` | `false` | **ignored — wrong.** Must be read (`LFM3_Config` has no such field). |
| `lfm3.decision.type` | `"lfm3-d1"` | ignored. This is the on/off switch for the endpoint. |
| `lfm3.decision.temperature.choice` | `1.3373984098434448` | ignored. |
| `lfm3.decision.temperature.noul` | `1.3373984098434448` | ignored. |
| `lfm3.decision.temperature.score` | `1.3373984098434448` | ignored. |
| `tokenizer.chat_template.systemone` | see §2.1 | ignored (ternshift renders LFM3 prompts in `src/chat/template.odin`, no Jinja). |
| `tokenizer.chat_templates` | `["systemone"]` | ignored. |

There are **no** `lfm3.decision.calibration.*` keys in this file, so the typed
answers (§2.5) use the identity calibration here (§2.6). Conversion code
(`conversion/lfm3.py:LFM3D1Model.set_gguf_parameters`) writes one shared
temperature for the three option types from `calibration.json:default`, rejects
per-bucket temperatures, and writes calibration tables only if the checkpoint
has them. Verify whether other quants of d1-2B carry tables before hard-coding.

Everything else (`general.*`, tokenizer arrays) is standard and already handled.

### 1.2 Main model tensors (287 = exactly the stock LFM3 count)

There is **no decision head tensor** and no extra head: the answers are read from
the ordinary tied-embedding LM logits (§2.3). Per layer, the tensor set is the
one `lfm3_weights_load` already maps:

- Global: `token_embd.weight` `[2048,128000]` Q6_K, `output_norm.weight` `[2048]`
  F32, `rope_freqs.weight` `[64]` F32. No `output.weight` (tied).
- Every layer: `attn_norm`, `ffn_norm`, `post_attention_norm`, `post_ffw_norm`
  (`[2048]` F32), `ffn_gate.weight` `[2048,7680]` Q4_K, `ffn_up.weight` `[2048,7680]`
  Q4_K, `ffn_down.weight` `[7680,2048]` (quant below).
- ShortConv layers (13): `shortconv.conv.weight` `[7,2048]` F32,
  `shortconv.in_proj.weight` `[2048,6144]` Q4_K, `shortconv.out_proj.weight`
  `[2048,2048]` Q4_K.
- Attention layers (11): `attn_q.weight` `[2048,2048]` Q4_K,
  `attn_k.weight` `[2048,512]` Q4_K, `attn_v.weight` `[2048,512]` (quant below),
  `attn_output.weight` `[2048,2048]` Q4_K, `attn_gate.weight` `[2048,16]` Q4_K,
  `attn_q_norm.weight`/`attn_k_norm.weight` `[128]` F32.

Quantization is Q4_K_M, so it differs from the Q4_K_S reference in
`docs/lfm3_spec.md` only in where Q6_K is used, and the loader needs no change
for it (dtypes come from the tensor table):

- `ffn_down.weight` is Q6_K in layers `0,1,2,5,8,11,14,17,20,21,22,23`, else Q4_K.
- `attn_v.weight` is Q6_K in layers `2,8,14,20,22`, else Q4_K.

`general.file_type=15` (Q4_K_M). Conclusion: `lfm3_weights_load` accepts this
file today except that it silently ignores the decision/causal keys.

### 1.3 mmproj metadata and tensors

`general.architecture="clip"`, `clip.has_vision_encoder=true`,
`clip.vision.projector_type="lfm3vl"`, `general.file_type=7` (Q8_0).
Vision config: `image_size=512` (nominal; the processor is dynamic-resolution),
`patch_size=16`, `embedding_length=1024`, `feed_forward_length=2560`,
`block_count=14`, `attention.head_count=16`, `attention.head_count_kv=8`,
`attention.layer_norm_epsilon=1e-5`, `projection_dim=2048`,
`spatial_merge_size=2`, `image_mean=image_std=[0.5,0.5,0.5]`,
`image_min_pixels=65536`, `image_max_pixels=16777216`,
`image_resize_algo="bicubic"`, `clip.use_silu=true`.
Note: `clip.vision.image_input_max_pixels` is **absent** in this file
(conversion writes it only when the checkpoint sets `d1_vision_max_pixels`), so
upstream applies no pre-cap here (§3.2).

139 tensors, all Q8_0 matrices with F32 vectors (F16 patch embedding):

- `v.patch_embd.weight` and `v.patch_embd.weight.1`, each `[16,16,3,1024]` F16
  (GGUF dim order: patch_w, patch_h, channel, n_embd) — the two temporal slices;
  a still image feeds both.
- `v.embedding_norm.weight` `[1024]` F32.
- 8 conv layers `0,1,3,5,7,9,11,13`: `conv2d_in_proj.weight` `[1024,3072]` Q8_0,
  `conv2d_spatial.weight` `[3,3,1,1024]` F32 (3x3 depthwise, one filter per channel),
  `conv2d_out_proj.weight` `[1024,1024]` Q8_0, plus `ln1`/`ln2` `[1024]` F32.
- 6 attention layers `2,4,6,8,10,12`: `attn_q.weight` `[1024,1024]`,
  `attn_k.weight`/`attn_v.weight` `[1024,512]`, `attn_out.weight` `[1024,1024]`
  (all Q8_0), `attn_q_norm.weight`/`attn_k_norm.weight` `[64]` F32, `ln1`/`ln2`.
- Projector: `mm.input_norm.{weight,bias}` `[1024]` F32 (LayerNorm),
  `mm.0.weight` `[4096,4096]` Q8_0 + bias `[4096]`,
  `mm.2.weight` `[4096,2048]` Q8_0 + bias `[2048]`.

## 2. The decision forward

### 2.1 Prompt template

The `systemone` chat template stored in the GGUF (upstream:
`conversion/lfm2.py:D1Model._systemone_template`, plus `<think></think>` appended
by `conversion/lfm3.py:LFM3D1Model.set_vocab`) renders, per question:

```text
<|startoftext|><|im_start|>user\n
<images...>                                   (media markers, §3)
<state>\n\n\nQUESTION:\n                      (omitted when state is null;
                                             non-string state: tojson(indent=2))
<instructions><typed tail, §2.2><|im_end|>\n<|im_start|>assistant\n<think></think>
```

Tails for the three base types:

- `choice`: `\n\nOptions:\n` then one line per option,
  `<label> <description|key with '_'->' '>` (`\n` between, no trailing newline),
  then `\n\nReply with the option code only.`
- `noul` without criteria descriptions: `\n\nReply with yes or no only.`
  With criteria: `\nYes: <desc or None>` / `\nNo: <desc or None>` lines first.
- `score`: `\n\n` then `<level_index> <description>\n` per level, then
  `\nReply with a single digit 0-<n-1> only.`

User text (state, instructions, descriptions) is escaped before rendering
(`server_decision_context::d1_break`): every control-token spelling in the text
gets a U+200B zero-width space after its first character, so request text cannot
smuggle special tokens. Non-string instructions/descriptions go through Python
`str()` semantics (`decision_py_text`), and for `choice` a falsey description is
written as the key. There is no BOS prepended by the tokenizer
(`add_bos_token=false`); `<|startoftext|>` is in the template text itself.

### 2.2 Label codes (what is read out of the logits)

The answer is **not** generated; logits are read at prompt positions. Upstream
`server_decision_context::d1_labels` picks, per option, a token group:

- `noul`: `true` -> tokens of `yes`/`Yes`/`YES` that are single tokens;
  `false` -> `no`/`No`/`NO`. Option order in the question is `[true,false]`
  (`noul_true_first`).
- `score`: the single token of the level's decimal key (`"0".."9"`; max 10 levels).
- `choice`: codes are the keys if all keys are single letters, else `A,B,C,...`
  (for lfm3-d1, `AA,AB,...` past 26). The template prints these codes as labels
  (`o.label`). Each code's group is its bare token plus its `" "+code` token if
  single-token.

A group's score is the **max logit over its tokens** (`tools/server/
server-context.cpp`, decision score extraction). `n_variants` is 1 for d1 (no
option-order reversal averaging).

### 2.3 Where the logits come from: one packed, noncausal pass

Upstream packs a request's questions after one shared state
(`server_decision_context::fill_task_set`, default set size 16,
`COMMON_DECISION_LFM3_D1_SET_SIZE`; at most 256 readout positions per pass,
`COMMON_DECISION_LFM3_D1_MAX_OUTPUTS`):

```text
<|startoftext|><|im_start|>user\n<media><state>\n\n\nQUESTION:\n<q1 prompt tail>
<|im_end|>\n<|im_start|>assistant\n<think></think>          <- q1 read here (last token)
QUESTION:\n<q2 prompt tail>...                              <- q2 read at its last token
```

Each question after the first is appended as `QUESTION:\n` (+ its lone-prompt
suffix, tokenized separately so BPE never merges across the boundary), and
carries a per-token **attention scope** id (`task.decision.attn_scope`):
scope 0 is the shared head (media + state + q1), scope `k+1` is question k.
In the graph (`src/llama-graph.cpp:fill_mask`) tokens only attend within the
same scope (scope 0 attends to everything from scope 0), so questions cannot
see each other but every question sees the state. `set_size` (1 = one prompt
per question, the simple case) and shrinking to fit `--ubatch-size` are also
supported; answers change slightly with set size because the packed context
changes — the reference behaviour at the default 16 is the golden (§5).

The graph itself is noncausal (`src/models/lfm3.cpp:graph<true>`,
`LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY`):

- Full-attention layers: bidirectional within the scope (no future mask).
- SWA layers: stay **causal** with the 256 window.
- ShortConv layers: **centered** — `src/models/lfm-base.cpp:build_lfm_shortconv`
  (decision overload) pads 3 columns left and 3 right instead of prepending
  state, so each position also reads 3 future positions.
- No KV cache / recurrent state: the whole prompt is one batch
  (`build_attn_inp_no_cache`), no batching of concurrent requests, logits kept
  for at most 256 positions.

For the three base types every readout is at offset 0 (the last token of a
question's segment — right after `<think></think>`). Typed questions (§2.5)
read at the colon tokens of slot lines after the assistant header
(`d1_readout` offsets are negative from the last token).

### 2.4 Formulas for noul / choice / score

`server_decision_context::format_answer`, non-typed path. One temperature for
all three types here: `T = 1.3373984098434448` (lookup `<type>.<bucket>` then
`<type>`, bucket by option count; this file has only `<type>`).

```text
p_i = exp((logit_i - max_j logit_j) / T) / Σ_j exp((logit_j - max_j logit_j) / T)
```

- `noul`: answer `{"type":"noul","noul":p_true}`.
- `choice`: `choice` = argmax key; `probabilities` = `{key: p_i}`;
  `confidence` = `max p_i` (lfm3-d1 rule in `get_decision_confidence`, *not*
  the TypeSafe uniform-normalized formula other models use).
  With request field `abstain_below` in (0,1]: if an option's description/key
  reads "I don't know…" and the best other option's share of the remaining
  mass is below it, that option wins (`decision_abstain_option`).
- `score`: `probabilities` per level; `legend` = `{"0": desc, ...}`;
  `confidence` = `max p_i`; `score` readout by request `score_readout`
  (default `"median"`): first level whose cumulative probability reaches 0.5.
  `"mean"` = `Σ i·p_i` (unrounded), `"argmax"` = most probable level.

### 2.5 Typed questions (upstream now implements them; GGUF README says "not yet")

`multiple` (choice), `number`, `box`, `boxes` are written by
`d1_typed_text` instead of the template tail, starting from a noul-shaped head.
They read at several positions: `multiple` = one yes/no readout per option at
`"<key json>:"` slot colons; `number` = one readout at the last token over a
grid of ≤128 values (`range`, `step`, `unit`); `box` = 5 readouts
(present + 4 edges) at `present:`/`top:`/... colons; `boxes` = 5 per instance,
≤16 instances, exactly one picture required.

Their answers go through **calibration tables** instead of temperature:
`p_raw -> decision_through(knots, p)` (piecewise linear through increasing
`(raw, calibrated)` knots, flat past the ends; knots swapped for the number
quantiles). Table names: `multiple`, `estimate`, `found:box`, `box`,
`found:boxes`, `boxes` (plus `found:text/number/date` for the extraction types
upstream parses but this server does not expose). **This GGUF has no tables**,
so `decision_through` is the identity here and e.g. `multiple` is plain
`p(yes) = 1/(1+exp(logit_no - logit_yes))`, `choices` = options with p ≥ 0.5;
`number` = softmax over the grid, median grid value + `[q10, q90]` interval.
Box edges: per-edge softmax over 1000 values `0..0.999` (or 128 codes), edge =
first value reaching cumulative 0.5, then crossed edges are repaired to one
bin around their midpoint; `box` is null when calibrated `found < 0.5`.

Recommendation: implement typed types in phase 3 (§4) but only after the three
base types match goldens; they are not needed for the README examples.

### 2.6 Request / response schema (`POST /v1/systemone`)

Request (400 on invalid, 501 if the model is not a decision model or media is
sent without images support):

```jsonc
{
  "state": "text" | <any JSON> | null,          // null allowed for lfm3-d1
  "images": ["data:image/...;base64,..."],      // alias "files", "audio"; ≤16 for lfm3-d1
  "set_size": 16,                               // optional, ≥1
  "score_readout": "median",                    // optional: mean|median|argmax
  "abstain_below": 0.4,                         // optional, (0,1]
  "questions": {
    "refund":  {"type":"noul",   "instructions":"Is the customer asking for a refund?"},
    "team":    {"type":"choice", "instructions":"Which team?",
                "criteria":{"billing":"Charges, refunds, invoices", "...": null}},
    "urgency": {"type":"score",  "instructions":"How urgent?",
                "criteria":["Can wait","Today","Blocking now"]},   // 2..10 levels
    "topics":  {"type":"choice", "multiple":true, "instructions":"...", "criteria":{...}},
    "count":   {"type":"number", "instructions":"...", "range":[0,10], "step":1, "unit":"items"},
    "where":   {"type":"box",    "instructions":"..."},
    "things":  {"type":"boxes",  "instructions":"...", "max":4}
  }
}
```

Limits: ≤255 options per question; whole prompt must fit one batch
(`-b`/`-ub` in llama.cpp; see §3.2 for pictures).

Response:

```jsonc
{"model": "<name>",
 "answers": {
   "refund":  {"type":"noul","noul":0.9977},
   "team":    {"type":"choice","choice":"billing",
               "probabilities":{"billing":0.9787,"technical":0.0093,"fraud":0.0120},
               "confidence":0.9787},
   "urgency": {"type":"score","score":0,                      // median: integer level
               "legend":{"0":"Can wait","1":"Today","2":"Blocking now"},
               "probabilities":{"0":0.8794,"1":0.1129,"2":0.0077},"confidence":0.8794}},
 "usage": {"input_tokens":126, "output_tokens":0}}
```

Typed answers: `multiple` -> `{"type":"choice","choices":[...],"probabilities":{...}}`;
`number` -> `{"type":"number","number":<median>,"interval":[q10,q90],"unit":...}`;
`box` -> `{"type":"box","box":{"top":..,"bottom":..,"left":..,"right":..}|null,
"found":..,"confidence":..}`; `boxes` adds `count`, `at_least`, `presence[]`.

Errors are `{"error":{...}}` with HTTP 400 (bad request) / 501 (not a decision
model, or media unsupported); NaN/+inf logits error out as "the model could
not evaluate the decision".

## 3. Vision path (`lfm3vl` mmproj)

Upstream: `tools/mtmd/models/lfm3vl.cpp:mtmd_graph_lfm3vl::build`,
`tools/mtmd/mtmd-model.cpp` (loader, `PROJECTOR_TYPE_LFM3VL` case),
`tools/mtmd/mtmd-image.cpp:mtmd_image_preprocessor_lfm3vl`.

### 3.1 Architecture

- Patch embed: two F16 temporal-slice conv kernels (`v.patch_embd.weight{,.1}`),
  16x16 patches, 3 channels; a still image sums both slices
  (`build_inp_temporal_merge`), video pairs frames through them.
  Each patch vector is `[3*16*16]=768` floats in raster order.
- RMSNorm (`embedding_norm`, eps 1e-5, weight only), then 14 pre-norm blocks,
  no post-norm, no biases anywhere except the projector:
  - Conv blocks (8, layers `0,1,3,5,7,9,11,13`): `ln1` -> `in_proj` to
    `3*1024` split as `(first, middle, third)` -> `first ⊙ third` -> 3x3
    depthwise spatial conv (padding 1, on the 2D grid) -> `⊙ middle` ->
    `out_proj` -> residual. (Same B/C/x gating shape as text ShortConv, but a
    2D depthwise conv instead of the 1D causal one, and raster order — the 2x2
    interleave waits for the projector.)
  - Attention blocks (6): `ln1` -> Q `[16,64]`, K/V `[8,64]` (GQA), per-head
    RMSNorm `attn_q_norm`/`attn_k_norm` `[64]`, 2D RoPE (vision type, theta
    1e6, sections `[16,16,0,0]` of the 64 dims: first quarter by y, second by x,
    positions supplied per patch by `mtmd-subcontext.cpp`), full bidirectional
    attention, `attn_out` -> residual.
  - Both: `ln2` -> SwiGLU MLP (`ffn_gate/up/down`, silu, no biases) -> residual.
- Projector: LayerNorm (`mm.input_norm`, eps 1e-6, weight+bias) -> 2x2 spatial
  interleave (merge, raster order preserved) -> `mm.0` `[4096,4096]` ->
  GELU (erf) -> `mm.2` `[4096,2048]`. Output rows are 2048-dim LM embeddings,
  one per merged token, in merged-grid row-major order.

### 3.2 Preprocessing and token budget

`mtmd_image_preprocessor_lfm3vl` inherits Qwen3-VL `smart_resize`
(`mtmd-image.cpp:smart_resize`): factor = `patch*merge = 32`, round each side
to a multiple of 32 (half-even rounding), then scale to fit
`[65536, 16777216]` pixels if outside. Resize is bicubic, no letterbox/pad.
If `clip.vision.image_input_max_pixels` were present (>0), images above it are
bicubic-downscaled to it first (upstream server docs cite 1638400 for such
conversions; absent here, so skipped).

Merged tokens per picture = `(w/32)*(h/32)`. Hard caps in upstream:
`set_limit_image_tokens(65536/1024=64, min(4096, 16777216/1024))` — at most
**4096 merged tokens per picture** — and the server further caps image tokens
to fit the ubatch (observed: capped to 2116 at `-ub 8192` by default;
`--image-max-tokens` raises it toward 4096). The GGUF README states the rule
as "a picture takes at most half of `-ub`": `-b 8192 -ub 8192` keeps the full
4096. In ternshift terms: reject/warn when one packed prompt exceeds the
batch budget the Vulkan/CPU prefill can take in one pass (§4).

Image positions fed to the LM are sequential (one position per merged token);
the 2D positions above are internal to the ViT. Injection uses the existing
`Multimodal_Input`/`Embedding_Span` mechanism (`src/model/multimodal.odin`):
one placeholder token per picture in the prompt text is expanded to
`n_tokens` rows — but note the template puts media *before* the state text,
right after `<|im_start|>user\n`, and there is no `<|image|>` pad token in the
text (the marker is replaced by the chunk). Ternshift's LFM3 path currently
rejects images (`src/cli_multimodal.odin:prepare_image_prompt`).

### 3.3 Video (later)

Upstream (`mtmd_video_config_init`, `tools/mtmd/mtmd-helper-video-ffmpeg.cpp`):
ffmpeg extracts frames at **2 fps**, clamped to `[4, 768]` frames (384 for
lfm3-omni), frame size from the same smart_resize with
`shortest_edge=4096, longest_edge=25165824, temporal_patch_size=2`; frames are
paired through the two patch-embed slices. For lfm3-d1 the soundtrack is
dropped and pixel aspect ratio is ignored (`no_soundtrack`, `no_pixel_aspect`
in `fill_task`). Ternshift has no video path; note as optional/later (§4 P6).

### 3.4 Versus what `src/mmproj` already has

Reusable as-is: `mmproj.open` metadata parsing (it already maps
`"lfm3vl"` -> `.LFM3VL`), `decode_image_file`/`decode_data_uri`,
`smart_resize_dims` (same algorithm), `resize_bicubic_rgb` (PIL bicubic),
`cpu` matmul/embed helpers, `Encoded_Image` (but `n_pos` here is `n_tokens`,
sequential, like inkling2v — not Qwen3-VL M-RoPE), and the `pool` threading.

New: the whole encoder (`vit_lfm3vl.odin`) — patch embed with two temporal
slices, RMSNorm (weight-only) blocks, conv blocks with a 3x3 depthwise conv,
GQA attention with per-head RMSNorm and vision 2D RoPE, GELU-erf projector
with an input LayerNorm (with bias). None of qwen3vl (learned pos-embd, fused
QKV, LayerNorm with biases, deepstack) or inkling2v (CLS token, pos-embd,
LayerScale, GELU MLP with different shapes) shares these pieces beyond the
helpers above. `Vision_Config` also needs `image_input_max_pixels` and
`head_count_kv` fields, and `Projector`/`close` need the new weights struct.
The encoder is CPU-only first, matching the existing mmproj design.

## 4. Proposed implementation plan (phased)

Gates per `AGENTS.md`: `mise run check` + `mise run test` for any code change;
`mise run test --models` (via `src/modeldir`, `TERNSHIFT_MODEL_DIR`) for model
tests; ASan if allocator/container code is touched. No weight is ever
reformatted: logits are read from stored Q4_K_M/Q6_K weights as-is.

**P0 — config surface.** `src/model/lfm3_weights.odin`: add to `LFM3_Config`
`causal: bool` (default true), `decision_type` ("" or `"lfm3-d1"`),
`decision_temperature_noul/choice/score` (f32, default 1), and optional
calibration tables (name -> []pair; parse `lfm3.decision.calibration.<name>`
flat `[raw,cal,...]` arrays if present). Validate: decision type without
`causal=false` is rejected for the decision path only (generative LFM3 files
keep working). Tests: synthetic-header config parse via existing GGUF test
helpers; real-file load in `--models` mode.

**P1 — CPU noncausal forward + readout (text only, one question per prompt).**
New `src/model/lfm3_decision.odin`; touch `src/model/lfm3_forward.odin`,
`src/cpu/attention.odin`, `src/cpu/shortconv.odin`:

- Stateless batch entry `lfm3_decision_forward` (no `LFM3_State` advance):
  whole prompt tokenized, zero ShortConv history, KV built in-arena.
- ShortConv centered: new `shortconv_centered_prefill` — window = 3 zero/tap
  columns left + sequence + 3 zero columns right (l_cache 7), `y_t` uses taps
  `t-3..t+3`. Must equal the causal kernel fed with explicit padding.
- Full attention bidirectional within scope: new attention mode (flag on
  `cpu.attention_config` or a separate packed kernel) where every query row
  attends to all keys in its scope; SWA layers reuse the existing causal
  windowed kernel unchanged.
- Logits only at requested positions: extend the `.All` mode with a position
  list (or compute `.All` and slice — simpler first cut, 256 positions max
  upstream but simpler to materialize all logits for one prompt).
- Readout helper: given token groups (`[][]i32`) and positions, `scores[i] =
  max logit in group i` — the exact upstream extraction.

**P2 — prompt + answer semantics.** New package `src/decision/`
(`doc.odin`, `request.odin`, `prompt.odin`, `answer.odin`, tests):

- JSON request parse (state string/JSON/null, questions object in request
  order, criteria validation errors mirroring §2.6 limits).
- Prompt renderer hardcoded from §2.1 (no Jinja in ternshift): template text,
  `d1_break` escaping (needs control-token spellings from the tokenizer),
  Python-`str()` for non-string instructions/descriptions, label-code
  assignment per §2.2 (tokenize candidate codes with the LFM3 tokenizer,
  single-token + distinctness rules, pool fallback `A..Z, 00..99, a..z, #n, AA..`).
- Packed sets: first `set_size=1`; then packed rendering with attention scopes
  (scope array plumbed into P1) and the 256-position/set shrink rules.
- Answer formulas §2.4 (+ `score_readout`, `abstain_below`); typed types (§2.5)
  after base types pass goldens, with calibration-table lookup from P0.

**P3 — serve endpoint.** `src/cli_serve.odin`: route `POST /v1/systemone`
(worker job like completions, no streaming); model without
`decision.type=lfm3-d1` -> 501; generate endpoints on a decision model -> 501
text ("use /v1/systemone", as upstream). `usage.input_tokens` counts packed
prompt tokens, `output_tokens=0`. CLI: `--mmproj` accepted but vision questions
rejected until P5. Also gate `serve_prefill` checkpoint reuse off for decision
prompts (packed scopes make prefix caching unsound in general).

**P4 — Vulkan.** `src/model/lfm3_vk*.odin`: noncausal variant of the LFM3
prefill graph — bidirectional full-attention masks within scopes, centered
ShortConv taps, logits at readout positions only. Reuse the shared-kernel
parts per `AGENTS.md` (extend, don't fork, wherever the mask/padding is the
only difference). CPU-native first; Vulkan lands when CPU matches goldens.

**P5 — vision.** `src/mmproj/vit_lfm3vl.odin` + loader/types changes (§3.4);
`encode_image` case `.LFM3VL`; `src/model/multimodal.odin` LFM3 embedding-span
input (sequential positions); `src/cli_multimodal.odin` allow `.Lfm3` when the
file is a decision model with an lfm3vl projector; media markers placed before
the state per §2.1; enforce the per-picture/ubatch budgets (§3.2).
Optional pre-cap: parse `clip.vision.image_input_max_pixels` when present.

**P6 — video (later, optional).** ffmpeg subprocess frame extraction (2 fps,
clamp 4..768, no soundtrack, no PAR), frame pairs through both patch slices,
one media chunk for the whole clip. Only if picture support is landed and
there is demand; `files` video data URLs rejected with 501 until then.

Tests to write:

- Unit (no model): prompt rendering goldens per type (incl. criteria/no-criteria
  noul, underscore keys, JSON instructions, `d1_break` on a fake special token);
  label-group selection with a stub tokenizer; softmax/temperature, median/
  mean/argmax readouts, abstain rule, confidence = max-prob, calibration
  interpolation incl. flat ends; centered-ShortConv vs naive reference;
  bidirectional attention vs naive reference; request validation errors.
- Model tests (`--models`, gated, `src/modeldir`): add
  `D1_RELS`/`D1_MMPROJ_RELS` (`LiquidAI/d1-2B-GGUF/d1-2B-Q4_K_M.gguf` style
  rels, `resolve_first`); load + config assertions (287 tensors mapped,
  decision keys); CPU decision probabilities vs §5 goldens (top-1 exact,
  probabilities within 2e-2 abs — judge by top-1/KLD per `AGENTS.md`, not
  bitwise); packed (3 questions, set_size default) vs lone goldens; Vulkan
  logits vs CPU logits at readout positions; mmproj encode of a small fixture
  image (token count from smart_resize, embedding mean/abs-max vs golden);
  image question end-to-end vs §5.
- Serve test: `/v1/systemone` happy path + 501 on a generative LFM3 (gated).

## 5. Reference-output recipe (goldens)

llama.cpp ≥ b11960, CPU (use `-ngl 0` for a quick capture; numbers below were
captured on CPU at commit `2d69dd657`):

```bash
llama-server -m <d1-2B-Q4_K_M.gguf> --mmproj <mmproj-d1-2B-Q8_0.gguf> \
  -ngl 0 -b 8192 -ub 8192 -c 8192 --port 8080 --host 127.0.0.1 &
```

Text (one packed pass, default set size):

```bash
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "I was charged twice this month, please refund one of them.",
  "questions": {
    "refund":  {"type":"noul","instructions":"Is the customer asking for a refund?"},
    "team":    {"type":"choice","instructions":"Which team should handle this?",
                "criteria":{"billing":"Charges, refunds, invoices","technical":"App or site faults","fraud":"Suspected unauthorised use"}},
    "urgency": {"type":"score","instructions":"How urgent is this?",
                "criteria":["Can wait","Today","Blocking the customer now"]}}}'
# {"refund":{"type":"noul","noul":0.9976622016043059},
#  "team":{"type":"choice","choice":"billing","confidence":0.9786771736657924,
#          "probabilities":{"billing":0.9786771736657924,"technical":0.009296855868321,"fraud":0.012025970465886545}},
#  "urgency":{"type":"score","score":0,"confidence":0.8794279888832911,
#             "legend":{"0":"Can wait","1":"Today","2":"Blocking the customer now"},
#             "probabilities":{"0":0.8794279888832911,"1":0.11288161510390396,"2":0.007690396012804874}}}
# usage.input_tokens = 126
```

Same question with `"set_size":1` (lone prompt): `noul = 0.9974581340601745`,
`input_tokens = 41` — use both to pin the packed-scope behaviour.

Typed (note: identity calibration in this file, `score_readout:"mean"`):

```bash
# state "The ticket has 3 items and is about billing and delivery."
# topics: multiple choice billing/delivery/login; count: number range [0,10]
# -> topics.choices ["billing","delivery"],
#    probabilities {billing 0.9981614957295418, delivery 0.9839877881390281, login 0.0013307996169693375}
# -> count.number 4.645669291338582 (grid step 10/127), interval [0.15748031496062992, 6.850393700787402]
```

Image (640x488 JPEG -> smart_resize 640x480 -> 300 merged tokens; +text = 350):

```bash
# state null, one image, questions pic (choice, 1 option) + has (noul)
# -> pic.choice "photo" p=1.0; has.noul = 0.9435575386054207; input_tokens 350
# box question on the same picture:
# -> {"type":"box","box":{"top":0.045,"bottom":0.971,"left":0.012,"right":0.967},
#     "found":0.9551311347538365,"confidence":0.8671875}; input_tokens 395
```

Startup log confirms the gates: `decision model type: lfm3-d1` and
`image max tokens is capped to 2116 by default, the model supports up to 4096`.

## 6. Open questions

1. Calibration tables: absent in this Q4_K_M file but the converter supports
   them per checkpoint. Check other d1-2B quants and the HF `calibration.json`
   before deciding P0 must parse them (recommended: parse anyway, identity is
   the empty case).
2. `clip.vision.image_input_max_pixels` absent here vs 1638400 cited in
   upstream server docs for other conversions — confirm against a fresh
   conversion of the HF checkpoint; affects only P5 preprocessing.
3. The GGUF README says `multiple`/estimates/boxes are "not supported yet",
   but current upstream implements them (§2.5). HF card additionally advertises
   text/number/date *extraction*, which upstream's server does not expose as a
   question type. Scope decision needed (recommend: base three first, typed
   second, extraction never unless upstream defines it).
4. Audio: this is `lfm3-d1` (no audio); `lfm3-d1-omni` files share most of
   this spec plus spoken questions — out of scope here, but P2's parser should
   not preclude it.
5. Exact server-side image-token cap formula (2116 at ubatch 8192 vs the
   README's "half of ubatch" = 4096): only matters for matching rejection
   behaviour, not for numerics. Ternshift should pick one budget rule and
   document it.
6. Vulkan: whether the existing LFM3 VK prefill can express scope-masked
   bidirectional attention and centered ShortConv by parameterization, or
   needs a separate graph — to settle in P4 with a measurement, per
   `AGENTS.md` shared-kernel rules.
