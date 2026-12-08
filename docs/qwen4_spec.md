# Qwen4 architecture and tokenizer reference

## Dimensions and layer schedule

The observed GGUF identifies architecture `qwen4exp`, with 41 blocks including one MTP block. The trunk has 40 layers (`0..39`); block 40 is the MTP layer (L40). Model width is 2048, vocabulary 248320, 16 attention heads, 2 KV heads, and Q/K/V head width 256. RoPE rotates 64 dimensions, uses IMROPE with sections `[11,11,10,0]`, base `1e7`, and epsilon `1e-6`.

Trunk layers where `layer % 4 != 3` are recurrent Gated DeltaNet layers: 30 layers. Layers where `layer % 4 == 3` are full-attention layers with QSA indexer: 10 layers. MTP block 40 is a full-attention + QSA block, with its own KV and indexer cache; it is not part of the 40-layer trunk. MTP is a separate context and accepts the flattened four-stream hidden state from the trunk.

## Four-stream Hyper-Connections

Residual state is `[2048,4,T]`, initialized as four copies of token embeddings. Each attention and FFN mixer has a stream norm, down/inject projection and up projection. Norm is per stream over 2048 channels; flattening is stream-major (`s*2048+c`). The low-rank projection is scaled by `1/4`, split into 256 down channels and four injection gates. Apply SiLU to down channels, project back through `w_up`, then sigmoid-gate and average the four streams:

```text
mixed[c,t] = 1/4 * Σ(s=0..3) normed[c,s,t] * sigmoid(gate[c,s,t])
inject[s,t] = 2 * sigmoid(inject_logits[s,t])
residual[c,s,t] += mixer_output[c,t] * inject[s,t]
```

The final output mixer has no injection projection and replaces a conventional output norm. Before MTP, trunk state is flattened to `[8192,T]`. MTP normalizes token embedding at width 2048 and hidden state at width 8192, combines/repeats them across streams, projects to four streams, runs the L40 attention and MoE mixers, then applies its head mixer and output projection.

## Recurrent Gated DeltaNet

Each recurrent layer projects to Q/K/V plus gate in one `attn_qkv_gate` projection. Q and K each have 16 heads × 128; V and gate each have 32 × 128. `ssm_beta_alpha` produces 32 sigmoid beta values and 32 alpha values. Per-head decay input is `ssm_a * softplus(alpha + ssm_dt.bias)`, where `ssm_a=-exp(A_log)`.

The causal depthwise convolution has kernel 4 and 8192 channels, with three cached columns. SiLU follows the convolution. Q and K are L2-normalized per 128-element head (`x / sqrt(sum(x²)+1e-6)`); V is not normalized. The recurrent state is `[128,128,32]` per layer. For each token and value head:

```text
S *= exp(g)
delta[j] = (v[j] - Σ(i) S[i,j] * k[i]) * beta
S[i,j] += k[i] * delta[j]
out[j] = Σ(i) S[i,j] * q[i] / sqrt(128)
```

The output is RMSNormed with `ssm_norm`, multiplied by `sigmoid(z)` (not SiLU), reshaped to 4096 channels and projected back to width 2048.

## Full attention and QSA

Full-attention Q is projected as `[256,16]` per token, where each head consists of 256 query values and 256 gate values. Q and K receive per-head RMSNorm before RoPE; V receives neither. Attention output is multiplied by `sigmoid(gate)` before `attn_output` projection. Scale is `1/sqrt(256)`.

QSA uses an indexer query with four 128-dimensional heads and a 128-dimensional key. Keys are grouped in pools of four. A pool key is the mean of its four raw keys, then RMSNormed and RoPE-encoded at the first member's position. The indexer query is projected, RMSNormed and RoPE-encoded. Per-pool score is the sum over four heads of `relu(q·k)/sqrt(128)`. Select up to 512 pools, then attend to their four token cells and the up to three live tail cells. The selected mask replaces the normal causal mask; pool/tail construction provides causality. This observed GGUF has no indexer `weights_proj`, so indexer head weights are uniform.

RoPE uses IMROPE pairing over the first 64 of 256 dimensions; dimensions 64–255 are copied. `sections=[11,11,10,0]`, base `1e7`, scale 1 and no YaRN extension. For text positions, the three spatial/time coordinates are equal, so the position encoding reduces to ordinary NEOX rotation on the active dimensions.

## PLE: per-layer embedding at L1

PLE runs before the L1 attention mixer. It hashes the current token and up to two previous tokens into 16 embedding heads: eight bigram heads and eight trigram heads. Hashes use the model's three 64-bit layer multipliers, head-specific offsets and vocabulary sizes. EOS and unavailable history truncate context; image positions use the configured image token. The table has shape `[128,160003584]` and is IQ4_NL in this GGUF.

PLE projects keys, values and queries, applies per-stream RMS normalization and computes a signed square-root similarity gate. The repeated gated value is normalized, passed through a dilation-3 depthwise convolution with kernel 4, and added to the four-stream residual along with the gated value. Its nine-column history is cached per sequence and layer, so chunked prefill preserves convolution context.

## MoE

Every trunk and MTP block has 256 routed experts, top-8 selection, expert width 512, and a separate shared expert of width 512. The router softmax is taken over all 256 experts before top-8 selection; selected weights are renormalized. Each routed expert computes `down(silu(gate(x))*up(x))`. The shared expert uses the same SwiGLU form and is multiplied by a sigmoid shared gate before addition to the routed output. No expert grouping or router bias is used in the observed model.

## Tokenizer: `gpt2` with `qwen4` pre-tokenizer

Vocabulary size is 248320. `qwen4` selects the `QWEN35` pre-tokenizer regex:

```regex
(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
```

The GGUF sets `ignore_merges=true` and `clean_spaces=false`. Exact whole-piece vocabulary matches take a tiktoken-style short-circuit and emit as one token; pieces without an exact match use merge ranks. These observed files declare no BOS token and `add_bos_token=false`; EOS is token 248046 (`<|im_end|>`), pad is 248044 (`<|endoftext|>`). Tokenizer examples and exact prompt IDs are in [baseline_metrics.md](baseline_metrics.md).
