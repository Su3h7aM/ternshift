# LFM3 architecture and tokenizer reference

## Model layout

The 24-layer LFM3 graph uses `head_count_kv[layer] == 0` to select ShortConv; nonzero selects attention. The observed layout is 13 ShortConv layers at `0,1,3,5,…,23`, and 11 attention layers at `2,4,…,22`. Attention layers `4,8,12,16,20` use sliding-window attention (SWA); the remaining attention layers use full attention. `n_embd=2048`, `n_ff=7680`, 16 query heads, 4 KV heads, head dimension 128. The output embedding is tied to `token_embd.weight`; `output.weight` is absent.

Each layer applies attention RMSNorm, its ShortConv or attention mixer, optional post-attention RMSNorm, then a residual add. Next it applies FFN RMSNorm, SwiGLU (`down(silu(gate(x)) * up(x))`), optional post-FFN RMSNorm and a second residual add. Final RMSNorm feeds tied-embedding logits. Both post norms exist on all observed layers. RMS epsilon is `1e-5`.

## ShortConv

`shortconv.in_proj` produces `3 * 2048` channels split in this exact order:

- `B = rows[0:2048]`
- `C = rows[2048:4096]`
- `x = rows[4096:6144]`

The projection computes `B ⊙ x`; there is no sigmoid. The causal convolution output is multiplied by `C`, then passed through `shortconv.out_proj`:

```text
y = out_proj(C ⊙ conv1d(B ⊙ x))
```

`l_cache=7` means six retained input columns (`d_conv=l_cache-1`). The convolution weight has seven taps. Tap 0 multiplies the oldest state element and tap 6 the current input. For channel `c` and token `t`, `y[c,t] = Σ(i=0..6) state_or_input[i+t,c] * weight[i,c]`. State is six columns by 2048 channels, F32; the convolution weight is always F32. Stateful decoding prepends the six cached columns and stores the newest six columns afterward. The zero-state path prepends six zero columns. The noncausal decision path uses three columns of left padding and three of right padding.

## Attention

Projection dimensions are Q `[128,16,T]` and K/V `[128,4,T]`. Apply `attn_q_norm[128]` and `attn_k_norm[128]` independently to each head after projection and before RoPE, with RMS epsilon `1e-5`. Attention is scaled dot product with `1/sqrt(128)`. There are no QKV biases. `sigmoid(attn_gate @ h)` yields one scalar per query head; multiply each head's attention result by its gate before reshaping and `attn_output` projection.

RoPE is NEOX pairing. Full attention uses `rope_freqs.weight`, a 64-entry partial-RoPE factor vector: 32 ones followed by 32 values of `1e30`. Thus only the first 64 of 128 dimensions rotate (pairs `(j,j+64)`, `j=0..31`); the other dimensions are unchanged. Full-attention base is `1e6`. SWA uses base `1e4`, without the factor tensor. Both use scale 1.

SWA window is 256 positions with standard causal masking: keys are visible when `0 <= query_pos-key_pos < 256`; full attention is causal without that window. The SWA layers are `4,8,12,16,20`.

## Weight types observed in Q4_K_S

Embedding is Q6_K; one-dimensional norms and ShortConv kernel are F32. FFN gate/up are Q4_K; FFN down is Q5_K for layers 0–2, Q4_K thereafter. Attention projections are Q4_K except the first four `attn_v` tensors in layer order, which are Q5_K. `attn_q_norm` and `attn_k_norm` are 128-element F32 vectors.

## Tokenizer: `gpt2` with `lfm2` pre-tokenizer

Vocabulary size is 128000. The pre-tokenizer uses the Llama 3 regex:

```regex
(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

It operates on raw UTF-8 bytes, without NFC normalization or metaspace. GPT-2 byte-to-Unicode mapping is enabled. `ignore_merges=true`: if a complete regex piece is already a vocabulary token, it is emitted directly; otherwise ordinary ranked BPE merges run. Special tokens are split first when special-token parsing is enabled. `add_bos=true` is the pre-tokenizer configuration, but these observed GGUFs set `add_bos_token=false`; standard inference therefore does not prepend BOS. `clean_spaces=false`, `add_space_prefix=false`, and `escape_whitespaces=false`.

The LFM3 Q4_K_S and Polaris-4K files share identical tokenizer metadata and token IDs. See [baseline_metrics.md](baseline_metrics.md) for reference prompt IDs and specials.
