# Lesson 18 — The Attention Mechanism

## Goal
Understand the attention mechanism — the single most important idea in modern AI.
Everything from BERT to GPT-4 is built on this. Master it here before Transformers.

## Prerequisites
Lesson 17 — RNNs & LSTMs

## After This Lesson You Will Be Able To
- Implement scaled dot-product attention from scratch
- Explain Query, Key, and Value — what they are and why those names
- Explain self-attention and cross-attention
- See why attention solves the long-range dependency problem

---

## The Problem Attention Solves

In an LSTM, information from early tokens must pass through ALL intermediate hidden states
to influence later tokens. For long sequences, this information gets diluted.

```
"The animal didn't cross the street because it was too tired."
                                               ↑
What does "it" refer to? "animal" — 9 tokens earlier.
An LSTM must carry this information through 9 hidden state updates.
Often, the signal is lost.
```

**Attention idea:** at each position, directly look at ALL other positions and
decide how much to "attend to" each one. No sequential bottleneck.

```
"it" directly attends to "animal" with high weight,
     ignores "street", "cross", etc.
Result: direct connection from "it" to "animal" regardless of distance.
```

---

## The Intuition: Query, Key, Value

Think of attention like a **database lookup**:

```
Query (Q)  = what you're looking for
             ("it" is looking for: what noun I might refer to?)

Keys (K)   = labels/descriptors of each item in the database
             (each token says: "here's what I contain")

Values (V) = actual content to return if you match
             (the information to copy/aggregate)

LOOKUP:
  1. Compare Query against all Keys: similarity = Q · K
  2. Normalize similarities to probabilities: softmax(Q·K / √d)
  3. Return weighted sum of Values: Attention = softmax(Q·K/√d) × V
```

The analogy breaks down slightly — in neural networks Q, K, V are all
learned projections of the same (or different) token representations.

---

## Scaled Dot-Product Attention

```
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) × V

Q:  (seq_len, d_k)  — query vectors
K:  (seq_len, d_k)  — key vectors
V:  (seq_len, d_v)  — value vectors
dₖ: dimension of keys (used for scaling)
```

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q: (batch, heads, seq_q, d_k)
    K: (batch, heads, seq_k, d_k)
    V: (batch, heads, seq_v, d_v)
    """
    d_k = Q.size(-1)

    # Step 1: Compute similarity scores
    scores = Q @ K.transpose(-2, -1)         # (batch, heads, seq_q, seq_k)
    scores = scores / math.sqrt(d_k)         # Scale: prevent dot products from being too large

    # Step 2: Apply mask (optional — for causal/padding masks)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step 3: Softmax → attention weights (sum to 1 over key dimension)
    weights = F.softmax(scores, dim=-1)      # (batch, heads, seq_q, seq_k)

    # Step 4: Weighted sum of values
    output = weights @ V                     # (batch, heads, seq_q, d_v)

    return output, weights


# Example: 3-token sequence, d_k=4
batch, seq_len, d_k = 1, 3, 4
Q = torch.randn(batch, 1, seq_len, d_k)
K = torch.randn(batch, 1, seq_len, d_k)
V = torch.randn(batch, 1, seq_len, d_k)

output, attn_weights = scaled_dot_product_attention(Q, K, V)
print(f"Output shape: {output.shape}")     # (1, 1, 3, 4)
print(f"Attention weights:\n{attn_weights[0, 0]}")  # 3×3 matrix — each row sums to 1
```

### Watch Attention Redistribute Weight, By Hand

The code above ran on `torch.randn` — real numbers in, but you never saw *why*
"it" ends up carrying "animal"'s information. Let's compute one query by hand,
using the exact sentence from the top of this lesson: **"The animal ... it"**,
with toy 2-dimensional Q/K/V vectors (real models use 64–128 dims; the arithmetic
is identical, just bigger).

```
Query is "it" asking: "what noun do I refer to?"
  Q_it     = [1.0, 0.0]

Keys are each token's "here's what I am" descriptor:
  K_The    = [0.0, 1.0]
  K_animal = [2.0, 0.0]     ← points the same direction as Q_it → will score high
  K_it     = [0.2, 0.9]

Values are each token's "here's what I'll hand over if picked":
  V_The    = [1.0, 0.0]
  V_animal = [0.0, 3.0]     ← "animal"'s payload
  V_it     = [0.5, 0.5]

STEP 1 — raw similarity: dot(Q_it, K_j)
  score_The    = 1.0*0.0 + 0.0*1.0 = 0.0
  score_animal = 1.0*2.0 + 0.0*0.0 = 2.0    ← highest, as expected
  score_it     = 1.0*0.2 + 0.0*0.9 = 0.2

STEP 2 — scale by 1/√d_k  (d_k=2, √2≈1.414)
  [0.0, 1.414, 0.141]

STEP 3 — softmax (exponentiate, normalize)
  exp:     [1.00, 4.11, 1.15]      sum = 6.26
  weights: [0.16, 0.66, 0.18]      ← "it" now attends 66% to "animal"

STEP 4 — weighted sum of Values
  output = 0.16*V_The + 0.66*V_animal + 0.18*V_it
         = [0.16,0.00] + [0.00,1.97] + [0.09,0.09]
         = [0.25, 2.06]
```

Look at that output vector: `[0.25, 2.06]`. Its second component (2.06) comes
almost entirely from `V_animal`'s `3.0`. **"it"'s new representation now mostly
*contains* "animal"'s information**, scaled down by attention weight — because
softmax handed 66% of the vote to the token whose Key pointed in the same
direction as the Query. That's the whole mechanism, in four arithmetic steps,
with nothing hidden inside a library call.

```python
import torch, torch.nn.functional as F, math

Q = torch.tensor([1.0, 0.0])
K = torch.tensor([[0.0, 1.0], [2.0, 0.0], [0.2, 0.9]])   # The, animal, it
V = torch.tensor([[1.0, 0.0], [0.0, 3.0], [0.5, 0.5]])

scores = (K @ Q) / math.sqrt(2)          # tensor([0.0000, 1.4142, 0.1414])
weights = F.softmax(scores, dim=0)       # tensor([0.160, 0.657, 0.184])
output = weights @ V                     # tensor([0.252, 2.063])
print(weights, output)                   # matches the hand calculation above
```

---

### Why Divide by √dₖ?

```
Without scaling: dot products grow with d_k.
For d_k=512: random Q and K vectors → dot products with std ≈ √512 ≈ 22.

After softmax with large values: one score dominates, all others ≈ 0.
Gradient of softmax with very large/small inputs → near zero → vanishing gradient.

Dividing by √d_k keeps dot product std ≈ 1 regardless of d_k.
Softmax operates in a stable range. Gradients flow.
```

### Deriving √dₖ From First Principles

The claim "std ≈ √d_k" isn't a rule of thumb — it follows directly from how variance
combines across independent sums. Assume each component of Q and K is drawn i.i.d. with
mean 0 and variance 1 (a reasonable model right after a well-initialized linear
projection). The dot product is a sum of d_k independent terms:
```
Q·K = Σ_{i=1}^{d_k} qᵢkᵢ
```
For independent, zero-mean qᵢ and kᵢ: `E[qᵢkᵢ] = E[qᵢ]E[kᵢ] = 0`, and
`Var(qᵢkᵢ) = E[qᵢ²kᵢ²] - E[qᵢkᵢ]² = E[qᵢ²]E[kᵢ²] - 0 = 1·1 = 1` (using independence of qᵢ
and kᵢ, and `E[qᵢ²]=Var(qᵢ)=1`). Since the d_k terms `qᵢkᵢ` are independent across i,
variances add:
```
Var(Q·K) = Σ_{i=1}^{d_k} Var(qᵢkᵢ) = d_k · 1 = d_k        →      std(Q·K) = √d_k
```
Dividing every score by `√d_k` therefore rescales the standard deviation back down to
exactly 1, **regardless of d_k** — this is why the fix is `/√d_k` and not, say, `/d_k` or a
fixed constant: it's the unique scaling that undoes the `√d_k` growth the variance-of-sums
argument predicts.

**Why unscaled variance actually breaks softmax — the gradient, derived.** The softmax
Jacobian is `∂softmax(z)ᵢ/∂zⱼ = softmax(z)ᵢ(δᵢⱼ - softmax(z)ⱼ)`. When one score dominates
(`softmax(z)ᵢ ≈ 1` for the max, ≈0 for the rest), every entry of this Jacobian involves a
factor `softmax(z)ᵢ(1-softmax(z)ᵢ) ≈ 1×0 = 0` for the dominant index and
`softmax(z)ⱼ(1-softmax(z)ⱼ) ≈ 0×1 = 0` for the rest — the *entire* Jacobian collapses
toward the zero matrix. That is the literal mechanism of "vanishing gradient through
softmax": it isn't metaphorical, it's `p(1-p) → 0` as `p → 0` or `p → 1`.

**Numeric example — saturation with and without scaling, d_k=64.** With d_k=64, the
variance argument predicts std ≈ √64 = 8, so raw scores in the range of ±24 (3 standard
deviations) are typical. Take raw scores `[24, 3, -5]` for a query against three keys:
```
UNSCALED:
  exp: [e^24, e^3, e^-5] = [2.65×10^10, 20.09, 0.0067]     sum ≈ 2.65×10^10
  weights ≈ [1.0000000, 7.6×10⁻¹⁰, 2.5×10⁻¹³]

  Gradient factor for the dominant weight: p(1-p) = 1.0×(1-1.0) ≈ 0     ← dead gradient
```
Now scale by `1/√64 = 1/8` first: scores become `[3, 0.375, -0.625]`:
```
SCALED:
  exp: [e^3, e^0.375, e^-0.625] = [20.09, 1.455, 0.535]     sum ≈ 22.08
  weights ≈ [0.910, 0.0659, 0.0242]

  Gradient factor for the top weight: p(1-p) = 0.910×0.090 ≈ 0.082      ← healthy, non-zero
```
Same underlying relative preference (the first key is clearly favored), but the scaled
version keeps a **usable, non-vanishing gradient** (0.082 vs ≈0) while still expressing a
strong (91%) preference — this is the entire point of the `√d_k` scaling: it controls
*how peaked* the softmax gets without changing *which* key wins.

### Deriving the Attention Backward Pass

Let `A = softmax(S)` where `S = QKᵀ/√d_k`, and `Output = AV`. Given the upstream gradient
`dOutput = ∂L/∂Output`, derive `∂L/∂Q`, `∂L/∂K`, `∂L/∂V`.

**Step 1 — gradient w.r.t. V.** `Output = AV` is linear in V, so:
```
∂L/∂V = Aᵀ · dOutput
```

**Step 2 — gradient w.r.t. A.** Also linear in A (for fixed V):
```
∂L/∂A = dOutput · Vᵀ
```

**Step 3 — gradient w.r.t. S, through the softmax.** Using the softmax Jacobian from above,
row by row: `∂L/∂Sᵢⱼ = Aᵢⱼ·(∂L/∂Aᵢⱼ - Σₖ Aᵢₖ·∂L/∂Aᵢₖ)`. In vectorized form per row i (let
`dAᵢ = ∂L/∂Aᵢ` be row i of `∂L/∂A`):
```
∂L/∂Sᵢ = Aᵢ ⊙ (dAᵢ - (Aᵢ · dAᵢ)·1)
```
where `Aᵢ·dAᵢ` is a scalar (dot product) broadcast across the row — this is the standard
"subtract the weighted average, then rescale by the probability" pattern that shows up
anywhere softmax needs to be backpropagated through.

**Step 4 — gradient w.r.t. Q and K, through the scaled dot product.** Since
`S = QKᵀ/√d_k`, `∂S/∂Q = Kᵀ/√d_k` and `∂S/∂K = Qᵀ/√d_k` (standard matrix-calculus results
for a bilinear form), giving:
```
∂L/∂Q = (∂L/∂S) · K / √d_k
∂L/∂K = (∂L/∂S)ᵀ · Q / √d_k
```
Every one of these four gradients (`∂L/∂Q, ∂L/∂K, ∂L/∂V`, plus the intermediate `∂L/∂S`) is
itself just a matrix multiplication — which is precisely why attention is efficient to
train on GPUs: forward *and* backward are both dominated by a handful of large matmuls, not
by any sequential recurrence.

---

## Self-Attention — Attending to Yourself

In self-attention, Q, K, and V all come from the SAME sequence:

```python
class SelfAttention(nn.Module):
    def __init__(self, d_model, d_k, d_v):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_k, bias=False)
        self.W_K = nn.Linear(d_model, d_k, bias=False)
        self.W_V = nn.Linear(d_model, d_v, bias=False)

    def forward(self, x):
        # x: (batch, seq_len, d_model) — same sequence for Q, K, V
        Q = self.W_Q(x)   # (batch, seq_len, d_k)
        K = self.W_K(x)   # (batch, seq_len, d_k)
        V = self.W_V(x)   # (batch, seq_len, d_v)

        Q = Q.unsqueeze(1)  # add head dimension: (batch, 1, seq_len, d_k)
        K = K.unsqueeze(1)
        V = V.unsqueeze(1)

        output, weights = scaled_dot_product_attention(Q, K, V)
        output = output.squeeze(1)  # (batch, seq_len, d_v)
        return output, weights
```

Self-attention lets each position gather information from all other positions.
In "The cat sat on the mat", "cat" can attend to "sat" (learns: I am the subject of this verb)
and "mat" can attend to "on" (learns: I am the object of this preposition).

---

## Causal (Masked) Self-Attention — For Language Generation

For autoregressive generation (predicting the next token), a position can only
attend to PREVIOUS positions, not future ones:

```python
# Create a causal mask: position i can only attend to positions ≤ i
def causal_mask(seq_len):
    mask = torch.tril(torch.ones(seq_len, seq_len))  # lower triangular
    return mask

# Example for seq_len=4:
# [[1, 0, 0, 0],
#  [1, 1, 0, 0],
#  [1, 1, 1, 0],
#  [1, 1, 1, 1]]
# Position 2 can attend to positions 0, 1, 2 but NOT 3 (future)

mask = causal_mask(seq_len)
output, weights = scaled_dot_product_attention(Q, K, V, mask=mask)
```

GPT uses causal self-attention. BERT uses full (bidirectional) self-attention.

---

## Multi-Head Attention — The Real Thing

Instead of one attention operation, run h parallel attention heads:

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads   # each head's dimension

        self.W_Q = nn.Linear(d_model, d_model)   # projects to all heads at once
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)   # output projection

    def split_heads(self, x, batch):
        # (batch, seq, d_model) → (batch, heads, seq, d_k)
        x = x.view(batch, -1, self.num_heads, self.d_k)
        return x.permute(0, 2, 1, 3)

    def forward(self, x, mask=None):
        batch = x.size(0)

        Q = self.split_heads(self.W_Q(x), batch)   # (batch, heads, seq, d_k)
        K = self.split_heads(self.W_K(x), batch)
        V = self.split_heads(self.W_V(x), batch)

        attn_output, _ = scaled_dot_product_attention(Q, K, V, mask)
        # attn_output: (batch, heads, seq, d_k)

        # Concatenate heads: (batch, seq, d_model)
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()
        attn_output = attn_output.view(batch, -1, self.d_model)

        return self.W_O(attn_output)   # final linear projection
```

### Why Multiple Heads?

```
Each head can attend to different types of relationships:
  Head 1: syntactic relationships (subject-verb agreement)
  Head 2: coreference ("it" → "animal")
  Head 3: positional proximity
  Head 4: semantic relatedness

A single attention head must "average" all these signals.
Multiple heads learn specialized attention patterns simultaneously.
This is empirically crucial — single-head attention is significantly worse.
```

---

## Cross-Attention — For Encoder-Decoder

In translation (French → English), the decoder uses cross-attention to attend to
the encoder's representations:

```
Q comes from: decoder (English being generated)
K comes from: encoder (French input)
V comes from: encoder (French input)

"Querying the French encodings with what we're generating in English"
```

```python
def cross_attention(decoder_q, encoder_kv, mask=None):
    """
    decoder_q: (batch, tgt_len, d_model) — from decoder
    encoder_kv: (batch, src_len, d_model) — from encoder
    """
    Q = W_Q(decoder_q)
    K = W_K(encoder_kv)
    V = W_V(encoder_kv)
    return scaled_dot_product_attention(Q, K, V, mask)
```

---

## Visualizing Attention

Attention weights are interpretable:

```python
# After computing attention weights (seq × seq matrix):
import matplotlib.pyplot as plt
import seaborn as sns

tokens = ["The", "cat", "sat", "on", "the", "mat"]
weights = attn_weights[0, 0].detach().numpy()  # one head, one sample

sns.heatmap(weights, xticklabels=tokens, yticklabels=tokens, cmap='Blues')
plt.title("Attention weights — Head 1")
# Dark cell (row=i, col=j) means token i attends strongly to token j
```

---

## Summary

- Attention: each position queries all other positions, gets weighted sum of their values
- Q·K = similarity score, softmax normalizes to attention weights, V aggregates
- Divide by √dₖ for numerical stability (prevents softmax saturation)
- Self-attention: Q, K, V from same sequence → each position aggregates from all others
- Causal mask: future positions masked → used in GPT-style generation
- Multi-head attention: h parallel heads learn different relationship types
- Cross-attention: Q from one sequence, K/V from another → encoder-decoder communication
- `Var(Q·K) = d_k` for i.i.d. unit-variance components (variance of a sum of independent
  terms) — this is exactly why the scaling factor is `1/√d_k` and nothing else
- Softmax's Jacobian entries are `p(1-p)`-shaped — saturation (`p→0` or `p→1`) drives the
  gradient toward exactly zero, which is the literal mechanism behind unscaled attention's
  vanishing gradients
- The attention backward pass (`∂L/∂Q, ∂L/∂K, ∂L/∂V`) reduces entirely to matrix
  multiplications, which is why attention parallelizes efficiently on GPU hardware

---

## Check Your Understanding — Q&A

### Q1. What is the computational complexity of self-attention with sequence length n?

**Answer:** O(n²) in time and memory. Computing scores = Q @ Kᵀ produces an n×n matrix —
each of the n² positions requires a dot product. This is why Transformers struggle with very
long sequences (book-length text). For n=10,000, the attention matrix is 100M values.
Solutions: sparse attention (only attend to nearby tokens), linear attention approximations,
chunked/sliding window attention (used in Longformer, BigBird).

---

### Q2. Why are Q, K, V separate linear projections rather than using the raw token embeddings directly?

**Answer:** Different roles require different representations. "What am I looking for?" (Q)
and "What do I contain?" (K) and "What information do I provide?" (V) are different
questions about the same token. Separate learned projections let the model learn specialized
representations for each role. It also allows the model to project to lower dimension (d_k < d_model)
for efficiency. Using raw embeddings would conflate all three roles into one representation.

---

### Q3. What's the difference between BERT (bidirectional) and GPT (causal) attention?

**Answer:** BERT: full self-attention — every token attends to every other token. Used for
understanding tasks (classification, NER). Can see the full context when representing any token.
GPT: causal self-attention — each token attends only to previous tokens (causal mask). Used for
generation — at inference time, you haven't seen future tokens yet, so you can't attend to them.
BERT is better at understanding; GPT is the right architecture for generation.

---

### Q4. Why does attention solve the long-range dependency problem that LSTMs have?

**Answer:** In LSTMs, information from token 1 must pass through tokens 2, 3, ..., n to
affect token n — an O(n) path through which gradients can vanish. In attention, token 1
directly computes a similarity score with token n — O(1) path regardless of distance.
The gradient of the loss at position n w.r.t. position 1's representation flows directly
through one attention operation, not through n sequential operations. Long-range dependencies
are as easy to learn as short-range ones.

---

## Failure Modes & Production War Stories

- **Softmax saturation from skipping the √dₖ scale after switching to a larger head
  dimension.** A team increased head dimension from `d_k=64` to `d_k=256` (fewer heads,
  wider each) but a custom attention implementation had `1/8` (i.e. `1/√64`) hard-coded
  instead of computing `1/√d_k` dynamically. Per the variance derivation above, raw score
  std at `d_k=256` is `√256=16`, but scores were only divided by 8 — leaving an *effective*
  residual std of `16/8=2`, twice the intended value. Training loss plateaued higher than a
  correctly-scaled baseline, and attention-weight entropy (computed as
  `-Σp·log(p)` per row) was measured at roughly 40% of the baseline's — a strong signature
  of over-peaked softmax. Diagnosed by logging per-layer attention entropy during training
  and comparing against a known-good run. Fix: compute the scale as `1/math.sqrt(Q.size(-1))`
  at runtime, never a hard-coded constant tied to one specific `d_k`.

- **O(n²) memory blowup on long-context fine-tuning.** A team fine-tuned a model on
  16,000-token documents (versus the 2,048-token sequences used in pretraining) and hit
  CUDA OOM on a 40GB GPU. The attention score matrix scales as `n²` per head per layer: at
  n=2,048, a 32-head, 24-layer model's score matrices total `32×24×2048² ×4 bytes ≈ 12.9 GB`
  (fp32) — already substantial; at n=16,000 (a 7.8× longer sequence), the same calculation
  scales by `7.8² ≈ 61×` to roughly **786 GB**, wildly exceeding any single GPU. Diagnosed
  immediately from the OOM stack trace pointing at the `QKᵀ` matmul. Fix: switched to
  FlashAttention (which never materializes the full n×n matrix, computing softmax in
  streaming blocks) and/or sliding-window/sparse attention limiting each query to a local
  window plus a handful of global tokens.

- **Causal mask applied after softmax instead of before, leaking future tokens.** A
  from-scratch GPT implementation computed `weights = softmax(scores)` and then tried to
  zero out the "future" entries of `weights` directly (rather than masking `scores` to
  `-inf` before softmax). Since softmax weights already summed to 1 *before* the mask was
  applied, zeroing entries afterward left the remaining (valid) weights summing to less
  than 1 — but worse, the softmax computation itself had already "spent" probability mass
  on the future tokens when computing the normalization denominator, meaning even the
  surviving weights were subtly wrong (systematically underweighted relative to a properly
  masked softmax). The bug was caught in evaluation: a language model's perplexity on
  held-out text was inexplicably *better* than a correctly-masked control by several
  points, an immediate red flag since a model with information leakage should look better
  in training/eval but fail at true generation. Fix: always apply masking to the raw
  `scores` via `masked_fill(mask==0, -inf)` *before* the softmax call, never after.

- **Multi-head attention degenerating to single effective head.** A model with 8 attention
  heads showed, on inspection of the learned `W_Q`/`W_K` weight matrices per head, that 6 of
  the 8 heads had converged to nearly identical attention patterns (measured via cosine
  similarity between flattened per-head attention weight matrices on a validation batch —
  6 pairs had similarity > 0.95). Effective model capacity was closer to 2-3 heads than 8,
  despite the parameter cost of all 8. Root cause: no explicit diversity-encouraging
  regularization, combined with a learning rate high enough that heads converged to the
  same dominant gradient direction early in training before differentiating. Diagnosed via
  the pairwise attention-pattern similarity matrix. Fix: lower the learning rate for the
  first few thousand steps (warmup) to let heads diverge before the dominant gradient
  direction locks them together, and consider an explicit head-diversity penalty.

- **Padding tokens leaking into attention because of a missing key-padding mask.** A
  sentence-pair classification model computed attention over batches with variable-length
  sequences padded to a common length, but only applied a causal mask (irrelevant here,
  since the task was bidirectional) and never a *padding* mask. Every real token's query
  computed a nonzero dot product against padding tokens' (essentially random, since padding
  embeddings were never meaningfully trained) keys, siphoning off attention weight that
  should have gone entirely to real content. For a batch where padding made up ~35% of
  total tokens on average, roughly that same fraction of attention mass was measured (via
  summing attention weight directed at padding positions) to be wasted on padding.
  Diagnosed by summing attention weights per column and checking whether padding-position
  columns received non-negligible weight (they should receive ≈0). Fix: build a
  key-padding mask (`mask[b, :, :, pad_positions] = 0` before the softmax's `-inf` fill) in
  addition to any causal mask, and combine both masks with elementwise AND before applying.

---

## Interview-Level Drills

### D1. Derive why attention scores need to be divided by exactly √dₖ, not some other function of dₖ.

**Answer:** Model each component of Q and K as i.i.d. with mean 0, variance 1 (post a
well-behaved linear projection). `Q·K = Σᵢ qᵢkᵢ` is a sum of d_k independent, zero-mean
terms, each with variance `E[qᵢ²kᵢ²] = E[qᵢ²]E[kᵢ²] = 1` (using independence of qᵢ, kᵢ).
Variance of a sum of independent terms is the sum of variances:
`Var(Q·K) = Σᵢ Var(qᵢkᵢ) = d_k`, so `std(Q·K) = √d_k`. To restore unit standard deviation
regardless of d_k — keeping softmax's operating range stable across any choice of head
dimension — you divide by exactly `√d_k`, the unique scalar that undoes this specific
growth rate. Dividing by `d_k` would over-shrink (driving std toward 0, flattening softmax
into near-uniform regardless of true preference); not scaling at all lets std grow
unboundedly with model size.

### D2. Derive the softmax Jacobian and explain exactly why a saturated softmax kills gradient flow.

**Answer:** For `pᵢ = softmax(z)ᵢ = e^{zᵢ}/Σⱼe^{zⱼ}`, differentiate using the quotient rule:
`∂pᵢ/∂zⱼ = pᵢδᵢⱼ - pᵢpⱼ = pᵢ(δᵢⱼ - pⱼ)`. On the diagonal (`i=j`): `∂pᵢ/∂zᵢ = pᵢ(1-pᵢ)`,
which is maximized at `pᵢ=0.5` (value 0.25) and goes to exactly 0 as `pᵢ→0` or `pᵢ→1`. When
one score dominates the softmax (saturation), the corresponding `pᵢ≈1`, so
`pᵢ(1-pᵢ)≈1×0=0` — and every off-diagonal entry `pᵢpⱼ` also vanishes since the non-dominant
`pⱼ≈0`. The entire Jacobian collapses toward zero, meaning essentially no gradient signal
passes back through the softmax regardless of how large the upstream gradient is — a
saturated softmax is, gradient-wise, nearly indistinguishable from a hard `argmax` with a
detached (non-differentiable) output.

### D3. Attention is O(n²) in sequence length. Derive the exact memory cost for a 16-layer, 16-head model at n=4,096 vs n=32,768, and explain what breaks.

**Answer:** Each layer/head stores an `n×n` score matrix; total memory (fp32, 4 bytes) is
`layers × heads × n² × 4 bytes`. At n=4,096: `16×16×4096²×4 = 16×16×16,777,216×4 ≈ 17.2 GB`.
At n=32,768 (8× longer): since cost scales as `n²`, the factor is `8²=64`, giving
`17.2 GB × 64 ≈ 1,100 GB` — over a terabyte, impossible on any current single accelerator.
What breaks is the assumption (valid at short context) that attention's compute/memory cost
is a minor fraction of the model's total footprint; at long context it dominates and
requires either not materializing the full matrix (FlashAttention's streaming/tiled
softmax, which computes the same mathematical result in O(n) memory) or fundamentally
changing the attention pattern (sparse/local/linear attention) to avoid the quadratic term
altogether.

### D4. What's the first thing you check if a from-scratch causal attention implementation seems to be leaking future information?

**Answer:** Whether the mask is applied to the raw scores *before* softmax (correct:
`scores.masked_fill(mask==0, -inf)` then `softmax`) or to the weights *after* softmax
(incorrect). Masking after softmax is wrong for two reasons: (1) the softmax denominator
was already computed including the "future" logits, so even the zeroed-out row doesn't
properly renormalize the remaining probability mass to sum to 1 unless you explicitly
re-normalize; (2) more subtly, gradients during training would have already flowed through
the unmasked softmax computation on the forward pass in ways a post-hoc zeroing doesn't
undo. A fast empirical check: evaluate perplexity/accuracy on held-out data both with the
causal mask correctly wired and with it deliberately disabled — if a "causal" model's
metrics don't degrade meaningfully when you disable the mask, information is very likely
leaking through some other path (e.g. positional embeddings encoding absolute future
positions, or exactly this after-softmax masking bug).

### D5. You suspect multiple attention heads have collapsed to learning the same function. How would you verify this and what would you do about it?

**Answer:** Run a validation batch through the model and extract each head's attention
weight matrix (shape `seq×seq` per head, per layer). Flatten each head's matrix and compute
pairwise cosine similarity across heads within the same layer; similarity close to 1
between two heads means they're producing nearly identical attention distributions — the
literal signature of redundant capacity. If several pairs show similarity > 0.9, effective
head count is lower than nominal head count. Remedies: a learning-rate warmup (lets heads
differentiate before a dominant gradient direction locks them together early), reducing
learning rate generally, or an explicit orthogonality/diversity penalty added to the loss
that pushes different heads' outputs apart.

### D6. A translation model's cross-attention seems to ignore most of the source sentence and always attends near the current decoding position. Is this a bug?

**Answer:** Not necessarily — it could be a legitimate learned pattern (e.g. for
near-monotonic language pairs, local alignment is often correct), but it's worth
distinguishing "learned to be local because the data supports it" from "collapsed to local
because of a training pathology." First check: does attending locally actually hurt BLEU on
sentences requiring long-distance reordering (a known weakness if attention truly can't
reach far)? Second, check whether this is specifically a positional-embedding artifact —
if positional embeddings dominate the Q·K score (large positional component relative to
content component), attention will default to position-based locality regardless of
content, which you can test by ablating (zeroing) the positional embedding's contribution
to Q and K and re-measuring attention spread. If spread increases substantially, positional
signal was drowning out content signal, and the fix is typically rebalancing embedding
scales or switching to relative positional encodings.

---

## Hands-On Practice Tasks

### Task — Run the Code, Break It, Fix It

Every code block in this lesson should be run on your machine. For this lesson:

1. **Copy each major code example and run it** — observe the output numbers and shapes.
2. **Break it on purpose** — remove the `zero_grad()` call, change the activation, remove normalization. 
   What happens to the loss curve? This is how you build deep intuition.
3. **Modify the architecture** — add a layer, double the hidden size, change the activation.
   Does performance improve or degrade? Why?
4. **Log your experiments** — keep a text file noting: what you changed, what happened, why.
   This habit is what separates top engineers from average ones.

### Concrete Challenge

The following challenge applies the specific concepts of this lesson in a way
that forces you to think, not just copy-paste:

**Write from memory, without looking at the lesson:**
1. Open a blank Python file
2. Implement the key algorithm/class from this lesson from scratch
3. Test it on a small synthetic dataset
4. Compare your output to sklearn/PyTorch's output for the same data

If you can do this, you understand the lesson. If you can't, reread the relevant sections
until you can write it from memory.

## What Top 1% Engineers Know

The top 1% do not have better memory — they have better intuition from more debugging.
Every time something breaks unexpectedly and you figure out why, that's a lesson that
sticks permanently. Seek out bugs, not just working code.
