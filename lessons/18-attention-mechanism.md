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
