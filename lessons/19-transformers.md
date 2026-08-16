# Lesson 19 — Transformers: The Architecture That Changed Everything

## Goal
Build a complete Transformer from the components you learned in Lesson 18.
Understand the full architecture — encoder, decoder, positional encoding,
feed-forward layers. This is the architecture behind BERT, GPT, and every major LLM.

## Prerequisites
Lesson 18 — The Attention Mechanism

## After This Lesson You Will Be Able To
- Build a Transformer encoder block from scratch
- Explain positional encoding and why it's necessary
- Understand the difference between encoder-only, decoder-only, and encoder-decoder Transformers
- Use HuggingFace to load and use pretrained Transformers in 10 lines

---

## The Transformer Block

A Transformer is a stack of identical blocks. Each block has two sub-layers:
1. Multi-Head Attention
2. Feed-Forward Network (FFN)

Each sub-layer is wrapped with residual connection + Layer Normalization.

```
INPUT
  ↓
[Multi-Head Attention]
  ↓
ADD & NORM (residual connection + layer norm)
  ↓
[Feed-Forward Network]
  ↓
ADD & NORM
  ↓
OUTPUT
```

### Post-Norm vs Pre-Norm

```python
# POST-NORM (original 2017 paper):
# LayerNorm(x + Sublayer(x))

# PRE-NORM (modern default — more stable training):
# x + Sublayer(LayerNorm(x))
```

Pre-norm is used in GPT-2, GPT-3, LLaMA, and most modern models.
It's easier to train (gradient flows better through the residual path).

---

## Implementing the Transformer Encoder Block

```python
import torch
import torch.nn as nn
import math

class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads,
                                               dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),             # GELU is standard now (smoother than ReLU)
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-norm: normalize before attention
        x_norm = self.norm1(x)
        attn_output, _ = self.attention(x_norm, x_norm, x_norm,
                                         attn_mask=mask)
        x = x + self.dropout(attn_output)   # residual connection

        # Pre-norm: normalize before FFN
        x_norm = self.norm2(x)
        ffn_output = self.ffn(x_norm)
        x = x + ffn_output                  # residual connection

        return x


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, num_heads=8,
                 num_layers=6, d_ff=2048, max_seq_len=512, dropout=0.1):
        super().__init__()
        self.d_model   = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc   = PositionalEncoding(d_model, max_seq_len, dropout)
        self.layers    = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # x: (batch, seq_len) token IDs
        x = self.embedding(x) * math.sqrt(self.d_model)  # scale embedding
        x = self.pos_enc(x)

        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)   # (batch, seq_len, d_model)
```

---

## Positional Encoding — Injecting Order

The attention operation is **permutation-equivariant** — if you shuffle the input
tokens, you get shuffled outputs. It has no built-in sense of order.

To give the model positional information, add a positional encoding to each token embedding.

### Sinusoidal Positional Encoding (Original Paper)

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Create PE matrix: shape (max_seq_len, d_model)
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(max_seq_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)  # even dimensions: sin
        pe[:, 1::2] = torch.cos(position * div_term)  # odd  dimensions: cos
        pe = pe.unsqueeze(0)  # (1, max_seq_len, d_model) — add batch dim

        self.register_buffer('pe', pe)   # not a parameter, but saved with model

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]  # add positional encoding
        return self.dropout(x)
```

**Why sinusoidal?**
- Unique encoding for every position
- Can extrapolate to lengths not seen in training
- Relative positions have consistent relationship (PE(pos+k) is a linear function of PE(pos))

Modern LLMs use **Rotary Position Embedding (RoPE)** instead — encodes relative positions
directly into attention. Used in LLaMA, GPT-NeoX. Better for long contexts.

### Deriving "PE(pos+k) Is a Linear Function of PE(pos)"

The lesson claims this property but stating it isn't the same as proving it — and the
proof is what tells you *why* sinusoidal encodings let attention learn relative-position
patterns at all.

For frequency index i, define `ωᵢ = 1/10000^(2i/d)`. The encoding for dimension pair
`(2i, 2i+1)` at position `pos` is `[sin(pos·ωᵢ), cos(pos·ωᵢ)]`. Using the angle-addition
identities:
```
sin((pos+k)ωᵢ) = sin(pos·ωᵢ)cos(k·ωᵢ) + cos(pos·ωᵢ)sin(k·ωᵢ)
cos((pos+k)ωᵢ) = cos(pos·ωᵢ)cos(k·ωᵢ) - sin(pos·ωᵢ)sin(k·ωᵢ)
```
Writing this as a matrix acting on the pair `[sin(pos·ωᵢ), cos(pos·ωᵢ)]`:
```
[PE(pos+k,2i)  ]   [ cos(kωᵢ)   sin(kωᵢ)]   [PE(pos,2i)  ]
[PE(pos+k,2i+1)] = [-sin(kωᵢ)   cos(kωᵢ)] · [PE(pos,2i+1)]
                       └──────────── Mₖ, depends only on k ──────────┘
```
`Mₖ` is a **rotation matrix by angle `k·ωᵢ`**, and critically it does not depend on `pos` —
only on the offset `k`. This is the exact sense in which "PE(pos+k) is a linear function of
PE(pos)": for any fixed relative offset k, the same matrix Mₖ maps every position's
encoding to the encoding k steps later, giving the attention mechanism a consistent linear
operator it can in principle learn to detect for any relative distance.

**Hand-computed numeric example.** d_model=4 (two frequency pairs), `ω₀ = 1/10000^0 = 1`,
`ω₁ = 1/10000^(2/4) = 1/100 = 0.01`. Compute PE at pos=3 and pos=5 (k=2):
```
PE(3) = [sin(3), cos(3), sin(0.03), cos(0.03)] = [0.14112, -0.98999, 0.029996, 0.99955]
PE(5) = [sin(5), cos(5), sin(0.05), cos(0.05)] = [-0.95892, 0.28366, 0.049979, 0.99875]
```
Now verify PE(5) via `M₂` instead of recomputing sin/cos from scratch. For the first
frequency pair (ω₀=1, k=2): angle = 2 rad, `cos(2)=-0.41615`, `sin(2)=0.90930`:
```
M₂·[0.14112, -0.98999] :
  new₀ = cos(2)·0.14112 + sin(2)·(-0.98999) = -0.41615·0.14112 + 0.90930·(-0.98999)
       = -0.05873 - 0.90021 = -0.95894      ✓ matches sin(5) = -0.95892 (rounding)
  new₁ = -sin(2)·0.14112 + cos(2)·(-0.98999) = -0.90930·0.14112 + (-0.41615)·(-0.98999)
       = -0.12834 + 0.41199 = 0.28365       ✓ matches cos(5) = 0.28366
```
For the second frequency pair (ω₁=0.01, k=2): angle = 0.02 rad, `cos(0.02)=0.99980`,
`sin(0.02)=0.019999`:
```
M₂·[0.029996, 0.99955] :
  new₀ = 0.99980·0.029996 + 0.019999·0.99955 = 0.029990 + 0.019990 = 0.049980   ✓ ≈ sin(0.05)
  new₁ = -0.019999·0.029996 + 0.99980·0.99955 = -0.000600 + 0.99935 = 0.99875   ✓ = cos(0.05)
```
Both frequency pairs confirm: the *same rotation angle k·ωᵢ*, applied via a *fixed* matrix,
carries PE(3) exactly to PE(5) — with no dependence on the starting position 3 whatsoever.

### Rotary Position Embedding (RoPE) — Derived From the Same Rotation Idea

RoPE takes the rotation-matrix insight above and applies it **directly to Q and K**
(rather than adding a separate positional vector to the embedding). For a 2D subspace of Q
and K, rotate each by an angle proportional to its own position:
```
q'ₘ = R(mθ)·qₘ            k'ₙ = R(nθ)·kₙ            where R(φ) = [[cosφ, sinφ], [-sinφ, cosφ]]
```
The attention score is the dot product `q'ₘ·k'ₙ = qₘᵀR(mθ)ᵀR(nθ)kₙ`. Rotation matrices are
orthogonal (`R(φ)ᵀ = R(-φ)`) and compose additively (`R(a)R(b) = R(a+b)`), so:
```
R(mθ)ᵀR(nθ) = R(-mθ)R(nθ) = R((n-m)θ)
```
Therefore `q'ₘ·k'ₙ = qₘᵀR((n-m)θ)kₙ` — **the score depends only on the relative offset
(n-m), never on the absolute positions m or n themselves.** This is strictly stronger than
sinusoidal PE's property above (which only guarantees a *consistent linear operator exists*
per offset) — RoPE guarantees the attention *score itself* is a function of relative
position only, baked directly into the dot product rather than left for attention to
discover from an additive signal.

### Edge Case — Extrapolation Failure Beyond the Trained Context Length

Sinusoidal (and rotary) position functions are mathematically defined for *any* integer
position — there's no hard cutoff in the formula. But a model trained exclusively on
sequences up to, say, 4,096 tokens has only ever seen **relative offsets up to 4,095** in
its attention patterns. At evaluation time on an 8,192-token sequence, positions can be
8,191 apart — a relative offset **2× larger than anything seen in training**.

The failure isn't a numerical error (sin/cos are perfectly well-defined at position 8,000)
— it's a distributional one: the network's learned attention behavior for large relative
offsets was fit to a range it never actually observed, so it has to *extrapolate* rather
than interpolate. Empirically, this class of model shows measurably degraded perplexity
past the training context length — a jump that can be dramatic (multiple times worse) right
around the trained context boundary, then continuing to degrade further out. The standard
mitigation, **position interpolation**, rescales position indices by the ratio of trained
to target length before computing angles — e.g. for a model trained at 4,096 and evaluated
at 8,192, every position `p` is replaced with `p × (4096/8192) = p × 0.5`, so the *largest*
relative offset the rotation angles ever see is still within the range the model was
trained on, even though the sequence itself is twice as long. This works because it keeps
every angle argument inside the trained distribution — at the cost of finer-grained
positions being slightly less distinguishable (a tradeoff the model tolerates far better
than true out-of-distribution extrapolation).

---

## The Feed-Forward Network

The FFN is applied independently to each position:

```
FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
       = Linear(GELU(Linear(x)))

Dimensions: d_model → d_ff → d_model
Typical:    512     → 2048  → 512      (4× expansion)
            768     → 3072  → 768      (BERT-base)
```

**Why do we need the FFN after attention?**

Attention mixes information across positions (which token to attend to).
The FFN processes each position independently — a position-wise transformation
that adds non-linear capacity to the representation.

---

## The Three Transformer Variants

```
ENCODER-ONLY (e.g., BERT)
  Uses full self-attention (bidirectional).
  Each token sees all other tokens.
  Best for: text classification, NER, question answering, embeddings.

DECODER-ONLY (e.g., GPT-2, GPT-4, LLaMA)
  Uses causal self-attention (each token sees only past tokens).
  Trained to predict next token autoregressively.
  Best for: text generation, chat, code completion.

ENCODER-DECODER (e.g., T5, BART, original Transformer)
  Encoder: bidirectional, processes input.
  Decoder: causal, generates output using cross-attention to encoder.
  Best for: translation, summarization, question answering with generation.
```

---

## BERT vs GPT — Side by Side

```
BERT (Encoder-only, 2018)
  Pretraining: Masked Language Model (MLM)
    → 15% of tokens masked → predict the masked tokens
    → Sees full context both ways → better understanding
  Downstream: add classification head, fine-tune
  
  Input:  "The [MASK] sat on the mat"
  Output: "cat" (predicts the masked token)

GPT (Decoder-only, 2018+)
  Pretraining: Causal Language Model (CLM)
    → Predict next token given all previous tokens
    → Trains on autoregressive text prediction
  Downstream: few-shot prompting or fine-tuning
  
  Input:  "The cat sat on"
  Output: "the" (predicts next token)
```

---

## Using HuggingFace Transformers

In practice, you don't implement Transformers from scratch — you use pretrained models.

```python
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
import torch

# --- Text Classification with BERT ---
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model     = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=2
)

texts  = ["This movie is great!", "This movie is terrible."]
inputs = tokenizer(texts, padding=True, truncation=True,
                   max_length=128, return_tensors="pt")

# inputs = {'input_ids': tensor, 'attention_mask': tensor}
outputs = model(**inputs)
logits  = outputs.logits                      # (batch=2, num_labels=2)
probs   = torch.softmax(logits, dim=-1)
print(probs)   # [[0.1, 0.9], [0.8, 0.2]] → [positive, negative]
```

### Fine-Tuning BERT

```python
from transformers import Trainer, TrainingArguments
from datasets import load_dataset

dataset = load_dataset("imdb")

def tokenize(examples):
    return tokenizer(examples['text'], padding="max_length",
                     truncation=True, max_length=256)

tokenized = dataset.map(tokenize, batched=True)

training_args = TrainingArguments(
    output_dir="./bert-sentiment",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    warmup_steps=500,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_dir='./logs',
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized['train'],
    eval_dataset=tokenized['test'],
)

trainer.train()
# Achieves ~93% accuracy on IMDB in ~1 hour on a single GPU
```

---

## Tokenization — How Text Becomes Numbers

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

text = "Hello, I'm learning transformers!"
tokens = tokenizer(text)

print(tokens['input_ids'])          # [15496, 11, 314, 1101, 4673, 31385, 2667]
print(tokenizer.decode(tokens['input_ids']))  # "Hello, I'm learning transformers!"

# Tokenization uses BPE (Byte Pair Encoding):
# Common words → single token ("the" = 1 token)
# Rare words → multiple subword tokens ("transformers" might be ["transform", "ers"])
# GPT-2 vocabulary: 50,257 tokens
# LLaMA vocabulary: 32,000 tokens
```

---

## Summary

- Transformer = stacked blocks of (Multi-Head Attention + FFN) with residual + LN
- Positional encoding: adds position info to permutation-invariant attention
- Pre-norm (LayerNorm before sublayer) is the modern stable training default
- Encoder-only (BERT): bidirectional, for understanding; Decoder-only (GPT): causal, for generation
- HuggingFace: 10 lines to load, tokenize, and run any pretrained model
- Always use BPE tokenization: handles any text including unseen words
- Sinusoidal PE's "linear function of position" property follows from angle-addition
  identities: `PE(pos+k)` is `Mₖ·PE(pos)` for a rotation matrix `Mₖ` that depends only on
  the offset k, never on the absolute position
- RoPE goes further — rotating Q and K directly makes the *attention score itself*
  `qₘᵀR((n-m)θ)kₙ` a function of relative position only, via `R(a)ᵀR(b)=R(b-a)`
- Absolute positional schemes extrapolate poorly past their trained context length because
  large relative offsets are out-of-distribution; position interpolation (rescaling indices
  by trained/target length ratio) is the standard fix

---

## Check Your Understanding — Q&A

### Q1. Why does the Transformer need positional encoding?

**Answer:** Attention is permutation-equivariant — if you shuffle the input tokens,
the attention weights shuffle correspondingly but the overall representation changes
only due to the shuffle, not due to any absolute position awareness.
Without positional encoding, "the cat sat on the mat" and "mat the on sat cat the"
would produce the same representations. Positional encodings add unique position
information to each token embedding so the model can distinguish positions.

---

### Q2. Why is the FFN dimension usually 4× larger than d_model?

**Answer:** The FFN provides "thinking capacity" — a higher-dimensional space to transform
each token's representation. The 4× expansion was introduced in the original paper and
empirically works well: the first linear layer expands to a richer representation,
the non-linearity (GELU/ReLU) learns complex patterns in that space, and the second
linear layer compresses back. Modern research (GLU variants, SwiGLU in LLaMA) uses
different multipliers but the expansion-and-compress pattern remains.

---

### Q3. What's the difference between the [CLS] token in BERT and the output of GPT?

**Answer:** BERT prepends a special [CLS] token to every input. After encoding, the [CLS]
token's representation aggregates information from the full sequence (via bidirectional
attention). For classification, only the [CLS] representation is passed to the classifier
head. GPT doesn't use [CLS] — it predicts the next token at every position. For GPT-based
classification, you either use the last token's representation or add a linear head that
reads from any chosen position.

---

### Q4. Why can't you use a BERT model for text generation?

**Answer:** BERT uses bidirectional attention — each token attends to all future tokens.
During generation, you don't have future tokens yet. You're generating token by token,
and each new token must be predicted from only what has been generated so far.
A model that sees future tokens during training can't function correctly when future
tokens are absent during inference. GPT uses causal masking specifically to match
training-time behavior (no future tokens available) with generation-time constraints.

---

## Failure Modes & Production War Stories

- **Silent quality collapse from context length exceeding training range.** A support-chat
  summarization model trained with `max_seq_len=2048` was deployed against conversations
  that regularly ran to 5,000+ tokens (truncated to fit at 2048 during training, but not at
  inference since "surely longer context can only help"). Summary quality degraded sharply
  for the longest 20% of conversations — measured via a 0.31 drop in ROUGE-L versus
  in-distribution-length conversations. Root cause: absolute positional encodings had never
  seen relative offsets beyond ~2,047 during training; at 5,000 tokens the model was
  extrapolating attention patterns to relative distances more than double anything it had
  learned. Diagnosed by bucketing evaluation examples by input length and plotting metric
  vs. length — a clear cliff appeared right at the training context boundary. Fix: applied
  position interpolation (rescaling indices by `2048/5000 ≈ 0.41`) as a stop-gap, then
  scheduled a proper fine-tune at the longer context length.

- **Embedding scale mismatch after removing the `√d_model` multiply during a refactor.** A
  from-scratch Transformer's encoder computed `x = self.embedding(x) * math.sqrt(d_model)`
  before adding positional encoding — a refactor accidentally dropped the multiply. For
  d_model=512, `√512≈22.6`, so embeddings that should have had a magnitude comparable to
  the positional encoding (values bounded in [-1,1]) were instead ~22.6× smaller than
  intended, meaning the (unscaled) positional signal completely dominated the (now
  relatively tiny) token identity signal after the addition. Training loss barely moved
  for several thousand steps (the model essentially couldn't distinguish tokens). Diagnosed
  by comparing the L2 norm of the embedding output versus the positional encoding output
  right before their sum — normally comparable in magnitude, here off by more than an order
  of magnitude. Fix: restored the `* math.sqrt(d_model)` scaling.

- **Post-norm Transformer diverging without warmup, mistaken for a learning-rate bug.** A
  team implementing the "original 2017 paper" post-norm architecture used a constant
  learning rate of 3e-4 (a value that works fine for the pre-norm models they'd trained
  before) and saw loss diverge to NaN within the first 200 steps. Root cause: post-norm's
  residual path has LayerNorm *after* the addition (`LayerNorm(x + Sublayer(x))`), so early
  in training — before Sublayer's output is well-scaled — the normalization can amplify
  large, poorly-scaled updates rather than damping them, unlike pre-norm where the residual
  stream itself is never renormalized and gradients have an unobstructed path. Diagnosed by
  comparing gradient norms in the first 50 steps between the working pre-norm baseline and
  the diverging post-norm run — the post-norm run's gradient norm grew by roughly 3 orders
  of magnitude before NaN. Fix: added the several-thousand-step linear learning-rate warmup
  the original paper specifies (which pre-norm models are largely robust without).

- **Tokenizer mismatch between training and serving causing garbled input.** A production
  inference service loaded `AutoTokenizer.from_pretrained("gpt2")` while the model itself
  had been fine-tuned with a custom-extended vocabulary (added domain-specific tokens,
  vocab size grown from 50,257 to 50,300). The base GPT-2 tokenizer silently mapped the
  43 new tokens to `<unk>` or fell back to byte-level fragments instead of the intended
  single tokens, producing subtly different token sequences than training saw for any input
  containing domain vocabulary. Model outputs on those inputs were noticeably worse than
  validation-time quality, despite validation using the correct tokenizer. Diagnosed by
  comparing `tokenizer(text)['input_ids']` between the training-time tokenizer artifact and
  the one loaded in production — they differed for any input containing the added
  vocabulary. Fix: always version and ship the exact tokenizer artifact alongside model
  weights (same directory, loaded together), never re-derive it from a generic checkpoint
  name.

- **FFN acting as an unintended bottleneck after a d_ff reduction to save memory.** To fit a
  larger batch size, a team reduced `d_ff` from the standard `4×d_model` (2048 for
  d_model=512) down to `1×d_model` (512) without re-validating downstream quality.
  Validation loss increased measurably (perplexity roughly 12% worse) versus the 4×
  baseline at matched training steps. Root cause: the FFN is the model's primary source of
  per-position non-linear capacity (attention only mixes/re-weights existing
  representations; it doesn't add new nonlinear transformation capacity per token) — cutting
  its hidden width by 4× removed a large fraction of that capacity. Diagnosed by an ablation
  sweep across `d_ff ∈ {512, 1024, 2048, 4096}` holding everything else fixed, which showed
  perplexity improving monotonically with `d_ff` up to the standard 4× point and then
  plateauing. Fix: kept `d_ff=4×d_model` and found the memory budget elsewhere (activation
  checkpointing) instead of cutting FFN width.

---

## Interview-Level Drills

### D1. Derive why sinusoidal positional encoding allows attention to learn relative-position patterns, and show the derivation with the matrix that makes it work.

**Answer:** For frequency `ωᵢ`, `PE(pos+k,2i)=sin((pos+k)ωᵢ)` and
`PE(pos+k,2i+1)=cos((pos+k)ωᵢ)`. Angle-addition identities expand these into
`sin(pos·ωᵢ)cos(k·ωᵢ)+cos(pos·ωᵢ)sin(k·ωᵢ)` and
`cos(pos·ωᵢ)cos(k·ωᵢ)-sin(pos·ωᵢ)sin(k·ωᵢ)` respectively, which is exactly the matrix-vector
product `Mₖ·[sin(pos·ωᵢ), cos(pos·ωᵢ)]` where `Mₖ = [[cos(kωᵢ), sin(kωᵢ)], [-sin(kωᵢ),
cos(kωᵢ)]]`. Since `Mₖ` depends only on `k`, not on `pos`, the *same* linear map converts
any position's encoding to the encoding k steps ahead — giving a linear attention head
(Q, K are themselves linear projections) a mechanism to detect "this key is k positions
after this query" consistently across the whole sequence, rather than having to learn a
separate ad-hoc pattern for every absolute position pair.

### D2. Derive why RoPE's attention score depends only on relative position, and contrast this with sinusoidal PE's guarantee.

**Answer:** RoPE rotates Q and K per-position: `q'ₘ=R(mθ)qₘ`, `k'ₙ=R(nθ)kₙ`. The attention
score `q'ₘ·k'ₙ = qₘᵀR(mθ)ᵀR(nθ)kₙ`. Rotation matrices satisfy `R(φ)ᵀ=R(-φ)` (orthogonality)
and compose additively `R(a)R(b)=R(a+b)`, so `R(mθ)ᵀR(nθ)=R(-mθ)R(nθ)=R((n-m)θ)`, giving
`q'ₘ·k'ₙ = qₘᵀR((n-m)θ)kₙ` — a function of `n-m` alone. This is a *stronger* guarantee than
sinusoidal PE: sinusoidal PE only guarantees a consistent linear relationship *exists*
between encodings at a fixed offset, leaving it to attention's learned Q/K projections to
actually exploit that structure; RoPE bakes the relative-position dependence directly into
the score computation, with no learning required to achieve it.

### D3. A model trained with 4,096-token context is evaluated at 8,192 tokens and shows a sharp perplexity increase right past 4,096. What's the mechanism, and what's the standard fix?

**Answer:** Every relative offset the model's attention patterns were fit to during
training is bounded by the training context length (max offset ≈ 4,095). At 8,192 tokens,
relative offsets up to 8,191 occur — more than double anything seen in training — so the
model must extrapolate its learned attention-vs-offset behavior into an out-of-distribution
regime, which degrades sharply rather than gracefully because there's no guarantee the
learned function generalizes smoothly beyond its fitted range. The standard fix, position
interpolation, rescales every position index by the ratio of trained to target length
(here `4096/8192=0.5`) before computing positional angles, so the largest angle argument
the model ever sees stays within the range it was trained on — trading finer positional
resolution for staying in-distribution.

### D4. Why does removing the `√d_model` scaling on token embeddings (before adding positional encoding) hurt training, and how would you detect it happened?

**Answer:** Sinusoidal positional encoding values are bounded in `[-1,1]` regardless of
`d_model`, while raw embedding vectors from a standard initialization have a magnitude that
doesn't automatically match that scale. The `√d_model` multiply (22.6× for d_model=512) is
specifically there to bring the embedding's magnitude up to a comparable scale to the
positional encoding before they're summed — without it, the positional signal can dominate
the sum and the token-identity signal becomes relatively negligible, effectively starving
the model of information about *which* token is at each position. Detection: compare the
L2 norm of the embedding output to the L2 norm of the positional encoding immediately
before their addition — they should be roughly comparable in scale (same order of
magnitude); if the embedding norm is much smaller, the scaling is missing or misapplied.

### D5. Why does post-norm typically require learning-rate warmup while pre-norm often doesn't, mechanistically?

**Answer:** Post-norm computes `LayerNorm(x + Sublayer(x))` — the normalization is applied
*after* the residual addition, so the residual stream itself is never protected from
whatever scale `Sublayer(x)` happens to produce; early in training, with randomly
initialized weights, `Sublayer(x)` can be poorly scaled, and passing a poorly-scaled sum
through LayerNorm can produce large, unstable gradients that compound layer over layer.
Pre-norm computes `x + Sublayer(LayerNorm(x))` — the input to each sublayer is always
freshly normalized regardless of how earlier layers are behaving, and critically the
residual stream `x` itself bypasses normalization entirely, giving gradients a direct,
un-renormalized path back to early layers from step one. Warmup mitigates post-norm's
instability by keeping updates small while the network's internal scales settle; pre-norm's
architecture removes most of the need for that safety margin by construction.

### D6. Your FFN dimension was cut from 4× to 1× d_model to save memory, and perplexity got measurably worse. What's the mechanistic explanation, and what would you check before assuming "smaller is always more efficient"?

**Answer:** Multi-head attention's core operation is a weighted re-combination of existing
value vectors — it moves and mixes information across positions but (per position) applies
no new nonlinear transformation beyond the attention weights themselves. The FFN is the
sublayer that applies a genuine nonlinear transformation (`Linear → GELU → Linear`)
independently to each position's representation, and its hidden width `d_ff` controls how
much capacity that transformation has. Cutting `d_ff` from 4× to 1× d_model removes roughly
75% of that specific capacity. Before assuming a smaller FFN is a free efficiency win,
run an ablation across a few `d_ff` values holding everything else (layers, heads,
d_model, training steps) fixed, and check whether the loss/perplexity curve is still
improving at the larger sizes — if performance is still climbing at 4×, cutting to 1× is
very likely leaving quality on the table rather than trimming genuine excess capacity.

---

## Hands-On Practice Tasks

### Task 1 — Build a Mini GPT (Character-Level Language Model)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Build a tiny GPT from scratch
# Input: Shakespeare text, Output: generated Shakespeare-like text

# Download tiny shakespeare (first run only)
import urllib.request
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
try:
    text = open('tinyshakespeare.txt').read()
except:
    urllib.request.urlretrieve(url, 'tinyshakespeare.txt')
    text = open('tinyshakespeare.txt').read()
print(f"Dataset: {len(text)} characters")

# Character-level tokenizer
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Hyperparameters (small for CPU training)
context_len = 64
n_embed    = 128
n_heads    = 4
n_layers   = 3
dropout    = 0.1
batch_size = 32
lr         = 3e-4
max_iters  = 2000
device     = 'cuda' if torch.cuda.is_available() else 'cpu'

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split):
    data_ = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_) - context_len, (batch_size,))
    x  = torch.stack([data_[i:i+context_len] for i in ix])
    y  = torch.stack([data_[i+1:i+context_len+1] for i in ix])
    return x.to(device), y.to(device)

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(context_len, context_len)))
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x);   q = self.query(x)
        scores = q @ k.transpose(-2,-1) * (C**-0.5)
        scores = scores.masked_fill(self.tril[:T,:T] == 0, float('-inf'))
        scores = F.softmax(scores, dim=-1)
        scores = self.drop(scores)
        return scores @ self.value(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_heads)])
        self.proj  = nn.Linear(n_embed, n_embed)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4*n_embed), nn.GELU(),
            nn.Linear(4*n_embed, n_embed), nn.Dropout(dropout)
        )
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embed)
        self.att = MultiHeadAttention(n_heads, n_embed // n_heads)
        self.ln2 = nn.LayerNorm(n_embed)
        self.ffn = FeedForward()

    def forward(self, x):
        x = x + self.att(self.ln1(x))   # residual connection
        x = x + self.ffn(self.ln2(x))   # residual connection
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embed)
        self.pos_emb = nn.Embedding(context_len, n_embed)
        self.blocks  = nn.Sequential(*[Block() for _ in range(n_layers)])
        self.ln_f    = nn.LayerNorm(n_embed)
        self.head    = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=device))
        x   = self.blocks(tok + pos)
        logits = self.head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1)) if targets is not None else None
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -context_len:]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            next_tok = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx

model = GPT().to(device)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

# Training
for step in range(max_iters):
    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    if step % 500 == 0:
        _, val_loss = model(*get_batch('val'))
        print(f"Step {step}: train={loss.item():.3f}, val={val_loss.item():.3f}")

# Generate text
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print("\n" + decode(model.generate(context, 500)[0].tolist()))
```

---

### Task 2 — Use HuggingFace in 5 Minutes

```python
# pip install transformers torch
from transformers import pipeline

# TASK 1: Sentiment analysis
classifier = pipeline("sentiment-analysis")
results = classifier([
    "I love this product! Works perfectly.",
    "Complete waste of money. Broke in 2 days.",
    "It's okay, nothing special.",
])
for r in results:
    print(f"  {r['label']}: {r['score']:.3f}")

# TASK 2: Text generation
generator = pipeline("text-generation", model="gpt2")
output = generator("The future of AI is", max_length=50, num_return_sequences=1)
print("\nGenerated:", output[0]['generated_text'])

# TASK 3: Question answering
qa = pipeline("question-answering")
result = qa(
    question="What is PyTorch?",
    context="PyTorch is an open source machine learning framework based on the Torch library. "
            "It is used for applications such as computer vision and natural language processing."
)
print(f"\nAnswer: {result['answer']} (score: {result['score']:.3f})")
```

---

## What Top 1% Engineers Know

**1. Build a GPT from scratch at least once.**
Reading about transformers is insufficient. Karpathy's nanoGPT and the mini-GPT above
train on real text and produce coherent language. The experience of debugging a transformer
that's not learning, finding the bug in positional embeddings, seeing loss drop — that
experience is irreplaceable.

**2. Understand the numbers in your model.**
GPT-2 (124M params): 12 layers, 12 heads, d_model=768, d_ff=3072.
BERT-base (110M params): 12 layers, 12 heads, d_model=768.
LLaMA-3-8B: 32 layers, 32 heads, d_model=4096.
When you read a paper, calculate the parameter count yourself. It builds intuition.

**3. Pre-norm vs post-norm matters for stability.**
Modern models use pre-norm (LayerNorm before sublayer). Original paper used post-norm.
Pre-norm trains without learning rate warmup; post-norm needs careful warmup.
This is a detail that matters when training from scratch.
