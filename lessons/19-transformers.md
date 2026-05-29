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
