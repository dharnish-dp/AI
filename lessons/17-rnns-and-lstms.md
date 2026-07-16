# Lesson 17 — RNNs & LSTMs: Sequence Modeling

## Goal
Understand how neural networks process sequences — text, time series, audio.
RNNs and LSTMs are the foundation of language modeling and the direct predecessors
of attention and transformers.

## Prerequisites
Lesson 16 — CNNs

## After This Lesson You Will Be Able To
- Implement a vanilla RNN and LSTM in PyTorch
- Explain the vanishing gradient problem in RNNs and how LSTMs fix it
- Build a sequence classifier and a character-level language model
- Know when to use RNNs vs Transformers

---

## The Sequence Problem

Standard neural networks expect fixed-size inputs. But language, time series,
and audio are variable-length sequences where order matters:

```
"The cat sat on the mat"   → 7 tokens, meaning depends on order
"The mat sat on the cat"   → same tokens, completely different meaning

Time series: [temp₁, temp₂, temp₃, ..., tempₙ] — n varies
Stock prices: each price depends on previous prices
```

We need architecture that:
1. Processes sequences of any length
2. Maintains state as it reads each element
3. Understands that earlier elements affect later ones

---

## The Vanilla RNN

An RNN processes one element at a time, maintaining a hidden state:

```
At each time step t:
  hₜ = tanh(Wₓ × xₜ + Wₕ × hₜ₋₁ + b)

  hₜ   = new hidden state (the "memory" of the sequence so far)
  xₜ   = current input element
  hₜ₋₁ = previous hidden state
  Wₓ, Wₕ, b = shared weights (same weights used at every time step!)
```

```
TIME:    t=1              t=2              t=3
         ┌────┐           ┌────┐           ┌────┐
"cat" →  │    │ → h₁ →   │    │ → h₂ →   │    │ → h₃ (output)
         │RNN │           │RNN │           │RNN │
   h₀ → │cell│     h₁ → │cell│     h₂ → │cell│
         └────┘           └────┘           └────┘

Same Wₓ, Wₕ, b used at every step — that's weight sharing across time.
```

### Unroll It With Real Numbers

`hₜ = tanh(Wₓxₜ + Wₕhₜ₋₁ + b)` is easy to nod along to and never actually feel.
Here it is with a 1-number-per-step input and a 2-number hidden state, computed
by hand for three time steps — this is *exactly* what the loop in the code below
is doing, just at a scale you can follow with a calculator.

```
Wx = [0.5, -0.3]              (maps the scalar input into 2 hidden dims)
Wh = [[0.1, 0.2],              (2×2 — mixes the previous hidden state into the new one)
      [-0.1, 0.3]]
b  = [0.0, 0.0]
h0 = [0.0, 0.0]                (no memory yet)
inputs: x1=1.0, x2=0.5, x3=-1.0

t=1:  Wx·x1 + Wh·h0 = [0.500, -0.300] + [0.000, 0.000] = [0.500, -0.300]
      h1 = tanh([0.500, -0.300]) = [0.462, -0.291]

t=2:  Wx·x2         = [0.250, -0.150]
      Wh·h1         = [0.1×0.462+0.2×(-0.291), -0.1×0.462+0.3×(-0.291)] = [-0.012, -0.134]
      sum           = [0.238, -0.284]
      h2 = tanh([0.238, -0.284]) = [0.233, -0.276]

t=3:  Wx·x3         = [-0.500, 0.300]
      Wh·h2         = [0.1×0.233+0.2×(-0.276), -0.1×0.233+0.3×(-0.276)] = [-0.032, -0.106]
      sum           = [-0.532, 0.194]
      h3 = tanh([-0.532, 0.194]) = [-0.487, 0.191]
```

Notice `h3` still carries a faint trace of `x1` — it flowed through `Wh` twice
(once into `h2`, once again into `h3`) and got multiplied down each time. That
repeated multiplication is precisely the mechanism behind the vanishing-gradient
problem covered later in this lesson: information (and gradient) from early steps
shrinks a little more with every additional time step it has to pass through.

```python
import torch
Wx = torch.tensor([0.5, -0.3])
Wh = torch.tensor([[0.1, 0.2], [-0.1, 0.3]])
h = torch.zeros(2)
for x in [1.0, 0.5, -1.0]:
    h = torch.tanh(Wx * x + Wh @ h)
    print(h)   # h1=[0.462,-0.291]  h2=[0.233,-0.276]  h3=[-0.487, 0.191] — matches by hand
```

### PyTorch Implementation

```python
import torch
import torch.nn as nn

class VanillaRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.hidden_size = hidden_size

        # Manual RNN cell
        self.Wx = nn.Linear(input_size, hidden_size)   # input → hidden
        self.Wh = nn.Linear(hidden_size, hidden_size)  # hidden → hidden
        self.output = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        batch = x.size(0)
        h = torch.zeros(batch, self.hidden_size)  # initial hidden state

        for t in range(x.size(1)):
            xt = x[:, t, :]                            # (batch, input_size)
            h  = torch.tanh(self.Wx(xt) + self.Wh(h)) # (batch, hidden_size)

        output = self.output(h)   # predict from final hidden state
        return output

# Simpler using PyTorch's built-in
rnn = nn.RNN(input_size=10, hidden_size=64, num_layers=2, batch_first=True)
# input: (batch, seq_len, input_size)
# output: (batch, seq_len, hidden_size), final_hidden: (num_layers, batch, hidden_size)
output, h_n = rnn(x)
```

---

## The Problem with Vanilla RNNs

### Vanishing Gradients Through Time

```
Backprop Through Time (BPTT) = chain rule applied across time steps.

∂L/∂h₁ = ∂L/∂hₙ × ∂hₙ/∂hₙ₋₁ × ... × ∂h₂/∂h₁

Each ∂hₜ/∂hₜ₋₁ = tanh'(hₜ) × Wₕ

tanh derivative ≤ 1. If Wₕ has eigenvalues < 1:
  Product of n such terms → exponentially small as n increases.

For long sequences (n=100): gradient from step 100 to step 1 ≈ 0
→ RNN can't learn long-range dependencies (e.g., connecting a word to one 50 tokens ago)
```

This is why vanilla RNNs fail on long sequences.

---

## LSTM — Long Short-Term Memory

The LSTM adds a **cell state** (long-term memory) and **gating mechanisms**
to control what to remember, forget, and output.

### The Three Gates

```
FORGET GATE: How much of the old cell state to keep?
  fₜ = σ(Wf × [hₜ₋₁, xₜ] + bf)
  σ output ∈ (0,1): 0 = forget completely, 1 = remember completely

INPUT GATE: What new information to store?
  iₜ = σ(Wi × [hₜ₋₁, xₜ] + bi)        ← how much to add
  c̃ₜ = tanh(Wc × [hₜ₋₁, xₜ] + bc)    ← what to add

OUTPUT GATE: What to output from the cell state?
  oₜ = σ(Wo × [hₜ₋₁, xₜ] + bo)
  hₜ = oₜ × tanh(cₜ)

CELL STATE UPDATE:
  cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ c̃ₜ
  (= forget some old info + add some new info)

⊙ = element-wise multiplication
```

### Why LSTMs Work

```
The cell state cₜ flows through with only MULTIPLICATIVE interactions.
Gradient of cell state w.r.t. earlier cell state:
  ∂cₜ/∂cₜ₋₁ = fₜ  (the forget gate)

The forget gate can be ≈ 1.0 for many steps → gradient flows through undiminished.
This is the gradient highway: "just pass it through unchanged if nothing should change."

LSTMs can maintain memory over hundreds of time steps.
```

### LSTM in PyTorch

```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True    # process sequence both forward and backward
        )
        # bidirectional doubles hidden size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: (batch, seq_len) integer token IDs
        embedded = self.embedding(x)         # (batch, seq_len, embed_dim)
        output, (h_n, c_n) = self.lstm(embedded)
        # output: (batch, seq_len, hidden_size*2)
        # h_n:    (num_layers*2, batch, hidden_size) — final hidden states

        # Use last position's output for classification
        last_output = output[:, -1, :]       # (batch, hidden_size*2)

        # Alternative: mean pooling over all positions
        # mean_output = output.mean(dim=1)

        return self.classifier(last_output)
```

---

## Building a Sentiment Classifier

```python
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

# Proper handling of variable-length sequences
def collate_fn(batch):
    texts, labels = zip(*batch)
    lengths = torch.tensor([len(t) for t in texts])
    padded  = pad_sequence(texts, batch_first=True, padding_value=0)
    return padded, torch.tensor(labels), lengths

# Pack padded sequences so LSTM ignores padding
def forward(self, x, lengths):
    embedded = self.embedding(x)
    packed   = pack_padded_sequence(embedded, lengths.cpu(),
                                    batch_first=True, enforce_sorted=False)
    packed_output, (h_n, c_n) = self.lstm(packed)
    output, _ = pad_packed_sequence(packed_output, batch_first=True)
    # Now 'output' only has real sequence outputs, not padding outputs
    ...
```

---

## Character-Level Language Model

The classic RNN application: predict the next character given previous characters.

```python
class CharLM(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers=2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        embedded = self.embedding(x)
        output, hidden = self.lstm(embedded, hidden)
        logits = self.head(output)  # predict next char at every position
        return logits, hidden

    def generate(self, start_token, max_len=200, temperature=0.8):
        """Generate text character by character."""
        self.eval()
        tokens = [start_token]
        hidden = None
        with torch.no_grad():
            for _ in range(max_len):
                x = torch.tensor([[tokens[-1]]])
                logits, hidden = self.forward(x, hidden)
                probs = F.softmax(logits[0, -1] / temperature, dim=0)
                next_token = torch.multinomial(probs, 1).item()
                tokens.append(next_token)
        return tokens
```

---

## RNN vs LSTM vs Transformer

| Aspect | RNN | LSTM | Transformer |
|---|---|---|---|
| Long-range dependencies | Poor | Good | Excellent |
| Training speed | Fast | Moderate | Fast (parallel) |
| Memory | Low | Moderate | High (attention) |
| Vanishing gradients | Severe | Mitigated | None |
| Sequential processing | Yes (can't parallelize) | Yes | No (parallelizable) |
| Used today | Rarely | Some production, time series | Dominant for NLP |

**LSTM is still used for:**
- Time series with strong temporal structure
- When sequence order matters more than global context
- Embedded/edge devices (smaller than transformers)
- When computation budget is very limited

---

## Summary

- RNNs process sequences with shared weights, maintaining hidden state
- Vanilla RNNs fail on long sequences due to vanishing gradients in BPTT
- LSTMs add cell state + forget/input/output gates → gradient highway
- Bidirectional LSTM: processes sequence in both directions → richer context
- `batch_first=True`: PyTorch LSTM expects (batch, seq, features) — cleaner
- Transformers have replaced LSTMs for most NLP tasks but LSTMs remain relevant

---

## Check Your Understanding — Q&A

### Q1. Why does an LSTM use tanh for the cell state update but sigmoid for the gates?

**Answer:** Gates need to output values in (0,1) — they're multiplicative switches:
0 = block signal, 1 = pass signal. Sigmoid outputs are in (0,1), perfect for gates.
The cell update c̃ₜ uses tanh to output values in (-1,1) — it can decrease or increase
the cell state (subtract or add information). If tanh were used for gates, you couldn't
cleanly "forget" (need exactly 0) or "fully remember" (need exactly 1).

---

### Q2. What is the difference between the output and hidden state in an LSTM?

**Answer:** An LSTM has two state vectors: hidden state hₜ and cell state cₜ.
- hₜ = short-term memory = output gate × tanh(cₜ). This is what's passed to the next layer and used for prediction.
- cₜ = long-term memory = the raw accumulation of information through time, protected from the vanishing gradient problem.
hₜ is filtered through the output gate; cₜ is the full memory. In the PyTorch API: `output` contains hₜ at every step, `h_n` is the final hₜ, `c_n` is the final cₜ.

---

### Q3. Why is a bidirectional LSTM useful for text classification?

**Answer:** In many tasks, the meaning of a word depends on both context that comes before
AND after it. A unidirectional LSTM only sees past context. A bidirectional LSTM runs one LSTM
forward (left to right) and one backward (right to left), then concatenates the outputs.
Each position gets context from both directions. For "The bank can guarantee deposits will
eventually cover future tuition costs" — the word "bank" is a financial institution, which
is clearer from the forward context "deposits" and backward context "tuition costs."

---

### Q4. Why have Transformers replaced LSTMs for most NLP tasks?

**Answer:** Two key reasons: (1) Parallelization — LSTMs process tokens sequentially (step 2
depends on step 1 completing), so you can't parallelize over the sequence length. Transformers
use attention which computes all pairwise interactions in parallel → 10-100× faster training.
(2) Long-range dependencies — attention directly connects any two positions regardless of
distance (O(1) path). LSTMs must propagate information through many steps (O(n) path).
Both make Transformers dramatically better for long documents and faster to train at scale.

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
