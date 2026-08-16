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

### Deriving BPTT in Full Matrix-Calculus Form

The scalar sketch above (`∂hₜ/∂hₜ₋₁ = tanh'(hₜ) × Wₕ`) glosses over the fact that `hₜ` is a
*vector* and `tanh'` applies element-wise — the correct object is a Jacobian, and getting
its shape right is what makes the vanishing-gradient argument rigorous rather than
hand-wavy.

Start from the recurrence: `zₜ = Wₓxₜ + Wₕhₜ₋₁ + b`, `hₜ = tanh(zₜ)`. Differentiate `hₜ`
with respect to `hₜ₋₁` using the chain rule through `zₜ`:
```
∂zₜ/∂hₜ₋₁ = Wₕ                                          (direct from the linear map)
∂hₜ/∂zₜ   = diag(1 - tanh²(zₜ)) = diag(1 - hₜ²)         (element-wise tanh derivative)

∂hₜ/∂hₜ₋₁ = diag(1 - hₜ²) · Wₕ                            (a matrix, not a scalar!)
```
Chaining this across `n` steps via the multivariable chain rule:
```
∂hₙ/∂h₁ = ∏_{t=2}^{n} [diag(1 - hₜ²) · Wₕ]
```
Take operator (spectral) norms of both sides. Since `1 - hₜ² ∈ (0,1]` for any real `hₜ`
(equality only at `hₜ=0`), `‖diag(1-hₜ²)‖ ≤ 1` always, so:
```
‖∂hₙ/∂h₁‖ ≤ ∏_{t=2}^{n} ‖diag(1-hₜ²)‖ · ‖Wₕ‖ ≤ ‖Wₕ‖^(n-1)
```
**This inequality is the entire vanishing-gradient theorem in one line:** if the largest
singular value of `Wₕ` is below 1, the upper bound shrinks geometrically in `n`; in
practice the `diag(1-hₜ²)` factors are almost always strictly less than 1 too (any neuron
that has saturated toward ±1 contributes a factor near 0), so real sequences vanish even
faster than the `‖Wₕ‖^(n-1)` bound alone suggests.

**Numeric example — 20 steps, quantifying the shrinkage.** Suppose (typical of a trained
RNN with normalized weights) the spectral norm of `Wₕ` is 0.9, and hidden units typically
sit around `hₜ ≈ 0.6` (a common operating point once tanh starts saturating), giving
`1 - hₜ² = 1 - 0.36 = 0.64` at every step. The per-step shrink factor is
`0.64 × 0.9 = 0.576`. Over 20 steps:
```
0.576^20 = e^(20·ln 0.576) = e^(20 × -0.5521) = e^(-11.04) ≈ 1.6 × 10⁻⁵
```
A gradient signal originating 20 steps in the future arrives at step 1 scaled down by a
factor of **~0.000016** — for a loss gradient that started at, say, 1.0, the update to the
weights responsible for information 20 steps back is on the order of `1.6e-5`, utterly
swamped by numerical noise and unable to drive any learning. This is why vanilla RNNs
empirically fail to learn dependencies spanning even a few dozen tokens, let alone the
hundreds a document might need.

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

### The Full Derivative — Why the Forget Gate Isn't the *Only* Term

`∂cₜ/∂cₜ₋₁ = fₜ` is the commonly quoted result, but it's only the **direct** term — it
treats `fₜ`, `iₜ`, `c̃ₜ` as if they were constants. They aren't: all three are functions of
`hₜ₋₁`, and `hₜ₋₁ = oₜ₋₁ ⊙ tanh(cₜ₋₁)` depends on `cₜ₋₁` too. The correct total derivative,
via the product rule and chain rule on `cₜ = fₜ⊙cₜ₋₁ + iₜ⊙c̃ₜ`:
```
∂cₜ/∂cₜ₋₁ = fₜ                                              ← direct path (cₜ₋₁ multiplies fₜ)
          + [∂fₜ/∂hₜ₋₁ ⊙ cₜ₋₁ + ∂iₜ/∂hₜ₋₁ ⊙ c̃ₜ + iₜ ⊙ ∂c̃ₜ/∂hₜ₋₁] · ∂hₜ₋₁/∂cₜ₋₁
```
where `∂hₜ₋₁/∂cₜ₋₁ = oₜ₋₁ ⊙ (1 - tanh²(cₜ₋₁))`, and each gate's derivative w.r.t. `hₜ₋₁`
carries its own sigmoid/tanh-derivative factor (e.g. `∂fₜ/∂hₜ₋₁ = fₜ(1-fₜ)·Wf`).

**Why the direct term `fₜ` dominates in practice:** gates are sigmoids, and a well-trained
LSTM drives them toward saturation (near 0 or 1) so the network's memory behavior is
decisive rather than mushy. But `σ(z)(1-σ(z))` — the sigmoid derivative — is *maximized at
0.25* when `σ(z)=0.5` and shrinks toward 0 as the gate saturates toward 0 or 1. So exactly
when a gate is doing something decisive (fₜ≈0.95, say), its own derivative `∂fₜ/∂hₜ₋₁` is
small (`0.95×0.05=0.0475`), which suppresses the extra "indirect" terms above relative to
the direct `fₜ` term. This is why `∂cₜ/∂cₜ₋₁ ≈ fₜ` is a good approximation for a trained
network even though it's not the literal total derivative — it's a consequence of gate
saturation, not an algebraic identity.

### Edge Case — LSTMs Can Still Vanish if the Forget Gate Is Badly Initialized

The gradient highway argument assumes `fₜ` stays close to 1. If the forget gate's bias
`bf` is initialized to 0 (a common default before this was understood as a pitfall),
`fₜ = σ(Wf·[hₜ₋₁,xₜ] + 0)` starts centered around `σ(0) = 0.5` for small/random weights —
already a 2× shrink per step, not the "≈1, no shrink" the architecture is famous for. Worse,
if training pushes `fₜ` toward 0 for a subset of units (which happens when the network
learns "aggressively forget the *previous* sentence at each period"), the multiplicative
highway shrinks fast:
```
5 consecutive steps with fₜ ≈ 0.01 each (a nearly-fully-forgetting gate):
  ∂c₅/∂c₀ ≈ f₁·f₂·f₃·f₄·f₅ = 0.01^5 = 1 × 10⁻¹⁰
```
That's a **10-billion-fold** attenuation over just 5 steps — far worse than the vanilla-RNN
example above over 20 steps, because the forget gate's decay is *learned to be aggressive*
rather than merely "not quite 1." This is exactly why the standard fix — initializing `bf`
to a positive value (commonly **+1**, giving `σ(1) ≈ 0.731` at the start of training) — is
in nearly every serious LSTM implementation: it biases the network toward "remember by
default" so gradients have a fighting chance to flow before the network has learned when
forgetting is actually appropriate.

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
- BPTT's gradient norm is bounded by `‖Wₕ‖^(n-1)` (spectral norm of the recurrent weight,
  raised to the number of steps) — a 20-step chain with spectral norm 0.9 and typical
  tanh saturation shrinks gradients to ~1.6×10⁻⁵ of their original size
- `∂cₜ/∂cₜ₋₁ ≈ fₜ` is an approximation, not an identity — it holds because gate saturation
  suppresses the indirect terms through `hₜ₋₁`, not because those terms are zero
- LSTMs still vanish if the forget gate is badly initialized or learns to be aggressive —
  forget-gate bias is conventionally initialized to +1 specifically to prevent this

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

## Failure Modes & Production War Stories

- **Exploding gradients from an un-clipped RNN on a long time series.** A demand-forecasting
  model trained on 200-step sequences produced `NaN` loss after ~300 training steps. Root
  cause: while tanh's derivative bounds the *saturating* direction of BPTT, `Wₕ`'s spectral
  norm had drifted above 1 (measured post-hoc at 1.4) during early training, so the same
  product-of-terms argument that causes vanishing when `‖Wₕ‖<1` causes **exploding**
  gradients when `‖Wₕ‖>1`: `1.4^200` overflows float32 (max ≈ 3.4×10³⁸) almost immediately
  since `ln(1.4)×200 ≈ 67.3`, i.e. `e^67.3 ≈ 1.9×10²⁹` before any saturation from tanh even
  kicks in. Diagnosed by logging the gradient norm every step — it grew geometrically for
  ~15 steps before the loss became NaN. Fix: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)`,
  a near-mandatory line for any RNN training loop.

- **Silent accuracy loss from ignoring `enforce_sorted` / padding mask.** A sentiment
  classifier's LSTM was fed padded sequences without `pack_padded_sequence`, so the LSTM
  processed the zero-padding tokens as if they were real content. For a batch where 80% of
  sequences were length 20 padded up to the batch max of 200, the model's hidden state at
  the "last position" (used for classification) had been driven through 180 steps of
  padding-token embeddings after the real content ended — effectively erasing the signal
  from the actual sentence. Validation accuracy was 58% (barely above the 50% majority-class
  baseline). Diagnosed by comparing `output[:, -1, :]` against `output` at the sequence's
  *true* last real position (via the stored `lengths` tensor) — the two were numerically
  very different for short sequences in a long-max batch. Fix: use `pack_padded_sequence`/
  `pad_packed_sequence` (as shown above) so the LSTM never runs its recurrence over padding.

- **Catastrophic forgetting from a zero-initialized forget-gate bias.** A document-level
  language model plateaued in perplexity much earlier than a published baseline using
  (nominally) the same architecture. The only difference: this implementation initialized
  all LSTM biases to 0 (a common default), while the baseline initialized the forget-gate
  bias to +1. Per the derivation above, `bf=0` starts the forget gate at `σ(0)=0.5`,
  discarding roughly half the cell state's magnitude every step from the very first
  gradient update — measured perplexity gap of roughly 15% relative at convergence. Fixed
  by re-initializing `bf=1.0` for all LSTM layers (`for name, param in lstm.named_parameters(): if 'bias' in name: param.data[hidden_size:2*hidden_size].fill_(1.0)`,
  since PyTorch concatenates `[input, forget, cell, output]` gate biases into one tensor).

- **Bidirectional LSTM leaking future information into an autoregressive generation task.**
  A team reused their bidirectional sentiment-classifier LSTM as the encoder for a
  sequence-generation model and got suspiciously good training loss but garbage generated
  text. Root cause: the backward-direction LSTM in a `bidirectional=True` module has, by
  construction, already seen every token including ones the model is supposed to be
  predicting — perfectly fine for classification (whole sequence is available at inference)
  but a direct label leak for autoregressive generation, where only past tokens should be
  visible. Diagnosed by checking training loss versus generation quality: training loss hit
  0.02 (near-zero) astonishingly fast for a generation task, a red flag that the model had
  access to information it shouldn't. Fix: use a unidirectional LSTM for any
  autoregressive/generative task; reserve bidirectional processing for tasks where the full
  sequence is genuinely available at inference time (classification, tagging).

- **Hidden state not detached across truncated-BPTT windows causing a graph memory leak.**
  A char-level LM trained on very long documents used truncated BPTT (splitting a long
  sequence into chunks and carrying the hidden state across chunks for continuity) but
  forgot to call `.detach()` on the carried-over hidden state between chunks. Each chunk's
  backward pass tried to backpropagate through the *entire* history of chunks processed so
  far in that epoch, since PyTorch's autograd graph kept growing. GPU memory usage grew
  linearly with the number of chunks processed, exhausting a 16GB GPU after ~40 chunks (a
  fixed per-chunk graph should have flat memory usage). Diagnosed via `torch.cuda.memory_allocated()`
  logged every chunk, showing linear rather than flat growth. Fix:
  `hidden = tuple(h.detach() for h in hidden)` between chunks, keeping the *values* for
  continuity while cutting the *gradient graph*.

---

## Interview-Level Drills

### D1. Derive the bound on the BPTT gradient norm and explain precisely what condition on the recurrent weight matrix causes vanishing gradients.

**Answer:** `hₜ = tanh(Wₓxₜ + Wₕhₜ₋₁ + b)`, so `∂hₜ/∂hₜ₋₁ = diag(1-hₜ²)·Wₕ` by the chain
rule. Chaining across `n` steps: `∂hₙ/∂h₁ = ∏_{t=2}^{n}[diag(1-hₜ²)·Wₕ]`. Taking operator
norms, since `diag(1-hₜ²)` has entries in `(0,1]`, `‖∂hₙ/∂h₁‖ ≤ ‖Wₕ‖^(n-1)`. If the largest
singular value of `Wₕ` is strictly less than 1, this upper bound shrinks geometrically with
`n`, and since real hidden units are rarely exactly at `hₜ=0` (where `1-hₜ²=1` is maximal),
the true gradient shrinks even faster than the bound. The vanishing condition is precisely
`‖Wₕ‖ < 1` (spectral norm), compounded by tanh saturation.

### D2. Why does `∂cₜ/∂cₜ₋₁ = fₜ` overstate how clean the LSTM's gradient highway actually is, and when does the approximation break down?

**Answer:** That expression only captures the direct multiplicative path in
`cₜ = fₜ⊙cₜ₋₁ + iₜ⊙c̃ₜ`; the full total derivative includes indirect terms through
`∂fₜ/∂hₜ₋₁`, `∂iₜ/∂hₜ₋₁`, `∂c̃ₜ/∂hₜ₋₁` (all of which flow because `hₜ₋₁` depends on `cₜ₋₁`).
The approximation is good specifically because sigmoid gates near saturation (`fₜ≈0` or
`fₜ≈1`) have small derivatives (`σ'=σ(1-σ)` is maximized at 0.25 when `σ=0.5` and shrinks
toward 0 at the extremes) — so a *confidently-set* gate suppresses the indirect terms. It
breaks down when gates sit near 0.5 (undecided, e.g. early in training or with poor
initialization), where the indirect terms are largest relative to the direct term and the
"clean highway" story is least accurate.

### D3. A vanilla RNN and an LSTM are both trained on a task requiring a 100-token dependency. Quantify why one works and the other doesn't.

**Answer:** For the vanilla RNN, the gradient scales as `‖Wₕ‖^99` (99 intervening steps).
Even with `‖Wₕ‖=0.95` (close to 1, a "well-behaved" weight matrix), `0.95^99 = e^(99×ln0.95)
= e^(99×-0.0513) = e^(-5.08) ≈ 0.0062` — the gradient is already reduced by more than
99% before accounting for any tanh saturation. For the LSTM, the cell-state path multiplies
by `fₜ` at each step, but a well-trained forget gate for a task with a genuine 100-step
dependency will learn `fₜ≈0.99` or higher for the relevant units (since forgetting the
needed information would directly increase the loss), giving `0.99^99 = e^(99×-0.01005) =
e^(-0.995) ≈ 0.37` — a 63% reduction, dramatically better than the RNN's 99.4% reduction
over the same span, purely because the gate is a *learned, near-1* multiplier rather than a
fixed sub-1 matrix norm.

### D4. What breaks if you feed padded sequences directly into an `nn.LSTM` without `pack_padded_sequence`?

**Answer:** The LSTM has no notion of "this token is padding" — it processes the
zero-padding token embeddings exactly like real tokens, updating its hidden and cell state
at every padded position. For a batch with highly variable sequence lengths (e.g. true
length 20 padded to a batch max of 200), the state used for downstream prediction (often
`output[:, -1, :]`, the "last" position) has been driven through up to 180 additional
recurrent steps of pure padding after the real content ended, which can substantially
corrupt or wash out the signal accumulated from the actual sequence — for short sequences
in a long-max-length batch this can reduce classification accuracy to barely above the
majority-class baseline. `pack_padded_sequence` tells cuDNN's LSTM kernel to skip
computation past each sequence's true length entirely, so both correctness and speed are
fixed together.

### D5. Why is a bidirectional LSTM the wrong choice for an autoregressive text generation model, even though it improves classification accuracy?

**Answer:** A bidirectional LSTM's backward-direction pass processes the sequence from the
end to the start, meaning at any given position it has already incorporated information
from every *future* token. For classification (the whole input is available before making
one prediction) this is a pure benefit — richer context, no leakage, since there's no
"future" relative to the single prediction being made. For autoregressive generation, the
model must predict token `t` using only tokens `1..t-1`; a bidirectional encoder violates
this by construction, giving the model access to the exact tokens it's being asked to
predict during training (hence anomalously low training loss) while being unable to
replicate that access at inference (when future tokens don't exist yet) — producing a
train/inference mismatch that manifests as garbage generated text despite good training
metrics.

### D6. You're using truncated BPTT and carrying the hidden state across chunks for continuity. What's the one-line bug that causes GPU memory to grow without bound, and why?

**Answer:** Forgetting to `.detach()` the hidden (and cell) state before passing it into
the next chunk. PyTorch's autograd builds a computation graph lazily as tensors are used;
if the hidden state carried into chunk `k+1` still has `.grad_fn` pointing back into chunk
`k`'s graph, then chunk `k+1`'s backward pass — intended to only backprop through chunk
`k+1` — will keep walking backward through every previous chunk's graph as well, and none
of that memory is freed until the *entire* accumulated graph is eventually backpropped
through (or never, if training continues indefinitely). The fix,
`hidden = tuple(h.detach() for h in hidden)`, keeps the numerical *values* for state
continuity across chunks while severing the gradient graph, so each chunk's backward pass
only touches that chunk's own computation — restoring flat, chunk-count-independent memory
usage.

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
