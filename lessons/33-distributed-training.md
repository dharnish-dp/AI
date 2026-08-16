# Lesson 33 — Distributed Training: Multi-GPU and Multi-Node

## Goal
Train large models faster using multiple GPUs. Understand the parallelism
strategies and how to implement them with PyTorch's distributed training tools.

## Prerequisites
Lessons 12–15 (Neural Networks, Backprop, Optimization, Regularization)

## After This Lesson You Will Be Able To
- Train on multiple GPUs using DataParallel and DistributedDataParallel
- Understand data parallelism vs model parallelism
- Use gradient accumulation for large effective batch sizes
- Configure multi-GPU training in practice

---

## Why Distributed Training?

```
Single GPU (A100 80GB) training a 7B LLM:
  Model weights (FP16): 7B × 2 bytes = 14 GB
  Gradients (FP16):     14 GB
  Optimizer (Adam FP32): 7B × 8 bytes = 56 GB
  Total: ~84 GB → DOESN'T FIT on one A100

Large batch for stable training:
  BatchSize=512, but single GPU fits BatchSize=8
  → Need 64 GPUs or gradient accumulation

Training time:
  ResNet50, ImageNet, single GPU: 3 days
  ResNet50, ImageNet, 8 GPUs:     ~9 hours
```

---

## Strategy 1: Data Parallelism

Same model on each GPU, different data in each GPU's forward pass.
Gradients are averaged across GPUs after backward pass.

```
GPU 0: model copy → process batch 0 → gradient 0
GPU 1: model copy → process batch 1 → gradient 1
GPU 2: model copy → process batch 2 → gradient 2
GPU 3: model copy → process batch 3 → gradient 3
                  ↓
         Average gradients
                  ↓
         Update all models identically
```

Effective batch size = batch_per_gpu × num_gpus.

### DataParallel (Simple, Single Machine)

```python
import torch
import torch.nn as nn

model = YourModel()

if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)   # wraps model, parallelizes automatically

model = model.cuda()

# Training loop unchanged — DataParallel handles the parallelism
for batch_X, batch_y in dataloader:
    batch_X, batch_y = batch_X.cuda(), batch_y.cuda()
    output = model(batch_X)   # automatically split across GPUs
    loss = criterion(output, batch_y)
    loss.backward()
    optimizer.step()
```

**DataParallel limitations:**
- GIL bottleneck: main process gathers/scatters on GPU 0 (unbalanced load)
- Not scalable to multiple nodes (single machine only)
- Deprecated in favor of DistributedDataParallel

---

### DistributedDataParallel (DDP — The Standard)

```python
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

def train_on_rank(rank, world_size, dataset, epochs=10):
    """Called once per GPU process."""
    # Initialize process group
    dist.init_process_group(
        backend='nccl',        # NCCL: fastest for GPU-GPU communication
        init_method='env://',  # uses MASTER_ADDR and MASTER_PORT env vars
        world_size=world_size,
        rank=rank
    )

    # Each process gets a different GPU
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    # Model
    model = YourModel().to(device)
    model = DDP(model, device_ids=[rank])   # wrap with DDP

    # Data: each process gets a DIFFERENT subset of the data
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(dataset, batch_size=64, sampler=sampler)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        sampler.set_epoch(epoch)  # ensures different shuffling each epoch

        model.train()
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            output = model(batch_X)
            loss = criterion(output, batch_y)
            loss.backward()           # DDP automatically AllReduce gradients
            optimizer.step()

        # Logging: only on rank 0 (one process logs)
        if rank == 0 and epoch % 5 == 0:
            print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

    dist.destroy_process_group()

# Launch: spawn one process per GPU
if __name__ == '__main__':
    world_size = torch.cuda.device_count()
    mp.spawn(train_on_rank,
             args=(world_size, dataset, 10),
             nprocs=world_size,
             join=True)
```

### Launching Multi-Node DDP

```bash
# On machine 1 (master):
MASTER_ADDR=192.168.1.100 MASTER_PORT=29500 \
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 train.py

# On machine 2:
MASTER_ADDR=192.168.1.100 MASTER_PORT=29500 \
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 train.py

# Simpler: use torch.distributed.launch (deprecated) or torchrun
torchrun --nproc_per_node=4 train.py  # 4 GPUs, single node
```

---

## Strategy 2: Gradient Accumulation — Simulating Large Batches

When you can't afford more GPUs but need larger effective batch size:

```python
accumulation_steps = 8   # effective batch = 8 × 32 = 256

model.train()
optimizer.zero_grad()

for i, (batch_X, batch_y) in enumerate(dataloader):
    batch_X, batch_y = batch_X.cuda(), batch_y.cuda()

    output = model(batch_X)
    loss = criterion(output, batch_y)

    # Scale loss to account for accumulation
    loss = loss / accumulation_steps
    loss.backward()    # accumulate gradients (don't zero yet)

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()     # update after accumulation_steps batches
        optimizer.zero_grad()
        scheduler.step()

# This gives the same result as training with batch_size = 8 × mini_batch_size
# But uses only 1 mini_batch worth of GPU memory at a time
```

---

## Mixed Precision Training — FP16 + FP32

Cuts memory in half and speeds up computation 2-3× on modern GPUs.

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()   # handles the scaling needed for stable FP16 training

for batch_X, batch_y in dataloader:
    batch_X, batch_y = batch_X.cuda(), batch_y.cuda()
    optimizer.zero_grad()

    # Forward pass in FP16
    with autocast():
        output = model(batch_X)
        loss = criterion(output, batch_y)

    # Backward pass: scaler prevents FP16 underflow
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
```

---

## Strategy 3: Model Parallelism

When the model doesn't fit on a single GPU:

```python
# Tensor Parallelism: split each weight matrix across GPUs
# Implemented by libraries like Megatron-LM, DeepSpeed, FSDP

# Simplified example: split a linear layer across 2 GPUs
class TensorParallelLinear:
    def __init__(self, in_features, out_features):
        # Split output dimension across 2 GPUs
        self.W0 = nn.Linear(in_features, out_features//2).to('cuda:0')
        self.W1 = nn.Linear(in_features, out_features//2).to('cuda:1')

    def forward(self, x):
        x0 = x.to('cuda:0')
        x1 = x.to('cuda:1')
        out0 = self.W0(x0)
        out1 = self.W1(x1)
        return torch.cat([out0, out1.to('cuda:0')], dim=-1)
```

### FSDP — Fully Sharded Data Parallel (Modern Standard)

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

# Shards model parameters, gradients, AND optimizer states across GPUs
# 8 GPUs: each GPU holds 1/8 of every layer's parameters
# When a layer runs: gathers parameters from all GPUs, computes, discards

auto_wrap_policy = functools.partial(
    size_based_auto_wrap_policy, min_num_params=1e6
)
model = FSDP(model, auto_wrap_policy=auto_wrap_policy)

# Training loop is the same as DDP — FSDP handles communication
```

FSDP enables training 70B+ parameter models on 8 GPUs by keeping each GPU's memory at 1/8.

---

## Choosing a Strategy

| Strategy | Memory | Speed | Complexity | Use When |
|---|---|---|---|---|
| DataParallel | 1× (each GPU has full model) | Medium | Low | Quick start, ≤4 GPUs |
| DDP | 1× per GPU | Fast | Medium | Standard multi-GPU training |
| Gradient Accum. | 1× (single GPU) | Normal | Low | Simulate large batch, no extra GPU |
| Mixed Precision | 0.5× | 2-3× faster | Low | Always — add to any training |
| FSDP | 1/N per GPU | Fast | High | Model doesn't fit on one GPU |
| Tensor Parallel | 1/N per GPU | Fastest | Very High | LLM pretraining at scale |

---

## Deriving the Communication Cost of AllReduce

DDP's `loss.backward()` triggers an AllReduce of gradients across all GPUs. This is not free —
understanding its cost is the difference between correctly predicting whether adding more GPUs
helps or whether you become communication-bound.

### Ring-AllReduce, Step by Step

The standard algorithm (used by NCCL) arranges `N` GPUs in a logical ring and does the AllReduce
in two phases, each moving data around the ring:

```
Phase 1 — Reduce-Scatter:
  Each GPU splits its gradient tensor into N chunks.
  In N-1 steps, GPU i sends chunk to its neighbor and accumulates the chunk it receives.
  After N-1 steps: GPU i holds the FULLY REDUCED SUM of chunk i (not the full tensor).

Phase 2 — All-Gather:
  In N-1 more steps, GPUs pass their fully-reduced chunk around the ring.
  After N-1 steps: every GPU holds all N fully-reduced chunks = the complete averaged gradient.
```

**Deriving the total data moved per GPU.** Let the gradient tensor have size `S` bytes total.
Each GPU sends/receives `S/N` bytes per step (one chunk). Reduce-scatter takes `N-1` steps,
all-gather takes `N-1` steps:

```
Data sent per GPU = (N-1) steps × (S/N) bytes/step  [reduce-scatter]
                   + (N-1) steps × (S/N) bytes/step  [all-gather]
                   = 2(N-1)(S/N) bytes
```

As `N` grows large, `2(N-1)/N → 2`, so **each GPU sends/receives roughly `2S` bytes total,
independent of `N`** — this is why ring-AllReduce scales well: communication cost per GPU
doesn't grow with the number of GPUs (unlike a naive all-to-all approach, which would be
`O(N·S)` per GPU).

### Worked Example 1 — 7B Model, 8 GPUs, Single Node (NVLink)

From the lesson's opening numbers: a 7B-parameter model in FP16 has gradients of size
`S = 7×10⁹ params × 2 bytes = 14×10⁹ bytes = 14 GB`. Cluster: 8 GPUs on NVLink at
`B = 300 GB/s` per-link bandwidth.

```
N = 8
Data moved per GPU = 2(N-1)/N × S = 2×7/8 × 14 GB = 1.75 × 14 GB = 24.5 GB

Time for AllReduce ≈ (data moved per GPU) / bandwidth = 24.5 GB / 300 GB/s = 0.0817s ≈ 82ms
```

Compare to a compute step: if one forward+backward pass over a batch takes, say, 250ms on this
hardware, communication (82ms) adds roughly `82 / (250+82) ≈ 24.7%` overhead per step — not
negligible, which is exactly why overlapping communication with backward-pass compute (DDP does
this by starting AllReduce on each layer's gradient as soon as that layer's backward finishes,
rather than waiting for the whole backward pass) is a critical optimization, not a nice-to-have.

### Worked Example 2 — Harder Case: Multi-Node, Cross-Node Bandwidth Bottleneck

Same 7B model, but now 2 nodes × 8 GPUs = 16 GPUs total. Intra-node NVLink is still 300 GB/s,
but inter-node network (Ethernet/InfiniBand) is only `B_net = 25 GB/s`, and only one NIC per
node carries all inter-node traffic.

```
N = 16
Data moved per GPU (ring-AllReduce, ideal single ring) = 2(N-1)/N × S = 2×15/16 × 14 GB
                                                          = 1.875 × 14 GB = 26.25 GB
```

But a naive single ring across 16 GPUs spanning 2 nodes routes most of its steps over the slow
inter-node link (each of the 16 ring hops has some chance of crossing nodes; with a naive
ordering, roughly 2 of the 16 hops cross the node boundary, i.e., 2/16 = 12.5% of ring hops are
inter-node). The inter-node hops are the bottleneck since `B_net (25 GB/s) ≪ B_nvlink (300 GB/s)`:

```
Per-GPU inter-node data (2 of 16 hops in each of 2 phases → 4 of 32 total hop-transfers,
each moving S/N = 14GB/16 = 0.875 GB):
  4 × 0.875 GB = 3.5 GB routed over the 25 GB/s link per GPU

Time for those inter-node hops alone ≈ 3.5 GB / 25 GB/s = 0.14s = 140ms

Time for the remaining intra-node hops (28 of 32 hop-transfers × 0.875GB = 24.5GB @ 300GB/s):
  24.5 / 300 = 0.0817s = 82ms

Because inter-node and intra-node transfers happen on different physical links, they can
overlap — but the SLOWEST link determines the floor: 140ms just for the cross-node hops,
compared to 82ms for the entire single-node case in Example 1.
```

**Conclusion: doubling GPU count from 8 to 16 by adding a second node roughly *increases*
per-step AllReduce time (82ms → ~140ms+) rather than keeping it flat**, because the topology-
aware ring can't avoid routing some traffic over the much slower inter-node link. This is the
core reason production multi-node training uses hierarchical AllReduce (reduce within each node
first over NVLink, then AllReduce just the much smaller node-level partial sums over the network,
then broadcast back down) instead of a naive flat ring across all GPUs regardless of node
boundary — hierarchical AllReduce cuts the inter-node traffic by roughly a factor of
(GPUs per node), i.e., 8x less data crossing the slow 25GB/s link in this example.

---

## Summary

- Data parallelism: same model on each GPU, different data → average gradients
- DDP: the standard approach for multi-GPU training — faster than DataParallel
- Gradient accumulation: simulate large batches on limited GPU count
- Mixed precision (FP16): always add this — halves memory, 2-3× faster
- FSDP: shards model across GPUs — enables training models larger than GPU memory
- Always use `torchrun` (not `mp.spawn`) for modern distributed training
- Ring-AllReduce moves `2(N-1)/N × S` bytes per GPU — roughly constant `2S` regardless of GPU
  count, but multi-node clusters need hierarchical AllReduce or the slow inter-node link dominates

---

## Failure Modes & Production War Stories

- **Silent gradient desync across nodes from a non-deterministic collective op ordering.** A
  custom training loop called `all_reduce` on a *subset* of parameters conditionally (skipping
  frozen layers based on a Python `if param.requires_grad` check), but one node had a stale
  checkpoint where a different set of layers was frozen than the others — so different nodes
  issued a different number and order of collective calls. NCCL doesn't error on this; it just
  hangs waiting for a call that never arrives from the mismatched node, or in more subtle cases
  matches up the wrong tensors across ranks by call order, silently corrupting gradients rather
  than crashing. Diagnosis: loss curves on two of eight nodes silently diverged into NaN over
  ~200 steps while the job kept running with no error; root-caused only by checksumming which
  parameters had `requires_grad=True` on each rank and finding a mismatch. Fix: assert that the
  set and order of collective operations is identical across all ranks at job start (broadcast
  and compare a hash of "layers requiring grad" from rank 0 to all ranks before training begins).
- **Gradient accumulation with the wrong sampler produced a biased effective batch.** A team set
  `accumulation_steps=8` to simulate batch=256 from batch=32, but used a `DistributedSampler`
  without calling `sampler.set_epoch(epoch)` before each epoch — so the same 32-example
  mini-batches repeated in the same order every epoch on each rank, meaning gradient accumulation
  was quietly overweighting the first `32 × 8 = 256` examples of the dataset (always the ones
  accumulated together) relative to examples that landed later in the fixed, un-reshuffled
  ordering. Diagnosis: training loss decreased normally but validation accuracy plateaued well
  below the single-GPU baseline, and inspecting per-example gradient contribution over an epoch
  showed uneven example coverage. Fix: `set_epoch()` must be called every epoch on every rank
  before the dataloader is iterated — DDP + gradient accumulation + a forgotten `set_epoch` is
  a documented, easy-to-miss combination bug.
- **Mixed precision loss scaling masked a genuine gradient explosion as "just an underflow."**
  `GradScaler` automatically skips the optimizer step and halves the scale factor whenever it
  detects `inf`/`NaN` gradients — this is designed to handle transient FP16 underflow, but in
  one run, gradients were exploding for a real reason (a learning rate 10x too high after a
  config typo), and `GradScaler` silently absorbed the resulting `inf` gradients by skipping ~40%
  of optimizer steps for the first 500 steps, making training *look* like normal slow progress
  (loss decreasing, just more slowly) rather than surfacing an obvious divergence. Diagnosis:
  `scaler.get_scale()` had dropped from the default 65536 down to 8 — an unusually large number
  of skipped steps — which is loggable but wasn't being logged. Fix: log `scaler.get_scale()`
  and the count of skipped steps every epoch; a sustained low scale factor or high skip rate is
  itself an anomaly signal, not just an implementation detail to ignore.
- **FSDP's per-layer gather created a memory spike that didn't show up in steady-state
  profiling.** FSDP shards parameters across GPUs and gathers the full layer just-in-time for
  each forward/backward computation, then discards it. A model with one unusually large layer
  (a 2B-parameter embedding table, versus ~50M-parameter typical layers) caused a memory spike
  exactly when that layer's full parameters were gathered onto every GPU simultaneously — 2B
  params × 2 bytes (FP16) = 4GB gathered on top of the already-resident 1/8-sharded ~1GB per GPU,
  which was fine on 80GB A100s but OOM'd on 24GB consumer GPUs used for a smaller-scale
  reproduction. Diagnosis: steady-state `nvidia-smi` sampling (every 10s) never caught the spike
  because the gather-compute-discard cycle for that one layer took under 200ms; only continuous
  memory profiling (`torch.cuda.memory._record_memory_history`) caught the transient peak.
  Fix: apply a finer-grained auto-wrap policy that shards large layers (like embeddings)
  internally rather than gathering them as a single monolithic unit.

---

## Interview-Level Drills

### Q5. Derive why ring-AllReduce's per-GPU communication cost is roughly independent of the number of GPUs, and explain the one regime where this breaks down.

**Answer:** Ring-AllReduce splits the `S`-byte tensor into `N` chunks and does `N-1` steps of
reduce-scatter followed by `N-1` steps of all-gather, each step moving `S/N` bytes per GPU. Total
per-GPU traffic is `2(N-1)(S/N) = 2S(N-1)/N`. As `N→∞`, `(N-1)/N → 1`, so the cost converges to
`2S` — a constant independent of `N`. This breaks down when the physical topology isn't a
uniform, symmetric ring with equal bandwidth on every link: on a multi-node cluster, some ring
hops cross a much slower inter-node network link. The *effective* bottleneck becomes whichever
link on the ring is slowest, and as you add more nodes without a topology-aware algorithm
(hierarchical AllReduce), the fraction of hops that must cross the slow inter-node link doesn't
shrink proportionally, so real wall-clock communication time increases with node count even
though the "2S bytes per GPU" formula stays the same — the formula counts bytes, not the
bandwidth available for each byte.

---

### Q6. Why does the linear LR scaling rule (Q1 above) eventually break down at very large batch sizes, and what's the mechanism?

**Answer:** The linear scaling rule works because increasing batch size by `k×` reduces gradient
variance by `k×` (variance of a mean of `k` samples scales as `1/k`), so you can take a `k×`
larger step and land at roughly the same "risk" of overshooting a sharp minimum. But this
argument assumes the loss surface's local curvature is roughly constant over the step size range
being considered. At very large batch sizes (beyond roughly 8-16x a well-tuned baseline), the
required step size becomes large enough that a single step can move past regions where the local
quadratic (second-order Taylor) approximation of the loss surface remains valid — the gradient
computed at the start of the step is no longer representative of the gradient over the whole
step, so the update overshoots and training destabilizes or generalizes worse (the well-documented
"large-batch generalization gap"). The practical fix is LR warmup (avoids early instability while
the model is far from any well-behaved local curvature) plus techniques like LARS/LAMB that
adapt per-layer learning rates to the local gradient-to-weight-norm ratio instead of scaling
globally.

---

### Q7. Two nodes in your 16-GPU DDP job have a NIC replaced mid-training (fine afterward), but training resumes cleanly with no errors — 40 minutes later someone notices validation accuracy has been silently worse ever since. What's your hypothesis and how do you confirm it?

**Answer:** Hypothesis: the NIC swap caused a transient network partition/packet loss during an
AllReduce call, and NCCL's error handling (depending on configured timeout/retry behavior)
either silently dropped or corrupted part of a gradient AllReduce rather than crashing the job —
some checkpointing/retry logic resumed training from a checkpoint saved mid-corruption, or one
rank's optimizer state diverged from the others without the job terminating. To confirm: compare
checksums of the model's parameters across all 16 ranks right now (`dist.all_reduce` a hash of
each rank's state_dict and check for equality) — if any two ranks disagree, that's definitive
proof of exactly this desync, since DDP is *supposed* to guarantee bit-identical parameters
across ranks after every step. The fix going forward is enabling `TORCH_NCCL_ASYNC_ERROR_HANDLING`
(or the current equivalent) so NCCL communication failures raise an exception and kill the job
rather than silently continuing with a subset of ranks out of sync.

---

### Q8. When does gradient accumulation NOT produce the same result as training with the larger effective batch size directly, even with correct code?

**Answer:** Any layer with batch-dependent statistics breaks the equivalence — most notably
BatchNorm. BatchNorm computes running mean/variance over the *current mini-batch* during each
forward pass; with gradient accumulation, each of the `k` accumulation steps sees a small
mini-batch (say 32) and normalizes using that mini-batch's statistics, then accumulates
gradients — this is mathematically different from a true batch of `32×k` computing BatchNorm
statistics over the *full* larger batch in one shot. The loss/gradient values end up subtly
different because the normalization denominator (and thus the gradient through the normalization
op) differs. This is why architectures with BatchNorm are more sensitive to how gradient
accumulation is implemented, and why many modern large-batch training recipes prefer LayerNorm
or GroupNorm (whose statistics are computed per-example or per-group, not per-batch) specifically
because they don't have this accumulation-vs-direct-batch discrepancy.

---

## Check Your Understanding — Q&A

### Q1. You're training with DDP on 4 GPUs. Your effective batch size is 4×32=128. Should you change the learning rate?

**Answer:** Yes — linear scaling rule: scale learning rate proportionally to batch size.
Single GPU with batch 32: lr=1e-3. With 4 GPUs (effective batch 128): lr=4e-3.
Intuition: larger batches give lower-variance gradient estimates, so you can safely take
larger steps. The linear scaling rule works well for moderate batch size increases (up to
~8× the baseline). For very large batches, use warmup (start at base lr, ramp up over
first ~5% of training) to avoid early instability.

---

### Q2. Why does DDP perform better than DataParallel even on a single node?

**Answer:** DataParallel uses one process with multiple threads (GIL bottleneck), gathers
all data to GPU 0 for gradient aggregation (GPU 0 is overloaded), and uses Python's
module replication on every forward pass. DDP uses separate processes (no GIL), uses
AllReduce communication (each GPU contributes equally, no bottleneck), and each process
communicates directly via NCCL without going through a central GPU. DDP is ~2× faster
on multi-GPU single-node compared to DataParallel.

---

### Q3. Your training process crashes with CUDA out-of-memory after 1000 steps, but the first 999 steps were fine. What happened?

**Answer:** Memory leak from accumulated tensors. Common causes: (1) Loss accumulation without
`.item()` — `total_loss += loss` keeps gradients attached; use `total_loss += loss.item()`.
(2) Storing model outputs for later inspection — keeping references prevents GC.
(3) Logging that saves tensors to a list. Fix: use `.detach()` or `.item()` when storing
values. Use `torch.cuda.memory_summary()` to see what's consuming memory at the crash point.
Also: `gc.collect()` + `torch.cuda.empty_cache()` at end of each epoch can help.

---

### Q4. What is the AllReduce operation in DDP, and why is it necessary?

**Answer:** AllReduce computes the sum (or average) of tensors across all processes and
distributes the result back to all processes. In DDP, after `loss.backward()`, each GPU
has computed gradients on its own data batch. These gradients are different across GPUs
(different data). AllReduce averages them so every GPU ends up with the same gradient —
the gradient you would have computed on the full batch. Then each GPU applies the same
update step, keeping all models identical. Without AllReduce, each GPU would diverge —
they'd optimize on different data with no communication, producing different models.

---

## Hands-On Practice Tasks

### Task — Apply This Lesson's Key Skill Right Now

The code in this lesson teaches you the concept. Now do the hard part:

**Run every code example in this lesson** on your machine. Don't just read — type and run.

**The Single Most Important Exercise for This Lesson:**

Pick the most complex code example in this lesson. Do the following in order:
1. Run it as-is and confirm you get the expected output
2. Modify ONE thing (a hyperparameter, a model size, a data transformation)
3. Re-run and observe what changed. Write down in a notebook: what changed, why
4. Try to break it — introduce a shape bug, wrong loss, missing step. Read the error.
5. Fix it without looking at the original — use the error message to guide you

**Why this works:** The top 1% encounter more errors than anyone else — and they fix them faster.
Every error you debug is a permanent memory: "this error means that." There is no shortcut.

## What Top 1% Engineers Know

**The gap between knowing and doing is enormous.**

Reading this lesson and running the examples puts you in the top 20% — most engineers
only read documentation and copy-paste. Running the examples with modifications puts you
in the top 10%. Writing the key algorithm from memory puts you in the top 5%.
Building a complete project from scratch puts you in the top 1%.

**The formula is simple:**
- Read the concept once to understand
- Run the code to see it work
- Modify the code to deepen understanding
- Rebuild from scratch to cement it
- Apply to a new problem to master it
