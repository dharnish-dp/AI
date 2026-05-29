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

## Summary

- Data parallelism: same model on each GPU, different data → average gradients
- DDP: the standard approach for multi-GPU training — faster than DataParallel
- Gradient accumulation: simulate large batches on limited GPU count
- Mixed precision (FP16): always add this — halves memory, 2-3× faster
- FSDP: shards model across GPUs — enables training models larger than GPU memory
- Always use `torchrun` (not `mp.spawn`) for modern distributed training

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
