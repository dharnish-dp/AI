# Lesson 16 — Convolutional Neural Networks (CNNs)

## Goal
Understand CNNs — the architecture that made deep learning work for images.
The convolution operation is the key insight. Everything else follows from it.

## Prerequisites
Lesson 15 — Regularization

## After This Lesson You Will Be Able To
- Explain what a convolution does and why it's better than fully-connected layers for images
- Implement a CNN for image classification in PyTorch
- Use transfer learning to get ImageNet-level performance on custom datasets
- Read CNN architecture descriptions (ResNet, VGG, EfficientNet)

---

## Why Not Just Use Fully-Connected Layers for Images?

A 224×224 RGB image = 224 × 224 × 3 = **150,528 inputs**.

```
Fully-connected layer: 150,528 inputs × 1,000 neurons = 150 million weights
Just in the first layer! On a 5-layer network → billions of parameters.

Problems:
1. Way too many parameters → overfit on any reasonable dataset
2. No spatial awareness: pixel (10, 10) is treated same as pixel (100, 200)
3. Not translation invariant: learns "cat in top-left" ≠ "cat in center"
```

We need an operation that:
- Shares weights across spatial positions
- Captures local patterns
- Is translation invariant

That's the convolution.

---

## The Convolution Operation

A convolution kernel (filter) slides across the image, computing dot products:

```
IMAGE PATCH (3×3):     FILTER (3×3):      OUTPUT:
[1, 0, 1]              [1, 0, -1]
[0, 1, 0]    •         [1, 0, -1]    =  sum of element-wise multiply
[1, 0, 1]              [1, 0, -1]       = 1-0+1+0-0+0+1-0+1 = 4 (this position)

The filter slides across every position → produces a feature map
```

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# One conv layer
conv = nn.Conv2d(
    in_channels=3,    # RGB input
    out_channels=32,  # 32 different filters
    kernel_size=3,    # 3×3 filter
    padding=1,        # pad to maintain spatial size
    stride=1          # step size
)

# Input:  (batch=8, channels=3, height=32, width=32)
x = torch.randn(8, 3, 32, 32)
out = conv(x)
print(out.shape)  # (8, 32, 32, 32) — 32 feature maps, same spatial size

# What each filter learns:
# Filter 1: vertical edges
# Filter 2: horizontal edges
# Filter 3: diagonal edges
# Filter 4: blue regions
# ... (all 32 filters are learned from data)
```

### Why Convolutions Are Efficient

```
Fully-connected on 32×32 image → 1024 inputs × 256 neurons = 262,144 weights
Convolution (32 filters, 3×3)  → 32 × 3 × 3 × 3 = 864 weights (weight sharing!)

Same filter reused at every spatial position.
Learns: "does a vertical edge exist here?" and checks it everywhere.
This is why CNNs work even with limited data.
```

### Deriving the Output Size Formula

The relationship between input size, kernel size, padding, and stride isn't a rule to
memorize — it falls directly out of counting valid filter placements.

Take an input of width W, padded with P zeros on each side (padded width = W + 2P), a
kernel of width K, and a stride S. The kernel's leftmost valid position starts at index 0
of the padded input; each subsequent position shifts by S. The **last** valid position is
the largest starting index `s` such that the kernel (occupying indices `s` to `s+K-1`)
still fits inside the padded input, i.e. `s + K - 1 ≤ W + 2P - 1`, i.e. `s ≤ W + 2P - K`.
Since positions are `s = 0, S, 2S, 3S, ...`, the number of valid positions is:

```
O = floor((W + 2P - K) / S) + 1
```

**Check against the code above:** W=32, K=3, P=1, S=1 → floor((32+2-3)/1)+1 = floor(31)+1 = 32.
Matches `out.shape = (8, 32, 32, 32)` exactly — "same" padding produces an unchanged
spatial size only because P=1 with K=3, S=1 was chosen precisely to satisfy this formula
with O=W.

**A second case, no padding, stride 2** (a downsampling conv, common in ResNet's first
layer): W=32, K=3, P=0, S=2 → floor((32+0-3)/2)+1 = floor(29/2)+1 = floor(14.5)+1 = 14+1 = **15**.
Note the `floor`: this is not a rounding error to "fix" — when `(W+2P-K)` isn't a multiple
of S, the last `(W+2P-K) mod S` input pixels on the right/bottom edge are simply never
touched by any kernel placement. For W=32,K=3,S=2 that's `29 mod 2 = 1` pixel of unused
padding-side slack per row — harmless here, but the exact mechanism behind the "your
downsampled feature map is 1 pixel off from what I expected" class of bugs.

---

## Pooling — Downsampling

Pooling reduces spatial size while preserving information:

```python
# Max pooling: take maximum value in each 2×2 window
pool = nn.MaxPool2d(kernel_size=2, stride=2)
# Input (8, 32, 32, 32) → Output (8, 32, 16, 16)  — halved spatial dimensions

# Average pooling
avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)

# Global average pooling: reduce each feature map to a single number
gap = nn.AdaptiveAvgPool2d((1, 1))  # (batch, channels, 1, 1)
# → flatten to (batch, channels) for classification head
```

### Deriving Receptive Field Growth Layer by Layer

The **receptive field (RF)** of a unit is the number of input pixels that can influence it.
Derive the recurrence by asking: given a unit's RF at layer l-1 (RF_{l-1}), and a new layer
with kernel size K_l and stride S_l applied on top, how much does RF grow?

A kernel of size K_l at layer l combines K_l adjacent units from layer l-1. Each of those
K_l units already "sees" RF_{l-1} input pixels, but they're staggered — adjacent units at
layer l-1 are one *layer l-1 stride* apart in the original input, where the layer l-1
stride is the **cumulative stride** up to that point, `Ŝ_{l-1} = ∏_{i<l} S_i`. So combining
K_l adjacent units adds `(K_l - 1) · Ŝ_{l-1}` extra input pixels beyond the first unit's own
RF_{l-1}:

```
RF_l = RF_{l-1} + (K_l - 1) · Ŝ_{l-1}          where Ŝ_{l-1} = ∏_{i<l} S_i
RF_1 = K_1                                       (first layer: RF is just its kernel size)
```

**Numeric example — 7-layer stack, alternating conv and pooling:**

```
Layer                    K   S   Ŝ before layer   RF after layer
1. Conv 3×3, s=1         3   1        1            RF = 3
2. Conv 3×3, s=1         3   1        1            RF = 3 + (3-1)·1 = 5
3. MaxPool 2×2, s=2      2   2        1            RF = 5 + (2-1)·1 = 6        Ŝ becomes 2
4. Conv 3×3, s=1         3   1        2            RF = 6 + (3-1)·2 = 10
5. Conv 3×3, s=1         3   1        2            RF = 10 + (3-1)·2 = 14
6. MaxPool 2×2, s=2      2   2        2            RF = 14 + (2-1)·2 = 16      Ŝ becomes 4
7. Conv 3×3, s=1         3   1        4            RF = 16 + (3-1)·4 = 24
```

Seven layers, each with a tiny 3×3 or 2×2 footprint, and the network already "sees" a 24×24
patch — this is precisely why deep stacks of small filters (VGG's whole design philosophy)
can match the receptive field of a single large filter (e.g. one 24×24 conv) while using
far fewer parameters: `7` layers of `≤9` weights per filter versus one `24×24=576`-weight
filter.

### Edge Case — Theoretical Receptive Field vs. Effective Receptive Field

The formula above computes the **theoretical** RF — the full set of input pixels that
*could* influence a unit through some path. It says nothing about how much each of those
pixels actually matters. Continue the table above for a ResNet-50-scale network (50 conv
layers, cumulative stride reaching 32 by the last stage): the theoretical RF exceeds
**1,000+ pixels** — larger than the 224×224 input image itself, meaning in theory the last
layer's units see the *entire* image several times over.

In practice, gradient contributions from pixels far from the center decay roughly like a
Gaussian (each additional layer effectively convolves the influence pattern with another
kernel-shaped distribution, and repeated convolution of any bounded kernel converges toward
a Gaussian by a central-limit-theorem-like argument). Luo et al. (2016, "Understanding the
Effective Receptive Field") measured this directly: for deep stacks, the **effective**
receptive field — the region contributing non-negligible gradient — grows only as
`O(√depth)` rather than the theoretical `O(depth)`, and empirically covers only roughly
**20-30% of the theoretical RF's area** for networks in the ResNet depth range. Concretely:
a network whose theoretical RF is 1,000×1,000 pixels may have an effective RF closer to
300×300 — meaning a design that assumes "layer 50 has global context because the math says
RF > image size" can be wrong by a large margin, and is a common root cause when a very
deep segmentation network fails to use distant context that theoretical RF "guaranteed" it
could see. Architectures like dilated/atrous convolutions and non-local/attention blocks
exist specifically to counteract this Gaussian decay and force genuinely global mixing.

### Deriving Convolution Backpropagation, With a Full Numeric Example

Forward pass (cross-correlation, as frameworks implement "convolution"):
`Y[i,j] = Σ_{a,b} X[i+a, j+b]·K[a,b]`. To backprop, we need `∂L/∂K` and `∂L/∂X` given the
upstream gradient `dY = ∂L/∂Y`.

**Gradient w.r.t. the kernel.** Since each `K[a,b]` is reused at every output position,
apply the multivariable chain rule by summing its contribution across all positions where
it was used:
```
∂L/∂K[a,b] = Σ_{i,j} dY[i,j] · ∂Y[i,j]/∂K[a,b] = Σ_{i,j} dY[i,j] · X[i+a, j+b]
```
This is itself a cross-correlation: `dK = correlate(X, dY)`.

**Gradient w.r.t. the input.** `X[m,n]` affects `Y[i,j]` whenever `m=i+a, n=j+b` for some
valid `(a,b)` in the kernel, i.e. `∂Y[i,j]/∂X[m,n] = K[m-i, n-j]` when `m-i, n-j ∈ [0, K-1]`:
```
∂L/∂X[m,n] = Σ_{i,j} dY[i,j] · K[m-i, n-j]
```

**Hand-computed example.** X (3×3), K (2×2), no padding, stride 1 → Y is 2×2:
```
X = [[1,2,0],       K = [[1, 0],
     [0,1,3],            [0,-1]]
     [2,0,1]]
```
Forward: `Y[0,0]=1·1+2·0+0·0+1·(-1)=0`, `Y[0,1]=2·1+0·0+1·0+3·(-1)=-1`,
`Y[1,0]=0·1+1·0+2·0+0·(-1)=0`, `Y[1,1]=1·1+3·0+0·0+1·(-1)=0` → `Y=[[0,-1],[0,0]]`.

Take upstream gradient `dY = [[1,2],[3,4]]` (illustrative — this is whatever the next layer
sends back). Applying `∂L/∂K[a,b] = Σ dY[i,j]·X[i+a,j+b]`:
```
dK[0,0] = dY00·X00+dY01·X01+dY10·X10+dY11·X11 = 1·1+2·2+3·0+4·1 =  9
dK[0,1] = dY00·X01+dY01·X02+dY10·X11+dY11·X12 = 1·2+2·0+3·1+4·3 = 17
dK[1,0] = dY00·X10+dY01·X11+dY10·X20+dY11·X21 = 1·0+2·1+3·2+4·0 =  8
dK[1,1] = dY00·X11+dY01·X12+dY10·X21+dY11·X22 = 1·1+2·3+3·0+4·1 = 11
dK = [[9,17],[8,11]]
```
And applying `∂L/∂X[m,n] = Σ dY[i,j]·K[m-i,n-j]` for every input position (e.g. for
`X[1,1]`: valid `(i,j)` are `(1,1),(1,0),(0,1),(0,0)` giving
`4·K[0,0] + 3·K[0,1] + 2·K[1,0] + 1·K[1,1] = 4·1+3·0+2·0+1·(-1) = 3`; repeating for all 9
positions):
```
dX = [[ 1,  2,  0],
      [ 3,  3, -2],
      [ 0, -3, -4]]
```
Notice `dK` and `dX` are both themselves computed by a **convolution-shaped operation** —
`dK` is a correlation of the input with the output gradient, and `dX` is a "full"
correlation of the output gradient with the kernel. This is *why* conv layers are cheap to
backprop through in a framework: the backward pass reuses the same sliding-window machinery
as the forward pass, just with different operands — but it is also exactly the part that is
easiest to get subtly wrong (off-by-one in padding, wrong axis for "full" vs "valid"
correlation) when implementing a conv layer from scratch, which is why this derivation is a
recurring interview question.

---

## A Complete CNN for Image Classification

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # Feature extractor (convolutional blocks)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 32×32 → 16×16

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 16×16 → 8×8

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # → 4×4
        )

        # Classifier (fully-connected head)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# Training on CIFAR-10
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
])

train_data = datasets.CIFAR10(root='./data', train=True,  download=True, transform=transform_train)
test_data  = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True,  num_workers=4)
test_loader  = DataLoader(test_data,  batch_size=256, shuffle=False, num_workers=4)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model     = SimpleCNN(num_classes=10).to(device)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct = 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (output.argmax(1) == y).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)

def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            correct += (model(X).argmax(1) == y).sum().item()
    return correct / len(loader.dataset)

for epoch in range(50):
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)
    test_acc = evaluate(model, test_loader)
    scheduler.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch:2d}  Loss:{train_loss:.3f}  Train:{train_acc:.3f}  Test:{test_acc:.3f}")
```

---

## Transfer Learning — ImageNet Features for Free

Training a CNN from scratch requires millions of images and days of GPU time.
Transfer learning reuses features learned on ImageNet (1.2M images, 1000 classes).

```python
import torchvision.models as models

# Load a pretrained ResNet50
backbone = models.resnet50(pretrained=True)

# Option 1: FREEZE feature extractor, train only the final classifier
# Fast, works with small datasets (<1000 images per class)
for param in backbone.parameters():
    param.requires_grad = False

# Replace the final classification head for your number of classes
num_features = backbone.fc.in_features
backbone.fc  = nn.Linear(num_features, num_classes)  # only this layer is trained

optimizer = optim.Adam(backbone.fc.parameters(), lr=1e-3)

# Option 2: FINE-TUNE entire network
# Better results, needs more data, takes longer
for param in backbone.parameters():
    param.requires_grad = True

optimizer = optim.AdamW([
    {'params': backbone.layer4.parameters(), 'lr': 1e-4},  # deeper layers: smaller lr
    {'params': backbone.fc.parameters(),     'lr': 1e-3},  # head: larger lr
], weight_decay=1e-4)
```

**Rule of thumb for transfer learning:**

| Dataset size | Similarity to ImageNet | Strategy |
|---|---|---|
| Small (<2000) | Similar (photos) | Freeze backbone, train head only |
| Small (<2000) | Different (medical, satellite) | Fine-tune last 2 blocks + head |
| Medium (5K–50K) | Any | Fine-tune full network, low lr |
| Large (>100K) | Any | Train from scratch or fine-tune |

---

## Classic CNN Architectures

```
VGG16/19 (2014)     — deep, uniform 3×3 convs. Simple but huge (138M params).
                      Good baseline, often used as backbone.

ResNet50 (2015)     — introduced residual connections ("skip connections"):
                      h(x) = F(x) + x   → gradient highway → enables 50-1000+ layers
                      Still widely used, very strong baseline.

EfficientNet (2019) — compound scaling of depth, width, resolution
                      EfficientNetB0-B7: small to large. Best accuracy/compute tradeoff.

ViT (2020)          — Vision Transformer: treats image as sequence of patches
                      No convolutions at all — pure attention. Better than CNNs at scale.

ConvNeXt (2022)     — CNN redesigned with ViT design choices. Matches ViT.
                      Best pure-CNN architecture currently.
```

---

## Summary

- Convolutions share weights → efficient, translation-invariant pattern detection
- Pooling: downsamples feature maps, reduces computation
- CNN = stacked conv+BN+ReLU blocks + global pooling + linear classifier
- Always use BatchNorm2d after Conv2d in modern CNNs
- Transfer learning: start from ImageNet pretrained weights for custom tasks
- For new image problems: always try ResNet50 or EfficientNetB0 first
- Output size follows `O = floor((W+2P-K)/S)+1` directly from counting valid kernel
  placements — the `floor` means non-divisible configurations silently drop edge pixels
- Receptive field grows as `RF_l = RF_{l-1} + (K_l-1)·Ŝ_{l-1}`, compounding with cumulative
  stride — but the *effective* RF (non-negligible gradient contribution) grows only as
  `O(√depth)`, often only 20-30% of the theoretical RF's area
- Conv backprop (`dK`, `dX`) is itself expressible as correlation/convolution operations —
  the same sliding-window machinery running in reverse

---

## Check Your Understanding — Q&A

### Q1. A 64-filter conv layer with 3×3 kernels is applied to a 3-channel image. How many trainable parameters does this layer have?

**Answer:** Each filter: 3×3×3 weights + 1 bias = 28 parameters. 64 filters: 64 × 28 = **1,792 parameters**.
Notice how few this is — a fully-connected layer connecting the same input to 64 outputs would need
3×H×W × 64 parameters, which for a 32×32 image = 196,608 parameters. The convolution uses ~100×
fewer parameters by sharing weights across all spatial positions.

---

### Q2. Why do we use padding=1 for a 3×3 convolution if we want to maintain the same spatial dimensions?

**Answer:** Without padding, a 3×3 kernel on a 32×32 image outputs a 30×30 feature map (loses
1 pixel on each side). With padding=1, the image is zero-padded to 34×34, and the 3×3 kernel
outputs 32×32 — same spatial size. This is "same padding." Deep networks that repeatedly halve
spatial size lose information too fast without it. Padding also means edge pixels get proper attention.

---

### Q3. Why does transfer learning work even when the target domain is very different from ImageNet?

**Answer:** Low-level features (edges, curves, colors, textures) are universal — they appear in
any photographic image. ImageNet-pretrained models learn these in early layers. Only later layers
learn ImageNet-specific features (dog ears, car wheels). By using the pretrained early layers
as a general feature extractor, you get powerful low-level representations for free, even if
your dataset is nothing like ImageNet. You only need to retrain later layers to specialize.

---

### Q4. What is a residual connection and why does it help train very deep networks?

**Answer:** A residual connection adds the input directly to the output of a block:
output = block(x) + x (a "skip connection"). Gradient flows through both paths during
backprop. The direct path provides an unobstructed gradient highway to early layers —
no matter how many non-linear operations are between output and early layers, there's
always a direct path. This solved the vanishing gradient problem for very deep networks
(100+ layers), which previously degraded in performance as depth increased.

---

## Failure Modes & Production War Stories

- **Off-by-one feature map size from mismatched stride/padding assumptions.** A team ported
  a detection model's backbone from TensorFlow (`padding='same'`, which pads asymmetrically
  when needed) to PyTorch (`padding=1`, always symmetric). For a stride-2, kernel-3 layer on
  a 65×65 input, TF's `same` padding produces a 33×33 output while PyTorch's symmetric
  `padding=1` produces `floor((65+2-3)/2)+1 = floor(64/2)+1 = 33` — matching here, but at
  **64×64** input the two diverge: TF gives 32×32, PyTorch's formula gives
  `floor((64+2-3)/2)+1 = floor(63/2)+1 = 31+1 = 32` — actually matching too, but at odd
  input sizes upstream (69×69) TF's asymmetric right/bottom-only padding gives 35×35 while
  symmetric padding gives 34×34, breaking a skip-connection `add()` that assumed identical
  shapes. Diagnosed via a shape-mismatch `RuntimeError` at the first residual add. Fix:
  either force even input dimensions throughout, or explicitly compute both frameworks'
  padding with the formula above and insert an explicit `F.pad` to match.

- **Global average pooling masking a dead-filter problem.** A CNN's validation accuracy
  plateaued at 71% (expected ~85% for the dataset). Inspecting `AdaptiveAvgPool2d` outputs
  showed 38 of 128 channels (30%) in the last conv block had output ≈ 0 for every image in
  a 500-image sample — dead ReLU units whose pre-activations had drifted permanently
  negative. Global average pooling silently averages these zeros in with the live channels,
  so the classifier head never got a strong signal that a third of its input capacity was
  inert. Diagnosed by histogramming per-channel activation means across a validation batch.
  Fix: lower the learning rate on that block (dead ReLUs are usually caused by a large
  negative pre-activation bias that a high learning rate pushed past the point of no
  return) and switch to LeakyReLU (slope 0.01) so a negative pre-activation still carries a
  small gradient back.

- **Receptive field smaller than object size causing systematic misses.** A defect-detection
  model missed large scratches (spanning ~180 px in a 512×512 image) while correctly
  catching small ones (~20 px). The backbone (5 conv+pool stages, each stride 2, 3×3 kernels)
  had a theoretical RF of only `~90 px` by the final feature map (compute via the recurrence
  above: RF grows roughly `3 + 2·2 + 2·4 + 2·8 + 2·16 ≈ 63-90` depending on exact kernel
  placement) — smaller than the defects it needed to see whole. No single unit's receptive
  field covered the entire scratch, so the network could only ever respond to fragments.
  Diagnosed by computing the theoretical RF formula for the exact architecture and comparing
  against the defect size distribution in the labeled data. Fix: added two more stride-2
  stages (RF roughly doubles per stage once cumulative stride is large), which pushed RF
  past 300 px and closed most of the gap.

- **BatchNorm2d statistics corrupted by a resolution change between train and deployment.**
  A model trained at 224×224 was deployed to run on 512×512 images "for better detail,"
  without retraining. Accuracy dropped from 89% to 64%. Root cause: BatchNorm's running
  statistics were computed over the *activation distribution* at 224×224; at 512×512 the
  conv layers still slide correctly (convolutions are resolution-agnostic), but pooling
  ratios and the receptive-field-to-object-size ratio change, shifting the activation
  distribution enough that the frozen running mean/variance no longer matched. Diagnosed by
  comparing per-layer activation histograms at both resolutions — mean activations at the
  final block had shifted by >2 standard deviations relative to the frozen BatchNorm
  statistics. Fix: fine-tune (or at minimum recompute BatchNorm running stats by running a
  few hundred forward passes in train mode) at the deployment resolution before shipping.

- **Transfer learning with a frozen backbone underfitting on a domain-shifted dataset.** A
  medical-imaging classifier froze an ImageNet-pretrained ResNet50 backbone (per the "small
  dataset → freeze" rule of thumb) and trained only the head on 800 X-ray images, reaching
  just 68% accuracy versus a 92% published benchmark. Root cause: ImageNet's early-layer
  filters (edge/color/texture detectors tuned for natural RGB photos) don't transfer well to
  single-channel grayscale X-rays with very different intensity statistics — the "low-level
  features are universal" assumption (Q3 in this lesson) breaks down when the input
  modality itself differs, not just the object categories. Diagnosed by visualizing first-
  layer filter activations on X-ray inputs — many filters that fire strongly on natural
  images produced near-flat responses. Fix: unfroze and fine-tuned the last two residual
  blocks (not just the head) at a low learning rate (1e-5), which raised accuracy to 88%.

---

## Interview-Level Drills

### D1. Derive the formula for a conv layer's output spatial size, and compute the output size for a 224×224 input with a 7×7 kernel, stride 2, padding 3 (ResNet's stem layer).

**Answer:** The kernel's last valid starting position on a padded input of size `W+2P` must
satisfy `s + K - 1 ≤ W+2P-1`, i.e. `s ≤ W+2P-K`; since positions step by S, the count is
`O = floor((W+2P-K)/S) + 1`. Plugging in W=224, K=7, P=3, S=2:
`floor((224+6-7)/2)+1 = floor(223/2)+1 = floor(111.5)+1 = 111+1 = 112`. So ResNet's 7×7
stem conv turns a 224×224 image into 112×112 feature maps — a stride-2 halving, exactly as
intended by the architecture's design.

### D2. Derive why receptive field grows additively with `(K_l - 1)·Ŝ_{l-1}` rather than multiplicatively with kernel size.

**Answer:** A layer-l unit is a function of K_l adjacent layer-(l-1) units. Each of those
already has receptive field RF_{l-1}, but adjacent layer-(l-1) units are offset from each
other by one *cumulative input stride* Ŝ_{l-1} (the product of all strides so far), not by
one input pixel. Combining K_l such units, staggered by Ŝ_{l-1} each, extends the receptive
field by `(K_l - 1)` extra "stride steps" beyond the first unit's own RF_{l-1} — hence
additive in `(K_l-1)·Ŝ_{l-1}`, not multiplicative in K_l. The multiplicative-looking growth
people associate with deep CNNs actually comes from Ŝ_{l-1} itself, which *is*
multiplicative (product of strides) — so RF growth is additive per layer but the additive
term itself grows geometrically as pooling/stride layers accumulate.

### D3. Why can a 50-layer network's theoretical receptive field exceed the image size while the network still fails to use distant context effectively?

**Answer:** Theoretical RF counts every input pixel with *any* path of nonzero-weight
influence to a unit — it says nothing about magnitude. Because each layer's contribution
pattern resembles convolving with another bounded kernel, and repeated convolution of
bounded kernels converges toward a Gaussian, the actual gradient/influence contributed by a
pixel decays roughly like a Gaussian centered on the unit, dropping off well before the
theoretical boundary is reached. Empirically (Luo et al. 2016) the effective RF (region
contributing non-negligible signal) grows as `O(√depth)` while theoretical RF grows
`O(depth)`, and effective RF area is commonly only 20-30% of theoretical RF area for
networks in the ResNet depth range — so "RF > image size" is a necessary but not sufficient
condition for the network to actually use full-image context.

### D4. Derive `∂L/∂K` for a convolution layer, and explain in one sentence why it takes the same functional form as the forward pass.

**Answer:** `Y[i,j] = Σ_{a,b} X[i+a,j+b]K[a,b]`, so `∂Y[i,j]/∂K[a,b] = X[i+a,j+b]`, and by
the chain rule summing over every output position that used `K[a,b]`:
`∂L/∂K[a,b] = Σ_{i,j} dY[i,j]·X[i+a,j+b]`. This has the same form as a correlation because
each weight is reused (tied) across every spatial position — the gradient of a tied weight
is always the sum of its per-use local gradients, and here "per-use local gradient" is
literally the input patch it multiplied, which is exactly what a correlation computes.

### D5. Your team wants to run inference at 4× the training resolution "for more detail." What's the first thing you check before shipping?

**Answer:** Whether any layer's behavior depends on absolute resolution rather than being
resolution-agnostic. Convolution and pooling with fixed kernel sizes are resolution-agnostic
in the sense that they still run, but the *receptive-field-to-object-size ratio* changes
(the same 3×3 kernel now covers a proportionally smaller fraction of a 4×-larger image),
and BatchNorm's frozen running statistics reflect the activation distribution at the
original training resolution — both can silently degrade accuracy without throwing an
error. The first check: run a forward pass in train mode at the new resolution on a
validation batch and compare per-layer activation histograms (especially at the last block)
against the training-resolution histograms; a shift of more than ~1-2 standard deviations
in mean activation at any BatchNorm layer is a strong signal that a resolution change needs
at least a BatchNorm-statistics recalibration, if not fine-tuning.

### D6. A frozen-backbone transfer-learning model underperforms its published benchmark by 20+ points on a new domain. What do you check before concluding "transfer learning doesn't work here"?

**Answer:** First check whether the input modality itself (not just the object categories)
differs from ImageNet's natural RGB photos — grayscale medical/satellite/sensor data often
has very different low-level statistics (intensity distributions, texture scale, channel
count) that ImageNet's early filters were never tuned for, which breaks the "low-level
features are universal" assumption the freeze-backbone strategy depends on. Concretely:
visualize first-layer filter activations on a handful of target-domain images — if most
filters produce near-flat, low-variance responses (compare their activation std to their
response on natural images), the frozen features simply aren't engaging with this input
distribution. The fix is almost always to unfreeze and fine-tune at least the last one or
two blocks (not just the classifier head) at a low learning rate, rather than declaring
transfer learning a dead end.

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
