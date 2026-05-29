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
