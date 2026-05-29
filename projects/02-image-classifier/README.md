# Project 02 — Image Classifier

## What You Build
A CNN-based image classifier using transfer learning from ResNet50.
Fine-tuned on a custom dataset. Deployable as a FastAPI service.

## Skills Applied
Lessons 15 (regularization), 16 (CNNs), 30 (MLflow), 31 (serving)

## The Task
Classify images into categories using transfer learning.
Example: 10-class food classification or dog breed classification.

## What You Build Step by Step

### Step 1: Dataset Preparation
- Download a small image dataset (e.g., Food-101 subset or Oxford Pets)
- Organize into train/val/test splits
- Build PyTorch DataLoader with augmentation

### Step 2: Transfer Learning
- Load ResNet50 with pretrained ImageNet weights
- Freeze backbone → train only the final classifier head
- Then unfreeze → fine-tune the full network

### Step 3: Training
- AdamW optimizer with cosine scheduler
- Mixed precision (FP16) for faster training
- Track metrics in MLflow: loss, accuracy per class

### Step 4: Evaluation
- Per-class accuracy
- Confusion matrix
- Grad-CAM visualization: what pixels does the model look at?

### Step 5: Deploy as FastAPI Service
- Wrap model in FastAPI app
- /predict endpoint accepts image upload
- Return class probabilities
- Dockerize

## Expected Results
- Fine-tuned ResNet50 on 10-class food: ~85% accuracy
- With augmentation: ~88% accuracy

## Setup

```bash
pip install torch torchvision fastapi uvicorn pillow mlflow
```

## Files to Create
- `dataset.py` — DataLoader with augmentation
- `model.py` — ResNet50 with custom head
- `train.py` — training loop with MLflow
- `evaluate.py` — evaluation + visualizations
- `app.py` — FastAPI serving
- `Dockerfile`
