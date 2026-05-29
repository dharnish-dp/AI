# AI & ML Engineering — Daily Cheat Sheet

---

## scikit-learn Essentials

```python
# Train/Test Split
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train ONLY
X_test_scaled  = scaler.transform(X_test)

# Pipeline (prevents leakage)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
pipe = Pipeline([('scaler', StandardScaler()), ('model', RandomForestClassifier())])
pipe.fit(X_train, y_train)

# Models
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC, SVR

# Metrics
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
rmse = mean_squared_error(y_test, y_pred, squared=False)
auc  = roc_auc_score(y_test, y_proba)

# Cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=skf, scoring='roc_auc')
print(f"{scores.mean():.4f} ± {scores.std():.4f}")
```

---

## XGBoost / LightGBM

```python
import xgboost as xgb
import lightgbm as lgb

# XGBoost
model = xgb.XGBClassifier(
    n_estimators=1000, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, n_jobs=-1
)
model.fit(X_train, y_train,
          eval_set=[(X_val, y_val)],
          early_stopping_rounds=50, verbose=False)

# LightGBM
model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, n_jobs=-1)
model.fit(X_train, y_train,
          eval_set=[(X_val, y_val)],
          callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
```

---

## PyTorch Training Loop

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model  = YourModel().to(device)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
criterion = nn.CrossEntropyLoss()
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

for epoch in range(num_epochs):
    # TRAIN
    model.train()
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    scheduler.step()

    # EVAL
    model.eval()
    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(device), y.to(device)
            output = model(X)
            # ... compute metrics
```

---

## HuggingFace

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model     = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

def tokenize(examples):
    return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=256)

training_args = TrainingArguments(
    output_dir="./output", num_train_epochs=3,
    per_device_train_batch_size=16, learning_rate=2e-5,
    warmup_ratio=0.1, weight_decay=0.01,
    evaluation_strategy="epoch", load_best_model_at_end=True,
)
trainer = Trainer(model=model, args=training_args,
                  train_dataset=tokenized['train'], eval_dataset=tokenized['test'])
trainer.train()
```

---

## Anthropic Claude API

```python
from anthropic import Anthropic
client = Anthropic()

# Basic call
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    system="You are a helpful assistant.",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.content[0].text)
print(f"Tokens: {response.usage.input_tokens} in, {response.usage.output_tokens} out")

# Streaming
with client.messages.stream(model="claude-sonnet-4-6", max_tokens=1024,
                             messages=[{"role": "user", "content": "..."}]) as s:
    for text in s.text_stream:
        print(text, end="", flush=True)

# With caching
response = client.messages.create(
    model="claude-sonnet-4-6", max_tokens=1024,
    system=[{"type": "text", "text": "Large system prompt...",
             "cache_control": {"type": "ephemeral"}}],
    messages=[{"role": "user", "content": "Question"}]
)
```

---

## Sentence Embeddings + Semantic Search

```python
from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-MiniLM-L6-v2')

docs  = ["doc1 text", "doc2 text", "doc3 text"]
query = "search query"

doc_embeddings   = model.encode(docs, convert_to_tensor=True)
query_embedding  = model.encode(query, convert_to_tensor=True)

scores = util.cos_sim(query_embedding, doc_embeddings)[0]
top_k  = scores.topk(3)
for score, idx in zip(top_k.values, top_k.indices):
    print(f"[{score:.3f}] {docs[idx]}")
```

---

## ChromaDB (Vector Store)

```python
import chromadb
client     = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})

# Add
collection.add(ids=["id1"], embeddings=[[0.1, 0.2, ...]], documents=["text"],
               metadatas=[{"source": "file.txt"}])

# Query
results = collection.query(query_embeddings=[[...]], n_results=5,
                            where={"source": "file.txt"})
```

---

## MLflow

```python
import mlflow

mlflow.set_experiment("my-experiment")
with mlflow.start_run():
    mlflow.log_params({"lr": 0.01, "depth": 5})
    mlflow.log_metrics({"auc": 0.923, "f1": 0.88})
    mlflow.log_artifact("confusion_matrix.png")
    mlflow.sklearn.log_model(model, "model",
                              registered_model_name="my-model")

# Load
model = mlflow.pyfunc.load_model("models:/my-model/Production")
```

---

## Key Formulas

```
MSE         = (1/n) Σ (yᵢ - ŷᵢ)²
RMSE        = √MSE
MAE         = (1/n) Σ |yᵢ - ŷᵢ|
R²          = 1 - SS_res/SS_tot

Accuracy    = (TP + TN) / (TP + TN + FP + FN)
Precision   = TP / (TP + FP)
Recall      = TP / (TP + FN)
F1          = 2 × (P × R) / (P + R)

BCE Loss    = -(y log(p) + (1-y) log(1-p))
CCE Loss    = -Σ yᵢ log(pᵢ)

GD Update   = w ← w - lr × ∇L(w)
Adam Update = w ← w - lr × m̂ / (√v̂ + ε)

Cosine Sim  = (a · b) / (|a| × |b|)
L2 Norm     = √(Σ xᵢ²)
```

---

## Common Hyperparameter Defaults

```
Random Forest:     n_estimators=100, max_features='sqrt'
XGBoost:           n_estimators=300, max_depth=6, lr=0.1, subsample=0.8
LightGBM:          n_estimators=500, num_leaves=63, lr=0.05
Neural Net (Adam): lr=1e-3, weight_decay=1e-2, batch=64
BERT fine-tune:    lr=2e-5, epochs=3, batch=16, warmup=0.1
LoRA:              r=16, alpha=32, target=["q_proj","v_proj"]
Dropout:           0.5 (FC layers), 0.1 (transformers)
```
