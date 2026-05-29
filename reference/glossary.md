# AI & ML Glossary — Every Term Defined Precisely

---

## A

**Activation Function** — A non-linear function applied after a linear layer to give neural networks the ability to learn non-linear patterns. Examples: ReLU, sigmoid, GELU.

**Attention Mechanism** — Operation that computes a weighted sum of values, where weights are determined by the similarity between a query and a set of keys. Core of Transformers.

**AUC-ROC** — Area Under the ROC Curve. Measures classification model quality independent of decision threshold. 0.5 = random, 1.0 = perfect.

**Autoregressive** — Generating output one token/step at a time, where each step depends on all previous steps. How GPT-style models generate text.

## B

**Backpropagation** — Algorithm that computes gradients of the loss w.r.t. all model parameters by applying the chain rule backward through the computational graph.

**Batch Normalization** — Normalizes activations in each layer across a mini-batch. Speeds training, provides implicit regularization.

**Bias (statistical)** — Systematic error of a model. High bias = underfitting = model too simple.

**Bias term (in models)** — The intercept parameter b in w·x + b. Allows the model to shift predictions away from zero.

**Boosting** — Ensemble method that builds models sequentially, where each new model corrects errors of the previous ones.

## C

**Chain Rule** — Calculus rule for differentiating composed functions: d/dx f(g(x)) = f'(g(x)) × g'(x). Foundation of backpropagation.

**Clustering** — Unsupervised task of grouping similar data points together without predefined labels.

**Confusion Matrix** — 2×2 matrix showing TP, TN, FP, FN for a binary classifier.

**Context Window** — Maximum number of tokens a language model can process in one call.

**Cross-Entropy Loss** — Standard loss for classification. Derived from maximum likelihood under categorical distribution. Penalizes confident wrong predictions heavily.

**Cross-Validation** — Technique to estimate model performance by training/testing on multiple data splits. Reduces dependence on any single split.

## D

**Data Augmentation** — Creating new training examples by transforming existing ones (flipping, rotating images, back-translation for text). Reduces overfitting.

**Data Drift** — When the distribution of input features P(X) shifts from training to production.

**Deep Learning** — Machine learning using neural networks with many layers. Excels at unstructured data (images, text, audio).

**Dropout** — Regularization technique that randomly zeroes out neurons during training. Creates ensemble effect, reduces co-adaptation.

## E

**Embedding** — Dense vector representation of a discrete object (word, sentence, user, item) where geometric distance corresponds to semantic similarity.

**Ensemble** — Combining predictions from multiple models to produce better results than any single model.

**Epoch** — One full pass through the entire training dataset.

**Exploding Gradient** — When gradients grow exponentially during backprop, causing NaN loss. Fixed with gradient clipping.

## F

**Feature** — An input variable used by the model to make predictions. Also called predictor or independent variable.

**Feature Engineering** — Transforming raw data into features that better capture relevant patterns for the model.

**Feature Importance** — How much each feature contributes to the model's predictions.

**Fine-tuning** — Adapting a pretrained model to a specific task by continuing training on labeled examples.

**Forward Pass** — Computing model predictions by passing inputs through layers sequentially.

## G

**Gradient** — Vector of partial derivatives. Points in the direction of steepest increase.

**Gradient Descent** — Optimization algorithm that updates parameters in the negative gradient direction to minimize loss: w ← w - lr × ∇L.

**Ground Truth** — The actual, correct label for a data point. Used to evaluate predictions.

## H

**Hallucination** — LLM generating confident but factually incorrect information not grounded in its training data or provided context.

**Hyperparameter** — A setting chosen before training that controls the training process. Not learned from data. Examples: learning rate, max_depth.

**HNSW** — Hierarchical Navigable Small World. An approximate nearest neighbor algorithm used in vector databases for fast similarity search.

## I

**Imputation** — Replacing missing values with estimated values (mean, median, or predicted values).

**Inference** — Using a trained model to make predictions on new data.

**Instruction Tuning** — Fine-tuning a language model on (instruction, good response) pairs to teach it to follow instructions.

## K

**K-Means** — Clustering algorithm that partitions data into K clusters by minimizing within-cluster variance.

**KL Divergence** — Measure of how different two probability distributions are. Used in RLHF to prevent reward hacking.

## L

**Label** — The target variable being predicted. Also called target or dependent variable.

**Latent Space** — The high-dimensional space where embeddings live.

**Layer Normalization** — Like BatchNorm but normalizes over the feature dimension instead of batch. Standard in Transformers.

**Learning Rate** — Hyperparameter controlling how much to adjust weights in each gradient step. Most important hyperparameter to tune.

**LoRA** — Low-Rank Adaptation. Fine-tuning technique that adds small trainable rank-decomposition matrices instead of updating all weights. Enables fine-tuning large models efficiently.

**Loss Function** — Mathematical measure of how wrong model predictions are. Training minimizes this.

## M

**Maximum Likelihood Estimation (MLE)** — Finding parameters that maximize the probability of observing the training data. MSE and cross-entropy are derived from MLE.

**Mini-batch** — A small subset of training data used to estimate the gradient. Standard for neural network training.

**Model** — A function with learned parameters that maps inputs to predictions.

**Momentum** — Optimization technique that accumulates gradient history to smooth updates and accelerate convergence.

**Multi-head Attention** — Running multiple attention operations in parallel, each potentially capturing different relationship types.

## N

**Neural Network** — A model inspired by biological neurons, consisting of layers of linear transformations followed by non-linear activations.

**Normalization** — Scaling features to a standard range (StandardScaler: mean=0, std=1; MinMaxScaler: [0,1]).

## O

**Overfitting** — Model memorizes training data, fails to generalize. High training performance, low test performance.

**Optimizer** — Algorithm that updates model parameters based on gradients. Examples: Adam, SGD, AdamW.

## P

**Parameter** — A number inside the model that is adjusted during training. Also called weight.

**PCA** — Principal Component Analysis. Linear dimensionality reduction that finds directions of maximum variance.

**Perplexity** — Exponential of average cross-entropy loss. Lower perplexity = better language model.

**Positional Encoding** — Information added to token embeddings to give the Transformer position awareness.

**Pre-training** — Training a model on a large general corpus before fine-tuning on specific tasks.

**Precision** — Of all predicted positives, what fraction were actually positive. Precision = TP/(TP+FP).

**Prompt Engineering** — Crafting inputs to LLMs to elicit desired outputs. Includes few-shot examples, CoT, formatting.

## Q

**Quantization** — Reducing model weight precision (e.g., FP32 → INT8) to reduce memory and increase speed.

## R

**RAG** — Retrieval Augmented Generation. Grounding LLM responses in retrieved documents to reduce hallucination.

**Recall** — Of all actual positives, what fraction did the model find. Recall = TP/(TP+FN).

**Regularization** — Techniques that reduce overfitting: L1, L2, dropout, early stopping.

**Residual Connection** — Skip connection that adds the input directly to the output of a block. Enables very deep networks.

**RLHF** — Reinforcement Learning from Human Feedback. Training LLMs to be helpful/harmless using human preference data.

**ReLU** — Rectified Linear Unit. Activation function: max(0, x). Default for hidden layers in neural networks.

## S

**Scaling Law** — Empirical relationship between model size, training data, and performance.

**Self-attention** — Attention where Q, K, V all come from the same sequence. Each position attends to all others.

**Semantic Search** — Finding documents by meaning similarity rather than exact keyword match.

**Sigmoid** — Activation function mapping any value to (0,1): 1/(1+e^-x). Used for binary output.

**Softmax** — Activation function mapping a vector to a probability distribution. Used for multi-class output.

**Standard Deviation** — Square root of variance. Measures spread of data.

## T

**Temperature** — Parameter controlling LLM output randomness. Low (0.0) = deterministic; high (2.0) = very random.

**Tensor** — N-dimensional array. Scalars, vectors, matrices are special cases.

**Tokenization** — Converting text to integer IDs using a vocabulary. BPE is the standard for LLMs.

**Transfer Learning** — Using weights learned on one task to initialize a model for a different (related) task.

**Transformer** — Architecture using multi-head attention + feed-forward layers with residual connections. Foundation of all modern LLMs.

## U

**Underfitting** — Model too simple to capture the data's patterns. High bias, poor training AND test performance.

**Unsupervised Learning** — Learning from unlabeled data. Finding structure, clusters, or compressed representations.

## V

**Validation Set** — Data used during development to tune hyperparameters. Separate from the test set.

**Vanishing Gradient** — Gradients approaching zero in early layers due to chain rule multiplication of small values. Solved by ReLU, residual connections, BatchNorm.

**Variance (statistical)** — How much model performance varies across different training sets. High variance = overfitting.

**Vector Database** — Database optimized for storing and querying high-dimensional vectors using approximate nearest neighbor search.

## W

**Weight Decay** — L2 regularization on model weights. Implemented as parameter in AdamW.

**Word2Vec** — Word embedding model trained to predict surrounding words. Produces static (context-independent) embeddings.

## Z

**Zero-shot Learning** — Model performing a task without any examples, relying solely on pre-trained knowledge.
