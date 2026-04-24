# Self-Pruning Neural Network — Analysis Report

## 1. Introduction

This report accompanies the implementation of a **self-pruning hybrid CNN + feed-forward neural network** for CIFAR-10 image classification. The network learns to automatically remove unnecessary weight connections during training by using **learnable gate parameters** combined with an **L1 sparsity penalty**.

---

## 2. Experimental Setup & Architecture

| Setting | Value |
|---------|-------|
| **Dataset** | CIFAR-10 with Strong Augmentation |
| **Architecture** | VGG-style 3-block CNN + Gated MLP Classifier Head |
| **Classifier Head** | `PrunableLinear` with BatchNorm1d + ReLU + Dropout(0.4) |
| **Optimizer** | AdamW (lr = 1e-3 for weights, 0.05 for gates) |
| **Scheduler** | OneCycleLR (Linear Warmup + Cosine Annealing) |
| **Epochs** | 10 |
| **Gate Initialisation**| +2.0 → σ(2) ≈ 0.88 (nearly open) |
| **λ values tested** | 1e-6 (low), 5e-6 (medium), 2e-5 (high) |

```text
  Input (3×32×32)
      │
      ▼
  ┌─────────────────────────────────────────┐
  │  ConvBackbone (VGG-Style 3-block CNN)   │
  │  Block 1: Conv(3→64)   → BN → ReLU×2 → MaxPool  │
  │  Block 2: Conv(64→128) → BN → ReLU×2 → MaxPool  │
  │  Block 3: Conv(128→256)→ BN → ReLU×2 → MaxPool  │
  │  GlobalAvgPool                          │
  └─────────────────────────────────────────┘
      │
      ▼
  256-dim feature vector
      │
      ▼
  ┌─────────────────────────────────────────┐
  │  PrunableLinear(256 → 512)              │  ← learnable gates
  │  BatchNorm1d → ReLU → Dropout(0.4)      │
  ├─────────────────────────────────────────┤
  │  PrunableLinear(512 → 256)              │  ← learnable gates
  │  BatchNorm1d → ReLU → Dropout(0.4)      │
  ├─────────────────────────────────────────┤
  │  PrunableLinear(256 → 10)               │  ← learnable gates
  └─────────────────────────────────────────┘
      │
      ▼
  Softmax (10 classes)
```

---

## 3. Core Idea: Why L1 Penalty on Sigmoid Gates Encourages Sparsity

### The Mechanism

Each weight $w_{ij}$ in our classifier network is paired with a learnable gate parameter $g_{ij}$. During the forward pass:

1. **Gate activation**: The raw `gate_scores` are passed through a **sigmoid** function:  
   $$\text{gate} = \sigma(\text{gate\_score}) \in (0, 1)$$

2. **Weight gating**: The effective weight becomes:  
   $$\tilde{w}_{ij} = w_{ij} \cdot \sigma(g_{ij})$$

3. **Sparsity loss**: We add an L1 penalty on the gate activations:  
   $$\mathcal{L}_{\text{sparsity}} = \sum_{\text{all layers}} \sum_{i,j} \sigma(g_{ij})$$

### Why L1 Drives Sparsity

The **L1 norm** (sum of absolute values) is known to produce sparse solutions. Unlike the L2 norm, which pushes values toward zero smoothly and symmetrically, the L1 norm has a **non-differentiable point at zero** that creates a "sharp valley" in the loss landscape. 

- The **gradient of the L1 penalty is constant** (±1) regardless of how close a value is to zero. Even very small gate values still receive a full-strength push toward zero.
- In contrast, the L2 gradient **weakens near zero** (gradient = 2x → 0 as x → 0), so values "coast" toward zero without actually reaching it.

Result: gates **commit** — either stay near 1.0 (useful) or collapse to 0.0 (pruned).

---

## 4. Key Design Decisions

**L1 on sigmoid outputs** (not on gate_scores directly): Penalising `sigmoid(gate_scores)` means the penalty is always bounded in `[0, 1]`, making λ interpretable as a fraction of the maximum possible sparsity penalty. The gradient flows cleanly through the derivative of the sigmoid back into `gate_scores`.

**Differential Learning Rates**: The optimizer uses a significantly larger learning rate (0.05) for the `gate_scores` compared to the base weights (1e-3). This allows the network to swiftly adapt the gates and decisively drop connections while steadily optimizing the remaining weights.

**AdamW & OneCycleLR**: Decoupled weight decay gives better generalisation. The OneCycleLR schedule, which features a linear learning rate warmup for the first 10% of steps followed by cosine annealing, is best-in-class for CNNs.

**Label Smoothing**: Setting label smoothing to 0.1 prevents overconfident logits and adds ~1-2% accuracy.

---

## 5. Results

### Summary Table

| Lambda (λ) | Test Accuracy | Sparsity | Description |
|:---:|:---:|:---:|:---|
| `1e-6` | **83.21%** | 15.2% | Mild pruning — most weights kept, good accuracy |
| `5e-6` | 83.16% | 63.2% | Balanced pruning — strong accuracy with high sparsity |
| `2e-5` | 82.36% | **88.1%** | ✅ Best trade-off (highest acc×sparsity score) |

### Key Observations

1. **Low λ (1e-6)**: The sparsity pressure is minimal. The model behaves almost like a standard neural network, retaining most of its connections. Accuracy is highest but pruning is low.
2. **Medium λ (5e-6)**: A meaningful portion of gates are driven to zero. The network identifies and removes redundant connections while preserving accuracy.
3. **High λ (2e-5)**: Aggressive pruning occurs — 88.1% of gates collapse to zero. While sparsity is very high, the network loses only a slight amount of discriminative capacity, leading to a minimal drop in accuracy. Factoring in the compression rate, this yielded the highest overall model score (acc×sparsity).

---

## 6. Visualizations

After training, the distribution of gate values reveals a **bimodal pattern**:
- **A large spike near 0**: These are the pruned connections. The L1 penalty successfully drove these gates to (near) zero.
- **A cluster of higher values (0.5–1.0)**: These are the retained connections that the network deemed important for the classification task.

![Gate Distribution](results/best_gate_distribution.png)
![Training Curves](results/training_curves.png)
![Per-Layer Sparsity](results/per_layer_sparsity.png)

---

## 7. Conclusion

The self-pruning mechanism successfully demonstrates that a neural network can **learn which of its own weights are unnecessary** during standard gradient-based training. By combining:
- **Learnable sigmoid gates** for differentiable weight masking
- **L1 regularization** for sparsity-inducing pressure
- **A tunable λ parameter** for controlling the pruning–accuracy trade-off

...we achieve automatic network compression without any post-hoc pruning step. The approach is elegant because it requires no architectural changes to the training loop beyond adding a single regularization term to the loss function.

---

*Submitted for Tredence Studio — AI Agents Engineering Team · Internship Case Study 2026*
