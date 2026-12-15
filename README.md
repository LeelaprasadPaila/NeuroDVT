# NeuroDVT — Bio-Inspired Dendritic Vision Transformer

[![Python](https://img.shields.io/badge/Python-3.10%2B-1e3a8a.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-0f766e.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-0f766e.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%20%2B%20Vite-1e3a8a.svg)](https://react.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

> **Bio-Inspired Dendritic Learning-Incorporated Vision Transformer (DVT) for Efficient Image Recognition** — combining a Locality Self-Attention (LSA) Vision Transformer backbone with a biologically inspired Synapse-Dendrite-Soma classifier, a hardened FastAPI inference service, and a research-grade React analytics dashboard.

---

## Table of Contents
1. [Problem Statement & Proposed Solution](#1-problem-statement--proposed-solution)
2. [Architecture & Mathematical Formulation](#2-architecture--mathematical-formulation)
3. [Application Screenshots](#3-application-screenshots)
4. [Datasets & Experimental Methodology](#4-datasets--experimental-methodology)
5. [Results & Ablation Summary](#5-results--ablation-summary)
6. [Repository Structure](#6-repository-structure)
7. [Installation & Local Setup](#7-installation--local-setup)
8. [Training, Evaluation & Ablation CLI](#8-training-evaluation--ablation-cli)
9. [REST API Reference](#9-rest-api-reference)
10. [Deployment (GitHub Pages & Render)](#10-deployment-github-pages--render)
11. [Future Enhancements & Contributing](#11-future-enhancements--contributing)
12. [References & License](#12-references--license)

---
Live Demo: https://leelaprasadpaila.github.io/NeuroDVT/

GitHub Repository: https://github.com/LeelaprasadPaila/NeuroDVT
---

## 1. Problem Statement & Proposed Solution

### Problem Statement
Standard Vision Transformers (ViTs) model global spatial relationships effectively via multi-head self-attention, but exhibit two practical limitations on small-to-medium image recognition benchmarks (such as CIFAR-10, CIFAR-100, and SVHN):
1. **Attention Smoothing on Small Datasets:** Standard dot-product self-attention often assigns disproportionate attention weight to a token's own representation, weakening local inductive bias.
2. **Parameter-Heavy MLP Classification Heads:** Dense multi-layer perceptron (MLP) heads introduce redundant parameters without structured biological sparsity or per-branch interpretability.

### Proposed Solution
**NeuroDVT** integrates two architectural mechanisms into an end-to-end deployable deep learning system:
- **Locality Self-Attention (LSA):** Masks out self-token diagonal scores ($m = J_n - \infty I_n$) and applies a learnable temperature scaling parameter to sharpen local patch attention.
- **Dendritic Neural Classifier:** Replaces the dense MLP classifier with a three-stage **Synapse → Branch Normalization $\eta(x)$ → Soma Aggregation** module, enabling nonlinear decision boundaries with lower classifier head parameter count and branch-level activation visibility.

---

## 2. Architecture & Mathematical Formulation

```text
Input Image (3 × 32 × 32)
        │
        ▼
Patch Embedding (4 × 4 patches → 64 tokens + [CLS], dim = 128)
        │
        ▼
6 × Transformer Encoder Blocks with Locality Self-Attention (LSA, 8 heads)
        │
        ▼
Global [CLS] Latent Representation (dim = 128)
        │
        ▼
Dendritic Neural Classifier (16 parallel branches / class)
  ├── Input Feature Normalization η(x)
  ├── Synapse Layer: w_kij · η(x)_j + b_kij
  ├── Branch Normalization η(·) + Sigmoid Activation δ(·)
  └── Soma Aggregation: Σ_i Σ_j
        │
        ▼
Class Logits (10 Classes) + Per-Branch Soma Activations
```

### Core Formulations
- **Locality Self-Attention (LSA):**
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(m \odot \frac{QK^T}{\sqrt{\gamma}}\right)V, \quad m = J_n - \infty I_n$$
- **Feature Normalization $\eta(x)$:**
  $$\eta(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \theta + \lambda$$
- **Dendritic Soma Output ($y_k$ for class $k$):**
  $$y_k = \sum_{i=1}^{K} \sum_{j=1}^{D} \delta\left(\eta\left(w_{kij} \cdot \eta(x)_j + b_{kij}\right)\right)$$

---

## 3. Application Screenshots

### Overview & Benchmarks Dashboard
![Overview Dashboard](docs/screenshots/01-overview-dashboard.png)

### Real-Time Inference Lab (Class Probabilities & Dendritic Branch Energy)
![Inference Lab](docs/screenshots/02-inference-lab.png)

### Classifier Head Ablation & Training Configuration
![Ablation & Evaluation](docs/screenshots/03-ablation-evaluation.png)

### Methodology & REST API Reference
![Methodology & API](docs/screenshots/04-methodology-api.png)

### Responsive Mobile Layout
<img src="docs/screenshots/05-mobile-responsive.png" alt="Mobile Responsive Dashboard" width="360"/>

---

## 4. Datasets & Experimental Methodology

- **Supported Benchmarks (`project/dataset_loader.py`):**
  - **CIFAR-10:** 60,000 color images (32×32) across 10 classes (`Airplane`, `Automobile`, `Bird`, `Cat`, `Deer`, `Dog`, `Frog`, `Horse`, `Ship`, `Truck`).
  - **CIFAR-100:** 60,000 color images across 100 fine-grained classes.
  - **SVHN:** Street View House Numbers (10 digit classes).
- **Training Pipeline (`project/train.py`):**
  - Data augmentation: `RandomCrop(32, padding=4)`, `RandomHorizontalFlip()`, CIFAR channel normalization.
  - Optimizer: `AdamW` (`lr=0.003`, `weight_decay=0.05`) with `CosineAnnealingLR` over 100 epochs and gradient clipping (`max_norm=1.0`).
- **Evaluation (`project/evaluate.py`):**
  - Computes Accuracy, Macro Precision, Macro Recall, Macro F1-Score, per-class `classification_report`, and labeled confusion matrix (`confusion_matrix.png` + `evaluation_metrics.json`).

---

## 5. Results & Ablation Summary

### A. Reference Paper Benchmarks (`Report.md` / Internal CIFAR-10 Protocol)
| Model | Approx. Parameters | Classifier Type | CIFAR-10 Accuracy |
| :--- | :---: | :--- | :---: |
| ResNet-50 | 23.5M | Linear FC | 93.4% |
| Standard ViT | 12.1M | Dense MLP | 88.2% |
| **NeuroDVT (Reference)** | **8.4M** | **Dendritic (Synapse-Branch-Soma)** | **91.5%** |

### B. Exact Local PyTorch Implementation Breakdown (`dim=128, depth=6, heads=8, branches=16`)
| Component | DVT (Dendritic Head) | Standard ViT (MLP-512 Head) | Comparison |
| :--- | :---: | :---: | :--- |
| ViT-LSA Backbone | 1,200,518 | 1,200,518 | Identical backbone |
| Classification Head | **41,472** | 71,178 | **41.73% head reduction** |
| **Total Trainable Params** | **1,241,990** | **1,271,696** | **2.34% full-model reduction** |

> **Transparency Note:** The live API clearly distinguishes trained checkpoint inference (`weights_loaded: true`) from un-finetuned architectural demo mode (`weights_loaded: false`) and offline client-side demo simulation.

---

## 6. Repository Structure

```text
NeuroDVT/
├── .github/workflows/
│   └── deploy.yml                  # GitHub Pages CI/CD for React dashboard
├── docs/
│   ├── DEPLOYMENT.md               # Render + GitHub Pages deployment guide
│   ├── PORTFOLIO_AND_SOCIAL.md     # GitHub, LinkedIn & Resume templates
│   └── screenshots/                # Verified UI screenshots
├── Files/                          # Research paper PDF, PPTX slides, audit notes
├── project/
│   ├── models/
│   │   ├── vit_model.py            # ViT backbone + Locality Self-Attention (LSA)
│   │   ├── dendritic_layer.py      # FeatureNormalization η(x) & DendriticLayer
│   │   └── dvt_model.py            # Unified DVT model + explanation outputs
│   ├── tests/
│   │   └── test_models_and_api.py  # PyTorch shape & FastAPI endpoint tests
│   ├── ablation_study.py           # Dendritic vs. MLP parameter & branch sweep
│   ├── backend.py                  # FastAPI REST service with validation & telemetry
│   ├── dataset_loader.py           # CIFAR-10, CIFAR-100, SVHN DataLoaders
│   ├── evaluate.py                 # Metrics, confusion matrix & JSON export
│   ├── train.py                    # CLI training pipeline with checkpoints & logs
│   ├── utils.py                    # Seeding, parameter counting, curve plotting
│   └── requirements.txt            # Python dependencies
├── web-dashboard/
│   ├── src/
│   │   ├── components/             # Overview, Inference, Ablation & Methodology tabs
│   │   ├── data/referenceData.js   # Architectural specs & sample test generator
│   │   ├── App.jsx                 # Responsive dashboard shell & report export
│   │   └── index.css               # Professional research UI styling
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.js
├── Dockerfile                      # Containerized FastAPI image for Render
├── render.yaml                     # Render Blueprint configuration
├── .env.example                    # Environment variable template
├── .gitignore
├── LICENSE
└── Report.md
```

---

## 7. Installation & Local Setup

### Prerequisites
- Python 3.10+ (PyTorch CPU or CUDA)
- Node.js 20+ and npm

### 1. Clone the Repository
```bash
git clone https://github.com/LeelaprasadPaila/NeuroDVT.git
cd NeuroDVT
```

### 2. Backend Setup
```bash
cd project
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
python backend.py
```
The FastAPI service starts at `http://127.0.0.1:8000` (interactive OpenAPI docs at `/docs`).

### 3. Frontend Setup
```bash
cd web-dashboard
cp .env.example .env
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## 8. Training, Evaluation & Ablation CLI

Run from the repository root or `project/`:
```bash
# Train on CIFAR-10 (saves best weights to project/checkpoints/best_model.pth)
python project/train.py --dataset cifar10 --epochs 100 --batch-size 64 --lr 0.003

# Evaluate trained checkpoint (generates confusion_matrix.png & evaluation_metrics.json)
python project/evaluate.py --dataset cifar10

# Run Dendritic vs. MLP ablation & branch sweep (saves ablation_results.json)
python project/ablation_study.py
```

---

## 9. REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, device (`cpu`/`cuda`), PyTorch version, and `weights_loaded` flag |
| `GET` | `/model-info` | DVT hyperparameters, CIFAR-10 class names, and exact parameter breakdown |
| `GET` | `/metrics` | Training convergence logs (`history.json` or reference sample) & evaluation report |
| `GET` | `/ablation` | Live PyTorch parameter comparison (Dendritic vs. MLP-512) and branch sweep |
| `POST` | `/predict` | Accepts `multipart/form-data` (`file`, max 5 MB); returns top class, confidence, OOD flag, latency, all-10 probabilities, and 16 dendritic branch activations |
| `POST` | `/reload` | Protected checkpoint reload using `X-Reload-Token` header |

---

## 10. Deployment (GitHub Pages & Render)

- **Backend (Render):** Configured via [`render.yaml`](render.yaml) and [`Dockerfile`](Dockerfile).
- **Frontend (GitHub Pages):** Configured via [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml).
- See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for full step-by-step hosting instructions and environment variable setup.

---

## 11. Future Enhancements & Contributing

- **Future Enhancements:** ONNX / TorchScript export, INT8 post-training quantization, Grad-CAM / LSA patch-attention overlay visualization on uploaded images, and pre-trained Hugging Face Hub checkpoint integration.
- **Contributing:** Fork the repository, create a feature branch (`git checkout -b feature/improvement`), ensure `pytest tests/` and `npm run build` pass, and open a Pull Request.

---

## 12. References & License

- **Research Inspiration:** Z. Zhang, Z. Lei, M. Omura, H. Hasegawa, and S. Gao, *"Dendritic Learning-Incorporated Vision Transformer for Image Recognition,"* IEEE/CAA Journal of Automatica Sinica, 2024.
- **Author:** Paila Leela Prasad
- **License:** Released under the [MIT License](LICENSE).
