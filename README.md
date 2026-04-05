# Emotion Detection from Text
### Machine Learning and NLP — Department of Electronics and Communication Engineering

> **Authors:** Abhinav Singh · Manikant Sagar · Bibek Shah · Prashanna Kumar Yadav
> **Academic Year:** 2025–2026

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Dataset](#dataset)
- [Models](#models)
- [Results](#results)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [References](#references)

---

## Overview

This project implements a GPU-accelerated emotion detection system that classifies natural language text into six emotional categories: **anger, fear, joy, love, sadness, and surprise**. Four models are benchmarked — from classical machine learning to state-of-the-art transformer-based deep learning — all trained and evaluated on a Tesla T4 GPU using NVIDIA cuML and PyTorch with mixed-precision (FP16) training.

The best model — **RoBERTa-Large** — achieves **93.5% accuracy** and **93.5% weighted F1-score** on the held-out test set.

---

## Pipeline Architecture

```mermaid
flowchart TD
    A([Raw Text Data]) --> B[Text Preprocessing]
    B --> C{Feature Extraction}

    C --> D["TF-IDF\nngram 1-2, 30K features"]
    C --> E["RoBERTa Tokenizer\nmax_len=128"]

    D --> F["GPU Dense Array\ncuPy float32"]
    D --> G["GPU Sparse Matrix\ncupyx CSR"]

    F --> H["LinearSVC\ncuML GPU"]
    F --> I["Logistic Regression\ncuML GPU, QN solver"]
    G --> J["Multinomial Naive Bayes\ncuML GPU"]

    E --> K["RoBERTa-Large\n355M params\nBidirectional Transformer"]
    K --> L[CLS Token Pooling]
    L --> M[Dropout 0.2]
    M --> N["Linear Head\n1024 to 6 classes"]

    H --> O([Evaluation])
    I --> O
    J --> O
    N --> O

    O --> P["Accuracy, Precision\nRecall, F1-Score\nConfusion Matrix"]
```

---

## Dataset

| Property | Value |
|---|---|
| **Source** | [Kaggle — praveengovi/emotions-dataset-for-nlp](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp) |
| **License** | CC-BY-SA-4.0 |
| **Format** | `.txt` files, semicolon-separated |
| **Train samples** | 16,000 |
| **Validation samples** | 2,000 |
| **Test samples** | 2,000 |
| **Total** | 20,000 |
| **Emotion classes** | anger, fear, joy, love, sadness, surprise |

### Class Distribution (Training Set)

```mermaid
flowchart LR
    joy["joy — 5362"]:::big
    sadness["sadness — 4666"]:::big
    anger["anger — 2159"]:::med
    fear["fear — 1937"]:::med
    love["love — 1317"]:::small
    surprise["surprise — 572"]:::tiny

    classDef big    fill:#4CAF50,color:#fff,font-weight:bold
    classDef med    fill:#2196F3,color:#fff
    classDef small  fill:#FF9800,color:#fff
    classDef tiny   fill:#f44336,color:#fff
```

> **Observation:** The dataset is imbalanced — `joy` and `sadness` are the dominant classes (~53% combined), while `surprise` is the rarest (~3.6%). This directly affects per-class F1-scores, with `surprise` being the hardest to classify across all models.

---

## Models

### Model Overview

```mermaid
flowchart LR
    subgraph Classical[Classical ML via cuML GPU]
        NB["Naive Bayes\nMultinomial"]
        SVM["SVM\nLinearSVC, C=1.0"]
        LR["Logistic Regression\nQN Solver, C=5.0"]
    end

    subgraph Deep[Deep Learning via PyTorch and AMP]
        ROB["RoBERTa-Large\n355M parameters\ntorch.compile + FP16"]
    end

    Classical --> Eval["Evaluation\nAccuracy, F1, CM"]
    Deep --> Eval
```

### 1. Multinomial Naive Bayes (GPU)
- Runs on GPU sparse matrix via `cuML`
- TF-IDF features (30K, bigrams, sublinear TF)
- Fastest to train (~1s), lowest accuracy baseline

### 2. Linear SVM (GPU)
- `cuML.LinearSVC` on dense cuPy array
- `max_iter=5000`, `C=1.0`
- Strong baseline — 84.3% accuracy in seconds

### 3. Logistic Regression (GPU)
- `cuML.LogisticRegression` with Quasi-Newton (`qn`) solver
- `max_iter=1000`, `C=5.0`
- Best classical model — 86.2% accuracy

### 4. RoBERTa-Large (Transformer)
- Pretrained: `roberta-large` (355M parameters)
- Classification head: `Linear(1024 -> 6)` with `Dropout(0.2)`
- CLS token pooling

```mermaid
flowchart TD
    OPT[RoBERTa-Large Optimizations]

    OPT --> SP[Speed]
    OPT --> TR[Training]
    OPT --> HW[Hardware]

    SP --> SP1[torch.compile reduce-overhead]
    SP --> SP2[FP16 Mixed Precision AMP]
    SP --> SP3[GradScaler anti-underflow]
    SP --> SP4[pin_memory + non_blocking transfers]
    SP --> SP5[prefetch_factor = 4]

    TR --> TR1[AdamW dual learning rates]
    TR --> TR2[Cosine LR schedule with 10pct warmup]
    TR --> TR3[Gradient clipping norm = 1.0]
    TR --> TR4[set_to_none=True zero_grad]

    HW --> HW1[TF32 matmul enabled]
    HW --> HW2[cuDNN benchmark mode]
    HW --> HW3[TF32 convolutions enabled]
```

---

## Results

### Test Set Performance

| Model | Accuracy | Precision (wt) | Recall (wt) | F1 (wt) |
|---|---|---|---|---|
| Naive Bayes (GPU) | 0.6300 | — | — | 0.5429 |
| SVM (GPU) | 0.8430 | 0.84 | 0.84 | 0.8388 |
| Logistic Regression (GPU) | 0.8615 | — | — | 0.8577 |
| **RoBERTa-Large** | **0.9350** | **0.93** | **0.94** | **0.9348** |

### RoBERTa-Large — Per-Class Breakdown

| Emotion | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| anger | 0.94 | 0.93 | 0.93 | 275 |
| fear | 0.89 | 0.88 | 0.89 | 224 |
| joy | 0.96 | 0.96 | **0.96** | 695 |
| love | 0.86 | 0.84 | 0.85 | 159 |
| sadness | 0.96 | 0.97 | **0.97** | 581 |
| surprise | 0.79 | 0.79 | 0.79 | 66 |
| **weighted avg** | **0.93** | **0.94** | **0.93** | **2000** |

### SVM — Per-Class Breakdown

| Emotion | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| anger | 0.88 | 0.80 | 0.84 | 275 |
| fear | 0.84 | 0.73 | 0.78 | 224 |
| joy | 0.84 | 0.93 | 0.89 | 695 |
| love | 0.76 | 0.60 | 0.67 | 159 |
| sadness | 0.85 | 0.90 | 0.88 | 581 |
| surprise | 0.72 | 0.50 | 0.59 | 66 |
| **weighted avg** | **0.84** | **0.84** | **0.84** | **2000** |

### RoBERTa-Large Training History

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Time |
|---|---|---|---|---|---|
| 1 | 0.9212 | 0.6442 | 0.2676 | 0.9170 | 406.5s |
| 2 | 0.2028 | 0.9217 | 0.1344 | 0.9335 | 253.6s |
| 3 | 0.1238 | 0.9394 | 0.1220 | 0.9390 | 252.7s |
| 4 | 0.0872 | 0.9506 | 0.1165 | **0.9410** | 252.4s |
| 5 | 0.0721 | 0.9613 | 0.1168 | 0.9430 | 252.4s |

> Best model checkpoint saved at **Epoch 5** (Val Acc = 0.9430)

### Live Prediction Samples

| Input Text | Predicted Emotion | Confidence |
|---|---|---|
| *"I just got the internship offer I've been dreaming about!"* | **JOY** | 99.7% |
| *"Everyone left and I don't know what to do anymore."* | **FEAR** | 78.7% |
| *"Something is creeping outside my window and I'm frozen."* | **FEAR** | 98.9% |
| *"I can't believe they did that, I'm absolutely furious."* | **ANGER** | 99.9% |

---

## How to Run

### Prerequisites
- Google Colab with GPU runtime (**T4 or better**)
- A `kaggle.json` API token from [kaggle.com/settings](https://www.kaggle.com/settings)

### Execution Flow

```mermaid
flowchart TD
    A([Start]) --> B["Cell 1\nUpload kaggle.json\nVerify GPU via nvidia-smi"]
    B --> C["Cell 2\nInstall: kaggle, transformers\ndatasets, cuML, accelerate"]
    C --> D["Cell 3\nDownload dataset via\nkaggle datasets download"]
    D --> E["Cell 4\nLoad train/val/test splits\nLabel encode and EDA plot"]
    E --> F["Cell 5\nTF-IDF fit, Dense/Sparse GPU arrays\nNB + SVM + LR training"]
    F --> G["Cell 6\nConfusion Matrix for SVM"]
    G --> H["Cell 7\nTokenize all splits\nBuild DataLoaders"]
    H --> I["Cell 8\nBuild RoBERTa-Large classifier\ntorch.compile"]
    I --> J["Cell 9\nAdamW, Cosine LR, GradScaler"]
    J --> K["Cell 10\nTraining loop\n5 epochs, AMP, FP16"]
    K --> L["Cell 11\nLoad best checkpoint\nEvaluate on test set"]
    L --> M["Cell 12\nPlot training curves"]
    M --> N["Cell 13\nAll-model comparison chart"]
    N --> O["Cell 14\nLive prediction demo"]
    O --> P([Done])
```

### Step-by-Step

**Step 1 — Open Colab and set GPU runtime**
```
Runtime -> Change runtime type -> T4 GPU (or A100 if available)
```

**Step 2 — Run cells in order (1 to 14)**

| Cell | Action | Notes |
|---|---|---|
| 1 | Upload `kaggle.json` | File picker appears automatically |
| 2 | Install all packages | Takes ~2 min |
| 3 | Download dataset | Unzips automatically to `./data` |
| 4 | Load and explore data | Prints class info and distribution plot |
| 5 | Train NB, SVM, LR on GPU | Takes ~30 seconds total |
| 6 | SVM confusion matrix | Rendered inline |
| 7 | Tokenize for RoBERTa | Builds DataLoaders |
| 8 | Download RoBERTa-Large | ~1.4 GB download, ~30 sec |
| 9 | Setup optimizer/scheduler | AdamW + cosine warmup |
| 10 | Train RoBERTa 5 epochs | ~22 min on T4 |
| 11 | Evaluate on test set | Loads best checkpoint |
| 12 | Plot accuracy/loss curves | Train vs Val |
| 13 | All-model comparison chart | Bar chart with F1 and Accuracy |
| 14 | Live prediction demo | Test any custom text |

**Step 3 — Custom predictions (Cell 14)**
```python
predict("Your custom text here")
```

### Expected Total Runtime

| Stage | T4 (15 GB) | A100 (40 GB) |
|---|---|---|
| Install + download | ~3 min | ~3 min |
| Classical ML via cuML | ~30 sec | ~10 sec |
| RoBERTa-Large 5 epochs | ~22 min | ~5 min |
| **Total** | **~26 min** | **~9 min** |

---

## Project Structure

```
emotion-detection/
│
├── data/
│   ├── train.txt          # 16,000 labeled samples
│   ├── val.txt            # 2,000 labeled samples
│   └── test.txt           # 2,000 labeled samples
│
├── best_roberta.pt        # saved model checkpoint (best val acc)
│
└── notebook.ipynb         # Google Colab notebook (14 cells)
```

### Data Format

Each line in the `.txt` files follows the pattern:
```
<text>;<label>
```
Example:
```
i feel so happy today;joy
i am terrified of what comes next;fear
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `kaggle` | Dataset download via API |
| `torch` | Deep learning framework |
| `transformers` | RoBERTa-Large pretrained model |
| `datasets` | HuggingFace data utilities |
| `accelerate` | Training acceleration |
| `cuml-cu12` | GPU-accelerated classical ML |
| `cudf-cu12` | GPU DataFrame |
| `cupy` | GPU array operations |
| `scikit-learn` | TF-IDF, metrics, reporting |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualization |
| `wordcloud` | Vocabulary visualization |

Install all at once:
```bash
pip install kaggle transformers datasets accelerate -q
pip install cudf-cu12 cuml-cu12 --extra-index-url=https://pypi.nvidia.com -q
pip install matplotlib seaborn wordcloud scikit-learn -q
```

---

## Hardware Configuration

| Setting | Value |
|---|---|
| GPU | NVIDIA Tesla T4 |
| VRAM | 15.6 GB |
| CUDA Version | 13.0 |
| Driver Version | 580.82.07 |
| `torch.backends.cuda.matmul.allow_tf32` | `True` |
| `torch.backends.cudnn.allow_tf32` | `True` |
| `torch.backends.cudnn.benchmark` | `True` |
| Mixed Precision | FP16 via `torch.amp.autocast` |
| Model Compilation | `torch.compile(mode="reduce-overhead")` |

---

## Key Observations

- **`surprise`** is the hardest class across all models due to severe class imbalance (~3.6% of training data). RoBERTa achieves only 0.79 F1 on it vs 0.97 on `sadness`.
- **`love` vs `joy`** is the most frequent confusion in classical models — they share heavily overlapping vocabulary.
- RoBERTa's **first-epoch validation accuracy (91.7%)** already beats all classical models, demonstrating the power of pretrained contextual embeddings.
- The **train loss drops to 0.07** by epoch 5 while val loss plateaus at ~0.12, indicating mild overfitting addressable with stronger dropout or label smoothing.

---

## References

1. Pang, B., and Lee, L., *"Opinion Mining and Sentiment Analysis"*, Foundations and Trends in Information Retrieval, 2008.
2. Mohammad, S. M., and Turney, P. D., *"Emotions Evoked by Common Words and Phrases"*, IEEE Transactions on Affective Computing, 2013.
3. Jain, V., and Kulkarni, P., *"Text Emotion Recognition Using Machine Learning Techniques"*, International Journal of Computer Applications, 2014.
4. Liu, Y. et al., *"RoBERTa: A Robustly Optimized BERT Pretraining Approach"*, arXiv:1907.11692, 2019.
5. Devlin, J. et al., *"BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"*, NAACL, 2019.
6. Dataset: Praveen Govi, *"Emotions Dataset for NLP"*, Kaggle, CC-BY-SA-4.0. https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp

---

*Department of Electronics and Communication Engineering — Academic Year 2025–2026*
