# Smart MCQ Solver Challenge

**IIT Madras — Deep Learning & Generative AI Project (Jan–May 2026)**
**Student:** Shyam Ganesh | Roll No: `23f2002777`
**Competition:** Kaggle — Smart MCQ Solver Challenge
**W&B Project:** [23f2002777-t22026](https://wandb.ai/23f2002777-t22026/23f2002777-t22026)

---

## Problem Statement

Given a multiple-choice question with 5 options (A–E), predict the **top 3 most probable correct answers** in ranked order. Evaluated using **MAP@3** (Mean Average Precision at 3):

- Correct answer ranked 1st → score 1.000
- Correct answer ranked 2nd → score 0.500
- Correct answer ranked 3rd → score 0.333
- Not in top 3 → score 0.000

**Kaggle cutoff to qualify for viva:** 0.73 MAP@3
**Current best Kaggle score:** 0.75561 (5-fold DeBERTa-v3-base ensemble)

---

## Model Progression

| # | Script | Model / Approach | Type | Kaggle MAP@3 |
|---|--------|------------------|------|-------------|
| 1 | `baseline_tfidf.py` | TF-IDF cosine similarity | From scratch | 0.2962 |
| 2 | `word2vec_scratch.py` | LSA (TF-IDF + TruncatedSVD 300-dim) | From scratch | 0.2864 |
| 3 | `sentence_transformer.py` | SBERT `all-MiniLM-L6-v2` | Pretrained | ~0.42 |
| 4 | `sentence_transformer.py` | SBERT `all-mpnet-base-v2` | Pretrained | ~0.42 |
| 5 | `cross_encoder.py` | Cross-encoder `ms-marco-MiniLM-L-6-v2` | Pretrained | 0.4631 |
| 6 | `rag_pipeline.py` | SBERT retrieval + cross-encoder reranker (k=7) | Pretrained + RAG | 0.6600 |
| 7 | `finetune.py` | DeBERTa-v3-small + LoRA (v1) | Fine-tuned | 0.6999 |
| 8 | `finetune.py` | DeBERTa-v3-base + LoRA + CE loss | Fine-tuned | 0.7477 |
| 9 | `finetune.py` | DeBERTa-v3-large + LoRA | Fine-tuned | 0.7548 |
| 10 | `kfold_ensemble.py` | 5-fold DeBERTa-v3-base ensemble | Fine-tuned | **0.7556** |

---

## Repository Structure

```
smart-mcq-solver-challenge/
├── data/
│   ├── train.csv               # 2000 MCQ questions with answers (A-E)
│   ├── test.csv                # 500 MCQ questions (no answers)
│   └── sample_submission.csv   # Kaggle format: ID, Prediction (top-3 options)
│
├── scripts/                    # Standalone runnable scripts (one model each)
│   ├── baseline_tfidf.py       # M1: TF-IDF cosine similarity (from-scratch baseline)
│   ├── word2vec_scratch.py     # M1: LSA word embeddings via TF-IDF + TruncatedSVD
│   ├── sentence_transformer.py # M2: Pretrained SBERT bi-encoder similarity
│   ├── cross_encoder.py        # M2/M3: Cross-encoder joint prompt+option scoring
│   ├── rag_pipeline.py         # M3: RAG — SBERT retrieval + cross-encoder reranker
│   ├── finetune.py             # M4: LoRA fine-tuning of DeBERTa on MCQ pairs
│   ├── kfold_ensemble.py       # M5: 5-fold cross-validation ensemble of LoRA models
│   ├── ensemble.py             # M5: Score-level blend of fine-tuned model + RAG
│   ├── blend_submissions.py    # M5: Borda-count blend of two submission CSVs
│   └── eda.py                  # Exploratory data analysis (10 sections)
│
├── src/                        # Shared library modules (imported by scripts)
│   ├── __init__.py
│   ├── data.py                 # load_train(), load_test(), make_submission()
│   ├── metrics.py              # map_at_k(), average_precision_at_k()
│   └── utils.py                # clean_text(), build_combined_corpus()
│
├── notebooks/                  # Milestone Jupyter notebooks
│   ├── milestone-1.ipynb       # TF-IDF, Word2Vec, cosine similarity, MAP@3 concepts
│   ├── milestone-2.ipynb       # BERT architecture, SBERT, zero-shot classification
│   ├── milestone-3.ipynb       # RAG pipeline, FAISS vector index, cross-encoder
│   ├── milestone-4.ipynb       # LoRA fine-tuning, MCQ data formatting, training loop
│   └── milestone-5.ipynb       # Ensembling strategies, logit averaging, Borda count
│
├── outputs/
│   ├── submissions/            # Generated Kaggle submission CSVs
│   │   ├── tfidf_submission.csv
│   │   ├── lsa_submission.csv
│   │   ├── sbert-all-MiniLM-L6-v2_submission.csv
│   │   ├── sbert-all-mpnet-base-v2_submission.csv
│   │   ├── cross-encoder-ms-marco-MiniLM-L-6-v2_submission.csv
│   │   ├── rag_k7_submission.csv
│   │   ├── finetune_submission.csv
│   │   ├── kfold_submission.csv
│   │   ├── ensemble_submission.csv
│   │   └── blended_submission.csv
│   └── models/                 # Saved LoRA checkpoints (gitignored — too large)
│       ├── deberta-lora/       # Single fine-tuned model checkpoint
│       └── kfold/              # fold_1/ ... fold_5/ checkpoints
│
├── configs/
│   └── config.yaml             # W&B project, model hyperparameters, paths
│
├── reports/                    # Project report (to be added)
├── requirements.txt            # Python dependencies
└── .gitignore
```

---

## Script Details

### `scripts/baseline_tfidf.py`
**Milestone 1 — From-scratch baseline**

Fits a TF-IDF vectorizer on all training text (prompts + options). For each question, computes cosine similarity between the prompt vector and each of the 5 option vectors. The top 3 by similarity become the prediction. No pretrained weights — every representation is derived purely from the dataset vocabulary.

```bash
python scripts/baseline_tfidf.py
```

---

### `scripts/word2vec_scratch.py`
**Milestone 1 — LSA word embeddings**

Latent Semantic Analysis: builds a term-document TF-IDF matrix, transposes it to word-document, then applies TruncatedSVD to produce 300-dimensional dense word vectors. Sentence vectors are the mean of their word vectors. Ranking by cosine similarity to the prompt. Entirely from scratch — no pretrained embeddings.

```bash
python scripts/word2vec_scratch.py
```

---

### `scripts/sentence_transformer.py`
**Milestone 2 — Pretrained bi-encoder**

Uses a pretrained Sentence Transformer model to embed prompts and options into a shared 384/768-dim semantic space. Dot product of normalized embeddings gives cosine similarity. Supports swapping models via `--model`. Reaches a bi-encoder ceiling of ~0.42 MAP@3 — bi-encoders embed text independently, missing cross-attention between prompt and option.

```bash
python scripts/sentence_transformer.py
python scripts/sentence_transformer.py --model all-mpnet-base-v2
```

---

### `scripts/cross_encoder.py`
**Milestone 2/3 — Cross-encoder reranker**

Unlike bi-encoders, a cross-encoder processes the prompt and option *together* in a single forward pass, enabling full attention between them. This captures nuanced relevance signals that bi-encoders miss. Uses `cross-encoder/ms-marco-MiniLM-L-6-v2`. Scores 0.4631 MAP@3 — a 10-point jump over SBERT.

```bash
python scripts/cross_encoder.py
```

---

### `scripts/rag_pipeline.py`
**Milestone 3 — Retrieval-Augmented Generation**

Two-stage pipeline:
1. **Retrieve**: SBERT encodes all training prompts into a FAISS index. For each test question, retrieve the top-k most similar training questions.
2. **Rerank**: Format the retrieved Q&A pairs as few-shot context, prepend to the query, and score options with a cross-encoder on the augmented prompt.

The retrieved context anchors the model in examples of what "correct" looks like for this question type, pushing Kaggle score to 0.66.

```bash
python scripts/rag_pipeline.py
python scripts/rag_pipeline.py --top-k 7
```

---

### `scripts/finetune.py`
**Milestone 4 — LoRA fine-tuning of DeBERTa**

Fine-tunes DeBERTa-v3-base (186M params) on the MCQ dataset using Parameter-Efficient Fine-Tuning (LoRA). Key design decisions:

- **Cross-entropy ranking loss**: all 5 options scored simultaneously; softmax forces the model to compare options rather than classify each independently.
- **Hard negative mining**: SBERT+FAISS finds similar training questions; their correct answers become wrong options for the current question, forcing genuine reasoning.
- **Boilerplate stripping + deduplication**: 2000 rows → 940 unique questions.
- **Option-order shuffling (aug_factor=3)**: breaks position bias (option B appears most often in training labels).
- **R-Drop regularization**: two stochastic forward passes per step; KL divergence between their distributions acts as consistency regularization.
- **LoRA (r=16)**: adapts Q/K/V projection matrices; classifier and pooler saved in full to avoid checkpoint reconstruction errors.

```bash
python scripts/finetune.py
python scripts/finetune.py --model microsoft/deberta-v3-large --batch-size 1 --epochs 15
python scripts/finetune.py --rdrop-alpha 0.1
```

---

### `scripts/kfold_ensemble.py`
**Milestone 5 — 5-fold cross-validation ensemble**

Trains 5 separate LoRA models, each on a different 80% fold of the 940 deduplicated questions. At inference, raw logits from all 5 models are averaged before ranking — this is better than averaging ranks or probabilities because it preserves each model's confidence margin. Achieves **0.7556 MAP@3** (current best).

```bash
python scripts/kfold_ensemble.py
python scripts/kfold_ensemble.py --epochs 12 --batch-size 4 --model microsoft/deberta-v3-large
```

---

### `scripts/ensemble.py`
**Milestone 5 — Score-level blend of fine-tuned model + RAG**

Blends the fine-tuned DeBERTa logits with RAG cross-encoder scores using a weighted average. Both score sets are min-max normalised per question before blending. Alpha is swept on training to find the optimal weight. Best alpha=0.8 (finetune-heavy). Useful when the RAG model is competitive; less useful once kfold dominates.

```bash
python scripts/ensemble.py
python scripts/ensemble.py --alpha 0.8 --top-k 7
```

---

### `scripts/blend_submissions.py`
**Milestone 5 — Borda-count CSV blending**

Takes two submission CSVs and blends them using weighted Borda count: each option scores points based on its rank (1st=5pts, 2nd=4pts, 3rd=3pts, unranked=0pts). The weighted sum of Borda scores from both submissions determines the final ranking.

```bash
python scripts/blend_submissions.py --sub-a outputs/submissions/kfold_submission.csv \
                                     --sub-b outputs/submissions/rag_k7_submission.csv \
                                     --alpha 0.7
```

---

### `scripts/eda.py`
**Exploratory Data Analysis — 10 sections**

Analyses the MCQ dataset to surface structural patterns before modelling. Key findings:
- 53% of 2000 rows are duplicates after stripping 5 boilerplate prefix patterns → 940 unique questions
- Only 313 unique correct-answer texts across 2000 rows; 231 appear 3+ times (memorisation risk)
- Correct options are on average 21 characters longer than wrong options (72.9% of questions)
- 419 of 500 test prompts (83.8%) are verbatim copies of training prompts

```bash
python scripts/eda.py
```

---

## Shared Library (`src/`)

| File | Contents |
|------|----------|
| `src/data.py` | `load_train()`, `load_test()` — reads from `data/`; `make_submission()` — writes Kaggle CSV |
| `src/metrics.py` | `map_at_k(actuals, predictions)`, `average_precision_at_k()` — MAP@3 evaluation |
| `src/utils.py` | `clean_text()`, `build_combined_corpus()` — shared text preprocessing helpers |

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Place competition data files in data/
#   data/train.csv
#   data/test.csv
#   data/sample_submission.csv

# Authenticate W&B (first time only)
wandb login
```

---

## Running the Full Pipeline

```bash
# 1. EDA (understand the data first)
python scripts/eda.py

# 2. Baselines (fast, CPU-only)
python scripts/baseline_tfidf.py
python scripts/word2vec_scratch.py

# 3. Pretrained models (CPU or GPU)
python scripts/sentence_transformer.py
python scripts/cross_encoder.py

# 4. RAG pipeline (GPU recommended)
python scripts/rag_pipeline.py --top-k 7

# 5. LoRA fine-tuning (GPU required, ~2-4 hours)
python scripts/finetune.py --epochs 15 --batch-size 16 --aug-factor 3

# 6. 5-fold ensemble (GPU required, ~10-20 hours)
python scripts/kfold_ensemble.py --epochs 15 --batch-size 4 --aug-factor 3
```

---

## Experiment Tracking

All runs are logged to W&B under project [`23f2002777-t22026`](https://wandb.ai/23f2002777-t22026/23f2002777-t22026).

Tracked metrics per run:
- `train/map@3` — training set MAP@3 per epoch
- `val/map@3` — validation MAP@3 per epoch (used for early stopping)
- `train/loss` — cross-entropy + R-Drop KL loss
- `best_val/map@3` — best validation score achieved

---

## Milestone Status

| Milestone | Deadline | Topic | Status |
|-----------|----------|-------|--------|
| M0 | Jun 22, 2026 | Setup & orientation | Done |
| M1 | Jun 24, 2026 | TF-IDF, embeddings, MAP@3 | Done |
| M2 | Jul 1, 2026 | Transformers, SBERT, cross-encoder | Done |
| M3 | Jul 8, 2026 | RAG pipeline, FAISS | Done |
| M4 | Jul 15, 2026 | LoRA fine-tuning | Done |
| M5 | Jul 21, 2026 | Ensembling | Done |
| Final | Jul 26, 2026 | Final submission | Pending |

---

## Deployment

The best model is served as an interactive **Streamlit** web app on **Streamlit
Community Cloud** (the +5 deployment bonus).

**Live app:** https://smart-mcq-solver-app-shyam.streamlit.app

### Structure

The deployment code lives in the [`space/`](space/) directory of this repo:

```
space/
├── streamlit_app.py       # Streamlit UI + inference (scores each option, ranks top-3)
├── requirements.txt       # streamlit, torch, transformers, peft, sentencepiece
├── .streamlit/config.toml # server config (file-watcher disabled)
└── model/                 # bundled DeBERTa-v3-base LoRA adapter (~6 MB)
```

Streamlit Community Cloud's free tier can only deploy from **public** GitHub
repositories, so the app is hosted from a **separate public mirror**
([`sh-yamm/smart-mcq-solver-app`](https://github.com/sh-yamm/smart-mcq-solver-app))
that contains the contents of `space/` at its root. This keeps the full project
(training code, notebooks, report) **private** in this repo while exposing only
the small demo app publicly.

- **Model served:** a single DeBERTa-v3-base + LoRA adapter (one fold of the
  5-fold ensemble). Inference is CPU-friendly — five short forward passes per
  question — so it runs comfortably on the free CPU tier.
- **Base weights:** `microsoft/deberta-v3-base` is downloaded from the Hugging
  Face Hub on first run (~370 MB); the LoRA adapter is bundled in `model/`.

### Interface

1. The user types a **question** and its **five options (A–E)**, or loads one of
   three real questions from the competition test set via the example buttons.
2. On **Solve**, each `(prompt, option)` pair is scored by the fine-tuned model;
   the five logits are soft-maxed to confidences.
3. The app returns the **top-3 options in ranked order** (the MAP@3 format) with
   per-option confidence bars.

### Run the app locally

```bash
pip install -r space/requirements.txt
streamlit run space/streamlit_app.py
```

### Why a second, public repository?

This main repository is **private** (as required, for instructor access and to
prevent copying). However, **Streamlit Community Cloud's free tier can only
deploy from public GitHub repositories**. To satisfy both constraints, a small
**companion public repository** was created solely for hosting the live demo:

> **[`sh-yamm/smart-mcq-solver-app`](https://github.com/sh-yamm/smart-mcq-solver-app)** —
> a public mirror containing only the deployment app (the contents of `space/`
> at its root: `streamlit_app.py`, `requirements.txt`, `.streamlit/config.toml`,
> and the bundled `model/` adapter). It deliberately contains **no** training
> code, notebooks, EDA, or report — those remain private here. Streamlit
> Community Cloud deploys from that public repo, giving a live public URL while
> this full project stays private.

![Smart MCQ Solver — deployed Streamlit interface](deployment.png)
