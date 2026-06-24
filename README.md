# Smart MCQ Solver Challenge

**IIT Madras — Deep Learning & Generative AI Project (Sep 2025)**
**Student:** 23f2002777
**Competition:** [Kaggle — Smart MCQ Solver Challenge](https://www.kaggle.com/competitions/smart-mcq-solver-challenge)

---

## Goal

Build AI/ML systems that predict the top 3 most probable correct answers for complex multiple-choice questions (5 options: A–E). Evaluated using **MAP@3**.

---

## Project Structure

```
smart-mcq-solver-challenge/
├── data/                        # train.csv, test.csv, sample_submission.csv (not committed)
├── notebooks/                   # Exploration & milestone notebooks
├── scripts/                     # Runnable training & inference scripts
│   └── baseline_tfidf.py        # TF-IDF cosine similarity baseline
├── src/                         # Shared Python modules
│   ├── data.py                  # Data loading & submission helpers
│   ├── metrics.py               # MAP@K implementation
│   └── utils.py                 # Text cleaning utilities
├── configs/
│   └── config.yaml              # Model & W&B configuration
├── outputs/
│   └── submissions/             # Generated Kaggle submission CSVs
├── requirements.txt
└── .gitignore
```

---

## Models

| # | Model | Type | MAP@3 (train) |
|---|-------|------|---------------|
| 1 | TF-IDF Cosine Similarity | Baseline (from scratch) | 0.2962 |
| 2 | Sentence Transformers | Pretrained embeddings | TBD |
| 3 | Fine-tuned LLM (LoRA) | Fine-tuned | TBD |

---

## Setup

```bash
pip install -r requirements.txt
```

Place the competition CSV files inside `data/`.

---

## Running Scripts

```bash
# TF-IDF baseline — trains, evaluates, and writes submission
python scripts/baseline_tfidf.py
```

---

## Experiment Tracking

All runs are logged to [Weights & Biases](https://wandb.ai) under project `23f2002777-t22026`.

---

## Milestones

| Milestone | Deadline | Topic |
|-----------|----------|-------|
| M1 | Jun 24, 2026 | NLP Foundation & Semantic Similarity |
| M2 | Jul 1, 2026  | Transformers & Zero-shot Classification |
| M3 | Jul 8, 2026  | RAG Pipelines |
| M4 | Jul 15, 2026 | LoRA Fine-tuning |
| M5 | Jul 21, 2026 | Ensembling |
| Final | Jul 26, 2026 | Submission & Report |
