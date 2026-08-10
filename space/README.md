# Smart MCQ Solver - Streamlit app

A Streamlit demo for the **Smart MCQ Solver Challenge** (IIT Madras BSDA2001P).

Enter a multiple-choice question and its five options (A-E); a **DeBERTa-v3-base**
model fine-tuned with **LoRA** scores each `(prompt, option)` pair, soft-maxes the
five scores to confidences, and returns the **top-3** answers in ranked order (the
format used for the competition's MAP@3 metric).

- **Model:** single DeBERTa-v3-base + LoRA (one fold of the 5-fold ensemble that
  scored 0.7556 MAP@3 on Kaggle). Adapter bundled in `model/`.
- **Inference:** CPU-friendly - each question is five short forward passes.

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Push this repo to GitHub.
2. Go to https://share.streamlit.io -> sign in with GitHub -> **Create app**.
3. Repository: `sh-yamm/Smart-MCQ-Solver-Challenge`, branch `main`,
   main file path `space/streamlit_app.py`.
4. Deploy. First build downloads `microsoft/deberta-v3-base` (~370 MB).

Repo: https://github.com/sh-yamm/Smart-MCQ-Solver-Challenge
