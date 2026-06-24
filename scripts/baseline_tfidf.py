"""
Baseline: TF-IDF cosine similarity pipeline.

For each row, ranks the 5 answer options by cosine similarity to the prompt
and takes the top 3 as the prediction.

Usage:
    python scripts/baseline_tfidf.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import wandb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k
from src.utils import build_combined_corpus

SUBMISSION_PATH = 'outputs/submissions/tfidf_submission.csv'


def rank_options(prompt_vec, option_vecs: dict) -> list[str]:
    sims = {opt: cosine_similarity(prompt_vec, option_vecs[opt])[0][0] for opt in OPTION_COLS}
    return sorted(sims, key=sims.get, reverse=True)


def run():
    wandb.init(
        project='23f2002777-t22026',
        name='baseline-tfidf',
        config={'model': 'tfidf', 'stop_words': 'english'},
    )

    # ── fit vectorizer on all train text ──────────────────────────────────
    train = load_train()
    corpus = build_combined_corpus(train)
    vec = TfidfVectorizer(stop_words='english')
    vec.fit(corpus)
    print(f'Vocabulary size: {len(vec.vocabulary_)}')

    # ── evaluate on train ─────────────────────────────────────────────────
    prompt_vecs = vec.transform(train['prompt'].astype(str).tolist())
    option_vecs = {o: vec.transform(train[o].astype(str).tolist()) for o in OPTION_COLS}

    predictions, actuals = [], []
    for i in tqdm(range(len(train)), desc='Train eval'):
        ranked = rank_options(prompt_vecs[i], {o: option_vecs[o][i] for o in OPTION_COLS})
        predictions.append(ranked[:3])
        actuals.append(train.iloc[i]['answer'])

    train_map3 = map_at_k(actuals, predictions)
    print(f'Train MAP@3: {train_map3:.4f}')
    wandb.log({'train/map@3': train_map3, 'vocab_size': len(vec.vocabulary_)})

    # ── predict on test ───────────────────────────────────────────────────
    test = load_test()
    test_prompt_vecs = vec.transform(test['prompt'].astype(str).tolist())
    test_option_vecs = {o: vec.transform(test[o].astype(str).tolist()) for o in OPTION_COLS}

    test_preds = []
    for i in tqdm(range(len(test)), desc='Test predict'):
        ranked = rank_options(test_prompt_vecs[i], {o: test_option_vecs[o][i] for o in OPTION_COLS})
        test_preds.append(ranked[:3])

    make_submission(test['id'].tolist(), test_preds, SUBMISSION_PATH)
    wandb.save(SUBMISSION_PATH)
    wandb.finish()


if __name__ == '__main__':
    run()
