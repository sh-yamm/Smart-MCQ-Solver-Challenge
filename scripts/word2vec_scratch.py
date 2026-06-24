"""
Word2Vec from-scratch embedding model.

Trains Word2Vec embeddings on the MCQ corpus (prompts + all options),
then ranks answer options by cosine similarity of averaged word vectors.

This is the "built from scratch" model — no pretrained weights are used.

Usage:
    python scripts/word2vec_scratch.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import numpy as np
import wandb
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k

SUBMISSION_PATH = 'outputs/submissions/word2vec_submission.csv'

W2V_CONFIG = {
    'vector_size': 200,
    'window': 5,
    'min_count': 1,
    'workers': 4,
    'epochs': 10,
    'sg': 1,          # skip-gram
}


def tokenize(text: str) -> list[str]:
    return re.sub(r'[^a-z0-9\s]', '', str(text).lower()).split()


def sentence_vector(tokens: list[str], model: Word2Vec) -> np.ndarray:
    """Average word vectors; return zero vector if no tokens in vocab."""
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    if not vecs:
        return np.zeros(model.vector_size)
    return np.mean(vecs, axis=0)


def run():
    wandb.init(
        project='23f2002777-t22026',
        name='word2vec-scratch',
        config={**W2V_CONFIG, 'model': 'word2vec', 'type': 'from-scratch'},
    )

    train = load_train()
    test = load_test()

    # ── build corpus from all text in the dataset ──────────────────────────
    corpus_df = train  # train only for fair evaluation
    corpus = []
    for _, row in corpus_df.iterrows():
        corpus.append(tokenize(row['prompt']))
        for o in OPTION_COLS:
            corpus.append(tokenize(str(row[o])))

    print(f'Training Word2Vec on {len(corpus)} sentences...')
    w2v = Word2Vec(sentences=corpus, **W2V_CONFIG)
    print(f'Vocabulary size: {len(w2v.wv)}')
    wandb.log({'vocab_size': len(w2v.wv)})

    # ── evaluate on train ─────────────────────────────────────────────────
    predictions, actuals = [], []
    for _, row in tqdm(train.iterrows(), total=len(train), desc='Train eval'):
        prompt_vec = sentence_vector(tokenize(row['prompt']), w2v)
        sims = {}
        for o in OPTION_COLS:
            opt_vec = sentence_vector(tokenize(str(row[o])), w2v)
            sims[o] = cosine_similarity([prompt_vec], [opt_vec])[0][0]
        ranked = sorted(sims, key=sims.get, reverse=True)
        predictions.append(ranked[:3])
        actuals.append(row['answer'])

    train_map3 = map_at_k(actuals, predictions)
    print(f'Train MAP@3: {train_map3:.4f}')
    wandb.log({'train/map@3': train_map3})

    # ── predict on test ───────────────────────────────────────────────────
    test_preds = []
    for _, row in tqdm(test.iterrows(), total=len(test), desc='Test predict'):
        prompt_vec = sentence_vector(tokenize(row['prompt']), w2v)
        sims = {}
        for o in OPTION_COLS:
            opt_vec = sentence_vector(tokenize(str(row[o])), w2v)
            sims[o] = cosine_similarity([prompt_vec], [opt_vec])[0][0]
        ranked = sorted(sims, key=sims.get, reverse=True)
        test_preds.append(ranked[:3])

    make_submission(test['id'].tolist(), test_preds, SUBMISSION_PATH)
    wandb.save(SUBMISSION_PATH)
    wandb.finish()


if __name__ == '__main__':
    run()
