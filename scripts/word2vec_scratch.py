"""
LSA (Latent Semantic Analysis) from-scratch word embedding model.

Builds dense word embeddings from the MCQ corpus using TF-IDF + Truncated SVD,
with no pretrained weights — every vector is learned from this dataset alone.

Pipeline:
  1. Build a word × document TF-IDF matrix from all training text
  2. Apply Truncated SVD to project words into a dense latent space (LSA)
  3. Represent each sentence as the mean of its word vectors
  4. Rank options by cosine similarity to the prompt

Usage:
    python scripts/word2vec_scratch.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import numpy as np
import wandb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k
from src.utils import build_combined_corpus

EMBEDDING_DIM = 300
SUBMISSION_PATH = 'outputs/submissions/lsa_submission.csv'

LSA_CONFIG = {
    'embedding_dim': EMBEDDING_DIM,
    'tfidf_min_df': 1,
    'tfidf_max_df': 0.95,
    'model': 'lsa-from-scratch',
    'type': 'from-scratch',
}


def tokenize(text: str) -> list[str]:
    return re.sub(r'[^a-z0-9\s]', '', str(text).lower()).split()


def build_word_embeddings(corpus: list[str], n_components: int = EMBEDDING_DIM):
    """
    TF-IDF over the corpus, then SVD on the transposed (word × doc) matrix.
    Each row of the result is a dense embedding for one vocabulary word.
    """
    tfidf = TfidfVectorizer(min_df=1, max_df=0.95)
    X = tfidf.fit_transform(corpus)                       # (n_docs, n_words)
    n_components = min(n_components, X.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    word_embs = svd.fit_transform(X.T)                    # (n_words, n_components)
    word_embs = normalize(word_embs)                       # unit-norm
    return tfidf, word_embs


def sentence_vector(text: str, vocab: dict, word_embs: np.ndarray) -> np.ndarray:
    words = tokenize(text)
    vecs = [word_embs[vocab[w]] for w in words if w in vocab]
    if not vecs:
        return np.zeros(word_embs.shape[1])
    return normalize([np.mean(vecs, axis=0)])[0]


def run():
    wandb.init(
        project='23f2002777-t22026',
        name='lsa-from-scratch',
        config=LSA_CONFIG,
    )

    train = load_train()
    test = load_test()

    # ── build LSA word embeddings on training corpus ───────────────────────
    corpus = build_combined_corpus(train)
    print(f'Building LSA embeddings on {len(corpus)} documents...')
    tfidf, word_embs = build_word_embeddings(corpus, n_components=EMBEDDING_DIM)
    vocab = tfidf.vocabulary_
    print(f'Vocabulary: {len(vocab)} words | Embedding dim: {word_embs.shape[1]}')
    wandb.log({'vocab_size': len(vocab), 'embedding_dim': word_embs.shape[1]})

    # ── evaluate on train ─────────────────────────────────────────────────
    predictions, actuals = [], []
    for _, row in tqdm(train.iterrows(), total=len(train), desc='Train eval'):
        prompt_vec = sentence_vector(row['prompt'], vocab, word_embs)
        sims = {o: cosine_similarity([prompt_vec], [sentence_vector(str(row[o]), vocab, word_embs)])[0][0]
                for o in OPTION_COLS}
        ranked = sorted(sims, key=sims.get, reverse=True)
        predictions.append(ranked[:3])
        actuals.append(row['answer'])

    train_map3 = map_at_k(actuals, predictions)
    print(f'Train MAP@3: {train_map3:.4f}')
    wandb.log({'train/map@3': train_map3})

    # ── predict on test ───────────────────────────────────────────────────
    test_preds = []
    for _, row in tqdm(test.iterrows(), total=len(test), desc='Test predict'):
        prompt_vec = sentence_vector(row['prompt'], vocab, word_embs)
        sims = {o: cosine_similarity([prompt_vec], [sentence_vector(str(row[o]), vocab, word_embs)])[0][0]
                for o in OPTION_COLS}
        ranked = sorted(sims, key=sims.get, reverse=True)
        test_preds.append(ranked[:3])

    make_submission(test['id'].tolist(), test_preds, SUBMISSION_PATH)
    wandb.save(SUBMISSION_PATH)
    wandb.finish()


if __name__ == '__main__':
    run()
