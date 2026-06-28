"""
RAG (Retrieval-Augmented Generation) pipeline for MCQ.

Pipeline:
  1. Encode all training prompts with SBERT → FAISS index
  2. For each query, retrieve K most similar training questions + their answers
  3. Prepend retrieved examples as few-shot context to the prompt
  4. Score each option with a cross-encoder on (context+prompt, option)

This grounds the model in similar seen examples, helping it reason about
what kind of answer is expected for this question type.

Usage:
    python scripts/rag_pipeline.py
    python scripts/rag_pipeline.py --top-k 3
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import faiss
import wandb
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k

RETRIEVER_MODEL = 'all-MiniLM-L6-v2'
RERANKER_MODEL  = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
SUBMISSION_PATH = 'outputs/submissions/rag_k{k}_submission.csv'


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)          # inner product = cosine sim on unit vecs
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index


def build_context(train, indices: np.ndarray) -> str:
    """Format retrieved training examples as few-shot context."""
    lines = []
    for idx in indices:
        row = train.iloc[idx]
        lines.append(f"Q: {row['prompt']}\nAnswer: {row['answer']}) {row[row['answer']]}")
    return '\n\n'.join(lines)


def run(top_k: int = 3):
    wandb.init(
        project='23f2002777-t22026',
        name=f'rag-k{top_k}',
        config={
            'retriever': RETRIEVER_MODEL,
            'reranker': RERANKER_MODEL,
            'top_k': top_k,
            'type': 'rag',
        },
    )

    train = load_train()
    test = load_test()

    # ── build FAISS index over training prompts ────────────────────────────
    print(f'Building retriever: {RETRIEVER_MODEL}')
    retriever = SentenceTransformer(RETRIEVER_MODEL)
    train_embs = retriever.encode(
        train['prompt'].tolist(), batch_size=64,
        show_progress_bar=True, normalize_embeddings=True,
    ).astype('float32')

    index = build_faiss_index(train_embs)
    print(f'FAISS index built: {index.ntotal} vectors (dim={train_embs.shape[1]})')
    wandb.log({'index_size': index.ntotal, 'top_k': top_k})

    # ── cross-encoder reranker ────────────────────────────────────────────
    print(f'Loading reranker: {RERANKER_MODEL}')
    reranker = CrossEncoder(RERANKER_MODEL)

    def predict_row(row, prompt_emb, exclude_idx: int = -1):
        # fetch top_k + 1 to have room to drop self when evaluating on train
        _, I = index.search(prompt_emb.reshape(1, -1).astype('float32'), top_k + 1)
        neighbours = [idx for idx in I[0] if idx != exclude_idx][:top_k]
        context = build_context(train, neighbours)
        augmented_prompt = f"{context}\n\nQ: {row['prompt']}"

        pairs = [(augmented_prompt, str(row[o])) for o in OPTION_COLS]
        scores = reranker.predict(pairs)
        return [o for o, _ in sorted(zip(OPTION_COLS, scores), key=lambda x: x[1], reverse=True)]

    # ── evaluate on train (exclude self from retrieved neighbours) ────────
    predictions, actuals = [], []
    for i, (_, row) in enumerate(tqdm(train.iterrows(), total=len(train), desc='Train eval')):
        ranked = predict_row(row, train_embs[i], exclude_idx=i)
        predictions.append(ranked[:3])
        actuals.append(row['answer'])

    train_map3 = map_at_k(actuals, predictions)
    print(f'Train MAP@3: {train_map3:.4f}')
    wandb.log({'train/map@3': train_map3})

    # ── predict on test ───────────────────────────────────────────────────
    test_embs = retriever.encode(
        test['prompt'].tolist(), batch_size=64,
        show_progress_bar=True, normalize_embeddings=True,
    ).astype('float32')
    faiss.normalize_L2(test_embs)

    test_preds = []
    for i, (_, row) in enumerate(tqdm(test.iterrows(), total=len(test), desc='Test predict')):
        ranked = predict_row(row, test_embs[i])
        test_preds.append(ranked[:3])

    sub_path = SUBMISSION_PATH.format(k=top_k)
    make_submission(test['id'].tolist(), test_preds, sub_path)
    wandb.save(sub_path)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--top-k', type=int, default=3)
    args = parser.parse_args()
    run(args.top_k)
