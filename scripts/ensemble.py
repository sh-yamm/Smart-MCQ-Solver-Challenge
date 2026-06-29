"""
M5: Ensemble of LoRA fine-tuned DeBERTa + RAG cross-encoder.

For each option the fine-tuned model produces a logit and the RAG
cross-encoder produces a relevance score.  Both are min-max normalised
per question and blended with a weighted average.

    final_score(opt) = alpha * finetune_score + (1-alpha) * rag_score

alpha is swept on the training set and the best value is used for test.

Usage:
    python scripts/ensemble.py
    python scripts/ensemble.py --alpha 0.6 --top-k 7
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import argparse
import numpy as np
import faiss
import torch
import wandb
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k

FINETUNE_MODEL   = 'outputs/models/deberta-lora'
BASE_MODEL       = 'microsoft/deberta-v3-small'
RETRIEVER_MODEL  = 'all-MiniLM-L6-v2'
RERANKER_MODEL   = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
SUBMISSION_PATH  = 'outputs/submissions/ensemble_submission.csv'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

_PREFIXES = [
    r'^Which of the following is correct\?\s*',
    r'^Select the most accurate option:\s*',
    r'^Identify the correct statement:\s*',
    r'^Pick the best possible answer:\s*',
    r'^Determine the correct option:\s*',
]
_SUFFIX = r'\s+among the listed options\.?\s*$'


def strip_prompt(text: str) -> str:
    for p in _PREFIXES:
        text = re.sub(p, '', text, flags=re.IGNORECASE)
    text = re.sub(_SUFFIX, '', text, flags=re.IGNORECASE)
    return text.strip()


def minmax_norm(scores: dict) -> dict:
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return {o: 0.5 for o in scores}
    return {o: (scores[o] - lo) / (hi - lo) for o in scores}


# ── fine-tuned model scoring ──────────────────────────────────────────────────

def load_finetune(model_dir: str, base_model: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    base = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=1, use_safetensors=True,
    )
    model = PeftModel.from_pretrained(base, model_dir).to(DEVICE)
    model.eval()
    return model, tokenizer


def score_finetune(model, tokenizer, df, desc='Finetune score', batch_size=32):
    """Returns {row_idx: {opt: score}} for each row in df."""
    prompts = [strip_prompt(str(r['prompt'])) for _, r in df.iterrows()]
    all_scores = {o: [] for o in OPTION_COLS}

    for o in OPTION_COLS:
        opts_texts = [str(r[o]) for _, r in df.iterrows()]
        for start in tqdm(range(0, len(prompts), batch_size),
                          desc=f'{desc} [{o}]', leave=False):
            enc = tokenizer(
                prompts[start:start+batch_size],
                opts_texts[start:start+batch_size],
                max_length=256, truncation=True, padding=True, return_tensors='pt',
            )
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            with torch.no_grad():
                logits = model(**enc).logits.squeeze(-1).cpu().tolist()
            if isinstance(logits, float):
                logits = [logits]
            all_scores[o].extend(logits)

    row_scores = []
    for i in range(len(df)):
        raw = {o: all_scores[o][i] for o in OPTION_COLS}
        row_scores.append(minmax_norm(raw))
    return row_scores


# ── RAG cross-encoder scoring ─────────────────────────────────────────────────

def build_faiss_index(embeddings):
    idx = faiss.IndexFlatIP(embeddings.shape[1])
    faiss.normalize_L2(embeddings)
    idx.add(embeddings)
    return idx


def build_context(train, indices):
    lines = []
    for i in indices:
        row = train.iloc[i]
        lines.append(f"Q: {row['prompt']}\nAnswer: {row['answer']}) {row[row['answer']]}")
    return '\n\n'.join(lines)


def score_rag(reranker, train, train_embs, index, df, query_embs,
              top_k: int, desc='RAG score', exclude_self=False):
    """Returns [{opt: score}] for each row in df."""
    row_scores = []
    for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc=desc)):
        emb = query_embs[i].reshape(1, -1).astype('float32')
        _, I = index.search(emb, top_k + 1)
        if exclude_self:
            neighbours = [x for x in I[0] if x != i][:top_k]
        else:
            neighbours = list(I[0])[:top_k]
        context = build_context(train, neighbours)
        aug_prompt = f"{context}\n\nQ: {strip_prompt(str(row['prompt']))}"
        pairs = [(aug_prompt, str(row[o])) for o in OPTION_COLS]
        scores_arr = reranker.predict(pairs)
        raw = {o: float(s) for o, s in zip(OPTION_COLS, scores_arr)}
        row_scores.append(minmax_norm(raw))
    return row_scores


# ── blending + ranking ────────────────────────────────────────────────────────

def blend_and_rank(ft_scores, rag_scores, alpha: float) -> list:
    ranked = []
    for ft, rag in zip(ft_scores, rag_scores):
        combined = {o: alpha * ft[o] + (1 - alpha) * rag[o] for o in OPTION_COLS}
        ranked.append(sorted(OPTION_COLS, key=combined.get, reverse=True))
    return ranked


def evaluate_blend(ft_scores, rag_scores, actuals, alpha: float) -> float:
    ranked = blend_and_rank(ft_scores, rag_scores, alpha)
    return map_at_k(actuals, [r[:3] for r in ranked])


# ── main ──────────────────────────────────────────────────────────────────────

def run(alpha: float = None, top_k: int = 7):
    wandb.init(
        project='23f2002777-t22026',
        name=f'ensemble-ft-rag-k{top_k}',
        config={
            'finetune_model': FINETUNE_MODEL,
            'retriever': RETRIEVER_MODEL,
            'reranker': RERANKER_MODEL,
            'top_k': top_k,
            'type': 'ensemble',
        },
    )

    train = load_train()
    test  = load_test()

    # ── load models ───────────────────────────────────────────────────────
    print('Loading fine-tuned model...')
    ft_model, ft_tok = load_finetune(FINETUNE_MODEL, BASE_MODEL)

    print(f'Loading retriever: {RETRIEVER_MODEL}')
    retriever = SentenceTransformer(RETRIEVER_MODEL)

    print(f'Loading reranker: {RERANKER_MODEL}')
    reranker = CrossEncoder(RERANKER_MODEL)

    # ── build FAISS index over training prompts ───────────────────────────
    train_embs = retriever.encode(
        train['prompt'].tolist(), batch_size=64,
        show_progress_bar=True, normalize_embeddings=True,
    ).astype('float32')
    index = build_faiss_index(train_embs.copy())

    # ── score training set ────────────────────────────────────────────────
    print('Scoring train with fine-tuned model...')
    train_ft = score_finetune(ft_model, ft_tok, train, desc='Train FT')

    print('Scoring train with RAG (exclude self)...')
    train_rag = score_rag(reranker, train, train_embs, index, train,
                          train_embs, top_k, desc='Train RAG', exclude_self=True)

    actuals = train['answer'].tolist()

    # ── sweep alpha on training set ───────────────────────────────────────
    if alpha is None:
        best_alpha, best_map = 0.5, 0.0
        print('\nSweeping alpha on train...')
        for a in np.arange(0.0, 1.01, 0.1):
            m = evaluate_blend(train_ft, train_rag, actuals, round(a, 2))
            print(f'  alpha={a:.1f}  train MAP@3={m:.4f}')
            wandb.log({'sweep/alpha': round(a, 2), 'sweep/train_map3': m})
            if m > best_map:
                best_map, best_alpha = m, round(a, 2)
        print(f'\nBest alpha={best_alpha}  train MAP@3={best_map:.4f}')
        alpha = best_alpha
    else:
        train_map = evaluate_blend(train_ft, train_rag, actuals, alpha)
        print(f'alpha={alpha}  train MAP@3={train_map:.4f}')
        wandb.log({'train/map@3': train_map})

    wandb.log({'best_alpha': alpha})

    # ── score test set ────────────────────────────────────────────────────
    print('\nScoring test with fine-tuned model...')
    test_ft = score_finetune(ft_model, ft_tok, test, desc='Test FT')

    test_embs = retriever.encode(
        test['prompt'].tolist(), batch_size=64,
        show_progress_bar=True, normalize_embeddings=True,
    ).astype('float32')
    faiss.normalize_L2(test_embs)

    print('Scoring test with RAG...')
    test_rag = score_rag(reranker, train, train_embs, index, test,
                         test_embs, top_k, desc='Test RAG', exclude_self=False)

    test_ranked = blend_and_rank(test_ft, test_rag, alpha)
    make_submission(test['id'].tolist(), [r[:3] for r in test_ranked], SUBMISSION_PATH)
    wandb.save(SUBMISSION_PATH)
    print(f'Saved submission -> {SUBMISSION_PATH}')
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--alpha', type=float, default=None,
                        help='Blend weight for fine-tune (0=pure RAG, 1=pure finetune). '
                             'Omit to auto-sweep on train.')
    parser.add_argument('--top-k', type=int, default=7)
    args = parser.parse_args()
    run(args.alpha, args.top_k)
