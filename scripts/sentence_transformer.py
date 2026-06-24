"""
Sentence Transformer semantic similarity pipeline.

Uses a pretrained sentence-transformers model to embed prompts and options
into a shared semantic space, then ranks options by cosine similarity.

Supports swapping in any sentence-transformers compatible model via --model.

Usage:
    python scripts/sentence_transformer.py
    python scripts/sentence_transformer.py --model all-mpnet-base-v2
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import wandb
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k

DEFAULT_MODEL = 'all-MiniLM-L6-v2'


def encode_all(model: SentenceTransformer, df, desc: str = ''):
    """Batch-encode prompt + all 5 options for every row. Returns (prompt_embs, {opt: embs})."""
    n = len(df)
    texts = df['prompt'].tolist()
    for o in OPTION_COLS:
        texts += df[o].astype(str).tolist()

    print(f'Encoding {len(texts)} texts ({desc})...')
    all_embs = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    prompt_embs = all_embs[:n]
    option_embs = {o: all_embs[n * (i + 1): n * (i + 2)] for i, o in enumerate(OPTION_COLS)}
    return prompt_embs, option_embs


def rank_row(prompt_emb, option_embs_row: dict) -> list[str]:
    sims = {o: float(np.dot(prompt_emb, option_embs_row[o])) for o in OPTION_COLS}
    return sorted(sims, key=sims.get, reverse=True)


def run(model_name: str = DEFAULT_MODEL):
    run_name = f'sbert-{model_name.split("/")[-1]}'
    wandb.init(
        project='23f2002777-t22026',
        name=run_name,
        config={'model': model_name, 'type': 'pretrained-sentence-transformer'},
    )

    model = SentenceTransformer(model_name)
    print(f'Model: {model_name}')
    print(f'Embedding dim: {model.get_sentence_embedding_dimension()}')

    train = load_train()
    test = load_test()

    # ── train evaluation ──────────────────────────────────────────────────
    prompt_embs, option_embs = encode_all(model, train, desc='train')

    predictions, actuals = [], []
    for i in tqdm(range(len(train)), desc='Ranking train'):
        opt_row = {o: option_embs[o][i] for o in OPTION_COLS}
        ranked = rank_row(prompt_embs[i], opt_row)
        predictions.append(ranked[:3])
        actuals.append(train.iloc[i]['answer'])

    train_map3 = map_at_k(actuals, predictions)
    print(f'Train MAP@3: {train_map3:.4f}')
    wandb.log({
        'train/map@3': train_map3,
        'embedding_dim': model.get_sentence_embedding_dimension(),
    })

    # ── test predictions ──────────────────────────────────────────────────
    sub_path = f'outputs/submissions/{run_name}_submission.csv'
    test_prompt_embs, test_option_embs = encode_all(model, test, desc='test')

    test_preds = []
    for i in tqdm(range(len(test)), desc='Ranking test'):
        opt_row = {o: test_option_embs[o][i] for o in OPTION_COLS}
        ranked = rank_row(test_prompt_embs[i], opt_row)
        test_preds.append(ranked[:3])

    make_submission(test['id'].tolist(), test_preds, sub_path)
    wandb.save(sub_path)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=DEFAULT_MODEL)
    args = parser.parse_args()
    run(args.model)
