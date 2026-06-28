"""
Cross-encoder reranker for MCQ.

Unlike bi-encoders (SBERT), a cross-encoder sees the prompt and option
together in a single forward pass, allowing full attention between them.
This produces much better relevance scores at the cost of speed.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2

Usage:
    python scripts/cross_encoder.py
    python scripts/cross_encoder.py --model cross-encoder/nli-deberta-v3-small
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import wandb
from sentence_transformers.cross_encoder import CrossEncoder
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k

DEFAULT_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'


def rank_options(model: CrossEncoder, prompt: str, row) -> list[str]:
    pairs = [(prompt, str(row[o])) for o in OPTION_COLS]
    scores = model.predict(pairs)
    return [o for o, _ in sorted(zip(OPTION_COLS, scores), key=lambda x: x[1], reverse=True)]


def run(model_name: str = DEFAULT_MODEL):
    run_name = f'cross-encoder-{model_name.split("/")[-1]}'
    wandb.init(
        project='23f2002777-t22026',
        name=run_name,
        config={'model': model_name, 'type': 'cross-encoder'},
    )

    print(f'Loading cross-encoder: {model_name}')
    model = CrossEncoder(model_name)

    train = load_train()
    test = load_test()

    # ── evaluate on train ─────────────────────────────────────────────────
    predictions, actuals = [], []
    for _, row in tqdm(train.iterrows(), total=len(train), desc='Train eval'):
        ranked = rank_options(model, str(row['prompt']), row)
        predictions.append(ranked[:3])
        actuals.append(row['answer'])

    train_map3 = map_at_k(actuals, predictions)
    print(f'Train MAP@3: {train_map3:.4f}')
    wandb.log({'train/map@3': train_map3, 'model': model_name})

    # ── predict on test ───────────────────────────────────────────────────
    sub_path = f'outputs/submissions/{run_name}_submission.csv'
    test_preds = []
    for _, row in tqdm(test.iterrows(), total=len(test), desc='Test predict'):
        ranked = rank_options(model, str(row['prompt']), row)
        test_preds.append(ranked[:3])

    make_submission(test['id'].tolist(), test_preds, sub_path)
    wandb.save(sub_path)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=DEFAULT_MODEL)
    args = parser.parse_args()
    run(args.model)
