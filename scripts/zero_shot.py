"""
Zero-shot MCQ classification using a pretrained NLI model.

Treats each (prompt, option) pair as a hypothesis-premise pair and uses
an NLI (Natural Language Inference) model to score entailment.
Options ranked by entailment score — no fine-tuning required.

Model used: cross-encoder/nli-deberta-v3-small (fast, strong NLI model)

Usage:
    python scripts/zero_shot.py
    python scripts/zero_shot.py --model cross-encoder/nli-deberta-v3-xsmall
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import wandb
from transformers import pipeline
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k

DEFAULT_MODEL = 'cross-encoder/nli-deberta-v3-small'
SUBMISSION_PATH = 'outputs/submissions/zero_shot_submission.csv'


def score_option(classifier, prompt: str, option: str) -> float:
    """Return entailment score for (prompt → option) pair."""
    result = classifier(prompt, candidate_labels=[option], multi_label=False)
    return result['scores'][0]


def run(model_name: str = DEFAULT_MODEL):
    wandb.init(
        project='23f2002777-t22026',
        name=f'zero-shot-{model_name.split("/")[-1]}',
        config={'model': model_name, 'type': 'zero-shot-nli'},
    )

    print(f'Loading NLI classifier: {model_name}')
    classifier = pipeline('zero-shot-classification', model=model_name)

    train = load_train()
    test = load_test()

    # ── evaluate on train (subset for speed) ─────────────────────────────
    predictions, actuals = [], []
    for _, row in tqdm(train.iterrows(), total=len(train), desc='Train eval'):
        scores = {}
        for o in OPTION_COLS:
            scores[o] = score_option(classifier, str(row['prompt']), str(row[o]))
        ranked = sorted(scores, key=scores.get, reverse=True)
        predictions.append(ranked[:3])
        actuals.append(row['answer'])

    train_map3 = map_at_k(actuals, predictions)
    print(f'Train MAP@3: {train_map3:.4f}')
    wandb.log({'train/map@3': train_map3})

    # ── test predictions ──────────────────────────────────────────────────
    test_preds = []
    for _, row in tqdm(test.iterrows(), total=len(test), desc='Test predict'):
        scores = {}
        for o in OPTION_COLS:
            scores[o] = score_option(classifier, str(row['prompt']), str(row[o]))
        ranked = sorted(scores, key=scores.get, reverse=True)
        test_preds.append(ranked[:3])

    make_submission(test['id'].tolist(), test_preds, SUBMISSION_PATH)
    wandb.save(SUBMISSION_PATH)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=DEFAULT_MODEL)
    args = parser.parse_args()
    run(args.model)
