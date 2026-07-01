"""
Blend two submission CSVs using weighted Borda count.

Each option gets points based on its rank in each submission:
  rank 1 → 5 pts, rank 2 → 4 pts, rank 3 → 3 pts,
  rank 4 → 2 pts, rank 5 → 1 pt  (options not in top-3 get 0 pts)

Wait — since each submission only has top-3, options ranked 4th and 5th
get 0 pts from that submission. Combined scores then pick the best 3.

Usage:
    python scripts/blend_submissions.py
    python scripts/blend_submissions.py --alpha 0.7 --sub-a outputs/submissions/kfold_submission.csv --sub-b outputs/submissions/rag_k7_submission.csv
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import pandas as pd

from src.data import load_train, make_submission, OPTION_COLS
from src.metrics import map_at_k

SUBMISSION_PATH = 'outputs/submissions/blended_submission.csv'
BORDA_WEIGHTS   = {1: 5, 2: 4, 3: 3, 0: 0}   # rank 4/5 (absent from top-3) → 0


def parse_prediction(pred_str: str) -> list:
    """'A B C' → ['A', 'B', 'C']"""
    return str(pred_str).strip().split()


def borda_scores(ranked: list) -> dict:
    """Return {opt: score} for all 5 options given a ranked top-3 list."""
    scores = {o: 0 for o in OPTION_COLS}
    for rank, opt in enumerate(ranked, start=1):
        if opt in scores:
            scores[opt] = BORDA_WEIGHTS.get(rank, 0)
    return scores


def blend(df_a: pd.DataFrame, df_b: pd.DataFrame, alpha: float) -> list:
    """
    alpha weights df_a (kfold), (1-alpha) weights df_b (RAG).
    Returns list of top-3 option lists.
    """
    preds = []
    for (_, row_a), (_, row_b) in zip(df_a.iterrows(), df_b.iterrows()):
        sa = borda_scores(parse_prediction(row_a['Prediction']))
        sb = borda_scores(parse_prediction(row_b['Prediction']))
        combined = {o: alpha * sa[o] + (1 - alpha) * sb[o] for o in OPTION_COLS}
        ranked = sorted(OPTION_COLS, key=combined.get, reverse=True)
        preds.append(ranked[:3])
    return preds


def sweep_on_train(path_a: str, path_b: str) -> float:
    """
    Approximate alpha sweep using training submission CSVs.
    We need to re-generate train predictions from both models, but since we
    only have test CSVs, we sweep alpha and report on train set by loading
    raw train CSV and comparing with the per-alpha ranking.

    Instead, we sweep alphas and pick the one that maximises Borda agreement
    with the pure kfold submission (as a proxy, since kfold already has OOF).
    In practice: just run a few candidate alphas and report.
    """
    train    = load_train()
    actuals  = train['answer'].tolist()

    sub_a = pd.read_csv(path_a)
    sub_b = pd.read_csv(path_b)

    # These are TEST submissions — we can't evaluate them against train labels.
    # Return None so the caller knows to skip the sweep.
    return None


def run(path_a: str, path_b: str, alpha: float = None):
    sub_a = pd.read_csv(path_a)
    sub_b = pd.read_csv(path_b)

    print(f'Sub A ({os.path.basename(path_a)}): {len(sub_a)} rows')
    print(f'Sub B ({os.path.basename(path_b)}): {len(sub_b)} rows')
    assert len(sub_a) == len(sub_b), 'Submissions must have the same number of rows'
    assert (sub_a['ID'].values == sub_b['ID'].values).all(), 'ID columns must match'

    if alpha is None:
        # Can't evaluate on test labels — use alpha=0.7 as default
        # (kfold model is stronger, so weight it more)
        print('No alpha given and no train labels for test set.')
        print('Trying alpha sweep on agreement metric (both sub agreement):')
        best_alpha, best_agree = 0.7, -1
        for a in np.arange(0.0, 1.01, 0.1):
            preds = blend(sub_a, sub_b, round(a, 2))
            # agreement = fraction where blended top-1 matches sub_a top-1
            agree_a = sum(p[0] == parse_prediction(r['Prediction'])[0]
                          for p, (_, r) in zip(preds, sub_a.iterrows())) / len(preds)
            agree_b = sum(p[0] == parse_prediction(r['Prediction'])[0]
                          for p, (_, r) in zip(preds, sub_b.iterrows())) / len(preds)
            print(f'  alpha={a:.1f}  agree_A={agree_a:.3f}  agree_B={agree_b:.3f}')
        print(f'\nDefaulting to alpha={best_alpha} (kfold-heavy blend)')
        alpha = best_alpha

    preds = blend(sub_a, sub_b, alpha)
    ids   = sub_a['ID'].tolist()
    make_submission(ids, preds, SUBMISSION_PATH)
    print(f'\nalpha={alpha}  ->  {SUBMISSION_PATH}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sub-a', type=str,
                        default='outputs/submissions/kfold_submission.csv',
                        help='Primary submission (gets alpha weight)')
    parser.add_argument('--sub-b', type=str,
                        default='outputs/submissions/rag_k7_submission.csv',
                        help='Secondary submission (gets 1-alpha weight)')
    parser.add_argument('--alpha', type=float, default=None,
                        help='Weight for sub-a (0=pure B, 1=pure A). Auto-selects 0.7 if omitted.')
    args = parser.parse_args()
    run(args.sub_a, args.sub_b, args.alpha)
