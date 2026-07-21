"""
MAP@3 evaluation metric for MCQ ranking.

Scoring per question:
  correct answer ranked 1st  -> AP = 1.000
  correct answer ranked 2nd  -> AP = 0.500
  correct answer ranked 3rd  -> AP = 0.333
  correct answer not in top 3 -> AP = 0.000

MAP@3 is the mean of AP@3 across all questions.
"""

import numpy as np


OPTION_COLS = ['A', 'B', 'C', 'D', 'E']


def average_precision_at_k(actual: str, predicted: list, k: int = 3) -> float:
    """AP@K for a single question with one correct answer."""
    predicted = predicted[:k]
    score, hits = 0.0, 0
    for i, p in enumerate(predicted, 1):
        if p == actual:
            hits += 1
            score += hits / i
    return score


def map_at_k(actuals: list, predictions: list, k: int = 3) -> float:
    """MAP@K across a list of questions."""
    return float(np.mean([
        average_precision_at_k(a, p, k) for a, p in zip(actuals, predictions)
    ]))
