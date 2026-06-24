import string
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.data import OPTION_COLS


def clean_text(text: str) -> str:
    """Lowercase and strip punctuation."""
    t = str(text).lower()
    return t.translate(str.maketrans('', '', string.punctuation))


def remove_stopwords(words: list[str]) -> list[str]:
    return [w for w in words if w not in ENGLISH_STOP_WORDS]


def build_combined_corpus(df: pd.DataFrame) -> list[str]:
    """One document per row: prompt + all five options concatenated."""
    return [
        ' '.join([str(row['prompt'])] + [str(row[o]) for o in OPTION_COLS])
        for _, row in df.iterrows()
    ]
