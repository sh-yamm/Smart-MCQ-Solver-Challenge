import os
import pandas as pd

OPTION_COLS = ['A', 'B', 'C', 'D', 'E']
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


def load_train() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))


def load_test() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))


def make_submission(ids, predictions: list[list[str]], path: str) -> pd.DataFrame:
    """Save ranked predictions to a CSV in Kaggle submission format."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame({
        'ID': ids,
        'Prediction': [' '.join(p[:3]) for p in predictions],
    })
    df.to_csv(path, index=False)
    print(f'Saved {len(df)} rows -> {path}')
    return df
