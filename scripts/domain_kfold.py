"""
Domain-aware k-fold LoRA DeBERTa pipeline.

Fork of scripts/kfold_ensemble.py that adds (a) soft domain-embedding fusion
and (b) domain-scoped retrieval (same-domain hard negatives + same-domain Q&A
context injection). Heavy deps (sentence_transformers, peft) are imported lazily
inside run()/training helpers so the data layer is unit-testable on CPU.

Usage (Kaggle GPU):
    python scripts/domain_kfold.py --n-domains 6
    python scripts/domain_kfold.py --no-fusion --global-negatives --no-context
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import random
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import OPTION_COLS
from src.domains import DomainPools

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


def clean_and_dedup(df):
    df = df.copy()
    df['prompt'] = df['prompt'].apply(strip_prompt)
    before = len(df)
    df = df.drop_duplicates(subset='prompt', keep='first').reset_index(drop=True)
    print(f'Dedup: {before} -> {len(df)} rows')
    return df


def build_domain_feature(soft_row: np.ndarray, emb_row: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(soft_row, dtype='float32'),
                           np.asarray(emb_row, dtype='float32')]).astype('float32')


def build_context(df, indices) -> str:
    lines = []
    for idx in indices:
        row = df.iloc[idx]
        lines.append(f"Q: {row['prompt']}\nAnswer: {row['answer']}) {row[row['answer']]}")
    return '\n\n'.join(lines)


class DomainMCQDataset(Dataset):
    def __init__(self, df, tokenizer, domain_feats, embs, domains, pools,
                 max_length: int = 384, aug_factor: int = 1, hard_negs=None,
                 domain_negatives: bool = True, inject_context: bool = True,
                 context_k: int = 2, seed: int = 42):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.items = []       # list of (prompt_text, [5 option texts])
        self.dom_feats = []   # list of (F,) float32
        self.labels = []
        rng = random.Random(seed)
        df_list = list(df.iterrows())

        for aug_i in range(aug_factor):
            for q_idx, (_, row) in enumerate(df_list):
                prompt = str(row['prompt'])
                if inject_context:
                    nbrs = pools.retrieve(embs[q_idx], int(domains[q_idx]),
                                          k=context_k, exclude_idx=q_idx)
                    ctx = build_context(df, nbrs)
                    if ctx:
                        prompt = f"{ctx}\n\nQ: {prompt}"

                correct_text = str(row[row['answer']])
                wrong_texts = [str(row[o]) for o in OPTION_COLS if o != row['answer']]
                if aug_i > 0 and hard_negs is not None and hard_negs[q_idx]:
                    pool = hard_negs[q_idx]
                    n_hrd = min(2, len(pool))
                    hrd = rng.sample(pool, n_hrd)
                    easy = rng.sample(wrong_texts, 4 - n_hrd)
                    negs = easy + hrd
                else:
                    negs = wrong_texts[:]

                option_texts = [correct_text] + negs
                rng.shuffle(option_texts)
                correct_idx = option_texts.index(correct_text)

                self.items.append((prompt, option_texts))
                self.dom_feats.append(np.asarray(domain_feats[q_idx], dtype='float32'))
                self.labels.append(correct_idx)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        prompt, option_texts = self.items[idx]
        encs = []
        for opt in option_texts:
            enc = self.tokenizer(prompt, opt, max_length=self.max_length,
                                 truncation=True, padding='max_length',
                                 return_tensors='pt')
            encs.append({k: v.squeeze(0) for k, v in enc.items()})
        dom_feat = torch.tensor(self.dom_feats[idx], dtype=torch.float32)
        return encs, dom_feat, torch.tensor(self.labels[idx], dtype=torch.long)


def domain_collate(batch):
    all_encs, dom_feats, labels = zip(*batch)
    n_opts = len(all_encs[0])
    stacked = []
    for opt_i in range(n_opts):
        stacked.append({
            k: torch.stack([q[opt_i][k] for q in all_encs])
            for k in all_encs[0][opt_i]
        })
    return stacked, torch.stack(dom_feats), torch.stack(labels)
