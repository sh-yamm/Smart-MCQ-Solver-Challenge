import numpy as np
import pandas as pd
import torch
from src.domains import DomainPools

import importlib.util, os
spec = importlib.util.spec_from_file_location(
    "domain_kfold",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "domain_kfold.py"))
dk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dk)


class _FakeTok:
    """Minimal tokenizer stub returning fixed-length tensors."""
    def __call__(self, a, b, max_length=384, truncation=True, padding='max_length',
                 return_tensors='pt'):
        n = 6
        return {'input_ids': torch.ones(1, n, dtype=torch.long),
                'attention_mask': torch.ones(1, n, dtype=torch.long)}


def _df():
    return pd.DataFrame({
        'prompt': [f'q{i}' for i in range(6)],
        'A': ['a'] * 6, 'B': ['b'] * 6, 'C': ['c'] * 6, 'D': ['d'] * 6, 'E': ['e'] * 6,
        'answer': ['A', 'B', 'C', 'A', 'B', 'C'],
    })


def test_build_domain_feature_concat():
    soft = np.array([0.2, 0.8], dtype='float32')
    emb = np.ones(384, dtype='float32')
    feat = dk.build_domain_feature(soft, emb)
    assert feat.shape == (386,)
    assert feat.dtype == np.float32


def test_dataset_item_shapes_and_collate():
    df = _df()
    embs = np.random.default_rng(0).normal(size=(6, 384)).astype('float32')
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    domains = np.array([0, 0, 0, 1, 1, 1])
    soft = np.random.default_rng(1).random((6, 2)).astype('float32')
    soft /= soft.sum(axis=1, keepdims=True)
    feats = np.stack([dk.build_domain_feature(soft[i], embs[i]) for i in range(6)])
    pools = DomainPools(embs, domains)

    ds = dk.DomainMCQDataset(df, _FakeTok(), feats, embs, domains, pools,
                             max_length=6, aug_factor=1, hard_negs=None,
                             domain_negatives=True, inject_context=True, context_k=1)
    encs, dom_feat, label = ds[0]
    assert len(encs) == 5
    assert dom_feat.shape == (386,)
    assert isinstance(label.item(), int)

    batch = dk.domain_collate([ds[0], ds[1]])
    stacked_encs, dom_feats, labels = batch
    assert len(stacked_encs) == 5
    assert stacked_encs[0]['input_ids'].shape == (2, 6)
    assert dom_feats.shape == (2, 386)
    assert labels.shape == (2,)
