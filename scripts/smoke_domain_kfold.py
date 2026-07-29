"""
CPU smoke test for the domain fusion training step — no transformers/peft/SBERT.
Proves the forward/loss/backward/save-load wiring is correct before Kaggle.

Run: python scripts/smoke_domain_kfold.py   (expect 'SMOKE OK')
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.domain_model import DomainFusionModel


class _FakeOut:
    def __init__(self, h): self.last_hidden_state = h


class _FakeEncoder(nn.Module):
    def __init__(self, vocab=50, hidden=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
    def __call__(self, input_ids=None, attention_mask=None, **kw):
        return _FakeOut(self.emb(input_ids))


def main():
    torch.manual_seed(0)
    K, F_dim, hidden, B = 6, 6 + 384, 16, 3
    model = DomainFusionModel(_FakeEncoder(hidden=hidden), hidden_size=hidden,
                              domain_feat_dim=F_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # one batch of 5 options
    encs = [{'input_ids': torch.randint(0, 50, (B, 8)),
             'attention_mask': torch.ones(B, 8, dtype=torch.long)} for _ in range(5)]
    dom = torch.randn(B, F_dim)
    labels = torch.randint(0, 5, (B,))

    model.train()
    logits = torch.stack([model(input_ids=e['input_ids'],
                                attention_mask=e['attention_mask'],
                                domain_feature=dom) for e in encs], dim=1)
    loss = F.cross_entropy(logits, labels)
    loss.backward(); opt.step()
    assert torch.isfinite(loss)

    # save/load head roundtrip
    os.makedirs('outputs', exist_ok=True)
    model.save_head('outputs/_smoke_head.pt')
    model.load_head('outputs/_smoke_head.pt')
    os.remove('outputs/_smoke_head.pt')
    print('SMOKE OK')


if __name__ == '__main__':
    main()
