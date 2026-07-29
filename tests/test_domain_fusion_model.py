import torch
import torch.nn as nn
from src.domain_model import DomainFusionModel


class _FakeOut:
    def __init__(self, h):
        self.last_hidden_state = h


class _FakeEncoder(nn.Module):
    """Stand-in for HF AutoModel: embeds token ids, returns last_hidden_state."""
    def __init__(self, vocab=50, hidden=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)

    def __call__(self, input_ids=None, attention_mask=None, **kw):
        return _FakeOut(self.emb(input_ids))


def _model():
    torch.manual_seed(0)
    return DomainFusionModel(_FakeEncoder(hidden=8), hidden_size=8,
                             domain_feat_dim=5, proj_dim=4)


def test_forward_shape():
    m = _model()
    input_ids = torch.randint(0, 50, (3, 7))
    mask = torch.ones(3, 7, dtype=torch.long)
    dom = torch.randn(3, 5)
    out = m(input_ids=input_ids, attention_mask=mask, domain_feature=dom)
    assert out.shape == (3,)


def test_mask_changes_pooling():
    m = _model()
    m.eval()
    input_ids = torch.randint(1, 50, (1, 6))
    dom = torch.zeros(1, 5)
    full = torch.ones(1, 6, dtype=torch.long)
    half = torch.tensor([[1, 1, 1, 0, 0, 0]])
    with torch.no_grad():
        a = m(input_ids=input_ids, attention_mask=full, domain_feature=dom)
        b = m(input_ids=input_ids, attention_mask=half, domain_feature=dom)
    assert not torch.allclose(a, b)


def test_head_save_load_roundtrip(tmp_path):
    m = _model()
    input_ids = torch.randint(0, 50, (2, 5))
    mask = torch.ones(2, 5, dtype=torch.long)
    dom = torch.randn(2, 5)
    m.eval()
    with torch.no_grad():
        before = m(input_ids=input_ids, attention_mask=mask, domain_feature=dom)
    p = str(tmp_path / "head.pt")
    m.save_head(p)
    m2 = _model()  # different random head init
    m2.base = m.base  # share encoder so only head differs
    m2.load_head(p)
    m2.eval()
    with torch.no_grad():
        after = m2(input_ids=input_ids, attention_mask=mask, domain_feature=dom)
    assert torch.allclose(before, after, atol=1e-6)
