import torch
import torch.nn as nn
from src.domain_model import DomainAdditiveModel


class _FakeSeqOut:
    def __init__(self, logits):
        self.logits = logits


class _FakeSeqCls(nn.Module):
    """Stand-in for AutoModelForSequenceClassification(num_labels=1)."""
    def __init__(self, vocab=50):
        super().__init__()
        self.emb = nn.Embedding(vocab, 1)

    def __call__(self, input_ids=None, attention_mask=None, **kw):
        # (B, T, 1) -> (B, 1) scalar logit per sequence
        return _FakeSeqOut(self.emb(input_ids).sum(dim=1))


def _model():
    torch.manual_seed(0)
    return DomainAdditiveModel(_FakeSeqCls(), domain_feat_dim=5, proj_dim=4)


def test_forward_shape():
    m = _model()
    input_ids = torch.randint(0, 50, (3, 7))
    mask = torch.ones(3, 7, dtype=torch.long)
    dom = torch.randn(3, 5)
    out = m(input_ids=input_ids, attention_mask=mask, domain_feature=dom)
    assert out.shape == (3,)


def test_starts_at_baseline_due_to_zero_init():
    m = _model()
    m.eval()
    input_ids = torch.randint(0, 50, (4, 6))
    mask = torch.ones(4, 6, dtype=torch.long)
    dom = torch.randn(4, 5)
    with torch.no_grad():
        out = m(input_ids=input_ids, attention_mask=mask, domain_feature=dom)
        base = m.base(input_ids=input_ids, attention_mask=mask).logits.squeeze(-1)
    # zero-init domain head -> output equals base logit at init, for any domain feat
    assert torch.allclose(out, base, atol=1e-6)


def test_domain_head_can_learn_nonzero():
    m = _model()
    # after a gradient step the head should be able to move off zero
    opt = torch.optim.SGD(m.parameters(), lr=1.0)
    dom = torch.randn(4, 5)
    input_ids = torch.randint(0, 50, (4, 6))
    mask = torch.ones(4, 6, dtype=torch.long)
    out = m(input_ids=input_ids, attention_mask=mask, domain_feature=dom)
    out.sum().backward()
    opt.step()
    last = m.domain_head[-1].weight
    assert last.abs().sum().item() > 0


def test_head_save_load_roundtrip(tmp_path):
    m = _model()
    # perturb head so it is not all zeros
    with torch.no_grad():
        for p in m.domain_head.parameters():
            p.add_(torch.randn_like(p))
    input_ids = torch.randint(0, 50, (2, 5))
    mask = torch.ones(2, 5, dtype=torch.long)
    dom = torch.randn(2, 5)
    m.eval()
    with torch.no_grad():
        before = m(input_ids=input_ids, attention_mask=mask, domain_feature=dom)
    p = str(tmp_path / "dhead.pt")
    m.save_head(p)
    m2 = _model()
    m2.base = m.base
    m2.load_head(p)
    m2.eval()
    with torch.no_grad():
        after = m2(input_ids=input_ids, attention_mask=mask, domain_feature=dom)
    assert torch.allclose(before, after, atol=1e-6)
