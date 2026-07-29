import torch
from src.domain_model import DomainFusionHead


def test_forward_shape_and_grad():
    torch.manual_seed(0)
    head = DomainFusionHead(hidden_size=8, domain_feat_dim=5, proj_dim=4)
    pooled = torch.randn(3, 8, requires_grad=True)
    dom = torch.randn(3, 5)
    out = head(pooled, dom)
    assert out.shape == (3,)
    out.sum().backward()
    assert pooled.grad is not None


def test_deterministic_in_eval():
    torch.manual_seed(0)
    head = DomainFusionHead(hidden_size=8, domain_feat_dim=5, proj_dim=4)
    head.eval()
    pooled = torch.randn(2, 8)
    dom = torch.randn(2, 5)
    with torch.no_grad():
        a = head(pooled, dom)
        b = head(pooled, dom)
    assert torch.allclose(a, b)
