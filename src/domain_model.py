"""
Custom domain-fusion model for MCQ scoring.

A text encoder (HF AutoModel, optionally LoRA-wrapped on Kaggle) produces a
pooled representation of "(context+)prompt [SEP] option"; the DomainFusionHead
concatenates that with a per-question domain feature (soft membership + full
SBERT embedding) and scores the option. transformers/peft are imported lazily
by callers (the script), never here, so this module imports on CPU-only boxes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DomainFusionHead(nn.Module):
    def __init__(self, hidden_size: int, domain_feat_dim: int,
                 proj_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(domain_feat_dim, proj_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size + proj_dim, 1)

    def forward(self, pooled: torch.Tensor, domain_feature: torch.Tensor) -> torch.Tensor:
        dom = F.gelu(self.proj(domain_feature))
        fused = torch.cat([pooled, dom], dim=-1)
        fused = self.drop(fused)
        return self.classifier(fused).squeeze(-1)


class DomainFusionModel(nn.Module):
    def __init__(self, base_model, hidden_size: int, domain_feat_dim: int,
                 proj_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.base = base_model
        self.head = DomainFusionHead(hidden_size, domain_feat_dim, proj_dim, dropout)

    def _mean_pool(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        return summed / counts

    def forward(self, input_ids, attention_mask, domain_feature):
        out = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._mean_pool(out.last_hidden_state, attention_mask)
        return self.head(pooled, domain_feature)

    def save_head(self, path: str) -> None:
        torch.save(self.head.state_dict(), path)

    def load_head(self, path: str) -> None:
        self.head.load_state_dict(torch.load(path, map_location='cpu'))
