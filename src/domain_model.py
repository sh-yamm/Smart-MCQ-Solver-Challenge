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
