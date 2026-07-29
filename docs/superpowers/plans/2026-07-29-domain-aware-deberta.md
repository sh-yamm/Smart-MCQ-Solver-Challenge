# Domain-Aware DeBERTa Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a domain-aware variant of the winning k-fold LoRA DeBERTa pipeline — soft domain-embedding fusion plus domain-scoped retrieval — measured against the 0.75477 baseline via out-of-fold (OOF) MAP@3.

**Architecture:** New modules only; the winning `scripts/kfold_ensemble.py` is left untouched. `src/domains.py` builds unsupervised domain prototypes (SBERT + KMeans) and per-domain retrieval pools. `src/domain_model.py` holds a custom fusion model (AutoModel encoder + mean-pool + fusion head that concatenates the pooled text vector with a domain feature). `scripts/domain_kfold.py` orchestrates the 5-fold training with ablation flags. Every unit uses dependency injection so it is unit-testable locally on CPU without `sentence_transformers` or `peft` (which are only available on Kaggle).

**Tech Stack:** Python, PyTorch (CPU local / CUDA Kaggle), Transformers, PEFT (Kaggle), scikit-learn (KMeans), NumPy, sentence-transformers (Kaggle), pytest.

## Global Constraints

- Preserve all winning ingredients: boilerplate strip + dedup (2000→940), 5-fold `KFold(shuffle=True, random_state=42)`, LoRA `r=16, alpha=32`, targets `['query_proj','key_proj','value_proj']`, cross-entropy ranking loss over 5 options, R-Drop (default `alpha=0.5`), `aug_factor=3`, raw-logit averaging across folds.
- Do **not** modify `scripts/kfold_ensemble.py` or `scripts/rag_pipeline.py`.
- No local GPU: units must be CPU-testable with dependency injection. `sentence_transformers`, `peft` imported **lazily** (inside functions), never at module top level, so local imports of the modules succeed.
- Option columns are `OPTION_COLS = ['A','B','C','D','E']` from `src.data`.
- Metric is `map_at_k(actuals, predictions, k=3)` from `src.metrics`.
- Domain feature dimension `F = n_domains + 384` (soft membership ⊕ full SBERT embedding). SBERT is `all-MiniLM-L6-v2` (384-d).
- Prototypes/pools fit **once** on all deduped training prompts (label-free), cached, reused across folds and test. Retrieval always self-excludes the query.
- Submission format via `make_submission(ids, predictions, path)` from `src.data`.

---

### Task 1: Test scaffolding & dependencies

**Files:**
- Modify: `requirements.txt`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `pytest.ini`

**Interfaces:**
- Consumes: nothing.
- Produces: a working `pytest` setup where `import src.*` resolves from the repo root.

- [ ] **Step 1: Add pytest to requirements**

Append to `requirements.txt`:
```
pytest>=7.0
```

- [ ] **Step 2: Install pytest**

Run: `python -m pip install "pytest>=7.0"`
Expected: pytest installs successfully.

- [ ] **Step 3: Create test package marker**

Create `tests/__init__.py` (empty file).

- [ ] **Step 4: Create conftest to put repo root on sys.path**

Create `tests/conftest.py`:
```python
import os
import sys

# Ensure the repo root is importable as `src.*` during tests.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

- [ ] **Step 5: Create pytest config**

Create `pytest.ini`:
```ini
[pytest]
testpaths = tests
python_files = test_*.py
addopts = -q
```

- [ ] **Step 6: Verify pytest collects with no tests**

Run: `python -m pytest`
Expected: "no tests ran" (exit code 5) — collection works, no errors.

- [ ] **Step 7: Commit**

```bash
git add requirements.txt tests/__init__.py tests/conftest.py pytest.ini
git commit -m "test: add pytest scaffolding for domain-aware pipeline"
```

---

### Task 2: Domain prototypes & soft membership (`DomainModel`)

**Files:**
- Create: `src/domains.py`
- Test: `tests/test_domains_model.py`

**Interfaces:**
- Consumes: NumPy, scikit-learn `KMeans`.
- Produces:
  - `encode_prompts(prompts: list[str], model_name: str = 'all-MiniLM-L6-v2', batch_size: int = 64) -> np.ndarray` — returns `(N, 384)` L2-normalised float32; imports `sentence_transformers` lazily.
  - `class DomainModel`:
    - `__init__(self, n_domains: int = 6, random_state: int = 42, temperature: float = 1.0)`
    - `fit_from_embeddings(self, embs: np.ndarray) -> 'DomainModel'` — fits KMeans, stores `self.centroids` `(K, D)`, `self.n_domains`.
    - `fit(self, prompts: list[str], encoder=encode_prompts) -> 'DomainModel'`
    - `soft_membership(self, embs: np.ndarray) -> np.ndarray` — `(N, K)`, rows sum to 1, `softmax(-dist/temperature)`.
    - `top_domain(self, embs: np.ndarray) -> np.ndarray` — `(N,)` int = argmax of soft membership.
    - `save(self, path: str) -> None` / `load(path: str) -> 'DomainModel'` (classmethod).

- [ ] **Step 1: Write the failing test**

Create `tests/test_domains_model.py`:
```python
import numpy as np
from src.domains import DomainModel


def _blobs():
    rng = np.random.default_rng(0)
    a = rng.normal(loc=[5, 0, 0], scale=0.1, size=(30, 3))
    b = rng.normal(loc=[0, 5, 0], scale=0.1, size=(30, 3))
    c = rng.normal(loc=[0, 0, 5], scale=0.1, size=(30, 3))
    return np.vstack([a, b, c]).astype('float32')


def test_fit_and_top_domain_recovers_clusters():
    embs = _blobs()
    dm = DomainModel(n_domains=3, random_state=0).fit_from_embeddings(embs)
    top = dm.top_domain(embs)
    # each 30-block should share one label
    assert len(set(top[:30])) == 1
    assert len(set(top[30:60])) == 1
    assert len(set(top[60:])) == 1
    assert len({top[0], top[30], top[60]}) == 3


def test_soft_membership_is_distribution():
    embs = _blobs()
    dm = DomainModel(n_domains=3, random_state=0).fit_from_embeddings(embs)
    soft = dm.soft_membership(embs)
    assert soft.shape == (90, 3)
    assert np.allclose(soft.sum(axis=1), 1.0, atol=1e-5)
    assert (soft >= 0).all()


def test_save_load_roundtrip(tmp_path):
    embs = _blobs()
    dm = DomainModel(n_domains=3, random_state=0).fit_from_embeddings(embs)
    p = str(tmp_path / "dm.npz")
    dm.save(p)
    dm2 = DomainModel.load(p)
    assert dm2.n_domains == 3
    assert np.allclose(dm.centroids, dm2.centroids)
    assert np.array_equal(dm.top_domain(embs), dm2.top_domain(embs))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_domains_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.domains'` (or ImportError).

- [ ] **Step 3: Write minimal implementation**

Create `src/domains.py`:
```python
"""
Unsupervised domain prototypes for the MCQ dataset.

SBERT-encode prompts, cluster with KMeans, expose a SOFT membership
distribution over clusters (no hard label, no dimensionality reduction).
sentence_transformers is imported lazily so this module imports on CPU
machines without it installed (encoding runs on Kaggle).
"""

import json
import numpy as np
from sklearn.cluster import KMeans

DEFAULT_SBERT = 'all-MiniLM-L6-v2'
EMB_DIM = 384


def encode_prompts(prompts, model_name: str = DEFAULT_SBERT, batch_size: int = 64) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    embs = model.encode(
        list(prompts), batch_size=batch_size,
        show_progress_bar=False, normalize_embeddings=True,
    )
    return np.asarray(embs, dtype='float32')


class DomainModel:
    def __init__(self, n_domains: int = 6, random_state: int = 42, temperature: float = 1.0):
        self.n_domains = n_domains
        self.random_state = random_state
        self.temperature = temperature
        self.centroids = None  # (K, D)

    def fit_from_embeddings(self, embs: np.ndarray) -> 'DomainModel':
        km = KMeans(n_clusters=self.n_domains, random_state=self.random_state, n_init=10)
        km.fit(np.asarray(embs, dtype='float32'))
        self.centroids = km.cluster_centers_.astype('float32')
        return self

    def fit(self, prompts, encoder=encode_prompts) -> 'DomainModel':
        return self.fit_from_embeddings(encoder(prompts))

    def _distances(self, embs: np.ndarray) -> np.ndarray:
        embs = np.asarray(embs, dtype='float32')
        # (N, K) Euclidean distance to each centroid
        diff = embs[:, None, :] - self.centroids[None, :, :]
        return np.linalg.norm(diff, axis=2)

    def soft_membership(self, embs: np.ndarray) -> np.ndarray:
        d = self._distances(embs)
        logits = -d / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def top_domain(self, embs: np.ndarray) -> np.ndarray:
        return self.soft_membership(embs).argmax(axis=1).astype(int)

    def save(self, path: str) -> None:
        np.savez(path, centroids=self.centroids,
                 config=json.dumps({'n_domains': self.n_domains,
                                     'random_state': self.random_state,
                                     'temperature': self.temperature}))

    @classmethod
    def load(cls, path: str) -> 'DomainModel':
        data = np.load(path, allow_pickle=True)
        cfg = json.loads(str(data['config']))
        dm = cls(n_domains=cfg['n_domains'], random_state=cfg['random_state'],
                 temperature=cfg['temperature'])
        dm.centroids = data['centroids'].astype('float32')
        return dm
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_domains_model.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/domains.py tests/test_domains_model.py
git commit -m "feat: add DomainModel (SBERT+KMeans soft membership)"
```

---

### Task 3: Per-domain retrieval pools (`DomainPools`)

**Files:**
- Modify: `src/domains.py`
- Test: `tests/test_domain_pools.py`

**Interfaces:**
- Consumes: `DomainModel.top_domain` output (per-item int domain), NumPy.
- Produces:
  - `class DomainPools`:
    - `__init__(self, embs: np.ndarray, domains: np.ndarray)` — stores normalised embs `(N, D)` and per-domain member index arrays.
    - `retrieve(self, query_emb: np.ndarray, query_domain: int, k: int, exclude_idx: int = -1) -> list[int]` — top-k **same-domain** global indices by cosine similarity, self excluded; if the same-domain pool has fewer than `k + 1` eligible members, falls back to global top-k.

- [ ] **Step 1: Write the failing test**

Create `tests/test_domain_pools.py`:
```python
import numpy as np
from src.domains import DomainPools


def _setup():
    # 3 domains, 4 items each; embeddings clearly separated & normalised
    base = np.eye(3, dtype='float32')
    embs, domains = [], []
    rng = np.random.default_rng(1)
    for d in range(3):
        for _ in range(4):
            v = base[d] + rng.normal(scale=0.01, size=3).astype('float32')
            v /= np.linalg.norm(v)
            embs.append(v)
            domains.append(d)
    return np.array(embs, dtype='float32'), np.array(domains)


def test_retrieve_returns_same_domain_and_excludes_self():
    embs, domains = _setup()
    pools = DomainPools(embs, domains)
    got = pools.retrieve(embs[0], query_domain=0, k=2, exclude_idx=0)
    assert 0 not in got
    assert all(domains[i] == 0 for i in got)
    assert len(got) == 2


def test_retrieve_falls_back_to_global_when_pool_too_small():
    embs, domains = _setup()
    # domain 2 has 4 members; ask for k=10 -> must fall back to global
    pools = DomainPools(embs, domains)
    got = pools.retrieve(embs[8], query_domain=2, k=10, exclude_idx=8)
    assert 8 not in got
    assert len(got) == 10  # pulled from the full set of 11 others
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_domain_pools.py -v`
Expected: FAIL with `ImportError: cannot import name 'DomainPools'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/domains.py`:
```python
class DomainPools:
    """Same-domain nearest-neighbour retrieval over cached embeddings.

    Uses plain NumPy cosine similarity (embeddings are unit-normalised),
    which is trivial at ~940 rows and avoids a FAISS dependency in tests.
    """

    def __init__(self, embs: np.ndarray, domains: np.ndarray):
        self.embs = np.asarray(embs, dtype='float32')
        self.domains = np.asarray(domains).astype(int)
        self.members = {
            d: np.where(self.domains == d)[0]
            for d in np.unique(self.domains)
        }

    def _topk(self, query_emb: np.ndarray, candidate_idx: np.ndarray,
              k: int, exclude_idx: int) -> list:
        cand = candidate_idx[candidate_idx != exclude_idx]
        if len(cand) == 0:
            return []
        sims = self.embs[cand] @ np.asarray(query_emb, dtype='float32')
        order = np.argsort(-sims)
        return [int(cand[i]) for i in order[:k]]

    def retrieve(self, query_emb: np.ndarray, query_domain: int,
                 k: int, exclude_idx: int = -1) -> list:
        pool = self.members.get(int(query_domain), np.array([], dtype=int))
        eligible = pool[pool != exclude_idx]
        if len(eligible) < k + 1:
            all_idx = np.arange(len(self.embs))
            return self._topk(query_emb, all_idx, k, exclude_idx)
        return self._topk(query_emb, pool, k, exclude_idx)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_domain_pools.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/domains.py tests/test_domain_pools.py
git commit -m "feat: add DomainPools same-domain retrieval with global fallback"
```

---

### Task 4: Fusion head (`DomainFusionHead`)

**Files:**
- Create: `src/domain_model.py`
- Test: `tests/test_domain_fusion_head.py`

**Interfaces:**
- Consumes: PyTorch.
- Produces:
  - `class DomainFusionHead(nn.Module)`:
    - `__init__(self, hidden_size: int, domain_feat_dim: int, proj_dim: int = 128, dropout: float = 0.1)`
    - `forward(self, pooled: Tensor, domain_feature: Tensor) -> Tensor` — `pooled` `(B, hidden_size)`, `domain_feature` `(B, domain_feat_dim)`; returns `(B,)` scalar score per row. Projects domain feature via `Linear→GELU`, concatenates with pooled, applies dropout, and a final `Linear(hidden_size+proj_dim, 1)`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_domain_fusion_head.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_domain_fusion_head.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.domain_model'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/domain_model.py`:
```python
"""
Custom domain-fusion model for MCQ scoring.

A text encoder (HF AutoModel, optionally LoRA-wrapped on Kaggle) produces a
pooled representation of "(context+)prompt [SEP] option"; the DomainFusionHead
concatenates that with a per-question domain feature (soft membership ⊕ full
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_domain_fusion_head.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/domain_model.py tests/test_domain_fusion_head.py
git commit -m "feat: add DomainFusionHead"
```

---

### Task 5: Fusion model wrapper (`DomainFusionModel`)

**Files:**
- Modify: `src/domain_model.py`
- Test: `tests/test_domain_fusion_model.py`

**Interfaces:**
- Consumes: `DomainFusionHead`, a base encoder object whose `__call__(input_ids=..., attention_mask=...)` returns an object with `.last_hidden_state` `(B, T, H)`.
- Produces:
  - `class DomainFusionModel(nn.Module)`:
    - `__init__(self, base_model, hidden_size: int, domain_feat_dim: int, proj_dim: int = 128, dropout: float = 0.1)`
    - `forward(self, input_ids, attention_mask, domain_feature) -> Tensor` — mean-pools `last_hidden_state` with the attention mask, runs the head, returns `(B,)` score.
    - `save_head(self, path: str) -> None` / `load_head(self, path: str) -> None` — persist/restore only the fusion head + projection weights (the LoRA adapter is saved separately by the script via PEFT).

- [ ] **Step 1: Write the failing test**

Create `tests/test_domain_fusion_model.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_domain_fusion_model.py -v`
Expected: FAIL with `ImportError: cannot import name 'DomainFusionModel'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/domain_model.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_domain_fusion_model.py -v`
Expected: 3 passed.

- [ ] **Step 5: Run the full suite**

Run: `python -m pytest`
Expected: all tests pass (Tasks 2–5).

- [ ] **Step 6: Commit**

```bash
git add src/domain_model.py tests/test_domain_fusion_model.py
git commit -m "feat: add DomainFusionModel (masked mean-pool + fusion head)"
```

---

### Task 6: Domain feature builder & dataset (`domain_kfold` data layer)

**Files:**
- Create: `scripts/domain_kfold.py`
- Test: `tests/test_domain_dataset.py`

**Interfaces:**
- Consumes: `src.data.OPTION_COLS`, `DomainPools`, NumPy, PyTorch.
- Produces (in `scripts/domain_kfold.py`):
  - `strip_prompt(text: str) -> str` and `clean_and_dedup(df) -> DataFrame` — copied verbatim from `scripts/kfold_ensemble.py:46-69`.
  - `build_domain_feature(soft_row: np.ndarray, emb_row: np.ndarray) -> np.ndarray` — concat `(K,)` ⊕ `(384,)` → `(K+384,)` float32.
  - `build_context(df, indices: list[int]) -> str` — formats retrieved rows as `"Q: {prompt}\nAnswer: {L}) {text}"` joined by blank lines.
  - `class DomainMCQDataset(Dataset)`:
    - `__init__(self, df, tokenizer, domain_feats: np.ndarray, embs: np.ndarray, domains: np.ndarray, pools: DomainPools, max_length: int = 384, aug_factor: int = 1, hard_negs: list = None, domain_negatives: bool = True, inject_context: bool = True, context_k: int = 2, seed: int = 42)`
    - `__getitem__(idx) -> (list_of_5_encodings, domain_feature_tensor, label)`
  - `domain_collate(batch)` — returns `(list_of_5_stacked_encodings, stacked_domain_features (B,F), labels (B,))`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_domain_dataset.py`:
```python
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
    embs = np.eye(6, 386 - 2 + 384)  # not used for math here; give real shapes below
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_domain_dataset.py -v`
Expected: FAIL — `scripts/domain_kfold.py` does not exist yet (exec_module raises `FileNotFoundError`).

- [ ] **Step 3: Write minimal implementation**

Create `scripts/domain_kfold.py` with the module-level imports and the data layer (orchestration `run()` is added in Task 7):
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_domain_dataset.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/domain_kfold.py tests/test_domain_dataset.py
git commit -m "feat: add domain-aware dataset (context injection + domain feature)"
```

---

### Task 7: Orchestration — training, OOF, ensemble, ablation flags

**Files:**
- Modify: `scripts/domain_kfold.py`

**Interfaces:**
- Consumes: everything from Tasks 2–6, plus lazy `transformers`, `peft`, `sentence_transformers`, `faiss`, `wandb`, `sklearn.model_selection.KFold`.
- Produces:
  - `build_hard_negatives(df, embs, domains, pools, top_k=5, domain_negatives=True) -> list[list[str]]`
  - `build_lora_base(model_name, lora_r, lora_alpha)` — returns a LoRA-wrapped `AutoModel` encoder (lazy imports).
  - `score_df(model, tokenizer, df, domain_feats, batch_size, max_length) -> dict` — `{opt: [scores]}`.
  - `train_fold(...) -> str` and `run(...)` mirroring `kfold_ensemble.run` with the new flags.
  - CLI flags per the spec §7.

- [ ] **Step 1: Append orchestration to `scripts/domain_kfold.py`**

Add lazy-import helpers and the training/inference orchestration:
```python
DEFAULT_MODEL   = 'microsoft/deberta-v3-base'
N_FOLDS         = 5
KFOLD_SAVE_DIR  = 'outputs/models/domain_kfold'
SUBMISSION_PATH = 'outputs/submissions/domain_kfold_submission.csv'
DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'
HIDDEN_SIZE     = {'microsoft/deberta-v3-base': 768,
                   'microsoft/deberta-v3-large': 1024}


def build_hard_negatives(df, embs, domains, pools, top_k=5, domain_negatives=True):
    hard_negs = []
    for i in range(len(df)):
        if domain_negatives:
            nbrs = pools.retrieve(embs[i], int(domains[i]), k=top_k, exclude_idx=i)
        else:
            sims = embs @ embs[i]
            sims[i] = -1e9
            nbrs = np.argsort(-sims)[:top_k].tolist()
        hard_negs.append([str(df.iloc[j][df.iloc[j]['answer']]) for j in nbrs])
    return hard_negs


def build_lora_base(model_name, lora_r, lora_alpha):
    from transformers import AutoModel
    from peft import get_peft_model, LoraConfig, TaskType
    base = AutoModel.from_pretrained(model_name, use_safetensors=True)
    cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.1,
        target_modules=['query_proj', 'key_proj', 'value_proj'], bias='none',
    )
    return get_peft_model(base, cfg)


def score_df(model, tokenizer, df, domain_feats, batch_size=16, max_length=384):
    model.eval()
    prompts = [str(r['prompt']) for _, r in df.iterrows()]
    all_scores = {o: [] for o in OPTION_COLS}
    feats = torch.tensor(np.asarray(domain_feats), dtype=torch.float32)
    for o in OPTION_COLS:
        options = [str(r[o]) for _, r in df.iterrows()]
        for start in range(0, len(prompts), batch_size):
            enc = tokenizer(prompts[start:start+batch_size],
                            options[start:start+batch_size],
                            max_length=max_length, truncation=True,
                            padding=True, return_tensors='pt')
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            dfeat = feats[start:start+batch_size].to(DEVICE)
            with torch.no_grad():
                s = model(input_ids=enc['input_ids'],
                          attention_mask=enc['attention_mask'],
                          domain_feature=dfeat).cpu().tolist()
            if isinstance(s, float):
                s = [s]
            all_scores[o].extend(s)
    return all_scores
```

- [ ] **Step 2: Append `train_fold` to `scripts/domain_kfold.py`**

```python
import torch.nn.functional as F


def train_fold(fold_idx, train_df, val_df, tr_feats, val_feats, tr_embs, tr_domains,
               tr_pools, base_model, tokenizer, args):
    from src.metrics import map_at_k
    import wandb
    save_path = os.path.join(KFOLD_SAVE_DIR, f'fold_{fold_idx}')
    os.makedirs(save_path, exist_ok=True)

    hidden = HIDDEN_SIZE[base_model]
    from src.domain_model import DomainFusionModel
    encoder = build_lora_base(base_model, args.lora_r, args.lora_r * 2)
    encoder.enable_input_require_grads()
    encoder.gradient_checkpointing_enable()
    model = DomainFusionModel(encoder, hidden_size=hidden,
                              domain_feat_dim=args.n_domains + 384).to(DEVICE)

    hard_negs = build_hard_negatives(train_df, tr_embs, tr_domains, tr_pools,
                                     top_k=5, domain_negatives=args.domain_negatives)
    dataset = DomainMCQDataset(
        train_df, tokenizer, tr_feats, tr_embs, tr_domains, tr_pools,
        max_length=args.max_length, aug_factor=args.aug_factor, hard_negs=hard_negs,
        domain_negatives=args.domain_negatives, inject_context=args.inject_context,
        context_k=args.context_k)
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=domain_collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    from transformers import get_linear_schedule_with_warmup
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 5, num_training_steps=total_steps)

    best_val, no_improve = 0.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for encs, dom_feats, labels in loader:
            labels = labels.to(DEVICE)
            dom_feats = dom_feats.to(DEVICE)
            logits1, logits2 = [], []
            for enc in encs:
                e = {k: v.to(DEVICE) for k, v in enc.items()}
                logits1.append(model(input_ids=e['input_ids'],
                                     attention_mask=e['attention_mask'],
                                     domain_feature=dom_feats))
                logits2.append(model(input_ids=e['input_ids'],
                                     attention_mask=e['attention_mask'],
                                     domain_feature=dom_feats))
            l1 = torch.stack(logits1, dim=1)
            l2 = torch.stack(logits2, dim=1)
            ce = (F.cross_entropy(l1, labels) + F.cross_entropy(l2, labels)) / 2
            p1, p2 = F.softmax(l1, -1), F.softmax(l2, -1)
            kl = (F.kl_div(p1.log(), p2, reduction='batchmean') +
                  F.kl_div(p2.log(), p1, reduction='batchmean')) / 2
            loss = ce + args.rdrop_alpha * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            total_loss += loss.item()

        val_scores = score_df(model, tokenizer, val_df, val_feats,
                              args.batch_size, args.max_length)
        preds, actuals = [], []
        for i, (_, row) in enumerate(val_df.iterrows()):
            sims = {o: val_scores[o][i] for o in OPTION_COLS}
            preds.append(sorted(sims, key=sims.get, reverse=True)[:3])
            actuals.append(row['answer'])
        val_map = map_at_k(actuals, preds)
        avg_loss = total_loss / len(loader)
        print(f'  Fold {fold_idx} | E{epoch} | loss {avg_loss:.4f} | val MAP@3 {val_map:.4f}')
        wandb.log({f'fold{fold_idx}/val_map': val_map,
                   f'fold{fold_idx}/loss': avg_loss, 'epoch': epoch})

        if val_map > best_val:
            best_val, no_improve = val_map, 0
            encoder.save_pretrained(save_path)
            model.save_head(os.path.join(save_path, 'head.pt'))
            tokenizer.save_pretrained(save_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f'  Fold {fold_idx} early stop at epoch {epoch}')
                break

    print(f'  Fold {fold_idx} best val MAP@3: {best_val:.4f}')
    wandb.log({f'fold{fold_idx}/best_val_map': best_val})
    return save_path, best_val
```

- [ ] **Step 2b: Append `run` to `scripts/domain_kfold.py`**

```python
def run(args):
    import wandb
    from sklearn.model_selection import KFold
    from transformers import AutoTokenizer, AutoModel
    from peft import PeftModel
    from src.data import load_train, load_test, make_submission
    from src.domains import DomainModel, encode_prompts, DomainPools
    from src.domain_model import DomainFusionModel
    from src.metrics import map_at_k

    os.makedirs(KFOLD_SAVE_DIR, exist_ok=True)
    os.makedirs('outputs/submissions', exist_ok=True)
    tag = args.model.split('/')[-1]
    wandb.init(project='23f2002777-t22026',
               name=f'domain-kfold-{tag}-K{args.n_domains}-fus{int(args.use_fusion)}'
                    f'-dn{int(args.domain_negatives)}-ctx{int(args.inject_context)}',
               config=vars(args))

    print(f'Device: {DEVICE}')
    all_train = clean_and_dedup(load_train())
    test = load_test().copy()
    test['prompt'] = test['prompt'].apply(strip_prompt)

    # Fit domain model ONCE on all deduped train prompts (label-free).
    train_embs = encode_prompts(all_train['prompt'].tolist())
    test_embs = encode_prompts(test['prompt'].tolist())
    dm = DomainModel(n_domains=args.n_domains).fit_from_embeddings(train_embs)
    dm.save(os.path.join(KFOLD_SAVE_DIR, 'domain_model.npz'))

    train_soft = dm.soft_membership(train_embs)
    test_soft = dm.soft_membership(test_embs)
    train_domains = dm.top_domain(train_embs)
    test_domains = dm.top_domain(test_embs)

    if args.use_fusion:
        train_feats = np.stack([build_domain_feature(train_soft[i], train_embs[i])
                                for i in range(len(all_train))])
        test_feats = np.stack([build_domain_feature(test_soft[i], test_embs[i])
                               for i in range(len(test))])
    else:  # fusion off -> zero feature (model still runs, ignores domain signal)
        F_dim = args.n_domains + 384
        train_feats = np.zeros((len(all_train), F_dim), dtype='float32')
        test_feats = np.zeros((len(test), F_dim), dtype='float32')

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    indices = np.arange(len(all_train))
    test_logits_sum = np.zeros((len(test), len(OPTION_COLS)))
    oof_preds, oof_actuals = [], []

    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(indices), start=1):
        print(f'\n=== Fold {fold_idx}/{N_FOLDS} ===')
        tr = all_train.iloc[tr_idx].reset_index(drop=True)
        va = all_train.iloc[va_idx].reset_index(drop=True)
        tr_embs, va_embs = train_embs[tr_idx], train_embs[va_idx]
        tr_feats, va_feats = train_feats[tr_idx], train_feats[va_idx]
        tr_dom, va_dom = train_domains[tr_idx], train_domains[va_idx]
        tr_pools = DomainPools(tr_embs, tr_dom)

        save_path, _ = train_fold(fold_idx, tr, va, tr_feats, va_feats, tr_embs,
                                  tr_dom, tr_pools, args.model, tokenizer, args)

        # reload best checkpoint
        hidden = HIDDEN_SIZE[args.model]
        base = AutoModel.from_pretrained(args.model, use_safetensors=True)
        enc = PeftModel.from_pretrained(base, save_path)
        fold_model = DomainFusionModel(enc, hidden_size=hidden,
                                       domain_feat_dim=args.n_domains + 384).to(DEVICE)
        fold_model.load_head(os.path.join(save_path, 'head.pt'))
        fold_model.eval()

        test_scores = score_df(fold_model, tokenizer, test, test_feats,
                               args.batch_size, args.max_length)
        for opt_i, o in enumerate(OPTION_COLS):
            test_logits_sum[:, opt_i] += np.array(test_scores[o])

        va_scores = score_df(fold_model, tokenizer, va, va_feats,
                             args.batch_size, args.max_length)
        for i, (_, row) in enumerate(va.iterrows()):
            sims = {o: va_scores[o][i] for o in OPTION_COLS}
            oof_preds.append(sorted(sims, key=sims.get, reverse=True)[:3])
            oof_actuals.append(row['answer'])

        del fold_model
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()

    avg_logits = test_logits_sum / N_FOLDS
    test_preds = []
    for i in range(len(test)):
        scores = {o: avg_logits[i, opt_i] for opt_i, o in enumerate(OPTION_COLS)}
        test_preds.append(sorted(scores, key=scores.get, reverse=True)[:3])

    oof_map = map_at_k(oof_actuals, oof_preds)
    print(f'\nOOF MAP@3 (all {N_FOLDS} folds): {oof_map:.4f}')
    wandb.log({'oof/map@3': oof_map})
    make_submission(test['id'].tolist(), test_preds, SUBMISSION_PATH)
    print(f'Submission saved to {SUBMISSION_PATH}')
    wandb.save(SUBMISSION_PATH)
    wandb.finish()
```

- [ ] **Step 3: Append the CLI block to `scripts/domain_kfold.py`**

```python
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lora-r', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--aug-factor', type=int, default=3)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--model', type=str, default=DEFAULT_MODEL)
    p.add_argument('--rdrop-alpha', type=float, default=0.5)
    p.add_argument('--n-domains', type=int, default=6)
    p.add_argument('--context-k', type=int, default=2)
    p.add_argument('--max-length', type=int, default=384)
    p.add_argument('--use-fusion', dest='use_fusion', action='store_true', default=True)
    p.add_argument('--no-fusion', dest='use_fusion', action='store_false')
    p.add_argument('--domain-negatives', dest='domain_negatives', action='store_true', default=True)
    p.add_argument('--global-negatives', dest='domain_negatives', action='store_false')
    p.add_argument('--inject-context', dest='inject_context', action='store_true', default=True)
    p.add_argument('--no-context', dest='inject_context', action='store_false')
    args = p.parse_args()
    run(args)
```

- [ ] **Step 4: Verify the module still imports and the data-layer tests still pass**

Run: `python -c "import importlib.util,os; s=importlib.util.spec_from_file_location('dk','scripts/domain_kfold.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print('import OK', hasattr(m,'run'), hasattr(m,'train_fold'))"`
Expected: `import OK True True` (no `sentence_transformers`/`peft` import error, because those are lazy).

Run: `python -m pytest tests/test_domain_dataset.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/domain_kfold.py
git commit -m "feat: add domain_kfold orchestration (fusion + domain retrieval + ablation flags)"
```

---

### Task 8: CPU smoke test & Kaggle run notes

**Files:**
- Create: `scripts/smoke_domain_kfold.py`
- Modify: `docs/superpowers/specs/2026-07-29-domain-aware-deberta-design.md` (status line)
- Create: `docs/domain_kfold_kaggle.md`

**Interfaces:**
- Consumes: the full `scripts/domain_kfold.py` data + model layer (no PEFT/SBERT).
- Produces: a CPU-only integration smoke test proving the training step wiring (forward → 5-option stack → CE+R-Drop → backward → head save/load) runs end-to-end with a fake encoder and fake tokenizer; plus Kaggle run documentation.

- [ ] **Step 1: Write the smoke test script**

Create `scripts/smoke_domain_kfold.py`:
```python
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
    model.save_head('outputs/_smoke_head.pt')
    model.load_head('outputs/_smoke_head.pt')
    os.remove('outputs/_smoke_head.pt')
    print('SMOKE OK')


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Run the smoke test**

Run: `python scripts/smoke_domain_kfold.py`
Expected: prints `SMOKE OK`, exit 0.

- [ ] **Step 3: Write Kaggle run notes**

Create `docs/domain_kfold_kaggle.md`:
```markdown
# Running domain_kfold.py on Kaggle

Local machine has no GPU; train on Kaggle (GPU + working W&B).

## Setup (Kaggle notebook cell)
```
!pip install -q sentence-transformers peft faiss-cpu wandb
import wandb; wandb.login(key="<PASTE_KEY_AT_RUNTIME>")  # never commit the key
```

## Ablation sweep (OOF MAP@3 — compare to baseline 0.75477)
```
!python scripts/domain_kfold.py --no-fusion  --global-negatives --no-context   # baseline reproduce
!python scripts/domain_kfold.py --use-fusion --global-negatives --no-context   # + fusion only
!python scripts/domain_kfold.py --no-fusion  --domain-negatives --no-context   # + domain negs only
!python scripts/domain_kfold.py --no-fusion  --global-negatives --inject-context# + context only
!python scripts/domain_kfold.py --use-fusion --domain-negatives --inject-context# all three
```

## Gate
Only submit `outputs/submissions/domain_kfold_submission.csv` to Kaggle if the
"all three" (or best ablation) OOF MAP@3 exceeds the baseline OOF. Record each
run's OOF in the ablation table before spending a submission.

## Security
The W&B API key must never be written to a committed file. Paste it at runtime.
```

- [ ] **Step 4: Update spec status line**

In `docs/superpowers/specs/2026-07-29-domain-aware-deberta-design.md`, change:
```
**Status:** Approved (design), pending spec review
```
to:
```
**Status:** Implemented (CPU-tested); pending Kaggle ablation run
```

- [ ] **Step 5: Run the full test suite**

Run: `python -m pytest`
Expected: all tests pass (Tasks 2–6).

- [ ] **Step 6: Commit**

```bash
git add scripts/smoke_domain_kfold.py docs/domain_kfold_kaggle.md docs/superpowers/specs/2026-07-29-domain-aware-deberta-design.md
git commit -m "test: add CPU smoke test and Kaggle run notes for domain_kfold"
```

---

## Self-Review

**Spec coverage:**
- §3 Domain prototypes (SBERT+KMeans, soft membership, K cap, save/load, no leakage) → Task 2. K-cap guidance is operational (choose `--n-domains` so pools ≥~80); enforced in practice by the default `6` and the retrieval global fallback (Task 3). ✓
- §4 Fusion architecture (concat soft ⊕ 384-d emb → proj → classifier; LoRA on encoder; head trained full; save/load) → Tasks 4, 5, 7. ✓
- §5 Domain-scoped retrieval (same-domain negatives w/ global fallback; context injection; max_length 384; self-exclusion) → Tasks 3, 6, 7. ✓
- §6 File plan (`src/domains.py`, `src/domain_model.py`, `scripts/domain_kfold.py`, `tests/`) → Tasks 2–8. ✓
- §7 CLI & ablation flags (all flags present) → Task 7 Step 3. ✓
- §8 Validation (OOF MAP@3, fit-once cached DomainModel, ablation sweep, submission gate) → Task 7 `run`, Task 8 Kaggle notes. ✓
- §9 Risks (fusion overfit → `--no-fusion`; coarse negs → `--global-negatives`; context noise → `--no-context`; custom forward → isolated unit + smoke tests; thin pools → fallback; leakage → label-free + self-exclude) → covered across tasks. ✓
- Global constraint "no key in committed files" → Task 8 Kaggle notes call it out explicitly. ✓

**Placeholder scan:** No TBD/TODO; every code step is concrete. The only runtime placeholder is `<PASTE_KEY_AT_RUNTIME>` in the Kaggle doc, which is intentional (secret must not be committed). ✓

**Type consistency:**
- `DomainModel.fit_from_embeddings/soft_membership/top_domain/save/load` — used identically in Tasks 2 and 7. ✓
- `DomainPools(embs, domains)` + `.retrieve(query_emb, query_domain, k, exclude_idx)` — Tasks 3, 6, 7 match. ✓
- `DomainFusionHead(hidden_size, domain_feat_dim, proj_dim, dropout)` and `DomainFusionModel(base_model, hidden_size, domain_feat_dim, proj_dim, dropout)` with `forward(input_ids, attention_mask, domain_feature)`, `save_head/load_head` — consistent across Tasks 4, 5, 7, 8. ✓
- `build_domain_feature(soft_row, emb_row)`, `DomainMCQDataset(...)`, `domain_collate` — consistent Tasks 6, 7. ✓
- `domain_feat_dim = n_domains + 384` used everywhere the head/model is built. ✓
