# Domain-Aware DeBERTa Pipeline — Design

**Date:** 2026-07-29
**Author:** 23f2002777
**Status:** COMPLETE — negative result. Domain additions do not beat the 0.75477
baseline (GPU experiments on RTX 4060, Jul 2026). See §0 Outcome.

## 0. Outcome (empirical, RTX 4060 GPU runs)

All runs: single fold of the canonical 5-fold split (train 752 / val 188),
DeBERTa-v3-base + LoRA, rdrop-alpha 0, aug 3 (except where noted). OOF = val
MAP@3 on the 188 held-out (in-distribution) training questions; note the
dataset's large val≫Kaggle gap (val ~0.9 → Kaggle ~0.75), so OOF is a ceiling,
not a Kaggle predictor.

| Architecture | Domain levers | Best OOF | Verdict |
|---|---|---|---|
| `AutoModel` + mean-pool + fresh fusion head (`DomainFusionModel`) | fusion + domain-neg | 0.6755 (conv. E33) | Weak — from-scratch head caps low |
| `AutoModelForSequenceClassification` + additive fusion (`DomainAdditiveModel`) | fusion + domain-neg, no context | 0.9858 (E9) | Baseline-strength head; **fusion inert** |
| same, `--inject-context` (ml 384) | context + domain-neg | ~0.66 (killed E10) | Context injection **hurts** |

**Key finding — domain fusion is mathematically inert.** The domain feature
depends only on the prompt, so it is identical across a question's 5 options.
Its contribution is therefore a constant added to all 5 option scores, which
cannot change their ranking (softmax/argmax are shift-invariant). The head
receives ~zero gradient and stays at its zero init (verified: output-layer
L2 = 0.021 after training). This holds for **both** fusion architectures. The
0.675→0.986 jump was entirely the head-swap fix, nothing to do with domains.

**Conclusion.** A per-question domain signal cannot discriminate *within* a
question, so "soft domain embedding fusion" cannot help MCQ answer-ranking.
Context injection — the one lever that changes per-option text — actively hurt
here (noise from injected Q&A crowding the real question at ml 384). Net: keep
the 0.75477 baseline. Code, tests, and this record are retained for reference.

## 1. Goal

Improve the Kaggle Smart MCQ Solver MAP@3 above the current best of **0.75477**
(DeBERTa-v3-base + LoRA, 5-fold ensemble) by making the model **domain-aware**.
Two mechanisms are added on top of the winning pipeline, everything else kept
identical:

1. **Soft domain-embedding fusion** — a rich, lossless domain signal fused into
   DeBERTa's classification head.
2. **Domain-scoped retrieval** — same-domain hard negatives + same-domain Q&A
   context injected into the input.

### Honest expectation (recorded for evaluation)

The three additions were assessed before building:

| Component | Expected value | Rationale |
|---|---|---|
| Same-domain hard negatives | Low / possibly negative | Global SBERT+FAISS NN mining already retrieves same-domain (tighter) negatives; domain bucketing is coarser. |
| Soft domain-embedding fusion | Low, moderate overfit risk | SBERT embeds the same prompt text DeBERTa already reads; new fusion params fit 940 examples. |
| Same-domain context injection | Uncertain but real upside | Adds *new* content (other Q&As) the model does not currently see — "RAG into DeBERTa". |

The user chose to build all three end-to-end. The design therefore keeps
**ablation flags** so each component's contribution is measured on out-of-fold
(OOF) MAP@3, and preserves the untouched baseline for A/B comparison. The
higher-EV alternatives (R-Drop α=0.1, DeBERTa-v3-large) are noted in
§9 Future Work but are out of scope here.

## 2. Constraints & Non-Goals

- **No local GPU.** Training runs on **Kaggle**. CPU-side components (clustering,
  retrieval, dataset construction, custom-model unit tests) are built and tested
  locally on tiny runs; full training/inference happens on Kaggle.
- **Do not mutate the winning pipeline.** `scripts/kfold_ensemble.py` and
  `scripts/rag_pipeline.py` remain unchanged so the 0.75477 baseline is
  reproducible for comparison.
- **Preserve all winning ingredients**: boilerplate strip + dedup (2000→940),
  5-fold split (seed 42), LoRA r=16 α=32 on Q/K/V, cross-entropy ranking loss,
  R-Drop (α default 0.5), aug_factor=3, raw-logit averaging across folds.
- **Non-goal:** separate model per domain (rejected — fragments 940 examples).
- **Non-goal:** improving the standalone RAG pipeline (0.66).

## 3. Domain Prototype Construction (lossless)

Implemented in **new** module `src/domains.py`.

1. Encode all deduped training prompts with SBERT `all-MiniLM-L6-v2` → full
   **384-d** embeddings (no dimensionality reduction — no SVD).
2. Fit **KMeans(K)** on the embeddings (label-free, unsupervised).
   - K selected by silhouette score, **capped so each cluster has ≥ ~80
     questions** (with 940 Qs → K in 5–8). Default `--n-domains 6`.
3. Each question gets a **soft membership vector**: `softmax(-distances)` to the
   K centroids — a K-dim distribution, not a hard label.
4. **Top-1 domain** = argmax of the soft vector, used for retrieval scoping.
5. Prototypes fit on **training only**; test prompts are projected through the
   same SBERT encoder + centroids. KMeans uses no answer labels, so fitting on
   the full deduped train (rather than per-fold) introduces no label leakage;
   this is done once and cached.

### Interfaces (`src/domains.py`)

```python
class DomainModel:
    def fit(self, prompts: list[str]) -> "DomainModel"          # SBERT + KMeans
    def soft_membership(self, prompts) -> np.ndarray            # (N, K)
    def top_domain(self, prompts) -> np.ndarray                 # (N,) int
    def embeddings(self, prompts) -> np.ndarray                 # (N, 384) cached
    def save(self, path) / load(path)                           # centroids + config
```

## 4. Fusion Architecture

Implemented as a custom model wrapper — the `DomainFusionModel` class lives in
**`src/domain_model.py`** (subclassing the HF sequence-classification model);
`scripts/domain_kfold.py` only orchestrates.

```
input_ids ─► DeBERTa + LoRA ─► pooled (768) ─┐
                                             ├─► concat ─► classifier(768+128 → 1) ─► score
domain_feature ─► Linear(F→128) ─► GELU ─────┘
   domain_feature = [ soft_membership (K) ; full SBERT emb (384) ]   (F = K + 384)
```

- Domain feature = concatenation of the K-dim soft distribution and the full
  384-d SBERT embedding — maximally informative, zero compression.
- LoRA adapts the transformer Q/K/V; the **fusion MLP + classifier** train in
  full (they are the new/random heads, analogous to `modules_to_save`).
- All 5 options scored per question; loss unchanged (cross-entropy + R-Drop).
- `forward` accepts an extra `domain_feature` tensor per option (broadcast:
  the domain feature depends on the *prompt*, identical across the 5 options).
- Compatible with `enable_input_require_grads()` + gradient checkpointing.
- Save/load: LoRA adapter via PEFT; fusion+classifier weights saved separately
  as a state-dict checkpoint alongside the adapter.

**This is the primary implementation risk** (custom forward + PEFT + checkpoint
+ save/load) and is built and unit-tested in isolation on CPU first.

## 5. Domain-Scoped Retrieval

- Build **per-domain FAISS pools** keyed by top-1 domain over the training set
  (inner-product on normalised SBERT embeddings, mirroring current mining).
- **Hard negatives** (`--domain-negatives`): drawn from same-domain questions'
  correct answers. Fallback to the current global mining if a domain pool has
  fewer than `top_k + 1` members. Replaces global mining when enabled.
- **Context injection** (`--inject-context`): top-k (default k=2) same-domain
  Q&A pairs formatted as `Q: … / Answer: X) …` and prepended to the prompt
  before `[SEP] option`. Requires `max_length` 256 → **384** (extra Kaggle
  compute — the accepted cost).
- Self-exclusion preserved: a question never retrieves itself (train) via
  `exclude_idx`; test questions retrieve from the training pool.

## 6. File Plan

| File | Status | Purpose |
|---|---|---|
| `src/domains.py` | **new** | SBERT encode, KMeans prototypes, soft membership, per-domain FAISS pools. CPU-unit-testable. |
| `src/domain_model.py` | **new** | `DomainFusionModel` custom class (fusion forward + PEFT/checkpoint save-load). CPU-unit-testable. |
| `scripts/domain_kfold.py` | **new** | Domain-aware pipeline forked from `kfold_ensemble.py`; orchestrates domains + fusion model; ablation flags. |
| `tests/test_domains.py` | **new** | Unit tests for domain assignment, soft membership shape/normalisation, pool fallback, no-leakage projection. |
| `scripts/kfold_ensemble.py` | unchanged | Baseline (0.75477) preserved. |
| `scripts/rag_pipeline.py` | unchanged | Standalone RAG preserved. |

## 7. CLI & Ablation Flags

`scripts/domain_kfold.py` inherits all baseline args (`--epochs`, `--lr`,
`--lora-r`, `--batch-size`, `--aug-factor`, `--patience`, `--model`,
`--rdrop-alpha`) plus:

- `--n-domains INT` (default 6) — K for KMeans.
- `--use-fusion / --no-fusion` (default on) — soft domain-embedding fusion.
- `--domain-negatives / --global-negatives` (default domain) — hard-neg source.
- `--inject-context / --no-context` (default on) — same-domain Q&A injection.
- `--context-k INT` (default 2) — neighbors injected.
- `--max-length INT` (default 384 when context on, else 256).

Each flag can be toggled independently so the contribution of every component
is measurable.

## 8. Validation & Success Criteria

- **Offline signal:** OOF MAP@3 from the 5-fold loop (already computed by the
  baseline). The `DomainModel` is fit **once on all deduped training prompts**
  (KMeans is label-free, so this introduces no answer-label leakage) and cached;
  the same fitted centroids are reused across all folds and for the test set.
  Retrieval self-exclusion still prevents a question from retrieving itself.
- **Gate:** ship to Kaggle **only if OOF ≥ baseline OOF**. Then one confirmation
  submission.
- **Ablation runs** (OOF only, no Kaggle spend) to attribute gains:
  1. baseline (reproduce)
  2. + fusion only
  3. + domain-negatives only
  4. + context only
  5. all three
- **Success:** Kaggle MAP@3 > 0.75477 on the confirmation submission.
- **Acceptable negative result:** if OOF does not beat baseline, we keep the
  ablation table as the finding and do not submit; components that hurt are
  disabled by flag.

## 9. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Fusion head overfits 940 examples | Dropout + R-Drop; `--no-fusion` backs it out; measured via ablation. |
| Domain negatives coarser than global NN | `--global-negatives` fallback; ablation shows if it helps. |
| Context injection adds noise / length cost | k small (2); `--no-context`; max_length bump isolated. |
| Custom forward breaks PEFT save/load | Built + unit-tested in isolation on CPU before full run. |
| Thin domain pools (small K clusters) | K capped for ≥80/cluster; global fallback in retrieval. |
| Leakage from clustering | KMeans is label-free; self-exclusion in retrieval; test projected through fixed centroids. |

## 10. Future Work (out of scope, higher expected value)

- R-Drop α = 0.1 (paper-recommended; α=0.5 measured worse: 0.75477 → 0.75062).
- DeBERTa-v3-large (`--model microsoft/deberta-v3-large`).
- Multi-seed / multi-model ensembling and rank calibration.
