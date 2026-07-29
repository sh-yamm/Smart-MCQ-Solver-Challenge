# Running domain_kfold.py on Kaggle

Local machine has no GPU; train on Kaggle (GPU + working W&B).

## Setup (Kaggle notebook cell)

```
!pip install -q sentence-transformers peft faiss-cpu wandb
import wandb; wandb.login(key="<PASTE_KEY_AT_RUNTIME>")  # never commit the key
```

## Ablation sweep (OOF MAP@3 — compare to baseline 0.75477)

```
!python scripts/domain_kfold.py --no-fusion  --global-negatives --no-context     # baseline reproduce
!python scripts/domain_kfold.py --use-fusion --global-negatives --no-context      # + fusion only
!python scripts/domain_kfold.py --no-fusion  --domain-negatives --no-context      # + domain negs only
!python scripts/domain_kfold.py --no-fusion  --global-negatives --inject-context  # + context only
!python scripts/domain_kfold.py --use-fusion --domain-negatives --inject-context  # all three (default)
```

`--n-folds` (default 5) can be lowered for a quick wiring check on Kaggle
before committing to a full 5-fold run.

## Gate

Only submit `outputs/submissions/domain_kfold_submission.csv` to Kaggle if the
"all three" (or best ablation) OOF MAP@3 exceeds the baseline OOF. Record each
run's OOF in the ablation table before spending a submission.

## Security

The W&B API key must never be written to a committed file. Paste it at runtime.
