"""
M5 K-fold ensemble: train 5 LoRA models on different 80% folds, average
raw logits across all folds to generate the final test submission.

Averaging raw logits (before any normalisation) is better than averaging
ranks or probabilities because it preserves the relative confidence margin
each model assigns to each option.

Usage:
    python scripts/kfold_ensemble.py
    python scripts/kfold_ensemble.py --epochs 12 --batch-size 4 --model microsoft/deberta-v3-large
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
import faiss
import wandb
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k

DEFAULT_MODEL    = 'microsoft/deberta-v3-base'
N_FOLDS          = 5
KFOLD_SAVE_DIR   = 'outputs/models/kfold'
SUBMISSION_PATH  = 'outputs/submissions/kfold_submission.csv'
DEVICE           = 'cuda' if torch.cuda.is_available() else 'cpu'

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


def build_hard_negatives(df, top_k: int = 5) -> list:
    retriever = SentenceTransformer('all-MiniLM-L6-v2')
    embs = retriever.encode(
        df['prompt'].tolist(), batch_size=64,
        show_progress_bar=False, normalize_embeddings=True,
    ).astype('float32')
    idx = faiss.IndexFlatIP(embs.shape[1])
    idx.add(embs)
    _, I = idx.search(embs, top_k + 1)
    hard_negs = []
    for i in range(len(df)):
        neighbours = [j for j in I[i] if j != i][:top_k]
        texts = [str(df.iloc[j][df.iloc[j]['answer']]) for j in neighbours]
        hard_negs.append(texts)
    return hard_negs


class MCQDataset(Dataset):
    """
    One item = one question with all 5 answer options.

    Returns (list_of_5_encodings, correct_option_index).
    The correct index is used as the target for cross-entropy loss, which
    forces the model to compare all options simultaneously rather than
    classifying each option independently.

    Augmentation (aug_factor > 1):
      - On aug pass 0: use the original 4 wrong options.
      - On aug passes 1+: replace 2 of the 4 wrong options with correct answers
        from semantically similar questions (hard negatives). This prevents the
        model from memorising a fixed set of 'familiar wrong' option texts and
        forces it to reason about the question.
      - Option order is randomly shuffled each pass to break position bias
        (answer B appears most frequently in the dataset at 24.5%).
    """
    def __init__(self, df, tokenizer, max_length: int = 256, aug_factor: int = 1,
                 hard_negs: list = None):
        self.items  = []
        self.labels = []
        rng = random.Random(42)
        df_list = list(df.iterrows())
        for aug_i in range(aug_factor):
            for q_idx, (_, row) in enumerate(df_list):
                correct_text = str(row[row['answer']])
                wrong_texts  = [str(row[o]) for o in OPTION_COLS if o != row['answer']]
                if aug_i > 0 and hard_negs is not None and hard_negs[q_idx]:
                    pool  = hard_negs[q_idx]
                    n_hrd = min(2, len(pool))
                    hrd   = rng.sample(pool, n_hrd)
                    easy  = rng.sample(wrong_texts, 4 - n_hrd)
                    negs  = easy + hrd
                else:
                    negs = wrong_texts[:]
                option_texts = [correct_text] + negs
                rng.shuffle(option_texts)
                correct_idx = option_texts.index(correct_text)
                self.items.append([(str(row['prompt']), t) for t in option_texts])
                self.labels.append(correct_idx)
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        encs = []
        for prompt, option in self.items[idx]:
            enc = self.tokenizer(
                prompt, option,
                max_length=self.max_length, truncation=True,
                padding='max_length', return_tensors='pt',
            )
            encs.append({k: v.squeeze(0) for k, v in enc.items()})
        return encs, torch.tensor(self.labels[idx], dtype=torch.long)


def mcq_collate(batch):
    """
    Custom collate for MCQDataset.

    DataLoader default collate cannot handle a list-of-dicts-of-tensors.
    This stacks each option's tensors across the batch separately, producing
    one dict per option position (shape: [batch, seq_len]) instead of one
    nested structure per sample.
    """
    all_encs, labels = zip(*batch)
    n_opts = len(all_encs[0])
    stacked = []
    for opt_i in range(n_opts):
        stacked.append({
            k: torch.stack([q[opt_i][k] for q in all_encs])
            for k in all_encs[0][opt_i]
        })
    return stacked, torch.stack(labels)


def build_lora_model(model_name: str, lora_r: int, lora_alpha: int):
    """
    Wrap a sequence-classification model with LoRA adapters.

    Only the Q/K/V projection weights are adapted (low-rank delta matrices),
    while the classifier head and pooler are saved in full precision via
    modules_to_save — critical because these are randomly initialised and
    cannot be reconstructed from the base checkpoint alone.
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=1, use_safetensors=True,
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.1,
        target_modules=['query_proj', 'key_proj', 'value_proj'],
        modules_to_save=['classifier', 'pooler'],
        bias='none',
    )
    model = get_peft_model(model, lora_cfg)
    return model


def score_df(model, tokenizer, df, batch_size: int = 32) -> dict:
    """Return {opt: [scores...]} for each option column, length = len(df)."""
    model.eval()
    prompts = [str(r['prompt']) for _, r in df.iterrows()]
    all_scores = {o: [] for o in OPTION_COLS}
    for o in OPTION_COLS:
        options = [str(r[o]) for _, r in df.iterrows()]
        for start in range(0, len(prompts), batch_size):
            enc = tokenizer(
                prompts[start:start+batch_size],
                options[start:start+batch_size],
                max_length=256, truncation=True, padding=True, return_tensors='pt',
            )
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            with torch.no_grad():
                logits = model(**enc).logits.squeeze(-1).cpu().tolist()
            if isinstance(logits, float):
                logits = [logits]
            all_scores[o].extend(logits)
    return all_scores


def train_fold(fold_idx, train_df, val_df, base_model, tokenizer,
               epochs, lr, lora_r, batch_size, aug_factor, patience,
               rdrop_alpha: float = 0.5) -> str:
    """Train one fold and return the save path."""
    save_path = os.path.join(KFOLD_SAVE_DIR, f'fold_{fold_idx}')
    os.makedirs(save_path, exist_ok=True)

    model = build_lora_model(base_model, lora_r=lora_r, lora_alpha=lora_r * 2).to(DEVICE)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    hard_negs = build_hard_negatives(train_df, top_k=5)
    dataset   = MCQDataset(train_df, tokenizer, aug_factor=aug_factor, hard_negs=hard_negs)
    loader    = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=mcq_collate)

    optimizer    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    total_steps  = len(loader) * epochs
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 5, num_training_steps=total_steps,
    )

    best_val, no_improve = 0.0, 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for encs, labels in tqdm(loader, desc=f'Fold {fold_idx} E{epoch}/{epochs}', leave=False):
            labels = labels.to(DEVICE)
            logit_list_1, logit_list_2 = [], []
            for enc in encs:
                enc_gpu = {k: v.to(DEVICE) for k, v in enc.items()}
                logit_list_1.append(model(**enc_gpu).logits.squeeze(-1))
                logit_list_2.append(model(**enc_gpu).logits.squeeze(-1))
            logits1 = torch.stack(logit_list_1, dim=1)
            logits2 = torch.stack(logit_list_2, dim=1)
            ce_loss = (F.cross_entropy(logits1, labels) + F.cross_entropy(logits2, labels)) / 2
            p1, p2 = F.softmax(logits1, -1), F.softmax(logits2, -1)
            kl = (F.kl_div(p1.log(), p2, reduction='batchmean') +
                  F.kl_div(p2.log(), p1, reduction='batchmean')) / 2
            loss = ce_loss + rdrop_alpha * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        # val MAP@3 for early stopping
        val_scores = score_df(model, tokenizer, val_df)
        val_preds, val_actuals = [], []
        for i, (_, row) in enumerate(val_df.iterrows()):
            sims   = {o: val_scores[o][i] for o in OPTION_COLS}
            ranked = sorted(sims, key=sims.get, reverse=True)
            val_preds.append(ranked[:3])
            val_actuals.append(row['answer'])
        val_map = map_at_k(val_actuals, val_preds)

        avg_loss = total_loss / len(loader)
        print(f'  Fold {fold_idx} | E{epoch} | loss {avg_loss:.4f} | val MAP@3 {val_map:.4f}')
        wandb.log({f'fold{fold_idx}/val_map': val_map, f'fold{fold_idx}/loss': avg_loss,
                   'epoch': epoch})

        if val_map > best_val:
            best_val   = val_map
            no_improve = 0
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f'  Fold {fold_idx} early stop at epoch {epoch}')
                break

    print(f'  Fold {fold_idx} best val MAP@3: {best_val:.4f}')
    wandb.log({f'fold{fold_idx}/best_val_map': best_val})
    return save_path


def run(epochs: int = 15, lr: float = 1e-4, lora_r: int = 16,
        batch_size: int = 4, aug_factor: int = 3, patience: int = 3,
        base_model: str = DEFAULT_MODEL, rdrop_alpha: float = 0.5):

    os.makedirs(KFOLD_SAVE_DIR, exist_ok=True)
    os.makedirs('outputs/submissions', exist_ok=True)
    model_tag = base_model.split('/')[-1]

    wandb.init(
        project='23f2002777-t22026',
        name=f'kfold-{N_FOLDS}fold-{model_tag}-r{lora_r}-aug{aug_factor}-e{epochs}',
        config={
            'base_model': base_model, 'n_folds': N_FOLDS, 'lora_r': lora_r,
            'lora_alpha': lora_r * 2, 'epochs': epochs, 'lr': lr,
            'batch_size': batch_size, 'aug_factor': aug_factor,
            'loss': 'cross-entropy+rdrop', 'rdrop_alpha': rdrop_alpha, 'type': 'kfold-lora',
        },
    )

    print(f'Device: {DEVICE}')
    raw_train = load_train()
    test      = load_test()
    test = test.copy()
    test['prompt'] = test['prompt'].apply(strip_prompt)

    all_train = clean_and_dedup(raw_train)
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    indices = np.arange(len(all_train))

    # Accumulate test logits across folds: shape (len(test), 5)
    test_logits_sum = np.zeros((len(test), len(OPTION_COLS)))
    oof_preds, oof_actuals = [], []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(indices), start=1):
        print(f'\n=== Fold {fold_idx}/{N_FOLDS} ===')
        fold_train = all_train.iloc[train_idx].reset_index(drop=True)
        fold_val   = all_train.iloc[val_idx].reset_index(drop=True)
        print(f'  Train: {len(fold_train)} | Val: {len(fold_val)}')

        save_path = train_fold(
            fold_idx, fold_train, fold_val, base_model, tokenizer,
            epochs, lr, lora_r, batch_size, aug_factor, patience, rdrop_alpha,
        )

        # Reload best checkpoint for this fold
        base_clf = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=1, use_safetensors=True,
        )
        fold_model = PeftModel.from_pretrained(base_clf, save_path).to(DEVICE)
        fold_model.eval()

        # Score test set with this fold's model
        test_scores = score_df(fold_model, tokenizer, test)
        for opt_i, o in enumerate(OPTION_COLS):
            test_logits_sum[:, opt_i] += np.array(test_scores[o])

        # OOF predictions for reporting
        val_scores = score_df(fold_model, tokenizer, fold_val)
        for i, (_, row) in enumerate(fold_val.iterrows()):
            sims   = {o: val_scores[o][i] for o in OPTION_COLS}
            ranked = sorted(sims, key=sims.get, reverse=True)
            oof_preds.append(ranked[:3])
            oof_actuals.append(row['answer'])

        del fold_model
        torch.cuda.empty_cache()

    # Average logits → final ranking
    avg_logits = test_logits_sum / N_FOLDS
    test_preds = []
    for i in range(len(test)):
        scores = {o: avg_logits[i, opt_i] for opt_i, o in enumerate(OPTION_COLS)}
        ranked = sorted(scores, key=scores.get, reverse=True)
        test_preds.append(ranked[:3])

    oof_map = map_at_k(oof_actuals, oof_preds)
    print(f'\nOOF MAP@3 (all {N_FOLDS} folds): {oof_map:.4f}')
    wandb.log({'oof/map@3': oof_map})

    make_submission(test['id'].tolist(), test_preds, SUBMISSION_PATH)
    print(f'Submission saved to {SUBMISSION_PATH}')
    wandb.save(SUBMISSION_PATH)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',     type=int,   default=15)
    parser.add_argument('--lr',         type=float, default=1e-4)
    parser.add_argument('--lora-r',     type=int,   default=16)
    parser.add_argument('--batch-size', type=int,   default=4)
    parser.add_argument('--aug-factor', type=int,   default=3)
    parser.add_argument('--patience',   type=int,   default=3)
    parser.add_argument('--model',       type=str,   default=DEFAULT_MODEL)
    parser.add_argument('--rdrop-alpha', type=float, default=0.5)
    args = parser.parse_args()
    run(args.epochs, args.lr, args.lora_r, args.batch_size,
        args.aug_factor, args.patience, args.model, args.rdrop_alpha)
