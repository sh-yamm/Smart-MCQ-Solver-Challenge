"""
M4: LoRA fine-tuning of DeBERTa-v3-small for MCQ answer ranking.

Formulates the task as binary classification on (prompt, option) pairs:
  - 1 positive pair per question  (prompt, correct_option)
  - 4 negative pairs per question (prompt, wrong_option)

Generalisation improvements over naive fine-tuning:
  - Boilerplate prefix stripping  ("Which of the following is correct?", etc.)
  - Deduplication of exact/near-exact training questions
  - Label smoothing (0.1) prevents memorising recycled option texts
  - Option-order shuffling augmentation: each question is repeated N times
    with options randomly permuted so the model can't learn position bias
  - 15% validation split with early stopping on val MAP@3
  - Larger weight decay (0.05) for stronger L2 regularisation

Usage:
    python scripts/finetune.py
    python scripts/finetune.py --epochs 10 --batch-size 32 --aug-factor 3
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import argparse
import random
import numpy as np
import torch
import wandb
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from peft import get_peft_model, LoraConfig, TaskType
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k

BASE_MODEL   = 'microsoft/deberta-v3-small'
MODEL_SAVE   = 'outputs/models/deberta-lora'
SUBMISSION_PATH = 'outputs/submissions/finetune_submission.csv'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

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
    print(f'Dedup: {before} -> {len(df)} rows ({before - len(df)} removed)')
    return df


class MCQPairDataset(Dataset):
    """
    Builds (prompt, option) pairs with label smoothing and optional
    option-order shuffling augmentation.

    aug_factor: how many times to repeat each question with shuffled option
                order. 1 = no augmentation (original order only).
    """
    def __init__(self, df, tokenizer, max_length: int = 256,
                 label_smooth: float = 0.1, aug_factor: int = 1):
        self.pairs, self.labels = [], []
        rng = random.Random(42)

        for _ in range(aug_factor):
            for _, row in df.iterrows():
                opts = OPTION_COLS[:]
                rng.shuffle(opts)
                for opt in opts:
                    self.pairs.append((str(row['prompt']), str(row[opt])))
                    label = 1.0 if opt == row['answer'] else 0.0
                    smoothed = label * (1 - label_smooth) + (1 - label) * label_smooth
                    self.labels.append(smoothed)

        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.pairs[idx][0], self.pairs[idx][1],
            max_length=self.max_length, truncation=True,
            padding='max_length', return_tensors='pt',
        )
        return {k: v.squeeze(0) for k, v in enc.items()}, \
               torch.tensor(self.labels[idx], dtype=torch.float)


def build_lora_model(model_name: str, lora_r: int, lora_alpha: int):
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
    model.print_trainable_parameters()
    return model


def evaluate(model, tokenizer, df, desc='Eval', batch_size: int = 32) -> float:
    """Batched eval across all 5 options per question."""
    model.eval()
    prompts = [str(r['prompt']) for _, r in df.iterrows()]
    options = {o: [str(r[o]) for _, r in df.iterrows()] for o in OPTION_COLS}

    all_scores = {o: [] for o in OPTION_COLS}
    for o in OPTION_COLS:
        for start in range(0, len(prompts), batch_size):
            enc = tokenizer(
                prompts[start:start+batch_size],
                options[o][start:start+batch_size],
                max_length=256, truncation=True, padding=True, return_tensors='pt',
            )
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            with torch.no_grad():
                logits = model(**enc).logits.squeeze(-1).cpu().tolist()
            if isinstance(logits, float):
                logits = [logits]
            all_scores[o].extend(logits)

    predictions, actuals = [], []
    for i, (_, row) in enumerate(df.iterrows()):
        sims = {o: all_scores[o][i] for o in OPTION_COLS}
        ranked = sorted(sims, key=sims.get, reverse=True)
        predictions.append(ranked[:3])
        actuals.append(row['answer'])

    return map_at_k(actuals, predictions)


def run(epochs: int = 10, lr: float = 1e-4, lora_r: int = 8,
        batch_size: int = 16, aug_factor: int = 3, label_smooth: float = 0.1,
        patience: int = 3):
    os.makedirs('outputs/models', exist_ok=True)

    wandb.init(
        project='23f2002777-t22026',
        name=f'deberta-lora-r{lora_r}-aug{aug_factor}-e{epochs}',
        config={
            'base_model': BASE_MODEL, 'lora_r': lora_r,
            'lora_alpha': lora_r * 2, 'epochs': epochs,
            'lr': lr, 'batch_size': batch_size, 'device': DEVICE,
            'aug_factor': aug_factor, 'label_smooth': label_smooth,
            'type': 'lora-finetune-v2',
        },
    )

    print(f'Device: {DEVICE}')
    raw_train = load_train()
    test      = load_test()

    # clean test prompts too (no dedup on test)
    test = test.copy()
    test['prompt'] = test['prompt'].apply(strip_prompt)

    # clean + dedup training data
    all_train = clean_and_dedup(raw_train)

    # 85/15 train/val split
    train_df, val_df = train_test_split(all_train, test_size=0.15, random_state=42)
    print(f'Train: {len(train_df)} | Val: {len(val_df)}')

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = build_lora_model(BASE_MODEL, lora_r=lora_r, lora_alpha=lora_r * 2).to(DEVICE)

    dataset = MCQPairDataset(train_df, tokenizer, aug_factor=aug_factor,
                             label_smooth=label_smooth)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    total_steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 5,
        num_training_steps=total_steps,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()

    best_val, no_improve = 0.0, 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch, labels in tqdm(loader, desc=f'Epoch {epoch}/{epochs}'):
            batch  = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = labels.to(DEVICE)
            logits = model(**batch).logits.squeeze(-1)
            loss   = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss  = total_loss / len(loader)
        train_map = evaluate(model, tokenizer, train_df, desc=f'Train epoch {epoch}')
        val_map   = evaluate(model, tokenizer, val_df,   desc=f'Val   epoch {epoch}')

        print(f'Epoch {epoch} | loss: {avg_loss:.4f} | train MAP@3: {train_map:.4f} | val MAP@3: {val_map:.4f}')
        wandb.log({
            'epoch': epoch,
            'train/loss': avg_loss,
            'train/map@3': train_map,
            'val/map@3': val_map,
        })

        if val_map > best_val:
            best_val = val_map
            no_improve = 0
            model.save_pretrained(MODEL_SAVE)
            tokenizer.save_pretrained(MODEL_SAVE)
            print(f'  -> Best val MAP@3 {best_val:.4f} — model saved')
        else:
            no_improve += 1
            print(f'  -> No improvement ({no_improve}/{patience})')
            if no_improve >= patience:
                print('Early stopping.')
                break

    print(f'Best val MAP@3: {best_val:.4f}')
    wandb.log({'best_val/map@3': best_val})

    # reload best checkpoint for test predictions
    from peft import PeftModel
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=1, use_safetensors=True,
    )
    model = PeftModel.from_pretrained(base, MODEL_SAVE).to(DEVICE)
    model.eval()

    test_preds = []
    for _, row in tqdm(test.iterrows(), total=len(test), desc='Test predict'):
        scores = {}
        for opt in OPTION_COLS:
            enc = tokenizer(
                str(row['prompt']), str(row[opt]),
                max_length=256, truncation=True,
                padding='max_length', return_tensors='pt',
            ).to(DEVICE)
            with torch.no_grad():
                scores[opt] = model(**enc).logits.squeeze().item()
        ranked = sorted(scores, key=scores.get, reverse=True)
        test_preds.append(ranked[:3])

    make_submission(test['id'].tolist(), test_preds, SUBMISSION_PATH)
    wandb.save(SUBMISSION_PATH)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',       type=int,   default=10)
    parser.add_argument('--lr',           type=float, default=1e-4)
    parser.add_argument('--lora-r',       type=int,   default=8)
    parser.add_argument('--batch-size',   type=int,   default=16)
    parser.add_argument('--aug-factor',   type=int,   default=3)
    parser.add_argument('--label-smooth', type=float, default=0.1)
    parser.add_argument('--patience',     type=int,   default=3)
    args = parser.parse_args()
    run(args.epochs, args.lr, args.lora_r, args.batch_size,
        args.aug_factor, args.label_smooth, args.patience)
