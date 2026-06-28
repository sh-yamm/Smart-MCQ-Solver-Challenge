"""
M4: LoRA fine-tuning of DeBERTa-v3-small for MCQ answer ranking.

Formulates the task as binary classification on (prompt, option) pairs:
  - 1 positive pair per question  (prompt, correct_option)
  - 4 negative pairs per question (prompt, wrong_option)
  = 10,000 training pairs from 2,000 questions

Uses PEFT LoRA so only ~1% of parameters are trained, reducing overfitting
on the small dataset while still adapting the model to MCQ reasoning.

Usage:
    python scripts/finetune.py
    python scripts/finetune.py --epochs 5 --lr 2e-4 --lora-r 16
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch
import wandb
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from peft import get_peft_model, LoraConfig, TaskType
from tqdm import tqdm

from src.data import load_train, load_test, make_submission, OPTION_COLS
from src.metrics import map_at_k

BASE_MODEL   = 'microsoft/deberta-v3-small'
MODEL_SAVE   = 'outputs/models/deberta-lora'
SUBMISSION_PATH = 'outputs/submissions/finetune_submission.csv'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class MCQPairDataset(Dataset):
    def __init__(self, df, tokenizer, max_length: int = 512):
        self.pairs, self.labels = [], []
        for _, row in df.iterrows():
            for opt in OPTION_COLS:
                self.pairs.append((str(row['prompt']), str(row[opt])))
                self.labels.append(1 if opt == row['answer'] else 0)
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
        return {k: v.squeeze(0) for k, v in enc.items()}, torch.tensor(self.labels[idx], dtype=torch.float)


def build_lora_model(model_name: str, lora_r: int, lora_alpha: int):
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.1,
        target_modules=['query_proj', 'key_proj', 'value_proj'],
        bias='none',
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def evaluate(model, tokenizer, df, desc='Eval') -> float:
    model.eval()
    predictions, actuals = [], []
    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
            scores = {}
            for opt in OPTION_COLS:
                enc = tokenizer(
                    str(row['prompt']), str(row[opt]),
                    max_length=512, truncation=True,
                    padding='max_length', return_tensors='pt',
                ).to(DEVICE)
                logit = model(**enc).logits.squeeze().item()
                scores[opt] = logit
            ranked = sorted(scores, key=scores.get, reverse=True)
            predictions.append(ranked[:3])
            actuals.append(row['answer'])
    return map_at_k(actuals, predictions)


def run(epochs: int = 5, lr: float = 2e-4, lora_r: int = 8, batch_size: int = 16):
    os.makedirs('outputs/models', exist_ok=True)

    wandb.init(
        project='23f2002777-t22026',
        name=f'deberta-lora-r{lora_r}-e{epochs}',
        config={
            'base_model': BASE_MODEL, 'lora_r': lora_r,
            'lora_alpha': lora_r * 2, 'epochs': epochs,
            'lr': lr, 'batch_size': batch_size, 'device': DEVICE,
            'type': 'lora-finetune',
        },
    )

    print(f'Device: {DEVICE}')
    train = load_train()
    test  = load_test()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = build_lora_model(BASE_MODEL, lora_r=lora_r, lora_alpha=lora_r * 2).to(DEVICE)

    dataset = MCQPairDataset(train, tokenizer)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()

    # ── training loop ─────────────────────────────────────────────────────
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch, labels in tqdm(loader, desc=f'Epoch {epoch}/{epochs}'):
            batch   = {k: v.to(DEVICE) for k, v in batch.items()}
            labels  = labels.to(DEVICE)
            logits  = model(**batch).logits.squeeze(-1)
            loss    = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        train_map3 = evaluate(model, tokenizer, train, desc=f'Eval epoch {epoch}')
        print(f'Epoch {epoch} | loss: {avg_loss:.4f} | train MAP@3: {train_map3:.4f}')
        wandb.log({'epoch': epoch, 'train/loss': avg_loss, 'train/map@3': train_map3})

    # ── save model ────────────────────────────────────────────────────────
    model.save_pretrained(MODEL_SAVE)
    tokenizer.save_pretrained(MODEL_SAVE)
    print(f'Model saved to {MODEL_SAVE}')

    # ── test predictions ──────────────────────────────────────────────────
    model.eval()
    test_preds = []
    with torch.no_grad():
        for _, row in tqdm(test.iterrows(), total=len(test), desc='Test predict'):
            scores = {}
            for opt in OPTION_COLS:
                enc = tokenizer(
                    str(row['prompt']), str(row[opt]),
                    max_length=512, truncation=True,
                    padding='max_length', return_tensors='pt',
                ).to(DEVICE)
                scores[opt] = model(**enc).logits.squeeze().item()
            ranked = sorted(scores, key=scores.get, reverse=True)
            test_preds.append(ranked[:3])

    make_submission(test['id'].tolist(), test_preds, SUBMISSION_PATH)
    wandb.save(SUBMISSION_PATH)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',     type=int,   default=5)
    parser.add_argument('--lr',         type=float, default=2e-4)
    parser.add_argument('--lora-r',     type=int,   default=8)
    parser.add_argument('--batch-size', type=int,   default=16)
    args = parser.parse_args()
    run(args.epochs, args.lr, args.lora_r, args.batch_size)
