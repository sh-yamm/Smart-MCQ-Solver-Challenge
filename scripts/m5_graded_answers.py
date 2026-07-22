"""
Milestone 5 Graded Quiz — Ensembling, TTA, and MAP@3
Roll: 23f2002777

Setup:
  DeBERTa : microsoft/deberta-v3-small  (AutoModelForSequenceClassification, num_labels=5)
  RoBERTa : roberta-base                (AutoModelForSequenceClassification, num_labels=5)

Label mapping: 0=A  1=B  2=C  3=D  4=E

Usage:
    py -3.11 scripts/m5_graded_answers.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

from src.data import load_train, load_test
from src.metrics import map_at_k

DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
OPTIONS    = ['A', 'B', 'C', 'D', 'E']
DEBERTA_ID = 'microsoft/deberta-v3-small'
ROBERTA_ID = 'roberta-base'

print(f'Device: {DEVICE}')

# ── helpers ────────────────────────────────────────────────────────────────────

def format_mcq(row) -> str:
    """Format one MCQ row as a single string for 5-class classification."""
    return (f"{row['prompt']}\n"
            f"A) {row['A']}\nB) {row['B']}\nC) {row['C']}\n"
            f"D) {row['D']}\nE) {row['E']}")


def get_probs(model, tokenizer, text: str) -> np.ndarray:
    """Run one forward pass and return softmax probabilities (shape 5,)."""
    enc = tokenizer(text, return_tensors='pt', truncation=True,
                    max_length=512, padding=True)
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits          # shape (1, 5)
    return F.softmax(logits, dim=-1).cpu().numpy()[0]   # shape (5,)


def probs_to_top3(probs: np.ndarray) -> list:
    """Return top-3 option letters sorted by descending probability."""
    ranked_idx = np.argsort(probs)[::-1]
    return [OPTIONS[i] for i in ranked_idx[:3]]


# ── load models ────────────────────────────────────────────────────────────────

print('\nLoading DeBERTa...')
deb_tok   = AutoTokenizer.from_pretrained(DEBERTA_ID)
deb_model = AutoModelForSequenceClassification.from_pretrained(
    DEBERTA_ID, num_labels=5, use_safetensors=True).to(DEVICE)
deb_model.eval()

print('Loading RoBERTa...')
rob_tok   = AutoTokenizer.from_pretrained(ROBERTA_ID)
rob_model = AutoModelForSequenceClassification.from_pretrained(
    ROBERTA_ID, num_labels=5, use_safetensors=True).to(DEVICE)
rob_model.eval()

train = load_train()
test  = load_test()

# ── Q1: DeBERTa probabilities for row 25 ──────────────────────────────────────

print('\n=== Q1: DeBERTa probabilities for test row 25 ===')
row25      = test.iloc[25]
text25     = format_mcq(row25)
deb_probs  = get_probs(deb_model, deb_tok, text25)

print('DeBERTa probabilities:')
for opt, p in zip(OPTIONS, deb_probs):
    print(f'  {opt}: {p:.4f}')
best_deb_idx = int(np.argmax(deb_probs))
print(f'Q1: {OPTIONS[best_deb_idx]}, {deb_probs[best_deb_idx]:.4f}')

# ── Q2: Simple average ensemble for row 25 ────────────────────────────────────

print('\n=== Q2: Simple average ensemble (row 25) ===')
rob_probs   = get_probs(rob_model, rob_tok, text25)
avg_probs   = (deb_probs + rob_probs) / 2

print('RoBERTa probabilities:')
for opt, p in zip(OPTIONS, rob_probs):
    print(f'  {opt}: {p:.4f}')
print('Averaged probabilities:')
for opt, p in zip(OPTIONS, avg_probs):
    print(f'  {opt}: {p:.4f}')
best_avg_idx = int(np.argmax(avg_probs))
print(f'Q2: {OPTIONS[best_avg_idx]}')

# ── Q3: Weighted ensemble for row 25 ──────────────────────────────────────────

print('\n=== Q3: Weighted ensemble 0.7*DeBERTa + 0.3*RoBERTa (row 25) ===')
w_probs = 0.7 * deb_probs + 0.3 * rob_probs

print('Weighted probabilities:')
for opt, p in zip(OPTIONS, w_probs):
    print(f'  {opt}: {p:.4f}')
best_w_idx = int(np.argmax(w_probs))
print(f'Q3: {OPTIONS[best_w_idx]}')

# ── Q4: Top-3 string for row 25 ───────────────────────────────────────────────

print('\n=== Q4: Top-3 prediction string for row 25 ===')
top3_25 = probs_to_top3(w_probs)
print(f'Q4: {" ".join(top3_25)}')

# ── Q5: Run weighted ensemble on all test rows, save submission ───────────────

print('\n=== Q5: Full test submission with weighted ensemble ===')
os.makedirs('outputs/submissions', exist_ok=True)

ids, preds = [], []
for _, row in tqdm(test.iterrows(), total=len(test), desc='Test inference'):
    text   = format_mcq(row)
    d_prob = get_probs(deb_model, deb_tok, text)
    r_prob = get_probs(rob_model, rob_tok, text)
    w_prob = 0.7 * d_prob + 0.3 * r_prob
    ids.append(row['id'])
    preds.append(' '.join(probs_to_top3(w_prob)))

sub_df = pd.DataFrame({'id': ids, 'prediction': preds})
sub_df.to_csv('outputs/submissions/m5_submission.csv', index=False)
print(f'Q5: {len(sub_df)}')

# ── Q6: TTA — original vs instruction-augmented prompt (first 50 test rows) ───

print('\n=== Q6: TTA comparison on first 50 test rows ===')
TTA_PREFIX = "Answer the following multiple-choice question carefully:"

different = 0
for i in range(50):
    row  = test.iloc[i]

    # original prompt
    orig_text = format_mcq(row)
    p_orig    = get_probs(deb_model, deb_tok, orig_text)

    # instruction-augmented prompt
    aug_row   = row.copy()
    aug_row['prompt'] = f"{TTA_PREFIX} {row['prompt']}"
    aug_text  = format_mcq(aug_row)
    p_aug     = get_probs(deb_model, deb_tok, aug_text)

    # average both passes
    p_tta = (p_orig + p_aug) / 2

    top1_orig = OPTIONS[int(np.argmax(p_orig))]
    top1_tta  = OPTIONS[int(np.argmax(p_tta))]

    if top1_orig != top1_tta:
        different += 1

print(f'Q6: {different}')

# ── Q7: DeBERTa vs Weighted Ensemble Top-1 (first 100 test rows) ──────────────

print('\n=== Q7: DeBERTa vs Weighted Ensemble Top-1 (100 rows) ===')
diff_top1 = 0
for i in range(100):
    row    = test.iloc[i]
    text   = format_mcq(row)
    d_prob = get_probs(deb_model, deb_tok, text)
    r_prob = get_probs(rob_model, rob_tok, text)
    w_prob = 0.7 * d_prob + 0.3 * r_prob

    if OPTIONS[int(np.argmax(d_prob))] != OPTIONS[int(np.argmax(w_prob))]:
        diff_top1 += 1

print(f'Q7: {diff_top1}')

# ── Q8: Confidence gain (first 100 test rows) ─────────────────────────────────

print('\n=== Q8: Positive confidence gain (100 rows) ===')
pos_gain = 0
for i in range(100):
    row    = test.iloc[i]
    text   = format_mcq(row)
    d_prob = get_probs(deb_model, deb_tok, text)
    r_prob = get_probs(rob_model, rob_tok, text)
    w_prob = 0.7 * d_prob + 0.3 * r_prob

    deb_conf = float(np.max(d_prob))
    ens_conf = float(np.max(w_prob))
    if ens_conf > deb_conf:
        pos_gain += 1

print(f'Q8: {pos_gain}')

# ── Q9: Top-3 ordering changes (first 100 test rows) ──────────────────────────

print('\n=== Q9: Top-3 ordering changes after ensembling (100 rows) ===')
changed = 0
for i in range(100):
    row    = test.iloc[i]
    text   = format_mcq(row)
    d_prob = get_probs(deb_model, deb_tok, text)
    r_prob = get_probs(rob_model, rob_tok, text)
    w_prob = 0.7 * d_prob + 0.3 * r_prob

    top3_deb = probs_to_top3(d_prob)
    top3_ens = probs_to_top3(w_prob)

    if top3_deb != top3_ens:
        changed += 1

print(f'Q9: {changed}')

# ── Q10: MAP@3 on first 100 train rows using weighted ensemble ─────────────────

print('\n=== Q10: MAP@3 on first 100 train rows (weighted ensemble) ===')
preds_100, actuals_100 = [], []
for i in range(100):
    row    = train.iloc[i]
    text   = format_mcq(row)
    d_prob = get_probs(deb_model, deb_tok, text)
    r_prob = get_probs(rob_model, rob_tok, text)
    w_prob = 0.7 * d_prob + 0.3 * r_prob

    preds_100.append(probs_to_top3(w_prob))
    actuals_100.append(row['answer'])

map3 = map_at_k(actuals_100, preds_100)
print(f'Q10: {map3:.4f}')

# ── Final answers ──────────────────────────────────────────────────────────────

print('\n' + '='*50)
print('FINAL ANSWERS')
print('='*50)
print(f'Q1:  {OPTIONS[best_deb_idx]}, {deb_probs[best_deb_idx]:.4f}')
print(f'Q2:  {OPTIONS[best_avg_idx]}')
print(f'Q3:  {OPTIONS[best_w_idx]}')
print(f'Q4:  {" ".join(top3_25)}')
print(f'Q5:  {len(sub_df)}')
print(f'Q6:  {different}')
print(f'Q7:  {diff_top1}')
print(f'Q8:  {pos_gain}')
print(f'Q9:  {changed}')
print(f'Q10: {map3:.4f}')
