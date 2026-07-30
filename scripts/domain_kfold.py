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


# ═══════════════════════════════════════════════════════════════════════════
# Orchestration (Kaggle GPU). Heavy deps imported lazily inside functions.
# ═══════════════════════════════════════════════════════════════════════════
import torch.nn.functional as F

DEFAULT_MODEL   = 'microsoft/deberta-v3-base'
N_FOLDS         = 5
KFOLD_SAVE_DIR  = 'outputs/models/domain_kfold'
SUBMISSION_PATH = 'outputs/submissions/domain_kfold_submission.csv'
DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'


def get_hidden_size(model_name: str) -> int:
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(model_name).hidden_size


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


def build_lora_seqcls(model_name, lora_r, lora_alpha):
    """LoRA-wrap AutoModelForSequenceClassification(num_labels=1) — same strong
    pretrained-style head as the winning baseline (classifier + pooler saved in
    full via modules_to_save). Used by DomainAdditiveModel."""
    from transformers import AutoModelForSequenceClassification
    from peft import get_peft_model, LoraConfig, TaskType
    base = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=1, use_safetensors=True)
    cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.1,
        target_modules=['query_proj', 'key_proj', 'value_proj'],
        modules_to_save=['classifier', 'pooler'], bias='none',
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


def train_fold(fold_idx, train_df, val_df, tr_feats, val_feats, tr_embs, tr_domains,
               tr_pools, base_model, tokenizer, args):
    from src.metrics import map_at_k
    from src.domain_model import DomainAdditiveModel
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup
    import wandb

    save_path = os.path.join(KFOLD_SAVE_DIR, f'fold_{fold_idx}')
    os.makedirs(save_path, exist_ok=True)

    encoder = build_lora_seqcls(base_model, args.lora_r, args.lora_r * 2)
    encoder.enable_input_require_grads()
    encoder.gradient_checkpointing_enable()
    model = DomainAdditiveModel(encoder,
                                domain_feat_dim=args.n_domains + 384).to(DEVICE)

    hard_negs = build_hard_negatives(train_df, tr_embs, tr_domains, tr_pools,
                                     top_k=5, domain_negatives=args.domain_negatives)
    dataset = DomainMCQDataset(
        train_df, tokenizer, tr_feats, tr_embs, tr_domains, tr_pools,
        max_length=args.max_length, aug_factor=args.aug_factor, hard_negs=hard_negs,
        domain_negatives=args.domain_negatives, inject_context=args.inject_context,
        context_k=args.context_k)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=domain_collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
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
            logits1 = []
            for enc in encs:
                e = {k: v.to(DEVICE) for k, v in enc.items()}
                logits1.append(model(input_ids=e['input_ids'],
                                     attention_mask=e['attention_mask'],
                                     domain_feature=dom_feats))
            l1 = torch.stack(logits1, dim=1)
            if args.rdrop_alpha > 0:
                # second forward for R-Drop consistency regularisation
                logits2 = []
                for enc in encs:
                    e = {k: v.to(DEVICE) for k, v in enc.items()}
                    logits2.append(model(input_ids=e['input_ids'],
                                         attention_mask=e['attention_mask'],
                                         domain_feature=dom_feats))
                l2 = torch.stack(logits2, dim=1)
                ce = (F.cross_entropy(l1, labels) + F.cross_entropy(l2, labels)) / 2
                p1, p2 = F.softmax(l1, -1), F.softmax(l2, -1)
                kl = (F.kl_div(p1.log(), p2, reduction='batchmean') +
                      F.kl_div(p2.log(), p1, reduction='batchmean')) / 2
                loss = ce + args.rdrop_alpha * kl
            else:
                loss = F.cross_entropy(l1, labels)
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
        avg_loss = total_loss / max(len(loader), 1)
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


def run(args):
    import wandb
    from sklearn.model_selection import KFold
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import PeftModel
    from src.data import load_train, load_test, make_submission
    from src.domains import DomainModel, encode_prompts
    from src.domain_model import DomainAdditiveModel
    from src.metrics import map_at_k

    n_folds = args.n_folds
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
        f_dim = args.n_domains + 384
        train_feats = np.zeros((len(all_train), f_dim), dtype='float32')
        test_feats = np.zeros((len(test), f_dim), dtype='float32')

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Always use the canonical 5-fold split (random_state=42 matches the
    # baseline); --n-folds only limits how many of those folds are run.
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    indices = np.arange(len(all_train))
    test_logits_sum = np.zeros((len(test), len(OPTION_COLS)))
    oof_preds, oof_actuals = [], []
    folds_run = 0

    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(indices), start=1):
        if fold_idx > n_folds:
            break
        print(f'\n=== Fold {fold_idx}/{n_folds} ===')
        tr = all_train.iloc[tr_idx].reset_index(drop=True)
        va = all_train.iloc[va_idx].reset_index(drop=True)
        tr_embs, va_embs = train_embs[tr_idx], train_embs[va_idx]
        tr_feats, va_feats = train_feats[tr_idx], train_feats[va_idx]
        tr_dom, va_dom = train_domains[tr_idx], train_domains[va_idx]
        tr_pools = DomainPools(tr_embs, tr_dom)

        save_path, _ = train_fold(fold_idx, tr, va, tr_feats, va_feats, tr_embs,
                                  tr_dom, tr_pools, args.model, tokenizer, args)

        base = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=1, use_safetensors=True)
        enc = PeftModel.from_pretrained(base, save_path)
        fold_model = DomainAdditiveModel(enc,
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

        folds_run += 1
        del fold_model
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()

    avg_logits = test_logits_sum / max(folds_run, 1)
    test_preds = []
    for i in range(len(test)):
        scores = {o: avg_logits[i, opt_i] for opt_i, o in enumerate(OPTION_COLS)}
        test_preds.append(sorted(scores, key=scores.get, reverse=True)[:3])

    oof_map = map_at_k(oof_actuals, oof_preds)
    print(f'\nOOF MAP@3 ({folds_run} folds): {oof_map:.4f}')
    wandb.log({'oof/map@3': oof_map})
    make_submission(test['id'].tolist(), test_preds, SUBMISSION_PATH)
    print(f'Submission saved to {SUBMISSION_PATH}')
    wandb.save(SUBMISSION_PATH)
    wandb.finish()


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
    p.add_argument('--n-folds', type=int, default=N_FOLDS)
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
