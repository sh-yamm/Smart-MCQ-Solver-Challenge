"""
Milestone 3 Graded Quiz - Q1 through Q8
Run: py -3.11 scripts/m3_graded_answers.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, pipeline

from src.data import load_train

OPTION_COLS = ['A', 'B', 'C', 'D', 'E']

print(f"CUDA: {torch.cuda.is_available()}")
device = 0 if torch.cuda.is_available() else -1

train = load_train()

# ── Build KB + FAISS index ────────────────────────────────────────────────────
print("\nBuilding knowledge base...")
kb = []
for _, row in train.iterrows():
    kb.append(str(row[row['answer']]))

print("Encoding KB with all-MiniLM-L6-v2...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
kb_embs = embedder.encode(kb, show_progress_bar=True, batch_size=64).astype('float32')
index = faiss.IndexFlatL2(kb_embs.shape[1])
index.add(kb_embs)
print(f"Index built: {index.ntotal} vectors, dim={kb_embs.shape[1]}")

# ── Shared setup for row 150 ──────────────────────────────────────────────────
row_150   = train.iloc[150]
prompt_150 = str(row_150['prompt'])
labels_150 = [str(row_150[c]) for c in OPTION_COLS]
ans_150    = str(row_150[row_150['answer']])

print("\nLoading zero-shot classifier (facebook/bart-large-mnli)...")
zs = pipeline("zero-shot-classification",
              model="facebook/bart-large-mnli", device=device)

# ── Q1 ────────────────────────────────────────────────────────────────────────
print("\n=== Q1: Zero-shot on row 150 ===")
res1 = zs(prompt_150, candidate_labels=labels_150)
q1_score = res1['scores'][res1['labels'].index(ans_150)]
print(f"Correct answer: {ans_150[:60]}")
print(f"Q1 answer: {q1_score:.3f}")

# ── Q2 ────────────────────────────────────────────────────────────────────────
print("\n=== Q2: FAISS top-10 for row 150 ===")
emb_150 = embedder.encode([prompt_150]).astype('float32')
_, I10  = index.search(emb_150, 10)
retrieved_10 = I10[0].tolist()
print(f"Top-10 KB indices: {retrieved_10}")
if 150 in retrieved_10:
    q2_rank = retrieved_10.index(150) + 1
    print(f"Q2 answer: rank {q2_rank}")
else:
    q2_rank = "not in top-10"
    print(f"Q2: KB[150] not found in top-10!")

# ── Q3 ────────────────────────────────────────────────────────────────────────
print("\n=== Q3: Cross-encoder rerank top-10 ===")
ce = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
docs_10 = [kb[i] for i in retrieved_10]
ce_scores = ce.predict([[prompt_150, d] for d in docs_10])
ce_order  = sorted(range(10), key=lambda i: ce_scores[i], reverse=True)
true_doc  = kb[150]
try:
    local_idx = docs_10.index(true_doc)
    q3_rank   = ce_order.index(local_idx) + 1
except ValueError:
    q3_rank   = "true doc not in retrieved set"
print(f"CE scores: {[round(s,3) for s in ce_scores]}")
print(f"Q3 answer: rank {q3_rank}")

# ── Q4 ────────────────────────────────────────────────────────────────────────
print("\n=== Q4: Token count for row 42 RAG string ===")
row_42    = train.iloc[42]
prompt_42 = str(row_42['prompt'])
emb_42    = embedder.encode([prompt_42]).astype('float32')
_, I42    = index.search(emb_42, 5)
docs_42   = [kb[i] for i in I42[0]]
concat_42 = " ".join(docs_42)
rag_42    = f"Context: {concat_42} Question: {prompt_42}"
bert_tok  = AutoTokenizer.from_pretrained("bert-base-uncased")
q4_tokens = len(bert_tok(rag_42, truncation=False)['input_ids'])
print(f"RAG string (first 200 chars): {rag_42[:200]}")
print(f"Q4 answer: {q4_tokens} tokens")

# ── Q5 ────────────────────────────────────────────────────────────────────────
print("\n=== Q5: RAG with TRUE document for row 150 ===")
rag_true = f"Context: {true_doc} Question: {prompt_150}"
res5     = zs(rag_true, candidate_labels=labels_150)
q5_score = res5['scores'][res5['labels'].index(ans_150)]
print(f"Q5 answer: {q5_score:.3f}")

# ── Q6 ────────────────────────────────────────────────────────────────────────
print("\n=== Q6: Adversarial RAG with KB[999] ===")
adv_doc  = kb[999]
rag_adv  = f"Context: {adv_doc} Question: {prompt_150}"
res6     = zs(rag_adv, candidate_labels=labels_150)
q6_score = res6['scores'][res6['labels'].index(ans_150)]
print(f"Adversarial doc (KB[999]): {adv_doc[:80]}")
print(f"Q6 answer: {q6_score:.3f}")

# ── Q7 ────────────────────────────────────────────────────────────────────────
print("\n=== Q7: Hit rate, first 100 rows, k=5 ===")
hits = 0
for i in range(100):
    r = train.iloc[i]
    correct_text = str(r[r['answer']])
    emb_i = embedder.encode([str(r['prompt'])]).astype('float32')
    _, Ii = index.search(emb_i, 5)
    retrieved_docs = [kb[j] for j in Ii[0]]
    if any(correct_text in doc for doc in retrieved_docs):
        hits += 1
q7_hitrate = hits / 100 * 100
print(f"Hits: {hits}/100")
print(f"Q7 answer: {q7_hitrate:.1f}%")

# ── Q8 ────────────────────────────────────────────────────────────────────────
print("\n=== Q8: Full RAG pipeline MAP@3, first 20 rows ===")

def ap_at_3(correct_letter, ranked_letters):
    for rank, letter in enumerate(ranked_letters[:3], start=1):
        if letter == correct_letter:
            return 1.0 / rank
    return 0.0

ap_scores = []
for i in range(20):
    r = train.iloc[i]
    prompt_i      = str(r['prompt'])
    correct_letter = r['answer']
    options       = {c: str(r[c]) for c in OPTION_COLS}

    # Retrieve k=5
    emb_i = embedder.encode([prompt_i]).astype('float32')
    _, Ii = index.search(emb_i, 5)
    docs_5 = [kb[j] for j in Ii[0]]

    # Rerank → best doc
    ce_i   = ce.predict([[prompt_i, d] for d in docs_5])
    best_doc = docs_5[int(np.argmax(ce_i))]

    # Augment
    rag_i = f"Context: {best_doc} Question: {prompt_i}"

    # Zero-shot predict
    cand_labels = [options[c] for c in OPTION_COLS]
    res_i = zs(rag_i, candidate_labels=cand_labels)

    # Map option texts back to letters
    text_to_letter = {options[c]: c for c in OPTION_COLS}
    ranked_letters = [text_to_letter[lbl] for lbl in res_i['labels']]

    ap = ap_at_3(correct_letter, ranked_letters)
    ap_scores.append(ap)
    print(f"  Row {i:2d} | correct={correct_letter} | top3={ranked_letters[:3]} | AP={ap:.3f}")

q8_map = float(np.mean(ap_scores))
print(f"Q8 answer: MAP@3 = {q8_map:.3f}")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "="*50)
print("FINAL ANSWERS")
print("="*50)
print(f"Q1: {q1_score:.3f}")
print(f"Q2: {q2_rank}")
print(f"Q3: {q3_rank}")
print(f"Q4: {q4_tokens}")
print(f"Q5: {q5_score:.3f}")
print(f"Q6: {q6_score:.3f}")
print(f"Q7: {q7_hitrate:.1f}%")
print(f"Q8: {q8_map:.3f}")
