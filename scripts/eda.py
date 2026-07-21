"""
Exploratory Data Analysis -- Smart MCQ Solver Challenge
Run: py -3.11 scripts/eda.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data import load_train, load_test

OPTION_COLS = ['A', 'B', 'C', 'D', 'E']
SEP = '=' * 60

def section(title):
    print(f'\n{SEP}')
    print(f'  {title}')
    print(SEP)

train = load_train()
test  = load_test()
total = len(train)

# ===========================================================
# 1. BASIC OVERVIEW
# ===========================================================
section('1. BASIC OVERVIEW')

print(f'Train shape : {train.shape}')
print(f'Test shape  : {test.shape}')
print(f'Columns     : {list(train.columns)}')
print(f'\nMissing values in train:')
print(train.isnull().sum().to_string())
print(f'\nData types:')
print(train.dtypes.to_string())

print(f'\n--- Sample rows ---')
for i in [0, 1, 150]:
    r = train.iloc[i]
    print(f'\nRow {i}:')
    print(f'  Prompt : {str(r["prompt"])[:100]}')
    for o in OPTION_COLS:
        marker = ' <-- CORRECT' if o == r['answer'] else ''
        print(f'  {o}      : {str(r[o])[:80]}{marker}')

# ===========================================================
# 2. ANSWER DISTRIBUTION
# ===========================================================
section('2. ANSWER (LABEL) DISTRIBUTION')

dist = train['answer'].value_counts().sort_index()
print(f'{"Option":<8} {"Count":<8} {"Pct":>6}   Bar')
for opt, cnt in dist.items():
    bar = '#' * int(cnt / total * 40)
    print(f'{opt:<8} {cnt:<8} {cnt/total*100:>5.1f}%   {bar}')

print(f'\nMost common answer : {dist.idxmax()} ({dist.max()} times)')
print(f'Least common answer: {dist.idxmin()} ({dist.min()} times)')
print(f'Imbalance ratio    : {dist.max()/dist.min():.2f}x')

# ===========================================================
# 3. DUPLICATE ANALYSIS
# ===========================================================
section('3. DUPLICATE ANALYSIS')

exact_dups    = train.duplicated(subset='prompt', keep=False).sum()
unique_exact  = train['prompt'].nunique()
print(f'Total rows              : {total}')
print(f'Exact duplicate prompts : {exact_dups} rows ({exact_dups/total*100:.1f}%)')
print(f'Unique prompts (exact)  : {unique_exact}')

PREFIXES = [
    r'^Which of the following is correct\?\s*',
    r'^Select the most accurate option:\s*',
    r'^Identify the correct statement:\s*',
    r'^Pick the best possible answer:\s*',
    r'^Determine the correct option:\s*',
]
SUFFIX = r'\s+among the listed options\.?\s*$'

def strip_prompt(text):
    for p in PREFIXES:
        text = re.sub(p, '', str(text), flags=re.IGNORECASE)
    return re.sub(SUFFIX, '', text, flags=re.IGNORECASE).strip()

train['clean_prompt'] = train['prompt'].apply(strip_prompt)
unique_clean   = train['clean_prompt'].nunique()
dups_after_strip = total - unique_clean

print(f'\nAfter boilerplate stripping:')
print(f'Unique prompts          : {unique_clean}')
print(f'Removed as duplicates   : {dups_after_strip} rows ({dups_after_strip/total*100:.1f}%)')

prefix_names = [
    'Which of the following is correct?',
    'Select the most accurate option:',
    'Identify the correct statement:',
    'Pick the best possible answer:',
    'Determine the correct option:',
]
print(f'\nBoilerplate prefix frequency:')
prefix_counts = []
for label, pattern in zip(prefix_names, PREFIXES):
    count = train['prompt'].str.contains(pattern, flags=re.IGNORECASE, regex=True).sum()
    prefix_counts.append(count)
    print(f'  {label:<40} : {count:>4} ({count/total*100:.1f}%)')
no_prefix = total - sum(prefix_counts)
print(f'  {"No prefix (clean)":<40} : {no_prefix:>4} ({no_prefix/total*100:.1f}%)')

# ===========================================================
# 4. TEXT LENGTH ANALYSIS
# ===========================================================
section('4. TEXT LENGTH ANALYSIS (characters)')

train['prompt_len']  = train['clean_prompt'].str.len()
for col in OPTION_COLS:
    train[f'{col}_len'] = train[col].astype(str).str.len()
train['avg_opt_len'] = train[[f'{c}_len' for c in OPTION_COLS]].mean(axis=1)
train['correct_len'] = train.apply(lambda r: len(str(r[r['answer']])), axis=1)
train['wrong_len']   = train.apply(
    lambda r: np.mean([len(str(r[o])) for o in OPTION_COLS if o != r['answer']]), axis=1
)

def stats(series, label):
    print(f'{label:<28}  min={series.min():>4.0f}  median={series.median():>6.0f}'
          f'  mean={series.mean():>6.0f}  max={series.max():>5.0f}  std={series.std():>5.0f}')

stats(train['prompt_len'],   'Prompt length')
stats(train['avg_opt_len'],  'Avg option length')
stats(train['correct_len'],  'Correct option length')
stats(train['wrong_len'],    'Wrong option length (avg)')

print(f'\nCorrect options longer than wrong on avg: '
      f'{(train["correct_len"] > train["wrong_len"]).mean()*100:.1f}% of questions')

print(f'\nPrompt length buckets:')
bins   = [0, 50, 100, 150, 200, 300, 500, 9999]
labels_ = ['<50','50-100','100-150','150-200','200-300','300-500','>500']
for lo, hi, lbl in zip(bins, bins[1:], labels_):
    cnt = ((train['prompt_len'] >= lo) & (train['prompt_len'] < hi)).sum()
    bar = '#' * int(cnt / total * 30)
    print(f'  {lbl:<10} {cnt:>4} ({cnt/total*100:.1f}%)  {bar}')

# ===========================================================
# 5. OPTION TEXT REUSE (memorisation risk)
# ===========================================================
section('5. OPTION TEXT REUSE  (memorisation risk)')

all_option_texts = [str(train.iloc[i][o]) for i in range(total) for o in OPTION_COLS]
correct_texts    = [str(train.iloc[i][train.iloc[i]['answer']]) for i in range(total)]
wrong_texts      = [str(train.iloc[i][o]) for i in range(total)
                    for o in OPTION_COLS if o != train.iloc[i]['answer']]

unique_all     = len(set(all_option_texts))
unique_correct = len(set(correct_texts))
unique_wrong   = len(set(wrong_texts))
correct_in_wrong = len(set(correct_texts) & set(wrong_texts))

print(f'Total option slots              : {len(all_option_texts):>5}  (2000 rows x 5)')
print(f'Unique option texts             : {unique_all:>5}  ({unique_all/len(all_option_texts)*100:.1f}% unique)')
print(f'Unique CORRECT texts            : {unique_correct:>5}  out of {total} correct slots')
print(f'Unique WRONG texts              : {unique_wrong:>5}  out of {total*4} wrong slots')
print(f'Correct texts in wrong options  : {correct_in_wrong} ({correct_in_wrong/unique_correct*100:.1f}%)')

correct_counter = Counter(correct_texts)
print(f'\nTop 10 most recycled CORRECT answer texts:')
for text, cnt in correct_counter.most_common(10):
    print(f'  {cnt:>3}x  "{text[:70]}"')

once  = sum(1 for c in correct_counter.values() if c == 1)
twice = sum(1 for c in correct_counter.values() if c == 2)
more  = sum(1 for c in correct_counter.values() if c >= 3)
print(f'\nCorrect text frequency distribution:')
print(f'  Appears exactly 1x : {once:>4} unique texts')
print(f'  Appears exactly 2x : {twice:>4} unique texts')
print(f'  Appears 3x or more : {more:>4} unique texts  <-- HIGH MEMORISATION RISK')

# ===========================================================
# 6. VOCABULARY OVERLAP (prompt vs correct / wrong)
# ===========================================================
section('6. VOCABULARY OVERLAP: Prompt vs Options')

def word_overlap(text1, text2):
    w1 = set(re.findall(r'\b\w+\b', str(text1).lower()))
    w2 = set(re.findall(r'\b\w+\b', str(text2).lower()))
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / len(w1 | w2)

correct_overlaps, wrong_overlaps = [], []
for _, row in train.iterrows():
    prompt = row['clean_prompt']
    correct_overlaps.append(word_overlap(prompt, row[row['answer']]))
    for o in OPTION_COLS:
        if o != row['answer']:
            wrong_overlaps.append(word_overlap(prompt, row[o]))

print(f'Jaccard word overlap -- prompt vs correct option:')
print(f'  mean={np.mean(correct_overlaps):.3f}  median={np.median(correct_overlaps):.3f}'
      f'  std={np.std(correct_overlaps):.3f}')
print(f'Jaccard word overlap -- prompt vs WRONG options:')
print(f'  mean={np.mean(wrong_overlaps):.3f}  median={np.median(wrong_overlaps):.3f}'
      f'  std={np.std(wrong_overlaps):.3f}')
diff = np.mean(correct_overlaps) - np.mean(wrong_overlaps)
print(f'\nCorrect options share more words with prompt by: +{diff:.3f} Jaccard')

# ===========================================================
# 7. TOPIC / DOMAIN ANALYSIS
# ===========================================================
section('7. TOPIC KEYWORDS (top TF-IDF terms in prompts)')

STOPWORDS = set(['the','a','an','is','are','was','were','be','been','being',
                 'have','has','had','do','does','did','will','would','could',
                 'should','may','might','must','can','of','in','on','at','to',
                 'for','with','by','from','as','into','through','about','that',
                 'this','these','those','it','its','what','which','who','how',
                 'when','where','why','and','or','not','if','but','so','than',
                 'then','there','their','they','them'])

clean_prompts_dedup = train.drop_duplicates('clean_prompt')['clean_prompt'].tolist()
tfidf = TfidfVectorizer(stop_words=list(STOPWORDS), max_features=5000,
                        ngram_range=(1, 2), min_df=2)
X = tfidf.fit_transform(clean_prompts_dedup)
feature_names = np.array(tfidf.get_feature_names_out())
mean_scores   = np.array(X.mean(axis=0)).flatten()
top_idx       = mean_scores.argsort()[-30:][::-1]
keywords      = [feature_names[i] for i in top_idx]
print('Top 30 keywords across all questions:')
print('  ' + '  |  '.join(keywords[:15]))
print('  ' + '  |  '.join(keywords[15:]))

topic_keywords = {
    'Physics / Chemistry' : ['energy','force','mass','atom','electron','quantum','entropy','velocity','pressure','bond'],
    'Biology / Medicine'  : ['cell','dna','protein','gene','organism','enzyme','virus','bacteria','evolution','species'],
    'Computer Science'    : ['algorithm','data','network','software','computer','program','complexity','binary','code','sorting'],
    'Mathematics'         : ['function','theorem','matrix','probability','integral','prime','equation','proof','vector','set'],
    'Economics / Finance' : ['market','price','supply','demand','gdp','inflation','currency','trade','capital','utility'],
    'Philosophy / Logic'  : ['knowledge','truth','belief','logic','argument','ethics','consciousness','perception','theory','mind'],
    'History / Politics'  : ['government','war','revolution','democracy','power','nation','policy','law','constitution','society'],
}

print(f'\nEstimated topic distribution (keyword-based, may overlap):')
for topic, kws in topic_keywords.items():
    count = sum(1 for p in clean_prompts_dedup if any(k in p.lower() for k in kws))
    pct   = count / len(clean_prompts_dedup) * 100
    bar   = '#' * int(pct / 2)
    print(f'  {topic:<28} {count:>4} ({pct:>5.1f}%)  {bar}')

# ===========================================================
# 8. NEAR-DUPLICATE SIMILARITY
# ===========================================================
section('8. NEAR-DUPLICATE SIMILARITY AMONG UNIQUE QUESTIONS')

sample_prompts = clean_prompts_dedup[:200]
tfidf_nd = TfidfVectorizer(stop_words=list(STOPWORDS), max_features=2000)
X_nd     = tfidf_nd.fit_transform(sample_prompts)
sim_mat  = cosine_similarity(X_nd)
np.fill_diagonal(sim_mat, 0)

very_similar  = (sim_mat > 0.8).sum() // 2
quite_similar = (sim_mat > 0.5).sum() // 2
somewhat      = (sim_mat > 0.3).sum() // 2
max_sim       = sim_mat.max()
i_max, j_max  = np.unravel_index(sim_mat.argmax(), sim_mat.shape)

print(f'(Analysing first 200 unique questions as sample)')
print(f'Pairs with similarity > 0.8 (very similar)  : {very_similar}')
print(f'Pairs with similarity > 0.5 (quite similar) : {quite_similar}')
print(f'Pairs with similarity > 0.3 (somewhat sim.) : {somewhat}')
print(f'\nMost similar pair (similarity={max_sim:.3f}):')
print(f'  Q1: {sample_prompts[i_max][:100]}')
print(f'  Q2: {sample_prompts[j_max][:100]}')

# ===========================================================
# 9. TRAIN vs TEST COMPARISON
# ===========================================================
section('9. TRAIN vs TEST COMPARISON')

test['clean_prompt']  = test['prompt'].apply(strip_prompt)
test_len  = test['clean_prompt'].str.len()
train_len = train.drop_duplicates('clean_prompt')['clean_prompt'].str.len()

print(f'Train unique questions : {unique_clean}')
print(f'Test questions         : {len(test)}')
print(f'\nPrompt length -- Train: mean={train_len.mean():.0f}  Test: mean={test_len.mean():.0f}')

train_set    = set(train['clean_prompt'].str.lower().str.strip())
test_in_train = sum(1 for p in test['clean_prompt'].str.lower().str.strip() if p in train_set)
print(f'Test prompts found exactly in train: {test_in_train} / {len(test)}')

train_opts = set(str(train.iloc[i][o]) for i in range(total) for o in OPTION_COLS)
test_opts  = set(str(test.iloc[i][o])  for i in range(len(test)) for o in OPTION_COLS)
opt_overlap = len(train_opts & test_opts)
print(f'Option texts shared between train and test: {opt_overlap} '
      f'({opt_overlap/len(test_opts)*100:.1f}% of test option texts)')

# ===========================================================
# 10. KEY FINDINGS SUMMARY
# ===========================================================
section('10. KEY FINDINGS AND PREPROCESSING RECOMMENDATIONS')

print(f"""
FINDINGS:
---------
  [DUPLICATES]   2000 rows -> {unique_clean} truly unique questions after stripping boilerplate ({dups_after_strip} removed, {dups_after_strip/total*100:.0f}%)
  [IMBALANCE]    Answer dist: B most common ({dist['B']}), E least ({dist['E']}), ratio {dist.max()/dist.min():.1f}x -- mild
  [MEMORISATION] Only {unique_correct} unique correct-answer texts across {total} questions
  [RECYCLED]     {more} correct answer texts appear 3+ times -- model can cheat by text recognition
  [REUSE]        {correct_in_wrong} correct texts also appear as WRONG options in other questions
  [LENGTH]       Prompts: mean {train['prompt_len'].mean():.0f} chars. Options: mean {train['avg_opt_len'].mean():.0f} chars
  [CORRECT LONGER] Correct options are longer than wrong options in {(train['correct_len'] > train['wrong_len']).mean()*100:.0f}% of questions
  [OVERLAP]      Correct options share +{diff:.3f} more Jaccard overlap with prompt than wrong options
  [TEST LEAK]    {test_in_train} test prompts exactly match training prompts
  [OPT OVERLAP]  {opt_overlap} option texts shared between train and test ({opt_overlap/len(test_opts)*100:.0f}% of test)

PREPROCESSING RECOMMENDATIONS:
-------------------------------
  1. Strip boilerplate prefixes       -> 2000 to {unique_clean} unique questions
  2. Deduplicate on clean_prompt      -> removes noise, prevents val leakage
  3. Option-order shuffling aug x3    -> breaks position bias (B is most common answer)
  4. Label smoothing (0.1)            -> prevents memorising recycled correct answer texts
  5. Hard negative mining             -> use correct texts from similar Qs as wrong options
  6. Truncate prompts at ~200 chars   -> above p95, no gain from longer context
  7. Correct-length bias awareness    -> correct options are ~21 chars longer on avg (leakage risk)
""")
