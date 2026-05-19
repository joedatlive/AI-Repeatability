"""
HCC Repeatability Study — Analysis Script
Reproduces the results table from hcc_v2_raw.csv

Usage:
  python hcc_analyze.py
  python hcc_analyze.py my_raw_data.csv   # to specify a different file

Requires: pip install scikit-learn pandas numpy scipy
"""

import sys
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter

# ── Load data ─────────────────────────────────────────────────────────────────
CSV_FILE = sys.argv[1] if len(sys.argv) > 1 else 'hcc_v2_raw.csv'

try:
    df = pd.read_csv(CSV_FILE)
    print(f'Loaded {len(df)} rows from {CSV_FILE}')
    print()
except FileNotFoundError:
    print(f'ERROR: {CSV_FILE} not found.')
    print('Run hcc_study_v2.py first to generate the data.')
    sys.exit(1)

# ── Metric functions ──────────────────────────────────────────────────────────
def pairwise_cosine(texts):
    """Mean pairwise cosine similarity using TF-IDF vectors."""
    if len(texts) < 2:
        return np.nan
    try:
        vec   = TfidfVectorizer().fit_transform(texts)
        sim   = cosine_similarity(vec)
        upper = sim[np.triu_indices_from(sim, k=1)]
        return float(np.mean(upper))
    except:
        return np.nan

def exact_match_rate(texts):
    """Fraction of outputs matching the most common output."""
    most = Counter(texts).most_common(1)[0][1]
    return most / len(texts)

# ── Compute metrics per prompt ────────────────────────────────────────────────
rows = []
for prompt_key, g in df.groupby('prompt_key', sort=False):
    texts  = g['output'].tolist()
    normed = [t.strip().lower() for t in texts]

    rows.append({
        'Prompt'      : prompt_key,
        'Category'    : g['category'].iloc[0],
        'Specificity' : g['specificity'].iloc[0],
        'N'           : len(texts),
        'Cosine Sim'  : round(pairwise_cosine(texts), 3),
        'Exact Match' : f'{exact_match_rate(normed):.0%}',
        'Unique'      : len(set(normed)),
    })

results = pd.DataFrame(rows)

# ── Sort to match paper table order ──────────────────────────────────────────
SORT_ORDER = [
    'analytical_moderate', 'analytical_specific',
    'code_moderate',       'code_specific',
    'structured_moderate', 'structured_specific',
    'det_math',            'det_fact',
    'det_logic',           'det_code',
]
results['_order'] = results['Prompt'].apply(
    lambda x: SORT_ORDER.index(x) if x in SORT_ORDER else 999
)
results = results.sort_values('_order').drop(columns='_order')

# ── Print results table ───────────────────────────────────────────────────────
print('=== RESULTS TABLE ===')
print()
print(f'{"Prompt":<25} {"Category":<15} {"Specificity":<12} {"N":>4} {"Cosine":>8} {"Exact":>8} {"Unique":>8}')
print('-' * 82)
for _, row in results.iterrows():
    print(f'{row["Prompt"]:<25} {row["Category"]:<15} {row["Specificity"]:<12} '
          f'{row["N"]:>4} {row["Cosine Sim"]:>8.3f} {row["Exact Match"]:>8} {row["Unique"]:>8}')

print()

# ── Deterministic accuracy check ─────────────────────────────────────────────
CORRECT = {
    'det_math'  : '408',
    'det_fact'  : '1976',
    'det_logic' : 'C',
    'det_code'  : 'def add(a, b): return a + b'
}

det_df = df[df['category'] == 'Deterministic']
if len(det_df) > 0:
    print('=== DETERMINISTIC ACCURACY ===')
    print()
    all_correct = True
    for key, g in det_df.groupby('prompt_key'):
        correct = CORRECT.get(key, '')
        norm    = [t.strip().lower() for t in g['output'].tolist()]
        acc     = sum(1 for t in norm if t == correct.lower()) / len(norm)
        emr     = exact_match_rate(norm)
        if acc < 1.0: all_correct = False
        print(f'  {key:<20}: identical={emr:.0%}, accurate={acc:.0%}, expected="{correct}"')
    print()
    if all_correct:
        print('  All deterministic prompts: 100% accurate')
    else:
        print('  WARNING: Some deterministic prompts did not match expected answer')
    print()

# ── Save to CSV ───────────────────────────────────────────────────────────────
out_file = CSV_FILE.replace('_raw.csv', '_results.csv').replace('.csv', '_results.csv')
results.to_csv(out_file, index=False)
print(f'Results saved to {out_file}')