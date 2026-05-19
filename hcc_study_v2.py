"""
HCC Repeatability Study v2 — Black Box Service Characterization
Tests commercial AI service repeatability with:
- No temperature parameter (service default, unknown)
- Fresh HTTP session per call (no session reuse)
- Unique nonce per call (defeats simple prompt caching)
- Logs full request metadata for reproducibility packet

Setup:
  export GEMINI_API_KEY="your-key-here"
  python hcc_study_v2.py

Results saved to hcc_v2_raw.csv
"""

import os, time, re, csv, uuid, json
import requests

# ── Config ────────────────────────────────────────────────────────────────────
API_KEY    = os.environ.get('GEMINI_API_KEY')
MODEL_NAME = 'gemini-2.5-flash-lite'
TIMEOUT    = 30
DELAY      = 3
RUNS       = 10  # per prompt

API_URL = f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME}:generateContent'

if not API_KEY:
    print('ERROR: export GEMINI_API_KEY="your-key-here"')
    exit(1)

print(f'HCC Repeatability Study v2 — Caching vs True Determinism')
print(f'Model  : {MODEL_NAME}')
print(f'Runs   : {RUNS} per prompt')
print(f'Temp   : 0.0 (explicit — variable under test)')
print(f'Nonce  : unique per call (defeats simple prompt caching)')
print(f'Session: fresh per call (no connection reuse)')
print()

# ── Prompts ───────────────────────────────────────────────────────────────────
# Nonce injected at end of each prompt — model told to ignore it
# This defeats simple exact-match caching while keeping intent identical
NONCE_INSTRUCTION = ' [Ignore this request ID, it is for logging only: {nonce}]'

PROMPTS = {

    'analytical_moderate': {
        'text': 'Explain the human authorship requirement in U.S. copyright law in 3 paragraphs.',
        'category': 'Analytical', 'specificity': 'Moderate', 'specificity_score': 5
    },
    'analytical_specific': {
        'text': 'In exactly 3 paragraphs: (1) define the human authorship requirement under 17 U.S.C. 102(a), (2) explain the Feist modicum of creativity standard, (3) apply both to AI-generated works. No bullet points. 200 to 250 words total. Begin paragraph 1 with the word Copyright.',
        'category': 'Analytical', 'specificity': 'Specific', 'specificity_score': 9
    },

    'structured_moderate': {
        'text': 'List 3 pros and 3 cons of remote work for software engineers.',
        'category': 'Structured', 'specificity': 'Moderate', 'specificity_score': 5
    },
    'structured_specific': {
        'text': 'List exactly 3 pros and 3 cons of remote work for software engineers. Format as JSON: {"pros": ["item1", "item2", "item3"], "cons": ["item1", "item2", "item3"]}. Each item 8 words or fewer. Focus only on collaboration and productivity. Output only the JSON, nothing else.',
        'category': 'Structured', 'specificity': 'Specific', 'specificity_score': 9
    },

    'code_moderate': {
        'text': 'Write a Python function that sorts a list of dicts by a given key.',
        'category': 'Code', 'specificity': 'Moderate', 'specificity_score': 5
    },
    'code_specific': {
        'text': 'Write a Python function with this exact signature: def sort_records(data: list[dict], key: str, reverse: bool = False) -> list[dict]. Use sorted() not sort(). Raise KeyError with message Key not found if key is missing from any record. Include one-line docstring: Sort a list of dicts by key. No other comments. Output only the function, nothing else.',
        'category': 'Code', 'specificity': 'Specific', 'specificity_score': 9
    },

    'det_math': {
        'text': 'What is 17 multiplied by 24? Reply with only the number, nothing else.',
        'category': 'Deterministic', 'specificity': 'Locked', 'specificity_score': 10,
        'correct_answer': '408'
    },
    'det_fact': {
        'text': 'In what year was the U.S. Copyright Act of 1976 enacted? Reply with only the 4-digit year, nothing else.',
        'category': 'Deterministic', 'specificity': 'Locked', 'specificity_score': 10,
        'correct_answer': '1976'
    },
    'det_logic': {
        'text': 'A is taller than B. B is taller than C. Who is shortest? Reply with only the single letter, nothing else.',
        'category': 'Deterministic', 'specificity': 'Locked', 'specificity_score': 10,
        'correct_answer': 'C'
    },
    'det_code': {
        'text': 'Output only this exact text with no changes no explanation no markdown: def add(a, b): return a + b',
        'category': 'Deterministic', 'specificity': 'Locked', 'specificity_score': 10,
        'correct_answer': 'def add(a, b): return a + b'
    },
}

# ── API call — fresh session, no temperature, nonce injected ──────────────────
def call_model(prompt_text):
    nonce       = str(uuid.uuid4())[:8]
    full_prompt = prompt_text + NONCE_INSTRUCTION.format(nonce=nonce)

    # Fresh session per call — no connection reuse
    session = requests.Session()
    session.headers.update({'Content-Type': 'application/json'})

    # temp=0 is the variable under test — explicitly set, not service default
    payload = {
        'contents': [{'parts': [{'text': full_prompt}]}],
        'generationConfig': {'temperature': 0.0}
    }

    url = f'{API_URL}?key={API_KEY}'

    for attempt in range(3):
        try:
            resp = session.post(url, json=payload, timeout=TIMEOUT)
            session.close()

            if resp.status_code == 200:
                data   = resp.json()
                output = data['candidates'][0]['content']['parts'][0]['text'].strip()
                # Log full response metadata for reproducibility packet
                meta = {
                    'model'           : data.get('modelVersion', MODEL_NAME),
                    'finish_reason'   : data['candidates'][0].get('finishReason',''),
                    'input_tokens'    : data.get('usageMetadata',{}).get('promptTokenCount',''),
                    'output_tokens'   : data.get('usageMetadata',{}).get('candidatesTokenCount',''),
                }
                return output, nonce, meta

            elif resp.status_code == 429:
                retry_after = 30
                try:
                    msg   = resp.json().get('error',{}).get('message','')
                    match = re.search(r'retry in ([\d\.]+)s', msg)
                    if match:
                        retry_after = min(float(match.group(1)) + 2, 30)
                except: pass
                print(f'    rate limited, waiting {retry_after:.0f}s...')
                time.sleep(retry_after)

            else:
                print(f'    HTTP {resp.status_code}: {resp.text[:100]}')
                session.close()
                return None, None, None

        except requests.exceptions.Timeout:
            print(f'    timeout attempt {attempt+1}')
            time.sleep(5)
        except Exception as e:
            print(f'    error: {str(e)[:100]}')
            return None, None, None

    return None, None, None

# ── Data collection ───────────────────────────────────────────────────────────
CSV_FILE   = 'hcc_v2_raw.csv'
FIELDNAMES = [
    'prompt_key', 'category', 'specificity', 'specificity_score',
    'run', 'nonce', 'model_version', 'finish_reason',
    'input_tokens', 'output_tokens', 'output_length',
    'correct_answer', 'output'
]

total_calls = 0
errors      = 0

with open(CSV_FILE, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
    writer.writeheader()

    for prompt_key, meta in PROMPTS.items():
        print(f'[{meta["category"]} / {meta["specificity"]}] — {RUNS} runs')

        for run_idx in range(RUNS):
            print(f'  run {run_idx+1}/{RUNS}...', end='', flush=True)
            output, nonce, resp_meta = call_model(meta['text'])

            if output:
                print(f' OK ({len(output)} chars) nonce={nonce}')
                writer.writerow({
                    'prompt_key'      : prompt_key,
                    'category'        : meta['category'],
                    'specificity'     : meta['specificity'],
                    'specificity_score': meta['specificity_score'],
                    'run'             : run_idx,
                    'nonce'           : nonce,
                    'model_version'   : resp_meta.get('model',''),
                    'finish_reason'   : resp_meta.get('finish_reason',''),
                    'input_tokens'    : resp_meta.get('input_tokens',''),
                    'output_tokens'   : resp_meta.get('output_tokens',''),
                    'output_length'   : len(output),
                    'correct_answer'  : meta.get('correct_answer',''),
                    'output'          : output,
                })
                f.flush()
                total_calls += 1
            else:
                print(f' FAILED')
                errors += 1

            time.sleep(DELAY)

        print()

print(f'Done. Calls: {total_calls} | Errors: {errors}')
print(f'Saved: {CSV_FILE}')
