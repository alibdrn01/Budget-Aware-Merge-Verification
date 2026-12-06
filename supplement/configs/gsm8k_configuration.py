

import os, time, sys, json, hashlib, random, math, re, ast, shutil
from pathlib import Path
from fractions import Fraction
from importlib.metadata import version
from collections import Counter
from typing import Literal
from dataclasses import dataclass

START = time.monotonic()

RUN_MODE = 'final'
DEV_N = 8
DEV_BATCH = "confirm"

reports = list(
    Path("/kaggle/input").rglob(
        "dev_confirm/dev_runtime_report.json"
    )
)

assert len(reports) == 1, (
    f"Expected one confirmation report, found {len(reports)}"
)

FINAL_DEV_REPORT = str(reports[0])
print("Confirmation report:", FINAL_DEV_REPORT)

FINAL_N = 50
MAX_NEW_CASES_PER_SESSION = 50
RESUME_DIR = ''

SEED = 2026
MODEL_ID = 'Qwen/Qwen2.5-7B-Instruct'
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
DATA_REVISION = 'cc7b047b6e5bb11b4f1af84efc572db110a51b3c'

SESSION_HOURS = 1.0 if RUN_MODE == 'dev' else 7.5
FINAL_TOTAL_HOURS = 10.0
MIN_RESERVE_S = 180

ROOT = Path('/kaggle/working' if Path('/kaggle/working').exists() else '.') / 'v14_2_math_gsm8k' / (f'dev_{DEV_BATCH}' if RUN_MODE=='dev' else RUN_MODE)

ROOT.mkdir(parents=True, exist_ok=True)

assert RUN_MODE in ('smoke','dev','final') and FINAL_N in (30,50)
assert DEV_BATCH in ('debug','confirm') and DEV_N==8

if RESUME_DIR:
    assert RUN_MODE == 'final'
    src = Path(RESUME_DIR)
    assert src.resolve() != ROOT.resolve()

    for name in ('manifest.json','progress.jsonl','response_cache.jsonl','session_ledger.json'):
        assert (src/name).is_file(), f'Missing resume file: {src/name}'
        target = ROOT/name

        if target.exists() and target.read_bytes() != (src/name).read_bytes():
            raise RuntimeError(f'Existing output differs: {target}; use a clean notebook.')

        if not target.exists():
            shutil.copy2(src/name,target)

def dump(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)

def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def append(path, obj):
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(obj,ensure_ascii=False)+'\n')
        f.flush()
        os.fsync(f.fileno())

def sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

ledger_path = ROOT/'session_ledger.json'
ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
prior_s = sum(x['elapsed_s'] for x in ledger)

limit_s = min(SESSION_HOURS*3600,FINAL_TOTAL_HOURS*3600-prior_s) if RUN_MODE=='final' else SESSION_HOURS*3600

class StopBudget(Exception):
    pass

def guard():
    if RUN_MODE!='smoke' and time.monotonic()-START >= limit_s-MIN_RESERVE_S:
        raise StopBudget('Session or cumulative final time limit reached; retain completed cases.')
