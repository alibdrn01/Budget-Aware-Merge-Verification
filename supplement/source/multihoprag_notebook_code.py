


from pathlib import Path
import json

SESSION3_ID = "notebooke5bdb0fd97"
INPUT_ROOT = Path("/kaggle/input")

def session3_file(filename):
    hits = [p for p in INPUT_ROOT.rglob(filename) if SESSION3_ID in str(p)]
    if len(hits) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {filename} inside the attached {SESSION3_ID} output. "
            f"Found {len(hits)}: {hits}. Attach Session 3 through Add Input > Notebook."
        )
    return hits[0]



prior_cache = session3_file("v13_1_4_combined_cache.jsonl")
new_cache = session3_file("response_cache_v13_1_4.jsonl")
progress_path = session3_file("per_question_progress_v13_1_4.jsonl")

merged_path = Path("/kaggle/working/v13_1_4_session4_combined_cache.jsonl")
seen = {}
source_counts = []
with merged_path.open("w", encoding="utf-8") as output:
    for source in (prior_cache, new_cache):
        count = 0
        with source.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                key = record["key"]
                reply = record["reply"]
                count += 1
                if key in seen:
                    assert seen[key] == reply, f"Conflicting response for {source} line {line_number}"
                    continue
                seen[key] = reply
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        source_counts.append(count)

with progress_path.open(encoding="utf-8") as f:
    completed_rows = [json.loads(line) for line in f if line.strip()]
completed_ids = [r["case_id"] for r in completed_rows]
signatures = {r["run_signature"] for r in completed_rows}
EXPECTED_SIGNATURE = "b74aae31ab86c8d29d61dad958ca8162ddc925ec939d14a70135ad44b49be59f"
assert len(completed_rows) == 90, f"Expected 90 progress records, found {len(completed_rows)}"
assert len(set(completed_ids)) == 90, "Expected 90 distinct question IDs"
assert signatures == {EXPECTED_SIGNATURE}, f"Unexpected checkpoint protocol signature: {signatures}"
assert len(seen) == 4622, f"Expected 4622 cached generations, found {len(seen)}"
SESSION4_PROGRESS_PATH = str(progress_path)
print("Prior/new cache file records:", source_counts)
print("Combined cached responses:", len(seen))
print("Completed questions:", len(completed_ids), "/ 100")
print("RESPONSE_CACHE_FROM:", merged_path)
print("ROW_STATE_FROM:", SESSION4_PROGRESS_PATH)
print("SESSION 4 CHECKPOINT VALIDATION PASSED — 10 remaining")



RUN_MODE = 'final'
MODEL_ID = 'Qwen/Qwen2.5-7B-Instruct'
MODEL_REVISION = ''
DATASET_REPO = 'yixuantt/MultiHopRAG'
DATA_DIR = ''
LOAD_4BIT = True
SINGLE_GPU = True
SEED = 2026
PILOT_TEST_N = 10
FINAL_TEST_N = 100
DEV_N = 20
EXCLUDE_PILOT_FROM_FINAL = True
MIN_EVIDENCE = 3
MAX_EVIDENCE = 4
QUESTION_TYPES = ('comparison_query','inference_query','temporal_query')
DOC_CHARS = 2100
PRIMARY_BUDGET = 0.50
BUDGETS = (0.0,0.50,1.0)
RANDOM_REPS = 3
MAX_REPLANS = 1
MAX_REPAIRS_PER_JOIN = 1
MAX_VF_RETRIES = 2
MAX_SOURCE_RETRIES_PER_DOC = 1
ANNOTATION_SAMPLE_N = 160
RUN_VF_BASELINE = True
RUN_FULL_CONTEXT = True
RUN_FIXED_DAG_ABLATION = False
RUN_NOREPLAN_ABLATION = True
ALLOW_REPLAN_ON_UNKNOWN = False
RUN_FROZEN_CHALLENGE = True
RUN_NOCOMPAT_ABLATION = True
RESPONSE_CACHE_FROM = '/kaggle/working/v13_1_4_session4_combined_cache.jsonl'
ROW_STATE_FROM = SESSION4_PROGRESS_PATH
RUN_DEV_HEADROOM = False
SKIP_DEV_IN_FINAL = True
RUN_CONFIRMED_ONLY_ARMS = True
MAX_NEW_CASES_PER_SESSION = 10
CHECKPOINT_EVERY = 2
PLAN_MAX_NEW_TOKENS = 720
EXTRACT_MAX_NEW_TOKENS = 320
VERIFY_MAX_NEW_TOKENS = 670
MERGE_MAX_NEW_TOKENS = 420
ANSWER_MAX_NEW_TOKENS = 40
LMFE_MAX_WHITESPACE = 2


def ensure_kaggle_dependencies():
    if RUN_MODE == 'smoke':
        print('SMOKE MODE: dependency installation skipped')
        return
    import sys, subprocess
    from importlib.metadata import version, PackageNotFoundError
    from packaging.version import Version
    requirements = {
        'transformers': ('4.57.3', 'transformers==4.57.3'),
        'huggingface-hub': ('0.36.2', 'huggingface-hub==0.36.2'),
        'lm-format-enforcer': ('0.11.3', 'lm-format-enforcer==0.11.3'),
    }
    install = []
    for name, (desired, pin) in requirements.items():
        try:
            if version(name) != desired:
                install.append(pin)
        except PackageNotFoundError:
            install.append(pin)
    for name, minimum, requirement in (
        ('accelerate', '1.0.0', 'accelerate>=1.0'),
        ('bitsandbytes', '0.43.0', 'bitsandbytes>=0.43'),
    ):
        try:
            if Version(version(name)) < Version(minimum):
                install.append(requirement)
        except PackageNotFoundError:
            install.append(requirement)
    try:
        if Version(version('pydantic')).major != 2:
            install.append('pydantic>=2,<3')
    except PackageNotFoundError:
        install.append('pydantic>=2,<3')
    if install:
        loaded = [m for m in ('transformers', 'huggingface_hub', 'lmformatenforcer')
                  if m in sys.modules]
        if loaded:
            raise RuntimeError('Incompatible Hugging Face/LMFE packages are already loaded: '
                               + repr(loaded) + '. Restart the Kaggle Python session before Run All.')
        print('Installing model packages before dataset loading:', install, flush=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *install])
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data,
        build_transformers_prefix_allowed_tokens_fn,
    )
    print('MODEL DEPENDENCIES READY:',
          {name: version(name) for name in requirements}, flush=True)

ensure_kaggle_dependencies()


import os, re, json, time, sys, math, hashlib, random, subprocess, importlib.util, platform
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Literal, Annotated
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pydantic import BaseModel, ConfigDict, ValidationError, Field, create_model

assert RUN_MODE in {'smoke','challenge','pilot','final'}
assert MIN_EVIDENCE >= 3 and 0 <= PRIMARY_BUDGET <= 1
random.seed(SEED); np.random.seed(SEED)
HOME = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/mnt/data') if Path('/mnt/data').exists() else Path('.')
ROOT = HOME/'selective_merge_adaptive_dag_v13_1_4'/RUN_MODE
ROOT.mkdir(parents=True,exist_ok=True)
START = time.perf_counter()
print('Mode:',RUN_MODE,'Output:',ROOT)

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid')

class PlanNode(StrictModel):
    node_id: str = Field(max_length=6)
    left: str = Field(max_length=6)
    right: str = Field(max_length=6)
    purpose: str = Field(max_length=160)
    vf_criterion: str = Field(max_length=180)

class DAGPlan(StrictModel):
    merges: list[PlanNode] = Field(max_length=3)
    root: str = Field(max_length=6)

class SourceFact(StrictModel):

    fact: str = Field(max_length=300)
    quote: str = Field(max_length=220)
    entity: str = Field(max_length=80)
    time_scope: str = Field(max_length=60)
    unit: str = Field(max_length=40)
    limitations: str = Field(max_length=120)

class JoinOutput(StrictModel):
    summary: str = Field(max_length=900)
    discrepancies: str = Field(max_length=160)
    uncertainty: Literal['none','possible_mismatch','unknown']

class ClaimEvidence(StrictModel):

    claim_id: str = Field(max_length=4)
    judgment: Literal['supported','contradicted','not_found','unclear']
    evidence_ids: list[Annotated[str, Field(max_length=8)]] = Field(max_length=2)


class Verdict(StrictModel):
    claim_evidence: list[ClaimEvidence] = Field(max_length=5)


    grounding: Literal['supported','unsupported','unclear']
    coverage: Literal['complete','missing','unclear']
    compatibility: Literal['compatible','incompatible','unclear']
    status: Literal['compatible','incompatible','unknown']
    issue_type: Literal['none','unsupported_claim','missing_evidence','composition_mismatch','contradiction',
                        'local_falsehood','missing_context','plan_defect','unknown']
    reason: str = Field(max_length=240)
    recommended_action: Literal['accept','retry_source','repair_merge','replan','abstain']
    affected_source_ids: list[int] = Field(default_factory=list, max_length=4)

class LocalVerdict(StrictModel):
    status: Literal['pass','fail','unknown']
    reason: str = Field(max_length=200)

class FinalAnswer(StrictModel):
    answer: str = Field(max_length=60)

def plan_schema(k):
    """V13: exact merge count and legal IDs for k sources, enforced during constrained decoding.

    In the V12.1 pilot 29 of 52 three-source plan replies contained ONE merge instead of two,
    so 6/10 questions fell back to the deterministic chain.
    """
    J=tuple(f'J{i}' for i in range(k-1));P=tuple([f'S{i}' for i in range(k)]+list(J))
    node=create_model(f'PlanNodeK{k}',__base__=StrictModel,node_id=(Literal[J],...),left=(Literal[P],...),
                      right=(Literal[P],...),purpose=(str,Field(max_length=160)),
                      vf_criterion=(str,Field(max_length=180)))
    return create_model(f'DAGPlanK{k}',__base__=StrictModel,
                        merges=(list[node],Field(min_length=k-1,max_length=k-1)),root=(Literal[J],...))

SCHEMAS={'plan':DAGPlan,'replan':DAGPlan,'extract':SourceFact,'extract_retry':SourceFact,
         'merge':JoinOutput,'merge_repair':JoinOutput,'vf_merge_repair':JoinOutput,
         'verify':Verdict,'vf_verify':Verdict,'vf_source':LocalVerdict,
         'answer':FinalAnswer,'full_context':FinalAnswer}
class VerdictNoCompat(StrictModel):
    """V13.1 ablation: identical to Verdict except compatibility is NOT judged.

    compatibility is fixed to 'not_checked' by the schema (LMFE cannot emit anything else) and the
    compatibility-type issues are unavailable, so any flag must come from grounding or coverage.
    """
    claim_evidence: list[ClaimEvidence] = Field(max_length=5)

    grounding: Literal['supported','unsupported','unclear']
    coverage: Literal['complete','missing','unclear']
    compatibility: Literal['not_checked']
    status: Literal['compatible','incompatible','unknown']

    issue_type: Literal['none','unsupported_claim','missing_evidence','local_falsehood','missing_context','unknown']
    reason: str = Field(max_length=240)
    recommended_action: Literal['accept','retry_source','repair_merge','abstain']
    affected_source_ids: list[int] = Field(default_factory=list,max_length=4)

SCHEMAS['verify_nocompat']=VerdictNoCompat
for _k in range(MIN_EVIDENCE,MAX_EVIDENCE+1):
    SCHEMAS[f'plan_k{_k}']=plan_schema(_k);SCHEMAS[f'replan_k{_k}']=SCHEMAS[f'plan_k{_k}']

ROLE_MAX_NEW_TOKENS={}

def schema_token_ceiling(schema):
    """Conservative token estimate of the LARGEST valid compact JSON for a schema.

    V11 extraction allowed ~1,140 characters of field text but only 200 new tokens, so long
    answers were cut off mid-JSON. A unit test asserts every role budget covers its schema.
    """
    js=schema.model_json_schema();defs=js.get('$defs',{})
    def size(node):
        if '$ref' in node:node=defs[node['$ref'].split('/')[-1]]
        t=node.get('type')
        if 'enum' in node:return max(len(json.dumps(x)) for x in node['enum'])
        if 'const' in node:return len(json.dumps(node['const']))
        if t=='string':return node.get('maxLength',400)+2
        if t=='integer':return 6
        if t=='boolean':return 5
        if t=='array':return 2+node.get('maxItems',8)*(size(node['items'])+1)
        if t=='object':
            props=node.get('properties',{})
            return 2+sum(len(k)+4+size(v) for k,v in props.items())
        if 'anyOf' in node:return max(size(x) for x in node['anyOf'])
        return 50
    return int(size(js)/3.2)+12

def norm_text(s):
    """Unicode/punctuation-insensitive form used ONLY for quote containment checks."""
    import unicodedata
    s=unicodedata.normalize('NFKC',str(s))
    for a,b in (('\u2018',"'"),('\u2019',"'"),('\u201c','"'),('\u201d','"'),('\u2013','-'),('\u2014','-'),('\u00a0',' ')):
        s=s.replace(a,b)
    return re.sub(r'\s+',' ',s).strip().lower()

GEN_QUALITY={}

def record_generation(key,role,reply,max_new_tokens):
    schema=SCHEMAS.get(role)
    ok=schema is not None and parse_reply(reply,schema) is not None
    GEN_QUALITY[key]=(role,bool(ok),int(reply.output_tokens>=max_new_tokens))

def memory_snapshot():
    snap={}
    try:
        import psutil
        p=psutil.Process();vm=psutil.virtual_memory()
        snap.update(rss_gb=round(p.memory_info().rss/1e9,3),ram_available_gb=round(vm.available/1e9,3))
    except Exception as exc:snap['ram_error']=str(exc)[:80]
    try:
        import torch
        if torch.cuda.is_available():
            snap.update(gpu_alloc_gb=round(torch.cuda.memory_allocated()/1e9,3),
                        gpu_peak_gb=round(torch.cuda.max_memory_allocated()/1e9,3))
    except Exception as exc:snap['gpu_error']=str(exc)[:80]
    return snap

def release_memory():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    except Exception:pass

def sha(*parts):
    return hashlib.sha256(json.dumps(parts,ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()

@dataclass
class Reply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str = ''
    @property
    def tokens(self): return self.input_tokens+self.output_tokens

def append_jsonl_records(path, records, durable=False):
    """Append whole JSONL records after a possibly truncated tail.

    Interrupted writes can leave a partial final line. If the existing file does not
    end in LF, begin on a NEW line instead of corrupting the next complete record.
    Partial historical lines remain ignored by the tolerant JSONL loader.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        f.seek(0, os.SEEK_END)
        if f.tell():
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b'\n':
                f.write(b'\n')
        for rec in records:
            f.write((json.dumps(rec, ensure_ascii=False, default=str) + '\n').encode('utf8'))
        f.flush()
        if durable:
            os.fsync(f.fileno())

def summarize_development_headroom(hd, elapsed_s):
    """Screen for correct-answer repair headroom; distinguish harms and text churn."""
    n=len(hd)
    if not n:
        raise ValueError('Development headroom requires at least one paired question')
    fix_count=int(hd.all_fixes_wrong_rule_answer.sum())
    harm_count=int(hd.all_harms_correct_rule_answer.sum())
    threshold=max(1,math.floor(0.15*n))
    return {'n':n,
            'answers_differ':int(hd.predictions_differ.sum()),
            'answer_change_rate':float(hd.predictions_differ.mean()),
            'incorrect_to_correct':fix_count,
            'correct_to_incorrect':harm_count,
            'rules_accuracy':float(hd.rules_exact_match.mean()),
            'check_all_accuracy':float(hd.all_exact_match.mean()),
            'paired_accuracy_delta':float((hd.all_exact_match-hd.rules_exact_match).mean()),
            'development_wall_s':round(elapsed_s,2),
            'headroom_flag_basis':'incorrect_to_correct (NOT text-only answer changes or harms)',
            'low_headroom_fix_threshold':threshold,
            'fix_rate':fix_count/n,
            'harm_rate':harm_count/n,
            'low_headroom_flag':bool(fix_count<=threshold),
            'full_context_accuracy':(float(hd.full_context_exact_match.mean()) if 'full_context_exact_match' in hd else None),
            **({'noreplan_accuracy':float(hd.noreplan_exact_match.mean()),
                'noreplan_incorrect_to_correct':int(((hd.rules_exact_match==0)&(hd.noreplan_exact_match==1)).sum()),
                'noreplan_correct_to_incorrect':int(((hd.rules_exact_match==1)&(hd.noreplan_exact_match==0)).sum()),
                'check_all_replans':int(hd.check_all_replans.sum()),'replans_blocked':int(hd.replans_blocked.sum()),
                'verdicts':{'compatible':int(hd.verdict_compatible.sum()),'unknown':int(hd.verdict_unknown.sum()),
                            'incompatible':int(hd.verdict_incompatible.sum())},
                'plan_fallback_rate':float(hd.plan_fallback.mean())} if 'noreplan_exact_match' in hd else {}),
            **({'nocompat_accuracy':float(hd.nocompat_exact_match.mean()),
                'nocompat_incorrect_to_correct':int(((hd.rules_exact_match==0)&(hd.nocompat_exact_match==1)).sum()),
                'nocompat_correct_to_incorrect':int(((hd.rules_exact_match==1)&(hd.nocompat_exact_match==0)).sum()),
                'full_minus_nocompat_accuracy':float((hd.noreplan_exact_match-hd.nocompat_exact_match).mean()),
                'compat_only_flags':int(hd.compat_only_flags.sum()),
                'questions_full_right_nocompat_wrong':int(((hd.noreplan_exact_match==1)&(hd.nocompat_exact_match==0)).sum()),
                'questions_nocompat_right_full_wrong':int(((hd.noreplan_exact_match==0)&(hd.nocompat_exact_match==1)).sum())}
               if 'nocompat_exact_match' in hd and hd.nocompat_exact_match.notna().any() else {}),
            'raw_unknown_fact_rate':(float(hd.raw_unknown_facts.sum()/hd.n_leaves.sum()) if 'n_leaves' in hd else None),
            'postrule_unknown_fact_rate':(float(hd.postrule_unknown_facts.sum()/hd.n_leaves.sum()) if 'n_leaves' in hd else None),
            'interpretation':'Low-headroom flag uses only wrong-to-correct fixes on DISJOINT development questions; report correct-to-wrong harms separately. This is a small-n screening diagnostic, not a power guarantee. Selection can also avoid harmful checks.'}

class DiskCache:
    def __init__(self,path):
        self.path=Path(path);self.data={};self.hits=0;self.writes=0
        files=[self.path]
        if RESPONSE_CACHE_FROM and Path(RESPONSE_CACHE_FROM).is_file():files.append(Path(RESPONSE_CACHE_FROM))
        for fn in files:
            if fn.exists():
                for line in fn.open(encoding='utf8'):
                    try:
                        rec=json.loads(line); self.data.setdefault(rec['key'],Reply(**rec['reply']))
                    except (ValueError,KeyError,TypeError):pass
        print('Cached deterministic generations:',len(self.data))
    def get(self,k):
        r=self.data.get(k)
        if r is not None:self.hits+=1
        return r
    def put(self,k,r):
        self.writes+=1
        self.data[k]=r
        append_jsonl_records(self.path, [{'key':k,'reply':asdict(r)}])

def parse_reply(reply,schema):
    try:
        return schema.model_validate_json(reply.text)
    except (ValidationError,ValueError,TypeError):
        return None

SYSTEM='You are an evidence-grounded research agent. Output ONLY the requested JSON object and never invent supporting facts.'


class MockLLM:
    """Mock is deterministic API/logic coverage, not a replacement for inference."""
    def __init__(self):self.cache=DiskCache(ROOT/'mock_response_cache_v13_1_4.jsonl')
    def ask(self,role,system,user,max_new_tokens=200):
        key=sha('mock-adaptive-v12',role,system,user,max_new_tokens)
        cached=self.cache.get(key)
        if cached:
            record_generation(key,role,cached,max_new_tokens);return cached
        if role.split('_k')[0] in ('plan','replan'):
            k=int(re.search(r'NUMBER_OF_SOURCES:\s*(\d+)',user).group(1))
            if role.startswith('plan'):

                seq=[('J0','S0','S1')]+[(f'J{i-1}',f'J{i-2}','S'+str(i)) for i in range(2,k)]
            else:
                seq=[('J0','S0','S2'),('J1','J0','S1')]
                if k==4:seq.append(('J2','J1','S3'))
            obj={'merges':[{'node_id':n,'left':a,'right':b,'purpose':'Integrate the listed evidence reliably',
                            'vf_criterion':'Preserve provenance, time, scope, and caveats'} for n,a,b in seq],
                 'root':f'J{k-2}'}
        elif role in ('extract','extract_retry'):
            doc=user.split('DOCUMENT:\n',1)[-1].split('\nQUESTION:',1)[0].strip()
            quote=doc.split('. ',1)[0].rstrip('.').strip()
            fact=('Rechecked: '+quote) if role=='extract_retry' and 'Verifier requested source retry' in user else quote
            obj={'fact':fact,'quote':quote,'limitations':'','entity':'unknown','time_scope':'unknown','unit':'unknown'}
        elif role in ('merge','merge_repair','vf_merge_repair'):
            data=user.split('PARENT ARTIFACTS:\n',1)[-1][:125]
            ids=[int(x) for x in sorted(set(re.findall(r'"source_ids"\s*:\s*\[([^]]+)\]',data))) if False]
            match=re.search(r'EXPECTED_SOURCE_IDS:\s*(\[[^\n]*\])',user)
            ids=json.loads(match.group(1)) if match else []
            obj={'summary':('REPAIRED ' if role in ('merge_repair','vf_merge_repair') and 'Verifier flagged' in user else '')+'Combined evidence '+data[:90],'discrepancies':'none',
                 'uncertainty':'none'}
        elif role in ('verify','vf_verify','verify_nocompat'):

            trigger='SMOKE_TRIGGER_REPLAN' in user
            repair='SMOKE_TRIGGER_REPAIR' in user
            source_retry='SMOKE_TRIGGER_SOURCE_RETRY' in user
            unknown='SMOKE_TRIGGER_UNKNOWN' in user
            obj={'grounding':'unsupported' if source_retry else 'supported','coverage':'complete',
                 'compatibility':'unclear' if unknown else ('incompatible' if (trigger or repair) else 'compatible'),
                 'status':'unknown' if unknown else ('incompatible' if (trigger or repair or source_retry) else 'compatible'),
                 'issue_type':'unknown' if unknown else ('plan_defect' if trigger else ('local_falsehood' if source_retry else ('composition_mismatch' if repair else 'none'))),
                 'reason':'insufficient evidence' if unknown else ('bad dependency structure' if trigger else ('source fact needs re-extraction' if source_retry else ('reconcile this merge' if repair else 'valid integration'))),
                 'recommended_action':'abstain' if unknown else ('replan' if trigger else ('retry_source' if source_retry else ('repair_merge' if repair else 'accept'))),
                 'affected_source_ids':[0] if source_retry else []}
            obj['claim_evidence']=mock_claim_evidence(user)
            if role=='verify_nocompat':
                obj['compatibility']='not_checked'
                if obj['issue_type'] in ('composition_mismatch','contradiction'):obj['issue_type']='missing_evidence'
                if obj['status']=='incompatible' and obj['grounding']=='supported':obj['coverage']='missing'
        elif role=='vf_source':obj={'status':'pass','reason':'quote supported'}
        elif role in ('answer','full_context'):obj={'answer':'unknown'}
        else:raise ValueError(role)
        s=json.dumps(obj,ensure_ascii=False)
        r=Reply(s,max(1,(len(system)+len(user))//4),max(1,len(s)//4),0.001)
        self.cache.put(key,r);record_generation(key,role,r,max_new_tokens);return r

class QwenLLM:
    """ONE HF Qwen model with bitsandbytes 4-bit; schema-constrained every generation."""
    def __init__(self):
        from importlib import metadata
        from packaging.version import Version
        packages={'transformers':'transformers>=4.46,<5','accelerate':'accelerate>=1.0',
                  'bitsandbytes':'bitsandbytes>=0.43','lm-format-enforcer':'lm-format-enforcer==0.11.3',
                  'pydantic':'pydantic>=2,<3','packaging':'packaging'}
        upgrades=[]
        for pkg,pin in packages.items():
            try:
                v=Version(metadata.version(pkg))
                if pkg=='transformers' and not (Version('4.46')<=v<Version('5')):upgrades.append(pin)
                if pkg=='pydantic' and v.major!=2:upgrades.append(pin)
                if pkg=='lm-format-enforcer' and v!=Version('0.11.3'):upgrades.append(pin)
            except metadata.PackageNotFoundError:upgrades.append(pin)
        if upgrades:
            raise RuntimeError('Model dependencies changed after startup: '+repr(upgrades)+
                '. Run the startup dependency preflight in a clean Kaggle kernel.')
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (build_transformers_prefix_allowed_tokens_fn,
                                                                build_token_enforcer_tokenizer_data)
        if not torch.cuda.is_available():
            raise RuntimeError('Select a Kaggle GPU before RUN_MODE=pilot/final.')
        self.torch=torch;self.JsonSchemaParser=JsonSchemaParser
        self.build_fn=build_transformers_prefix_allowed_tokens_fn
        self.build_token_data=build_token_enforcer_tokenizer_data
        torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
        self.tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,**({'revision':MODEL_REVISION} if MODEL_REVISION else {}))

        args={'device_map':({'':0} if SINGLE_GPU else 'auto'),'torch_dtype':torch.float16}
        if LOAD_4BIT:
            args['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                                                            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
        self.model=AutoModelForCausalLM.from_pretrained(MODEL_ID,**args,
                            **({'revision':MODEL_REVISION} if MODEL_REVISION else {})).eval()
        self.token_data=self.build_token_data(self.tokenizer, vocab_size=self.model.config.vocab_size)
        self.cache=DiskCache(ROOT/'response_cache_v13_1_4.jsonl')

        try:
            from lmformatenforcer import CharacterLevelParserConfig
            self.parser_config=CharacterLevelParserConfig(max_consecutive_whitespaces=LMFE_MAX_WHITESPACE,
                                                            force_json_field_order=True)
        except Exception as exc:
            print('LMFE whitespace limit unavailable; using defaults:',exc);self.parser_config=None
        print('Loaded one model and LMFE constrained JSON backend:',MODEL_ID)
    def ask(self,role,system,user,max_new_tokens=200):
        assert role in SCHEMAS,f'No schema specified for role {role}'
        schema=SCHEMAS[role]
        k=sha('qwen-v12-lmfe-0113',MODEL_ID,MODEL_REVISION,LOAD_4BIT,SINGLE_GPU,LMFE_MAX_WHITESPACE,role,
              schema.model_json_schema(),system,user,max_new_tokens)
        cached=self.cache.get(k)
        if cached is not None:
            record_generation(k,role,cached,max_new_tokens);return cached
        prompt=self.tokenizer.apply_chat_template([{'role':'system','content':system},
                                                  {'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
        ids=self.tokenizer(prompt,return_tensors='pt',add_special_tokens=False).to(self.model.device)
        parser=(self.JsonSchemaParser(schema.model_json_schema(),config=self.parser_config)
                if self.parser_config is not None else self.JsonSchemaParser(schema.model_json_schema()))
        prefix_fn=self.build_fn(self.token_data,parser)
        start=time.perf_counter()
        try:
            with self.torch.inference_mode():
                out=self.model.generate(**ids,max_new_tokens=max_new_tokens,do_sample=False,
                       prefix_allowed_tokens_fn=prefix_fn,pad_token_id=self.tokenizer.eos_token_id)
            torch_tokens=out[0,ids['input_ids'].shape[1]:]
            self.torch.cuda.synchronize()
            reply=Reply(self.tokenizer.decode(torch_tokens,skip_special_tokens=True),
                        int(ids['input_ids'].shape[1]),int(len(torch_tokens)),time.perf_counter()-start)
            del out,torch_tokens,ids,prefix_fn,parser
        except Exception as exc:

            raise RuntimeError(f'Constrained generation failed for {role}: {exc}') from exc

        self.cache.put(k,reply);record_generation(k,role,reply,max_new_tokens)
        return reply


REQUESTED_TEST_N = PILOT_TEST_N if RUN_MODE=="pilot" else FINAL_TEST_N

@dataclass
class Case:
    case_id: str
    query: str
    gold_answer: str
    question_type: str
    docs: list
    source: str = "MultiHopRAG"

def load_json_file(name):
    attached=Path(DATA_DIR)/name if DATA_DIR else None
    if attached is not None and attached.exists():
        path=attached
    else:
        if importlib.util.find_spec("huggingface_hub") is None:
            subprocess.check_call([sys.executable,"-m","pip","install","-q","huggingface_hub"])
        from huggingface_hub import hf_hub_download
        path=Path(hf_hub_download(repo_id=DATASET_REPO,filename=name,repo_type="dataset"))
    return json.loads(path.read_text(encoding="utf-8")),str(path)

def load_cases():
    questions,qpath=load_json_file("MultiHopRAG.json")
    articles,cpath=load_json_file("corpus.json")
    if isinstance(questions,dict):questions=questions.get("data",questions.get("MultiHopRAG",[]))
    if isinstance(articles,dict):articles=articles.get("data",articles.get("corpus",[]))
    assert isinstance(questions,list) and isinstance(articles,list),"Unexpected dataset format. Inspect downloaded JSON."
    print("MultiHopRAG QA fields:",sorted(questions[0]) if questions else [],
          "| evidence example:",str((questions[0].get("evidence_list") or [None])[0])[:240] if questions else "none")
    print("MultiHopRAG corpus fields:",sorted(articles[0]) if articles else [])
    def normurl(x):
        return re.sub(r"/$", "", str(x or "").strip().lower())
    def article_url(item):
        return next((normurl(item.get(k)) for k in ("url", "article_url", "source_url", "link") if item.get(k)), "")
    article_map=defaultdict(list)
    for item in articles:
        title=str(item.get("title","")).strip()
        body=item.get("body",item.get("content",item.get("text","")))
        if title and isinstance(body,str) and body.strip():article_map[title].append(item)
    cases=[];reject=Counter(); seen_queries=set(); ambiguous_examples=[]
    for index,row in enumerate(questions):
        if row.get("question_type") not in QUESTION_TYPES:
            reject["excluded_question_type"]+=1;continue
        ev=row.get("evidence_list") or []
        if not isinstance(ev,list) or not MIN_EVIDENCE <= len(ev) <= MAX_EVIDENCE:
            reject["not_3_to_4_evidence"]+=1;continue
        if not str(row.get("answer","")).strip():
            reject["empty_answer"]+=1;continue
        query=str(row.get("query", "")).strip()
        key_query=re.sub(r"\s+"," ",query).lower()
        if key_query in seen_queries:
            reject["duplicate_question"]+=1;continue
        doclist=[];seen_doc_keys=set()
        for item in ev:
            title=((item.get("title") or "") if isinstance(item,dict) else str(item)).strip()
            evidence_url=article_url(item) if isinstance(item,dict) else ""
            matches=article_map.get(title,[])
            if evidence_url:
                chosen=[x for x in matches if article_url(x)==evidence_url]
                if not chosen and len(matches)==1 and not article_url(matches[0]):

                    chosen=matches
                    reject["unique_title_fallback_no_corpus_url"]+=1
            else:
                chosen=matches if len(matches)==1 else []
            if len(chosen)!=1:
                reject["ambiguous_or_missing_evidence"]+=1
                if len(ambiguous_examples)<5:ambiguous_examples.append({"title":title,"evidence_url":evidence_url,"candidates":len(matches)})
                doclist=[];break
            d=chosen[0];unique_key=(title,article_url(d))
            if unique_key in seen_doc_keys:continue
            seen_doc_keys.add(unique_key)
            doclist.append({"title":title,"url":article_url(d),"source":d.get("source",""),
                            "date":d.get("published_at",""),
                            "body":d.get("body",d.get("content",d.get("text","")))})
        if len(doclist)<MIN_EVIDENCE:continue
        seen_queries.add(key_query)
        cases.append(Case(f"mhr_{index:05d}",query,str(row["answer"]),str(row["question_type"]),doclist))
    if not cases:raise RuntimeError("No cases matched! Examine corpus schema and evidence title matches.")

    bytype=defaultdict(list)
    for c in cases:bytype[c.question_type].append(c)
    rng=random.Random(SEED)
    for values in bytype.values():rng.shuffle(values)
    mixed=[]
    while any(bytype.values()):
        for typ in QUESTION_TYPES:
            if bytype[typ]:mixed.append(bytype[typ].pop())
    cases=mixed


    offset=DEV_N+(PILOT_TEST_N if (RUN_MODE=='final' and EXCLUDE_PILOT_FROM_FINAL) else 0)
    limit=offset+REQUESTED_TEST_N
    if len(cases)<limit:
        raise RuntimeError(f"Only {len(cases)} usable cases; requested {limit}. Reduce counts or fix dataset parsing.")
    manifest={"qa_path":qpath,"corpus_path":cpath,"qa_sha256":hashlib.sha256(Path(qpath).read_bytes()).hexdigest(),
              "corpus_sha256":hashlib.sha256(Path(cpath).read_bytes()).hexdigest(),"qa_rows":len(questions),
              "corpus_rows":len(articles),"usable":len(cases),"rejections":dict(reject),"repository":DATASET_REPO,
              "retrieval":"oracle gold evidence titles; no learned retriever", "splitting":"seeded type-interleaved shuffle; normalized questions deduplicated; development/test disjoint",
              "ambiguous_evidence_examples":ambiguous_examples}
    manifest['test_slice']=[offset,limit];manifest['pilot_slice']=[DEV_N,DEV_N+PILOT_TEST_N]
    return cases[:DEV_N],cases[offset:limit],manifest

def smoke_cases():
    return [
      Case("fixture_1","Which organization was founded earlier?","Orion","comparison_query",[
       {"title":"Orion history","url":"","source":"fixture","date":"2022","body":"Orion was founded in 1997 to build batteries."},
       {"title":"Nova history","url":"","source":"fixture","date":"2022","body":"Nova was founded in 2008 to build cameras."},
       {"title":"History review","url":"","source":"fixture","date":"2023","body":"The 1997 Orion founding predates the 2008 Nova founding."}],"MOCK_ONLY"),
      Case("fixture_2","Which city houses the institute?","Port City","inference_query",[
       {"title":"Institute note","url":"","source":"fixture","date":"2021","body":"The Center for Ocean Ecology operates in Port City."},
       {"title":"City report","url":"","source":"fixture","date":"2022","body":"Port City hosts several research institutes including the Center for Ocean Ecology."},
       {"title":"Regional review","url":"","source":"fixture","date":"2023","body":"Port City is on the southern coastline."},
       {"title":"Institution listing","url":"","source":"fixture","date":"2023","body":"The Ocean Ecology institute is located at Port City."}],"MOCK_ONLY")]


@dataclass
class PlanState:
    plan: DAGPlan
    graph: nx.DiGraph
    joins: list
    leaves: list
    root: str
    nodes: dict
    origin: str
    revision: int = 0

def validate_plan(plan,source_count,origin='llm',revision=0):
    if not isinstance(plan,DAGPlan):raise ValueError('Plan is not a validated schema object')
    k=source_count
    leaves=[f'S{i}' for i in range(k)]
    joins_expected={f'J{i}' for i in range(k-1)}
    names=[m.node_id for m in plan.merges]
    if len(names)!=k-1 or set(names)!=joins_expected or len(names)!=len(set(names)):
        raise ValueError('Plan must contain exactly J0..J(k-2), each once')
    g=nx.DiGraph(); g.add_nodes_from(leaves,kind='source')
    for m in plan.merges:
        if m.left == m.right or m.left==m.node_id or m.right==m.node_id:
            raise ValueError('Self dependency or duplicate parent')
        if not m.purpose.strip() or not m.vf_criterion.strip():
            raise ValueError('Empty task instruction or verification criterion')
        if m.left not in set(leaves)|joins_expected or m.right not in set(leaves)|joins_expected:
            raise ValueError('Reference to nonexistent parent')
        g.add_node(m.node_id,kind='join')
        g.add_edge(m.left,m.node_id);g.add_edge(m.right,m.node_id)
    if not nx.is_directed_acyclic_graph(g):raise ValueError('Cycle in plan')
    if plan.root not in joins_expected or g.out_degree(plan.root)!=0:
        raise ValueError('Invalid final root')
    if any(g.in_degree(j)!=2 for j in joins_expected):raise ValueError('A join is not binary')
    if any(g.in_degree(s)!=0 or g.out_degree(s)!=1 for s in leaves):
        raise ValueError('Source omitted, reused, or not a leaf')
    if any(g.out_degree(j)!=(0 if j==plan.root else 1) for j in joins_expected):
        raise ValueError('Dangling or multiply reused merge')
    if set(nx.ancestors(g,plan.root))|{plan.root}!=set(g.nodes):
        raise ValueError('Not all source and merge nodes reach the root')
    topo=[n for n in nx.topological_sort(g) if n in joins_expected]
    return PlanState(plan,g,topo,leaves,plan.root,{m.node_id:m for m in plan.merges},origin,revision)

def fallback_plan(k):
    specs=[]
    previous='S0'
    for i in range(1,k):
        n=f'J{i-1}';specs.append(PlanNode(node_id=n,left=previous,right=f'S{i}',
            purpose='Combine evidence without losing qualifiers and provenance',
            vf_criterion='Both parent meanings, source attributions, dates and scopes must be preserved'))
        previous=n
    return DAGPlan(merges=specs,root=previous)

def plan_prompt(case,prior=None,diagnosis=None):
    docs=[{'id':f'S{i}','title':d['title'],'publisher':str(d.get('source',''))[:80],
           'date':str(d.get('date',''))[:30]}
          for i,d in enumerate(case.docs)]
    pre=(f'QUESTION: {case.query}\nNUMBER_OF_SOURCES: {len(case.docs)}\nDOCUMENTS: '+
         json.dumps(docs,ensure_ascii=False)+'\n')
    if prior is not None:
        pre+=('PREVIOUS_PLAN: '+prior.plan.model_dump_json()+'\nFAILURE_DIAGNOSIS: '+
              str(diagnosis)[:700]+'\nRevise the plan to address the identified error.\n')
    k=len(case.docs)
    return pre+('Design a verification-aware dependency DAG to integrate these document experts. '
        f'Return EXACTLY {k-1} merges with node_id values '+', '.join(f'J{i}' for i in range(k-1))+
        f'; every source S0..S{k-1} must appear exactly once as a parent. '
        'Return exactly k-1 named merge nodes J0..J(k-2) (k=NUMBER_OF_SOURCES), each with two distinct '
        'parent ids drawn from S0..S(k-1) and J0..J(k-2). Produce one connected ACYCLIC binary '
        'tree using each source once, every merge except root once, with a single root. '
        'Choose meaningful evidence integration order and planner-specific semantic passing criterion '
        'for EACH merge, including entity scope, definitions, reference periods, provenance. '
        'Do NOT assume all source claims can be combined or that evidence is sufficient. '
        'Return JSON according to enforced schema. No source text is needed at planning time.')

PLAN_ERROR_CODES=(('not a validated schema','parse_failure'),('exactly J0','wrong_merge_ids_or_count'),
    ('Self dependency','self_or_duplicate_parent'),('Empty task','empty_instruction'),
    ('nonexistent parent','bad_edge'),('Cycle','cycle'),('final root','bad_root'),('not binary','non_binary'),
    ('Source omitted','source_coverage'),('Dangling or multiply','merge_reuse'),('reach the root','disconnected'))

def plan_error_code(message):
    for needle,code in PLAN_ERROR_CODES:
        if needle in str(message):return code
    return 'other:'+str(message)[:40]

def parse_plan(reply,k):
    obj=parse_reply(reply,SCHEMAS.get(f'plan_k{k}',DAGPlan))
    return DAGPlan.model_validate(obj.model_dump()) if obj is not None else None

def make_plan(llm,case):
    replies=[];last_error='';errors=[];k=len(case.docs)
    for attempt in range(2):
        prompt=plan_prompt(case)+(f'\nFIX_PREVIOUS_ERROR: {last_error}' if last_error else '')
        r=llm.ask(f'plan_k{k}',SYSTEM,prompt,PLAN_MAX_NEW_TOKENS);replies.append(r)
        obj=parse_plan(r,k)
        try:return validate_plan(obj,k,'llm',0),replies,False,errors
        except ValueError as e:last_error=str(e);errors.append(plan_error_code(e))
    spec=validate_plan(fallback_plan(k),k,'deterministic_fallback',0)
    return spec,replies,True,errors

def attempt_replan(llm,case,current,reason):
    if MAX_REPLANS<1:return None,[],False,'replanning_disabled'
    k=len(case.docs)
    r=llm.ask(f'replan_k{k}',SYSTEM,plan_prompt(case,current,reason),PLAN_MAX_NEW_TOKENS)
    obj=parse_plan(r,k)
    try:
        nxt=validate_plan(obj,k,'llm_replan',current.revision+1)
    except ValueError as e:return None,[r],False,'replan_invalid:'+plan_error_code(e)
    if nxt.plan.model_dump()==current.plan.model_dump():
        return None,[r],False,'replan_identical'
    return nxt,[r],True,'replan_applied'

def parents(spec,node):return list(spec.graph.predecessors(node))
def sources(spec,node):
    return sorted(int(n[1:]) for n in nx.ancestors(spec.graph,node) if n.startswith('S'))
def norm(s):
    s=re.sub(r'[^a-z0-9 ]',' ',str(s).strip().lower())
    return ' '.join(x for x in s.split() if x not in ('a','an','the'))
def canonical_answer(s):
    """V12: map 'No, the article ...' -> 'no' so yes/no questions are scored on polarity."""
    t=norm(s)
    m=re.match(r'^(yes|no)\b',t)
    return m.group(1) if m else t
def exact_match(x,y):return int(canonical_answer(x)==canonical_answer(y))
def lenient_match(x,y):
    """Pre-declared SECONDARY metric: canonical gold contained in canonical prediction."""
    p,g=canonical_answer(x),canonical_answer(y)
    if not g:return 0
    if g in ('yes','no'):return int(p==g)
    return int(re.search(r'\b'+re.escape(g)+r'\b',p) is not None)
def answer_f1(x,y):
    a=norm(x).split();b=norm(y).split()
    if not a or not b:return float(a==b)
    c=sum((Counter(a)&Counter(b)).values())
    return 2*c/(len(a)+len(b)) if c else 0.0
STOP=set('the and for this that who what which where why when how into about with within from does have has were was are was by of in at on after before more other than'.split())
def words(s):return {w for w in re.findall(r'[a-z0-9]+',str(s).lower()) if len(w)>2 and w not in STOP}

def excerpt(doc,question):
    raw=re.sub(r'\s+',' ',str(doc['body'])).strip()
    if len(raw)<=DOC_CHARS:return raw
    sentences=re.split(r'(?<=[.!?])\s+',raw);q=words(question)
    order=sorted(range(len(sentences)),key=lambda i:(-len(words(sentences[i])&q),i))
    result=[];used=0
    for i in order:
        t=sentences[i].strip()
        if t and used+len(t)<=DOC_CHARS:result.append((i,t));used+=len(t)+1
    return ' '.join(t for _,t in sorted(result)) or raw[:DOC_CHARS]

def doc_context(doc,question):


    return (f"PUBLISHER: {doc.get('source','')}\nTITLE: {doc['title']}\n"
            f"DATE: {str(doc.get('date',''))[:10]}\nDOCUMENT:\n{excerpt(doc,question)}")

def fact_prompt(case,doc,previous=''):


    return (doc_context(doc,case.query)+f'\nQUESTION: {case.query}\n'+
      'You are the expert for THIS ONE article. The question needs several articles, so this article '
      'alone will usually NOT answer it. Do not answer the question. Report the specific claim, event, '
      'statement, number or portrayal in THIS article that concerns the people, organisations or events '
      'named in the question, including how this publisher describes it. Partial evidence is expected '
      'and useful. fact: one or two sentences stating that claim. quote: copy ONE short contiguous '
      'passage (under 200 characters) exactly from DOCUMENT that supports it. entity/time_scope/unit: '
      'only if explicitly stated, else "unknown". Use fact="unknown" and quote="" ONLY if the article '
      'mentions none of the entities or events in the question.'+
      (f'\nPREVIOUS ATTEMPT FAILED: {previous[:350]}' if previous else ''))

def fact_to_artifact(f,i,doc=None):
    meta={'publisher':str((doc or {}).get('source','')),'published':str((doc or {}).get('date',''))[:10]}
    return {**meta,'summary':f.fact if f else 'unknown','source_ids':[i],
            'quote':f.quote if f else '', 'limitations':f.limitations if f else 'unknown',
            'entity':f.entity if f else 'unknown','time_scope':f.time_scope if f else 'unknown',
            'unit':f.unit if f else 'unknown','parse_ok':f is not None}

def source_failure(f,context):
    """'' when the extraction is usable; otherwise a specific reason used in the retry prompt."""
    if f is None:return 'Output was not valid JSON (possibly cut off). Keep fact and quote short.'
    if not f.fact.strip() or f.fact.strip().lower()=='unknown':
        return ('fact was "unknown", but this article was selected as supporting evidence for the question; '
                'report what it says about the entities or events in the question.')
    doc=norm_text(context.split('\nDOCUMENT:\n',1)[-1]);q=norm_text(f.quote)
    if len(q)<8 or q not in doc:
        return 'quote was not found verbatim in DOCUMENT; copy a short passage character-for-character.'
    return ''

def source_valid(f,context):
    return source_failure(f,context)==''

def build_sources(llm,case):
    arts={};replymap={};contexts={};validmap={}
    for i,d in enumerate(case.docs):
        n=f'S{i}';ctx=doc_context(d,case.query);contexts[i]=ctx
        r=llm.ask('extract',SYSTEM,fact_prompt(case,d),EXTRACT_MAX_NEW_TOKENS)
        f=parse_reply(r,SourceFact)
        arts[n]=fact_to_artifact(f,i,d);replymap[n]=[r];validmap[n]=source_valid(f,ctx)
    return arts,replymap,contexts,validmap

def retry_bad_sources(llm,case,raw,contexts,validmap,replies_first=None):
    arts={k:dict(v) for k,v in raw.items()};replies={n:[] for n in raw};flags=[]
    for i,d in enumerate(case.docs):
        n=f'S{i}'
        if not validmap[n]:
            flags.append(n)
            first=parse_reply(replies_first[n][0],SourceFact) if replies_first else None
            reason=source_failure(first,contexts[i]) or 'Python quote or schema failure'
            r=llm.ask('extract_retry',SYSTEM,fact_prompt(case,d,reason),EXTRACT_MAX_NEW_TOKENS)
            replies[n].append(r);f=parse_reply(r,SourceFact)
            if source_valid(f,contexts[i]):arts[n]=fact_to_artifact(f,i,d)
    return arts,replies,flags


def join_prompt(case,spec,node,arts,extra='',contexts=None):
    m=spec.nodes[node];pp=(m.left,m.right)
    payload={p:arts[p] for p in pp}


    docs=('SOURCE DOCUMENTS FOR REPAIR:\n'+'\n\n'.join(f'DOCUMENT S{i}:\n{contexts[i]}'
          for i in sources(spec,node))+'\n') if contexts else ''
    return (f'QUESTION: {case.query}\nJOIN_ID: {node}\nPURPOSE: {m.purpose}\n'
         f'PLANNER_VF: {m.vf_criterion}\nEXPECTED_SOURCE_IDS: '+json.dumps(sources(spec,node))+'\n'
         +docs+'PARENT ARTIFACTS:\n'+json.dumps(payload,ensure_ascii=False)+'\n'
         'Write one intermediate evidence note for the downstream step. Carry forward EVERY claim from '
         'both parents that concerns the question, each tagged with its publisher and date, keeping exact '
         'entities, time frames, numbers and the wording of key claims. Do NOT answer the question. Do NOT '
         'write that a parent "does not provide information" when it states a relevant claim; report a gap '
         'only when a parent summary is literally "unknown". In discrepancies, name any mismatch in entity, '
         'time period, scope or definition between the parents, else "none". '+extra)

def join_valid(v,spec,node):



    return bool(v and v.summary.strip() and v.summary.strip().lower()!='unknown')

def join_artifact(v,spec,node):
    return {'summary':v.summary if v else 'unknown','source_ids':sources(spec,node),
            'discrepancies':v.discrepancies if v else 'invalid_or_truncated_json',
            'uncertainty':v.uncertainty if v else 'unknown','parse_ok':v is not None,
            'declared_evidence_ids':sources(spec,node) if v else []}

def artifact_fingerprint(spec,node,arts):
    m=spec.nodes[node]
    return sha(node,m.left,m.right,m.purpose,m.vf_criterion,arts[m.left],arts[m.right])

def run_join(llm,case,spec,node,arts,role='merge',extra='',contexts=None):
    r=llm.ask(role,SYSTEM,join_prompt(case,spec,node,arts,extra,contexts),MERGE_MAX_NEW_TOKENS)
    obj=parse_reply(r,JoinOutput)
    return join_artifact(obj,spec,node),r,join_valid(obj,spec,node)

MAX_CLAIMS_PER_MERGE=5
NEGATIVE_SOURCE_CLAIM=re.compile(r"\b(did not|does not|do not|never|neither|none of|no (?:mention|information|evidence|indication)|didn't|doesn't|not reported|without mentioning)\b",re.I)

def merge_claims(artifact):
    """Split merge summary into <=5 auditable units; no text is silently dropped.

    This is a deterministic segmentation heuristic, NOT semantic proposition parsing.
    A long segment may contain several propositions; report this limitation.
    """
    summary=re.sub(r'\s+',' ',str(artifact.get('summary','')).strip())
    if not summary:return ['(empty merged summary)']
    parts=[x.strip() for x in re.split(r'(?<=[.!?;])\s+(?=[A-Z0-9\"\'])',summary) if x.strip()]
    if not parts:parts=[summary]
    if len(parts)>MAX_CLAIMS_PER_MERGE:
        parts=parts[:MAX_CLAIMS_PER_MERGE-1]+[' '.join(parts[MAX_CLAIMS_PER_MERGE-1:])]
    assert ' '.join(parts)==summary,(parts,summary)
    return parts

def summary_truncation_suspected(artifact):
    """A diagnostic, NOT proof of truncation: schema-cap text ending mid-sentence.

    Remains part of the same DAG artifact, but cannot be automatically accepted.
    """
    txt=str(artifact.get('summary','')).strip()
    return len(txt)>=895 and not bool(re.search(r'[.!?][\"\'\u201d\)]*$',txt))


def make_evidence_passages(contexts, allowed_sources, target_chars=235, max_chars=280):
    """Lossless, deterministic numbered chunks of ARTICLE body only.

    Passage IDs uniquely encode the source number and local chunk number, and the
    quoted passage is copied by Python. We do not ask Qwen to type or approximate it.
    Sentence-aware packing improves readability. Long sentences are split only on
    whitespace; consecutive chunks preserve every character except delimiters.
    """
    bank={}
    for sid in sorted(allowed_sources):
        context=str(contexts[sid])
        body=context.split('\nDOCUMENT:\n',1)[-1].strip()
        sentences=re.split(r'(?<=[.!?;])\s+',body)
        pieces=[]
        for sent in sentences:
            sent=sent.strip()
            if not sent:continue

            if len(sent)<=max_chars:
                pieces.append(sent)
            else:
                tokens=sent.split()
                buffer=''
                for word in tokens:
                    if buffer and len(buffer)+1+len(word)>max_chars:
                        pieces.append(buffer);buffer=word
                    else:buffer=(buffer+' '+word).strip()
                if buffer:pieces.append(buffer)
        chunks=[];current=''
        for piece in pieces:
            if current and len(current)+1+len(piece)>target_chars:
                chunks.append(current);current=piece
            else:current=(current+' '+piece).strip()
        if current:chunks.append(current)
        for ix,p in enumerate(chunks):
            pid=f'E{sid}_{ix}'
            if len(pid)>8:raise ValueError('Evidence passage ID overflow')

            assert p.strip() and norm_text(p) in norm_text(body)
            bank[pid]={'source_id':sid,'text':p}
    return bank


def mock_claim_evidence(prompt):
    """For smoke tests only: valid passage IDs, not a semantic oracle."""
    ids=re.findall(r'^C(\d+): ',prompt,re.M)
    passages=re.findall(r'^\[(E\d+_\d+)\] \[S\d+\]',prompt,re.M)
    selected=passages[:1]
    return [{'claim_id':'C'+i,'judgment':'supported','evidence_ids':selected} for i in ids]


def claim_evidence_audit(checks, claims, bank):
    """Validate EXISTENCE of cited passages; NEVER infer semantic entailment.

    A model-reported contradiction with a real passage remains a *provisional*
    semantic claim, NOT a Python-proved incompatibility. Unknown evidence stays
    unresolved; grounded labels from the model are still subject to manual review.
    """
    expected={f'C{i}' for i in range(len(claims))}
    provided=[e.claim_id for e in checks]
    entries=[];problems=[];model_contradictions=[]
    if set(provided)!=expected or len(provided)!=len(expected):
        problems.append('missing_duplicate_or_unexpected_claim_ids')
    for i,claim in enumerate(claims):
        cid=f'C{i}'
        records=[e for e in checks if e.claim_id==cid]
        if len(records)!=1:
            entries.append({'claim_id':cid,'claim':claim,'result':'missing_or_duplicate'})
            continue
        e=records[0]
        ids=list(e.evidence_ids)
        present=bool(ids) and len(set(ids))==len(ids) and all(pid in bank for pid in ids)
        selected=[{'evidence_id':pid,'source_id':bank[pid]['source_id'],
                   'passage':bank[pid]['text']} for pid in ids if pid in bank]
        negative=bool(NEGATIVE_SOURCE_CLAIM.search(claim))
        if e.judgment in ('not_found','unclear'):
            problems.append(cid+':'+e.judgment)
            if ids:problems.append(cid+':unexpected_ids_for_'+e.judgment)
            result=e.judgment
        elif not present:
            problems.append(cid+':missing_or_invalid_evidence_ids')
            result='unverifiable_evidence_id'
        elif e.judgment=='contradicted':


            model_contradictions.append(cid)
            problems.append(cid+':model_contradiction_needs_semantic_review')
            result='model_reported_contradiction_unconfirmed'
        elif negative:

            problems.append(cid+':negative_source_claim_unverified')
            result='negative_source_claim_unverified'
        else:
            result='valid_evidence_id_semantics_unverified'
        entries.append({'claim_id':cid,'claim':claim,'judgment':e.judgment,
                        'evidence_ids':ids,'resolved_passages':selected,
                        'negative_source_claim':negative,'result':result})
    return {'claims':entries,'problems':problems,
            'grounding_failure':False,
            'model_contradictions':model_contradictions,
            'unresolved':bool(problems),'total':len(claims),
            'valid_evidence_ids':sum(len(x.get('resolved_passages',[])) for x in entries),
            'passage_bank_size':len(bank)}


def verify_prompt(case,spec,node,arts,contexts,variant='full'):
    m=spec.nodes[node]
    bank=make_evidence_passages(contexts,sources(spec,node))
    heads=[]
    for i in sources(spec,node):
        metadata=contexts[i].split('\nDOCUMENT:\n',1)[0]
        heads.append(f'SOURCE S{i}:\n{metadata}')
    passages='\n'.join(f'[{pid}] [S{v["source_id"]}] {v["text"]}' for pid,v in bank.items())
    numbered='\n'.join(f'C{i}: {t}' for i,t in enumerate(merge_claims(arts[node])))
    truncation=(
        'WARNING: the proposed merge appears to stop mid-sentence at the 900-character '
        'schema cap. Do not mark coverage complete without evidence; flag unclear.\n'
        if summary_truncation_suspected(arts[node]) else '')
    return (f'QUESTION: {case.query}\nJOIN: {node}\nMERGE PURPOSE: {m.purpose}\n'
        f'REQUIRED CONSUMER CONTRACT: {m.vf_criterion}\n'
        'SOURCE METADATA:\n'+'\n'.join(heads)+'\n'
        'EVIDENCE PASSAGES (copied verbatim by Python; only these IDs are legal):\n'+passages+'\n'
        'PARENT ARTIFACTS:\n'+json.dumps({p:arts[p] for p in (m.left,m.right)},ensure_ascii=False)+'\n'
        'PROPOSED MERGE:\n'+json.dumps(arts[node],ensure_ascii=False)+'\n'
        +truncation+
        'CLAIM CHECKLIST (evaluate EVERY C-id once):\n'+numbered+'\n'
        'First emit claim_evidence in C-id order. For every claim, use judgment=supported, '
        'contradicted, not_found, or unclear. For supported or contradicted, select ONE OR TWO '
        'existing evidence_ids from the EVIDENCE PASSAGES table. NEVER write your own quotation. '
        'For not_found or unclear, write evidence_ids=[]. Never invent IDs. '
        'Do not treat the mere existence of a passage as proof that it supports or contradicts '
        'the claim; reason about entity, time, publisher and negation. '
        'A single passage cannot establish that a publisher NEVER reported something; '
        'find an explicit contradictory passage or mark uncertainty.\n'
        'Evaluate grounding and coverage separately. In particular, check publisher/date '
        'attribution, explicit negative claims, and whether a relevant parent fact is lost. '
        'For a claimed contradiction, explain precisely which words in the chosen passage '
        'conflict with the claim. If the evidence is insufficient, choose unclear; do not guess.\n'
        'Fill the checklist first, then the overall status. '
        'grounding: check EVERY claim including any assertion that a publisher did NOT report a fact '
        'coverage missing when question-relevant parent/source evidence is dropped.\n'
        +(('compatibility: incompatible only for entity, time, definition or scope mismatches '
        'that make combination misleading for the consumer contract even when each parent is supported. '
        'Articles do NOT need to reference or cite each other. '
        'status compatible only if grounding=supported, coverage=complete and '
        'compatibility=compatible; incompatible if a check fails; otherwise unknown.\n')
        if variant=='full' else
        ('compatibility: NOT assessed; write not_checked. Do not diagnose composition-only '
         'or plan defects. Articles need not cite each other. status compatible only when '
         'grounding=supported and coverage=complete, incompatible if either fails, '
         'otherwise unknown.\n'))+
        (('Use issue_type=plan_defect and recommended_action=replan ONLY when this DAG '
          'prevents a required comparison at any later merge. Never replan because articles '
          'fail to reference each other. ') if variant=='full' else
         ('This grounding-and-coverage arm must not diagnose plan defects or request replanning. '))+
        'If all checks pass, recommended_action=accept. Never mark unknown as compatible. '
        'Use affected_source_ids only for a specific retry_source, else [].')


VERDICT_FIXUPS=Counter()

def verifier(llm,case,spec,node,arts,contexts,role='verify',inject=''):
    nocompat=role=='verify_nocompat'
    r=llm.ask(role,SYSTEM,verify_prompt(case,spec,node,arts,contexts,'nocompat' if nocompat else 'full')+inject,
              VERIFY_MAX_NEW_TOKENS)
    if nocompat:
        raw=parse_reply(r,VerdictNoCompat)
        if raw is None:
            v=None
        else:



            derived=('incompatible' if (raw.grounding=='unsupported' or raw.coverage=='missing')
                     else 'unknown' if (raw.grounding=='unclear' or raw.coverage=='unclear')
                     else 'compatible')
            if raw.status!=derived:
                VERDICT_FIXUPS[f'nocompat_model_{raw.status}_to_{derived}']+=1
            derived_issue=('unsupported_claim' if raw.grounding=='unsupported' else
                           'missing_evidence' if raw.coverage=='missing' else
                           'unknown' if derived=='unknown' else 'none')
            action=('accept' if derived=='compatible' else
                    'repair_merge' if derived=='unknown' else
                    raw.recommended_action if raw.recommended_action in ('retry_source','repair_merge','abstain')
                    else 'repair_merge')
            v=Verdict(**{**raw.model_dump(),'compatibility':'compatible',
                         'status':derived,'issue_type':derived_issue,'recommended_action':action})
    else:
        v=parse_reply(r,Verdict)


    claims=merge_claims(arts[node])
    raw_checks=v.claim_evidence if v is not None else []
    bank=make_evidence_passages(contexts,sources(spec,node))
    evidence=claim_evidence_audit(raw_checks,claims,bank)
    evidence['summary_truncation_suspected']=summary_truncation_suspected(arts[node])
    r.evidence_audit=evidence
    if v is not None and (evidence['unresolved'] or evidence['summary_truncation_suspected']):
        if v.status=='compatible':
            VERDICT_FIXUPS['evidence_or_truncation_unresolved_prevents_acceptance']+=1
            reasons=(evidence['problems']+(['merge_summary_truncation_suspected']
                      if evidence['summary_truncation_suspected'] else []))
            v=v.model_copy(update={'grounding':'unclear','status':'unknown',
                'issue_type':'unknown','recommended_action':'repair_merge',
                'reason':('Evidence unresolved: '+', '.join(reasons))[:240]})


    if v is None:
        v=Verdict(claim_evidence=[],grounding='unclear',coverage='unclear',compatibility='unclear',status='unknown',
                  issue_type='unknown',reason='invalid_or_truncated_verifier_output',recommended_action='abstain')



    fails=[name for name,bad in (('unsupported_claim',v.grounding=='unsupported'),
                                 ('missing_evidence',v.coverage=='missing'),
                                 ('composition_mismatch',v.compatibility=='incompatible')) if bad]
    unclear='unclear' in (v.grounding,v.coverage,v.compatibility)
    rank={'compatible':0,'unknown':1,'incompatible':2}
    checklist='incompatible' if fails else ('unknown' if unclear else 'compatible')
    final=max(v.status,checklist,key=rank.get)
    if final!=v.status:
        VERDICT_FIXUPS[f'checklist_{v.status}_to_{final}']+=1
        upd={'status':final}
        if final=='incompatible' and v.issue_type in ('none','unknown'):upd['issue_type']=fails[0]
        if final=='unknown' and v.issue_type=='none':upd['issue_type']='unknown'
        v=v.model_copy(update=upd)

    if v.status=='compatible' and v.recommended_action!='accept':
        VERDICT_FIXUPS['compatible_but_not_accept']+=1
        v=v.model_copy(update={'recommended_action':'accept'})
    elif v.status!='compatible' and v.recommended_action=='accept':
        VERDICT_FIXUPS['flagged_but_accept']+=1
        v=v.model_copy(update={'recommended_action':'repair_merge'})
    return v,r

def local_vf(llm,case,spec,node,art,contexts):
    ix=int(node[1:]);ctx=contexts[ix]
    prompt=(f'QUESTION: {case.query}\nEXCERPT: {ctx}\nEXTRACTED ARTIFACT: '+json.dumps(art,ensure_ascii=False)+
            '\nCheck whether the quote and reported fact are directly supported by the exact document. '
            'Use status unknown if not decidable.')
    r=llm.ask('vf_source',SYSTEM,prompt,150)
    v=parse_reply(r,LocalVerdict)
    if v is None:v=LocalVerdict(status='unknown',reason='invalid_or_truncated_vf')
    return v,r

def merge_features(case,spec,node,artifacts,contexts):
    m=spec.nodes[node]
    if m.left not in artifacts or m.right not in artifacts or node not in artifacts:
        return dict(local_risk=1.,merge_risk=1.,structure=0,est_tokens=VERIFY_MAX_NEW_TOKENS+500)
    aa,bb=(str(artifacts[p]['summary']) for p in (m.left,m.right))
    sm=str(artifacts[node]['summary'])
    a,b,u=words(aa),words(bb),words(aa)|words(bb)
    novelty=len(words(sm)-u)/max(1,len(words(sm)))
    shared=len(a&b)/max(1,len(u))
    coverage=len(words(sm)&words(case.query))/max(1,len(words(case.query)))
    uncertain=int(any(artifacts[p].get('uncertainty','none')!='none' or artifacts[p]['summary'].lower()=='unknown'
                      for p in (*[m.left,m.right],node)))
    local=min(1.,0.7*novelty+0.3*uncertain)
    merge=min(1.,0.5*local+0.25*(1-shared)+0.25*(1-coverage))
    reach=sum(x in spec.nodes for x in nx.descendants(spec.graph,node))
    cost=max(1,len(verify_prompt(case,spec,node,artifacts,contexts))//4)+VERIFY_MAX_NEW_TOKENS
    return dict(local_risk=local,merge_risk=merge,structure=reach,est_tokens=cost)

def choose_checks(case,spec,arts,contexts,policy,credits,seed=SEED,already=None):
    already=set(already or [])
    candidates=[j for j in spec.joins if (spec.revision,j) not in already]
    credits=max(0,min(credits,len(candidates)))
    if not credits:return set()
    rng=random.Random(int(sha(seed,case.case_id,policy,spec.revision)[:12],16))
    ranking=[]
    for j in candidates:
        f=merge_features(case,spec,j,arts,contexts)
        if policy=='sel_random':score=rng.random()
        elif policy=='sel_local_risk':score=f['local_risk']
        elif policy=='sel_merge_risk':score=f['merge_risk']
        elif policy=='sel_structure':score=f['structure']
        elif policy=='sel_combined':score=f['merge_risk']*(1+f['structure'])/max(1,f['est_tokens'])
        elif policy in ('check_all','vf_dynamic_reconstruction'):score=1.
        else:raise ValueError('Unknown selection policy: '+policy)
        ranking.append((score,rng.random(),j))
    return {j for _,_,j in sorted(ranking,reverse=True)[:credits]}

def selection_component_rows(case,prep):
    """V13: every initial candidate join with each score component (no weights changed)."""
    arts={**prep.rule_source_arts,**prep.rule_joins};rows=[]
    for j in prep.spec.joins:
        f=merge_features(case,prep.spec,j,arts,prep.source_contexts)
        rows.append({'case_id':case.case_id,'node':j,'n_joins':len(prep.spec.joins),**f,
                     'combined_score':f['merge_risk']*(1+f['structure'])/max(1,f['est_tokens']),
                     'risk_per_cost':f['merge_risk']/max(1,f['est_tokens']),'plan_origin':prep.spec.origin})
    return rows

def selection_component_report(comp,verdicts,label):
    """Offline counterfactual: which join each scoring rule would pick, and whether the no-replan
    exhaustive check flagged that join. No model calls; ties break by node order."""
    if comp.empty:return pd.DataFrame()
    comp=comp.merge(verdicts,on=['case_id','node'],how='left')
    comp['flagged']=comp.verdict.isin(['incompatible','unknown']).astype(float)
    comp.loc[comp.verdict.isna(),'flagged']=np.nan
    rules={'structure':'structure','merge_risk':'merge_risk','local_risk':'local_risk',
           'combined':'combined_score','risk_per_cost':'risk_per_cost','cheapest':'neg_cost'}
    comp['neg_cost']=-comp.est_tokens
    picks={}
    for name,col in rules.items():
        picks[name]=comp.sort_values(['case_id',col,'node'],ascending=[True,False,True]).groupby('case_id').head(1)
    rows=[]
    base=comp.groupby('case_id').flagged.max()
    for name,p in picks.items():
        p=p.set_index('case_id')
        rows.append({'set':label,'rule':name,'questions':len(p),
                     'picked_flagged_join_rate':float(p.flagged.mean()) if p.flagged.notna().any() else np.nan,
                     'questions_with_any_flag':float(base.mean()) if base.notna().any() else np.nan,
                     'same_pick_as_structure':float((p.node==picks['structure'].set_index('case_id').node).mean()),
                     'picks_J0_rate':float((p.node=='J0').mean())})
    return pd.DataFrame(rows)

def is_abstention(answer):

    return norm(answer) in {'unknown','i do not know','i don\'t know',
                            'cannot determine','insufficient information','not enough information'}



ANSWER_RULES=('Answer the QUESTION using only the evidence above. If it is a yes/no question, answer '
              'exactly "yes" or "no". Otherwise answer with the shortest name or phrase (at most six '
              'words), with no explanation. Answer "unknown" only if the evidence contains nothing relevant.')

def answer_final(llm,case,spec,arts,unresolved=None,with_warnings=False):
    """Same DAG artifact, two answer protocols. Primary deliberately omits warning channel.

    Warning-aware answer is a SECONDARY diagnostic, never pooled into primary EM/cost.
    A repaired but non-reverified join is still NOT certified compatible; we just isolate
    the behavioral impact of displaying that warning from the impact of artifact repair.
    """
    root=arts[spec.root]
    unresolved=list(unresolved or [])
    warning=('UNRESOLVED VERIFICATION WARNINGS: '+json.dumps(unresolved,ensure_ascii=False)+'\n'
             'These issues have NOT been verified as repaired. Do NOT silently assume those merges '
             'are compatible; answer only if supported independently of them, otherwise answer unknown.\n') if (with_warnings and unresolved) else ''
    prompt=(f'QUESTION: {case.query}\nFINAL DAG EVIDENCE: '+json.dumps(root,ensure_ascii=False)+'\n'+warning+
            ANSWER_RULES)
    r=llm.ask('answer',SYSTEM,prompt,ANSWER_MAX_NEW_TOKENS)
    obj=parse_reply(r,FinalAnswer)
    return obj.answer.strip() if obj else 'unknown',r

def answer_full(llm,case):
    prompt=f'QUESTION: {case.query}\n'+ '\n\n'.join(doc_context(d,case.query) for d in case.docs)
    r=llm.ask('full_context',SYSTEM,prompt+'\n'+ANSWER_RULES,ANSWER_MAX_NEW_TOKENS)
    obj=parse_reply(r,FinalAnswer)
    return obj.answer.strip() if obj else 'unknown',r


@dataclass
class Prepared:
    case: Case
    spec: PlanState
    planner_replies: list
    fallback_used: bool
    source_arts: dict
    source_replies: dict
    source_contexts: dict
    source_valid: dict
    rule_source_arts: dict
    source_retry_replies: dict
    source_rule_flags: list
    initial_joins: dict
    initial_join_replies: dict
    initial_fingerprints: dict
    rule_joins: dict
    rule_join_replies: dict
    rule_fingerprints: dict
    planner_errors: list = field(default_factory=list)

def prepare_case(llm,case,force_fixed=False):
    if force_fixed:
        spec=validate_plan(fallback_plan(len(case.docs)),len(case.docs),'fixed_dag_ablation',0)
        plan_replies=[];fallback=False;plan_errors=[]
    else:spec,plan_replies,fallback,plan_errors=make_plan(llm,case)
    source_arts,source_replies,contexts,validity=build_sources(llm,case)
    rule_arts,retry_replies,flags=retry_bad_sources(llm,case,source_arts,contexts,validity,source_replies)
    arts={k:dict(v) for k,v in source_arts.items()}; joins={};join_replies={};fps={}
    for j in spec.joins:
        fp=artifact_fingerprint(spec,j,arts)
        art,r,ok=run_join(llm,case,spec,j,arts)
        arts[j]=art;joins[j]=art;join_replies[j]=r;fps[j]=fp



    if rule_arts==source_arts:
        rule_joins,rule_replies,rule_fps=joins,join_replies,fps
    else:
        rule_in={k:dict(v) for k,v in rule_arts.items()}
        rule_joins={};rule_replies={};rule_fps={}
        for j in spec.joins:
            fp=artifact_fingerprint(spec,j,rule_in)
            art,r,ok=run_join(llm,case,spec,j,rule_in)
            rule_in[j]=art;rule_joins[j]=art;rule_replies[j]=r;rule_fps[j]=fp
    return Prepared(case,spec,plan_replies,fallback,source_arts,source_replies,contexts,
                    validity,rule_arts,retry_replies,flags,joins,join_replies,fps,
                    rule_joins,rule_replies,rule_fps,planner_errors=plan_errors)

def make_preview(llm,prep,spec,leaf_arts):
    """Replanning selection preview; all generation calls counted by caller."""
    arts={k:dict(v) for k,v in leaf_arts.items()};rs=[]
    for j in spec.joins:
        art,r,_=run_join(llm,prep.case,spec,j,arts)
        arts[j]=art;rs.append(r)
    return arts,rs


CITATION_REQUIREMENT=re.compile(r"(does|do|did) not (reference|cite|refer to|mention)\b.{0,80}\b(article|report|story|piece)|no (direct )?(reference|citation)s? (to|between)|without (referencing|citing)",re.I)

def flag_trigger(verdict,nocompat=False):
    """V13.1: which checklist item(s) made a check non-compatible ('' when compatible)."""
    if verdict.status=='compatible':return ''
    parts=[n for n,bad in (('grounding',verdict.grounding=='unsupported'),('coverage',verdict.coverage=='missing'),
                           ('compatibility',(not nocompat) and verdict.compatibility=='incompatible')) if bad]
    if parts:return '+'.join(parts)
    if 'unclear' in (verdict.grounding,verdict.coverage) or ((not nocompat) and verdict.compatibility=='unclear'):
        return 'unclear_only'
    return 'model_status_only:'+verdict.issue_type

def replan_gate_decision(verdict,allow_replan,replans_left):
    """V13: a verifier request is NOT sufficient to replan.

    V12.1: an 'unknown' verdict claiming that a December article could not be compared with a
    November one because it did not reference it triggered a replan that turned 'no' into
    'unknown' (mhr_00220). Requests that are blocked fall through to a source-aware merge repair.
    """
    if not allow_replan:return 'blocked_noreplan_arm'
    if replans_left<=0:return 'blocked_budget'
    if verdict.issue_type!='plan_defect':return 'blocked_not_plan_defect'
    if verdict.status!='incompatible' and not ALLOW_REPLAN_ON_UNKNOWN:return 'blocked_status_'+verdict.status
    if CITATION_REQUIREMENT.search(verdict.reason or ''):return 'blocked_citation_requirement'
    return 'allowed'

def run_arm(llm,prep,policy,fraction=None,seed=SEED,force_replan_smoke=False,
            force_repair_smoke=False,force_unknown_smoke=False,force_source_retry_smoke=False):
    case=prep.case;spec=prep.spec



    confirmed_only=policy.endswith('_confirmed')
    _p0=policy[:-len('_confirmed')] if confirmed_only else policy
    nocompat=_p0.endswith('_nocompat')
    _pol=_p0[:-len('_nocompat')] if nocompat else _p0
    allow_replan=not _pol.endswith('_noreplan')
    base_policy=_pol if allow_replan else _pol[:-len('_noreplan')]
    assert not (confirmed_only and allow_replan),'confirmed-only arms are defined for no-replan arms only'
    is_vf=policy=='vf_dynamic_reconstruction'
    is_select=policy.startswith('sel_')
    leaves={k:dict(v) for k,v in (prep.source_arts if policy=='no_verify' else prep.rule_source_arts).items()}
    calls=list(prep.planner_replies)
    for n in spec.leaves:
        calls+=prep.source_replies[n]
        if policy!='no_verify':calls+=prep.source_retry_replies[n]
    repair_count=len(prep.source_rule_flags) if policy!='no_verify' else 0
    vf_local_calls=0;unknown_count=0;merge_unknown_count=0;replan_count=0
    invalidations=0;replan_attempts=0;source_retry_calls=0;source_retry_success=0
    unknown_repair_attempts=0;recovery_restarts=0;confirmed_only_skips=0
    trace=[];verifier_calls=0;checked=set();corrected_nodes=set()
    source_retries_done=set()
    unresolved={}
    max_credits=(len(spec.joins) if (is_select and fraction is not None and fraction>=1)
                 else int(math.floor(len(spec.joins)*fraction+1e-8)) if is_select else
                 len(spec.joins) if base_policy in ('check_all','vf_dynamic_reconstruction') else 0)
    assert max_credits>=0 and max_credits<=len(spec.joins)
    if is_vf:
        for n in spec.leaves:
            for attempt in range(MAX_VF_RETRIES+1):
                v,r=local_vf(llm,case,spec,n,leaves[n],prep.source_contexts)
                calls.append(r);vf_local_calls+=1;unknown_count+=int(v.status=='unknown')
                if v.status=='pass' and leaves[n].get('parse_ok'):break
                if attempt==MAX_VF_RETRIES:break
                idx=int(n[1:]);rr=llm.ask('extract_retry',SYSTEM,
                    fact_prompt(case,case.docs[idx],'Verifier says '+v.reason),EXTRACT_MAX_NEW_TOKENS)
                calls.append(rr);repair_count+=1
                f=parse_reply(rr,SourceFact)
                if source_valid(f,prep.source_contexts[idx]):leaves[n]=fact_to_artifact(f,idx,case.docs[idx])
    start_fps=prep.initial_fingerprints if policy=='no_verify' else prep.rule_fingerprints
    start_joins=prep.initial_joins if policy=='no_verify' else prep.rule_joins
    start_join_replies=prep.initial_join_replies if policy=='no_verify' else prep.rule_join_replies
    join_memo={j:(start_fps[j],start_joins[j],start_join_replies[j]) for j in spec.joins}
    forced=force_replan_smoke;forced_repair=force_repair_smoke
    forced_unknown=force_unknown_smoke;forced_source_retry=force_source_retry_smoke
    replans_left=MAX_REPLANS
    original_leaves=(prep.source_arts if policy=='no_verify' else prep.rule_source_arts)
    leaves_dirty=any(leaves[n]!=original_leaves[n] for n in spec.leaves)
    pass_index=-1


    while True:
        pass_index+=1
        pass_trace_start=len(trace)
        preview,preview_replies=(make_preview(llm,prep,spec,leaves)
                                  if (spec.revision or leaves_dirty) else ({**leaves,**start_joins},[]))
        calls+=preview_replies
        policy_for_ranking=('sel_combined' if (base_policy=='check_all' or (is_select and fraction>=1.0))
                            else base_policy)
        chosen=(choose_checks(case,spec,preview,prep.source_contexts,policy_for_ranking,
                              max_credits-len(checked),seed,checked)
                if (is_select or base_policy in ('check_all','vf_dynamic_reconstruction')) else set())
        arts={k:dict(v) for k,v in leaves.items()}
        changed_plan=None;restart_execution=False
        for j in spec.joins:
            fp=artifact_fingerprint(spec,j,arts)
            memo=join_memo.get(j)
            reused=bool(memo and memo[0]==fp)
            if reused:art=dict(memo[1]);r=memo[2]
            else:
                art,r,_=run_join(llm,case,spec,j,arts)
                join_memo[j]=(fp,art,r)
                if spec.revision or leaves_dirty:invalidations+=1
            calls.append(r);arts[j]=art
            good=bool(art['parse_ok'] and art['summary'].strip() and
                      art['summary'].strip().lower()!='unknown')
            deterministic_bad=not good
            if deterministic_bad and policy!='no_verify':
                revised,rr,valid=run_join(llm,case,spec,j,arts,'merge_repair',
                    'The previous output violated the output/evidence contract; correct without inventing evidence.',
                    prep.source_contexts)
                calls.append(rr);repair_count+=1
                if valid:
                    arts[j]=revised;join_memo[j]=(fp,revised,rr)
            verdict=None;requested_action='';applied_action='';was_checked=False;replan_gate=''
            join_unresolved=False;requested_targets=[];retries_targeted=[]
            cost_proxy=merge_features(case,spec,j,arts,prep.source_contexts)['est_tokens']
            key=(spec.revision,j)
            if j in chosen and key not in checked:
                inject=('\nSMOKE_TRIGGER_REPLAN' if forced else
                        '\nSMOKE_TRIGGER_REPAIR' if forced_repair else
                        '\nSMOKE_TRIGGER_SOURCE_RETRY' if forced_source_retry else
                        '\nSMOKE_TRIGGER_UNKNOWN' if forced_unknown else '')
                verdict,vr=verifier(llm,case,spec,j,arts,prep.source_contexts,
                        role='vf_verify' if is_vf else ('verify_nocompat' if nocompat else 'verify'),inject=inject)
                forced=False;forced_repair=False;forced_unknown=False;forced_source_retry=False
                calls.append(vr);verifier_calls+=1;checked.add(key);was_checked=True
                unknown_count+=int(verdict.status=='unknown')
                merge_unknown_count+=int(verdict.status=='unknown')
                requested_action=verdict.recommended_action
                if verdict.status=='compatible':
                    applied_action='accepted'
                    unresolved.pop(key,None)
                else:
                    join_unresolved=True

                    unresolved[key]={'join':j,'revision':spec.revision,'status':verdict.status,
                                     'issue':verdict.issue_type,'reason':verdict.reason[:200]}
                    replan_gate=(replan_gate_decision(verdict,allow_replan,replans_left)
                                 if requested_action=='replan' else '')
                    if replan_gate=='allowed':
                        replan_attempts+=1
                        nxt,replies,applied,msg=attempt_replan(llm,case,spec,verdict.reason)
                        calls+=replies
                        if applied:
                            changed_plan=nxt;replan_count+=1;replans_left-=1
                            applied_action='replan'
                        else:applied_action=msg
                    if changed_plan is None and confirmed_only and verdict.status!='incompatible':



                        applied_action='no_action_not_incompatible';confirmed_only_skips+=1
                    elif changed_plan is None and requested_action=='retry_source':
                        permitted=set(sources(spec,j))
                        requested_targets=[x for x in verdict.affected_source_ids if x in permitted]


                        if not requested_targets:requested_targets=sorted(permitted)
                        changed=False
                        for idx in requested_targets:
                            if (idx,MAX_SOURCE_RETRIES_PER_DOC) in source_retries_done:continue
                            retry_key=(idx,MAX_SOURCE_RETRIES_PER_DOC)
                            source_retries_done.add(retry_key)
                            rr=llm.ask('extract_retry',SYSTEM,fact_prompt(case,case.docs[idx],
                                'Verifier requested source retry for '+j+': '+verdict.reason),EXTRACT_MAX_NEW_TOKENS)
                            calls.append(rr);repair_count+=1;source_retry_calls+=1
                            retries_targeted.append(idx)
                            f=parse_reply(rr,SourceFact)
                            if source_valid(f,prep.source_contexts[idx]):
                                updated=fact_to_artifact(f,idx,case.docs[idx])
                                if updated!=leaves[f'S{idx}']:
                                    leaves[f'S{idx}']=updated;changed=True;source_retry_success+=1
                        if changed:
                            restart_execution=True;leaves_dirty=True;recovery_restarts+=1
                            applied_action='retry_source_recomputed'
                        else:applied_action='retry_source_no_valid_change'
                    elif changed_plan is None:


                        action=('repair_merge' if (verdict.status=='unknown' or
                                  requested_action in ('repair_merge','replan')) else 'abstain')
                        if action=='repair_merge':
                            if verdict.status=='unknown':unknown_repair_attempts+=1
                            for _ in range(MAX_REPAIRS_PER_JOIN):
                                repaired,rr,valid=run_join(llm,case,spec,j,arts,
                                    'vf_merge_repair' if is_vf else 'merge_repair',
                                    'Verifier flagged UNRESOLVED: '+verdict.reason[:300]+
                                    '; use the source documents to restore missing or mis-scoped evidence; '
                                    'declare remaining uncertainty explicitly.',prep.source_contexts)
                                calls.append(rr);repair_count+=1
                                if valid:
                                    old=arts[j];arts[j]=repaired;join_memo[j]=(fp,repaired,rr)
                                    if repaired!=old:corrected_nodes.add(j)
                                    applied_action='repair_merge_unverified'
                                    break
                                applied_action='repair_failed_unresolved'
                        else:applied_action='abstain_unresolved'
            trace.append({'case_id':case.case_id,'policy':policy,'fraction':fraction,'seed':seed,
                          'revision':spec.revision,'pass_index':pass_index,'node':j,'parents':';'.join(parents(spec,j)),
                          'source_ids':';'.join(map(str,sources(spec,j))),'selected':int(was_checked),
                          'deterministic_violation':int(deterministic_bad),'memo_reused':int(reused),
                          'verdict':verdict.status if verdict else '',
                          'issue_type':verdict.issue_type if verdict else '',
                          'requested_action':requested_action,'applied_action':applied_action,
                          'requested_source_ids':';'.join(map(str,requested_targets)),
                          'actually_retried_source_ids':';'.join(map(str,retries_targeted)),
                          'verifier_estimated_tokens':cost_proxy,
                          'unresolved_after_action':int(key in unresolved),
                          'reason':verdict.reason if verdict else '',
                          'raw_verifier_reply':vr.text if verdict else '',
                          'evidence_audit':json.dumps(getattr(vr,'evidence_audit',{}),ensure_ascii=False) if verdict else '',
                          'parent_artifacts':json.dumps({p:arts[p] for p in parents(spec,j)},ensure_ascii=False),
                          'merge_artifact':json.dumps(arts[j],ensure_ascii=False),
                          'plan_criterion':spec.nodes[j].vf_criterion,
                          'replanned':int(changed_plan is not None),'replan_gate':replan_gate,
                          'grounding':verdict.grounding if verdict else '',
                          'coverage':verdict.coverage if verdict else '',
                          'compatibility':('not_checked' if nocompat else verdict.compatibility) if verdict else '',
                          'flag_trigger':flag_trigger(verdict,nocompat) if verdict else ''})
            if changed_plan is not None or restart_execution:break
        pass_outcome=('replan_restart' if changed_plan is not None else
                      'source_retry_restart' if restart_execution else 'completed')
        for t in trace[pass_trace_start:]:
            t['pass_outcome']=pass_outcome
            t['effective_final_pass']=int(pass_outcome=='completed')
        if changed_plan is not None:
            spec=changed_plan;leaves_dirty=True

            unresolved={}
            continue
        if restart_execution:continue
        break
    unresolved_current=list(unresolved.values())



    answer,ar=answer_final(llm,case,spec,arts,unresolved_current,with_warnings=False)
    calls.append(ar)
    warning_answer,warning_reply=answer_final(llm,case,spec,arts,unresolved_current,with_warnings=True)
    warning_additional=int(bool(unresolved_current))
    out={'case_id':case.case_id,'policy':policy,'fraction':fraction,'selection_seed':seed,
         'question_type':case.question_type,'n_documents':len(case.docs),'initial_merges':len(prep.spec.joins),
         'final_merges':len(spec.joins),'initial_plan_origin':prep.spec.origin,
         'plan_fallback':int(prep.fallback_used),'planner_error_codes':';'.join(prep.planner_errors),
         'prediction':answer,'gold_answer':case.gold_answer,
         'exact_match':exact_match(answer,case.gold_answer),'f1':answer_f1(answer,case.gold_answer),
         'lenient_match':lenient_match(answer,case.gold_answer),
         'leaf_unknown_facts':sum(str(leaves[n].get('summary','')).strip().lower() in ('','unknown') for n in spec.leaves),
         'prediction_with_warnings':warning_answer,
         'exact_match_with_warnings':exact_match(warning_answer,case.gold_answer),
         'f1_with_warnings':answer_f1(warning_answer,case.gold_answer),
         'abstained_primary':int(is_abstention(answer)),
         'abstained_with_warnings':int(is_abstention(warning_answer)),
         'warning_eval_additional_tokens':warning_reply.tokens if warning_additional else 0,
         'warning_eval_additional_latency_s':warning_reply.latency_s if warning_additional else 0.,
         'warning_eval_extra_calls':warning_additional,
         'total_tokens':sum(r.tokens for r in calls),'model_calls':len(calls),
         'logical_latency_s':sum(r.latency_s for r in calls),
         'merge_verifier_calls':verifier_calls,'source_vf_calls':vf_local_calls,
         'verification_unknown':unknown_count,'merge_unknown_verdicts':merge_unknown_count,
         'unknown_repair_attempts':unknown_repair_attempts,
         'recovery_skipped_not_incompatible':confirmed_only_skips,
         'unresolved_final_merges':len(unresolved_current),
         'unresolved_final_unknowns':sum(x['status']=='unknown' for x in unresolved_current),
         'source_retry_calls':source_retry_calls,'source_retry_success':source_retry_success,
         'source_retry_restarts':recovery_restarts,
         'repair_calls':repair_count,'replan_attempts':replan_attempts,'replans_applied':replan_count,
         'invalidated_recomputations':invalidations,'nodes_changed':len(corrected_nodes),
         'selected_join_count':len(checked),'allowed_join_checks':max_credits,
         'postrule_source_changed':int(prep.source_arts != prep.rule_source_arts),
         'actual_join_check_fraction':verifier_calls/max(1,len(prep.spec.joins)),
         'scope':'Qwen self-verification; oracle evidence; dynamic binary evidence aggregation DAG',
         'verimap_is_official':False}
    return out,trace,spec


def run_v12_unit_tests():

    for role,budget in ROLE_MAX_NEW_TOKENS.items():
        need=schema_token_ceiling(SCHEMAS[role])
        assert need<=budget,f'{role}: schema may need ~{need} tokens but budget is {budget}'

    ctx='TITLE: t\nDOCUMENT:\nThe firm said \u201cgrowth was strong\u201d \u2014 in  2023.'
    good=SourceFact(fact='The firm reported strong growth',quote='said "growth was strong" - in 2023',
                    entity='firm',time_scope='2023',unit='unknown',limitations='')
    para=good.model_copy(update={'quote':'growth was very strong'})
    unk=good.model_copy(update={'fact':'unknown','quote':''})
    assert source_valid(good,ctx) and not source_valid(para,ctx) and not source_valid(unk,ctx)
    assert 'selected as supporting evidence' in source_failure(unk,ctx)
    assert 'not found verbatim' in source_failure(para,ctx)
    assert 'not valid JSON' in source_failure(None,ctx)

    art=fact_to_artifact(good,0,{'source':'Fortune','date':'2023-11-02T10:00:00'})
    assert art['publisher']=='Fortune' and art['published']=='2023-11-02'
    assert 'PUBLISHER: Fortune' in doc_context({'source':'Fortune','title':'x','date':'2023-11-02','body':'b'},'q')

    assert exact_match("No, the 'Fortune' article says otherwise",'no')==1
    assert exact_match('Yes','yes')==1 and exact_match('unknown','no')==0
    assert exact_match('Nobody','no')==0
    assert lenient_match('Sam Bankman-Fried did it','Sam Bankman-Fried')==1
    assert lenient_match('Samsung','Sam')==0

    class FixMock(MockLLM):
        def ask(self,role,system,user,max_new_tokens=200):
            if role=='verify':
                txt=json.dumps({'grounding':'supported','coverage':'complete','compatibility':'compatible',
                                'status':'compatible','issue_type':'none','reason':'ok',
                                'recommended_action':'replan','affected_source_ids':[]})
                d=json.loads(txt);d['claim_evidence']=mock_claim_evidence(user)
                return Reply(json.dumps(d),10,10,0.)
            return super().ask(role,system,user,max_new_tokens)
    c=smoke_cases()[0];m=FixMock();p=prepare_case(m,c)
    v,_=verifier(m,c,p.spec,'J0',{**p.rule_source_arts,**p.rule_joins},p.source_contexts)
    assert v.status=='compatible' and v.recommended_action=='accept'

    arts={**p.rule_source_arts,**p.rule_joins}
    assert 'SOURCE DOCUMENTS FOR REPAIR' in join_prompt(c,p.spec,'J0',arts,'',p.source_contexts)
    assert 'SOURCE DOCUMENTS FOR REPAIR' not in join_prompt(c,p.spec,'J0',arts)
    print('V12 UNIT PASS: token budgets, quote matching, publisher metadata, answer canonicalisation, verdict consistency, source-aware repair')

def run_unit_tests():
    c=smoke_cases()[0]
    spec=validate_plan(fallback_plan(3),3)
    assert nx.is_directed_acyclic_graph(spec.graph) and len(spec.joins)==2
    illegal=DAGPlan(merges=[PlanNode(node_id='J0',left='J1',right='S0',purpose='x',vf_criterion='y'),
                             PlanNode(node_id='J1',left='J0',right='S1',purpose='x',vf_criterion='y')],root='J1')
    try:validate_plan(illegal,3);raise AssertionError('cycle accepted')
    except ValueError:pass
    v=Verdict(claim_evidence=[],grounding='unclear',coverage='unclear',compatibility='unclear',status='unknown',issue_type='unknown',reason='unresolved',recommended_action='abstain')
    assert v.status!='compatible'

    toy=pd.DataFrame([{'predictions_differ':1,'all_fixes_wrong_rule_answer':0,
                       'all_harms_correct_rule_answer':int(i<4),
                       'rules_exact_match':int(i<4),'all_exact_match':0} for i in range(20)])
    ht=summarize_development_headroom(toy,0)
    assert ht['answers_differ']==20 and ht['incorrect_to_correct']==0 and ht['correct_to_incorrect']==4
    assert ht['low_headroom_flag'] and ht['low_headroom_fix_threshold']==3
    toy.loc[4:7,'all_fixes_wrong_rule_answer']=1
    toy.loc[4:7,'all_exact_match']=1
    assert not summarize_development_headroom(toy,0)['low_headroom_flag']

    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as td:
        for initial in (b'', b'{"old":1}', b'{"half":'):
            journal = Path(td)/('case_'+str(len(initial))+'.jsonl')
            journal.write_bytes(initial)
            append_jsonl_records(journal,[{'new':2}],durable=True)
            rows=journal.read_bytes().splitlines()
            assert rows[-1]==b'{"new": 2}', rows
            assert json.loads(rows[-1])=={'new':2}
            if initial:
                assert rows[0]==initial
    assert v.affected_source_ids==[]
    assert len(verify_prompt(c,spec,'J0', {**{f'S{i}':{'summary':'test','uncertainty':'none'} for i in range(3)},'J0':{'summary':'test','uncertainty':'none'}}, {i:doc_context(d,c.query) for i,d in enumerate(c.docs)}))>0
    if RUN_MODE!='smoke':return
    model=MockLLM()
    prep=prepare_case(model,c)
    baseline,_,_=run_arm(model,prep,'rules_only')
    zero,_,_=run_arm(model,prep,'sel_combined',0.0)
    allc,_,_=run_arm(model,prep,'check_all')
    full,_,_=run_arm(model,prep,'sel_combined',1.0)
    assert baseline['prediction']==zero['prediction'] and baseline['total_tokens']==zero['total_tokens']
    assert allc['prediction']==full['prediction'] and allc['total_tokens']==full['total_tokens']

    before_fp=prep.initial_fingerprints['J0']
    rr,tr,updated=run_arm(model,prep,'check_all',force_replan_smoke=True)
    assert rr['replans_applied']==1,rr
    assert updated.plan.model_dump()!=prep.spec.plan.model_dump()
    assert rr['invalidated_recomputations']>0,rr
    assert updated.nodes['J0'].right != prep.spec.nodes['J0'].right
    assert artifact_fingerprint(updated,'J0',prep.source_arts)!=before_fp
    repaired,t2,_=run_arm(model,prep,'check_all',force_repair_smoke=True)
    assert repaired['nodes_changed']>0,repaired
    assert any(row['node']=='J1' and row['memo_reused']==0 for row in t2),t2

    unk,tunk,_=run_arm(model,prep,'check_all',force_unknown_smoke=True)
    assert unk['merge_unknown_verdicts']>0 and unk['unknown_repair_attempts']>0,unk
    assert unk['unresolved_final_unknowns']>0,unk
    assert any(t['applied_action']=='repair_merge_unverified' and t['unresolved_after_action'] for t in tunk),tunk

    src,ts,_=run_arm(model,prep,'check_all',force_source_retry_smoke=True)
    assert src['source_retry_calls']>0 and src['source_retry_success']>0,src
    assert src['source_retry_restarts']>0 and src['invalidated_recomputations']>0,src
    assert any(t['requested_action']=='retry_source' and t['applied_action']=='retry_source_recomputed' for t in ts),ts

    arts={**prep.source_arts,**prep.initial_joins}
    f=merge_features(c,prep.spec,'J0',arts,prep.source_contexts)
    assert f['est_tokens']>=len(verify_prompt(c,prep.spec,'J0',arts,prep.source_contexts))//4
    assert f['est_tokens']>VERIFY_MAX_NEW_TOKENS
    assert all(row['selected_join_count']<=row['allowed_join_checks'] for row in (zero,full,unk,src))


    class WarningSensitiveMock(MockLLM):
        def ask(self,role,system,user,max_new_tokens=200):
            if role=='answer':
                ans='unknown' if 'UNRESOLVED VERIFICATION WARNINGS:' in user else 'Orion'
                val=json.dumps({'answer':ans})
                return Reply(val,(len(system)+len(user))//4,len(val)//4,.001)
            return super().ask(role,system,user,max_new_tokens)
    warning_llm=WarningSensitiveMock()
    p_warn=prepare_case(warning_llm,c)
    ctrl,_,_=run_arm(warning_llm,p_warn,'rules_only')
    w,_,_=run_arm(warning_llm,p_warn,'check_all',force_unknown_smoke=True)
    assert ctrl['exact_match']==w['exact_match']==1,(ctrl,w)
    assert w['exact_match_with_warnings']==0 and w['abstained_with_warnings']==1,w
    assert w['warning_eval_additional_tokens']>0,w
    assert w['total_tokens']>0



    class BadQuoteMock(MockLLM):
        def ask(self,role,system,user,max_new_tokens=200):
            r=super().ask(role,system,user,max_new_tokens)
            if role=='extract' and 'Orion history' in user:
                obj=json.loads(r.text);obj['quote']='UNSUPPORTED FIRST EXTRACTION'
                val=json.dumps(obj)
                return Reply(val,r.input_tokens,len(val)//4,r.latency_s)
            return r
    bad_llm=BadQuoteMock()
    p_bad=prepare_case(bad_llm,c)
    assert p_bad.source_arts!=p_bad.rule_source_arts
    assert p_bad.initial_fingerprints['J0']!=p_bad.rule_fingerprints['J0']
    baseline_bad,t_bad,_=run_arm(bad_llm,p_bad,'rules_only')
    assert baseline_bad['postrule_source_changed']==1
    assert all(t['memo_reused']==1 for t in t_bad if t['pass_index']==0),t_bad
    assert len({(t['pass_index'],t['revision'],t['node']) for t in ts})==len(ts)
    assert len(set(t['pass_outcome'] for t in ts))>=2
    print('SMOKE PASS: DAG, budget, replan, source retry, warning-isolation, post-rule ranking, trace passes')

ROLE_MAX_NEW_TOKENS.update({k:PLAN_MAX_NEW_TOKENS for k in SCHEMAS if k.startswith(('plan_k','replan_k'))})
ROLE_MAX_NEW_TOKENS.update({'plan':PLAN_MAX_NEW_TOKENS,'replan':PLAN_MAX_NEW_TOKENS,
    'extract':EXTRACT_MAX_NEW_TOKENS,'extract_retry':EXTRACT_MAX_NEW_TOKENS,
    'merge':MERGE_MAX_NEW_TOKENS,'merge_repair':MERGE_MAX_NEW_TOKENS,'vf_merge_repair':MERGE_MAX_NEW_TOKENS,
    'verify':VERIFY_MAX_NEW_TOKENS,'vf_verify':VERIFY_MAX_NEW_TOKENS,'verify_nocompat':VERIFY_MAX_NEW_TOKENS,'vf_source':150,
    'answer':ANSWER_MAX_NEW_TOKENS,'full_context':ANSWER_MAX_NEW_TOKENS})
def run_v13_unit_tests():
    c=smoke_cases()[0];k=len(c.docs)

    one={'merges':[{'node_id':'J0','left':'S0','right':'S2','purpose':'p','vf_criterion':'c'}],'root':'J0'}
    two={'merges':[one['merges'][0],{'node_id':'J1','left':'J0','right':'S1','purpose':'p','vf_criterion':'c'}],'root':'J1'}
    bad=json.loads(json.dumps(two));bad['merges'][0]['right']='S3'
    S3=SCHEMAS['plan_k3']
    for obj,ok in ((one,False),(two,True),(bad,False)):
        try:S3.model_validate(obj);valid=True
        except ValidationError:valid=False
        assert valid==ok,(obj,ok)
    assert plan_error_code('Cycle in plan')=='cycle' and plan_error_code('Plan is not a validated schema object')=='parse_failure'
    class BadPlanMock(MockLLM):
        def ask(self,role,system,user,max_new_tokens=200):
            if role.startswith('plan'):return Reply('not json',5,5,0.)
            return super().ask(role,system,user,max_new_tokens)
    p=prepare_case(BadPlanMock(),c)
    assert p.fallback_used and p.planner_errors==['parse_failure','parse_failure'],p.planner_errors
    def verdict_mock(obj):
        class VM(MockLLM):
            def ask(self,role,system,user,max_new_tokens=200):
                if role=='verify':return Reply(json.dumps({**obj,'claim_evidence':mock_claim_evidence(user)}),10,10,0.)
                return super().ask(role,system,user,max_new_tokens)
        return VM()
    base=dict(grounding='supported',coverage='complete',compatibility='compatible',status='compatible',
              issue_type='none',reason='ok',recommended_action='accept',affected_source_ids=[])

    m=verdict_mock({**base,'grounding':'unsupported'});pr=prepare_case(m,c)
    v,_=verifier(m,c,pr.spec,'J0',{**pr.rule_source_arts,**pr.rule_joins},pr.source_contexts)
    assert v.status=='incompatible' and v.issue_type=='unsupported_claim' and v.recommended_action=='repair_merge',v

    m=verdict_mock({**base,'status':'incompatible','issue_type':'contradiction','recommended_action':'repair_merge'})
    v,_=verifier(m,c,pr.spec,'J0',{**pr.rule_source_arts,**pr.rule_joins},pr.source_contexts)
    assert v.status=='incompatible',v
    def arm(obj,policy):
        m=verdict_mock(obj);pp=prepare_case(m,c);row,tr,_=run_arm(m,pp,policy)
        return row,{t['replan_gate'] for t in tr if t['selected']}
    rules,_=arm(base,'rules_only')

    unk={**base,'compatibility':'unclear','status':'unknown','issue_type':'plan_defect',
         'reason':'cannot compare the two reports','recommended_action':'replan'}
    row,g=arm(unk,'check_all')
    assert row['replans_applied']==0 and 'blocked_status_unknown' in g and row['repair_calls']>rules['repair_calls'],(row,g)

    cite={**unk,'compatibility':'incompatible','status':'incompatible',
          'reason':'The December 7 article does not reference the November 21 article, so comparison is impossible'}
    row,g=arm(cite,'check_all');assert row['replans_applied']==0 and g=={'blocked_citation_requirement'},g

    real={**cite,'reason':'S0 and S2 must be compared directly but are only combined after an unrelated summary'}
    row,g=arm(real,'check_all');assert row['replans_applied']==1 and 'allowed' in g,(row,g)
    row,g=arm(real,'check_all_noreplan');assert row['replans_applied']==0 and g=={'blocked_noreplan_arm'},g
    pr_=verify_prompt(c,pr.spec,'J0',{**pr.rule_source_arts,**pr.rule_joins},pr.source_contexts)
    assert 'do NOT need to reference or cite each other' in pr_ and 'did NOT report' in pr_
    comp=pd.DataFrame(selection_component_rows(c,pr))
    assert {'merge_risk','structure','est_tokens','combined_score','risk_per_cost'}<=set(comp.columns)


    class MalformedSourceVFMock(MockLLM):
        def ask(self,role,system,user,max_new_tokens=200):
            if role=='vf_source':return Reply('{\"status\":',10,5,0.)
            return super().ask(role,system,user,max_new_tokens)
    broken_vf=MalformedSourceVFMock()
    vf_prep=prepare_case(broken_vf,c)
    vf_result,_=local_vf(broken_vf,c,vf_prep.spec,'S0',vf_prep.rule_source_arts['S0'],vf_prep.source_contexts)
    assert vf_result.status=='unknown' and vf_result.reason=='invalid_or_truncated_vf'
    print('V13 UNIT PASS: planner schema + codes, checklist escalation, replan gate (unknown/citation/noreplan), components')

def run_v131_unit_tests():
    c=smoke_cases()[0]

    good={'claim_evidence':[],'grounding':'supported','coverage':'complete','compatibility':'not_checked','status':'compatible',
          'issue_type':'none','reason':'ok','recommended_action':'accept','affected_source_ids':[]}
    VerdictNoCompat.model_validate(good)
    for bad in ({**good,'compatibility':'incompatible'},
                {**good,'issue_type':'composition_mismatch'},
                {**good,'issue_type':'plan_defect'},
                {**good,'recommended_action':'replan'}):
        try:VerdictNoCompat.model_validate(bad);raise AssertionError(bad)
        except ValidationError:pass
    pr=prepare_case(MockLLM(),c);arts={**pr.rule_source_arts,**pr.rule_joins}
    full=verify_prompt(c,pr.spec,'J0',arts,pr.source_contexts)
    ablt=verify_prompt(c,pr.spec,'J0',arts,pr.source_contexts,'nocompat')
    assert 'misleading for the consumer contract' in full and 'misleading for the consumer contract' not in ablt
    assert 'NOT assessed' in ablt and 'grounding: check EVERY claim' in ablt


    class ContradictoryNoCompat(MockLLM):
        def ask(self,role,system,user,max_new_tokens=200):
            if role=='verify_nocompat':
                inconsistent={**good,'status':'incompatible','issue_type':'unknown',
                              'recommended_action':'repair_merge',
                              'reason':'the two articles have incompatible timescopes'}
                return Reply(json.dumps({**inconsistent,'claim_evidence':mock_claim_evidence(user)}),10,10,0.)
            return super().ask(role,system,user,max_new_tokens)
    _pr=prepare_case(MockLLM(),c)
    _arts={**_pr.rule_source_arts,**_pr.rule_joins}
    _verdict,_=verifier(ContradictoryNoCompat(),c,_pr.spec,'J0',_arts,_pr.source_contexts,role='verify_nocompat')
    assert _verdict.status=='compatible' and flag_trigger(_verdict,True)=='',_verdict

    class TwoVerifiers(MockLLM):
        def ask(self,role,system,user,max_new_tokens=200):
            if role=='verify':
                return Reply(json.dumps({**good,'compatibility':'incompatible','status':'compatible',
                                               'claim_evidence':mock_claim_evidence(user)}),10,10,0.)
            if role=='verify_nocompat':return Reply(json.dumps({**good,'claim_evidence':mock_claim_evidence(user)}),10,10,0.)
            return super().ask(role,system,user,max_new_tokens)
    m=TwoVerifiers();pp=prepare_case(m,c)
    full_row,full_tr,_=run_arm(m,pp,'check_all_noreplan')
    nc_row,nc_tr,_=run_arm(m,pp,'check_all_noreplan_nocompat')
    assert {t['flag_trigger'] for t in full_tr if t['selected']}=={'compatibility'}
    assert {t['flag_trigger'] for t in nc_tr if t['selected']}=={''}
    assert {t['compatibility'] for t in nc_tr if t['selected']}=={'not_checked'}
    assert nc_row['replans_applied']==0 and full_row['repair_calls']>nc_row['repair_calls']

    assert ({t['node'] for t in full_tr if t['selected']}=={t['node'] for t in nc_tr if t['selected']})
    s1,_,_=run_arm(m,pp,'sel_combined_noreplan',PRIMARY_BUDGET);s2,_,_=run_arm(m,pp,'sel_combined_noreplan_nocompat',PRIMARY_BUDGET)
    assert s1['selected_join_count']==s2['selected_join_count']

    class BadNC(MockLLM):
        def ask(self,role,system,user,max_new_tokens=200):
            if role=='verify_nocompat':return Reply('{"grounding":',5,5,0.)
            return super().ask(role,system,user,max_new_tokens)
    v,_=verifier(BadNC(),c,pr.spec,'J0',arts,pr.source_contexts,role='verify_nocompat')
    assert v.status=='unknown'
    print('V13.1 UNIT PASS: compatibility-disabled schema/prompt, same-join pairing, flag attribution, malformed ablated output')

def run_v1314_unit_tests():
    """Incompatible-only recovery: unknown -> no repair/retry; incompatible -> identical recovery."""
    c=smoke_cases()[0]
    base={'grounding':'supported','coverage':'complete','compatibility':'compatible','status':'compatible',
          'issue_type':'none','reason':'ok','recommended_action':'accept','affected_source_ids':[]}
    def fixed(obj):
        class FV(MockLLM):
            def ask(self,role,system,user,max_new_tokens=200):
                if role in ('verify','verify_nocompat'):
                    o={**obj,'claim_evidence':mock_claim_evidence(user)}
                    if role=='verify_nocompat':
                        o['compatibility']='not_checked'
                        if o['issue_type'] in ('composition_mismatch','contradiction','plan_defect'):o['issue_type']='unknown'
                        if o['recommended_action']=='replan':o['recommended_action']='repair_merge'
                    return Reply(json.dumps(o),10,10,0.)
                return super().ask(role,system,user,max_new_tokens)
        return FV()
    def runs(obj,*policies,frac=None):
        m=fixed(obj);pp=prepare_case(m,c)
        return [run_arm(m,pp,p,frac) for p in policies]
    unknown={**base,'compatibility':'unclear','status':'unknown','issue_type':'unknown',
             'reason':'cannot decide','recommended_action':'repair_merge'}
    (r0,_,_),(rn,tn,_),(rc,tc,_)=runs(unknown,'rules_only','check_all_noreplan','check_all_noreplan_confirmed')
    assert rn['repair_calls']>r0['repair_calls'] and rc['repair_calls']==r0['repair_calls'],(r0,rn,rc)
    assert rc['recovery_skipped_not_incompatible']==rc['merge_verifier_calls']>0 and rn['recovery_skipped_not_incompatible']==0
    assert {t['applied_action'] for t in tc if t['selected']}=={'no_action_not_incompatible'}
    assert rc['unresolved_final_merges']>0 and rc['replans_applied']==0
    assert {t['node'] for t in tn if t['selected']}=={t['node'] for t in tc if t['selected']}

    unk_retry={**unknown,'recommended_action':'retry_source','affected_source_ids':[0]}
    (rn,_,_),(rc,_,_)=runs(unk_retry,'check_all_noreplan','check_all_noreplan_confirmed')
    assert rn['source_retry_calls']>0 and rc['source_retry_calls']==0,(rn,rc)

    class NoIDs(MockLLM):
        def ask(self,role,system,user,max_new_tokens=200):
            if role=='verify':
                ce=[{**x,'evidence_ids':[]} for x in mock_claim_evidence(user)]
                return Reply(json.dumps({**base,'claim_evidence':ce}),10,10,0.)
            return super().ask(role,system,user,max_new_tokens)
    m=NoIDs();pp=prepare_case(m,c)
    (rn,tn,_),(rc,tc,_)=[run_arm(m,pp,p) for p in ('check_all_noreplan','check_all_noreplan_confirmed')]
    assert {t['verdict'] for t in tc if t['selected']}=={'unknown'}
    assert rc['repair_calls']<rn['repair_calls'] and rc['recovery_skipped_not_incompatible']>0

    incompatible={**base,'grounding':'unsupported','status':'incompatible','issue_type':'unsupported_claim',
                  'reason':'claim not in source','recommended_action':'repair_merge'}
    (r0,_,_),(rn,tn,_),(rc,tc,_)=runs(incompatible,'rules_only','check_all_noreplan','check_all_noreplan_confirmed')
    assert rc['repair_calls']==rn['repair_calls']>r0['repair_calls'] and rc['recovery_skipped_not_incompatible']==0
    assert rc['prediction']==rn['prediction'] and rc['total_tokens']==rn['total_tokens']
    assert [t['applied_action'] for t in tc]==[t['applied_action'] for t in tn]

    (rn,_,_),(rc,_,_)=runs(base,'check_all_noreplan','check_all_noreplan_confirmed')
    assert rn['prediction']==rc['prediction'] and rn['total_tokens']==rc['total_tokens'] and rn['repair_calls']==rc['repair_calls']

    (rnc,tnc,_),=runs(incompatible,'check_all_noreplan_nocompat_confirmed')
    assert {t['compatibility'] for t in tnc if t['selected']}=={'not_checked'} and rnc['repair_calls']>r0['repair_calls']
    (s1,_,_),(s2,_,_)=runs(unknown,'sel_combined_noreplan','sel_combined_noreplan_confirmed',frac=PRIMARY_BUDGET)
    assert s1['selected_join_count']==s2['selected_join_count']==s2['recovery_skipped_not_incompatible']
    try:run_arm(MockLLM(),prepare_case(MockLLM(),c),'check_all_confirmed');raise AssertionError('replan arm accepted')
    except AssertionError as e:assert 'no-replan' in str(e),e
    print('V13.1.4 UNIT PASS: incompatible-only recovery (unknown/audit-unknown/retry skipped; incompatible and compatible identical; same joins; suffix parsing)')

run_v12_unit_tests()
run_v13_unit_tests()
run_v131_unit_tests()
run_v1314_unit_tests()
run_unit_tests()



import base64, zlib
from types import SimpleNamespace
FROZEN_FIXTURE_SHA256 = "fc13e69077c691851077f02d50bb5b1314edfdd9dbe5ab2df4e4538f79c2a902"
_FROZEN_FIXTURES_B64 = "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"

def frozen_merge_fixtures():
    payload=json.loads(zlib.decompress(base64.b64decode(_FROZEN_FIXTURES_B64)).decode('utf8'))
    digest=hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode('utf8')).hexdigest()
    assert digest==FROZEN_FIXTURE_SHA256, 'Frozen merge fixture checksum failed'
    assert len(payload)==9 and len({f['fixture_id'] for f in payload})==9
    return payload

def make_frozen_verifier_input(f):


    artifacts={**f['parent_artifacts'],f['join_id']:f['join_artifact']}
    srcs={i:x for i,x in zip(sorted(f['join_artifact']['source_ids']),f['source_excerpts'])}
    g=nx.DiGraph()
    for n in artifacts:
        if n.startswith('S'):g.add_node(n)
    join=f['join_id']; par=list(f['parent_artifacts'])
    assert len(par)==2, (join,par)
    for node in par:
        if node.startswith('J'):

            for idx in f['parent_artifacts'][node]['source_ids']:
                g.add_edge('S'+str(idx),node)
        g.add_edge(node,join)
    node_spec=SimpleNamespace(left=par[0],right=par[1],
        purpose='Combine question-relevant evidence without creating unsupported claims.',
        vf_criterion='Preserve entity, source/date attribution, and question-relevant source claims.')
    spec=SimpleNamespace(nodes={join:node_spec},graph=g,revision=0)
    case=SimpleNamespace(case_id=f['case_id'],query=f['question'])
    assert set(sources(spec,join))==set(f['join_artifact']['source_ids']),f['fixture_id']
    return case,spec,join,artifacts,srcs

def run_frozen_verifier_challenge(model):


    rows=[]
    for f in frozen_merge_fixtures():
        case,spec,node,arts,ctx=make_frozen_verifier_input(f)
        for role in ('verify','verify_nocompat'):
            v,reply=verifier(model,case,spec,node,arts,ctx,role=role)
            raw=parse_reply(reply,SCHEMAS[role])
            rows.append({'fixture_id':f['fixture_id'],'verifier_role':role,
               'AI_provisional_error_type':f['provisional_type'],
               'AI_provisional_composition_candidate':f['provisional_comp_candidate'],
               'AI_provisional_grounding':f['provisional_grounding'],
               'AI_provisional_coverage':f['provisional_coverage'],
               'AI_evidence_anchor':f['evidence_anchor'],
               'reported_grounding':v.grounding,'reported_coverage':v.coverage,
               'reported_compatibility':('not_checked' if role=='verify_nocompat' else v.compatibility),
               'final_verdict':v.status,'flag_trigger':flag_trigger(v,role=='verify_nocompat'),
               'action_after_safety_rules':v.recommended_action,
               'raw_model_status':raw.status if raw is not None else 'invalid_json',
               'raw_model_action':raw.recommended_action if raw is not None else 'invalid_json',
               'verifier_reason':v.reason,'raw_response':reply.text,
               'claim_evidence_json':json.dumps([x.model_dump() for x in raw.claim_evidence],ensure_ascii=False) if raw is not None else '[]',
               'python_evidence_audit':json.dumps(getattr(reply,'evidence_audit',{}),ensure_ascii=False),
               'model_input_sha256':sha(verify_prompt(case,spec,node,arts,ctx,'nocompat' if role=='verify_nocompat' else 'full'))})
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'frozen_pilot_verifier_challenge.csv',index=False)
    print('FROZEN CHALLENGE DONE:',len(frozen_merge_fixtures()),'real saved pilot merges,',len(out),'verifier calls')
    print('VERDICTS:',out.groupby(['verifier_role','final_verdict']).size().to_dict())
    print('All provisional labels are AI review; do NOT report this as human recall or held-out accuracy.')
    return out

def run_frozen_fixture_regression_tests():
    data=frozen_merge_fixtures()
    expected={'mhr_00025/J0','mhr_01844/J0','mhr_02336/J1','mhr_00220/J1',
              'mhr_00381/J1','mhr_00864/J1','mhr_00433/J0','mhr_02336/J0','mhr_02221/J1'}
    assert {f['fixture_id'] for f in data}==expected
    for f in data:
        case,spec,node,arts,ctx=make_frozen_verifier_input(f)
        pp=verify_prompt(case,spec,node,arts,ctx)
        assert f['question'] in pp and json.dumps(f['join_artifact'],ensure_ascii=False) in pp
        assert all(f'EVIDENCE PASSAGES' in pp and f'SOURCE S{i}:' in pp for i in sources(spec,node))
        bank=make_evidence_passages(ctx,sources(spec,node))
        assert bank and all(f'[{pid}]' in pp and item['text'] in pp for pid,item in bank.items())
        assert json.dumps(f['parent_artifacts'],ensure_ascii=False) in pp
        assert 'publisher' in pp.lower() and 'date' in pp.lower()
        assert 'did not report a fact' in pp.lower()

    e=next(x for x in data if x['fixture_id']=='mhr_01844/J0')
    assert 'Using Caroline Ellison' in e['source_excerpts'][0]
    assert 'Fortune did not provide information about the use of a front person' in e['join_artifact']['summary']
    q=next(x for x in data if x['fixture_id']=='mhr_02336/J1')
    assert 'news publishers' in q['parent_artifacts']['J0']['summary']
    assert 'news publishers' in q['join_artifact']['summary']
    print('V13.1.1 FIXTURE PASS: checksum, 9 real inputs, source/parent/merge prompt completeness; no semantic claims')

def run_v133_evidence_regression_tests():
    """Prove engineering guards, NOT semantic effectiveness on real Qwen."""
    assert len(merge_claims({'summary':'A statement. B statement. C statement.'}))==3
    long=' '.join(f'Sentence {i}.' for i in range(9))
    chunks=merge_claims({'summary':long})
    assert len(chunks)==5 and ' '.join(chunks)==long
    c=smoke_cases()[0]; pre=prepare_case(MockLLM(),c)
    arts={**pre.rule_source_arts,**pre.rule_joins}
    j='J0';ctx=pre.source_contexts
    bank=make_evidence_passages(ctx,sources(pre.spec,j))
    assert bank

    for pid,entry in bank.items():
        body=ctx[entry['source_id']].split('\nDOCUMENT:\n',1)[-1]
        assert norm_text(entry['text']) in norm_text(body)
    pp=verify_prompt(c,pre.spec,j,arts,ctx)
    assert 'EVIDENCE PASSAGES' in pp and 'evidence_ids' in pp and 'NEVER write your own quotation' in pp
    assert 'SOURCE S0:' in pp
    def check(payload,role='verify',artifacts=arts):
        class Model(MockLLM):
            def ask(self,requested_role,system,user,max_new_tokens=200):
                if requested_role==role:return Reply(json.dumps(payload,ensure_ascii=False),50,120,0.)
                return super().ask(requested_role,system,user,max_new_tokens)
        return verifier(Model(),c,pre.spec,j,artifacts,ctx,role=role)
    base={'claim_evidence':mock_claim_evidence(pp),'grounding':'supported',
          'coverage':'complete','compatibility':'compatible','status':'compatible',
          'issue_type':'none','reason':'all supported','recommended_action':'accept',
          'affected_source_ids':[]}
    assert len(base['claim_evidence'])==len(merge_claims(arts[j]))
    good,reply=check(base)
    assert good.status=='compatible',reply.evidence_audit
    assert reply.evidence_audit['valid_evidence_ids']
    missing,reply=check({**base,'claim_evidence':base['claim_evidence'][:-1]})
    assert missing.status=='unknown' and reply.evidence_audit['unresolved']
    fake=[{**x,'evidence_ids':['E9_999']} for x in base['claim_evidence']]
    invalid,reply=check({**base,'claim_evidence':fake})
    assert invalid.status=='unknown' and reply.evidence_audit['unresolved']
    assert any('invalid_evidence_ids' in x for x in reply.evidence_audit['problems'])
    contrad=[{**x,'judgment':'contradicted'} for x in base['claim_evidence']]
    contradiction,reply=check({**base,'claim_evidence':contrad})
    assert contradiction.status=='unknown',contradiction
    assert reply.evidence_audit['model_contradictions']
    assert not reply.evidence_audit['grounding_failure']
    explicit,reply=check({**base,'claim_evidence':contrad,
                          'grounding':'unsupported','status':'incompatible',
                          'issue_type':'unsupported_claim','recommended_action':'repair_merge'})
    assert explicit.status=='incompatible'
    assert not reply.evidence_audit['grounding_failure']

    case,spec,node,fixture_arts,fixture_ctx=make_frozen_verifier_input(
        next(f for f in frozen_merge_fixtures() if f['fixture_id']=='mhr_01844/J0'))
    negative_claims=merge_claims(fixture_arts[node])
    target=next(i for i,x in enumerate(negative_claims) if NEGATIVE_SOURCE_CLAIM.search(x))
    fixture_bank=make_evidence_passages(fixture_ctx,sources(spec,node))
    some_id=next(iter(fixture_bank))
    checks=[ClaimEvidence(claim_id=f'C{i}',judgment='supported',evidence_ids=[some_id])
            for i in range(len(negative_claims))]
    audit=claim_evidence_audit(checks,negative_claims,fixture_bank)
    assert audit['unresolved'] and any('negative_source_claim' in x for x in audit['problems'])

    assert summary_truncation_suspected({'summary':'a'*900})
    assert not summary_truncation_suspected({'summary':'a'*899+'.'})
    assert not summary_truncation_suspected({'summary':'Complete sentence.'})
    clipped_art={**arts,j:{**arts[j],'summary':'a'*900}}
    clipped,reply=check({**base,'claim_evidence':[{'claim_id':'C0','judgment':'supported',
                           'evidence_ids':[next(iter(bank))]}]},artifacts=clipped_art)
    assert clipped.status=='unknown' and reply.evidence_audit['summary_truncation_suspected']
    ablation_payload={**base,'compatibility':'not_checked'}
    ablated,_=check(ablation_payload,'verify_nocompat')
    assert ablated.status=='compatible' and ablated.compatibility=='compatible'
    assert 'compatibility' in SCHEMAS['verify_nocompat'].model_json_schema()['properties']
    for role in ('verify','verify_nocompat'):
        assert schema_token_ceiling(SCHEMAS[role])<=VERIFY_MAX_NEW_TOKENS,role
    print('V13.1.3 PASS: source-anchored passage IDs, ID rejection, uncertainty, provisional contradiction, negative claims, truncation, ablation, schema budgets')

run_v133_evidence_regression_tests()

run_frozen_fixture_regression_tests()



SELECTORS=('sel_random','sel_local_risk','sel_merge_risk','sel_structure','sel_combined')
PROTOCOL={
 'gap':'marginal value of selective noncontradictory merge-compatibility checking beyond strong local, contract-aware verification',
 'unit':'merge node inside an LLM-generated constrained evidence-aggregation DAG',
 'planner_reused_across_arms':True,
 'max_replans':MAX_REPLANS,'max_repairs_per_join':MAX_REPAIRS_PER_JOIN,
 'budget':'at 50 percent: exactly ONE selected join out of 2 or 3; not token-matched',
 'primary_comparison':f'artifact-only exact-match: sel_combined vs {RANDOM_REPS}-seed random mean at one join check per 3/4-source question',
 'primary_answer_protocol':'Final DAG artifact only; warning flags omitted from primary answer prompt',
 'secondary_answer_protocol':'Same DAG artifact with unresolved-warning channel; report abstention and answered-only accuracy',
 'cost_accounting':'Primary logical tokens exclude additional warning-aware outcome generation; secondary evaluation cost exported separately',
 'secondary':'sel_combined vs merge-risk only; all-check; same-planner rules-only; VF reconstruction',
 'local_experts':'one shared Qwen2.5-7B-Instruct with distinct prompts, not trained expert models',
 'replanning':'V13: only for an incompatible plan_defect verdict (never unknown, never for missing cross-article citations); LLM proposes a DAG under a per-question schema; Python validates; max one accepted revision',
 'v13_1_changes':['compatibility-disabled verifier ablation on the same joins (no replanning)',
                  'per-flag checklist attribution linked to fixes and harms'],
 'v13_changes':['checklist verifier with Python escalation only','safe replan gate','no-replan ablation arms',
                'selection component diagnostics','per-question planner schema and failure codes'],
 'causal_hypothesis':'requires join-level annotation and controlled error propagation; score heuristics are uncalibrated',
 'verimap_baseline':'VF-inspired dynamic reconstruction; not official authors code; different retry/replanning specifics',
 'dev_headroom':'20 DISJOINT development questions: low-headroom flag only uses wrong-to-correct repairs; harms and wording changes separately reported; exploratory, not a power analysis',
 'resume':'Completed-question progress JSONL and response cache; both must be restored between Kaggle sessions. Safe LF boundary added before appending to a truncated tail.',
 'output_provenance':'Final answer depends on root DAG summary only, not raw source docs; source loss is a ceiling',
 'main_paper':'https://aclanthology.org/2026.eacl-long.353/',
 'v13_1_4_changes':['FROZEN V13.1.3 verifier/prompts/selector/weights/split for the single final run',
                    'pre-declared SECONDARY incompatible-only recovery arms (*_confirmed); same checked joins',
                    'pre-registered primary family P1-P3, paired sign-flip permutation p, Holm correction',
                    'final mode skips the completed development diagnostic'],
 'preregistered_primary':{'P1':'sel_combined@0.5 vs mean of 3 random seeds@0.5 (exact match)',
                          'P2':'check_all_noreplan vs rules_only (exact match)',
                          'P3':'check_all_noreplan vs check_all_noreplan_nocompat (exact match)',
                          'alpha':0.05,'correction':'Holm over P1-P3','n':'100 held-out questions fixed before running'},
 'v13_1_3_changes':['deterministic sentence-aware passage segmentation, ID-only evidence selection',
                    'Python validates source passage IDs but not semantic entailment',
                    'model contradictions remain provisional until independently evaluated',
                    '900-character mid-sentence summary truncation blocks automatic compatible verdict',
                    'unchanged full-vs-nocompat comparison'],
 'v13_1_2_changes':['per-claim quoted evidence audit with Python exact-quote check','missing or unverifiable citations fail closed to unknown','compatibility-disabled ablation preserved','same evidence audit for full and no-compat'],
 'dataset':'https://huggingface.co/datasets/yixuantt/MultiHopRAG'}
(ROOT/'research_protocol.json').write_text(json.dumps(PROTOCOL,indent=2),encoding='utf8')
if RUN_MODE=='smoke':
    DEV_CASES=[];TEST_CASES=smoke_cases();DATA_MANIFEST={'mode':'mock fixtures','real_data':False}
elif RUN_MODE=='challenge':
    DEV_CASES=[];TEST_CASES=[];DATA_MANIFEST={'mode':'frozen exploratory V12.1 merges; no original dataset loaded','real_data':True}
else:
    DEV_CASES,TEST_CASES,DATA_MANIFEST=load_cases()
    if RUN_MODE=='final' and SKIP_DEV_IN_FINAL:


        print('FINAL: development questions skipped (diagnostic completed with V13.1.3).')
        DEV_CASES=[]
(ROOT/'dataset_manifest.json').write_text(json.dumps(DATA_MANIFEST,indent=2,default=str),encoding='utf8')
config_keys=['RUN_MODE','MODEL_ID','MODEL_REVISION','LOAD_4BIT','SEED','PILOT_TEST_N','FINAL_TEST_N',
             'DEV_N','BUDGETS','RANDOM_REPS','MAX_REPLANS','MAX_REPAIRS_PER_JOIN','MAX_VF_RETRIES',
             'MAX_SOURCE_RETRIES_PER_DOC','ANNOTATION_SAMPLE_N','RUN_DEV_HEADROOM',
             'RUN_VF_BASELINE','RUN_FULL_CONTEXT','RUN_FIXED_DAG_ABLATION','PRIMARY_BUDGET',
             'RUN_NOREPLAN_ABLATION','ALLOW_REPLAN_ON_UNKNOWN','RUN_NOCOMPAT_ABLATION','RUN_FROZEN_CHALLENGE',
             'RUN_CONFIRMED_ONLY_ARMS','SKIP_DEV_IN_FINAL']
(ROOT/'run_config.json').write_text(json.dumps({k:globals()[k] for k in config_keys},indent=2),encoding='utf8')
llm=MockLLM() if RUN_MODE=='smoke' else QwenLLM()
print('Loaded',len(TEST_CASES),'cases:',dict(Counter(len(c.docs) for c in TEST_CASES)))

if RUN_MODE=='challenge' and RUN_FROZEN_CHALLENGE:
    run_frozen_verifier_challenge(llm)

if RUN_MODE!='challenge':

    if DEV_CASES:
        dev=[];headroom=[];dev_source_traces=[]
        dev_t0=time.perf_counter()
        dev_output=ROOT/'dev_headroom_pairs.csv'
        dev_meta=ROOT/'dev_headroom_config.json'
        dev_signature=sha('v13_1_4-passage-ids-provisional-contradictions-headroom-1', [c.case_id for c in DEV_CASES],
                          DATA_MANIFEST.get('qa_sha256'),DATA_MANIFEST.get('corpus_sha256'),
                          MODEL_ID,MODEL_REVISION,LOAD_4BIT,MAX_REPLANS,MAX_REPAIRS_PER_JOIN,
                          MAX_SOURCE_RETRIES_PER_DOC,DOC_CHARS,SEED,EXTRACT_MAX_NEW_TOKENS,MERGE_MAX_NEW_TOKENS,
                          ANSWER_MAX_NEW_TOKENS,LMFE_MAX_WHITESPACE,SINGLE_GPU,ALLOW_REPLAN_ON_UNKNOWN,
                          RUN_NOREPLAN_ABLATION,RUN_NOCOMPAT_ABLATION)
        if dev_output.exists():
            if not dev_meta.exists() or json.loads(dev_meta.read_text()).get('signature')!=dev_signature:
                raise RuntimeError('Existing development diagnostic does not match this model/data/configuration. '
                                   'Use a new output directory or remove the stale development diagnostic.')


        if RUN_DEV_HEADROOM and dev_output.exists():
            headroom=pd.read_csv(dev_output).to_dict('records')
            if {row['case_id'] for row in headroom}!={c.case_id for c in DEV_CASES}:
                raise RuntimeError('Existing development headroom file has different cases; clear the output folder.')
            print('Reused completed 20-question development headroom diagnostic from',dev_output)
        dev_already_saved = bool(RUN_DEV_HEADROOM and dev_output.exists() and
                                 (ROOT/'dev_uncalibrated_heuristic_features.csv').exists())
        if dev_already_saved:
            print('Reusing existing development diagnostic AND features; skipping dev LLM calls.')
        for c in ([] if dev_already_saved else DEV_CASES):
            release_memory()
            pr=prepare_case(llm,c)
            comp_rows=selection_component_rows(c,pr)
            if RUN_DEV_HEADROOM and not dev_output.exists():
                rules,_,_=run_arm(llm,pr,'rules_only')
                checked,ctr,_=run_arm(llm,pr,'check_all')
                noreplan,ntr,_=run_arm(llm,pr,'check_all_noreplan')
                nocompat,nctr,_=(run_arm(llm,pr,'check_all_noreplan_nocompat') if RUN_NOCOMPAT_ABLATION
                                 else ({'prediction':'','exact_match':np.nan,'repair_calls':0},[],None))



                for arm,traces_ in (('full_noreplan',ntr),('grounding_coverage_only',nctr)):
                    for t in traces_:
                        if not t.get('selected') or t.get('revision')!=0 or t.get('pass_index')!=0:continue
                        node=t['node']; ids=[int(x) for x in str(t['source_ids']).split(';') if x]
                        dev_source_traces.append({'case_id':c.case_id,'question':c.query,'gold_answer':c.gold_answer,
                            'arm':arm,'join_id':node,'source_ids':t['source_ids'],
                            'source_excerpts':json.dumps({f'S{i}':pr.source_contexts[i] for i in ids},ensure_ascii=False),
                            'parent_artifacts':t['parent_artifacts'],'merge_artifact':t['merge_artifact'],
                            'plan_criterion':t['plan_criterion'],'verdict':t['verdict'],
                            'grounding':t['grounding'],'coverage':t['coverage'],
                            'compatibility':t['compatibility'],'flag_trigger':t['flag_trigger'],
                            'reason':t['reason'],'requested_action':t['requested_action'],
                            'applied_action':t['applied_action'],'raw_verifier_reply':t['raw_verifier_reply'],
                            'python_evidence_audit':t.get('evidence_audit','')})
                trig=Counter(t['flag_trigger'] for t in ntr if t['selected'] and t['flag_trigger'])
                trig_nc=Counter(t['flag_trigger'] for t in nctr if t['selected'] and t['flag_trigger'])
                fc_ans,_=answer_full(llm,c)
                first={t['node']:t for t in ntr if t['revision']==0 and t['pass_index']==0 and t['selected']}
                for row in comp_rows:
                    t=first.get(row['node'],{})
                    row.update(verdict=t.get('verdict',''),grounding=t.get('grounding',''),coverage=t.get('coverage',''),
                               compatibility=t.get('compatibility',''),issue_type=t.get('issue_type',''))
                sel=[t for t in ctr if t['selected']]
                headroom.append({'case_id':c.case_id,'plan_fallback':int(pr.fallback_used),
                    'planner_errors':';'.join(pr.planner_errors),
                    'noreplan_prediction':noreplan['prediction'],'noreplan_exact_match':noreplan['exact_match'],
                    'nocompat_prediction':nocompat['prediction'],'nocompat_exact_match':nocompat['exact_match'],
                    'noreplan_flag_triggers':json.dumps(dict(trig)),'nocompat_flag_triggers':json.dumps(dict(trig_nc)),
                    'compat_only_flags':sum(v for k,v in trig.items() if k=='compatibility'),
                    'check_all_replans':checked['replans_applied'],'noreplan_repairs':noreplan['repair_calls'],
                    'checks':len(sel),'verdict_incompatible':sum(t['verdict']=='incompatible' for t in sel),
                    'verdict_unknown':sum(t['verdict']=='unknown' for t in sel),
                    'verdict_compatible':sum(t['verdict']=='compatible' for t in sel),
                    'replans_blocked':sum(str(t.get('replan_gate','')).startswith('blocked') for t in sel),
                    'raw_unknown_facts':sum(str(pr.source_arts[n].get('summary','')).strip().lower() in ('','unknown') for n in pr.spec.leaves),
                    'postrule_unknown_facts':rules['leaf_unknown_facts'],'n_leaves':len(pr.spec.leaves),
                    'full_context_prediction':fc_ans,'full_context_exact_match':exact_match(fc_ans,c.gold_answer),
                    'rules_prediction':rules['prediction'],'all_prediction':checked['prediction'],
                    'predictions_differ':int(norm(rules['prediction'])!=norm(checked['prediction'])),
                    'rules_exact_match':rules['exact_match'],'all_exact_match':checked['exact_match'],
                    'all_fixes_wrong_rule_answer':int(rules['exact_match']==0 and checked['exact_match']==1),
                    'all_harms_correct_rule_answer':int(rules['exact_match']==1 and checked['exact_match']==0),
                    'all_changes_but_not_correctness':int(norm(rules['prediction'])!=norm(checked['prediction'])
                                                      and rules['exact_match']==checked['exact_match']),
                    'rules_tokens':rules['total_tokens'],'all_tokens':checked['total_tokens'],
                    'extra_checks':checked['merge_verifier_calls']})
            dev+=comp_rows
        if dev_source_traces:
            pd.DataFrame(dev_source_traces).to_csv(ROOT/'dev_source_linked_merge_traces.csv',index=False)
            print('DEV SOURCE-LINKED TRACE EXPORT:',len(dev_source_traces),'selected join/variant records')
        if dev:
            pd.DataFrame(dev).to_csv(ROOT/'dev_uncalibrated_heuristic_features.csv',index=False)
            dq=pd.DataFrame([{'role':r,'valid':v,'hit_limit':h} for r,v,h in GEN_QUALITY.values()])
            if not dq.empty:
                dq.groupby('role').agg(generations=('valid','size'),invalid_rate=('valid',lambda x:1-x.mean()),
                    token_limit_rate=('hit_limit','mean')).reset_index().to_csv(ROOT/'dev_generation_quality.csv',index=False)
        if RUN_DEV_HEADROOM:
            if not dev_output.exists():
                pd.DataFrame(headroom).to_csv(dev_output,index=False)
                dev_meta.write_text(json.dumps({'signature':dev_signature,'case_count':len(DEV_CASES)},indent=2))
            hd=pd.DataFrame(headroom)
            stat=summarize_development_headroom(hd,time.perf_counter()-dev_t0)
            (ROOT/'dev_headroom_summary.json').write_text(json.dumps(stat,indent=2),encoding='utf8')
            print('DEVELOPMENT HEADROOM:',stat)
            _dev=pd.read_csv(ROOT/'dev_uncalibrated_heuristic_features.csv') if (ROOT/'dev_uncalibrated_heuristic_features.csv').exists() else pd.DataFrame()
            if not _dev.empty and 'verdict' in _dev:
                _rep=selection_component_report(_dev.drop(columns=['verdict']),
                                                _dev[['case_id','node','verdict']].fillna(''),'dev')
                _rep.to_csv(ROOT/'dev_selection_component_report.csv',index=False)
                print('DEV SELECTION COMPONENTS (offline; flagged = no-replan check_all verdict not compatible):')
                print(_rep.round(3).to_string(index=False))
            if stat['low_headroom_flag']:
                print('HEADROOM WARNING: very few development errors fixed by check_all; review feasibility before the full final run. Harms:',stat['correct_to_incorrect'],'Do not tune on test.')




    state_path=ROOT/'per_question_progress_v13_1_4.jsonl'
    run_identity={k:globals()[k] for k in config_keys if k not in ('CHECKPOINT_EVERY',)}
    run_identity.update({'RUN_VF_BASELINE':RUN_VF_BASELINE,'RUN_FULL_CONTEXT':RUN_FULL_CONTEXT,
                         'RUN_FIXED_DAG_ABLATION':RUN_FIXED_DAG_ABLATION,
                         'PRIMARY_BUDGET':PRIMARY_BUDGET,'BUDGETS':BUDGETS,'DOC_CHARS':DOC_CHARS,
                         'MIN_EVIDENCE':MIN_EVIDENCE,'MAX_EVIDENCE':MAX_EVIDENCE,
                         'QUESTION_TYPES':QUESTION_TYPES,'RUN_DEV_HEADROOM':RUN_DEV_HEADROOM,
                         'MODEL_ID':MODEL_ID,'DATASET_REPO':DATASET_REPO,
                         'PLAN_MAX_NEW_TOKENS':PLAN_MAX_NEW_TOKENS,
                         'VERIFY_MAX_NEW_TOKENS':VERIFY_MAX_NEW_TOKENS,
                         'MERGE_MAX_NEW_TOKENS':MERGE_MAX_NEW_TOKENS,
                         'EXTRACT_MAX_NEW_TOKENS':EXTRACT_MAX_NEW_TOKENS,'ANSWER_MAX_NEW_TOKENS':ANSWER_MAX_NEW_TOKENS,
                         'LMFE_MAX_WHITESPACE':LMFE_MAX_WHITESPACE,'SINGLE_GPU':SINGLE_GPU,
                         'EXCLUDE_PILOT_FROM_FINAL':EXCLUDE_PILOT_FROM_FINAL,
                         'case_ids':[c.case_id for c in TEST_CASES],
                         'data_hashes':[DATA_MANIFEST.get('qa_sha256'),DATA_MANIFEST.get('corpus_sha256')]})
    run_signature=sha('v13_1_4-final-confirmed-only-progress-1',run_identity)
    finished={};local_case_ids=set()
    for prior_file in ([ROW_STATE_FROM] if ROW_STATE_FROM else [])+[str(state_path)]:
        prior=Path(prior_file)
        if not prior.is_file():
            if prior_file==ROW_STATE_FROM:raise FileNotFoundError(f'ROW_STATE_FROM missing: {prior_file}')
            continue
        for line_number,line in enumerate(prior.open(encoding='utf8'),1):
            try: rec=json.loads(line)
            except json.JSONDecodeError:
                print('Ignoring incomplete/truncated state row',prior,line_number)
                continue
            if rec.get('run_signature')!=run_signature:
                raise RuntimeError(f'Progress signature differs from current data/protocol: {prior}. '
                                   'Restore identical configuration or start with a fresh progress file.')
            if prior.resolve()==state_path.resolve():local_case_ids.add(rec['case_id'])
            if rec.get('case_id') in finished:continue
            finished[rec['case_id']]=rec


    missing_imported=[r for cid,r in finished.items() if cid not in local_case_ids]
    if missing_imported:
        append_jsonl_records(state_path, missing_imported, durable=True)
        print('Consolidated imported completed cases into writable state:',len(missing_imported))
    print('Completed case-level records available for resume:',len(finished))
    results=[];traces=[];graph_edges=[];plans=[];review=[];timings=[];selection_components=[]
    TEST_QUALITY={}
    new_cases_this_session=0;SESSION_STOPPED_EARLY=False
    for i,c in enumerate(TEST_CASES):
        if c.case_id in finished:
            old=finished[c.case_id]
            results.extend(old['results']);traces.extend(old['traces'])
            graph_edges.extend(old['graph_edges']);plans.extend(old['plans']);review.extend(old['review'])
            timings.append(old['timing']);selection_components.extend(old.get('selection_components',[]))
            TEST_QUALITY.update({k:tuple(v) for k,v in old.get('gen_quality',{}).items()})
            continue
        if MAX_NEW_CASES_PER_SESSION and new_cases_this_session>=MAX_NEW_CASES_PER_SESSION:
            SESSION_STOPPED_EARLY=True
            print(f'Stopping cleanly after {new_cases_this_session} new questions this session. '
                  'Save response_cache_v13_1_4.jsonl and per_question_progress_v13_1_4.jsonl, then resume.')
            break
        release_memory()
        case_start=time.perf_counter()
        before_writes=llm.cache.writes
        before_hits=llm.cache.hits
        quality_before=set(GEN_QUALITY)
        before_rows=len(results);before_traces=len(traces)
        before_edges=len(graph_edges);before_plans=len(plans);before_review=len(review)
        prepared=prepare_case(llm,c)
        spec=prepared.spec
        plans.append({'case_id':c.case_id,'origin':spec.origin,'fallback':prepared.fallback_used,
                      'planner_errors':';'.join(prepared.planner_errors),
                      'plan':spec.plan.model_dump_json()})
        for u,v in spec.graph.edges:
            graph_edges.append({'case_id':c.case_id,'revision':0,'parent':u,'child':v})
        before_components=len(selection_components)
        selection_components+=selection_component_rows(c,prepared)
        arms=[('no_verify',None,SEED),('rules_only',None,SEED),('check_all',None,SEED)]
        for budget in BUDGETS:
            for pol in SELECTORS:
                for seed in ([SEED+r for r in range(RANDOM_REPS)] if pol=='sel_random' else [SEED]):
                    arms.append((pol,budget,seed))
        if RUN_VF_BASELINE:arms.append(('vf_dynamic_reconstruction',None,SEED))
        if RUN_NOREPLAN_ABLATION:
            arms+=[('check_all_noreplan',None,SEED),('sel_combined_noreplan',PRIMARY_BUDGET,SEED)]
        if RUN_NOCOMPAT_ABLATION:
            arms+=[('check_all_noreplan_nocompat',None,SEED),('sel_combined_noreplan_nocompat',PRIMARY_BUDGET,SEED)]
        if RUN_CONFIRMED_ONLY_ARMS and RUN_NOREPLAN_ABLATION:

            arms+=[('check_all_noreplan_confirmed',None,SEED),('sel_combined_noreplan_confirmed',PRIMARY_BUDGET,SEED)]
            if RUN_NOCOMPAT_ABLATION:arms.append(('check_all_noreplan_nocompat_confirmed',None,SEED))
        for pol,budget,seed in arms:
            row,tn,latest=run_arm(llm,prepared,pol,budget,seed)
            results.append(row);traces+=tn
            if latest.revision:
                for u,v in latest.graph.edges:
                    graph_edges.append({'case_id':c.case_id,'revision':latest.revision,
                                        'parent':u,'child':v,'policy':pol,'fraction':budget,'seed':seed})
        if RUN_FULL_CONTEXT:
            ans,r=answer_full(llm,c)
            results.append({'case_id':c.case_id,'policy':'full_context','fraction':None,'selection_seed':SEED,
                            'question_type':c.question_type,'n_documents':len(c.docs),'initial_merges':len(spec.joins),
                            'final_merges':0,'prediction':ans,'gold_answer':c.gold_answer,
                            'exact_match':exact_match(ans,c.gold_answer),'f1':answer_f1(ans,c.gold_answer),
                            'lenient_match':lenient_match(ans,c.gold_answer),'leaf_unknown_facts':0,
                            'prediction_with_warnings':ans,'exact_match_with_warnings':exact_match(ans,c.gold_answer),
                            'f1_with_warnings':answer_f1(ans,c.gold_answer),
                            'abstained_primary':int(is_abstention(ans)),
                            'abstained_with_warnings':int(is_abstention(ans)),
                            'warning_eval_additional_tokens':0,'warning_eval_extra_calls':0,
                            'total_tokens':r.tokens,'model_calls':1,'logical_latency_s':r.latency_s,
                            'merge_verifier_calls':0,'source_vf_calls':0,'replans_applied':0})
        if RUN_FIXED_DAG_ABLATION:
            fixed=prepare_case(llm,c,force_fixed=True)
            row,tt,_=run_arm(llm,fixed,'sel_combined',PRIMARY_BUDGET)
            row['policy']='fixed_dag_sel_combined'
            results.append(row)
            for t in tt:t['policy']='fixed_dag_sel_combined'
            traces+=tt

        initial={**prepared.rule_source_arts,**prepared.rule_joins}
        for j in spec.joins:
            review.append({'annotation_id':sha('join-review',c.case_id,j,SEED)[:16],
                           'case_id':c.case_id,'join_id':j,'question':c.query,'source_titles':';'.join(c.docs[x]['title'] for x in sources(spec,j)),
              'source_excerpts':json.dumps([prepared.source_contexts[x] for x in sources(spec,j)],ensure_ascii=False),
              'parent_artifacts':json.dumps({p:initial[p] for p in parents(spec,j)},ensure_ascii=False),
              'join_artifact':json.dumps(initial[j],ensure_ascii=False),
              'n_documents':len(c.docs),'is_root':int(j==spec.root),
              'join_risk':merge_features(c,spec,j,initial,prepared.source_contexts)['merge_risk'],
              'annotator_A_composition':'','annotator_B_composition':'','adjudicated_composition':'',
              'annotator_A_producer_falsehood':'','annotator_B_producer_falsehood':'',
              'annotator_A_contradiction':'','annotator_B_contradiction':'',
              'annotator_A_missing_context':'','annotator_B_missing_context':'','notes':''})
        case_timing={'case_id':c.case_id,'question_index':i,'wall_s':time.perf_counter()-case_start,
                     'new_generations':llm.cache.writes-before_writes,
                     'cache_hits':llm.cache.hits-before_hits,
                     'policy_rows':len(results)-before_rows,**memory_snapshot()}
        new_cases_this_session+=1
        timings.append(case_timing)
        record={'run_signature':run_signature,'case_id':c.case_id,
                'results':results[before_rows:],'traces':traces[before_traces:],
                'graph_edges':graph_edges[before_edges:],'plans':plans[before_plans:],
                'review':review[before_review:],'timing':case_timing,
                'selection_components':selection_components[before_components:],
                'gen_quality':{k:list(v) for k,v in GEN_QUALITY.items() if k not in quality_before}}
        TEST_QUALITY.update({k:tuple(v) for k,v in record['gen_quality'].items()})
        append_jsonl_records(state_path, [record], durable=True)
        if (i+1)%CHECKPOINT_EVERY==0 or i==len(TEST_CASES)-1:
            pd.DataFrame(results).to_csv(ROOT/'per_case_results_CHECKPOINT.csv',index=False)
            pd.DataFrame(traces).to_csv(ROOT/'merge_traces_CHECKPOINT.csv',index=False)
            pd.DataFrame(timings).to_csv(ROOT/'per_case_timing_CHECKPOINT.csv',index=False)
            print('Completed cases:',i+1,'/',len(TEST_CASES),
                  '| latest wall seconds:',round(case_timing['wall_s'],1),
                  '| latest uncached generations:',case_timing['new_generations'],
                  '| memory:',{k:v for k,v in case_timing.items() if k.endswith('_gb')},flush=True)

    TIMINGS=pd.DataFrame(timings)
    TIMINGS.to_csv(ROOT/'per_case_timing.csv',index=False)
    if not TIMINGS.empty:
        measured=TIMINGS[TIMINGS.new_generations>0] if 'new_generations' in TIMINGS else TIMINGS
        pilot_time={'n_cases':len(TIMINGS),'new_generations':int(TIMINGS.new_generations.sum()),
                    'cache_hits':int(TIMINGS.cache_hits.sum()),
                    'total_case_wall_s':float(TIMINGS.wall_s.sum()),
                    'average_case_wall_s':float(TIMINGS.wall_s.mean()),
                    'extrapolated_final_case_wall_hours':float(FINAL_TEST_N*TIMINGS.wall_s.mean()/3600),
                    'warning':'Uncertain extrapolation: model load/dev overhead, caching, LMFE and dataset mix alter runtime; observed case time only.'}
        (ROOT/'runtime_profile.json').write_text(json.dumps(pilot_time,indent=2),encoding='utf8')
        print('RUNTIME PROFILE:',pilot_time)

    RESULTS=pd.DataFrame(results);TRACES=pd.DataFrame(traces)
    RESULTS.to_csv(ROOT/'per_case_results.csv',index=False)
    TRACES.to_csv(ROOT/'merge_traces.csv',index=False)


    if not TRACES.empty:
        keys=['case_id','policy','fraction','seed','node']
        eff=TRACES[TRACES.effective_final_pass==1].copy()
        if not eff.empty:
            assert not eff.duplicated(keys).any(), 'Final-pass trace keys must be unique'
        eff.to_csv(ROOT/'merge_traces_effective_final_pass.csv',index=False)

    pd.DataFrame(plans).to_csv(ROOT/'initial_dynamic_plans.csv',index=False)
    pd.DataFrame(graph_edges).to_csv(ROOT/'dag_edge_history.csv',index=False)




    frame=pd.DataFrame(review)
    frame['risk_stratum']=pd.qcut(frame['join_risk'].rank(method='first'),q=3,labels=['low','medium','high'])
    frame['sampling_stratum']=(frame['n_documents'].astype(str)+'doc_'+frame['is_root'].astype(str)+
                               '_'+frame['risk_stratum'].astype(str))
    frame['annotation_selected']=False
    frame['annotation_inclusion_probability']=0.0
    by_stratum=frame.groupby('sampling_stratum',sort=True).indices
    N=min(int(ANNOTATION_SAMPLE_N),len(frame))

    counts={k:0 for k in by_stratum}
    keys=sorted(by_stratum)
    while sum(counts.values())<N:
        advanced=False
        for key in keys:
            if counts[key]<len(by_stratum[key]) and sum(counts.values())<N:
                counts[key]+=1;advanced=True
        if not advanced:break
    rng=np.random.default_rng(SEED)
    for key,ids in by_stratum.items():
        ids=np.asarray(ids);chosen_ids=rng.choice(ids,size=counts[key],replace=False)
        frame.loc[chosen_ids,'annotation_selected']=True
        frame.loc[ids,'annotation_inclusion_probability']=counts[key]/len(ids)
    frame['annotation_weight']=1/frame['annotation_inclusion_probability']
    frame.to_csv(ROOT/'all_join_annotation_sampling_frame.csv',index=False)
    annotation_path=ROOT/'manual_join_annotation_REQUIRED.csv'
    sample=frame[frame.annotation_selected].copy()


    blind_drop={'join_risk','risk_stratum','sampling_stratum','annotation_selected',
                'annotation_inclusion_probability','annotation_weight','is_root'}
    blinded=sample[[col for col in sample.columns if col not in blind_drop]].copy()
    assert not (blind_drop & set(blinded.columns))
    if not annotation_path.exists():
        blinded.to_csv(annotation_path,index=False)
    else:

        blinded.to_csv(ROOT/'manual_join_annotation_NEW_TEMPLATE.csv',index=False)
        old_cols=set(pd.read_csv(annotation_path,nrows=0).columns)
        if blind_drop & old_cols:
            print('WARNING: existing annotation sheet has unblinded columns; use NEW_TEMPLATE for new annotation.')


if RUN_MODE=='challenge':
    print('CHALLENGE-ONLY SESSION COMPLETE. No QA benchmark claims, no pilot/test questions evaluated.')
else:


    if globals().get('SESSION_STOPPED_EARLY',False):

        partial_quality=pd.DataFrame([{'role':r,'valid':v,'hit_limit':h} for r,v,h in TEST_QUALITY.values()])
        if not partial_quality.empty:
            partial_quality=partial_quality.groupby('role').agg(
                generations=('valid','size'),invalid_rate=('valid',lambda x:1-x.mean()),
                token_limit_rate=('hit_limit','mean')).reset_index()
            partial_quality.to_csv(ROOT/'generation_quality_PARTIAL.csv',index=False)
            print('PARTIAL GENERATION QUALITY:')
            print(partial_quality.round(3).to_string(index=False))
        print('Session stopped early: comparison analysis skipped. Save response_cache_v13_1_4.jsonl and '
              'per_question_progress_v13_1_4.jsonl, attach them as inputs, and rerun to continue.')
    else:
        for pol in SELECTORS:
            d=RESULTS[(RESULTS.policy==pol)&(RESULTS.selection_seed==SEED)]
            for frac,comparison in ((0.0,'rules_only'),(1.0,'check_all')):
                a=d[np.isclose(d.fraction.astype(float),frac)].set_index('case_id')
                b=RESULTS[RESULTS.policy==comparison].set_index('case_id')
                common=a.index.intersection(b.index)
                assert len(common)==len(TEST_CASES)
                assert a.loc[common,'prediction'].equals(b.loc[common,'prediction']), f'{pol} {frac} predictions mismatch'
                assert a.loc[common,'total_tokens'].equals(b.loc[common,'total_tokens']), f'{pol} {frac} token costs mismatch'



        policies=['sel_combined','sel_structure','sel_merge_risk','sel_local_risk','sel_random']
        chosen_initial={}
        for pol in policies:
            d=TRACES[(TRACES.policy==pol)&(TRACES.seed==SEED)&(TRACES.revision==0)&
                     (TRACES.selected==1)&(TRACES.pass_index==0)&np.isclose(TRACES.fraction.fillna(-1).astype(float),PRIMARY_BUDGET)]
            chosen_initial[pol]={case:set(g.node) for case,g in d.groupby('case_id')}
        overlap_rows=[]
        for other in policies[1:]:
            for case_id in [c.case_id for c in TEST_CASES]:
                a=chosen_initial['sel_combined'].get(case_id,set())
                b=chosen_initial[other].get(case_id,set())
                overlap_rows.append({'case_id':case_id,'ours':'sel_combined','other':other,
                    'exact_selection_match':int(a==b),'jaccard':len(a&b)/len(a|b) if a|b else 1.,
                    'ours_join_ids':';'.join(sorted(a)),'other_join_ids':';'.join(sorted(b))})
        overlap_df=pd.DataFrame(overlap_rows)
        overlap_df.to_csv(ROOT/'selection_overlap_per_case.csv',index=False)
        overlap_summary=overlap_df.groupby('other')[['exact_selection_match','jaccard']].mean().reset_index()
        overlap_summary['near_duplicate_policy_warning']=overlap_summary.exact_selection_match>=0.85
        overlap_summary.to_csv(ROOT/'selection_overlap_summary.csv',index=False)
        if overlap_summary.near_duplicate_policy_warning.any():
            print('WARNING: >=85% selection overlap with a simpler policy; do not interpret correlated policies as independent evidence.')

        assert all(int(math.floor(0.5*(len(c.docs)-1)+1e-8))==1 for c in TEST_CASES)


        gq=pd.DataFrame([{'role':r,'valid':v,'hit_limit':h} for r,v,h in TEST_QUALITY.values()])
        if not gq.empty:
            gq=gq.groupby('role').agg(generations=('valid','size'),invalid_rate=('valid',lambda x:1-x.mean()),
                                      token_limit_rate=('hit_limit','mean')).reset_index()
            gq.to_csv(ROOT/'generation_quality.csv',index=False)
            print('GENERATION QUALITY (invalid JSON / token-limit rate by role):');print(gq.round(3).to_string(index=False))
        (ROOT/'verdict_fixups.json').write_text(json.dumps(dict(VERDICT_FIXUPS),indent=2),encoding='utf8')
        _raw=TRACES[(TRACES.policy=='rules_only')] if 'TRACES' in globals() else pd.DataFrame()
        if not _raw.empty:
            print('Deterministic merge-contract violation rate (rules_only traces):',
                  round(float(_raw.deterministic_violation.mean()),3))
        SUMMARY=RESULTS.groupby(['policy','fraction'],dropna=False).agg(
            n=('case_id','nunique'),exact_match=('exact_match','mean'),token_f1=('f1','mean'),
            lenient_match=('lenient_match','mean'),leaf_unknown_facts=('leaf_unknown_facts','mean'),
            mean_tokens=('total_tokens','mean'),mean_calls=('model_calls','mean'),
            mean_merge_checks=('merge_verifier_calls','mean'),mean_replans=('replans_applied','mean'),
            mean_unresolved_unknown=('unresolved_final_unknowns','mean'),
            warning_exact_match=('exact_match_with_warnings','mean'),
            primary_abstention_rate=('abstained_primary','mean'),
            warning_abstention_rate=('abstained_with_warnings','mean'),
            warning_extra_tokens=('warning_eval_additional_tokens','mean'),
            mean_source_retries=('source_retry_calls','mean'),
            mean_logical_latency_s=('logical_latency_s','mean')).reset_index()


        answered=[]
        for (pol,frac),g in RESULTS.groupby(['policy','fraction'],dropna=False):
            a=g[g.abstained_with_warnings==0]
            answered.append({'policy':pol,'fraction':frac,'answered_policy_runs':len(a),'total_policy_runs':len(g),
                            'answered_fraction':len(a)/len(g),
                            'accuracy_on_answered_with_warnings':a.exact_match_with_warnings.mean() if len(a) else float('nan')})
        ANSWERED=pd.DataFrame(answered)
        SUMMARY=SUMMARY.merge(ANSWERED,on=['policy','fraction'],how='left')
        SUMMARY.to_csv(ROOT/'summary.csv',index=False)
        print(SUMMARY.round(3).to_string(index=False))

        def bootstrap_delta(a,b,N=1500):
            idx=a.index.intersection(b.index)
            dif=(a.loc[idx]-b.loc[idx]).to_numpy(float)
            if not len(dif):return {'n':0,'delta':float('nan'),'ci_lo':float('nan'),'ci_hi':float('nan')}
            rng=np.random.default_rng(SEED)
            samples=rng.choice(dif,(N,len(dif)),replace=True).mean(axis=1)
            return {'n':len(dif),'delta':float(dif.mean()),
                    'ci_lo':float(np.quantile(samples,.025)),'ci_hi':float(np.quantile(samples,.975))}

        comparisons=[]
        random_avg=RESULTS[(RESULTS.policy=='sel_random')&np.isclose(RESULTS.fraction.astype(float),PRIMARY_BUDGET)].groupby('case_id')[['exact_match','total_tokens','exact_match_with_warnings','abstained_with_warnings']].mean()
        primary=RESULTS[(RESULTS.policy=='sel_combined')&np.isclose(RESULTS.fraction.astype(float),PRIMARY_BUDGET)].set_index('case_id')
        for pol in ('sel_merge_risk','sel_local_risk','sel_structure','rules_only','check_all','vf_dynamic_reconstruction','fixed_dag_sel_combined'):
            other=RESULTS[RESULTS.policy==pol]
            if pol.startswith('sel_'):other=other[np.isclose(other.fraction.astype(float),PRIMARY_BUDGET)]
            other=other.set_index('case_id')
            if len(other)!=len(TEST_CASES):continue
            for metric in ('exact_match','total_tokens','exact_match_with_warnings','abstained_with_warnings'):
                comparisons.append({'ours':'sel_combined','baseline':pol,'metric':metric,
                                    **bootstrap_delta(primary[metric],other[metric])})
        for metric in ('exact_match','total_tokens','exact_match_with_warnings','abstained_with_warnings'):
            comparisons.append({'ours':'sel_combined','baseline':f'mean of {RANDOM_REPS} random seeds','metric':metric,
                                **bootstrap_delta(primary[metric],random_avg[metric])})

        def _arm(p):
            d=RESULTS[RESULTS.policy==p]
            if p.startswith('sel_'):d=d[np.isclose(d.fraction.astype(float),PRIMARY_BUDGET)&(d.selection_seed==SEED)]
            return d.set_index('case_id')
        for ours,base in (('check_all','check_all_noreplan'),('check_all_noreplan','rules_only'),
                          ('sel_combined','sel_combined_noreplan'),('sel_combined_noreplan','rules_only'),

                          ('check_all_noreplan','check_all_noreplan_nocompat'),
                          ('sel_combined_noreplan','sel_combined_noreplan_nocompat'),
                          ('check_all_noreplan_nocompat','rules_only'),('sel_combined_noreplan_nocompat','rules_only'),

                          ('check_all_noreplan_confirmed','check_all_noreplan'),('check_all_noreplan_confirmed','rules_only'),
                          ('check_all_noreplan_nocompat_confirmed','check_all_noreplan_nocompat'),
                          ('check_all_noreplan_nocompat_confirmed','rules_only'),
                          ('check_all_noreplan_confirmed','check_all_noreplan_nocompat_confirmed'),
                          ('sel_combined_noreplan_confirmed','sel_combined_noreplan'),
                          ('sel_combined_noreplan_confirmed','rules_only')):
            a,b=_arm(ours),_arm(base)
            if len(a)!=len(TEST_CASES) or len(b)!=len(TEST_CASES):continue
            for metric in ('exact_match','total_tokens'):
                comparisons.append({'ours':ours,'baseline':base,'metric':metric,**bootstrap_delta(a[metric],b[metric])})
        pd.DataFrame(comparisons).to_csv(ROOT/'paired_comparisons.csv',index=False)

        def paired_perm_p(a,b,N=20000):
            idx=a.index.intersection(b.index)
            d=(a.loc[idx]-b.loc[idx]).to_numpy(float)
            if not len(d) or not np.any(d):return 1.0
            flips=np.random.default_rng(SEED+7).choice((-1.0,1.0),(N,len(d)))
            null=np.abs((flips*d).mean(axis=1))
            return float((1+np.sum(null>=abs(d.mean())-1e-12))/(N+1))
        fam=[('P1','sel_combined@0.5 vs mean of random seeds@0.5',primary['exact_match'],random_avg['exact_match'])]
        for tag,ours,base in (('P2','check_all_noreplan','rules_only'),
                              ('P3','check_all_noreplan','check_all_noreplan_nocompat')):
            a,b=_arm(ours),_arm(base)
            if len(a)==len(TEST_CASES) and len(b)==len(TEST_CASES):fam.append((tag,f'{ours} vs {base}',a.exact_match,b.exact_match))
        prereg=[]
        for tag,label,a,b in fam:
            idx=a.index.intersection(b.index);x=a.loc[idx].astype(float);y=b.loc[idx].astype(float)
            prereg.append({'test':tag,'comparison':label,**bootstrap_delta(x,y),
                           'ours_better_questions':int((x>y).sum()),'baseline_better_questions':int((x<y).sum()),
                           'p_two_sided':paired_perm_p(x,y)})
        if prereg:
            ps=[r['p_two_sided'] for r in prereg];m=len(ps);running=0.
            for rank,i in enumerate(np.argsort(ps,kind='stable')):
                running=max(running,min(1.,(m-rank)*ps[i]));prereg[i]['p_holm']=running
            for r in prereg:r['significant_holm_0.05']=bool(r['p_holm']<0.05)
            PREREG=pd.DataFrame(prereg);PREREG.to_csv(ROOT/'preregistered_primary_tests.csv',index=False)
            print('PRE-REGISTERED PRIMARY TESTS (exact match; paired permutation; Holm over',m,'tests):')
            print(PREREG.round(4).to_string(index=False))
        SC=pd.DataFrame(selection_components)
        if not SC.empty:
            SC.to_csv(ROOT/'selection_components.csv',index=False)
            _v=TRACES[(TRACES.policy=='check_all_noreplan')&(TRACES.revision==0)&(TRACES.pass_index==0)&(TRACES.selected==1)]
            _r=selection_component_report(SC,_v[['case_id','node','verdict']],'test')
            _r.to_csv(ROOT/'selection_component_report.csv',index=False)
            print('SELECTION COMPONENTS (offline counterfactual on test):');print(_r.round(3).to_string(index=False))
        _pl=RESULTS[RESULTS.policy=='rules_only']
        if 'planner_error_codes' in _pl:
            codes=Counter(x for s in _pl.planner_error_codes.fillna('') for x in str(s).split(';') if x)
            print('PLANNER: fallback rate',round(float(_pl.plan_fallback.mean()),3),'| failed-attempt codes',dict(codes))
        if 'flag_trigger' in TRACES:

            rules_em=RESULTS[RESULTS.policy=='rules_only'].set_index('case_id').exact_match
            att=[]
            for pol in ('check_all','check_all_noreplan','check_all_noreplan_nocompat','sel_combined',
                        'sel_combined_noreplan','sel_combined_noreplan_nocompat',
                        'check_all_noreplan_confirmed','check_all_noreplan_nocompat_confirmed',
                        'sel_combined_noreplan_confirmed'):
                tr=TRACES[(TRACES.policy==pol)&(TRACES.selected==1)]
                if pol.startswith('sel_'):tr=tr[np.isclose(tr.fraction.astype(float),PRIMARY_BUDGET)&(tr.seed==SEED)]
                if tr.empty:continue
                em=_arm(pol).exact_match
                for cid,g in tr.groupby('case_id'):
                    trig=sorted({x for x in g.flag_trigger.fillna('') if x})
                    att.append({'policy':pol,'case_id':cid,'triggers':'|'.join(trig) or 'no_flag',
                                'compat_only_flag':int('compatibility' in trig),
                                'fixed':int(rules_em.get(cid,0)==0 and em.get(cid,0)==1),
                                'harmed':int(rules_em.get(cid,0)==1 and em.get(cid,0)==0)})
            ATT=pd.DataFrame(att)
            if not ATT.empty:
                ATT.to_csv(ROOT/'flag_attribution_per_question.csv',index=False)
                att_sum=ATT.groupby(['policy','triggers']).agg(questions=('case_id','size'),fixed=('fixed','sum'),
                                                               harmed=('harmed','sum')).reset_index()
                att_sum.to_csv(ROOT/'flag_attribution_summary.csv',index=False)
                print('FLAG ATTRIBUTION (which checklist item flagged; fixes/harms vs rules_only):')
                print(att_sum.to_string(index=False))
        if 'replan_gate' in TRACES:
            print('REPLAN GATE decisions:',TRACES[TRACES.replan_gate.fillna('')!=''].replan_gate.value_counts().to_dict())

        _ra=TRACES[(TRACES.selected==1)&TRACES.policy.isin(['check_all_noreplan','check_all_noreplan_confirmed',
                     'check_all_noreplan_nocompat','check_all_noreplan_nocompat_confirmed',
                     'sel_combined_noreplan','sel_combined_noreplan_confirmed'])]
        if not _ra.empty:
            _ct=pd.crosstab(_ra.policy,_ra.applied_action.fillna(''))
            _ct.to_csv(ROOT/'recovery_actions_by_arm.csv')
            print('RECOVERY ACTIONS on checked joins (all passes):');print(_ct.to_string())

        fig,ax=plt.subplots(figsize=(9,5.3))
        for p in ('no_verify','rules_only','check_all','check_all_noreplan','check_all_noreplan_nocompat','sel_combined_noreplan',
                  'check_all_noreplan_confirmed','check_all_noreplan_nocompat_confirmed','sel_combined_noreplan_confirmed',
                  'sel_random','sel_merge_risk','sel_combined',
                  'vf_dynamic_reconstruction','fixed_dag_sel_combined','full_context'):
            d=SUMMARY[SUMMARY.policy==p].sort_values('mean_tokens')
            if len(d):ax.plot(d.mean_tokens,d.exact_match,'o-',label=p)
        ax.set(xlabel='Logical Qwen tokens per question (includes shared plan/extraction)',
               ylabel='Exact-match QA accuracy',
               title='MOCK TEST ONLY - NOT EXPERIMENTAL RESULTS' if RUN_MODE=='smoke' else
                     'MultiHopRAG: adaptive DAG semantic verification')
        ax.legend(fontsize=7);plt.tight_layout();plt.savefig(ROOT/'accuracy_vs_tokens.png',dpi=160);plt.close(fig)


        c=TEST_CASES[0]
        pl=DAGPlan.model_validate_json(plans[0]['plan']);graph=validate_plan(pl,len(c.docs)).graph
        fig,ax=plt.subplots(figsize=(8,4))
        lev={n:0 for n in graph if n.startswith('S')}
        for node in nx.topological_sort(graph):
            if node.startswith('J'):lev[node]=max(lev[p] for p in graph.predecessors(node))+1
        pos={}
        for layer in sorted(set(lev.values())):
            vals=[n for n in graph if lev[n]==layer]
            for z,n in enumerate(vals):pos[n]=((z+1)/(len(vals)+1),-layer)
        nx.draw_networkx(graph,pos=pos,ax=ax,arrows=True,node_size=1650,font_size=10)
        ax.set_title('Example validated initial DAG, generated by planner' if RUN_MODE!='smoke' else 'MOCK example DAG')
        ax.axis('off');plt.tight_layout();plt.savefig(ROOT/'initial_dag_example.png',dpi=160);plt.close(fig)


        def annotation_agreement(path=annotation_path):
            a=pd.read_csv(path,dtype=str).fillna('')
            x=a['annotator_A_composition'].str.strip().str.lower()
            y=a['annotator_B_composition'].str.strip().str.lower()
            convert={'1':1,'yes':1,'true':1,'0':0,'no':0,'false':0}
            x=x.map(convert);y=y.map(convert)
            valid=x.notna()&y.notna()
            if not valid.any():
                print('Manual labels incomplete: no Cohen kappa or composition-only prevalence can be reported.')
                return None
            a=x[valid].astype(int).to_numpy();b=y[valid].astype(int).to_numpy()
            po=float((a==b).mean());pe=float(a.mean()*b.mean()+(1-a.mean())*(1-b.mean()))
            kappa=(po-pe)/(1-pe) if pe<1 else float('nan')
            data={'double_annotated':len(a),'total_joins':len(x),'observed_agreement':po,'cohen_kappa':kappa}
            pd.DataFrame([data]).to_csv(ROOT/'manual_annotation_agreement.csv',index=False)
            return data
        annotation_agreement()

        STATUS={'run_mode':RUN_MODE,'model_real_inference_executed_this_session':bool(RUN_MODE!='smoke' and llm.cache.writes>0),
         'completed_cases':len(TEST_CASES),'dynamic_dag_planner':True,'strict_graph_validation':True,
         'schema_constrained_model_generation_this_session':bool(RUN_MODE!='smoke' and llm.cache.writes>0),
         'schema_backend':'lm-format-enforcer 0.11.3 + Transformers <5 + Pydantic 2',
         'multi_join':True,'max_replans':MAX_REPLANS,'bounded_recovery':True,
         'verimap_official_code_run':False,'verimap_reconstruction_scope':'dynamic planner-defined VF checks, bounded retries and replanning; not faithful official execution',
         'limitations':['real execution has NOT been verified by file author',
          '50% budget selects exactly one join per 3/4-document question (1/2 or 1/3 coverage)',
          'double-annotation is a stratified sample, not the full initial-join population; use design weights',
          'source retry and unknown corrections remain semantically unverified unless a separate check is budgeted; unresolved warnings affect only secondary answer',
          'primary metric is artifact-only exact match; secondary warning-aware accuracy and abstention are exported separately',
          'unresolved flags without an artifact change cannot directly improve primary EM but can increase cost',
          'answers see root summary only, creating a potential information bottleneck on four-document tasks',
          '20-dev-question rules-only vs all-check headroom is diagnostic and not sufficient to establish power',
          'timings are per-question measured; projected runtime remains approximate',
          'row-level progress and response cache both require preservation across Kaggle sessions',
          'combined selection is an uncalibrated heuristic and can heavily overlap simpler selection policies',
          'annotations are blind to risk fields; inverse-probability weights target only joins in selected test set',
          'aborted execution passes are preserved in raw traces; final-pass traces de-duplicated',
          'dynamic plans are binary evidence-aggregation graphs, not arbitrary function-call graphs',
          'all Qwen roles share one backbone and oracle evidence, not independent external experts',
          'replan only on an incompatible plan_defect verdict; _noreplan arms isolate checking from replanning',
          'primary budget is join-call count; model token and recovery costs are measured separately',
          'no ground-truth DAG or gold join-error types; independent annotation required',
          'score heuristic uncalibrated; no novelty or superior accuracy claim without evaluation',
          'initial plan is common across methods, but subsequent replans may diverge by policy',
          'random-seed arms are repeated policies on shared questions, not independent QA samples',
          'user must inspect Kaggle reproducibility, model schema compatibility and real data yield']}
        (ROOT/'implementation_status.json').write_text(json.dumps(STATUS,indent=2),encoding='utf8')
        versions={}
        for n in ('python','pydantic','transformers','bitsandbytes','lm-format-enforcer','networkx','torch'):
            try:
                from importlib.metadata import version
                versions[n]=platform.python_version() if n=='python' else version(n)
            except Exception:versions[n]='not installed'
        if RUN_MODE!='smoke':
            import torch
            versions['gpu']=torch.cuda.get_device_name(0)
        (ROOT/'environment.json').write_text(json.dumps(versions,indent=2),encoding='utf8')
        print('Saved outputs to',ROOT,'| elapsed seconds',round(time.perf_counter()-START,1))
        print('WARNING: mock execution is not a scientific experiment. Inspect final GPU traces and manually annotate joins.')