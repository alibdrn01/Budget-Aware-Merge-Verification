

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



if RUN_MODE != 'smoke':
    from importlib.metadata import version, PackageNotFoundError
    from packaging.version import Version
    pins={'transformers':'4.57.3','huggingface-hub':'0.36.2','lm-format-enforcer':'0.11.3'}
    install=[]
    for pkg,v in pins.items():
        try: ok=version(pkg)==v
        except PackageNotFoundError: ok=False
        if not ok: install.append(f'{pkg}=={v}')
    for pkg,minimum,req in [('accelerate','1.0','accelerate>=1.0'),('bitsandbytes','0.43','bitsandbytes>=0.43'),('pydantic','2.0','pydantic>=2,<3'),('pyarrow','14','pyarrow>=14')]:
        try: ok=Version(version(pkg))>=Version(minimum) and (pkg!='pydantic' or Version(version(pkg)).major==2)
        except PackageNotFoundError: ok=False
        if not ok: install.append(req)
    if install:
        assert not any(x in sys.modules for x in ('transformers','huggingface_hub','lmformatenforcer')), 'Restart clean kernel before installing.'
        import subprocess
        subprocess.check_call([sys.executable,'-m','pip','install','-q',*install])
    guard()
from pydantic import BaseModel, ConfigDict, Field
import numpy as np
import pandas as pd


class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid')
Op=Literal['add','sub','mul','div','floor_div','ceil_div','mod','min','max']
class Decision(Strict):
    op: Op
    swap: bool
class Verdict(Strict):
    status: Literal['valid','invalid','unknown']
    reason: str=Field(max_length=180)
    repair: Decision
class Expression(Strict):
    expression: str=Field(max_length=220)
SCHEMAS={'verify':Verdict,'verify_no_compat':Verdict,'expression':Expression}
CAPS={'verify':220,'verify_no_compat':220,'direct':512,'expression':240}

NUM_RE=re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/[+-]?\d+)?\Z')
def number(s):
    s=str(s).strip().replace(',','')
    if not NUM_RE.fullmatch(s): raise ValueError('Not a supported numeric literal')
    x=Fraction(s)
    if abs(x)>10**15 or x.denominator>10**12: raise ValueError('Numeric bound exceeded')
    return x

def operate(op,a,b):
    if a is None or b is None: return None
    try:
        if op=='add': v=a+b
        elif op=='sub': v=a-b
        elif op=='mul': v=a*b
        elif op=='div': v=a/b
        elif op=='floor_div': v=Fraction(a//b)
        elif op=='ceil_div': v=Fraction(math.ceil(a/b))
        elif op=='mod': v=a%b
        elif op=='min': v=min(a,b)
        elif op=='max': v=max(a,b)
        else: raise ValueError(op)
        return number(str(v))
    except (ValueError,ZeroDivisionError,OverflowError): return None

AST_OP={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div',ast.FloorDiv:'floor_div',ast.Mod:'mod'}
def safe_expr(s):
    try:
        if len(s)>220: return None
        tree=ast.parse(s,mode='eval')
        if sum(1 for _ in ast.walk(tree))>100: return None
        def visit(n):
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):
                return number(ast.get_source_segment(s,n))
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
                v=visit(n.operand); return None if v is None else (-v if isinstance(n.op,ast.USub) else v)
            if isinstance(n,ast.BinOp) and type(n.op) in AST_OP:
                return operate(AST_OP[type(n.op)],visit(n.left),visit(n.right))
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and not n.keywords:
                vals=[visit(x) for x in n.args]
                if any(x is None for x in vals): return None
                if n.func.id in ('ceil','floor','abs') and len(vals)==1:
                    return number(str({'ceil':math.ceil,'floor':math.floor,'abs':abs}[n.func.id](vals[0])))
                if n.func.id in ('min','max') and len(vals)==2: return operate(n.func.id,*vals)
            raise ValueError('Disallowed expression')
        return visit(tree.body)
    except (ValueError,TypeError,SyntaxError,ZeroDivisionError,OverflowError,RecursionError): return None

def parse_num(s):
    try: return number(s)
    except (ValueError,ZeroDivisionError,TypeError): return None

def gold_answer(s):
    assert '####' in s
    x=parse_num(s.rsplit('####',1)[-1].strip())
    assert x is not None, s[-100:]
    return str(x)

def direct_value(text):

    lines=[x.strip() for x in text.strip().splitlines() if x.strip()]
    if not lines: return None
    m=re.fullmatch(r'FINAL:\s*([+-]?[0-9,.]+(?:/[+-]?\d+)?)',lines[-1],re.I)
    if not m: return None
    raw=m.group(1)
    if ',' in raw and not re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?',raw): return None
    return parse_num(raw)


@dataclass
class Reply:
    text: str
    input_tokens: int=0
    output_tokens: int=0
    latency_s: float=0.
    @property
    def tokens(self): return self.input_tokens+self.output_tokens
    def parsed(self,role):
        try: return direct_value(self.text) if role=='direct' else SCHEMAS[role].model_validate_json(self.text)
        except Exception: return None

SYSTEM='You are a careful mathematical reasoning component. Follow the requested output format exactly.'
class Qwen:
    def __init__(self, revision=None):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
        from lmformatenforcer import JsonSchemaParser,CharacterLevelParserConfig
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn,build_token_enforcer_tokenizer_data
        assert torch.cuda.is_available(), 'Enable a Kaggle GPU.'
        torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        self.torch=torch; self.parser=JsonSchemaParser; self.build=build_transformers_prefix_allowed_tokens_fn
        self.cfg=CharacterLevelParserConfig(max_consecutive_whitespaces=2,force_json_field_order=True)
        kwargs={'revision':revision} if revision else {}
        self.tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,**kwargs)
        self.model=AutoModelForCausalLM.from_pretrained(MODEL_ID,**kwargs,device_map={'':0},torch_dtype=torch.float16,
          quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)).eval()
        self.revision=getattr(self.model.config,'_commit_hash',None) or revision
        assert self.revision, 'Could not record model revision; set MODEL_REVISION explicitly.'
        self.data=build_token_enforcer_tokenizer_data(self.tokenizer,vocab_size=self.model.config.vocab_size)
        self.path=ROOT/'response_cache.jsonl'; self.cache={}
        for rec in read_jsonl(self.path):
            assert rec['key'] not in self.cache
            self.cache[rec['key']]=Reply(**rec['reply'])
        self.new_calls=0
        print('Model revision:',self.revision,'cached generations:',len(self.cache),flush=True)
    def estimate(self,prompt): return len(self.tokenizer.encode(prompt,add_special_tokens=False))+CAPS['verify']
    def ask(self,role,prompt):
        guard()
        key=sha(['v14.2-math-ast-v1',self.revision,role,SYSTEM,prompt,CAPS[role],SCHEMAS[role].model_json_schema() if role in SCHEMAS else None])
        if key in self.cache: return self.cache[key]
        text=self.tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
        inputs=self.tokenizer(text,return_tensors='pt',add_special_tokens=False).to(self.model.device)
        extra={}
        if role in SCHEMAS:
            parser=self.parser(SCHEMAS[role].model_json_schema(),config=self.cfg)
            extra['prefix_allowed_tokens_fn']=self.build(self.data,parser)
        start=time.monotonic()
        with self.torch.inference_mode():
            result=self.model.generate(**inputs,max_new_tokens=CAPS[role],do_sample=False,pad_token_id=self.tokenizer.eos_token_id,
                max_time=max(1.0,limit_s-MIN_RESERVE_S-(time.monotonic()-START)),**extra)
        self.torch.cuda.synchronize(); guard()
        tail=result[0,inputs['input_ids'].shape[1]:]
        r=Reply(self.tokenizer.decode(tail,skip_special_tokens=True),int(inputs['input_ids'].shape[1]),int(len(tail)),time.monotonic()-start)
        append(self.path,{'key':key,'reply':r.__dict__}); self.cache[key]=r; self.new_calls+=1
        return r


def pack(x): return json.dumps(x,ensure_ascii=False,sort_keys=True)
def artifact(value,formula): return {'value':None if value is None else str(value),'formula':formula}
def val(a): return parse_num(a['value']) if a['value'] is not None else None
SYMBOL={'add':'+','sub':'-','mul':'*','div':'/','floor_div':'//','mod':'%'}
RISKY={'sub','div','floor_div','ceil_div','mod'}

def compile_expr(source):
    if not isinstance(source,str) or not source.strip() or len(source)>220: raise ValueError('Expression length')
    source=source.strip(); tree=ast.parse(source,mode='eval')
    if sum(1 for _ in ast.walk(tree))>100: raise ValueError('AST too large')
    nodes=[]
    def add(kind,**kw):
        nid=f'N{len(nodes)}'; nodes.append({'id':nid,'kind':kind,**kw}); return nid
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):
            raw=ast.get_source_segment(source,n)
            return add('literal',value=str(number(raw)),literal=raw)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            return add('unary',op='neg' if isinstance(n.op,ast.USub) else 'pos',parents=[visit(n.operand)])
        if isinstance(n,ast.BinOp) and type(n.op) in AST_OP:
            return add('binary',op=AST_OP[type(n.op)],parents=[visit(n.left),visit(n.right)])
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and not n.keywords:
            op=n.func.id
            if op in ('ceil','floor','abs') and len(n.args)==1:
                return add('unary',op=op,parents=[visit(n.args[0])])
            if op in ('min','max') and len(n.args)==2:
                return add('binary',op=op,parents=[visit(n.args[0]),visit(n.args[1])])
        raise ValueError('Disallowed AST node: '+type(n).__name__)
    root=visit(tree.body)

    seen=set(); by_id={n['id']:n for n in nodes}
    for n in nodes:
        assert set(n.get('parents',[]))<=seen; seen.add(n['id'])
    reached=set(); todo=[root]
    while todo:
        nid=todo.pop()
        if nid in reached: continue
        reached.add(nid); todo.extend(by_id[nid].get('parents',[]))
    assert reached==seen
    return {'expression':source,'nodes':nodes,'root':root}

def unary_art(op,a):
    x=val(a); f=a['formula']; v=None
    if x is not None:
        try: v=number(str({'neg':lambda x:-x,'pos':lambda x:x,'ceil':math.ceil,'floor':math.floor,'abs':abs}[op](x)))
        except (ValueError,OverflowError,ZeroDivisionError): pass
    formula=f'(-{f})' if op=='neg' else f'(+{f})' if op=='pos' else f'{op}({f})'
    return artifact(v,formula)

def apply_decision(a,b,d):
    if d.swap: a,b=b,a
    x,y=a['formula'],b['formula']; op=d.op
    if op in SYMBOL: formula=f'({x} {SYMBOL[op]} {y})'
    elif op=='ceil_div': formula=f'ceil({x} / {y})'
    else: formula=f'{op}({x}, {y})'
    return artifact(operate(op,val(a),val(b)),formula)

def original_decision(n): return Decision(op=n['op'],swap=False)
def execute(graph):
    arts={}
    for n in graph['nodes']:
        nid=n['id']; ps=n.get('parents',[])
        if n['kind']=='literal': arts[nid]=artifact(number(n['value']),n['literal'])
        elif n['kind']=='unary': arts[nid]=unary_art(n['op'],arts[ps[0]])
        else: arts[nid]=apply_decision(arts[ps[0]],arts[ps[1]],original_decision(n))
    return arts

def verifier_prompt(q,graph,n,a,b,d,result,compat=True):
    criteria=('Audit whether the two quantities are semantically compatible: units, entities, time/scope, and whether their relationship justifies the combination. Also check whether this operation and order correctly contribute to the requested answer.' if compat else 'Check whether this operation and operand order correctly contribute to the requested answer. Do not explicitly audit units, entities, or scope.')
    return f'''Problem: {q}
Original proposed expression: {graph['expression']}
Current binary node: {n['id']}
Left A: {pack(a)}
Right B: {pack(b)}
Decision: {pack(d.model_dump())}
Exact computed result: {pack(result)}
{criteria}
Inspect the actual numeric operands and their formulas, not hypothetical values. Python has already executed the arithmetic. Valid means this local combination is justified by the question. Invalid means a specific error can be corrected by changing ONLY the binary operator or operand order with these same operands. Unknown means uncertain, missing value, wrong operands, omitted quantities, or other error not repairable within this node. A valid local operation does NOT certify the entire expression. Do not invent constants or change graph edges. swap=false means A op B; swap=true means B op A. For valid or unknown copy the current decision into repair. Return only JSON.'''

ARMS=['direct_llm','direct_calculator','dag_calculator','random_2026','random_2027','random_2028','structure_50','combined_50','exhaustive','exhaustive_no_compat']

def call(llm,role,prompt,log):
    r=llm.ask(role,prompt); parsed=r.parsed(role); log.append({'role':role,'reply':r.__dict__,'parsed':parsed is not None,'hit_token_cap':r.output_tokens>=CAPS[role]})
    return parsed

def selection(q,graph,arts,llm):
    nodes=graph['nodes']; ancestors={}; binary=[n for n in nodes if n['kind']=='binary']; rows=[]
    for n in nodes:
        ancestors[n['id']]=set(n.get('parents',[]))
        for p in n.get('parents',[]): ancestors[n['id']].update(ancestors[p])
    for n in binary:
        nid=n['id']; a,b=[arts[x] for x in n['parents']]; d=original_decision(n); result=arts[nid]
        x,y=val(a),val(b)
        unresolved=int(x is None or y is None or val(result) is None)
        risky_op=int(d.op in RISKY)

        mixed_scale=int(x is not None and y is not None and min(abs(x),abs(y))>0 and max(abs(x),abs(y))>=10*min(abs(x),abs(y)))
        repeated_operand=int(a['formula']==b['formula'])
        risk=1+risky_op+mixed_scale+repeated_operand+3*unresolved
        downstream=sum(nid in ancestors[m['id']] for m in binary)
        exposure=downstream/max(1,len(binary)-1)
        cost=llm.estimate(verifier_prompt(q,graph,n,a,b,d,result))
        rows.append({'node':nid,'risk':risk,'exposure':exposure,'est_tokens':cost,'score':risk*(1+exposure)/max(1,cost),'mixed_scale':mixed_scale,'repeated_operand':repeated_operand,'risky_op':risky_op,'unresolved':unresolved})
    return rows

def select_nodes(rows,arm,case_id):
    n=len(rows); k=n//2
    if arm.startswith('exhaustive'): return {r['node'] for r in rows}
    if arm=='dag_calculator': return set()
    if arm.startswith('random_'):
        seed=int(arm.split('_')[1]); rng=random.Random(int(sha([seed,case_id])[:16],16))
        return set(rng.sample([r['node'] for r in rows],k))
    score='exposure' if arm=='structure_50' else 'score'
    return {r['node'] for r in sorted(rows,key=lambda r:(-r[score],int(r['node'][1:])))[:k]}

def safe_verdict(v,a,b,result):
    raw=v.status if v else 'unknown'; reason=v.reason if v else 'invalid JSON/schema'
    if raw=='valid' and any(val(x) is None for x in (a,b,result)):
        return 'unknown','Deterministic guard: missing operand/result; raw verifier said valid.',raw
    return raw,reason,raw

def result_row(case,arm,pred,log,njoins=0,selected=0,unknown=0,invalid=0,repairs=0,plan_ok=None):
    return {'case_id':case['id'],'arm':arm,'prediction':None if pred is None else str(pred),'gold':case['gold'],'numeric_available':int(pred is not None),'correct':int(pred is not None and pred==number(case['gold'])),
      'tokens':sum(x['reply']['input_tokens']+x['reply']['output_tokens'] for x in log),'calls':len(log),'logical_latency_s':sum(x['reply']['latency_s'] for x in log),
      'parse_failures':sum(not x['parsed'] for x in log),'n_joins':njoins,'selected':selected,'unknown':unknown,'invalid':invalid,'repairs':repairs,'plan_ok':plan_ok}

def evaluate(case,llm):
    q=case['question']; rows=[]; traces=[]; generation=[]; shared=[]
    log=[]
    direct_prompt=f'Problem: {q}\nSolve step by step. End with a separate line FINAL: followed by only the numerical answer (integer, decimal, or fraction). No units on that line.'
    direct=call(llm,'direct',direct_prompt,log)
    if direct is None: direct=call(llm,'direct',direct_prompt+'\nRetry: end with the explicit FINAL: numeric answer line.',log)
    rows.append(result_row(case,'direct_llm',direct,log)); generation.extend({'arm':'direct_llm',**x} for x in log)
    expr_prompt=f'Problem: {q}\nWrite a single arithmetic expression that solves the problem, using numeric literals, parentheses, + - * / // %, min/max (two args), ceil/floor/abs (one arg). Preserve the meaning of quantities, conversions and the requested answer. Do not collapse the entire solution to a single precomputed number; show the operations. No variables, no code, no equals sign. Python executes it exactly. Return JSON with expression only.'
    graph=None; pred=None; plan_errors=[]
    for attempt in range(2):
        expr=call(llm,'expression',expr_prompt+('' if attempt==0 else '\nRetry: return one valid arithmetic expression using only the allowed syntax.'),shared)
        try:
            if expr is None: raise ValueError('Invalid expression JSON')
            candidate=compile_expr(expr.expression); base=execute(candidate); p=val(base[candidate['root']])
            if p is None: raise ValueError('Expression has no finite supported result')

            assert safe_expr(expr.expression.strip())==p, 'Compiler/evaluator mismatch'
            graph=candidate; pred=p; break
        except (ValueError,SyntaxError,TypeError,OverflowError,RecursionError) as e: plan_errors.append(str(e))
    generation.extend({'arm':'shared_expression',**x} for x in shared)
    rows.append(result_row(case,'direct_calculator',pred,shared))
    if graph is None:
        for arm in ARMS[2:]: rows.append(result_row(case,arm,None,shared,plan_ok=False))
        return {'case_id':case['id'],'rows':rows,'trace':traces,'selection':[],'plan':None,'plan_errors':plan_errors,'generation':generation}
    arts=execute(graph); ranking=selection(q,graph,arts,llm); root=graph['root']
    for arm in ARMS[2:]:
        chosen=select_nodes(ranking,arm,case['id']); log=list(shared); branch={}; unknown=invalid=repairs=0
        for n in graph['nodes']:
            nid=n['id']; ps=n.get('parents',[])
            if n['kind']=='literal': branch[nid]=arts[nid]; continue
            if n['kind']=='unary': branch[nid]=unary_art(n['op'],branch[ps[0]]); continue
            a,b=[branch[p] for p in ps]; d=original_decision(n); before=apply_decision(a,b,d); after=before
            status=raw_status='unchecked'; reason=''; repaired=False; replacement=None
            if nid in chosen:
                compat=arm!='exhaustive_no_compat'; role='verify' if compat else 'verify_no_compat'
                v=call(llm,role,verifier_prompt(q,graph,n,a,b,d,before,compat),log)
                status,reason,raw_status=safe_verdict(v,a,b,before)
                if status=='unknown': unknown+=1
                elif status=='invalid':
                    invalid+=1; candidate=apply_decision(a,b,v.repair); replacement=v.repair.model_dump()
                    if val(candidate) is not None and v.repair!=d and candidate!=before:
                        after=candidate; repairs+=1; repaired=True
            branch[nid]=after
            traces.append({'case_id':case['id'],'arm':arm,'node':nid,'selected':nid in chosen,'status':status,'raw_status':raw_status,'reason':reason,'repair_applied':repaired,'decision':d.model_dump(),'replacement':replacement,'before':before,'after':after,'parents':[a,b]})
        rows.append(result_row(case,arm,val(branch[root]),log,len(ranking),len(chosen),unknown,invalid,repairs,True))
        generation.extend({'arm':arm,**x} for x in log[len(shared):])
    assert rows[1]['prediction']==rows[2]['prediction'], 'Unverified DAG must equal direct calculator'
    return {'case_id':case['id'],'rows':rows,'trace':traces,'selection':ranking,'plan':graph,'plan_errors':plan_errors,'generation':generation}


def smoke():
    for expr,answer in [('5+4*5+(4*5-2)',43),('ceil(7/3)+2*3',9),('0.1+0.2',Fraction(3,10)),('min(-2,3)+abs(-4)',2),('floor(0.7*(5*2)*0.8*20)',112),('3//2+7%3',2),('0',0)]:
        g=compile_expr(expr); assert val(execute(g)[g['root']])==answer==safe_expr(expr)
    for expr in ['__import__("os")','x+1','a.b','[1,2]','2**8','min(1,2,3)','True','(lambda:1)()']:
        try: compile_expr(expr)
        except (ValueError,SyntaxError): pass
        else: raise AssertionError('Unsafe expression accepted: '+expr)
    assert safe_expr('1/0') is None and direct_value('work\nFINAL: 0')==0 and direct_value('FINAL: 14\nother') is None
    g=compile_expr('1+1'); assert len(g['nodes'])==3
    class Mock:
        def estimate(self,p): return 300
        def ask(self,role,prompt):
            if role=='direct': return Reply('3+4-2=5\nFINAL: 5',10,10,.01)
            if role=='expression': x=Expression(expression='(3+4)+2')
            else:
                bad='Current binary node: N4\n' in prompt
                x=Verdict(status='invalid' if bad else 'valid',reason='mock correction',repair=Decision(op='sub' if bad else 'add',swap=False))
            return Reply(x.model_dump_json(),10,10,.01)
    c={'id':'smoke','question':'3 plus 4 minus 2','gold':'5'}; r=evaluate(c,Mock()); a={x['arm']:x for x in r['rows']}
    assert len(a)==len(ARMS) and a['direct_calculator']['prediction']==a['dag_calculator']['prediction']=='9' and a['exhaustive']['prediction']=='5'
    assert a['exhaustive']['repairs']==1 and a['combined_50']['selected']==1 and a['direct_llm']['correct']==1
    bad=artifact(None,'missing'); good=artifact(Fraction(2),'2'); v=Verdict(status='valid',reason='mock',repair=Decision(op='add',swap=False))
    assert safe_verdict(v,bad,good,bad)[0]=='unknown'
    print('CPU SMOKE PASSED (mock model; not experimental evidence)',flush=True)
smoke()


def load_cases():
    from huggingface_hub import HfApi,hf_hub_download
    repo='openai/gsm8k'; split='train' if RUN_MODE=='dev' else 'test'
    files=HfApi().list_repo_files(repo,repo_type='dataset',revision=DATA_REVISION)
    shards=sorted(x for x in files if x.startswith(f'main/{split}-') and x.endswith('.parquet'))
    assert shards, f'No official {split} parquet shards found: {files[:20]}'
    df=pd.concat([pd.read_parquet(hf_hub_download(repo,x,repo_type='dataset',revision=DATA_REVISION)) for x in shards],ignore_index=True)
    assert len(df)==(7473 if split=='train' else 1319)
    n=DEV_N if RUN_MODE=='dev' else FINAL_N
    if split=='train':
        first=random.Random(SEED).sample(range(len(df)),DEV_N)
        indices=first if DEV_BATCH=='debug' else random.Random(SEED+2).sample([i for i in range(len(df)) if i not in set(first)],DEV_N)
        if DEV_BATCH=='confirm': assert not set(first)&set(indices)
    else: indices=random.Random(SEED+1).sample(range(len(df)),n)
    return [{'id':f'{split}_{i:04d}','question':str(df.iloc[i].question),'gold':gold_answer(str(df.iloc[i].answer))} for i in indices]


def run():
    if RUN_MODE=='final':
        assert FINAL_DEV_REPORT and Path(FINAL_DEV_REPORT).is_file(), 'Attach the passing V14.2 confirm report before final.'
        report=json.loads(Path(FINAL_DEV_REPORT).read_text())
        assert report['version']=='v14.2-math-ast-v1' and report['dev_batch']=='confirm' and report['pilot_gate_passed']
        assert report['recommended_final_n']>=FINAL_N and report['model_revision']==MODEL_REVISION
    cases=load_cases(); guard()
    mp=ROOT/'manifest.json'; old=json.loads(mp.read_text()) if mp.exists() else None
    revision=old['model_revision'] if old else MODEL_REVISION
    if RUN_MODE=='final':
        assert revision, 'Copy model_revision from the dev runtime report before running final.'
    llm=Qwen(revision)
    manifest={'version':'v14.2-math-ast-v1','mode':RUN_MODE,'dev_batch':DEV_BATCH if RUN_MODE=='dev' else None,'model':MODEL_ID,'model_revision':llm.revision,'dataset':'openai/gsm8k','data_revision':DATA_REVISION,'seed':SEED,'case_ids':[c['id'] for c in cases], 'case_hash':sha(cases),'arms':ARMS,'budget':'floor(n_binary_joins/2)', 'architecture':'single generated expression, occurrence-preserving AST; no independent expert calls', 'selector':'risk=1+risky_op+mixed_scale+repeated_operand+3*unresolved; downstream exposure / estimated tokens', 'repair':'binary operator or operand order only; fixed graph and literal values','caps':CAPS,'software':{x:version(x) for x in ('transformers','huggingface-hub','lm-format-enforcer','accelerate','bitsandbytes','pydantic','torch')},'quantization':'nf4 double quant fp16 single gpu','primary':['combined_50 vs mean random 50','exhaustive vs dag_calculator','exhaustive vs exhaustive_no_compat']}
    manifest['signature']=sha(manifest)
    if old: assert old==manifest,'Resume manifest mismatch; do not change frozen protocol.'
    else: dump(mp,manifest)
    progress=ROOT/'progress.jsonl'; prior=read_jsonl(progress); done={r['case_id']:r for r in prior}
    assert len(done)==len(prior) and set(done)<=set(manifest['case_ids'])
    for r in prior:
        assert r['signature']==manifest['signature'] and {x['arm'] for x in r['rows']}==set(ARMS) and len(r['rows'])==len(ARMS)
    print(f'Resumed {len(done)}/{len(cases)} questions. New case cap: {DEV_N if RUN_MODE=="dev" else MAX_NEW_CASES_PER_SESSION}',flush=True)
    added=0
    try:
        for case in cases:
            if case['id'] in done: continue
            if added >= (DEV_N if RUN_MODE=='dev' else MAX_NEW_CASES_PER_SESSION): break
            guard(); begin=time.monotonic(); r=evaluate(case,llm); r['elapsed_s']=time.monotonic()-begin; r['signature']=manifest['signature']
            append(progress,r); done[r['case_id']]=r; added+=1
            print(f'Completed {len(done)}/{len(cases)} | {case["id"]} | {r["elapsed_s"]:.1f}s | new calls {llm.new_calls}',flush=True)
    except StopBudget as e: print(str(e),flush=True)
    finally:

        ledger.append({'elapsed_s':time.monotonic()-START,'new_cases':added}); dump(ledger_path,ledger)
    return cases,list(done.values()),manifest


def analyze(cases,records,manifest):
    if not records: print('No completed cases.'); return
    df=pd.DataFrame([r for c in records for r in c['rows']]); df.to_csv(ROOT/'per_case_results.csv',index=False)
    pd.DataFrame([t for c in records for t in c['trace']]).to_csv(ROOT/'merge_traces.csv',index=False)
    pd.DataFrame([{'case_id':c['case_id'],**x} for c in records for x in c['selection']]).to_csv(ROOT/'selection_components.csv',index=False)
    pd.DataFrame([{'case_id':c['case_id'],'elapsed_s':c['elapsed_s']} for c in records]).to_csv(ROOT/'case_timing.csv',index=False)
    overlap=[]
    for c in records:
        selected={a:{t['node'] for t in c['trace'] if t['arm']==a and t['selected']} for a in ARMS[2:]}
        a,b=selected['combined_50'],selected['structure_50']
        overlap.append({'case_id':c['case_id'],'combined_count':len(a),'structure_count':len(b),'identical':int(a==b),'jaccard':len(a&b)/len(a|b) if a|b else None})
    pd.DataFrame(overlap).to_csv(ROOT/'selection_overlap.csv',index=False)
    cols=['correct','numeric_available','tokens','calls','logical_latency_s','n_joins','selected','unknown','invalid','repairs','parse_failures']
    summary=df.groupby('arm')[cols].mean().reset_index(); summary['n']=len(records); summary.to_csv(ROOT/'summary.csv',index=False)
    print(summary[['arm','correct','tokens','calls','unknown','invalid','repairs']].round(3).to_string(index=False))

    assert df.pivot(index='case_id',columns='arm',values='prediction')['dag_calculator'].fillna('MISSING').equals(df.pivot(index='case_id',columns='arm',values='prediction')['direct_calculator'].fillna('MISSING'))
    wide=df.pivot(index='case_id',columns='arm',values='correct'); rand=wide[[f'random_{s}' for s in (2026,2027,2028)]].mean(axis=1)
    pairs=[('P1','combined_50','random_mean',wide['combined_50']-rand),('P2','exhaustive','dag_calculator',wide['exhaustive']-wide['dag_calculator']),('P3','exhaustive','exhaustive_no_compat',wide['exhaustive']-wide['exhaustive_no_compat'])]

    m=df[(df.arm=='dag_calculator') & (df.n_joins>=2)].case_id
    if len(m): df[df.case_id.isin(m)].groupby('arm')[cols].mean().to_csv(ROOT/'multi_join_subgroup_summary.csv')
    d=pd.DataFrame([{'comparison':name,'a':a,'b':b,'n':len(delta),'delta':delta.mean(),'wins':int((delta>0).sum()),'losses':int((delta<0).sum())} for name,a,b,delta in pairs]); d.to_csv(ROOT/'paired_descriptive.csv',index=False)
    if RUN_MODE=='final' and len(records)==len(cases):
        rng=np.random.default_rng(SEED); tests=[]
        for name,a,b,delta in pairs:
            x=delta.to_numpy(dtype=float); observed=abs(x.mean()); flips=rng.choice([-1,1],size=(20000,len(x)))
            p=(1+int((np.abs((flips*x).mean(axis=1))>=observed-1e-12).sum()))/20001
            boot=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
            tests.append({'comparison':name,'a':a,'b':b,'n':len(x),'delta':x.mean(),'p_two_sided':p,'ci95_low_unadjusted':np.quantile(boot,.025),'ci95_high_unadjusted':np.quantile(boot,.975)})
        running=0
        for rank,i in enumerate(sorted(range(3),key=lambda i:tests[i]['p_two_sided'])):
            running=max(running,min(1,(3-rank)*tests[i]['p_two_sided'])); tests[i]['p_holm']=running; tests[i]['reject_0_05']=running<.05
        pd.DataFrame(tests).to_csv(ROOT/'primary_tests.csv',index=False); print(pd.DataFrame(tests).to_string(index=False))
        print('FINAL COMPLETE:',len(records),'questions',flush=True)
    elif RUN_MODE=='dev':
        timings=np.array([r['elapsed_s'] for r in records]); conservative=max(float(timings.mean())*1.25,float(np.quantile(timings,.9)))

        estimates={str(n):(n*conservative/3600+1) for n in (30,50)}
        valid_count=int(df[(df.arm=='dag_calculator') & (df.plan_ok==True)].shape[0]); multi_count=len(m)
        dag_numeric=int(df[(df.arm=='dag_calculator') & (df.numeric_available==1)].shape[0])
        direct_numeric=int(df[(df.arm=='direct_llm') & (df.numeric_available==1)].shape[0])
        calculator_numeric=int(df[(df.arm=='direct_calculator') & (df.numeric_available==1)].shape[0])
        accepted_missing=sum(t['status']=='valid' and (t['before']['value'] is None or any(a['value'] is None for a in t['parents'])) for r in records for t in r['trace'])
        ready=(len(records)==DEV_N and valid_count>=6 and multi_count>=4 and dag_numeric>=6 and direct_numeric>=6 and calculator_numeric>=6 and accepted_missing==0)
        report={'version':'v14.2-math-ast-v1','dev_batch':DEV_BATCH,'dag_numeric':dag_numeric,'direct_numeric':direct_numeric,'calculator_numeric':calculator_numeric,'accepted_missing':accepted_missing,'model_revision':manifest['model_revision'],'architecture':manifest.get('architecture'),'valid_plans':valid_count,'multi_join_cases':multi_count,'pilot_gate_passed':ready,'completed':len(records),'target':DEV_N,'elapsed_case_total_s':float(timings.sum()),'session_elapsed_s':sum(x['elapsed_s'] for x in ledger),'mean_case_s':float(timings.mean()),'p90_case_s':float(np.quantile(timings,.9)),'conservative_case_s':conservative,'estimated_final_hours':estimates,'recommended_final_n':(50 if estimates['50']<=FINAL_TOTAL_HOURS else 30 if estimates['30']<=FINAL_TOTAL_HOURS else 0) if ready and DEV_BATCH=='confirm' else 0,'note':'Estimate only. Debug batch never authorizes final; a passing disjoint confirm batch is required. Zero means do not run final. No accuracy threshold or test-based tuning.'}
        dump(ROOT/'dev_runtime_report.json',report); print(json.dumps(report,indent=2))
    else: print('PARTIAL FINAL:',len(records),'/',len(cases),'; no formal tests generated. Resume with identical final target.')

if RUN_MODE!='smoke':
    try:
        cases,records,manifest=run(); analyze(cases,records,manifest)
    except StopBudget as e:
        print('Budget reached during setup:',e)