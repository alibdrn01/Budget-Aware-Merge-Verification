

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


def call(llm,role,prompt,log):
    r=llm.ask(role,prompt); parsed=r.parsed(role); log.append({'role':role,'reply':r.__dict__,'parsed':parsed is not None,'hit_token_cap':r.output_tokens>=CAPS[role]})
    return parsed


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
