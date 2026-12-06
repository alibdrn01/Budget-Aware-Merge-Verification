

SYSTEM='You are an evidence-grounded research agent. Output ONLY the requested JSON object and never invent supporting facts.'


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


def run_join(llm,case,spec,node,arts,role='merge',extra='',contexts=None):
    r=llm.ask(role,SYSTEM,join_prompt(case,spec,node,arts,extra,contexts),MERGE_MAX_NEW_TOKENS)
    obj=parse_reply(r,JoinOutput)
    return join_artifact(obj,spec,node),r,join_valid(obj,spec,node)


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
