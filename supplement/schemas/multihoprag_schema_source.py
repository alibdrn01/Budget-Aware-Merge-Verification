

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
