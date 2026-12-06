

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
