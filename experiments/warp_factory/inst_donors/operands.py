"""Logical registers and externally observable cut operands for donor instructions."""
NORM = ("norm_load","norm_sumsq","norm_reduce","norm_apply")
ROPE = ("rope_q","rope_kv")
ATT = ("attn_qk","attn_online","attn_pv")
MERGE = ("attn_merge","attn_normalize")

# Names in this table are formal operands. Each program supplies its own SSA names.
FORMALS={
    "embed.gather":(("ids","embedding"),("x",)),
    "norm_load":(("x",),("xv",)),
    "norm_sumsq":(("xv",),("sum",)),
    "norm_reduce":(("sum",),("inv",)),
    "norm_apply":(("xv","gamma","inv"),("y",)),
    "rope_q":(("joined","cos","sin"),("q",)),
    "rope_kv":(("joined","cos","sin","k","v"),("nk","nv")),
    "attn_qk":(("q","nk"),("scores",)),
    "attn_online":(("scores",),("prob","md")),
    "attn_pv":(("prob","nv"),("partial",)),
    "attn_merge":(("partial","md"),("o","moments")),
    "attn_normalize":(("o","moments"),("output",)),
    "silu":(("gate",),("activated",)),
    "mul":(("activated","up"),("result",)),
    "residual_add":(("left","right"),("sum",)),
}

def cut_formals(kind,attrs):
    rope=attrs.get("fused_rope",False)
    embed=attrs.get("embed",False)
    matrix=("joined","cos","sin","k","v")
    attention=matrix if rope else ("q","nk","nv")
    prefix=("nk","nv") if rope else ()
    if kind=="norm":return (("ids","embedding","gamma"),("x","y")) if embed else (("x","gamma"),("y",))
    if kind=="norm_reduce":return (("x",),("inv",))
    # A separate apply rematerializes xv from the tensor that defined norm_load.
    if kind=="norm_apply":return (("x","gamma","inv"),("y",))
    if kind=="rope":return (matrix,("q","nk","nv"))
    if kind=="attn_scores":return (matrix if rope else ("q","nk"),prefix+("prob","md"))
    if kind=="attn_values":return FORMALS["attn_pv"]
    if kind=="attn_chunk":return (attention,prefix+("partial","md"))
    if kind=="attn_row":return (attention,prefix+("output",))
    if kind=="attn_merge":return (("partial","md"),("output",))
    if kind=="gate":return (("gate","up"),("result",))
    if kind=="silu":return FORMALS["silu"]
    if kind=="mul":return FORMALS["mul"]
    if kind=="residual_add":return FORMALS["residual_add"]
    raise ValueError(f"Unknown macro kind {kind}")

def bind_cut(m):
    cut=cut_formals(m["kind"],m["attrs"])
    return {f:a for f,a in zip((*cut[0],*cut[1]),(*m["inputs"],*m["outputs"]),strict=True)}

def check_operands(m):
    bindings=bind_cut(m)
    for inst in m["insts"]:
        attrs=inst.get("attrs",{})
        allowed={"stage_norm"} if inst["op"]=="norm_apply" else set()
        if attrs.keys()-allowed:
            raise ValueError(f"Unsupported operand modifier at {inst['op']}")
        fi,fo=FORMALS[inst["op"]]
        for formal,actual in zip((*fi,*fo),(*inst["inputs"],*inst["outputs"]),strict=True):
            if bindings.setdefault(formal,actual)!=actual:
                raise ValueError(f"Inconsistent SSA operand {formal} at {inst['op']}")
        if len(fi)!=len(inst["inputs"]) or len(fo)!=len(inst["outputs"]):
            raise ValueError(f"Invalid arity at {inst['op']}")
