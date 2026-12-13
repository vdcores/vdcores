"""Map a read to a cache policy independently of its destination and issue warp."""

from collections import defaultdict

# The default keeps each import's existing load. The other values select
# streaming eviction or a request to avoid allocating a line in L1.
POLICIES = ("default", "stream", "no_allocate")
INDEX = ("default", "stream", "ahead", "stream_ahead", "hold", "stream_hold")


def operand(conf, field):
    value = conf.get(field, POLICIES[0])
    if value not in POLICIES:
        raise ValueError("Unsupported weight read policy")
    return POLICIES.index(value)


def sites(flow):
    """Group repeated read ports by encoding, CTA geometry and existing policy."""
    groups = defaultdict(dict)
    for pc, conf in flow.items():
        if conf.get("packet"):
            fields = [("weight_read", conf["warps"])]
        elif conf.get("link") in ("ranks", "stripe") and conf.get("columns"):
            fields = [("front_read", conf["front"]), ("back_read", conf["warps"])]
        else:
            continue
        for field, width in fields:
            groups[field, width, operand(conf, field)][pc] = conf
    return groups


def revise(cfg, field, value):
    revised = cfg.copy()
    if value == "default":
        revised.pop(field, None)
    else:
        revised[field] = value
    return revised


def proposals(flow):
    groups = sites(flow)
    for value in ("stream", "no_allocate", "default"):
        combined = {}
        for (field, _, current), group in groups.items():
            if value == POLICIES[current]:
                continue
            edit = {}
            for pc, conf in group.items():
                edit[pc] = revise(conf, field, value)
                combined[pc] = revise(combined.get(pc, conf), field, value)
            yield field, next(iter(edit)), value, edit
        if combined:
            yield "all", "", value, combined
