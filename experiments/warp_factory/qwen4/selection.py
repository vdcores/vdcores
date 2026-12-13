"""Install a qualified output contract on the decoder's serial schedule."""


def install(model, report, *, full_logits=False):
    policy = report["validation"]["policy"]
    selector = report.get("config", {}).get("selector")
    if full_logits or not selector:
        model.install(policy)
        return {}
    from . import greedy

    if selector != greedy.version() or report.get("policy") != policy:
        raise ValueError("Changed projection emitter or unqualified prefix")
    plans = report["validation"]["placements"]
    greedy.Compiler(model).install(policy, [greedy.Placement(**p) for p in plans])
    return dict(output="greedy", selector=selector, selection=plans)
