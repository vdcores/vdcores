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
    if report["config"].get("repair"):
        from . import repair

        if repair.version() != report["config"]["repair"]:
            raise ValueError("Changed packet emitter")
        if "qualification" in report:
            from inst_evolve import digest

            review = report["qualification"]
            origin = {k: v for k, v in report.items() if k != "qualification"}
            if review["parent"] != digest(origin) or review["placements"] != plans[:-1] + [
                review["plans"][review["selected"]]
            ]:
                raise ValueError("Changed search or deployment placement")
            plans = review["placements"]
        repair.Compiler(model).install(policy, [repair.Placement(**p) for p in plans])
        return dict(output="greedy", selector=selector, selection=plans, repair=repair.version())
    greedy.Compiler(model).install(policy, [greedy.Placement(**p) for p in plans])
    return dict(output="greedy", selector=selector, selection=plans)
