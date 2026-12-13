"""Install a qualified output contract on the decoder's serial schedule."""


def pipeline_plans(report, *, plain=False):
    """Check that the chosen streams belong to the measured policy and backend."""
    from inst_evolve import digest

    from . import pipeline

    cfg = report["config"]
    validation = report["validation"]
    parent = {k: v for k, v in report.items() if k != "adaptive"}
    history = {k: v for k, v in parent.items() if k != "validation"}
    if cfg["pipeline"] != pipeline.version() or validation["search"] != digest(history):
        raise ValueError("Changed pipeline backend or search history")
    plans = [report["states"][str(i)]["best"] for i in range(len(report["policy"]))]
    if plans != validation["placements"] or any(
        s.get("stop") != "plateau" for s in report["states"].values()
    ):
        raise ValueError("Incomplete or changed placements")
    backend = pipeline
    metadata = {"pipeline": pipeline.version()}
    if "adaptive" in report:
        from . import adaptive

        review = report["adaptive"]
        if (
            review["config"]["parent"] != digest(parent)
            or review["config"]["backend"] != adaptive.version()
            or review["checksum"]
            != digest({k: v for k, v in review.items() if k != "checksum"})
            or review["search"].get("stop") != "plateau"
        ):
            raise ValueError("Changed qualification or adaptive backend")
        if plain:
            plans[-1] = review["search"]["best"]
            metadata["plain"] = digest(review["search"])
        else:
            plans[-1] = review["plans"][review["selected"]]
        backend = adaptive
        metadata["adaptive"] = adaptive.version()
    return backend, plans, metadata


def install(model, report, *, full_logits=False, plain=False):
    policy = report["validation"]["policy"]
    selector = report.get("config", {}).get("selector")
    if plain and (full_logits or not selector or "adaptive" not in report):
        raise ValueError("Plain-prefix control requires the adaptive greedy report")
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
        if report["config"].get("pipeline"):
            backend, plans, metadata = pipeline_plans(report, plain=plain)
            backend.Compiler(model).install(
                policy, [backend.Placement(**p) for p in plans]
            )
            return dict(
                output="greedy",
                selector=selector,
                selection=plans,
                repair=repair.version(),
                **metadata,
            )
        if "qualification" in report:
            from inst_evolve import digest

            review = report["qualification"]
            origin = {k: v for k, v in report.items() if k != "qualification"}
            if review["parent"] != digest(origin) or review["placements"] != plans[
                :-1
            ] + [review["plans"][review["selected"]]]:
                raise ValueError("Changed search or deployment placement")
            plans = review["placements"]
        repair.Compiler(model).install(policy, [repair.Placement(**p) for p in plans])
        return {
            "output": "greedy",
            "selector": selector,
            "selection": plans,
            "repair": repair.version(),
        }
    greedy.Compiler(model).install(policy, [greedy.Placement(**p) for p in plans])
    return {"output": "greedy", "selector": selector, "selection": plans}
