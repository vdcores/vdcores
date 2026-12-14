"""Install a qualified output contract on the decoder's serial schedule."""


def pipeline_plans(report, *, plain=False):
    """Check that the chosen streams belong to the measured policy and backend."""
    from inst_evolve import digest

    from . import pipeline

    cfg = report["config"]
    validation = report["validation"]
    if validation["policy"] != report["policy"]:
        raise ValueError("Unqualified prefix policy")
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
    if "joint" in cfg:
        from . import joint

        if (
            cfg["joint"] != joint.version()
            or plain
            or "adaptive" in report
            or len(report["states"]) != len(plans)
            or any(
                report["states"][str(i)]["options"] != opt
                for i, (_, opt) in enumerate(report["policy"])
            )
        ):
            raise ValueError("Changed joint placement or emitter")
        if "schedule" in cfg:
            from . import schedule

            if cfg["schedule"] != schedule.version():
                raise ValueError("Changed instruction schedule emitter")
            return (
                schedule,
                plans,
                dict(metadata, joint=joint.version(), schedule=schedule.version()),
            )
        return joint, plans, dict(metadata, joint=joint.version())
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


def resolve(report, *, plain=False):
    """Validate a report before selecting either output contract."""
    from inst_evolve import digest

    from . import greedy, repair
    from .cuda import flow_version

    cfg = report.get("config", {})
    policy = report["validation"]["policy"]
    selector = cfg.get("selector")
    if "schedule" in cfg and "joint" not in cfg:
        raise ValueError("Missing joint backend")
    if "backend" in cfg and cfg["backend"] != flow_version():
        raise ValueError("Changed flow emitter")
    if plain and (not selector or "adaptive" not in report):
        raise ValueError("Plain-prefix control requires the adaptive greedy report")
    if not selector:
        if (
            any(k in cfg for k in ("repair", "pipeline", "joint"))
            or "placements" in report["validation"]
            or "adaptive" in report
        ):
            raise ValueError("Missing greedy selector")
        return None, [], {}
    if selector != greedy.version() or report.get("policy") != policy:
        raise ValueError("Changed projection emitter or unqualified prefix")
    backend = greedy
    plans = report["validation"]["placements"]
    meta = dict(output="greedy", selector=selector)
    if cfg.get("repair"):
        if repair.version() != cfg["repair"]:
            raise ValueError("Changed packet emitter")
        meta["repair"] = repair.version()
        backend = repair
        if cfg.get("pipeline"):
            backend, plans, extra = pipeline_plans(report, plain=plain)
            meta.update(extra)
        elif "qualification" in report:
            review = report["qualification"]
            origin = {k: v for k, v in report.items() if k != "qualification"}
            if review["parent"] != digest(origin) or review["placements"] != plans[
                :-1
            ] + [review["plans"][review["selected"]]]:
                raise ValueError("Changed search or deployment placement")
            plans = review["placements"]
    if (
        "joint" in cfg or "adaptive" in report or "search" in report["validation"]
    ) and not cfg.get("pipeline"):
        raise ValueError("Missing pipeline backend")
    if cfg.get("pipeline") and not cfg.get("repair"):
        raise ValueError("Missing packet backend")
    if len(plans) != len(policy):
        raise ValueError("Missing region")
    return backend, [backend.Placement(**p) for p in plans], dict(meta, selection=plans)


def install(model, report, *, full_logits=False, plain=False):
    if plain and full_logits:
        raise ValueError("Plain-prefix control requires greedy replay")
    backend, plans, metadata = resolve(report, plain=plain)
    policy = report["validation"]["policy"]
    if full_logits or backend is None:
        model.install(policy)
        return {}
    backend.Compiler(model).install(policy, plans)
    return metadata
