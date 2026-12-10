"""Cost full physical token tiles for a logical batch of independent decode requests."""

import gzip
import hashlib
import json
from pathlib import Path

from inst_ir import llama_program, model_shape


H100_PLACEMENTS = Path(__file__).resolve().parent / "results/inst-placement-h100.json.gz"


def measured_placement(config, logical_batch, context, path):
    """Match screened physical tiles by workload geometry and active extent."""
    path = Path(path)
    data = path.read_bytes()
    report = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
    # inst_select_batch writes a selection list. Archived trials bundle several lists.
    rows = (
        report
        if isinstance(report, list)
        else [row for group in report["selection"].values() for row in group]
    )
    matches = [
        row
        for row in rows
        if row.get("geometry") == model_shape(config)
        and row["logical_batch"] == logical_batch
        and row["context"] == context
    ]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("Ambiguous placement profile for this workload geometry")
    row = matches[0]
    winner = min((r for r in row["alternatives"] if r["passed"]), key=lambda r: r["ms"])
    if winner["plan_sha256"] != row["selected"]:
        raise ValueError("Placement selection conflicts with measured alternatives")
    return winner["batch"], dict(
        profile_sha256=hashlib.sha256(data).hexdigest(), measurements=row["alternatives"]
    )


def choose(config, logical_batch, context, tile_batches, compile_program, options):
    extents = sorted(set(tile_batches))
    if not extents or any(tile < logical_batch or tile > 8 for tile in extents):
        raise ValueError(
            "Physical token tile must contain every logical request and fit eight rows"
        )
    variants = []
    for tile in extents:
        physical = llama_program(config, tile, context)
        variants.append(compile_program(physical, **options))
    # Each candidate pays for its complete physical grid, including inactive rows.
    plan = min(variants, key=lambda p: p["estimated_us"])
    logical = llama_program(config, logical_batch, context)
    logical_digest = hashlib.sha256(json.dumps(logical, sort_keys=True).encode()).hexdigest()
    plan["batch_placement"] = {
        "logical_batch": logical_batch,
        "physical_batch": plan["batch"],
        "active_mask": [row < logical_batch for row in range(plan["batch"])],
        "inactive_token_id": 0,
        "inactive_prefix": "zero",
        "logical_program_sha256": logical_digest,
        "alternatives": [
            {"physical_batch": v["batch"], "estimated_us": v["estimated_us"]} for v in variants
        ],
    }
    return plan
