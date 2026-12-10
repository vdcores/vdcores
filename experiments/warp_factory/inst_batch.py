"""Cost full physical token tiles for a logical batch of independent decode requests."""

import hashlib
import json

from inst_ir import llama_program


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
    logical_digest = hashlib.sha256(
        json.dumps(logical, sort_keys=True).encode()
    ).hexdigest()
    plan["batch_placement"] = {
        "logical_batch": logical_batch,
        "physical_batch": plan["batch"],
        "active_mask": [row < logical_batch for row in range(plan["batch"])],
        "inactive_token_id": 0,
        "inactive_prefix": "zero",
        "logical_program_sha256": logical_digest,
        "alternatives": [
            {"physical_batch": v["batch"], "estimated_us": v["estimated_us"]}
            for v in variants
        ],
    }
    return plan
