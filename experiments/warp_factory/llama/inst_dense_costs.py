"""Read measured whole-layer rotations into the warp-instruction cost model."""

import gzip
import json
import math
import statistics
from collections import defaultdict
from functools import cache
from pathlib import Path

try:
    from .inst_dense import DenseSpec
except ImportError:
    from inst_dense import DenseSpec


RESULTS = Path(__file__).resolve().parent.parent / "results"


def key(spec):
    a = "mma-B" if spec.input_fragments else "row"
    y = "mma-B" if spec.output_fragments else "row"
    return (
        f"dense/{spec.role}/{spec.rows}x{spec.cols}/b{spec.batch}/w{spec.warps}"
        f"d{spec.depth}s{spec.splits}/{a}/{y}/{spec.weight_layout}/{spec.order}/{spec.materialize}"
    )


@cache
def _records(paths):
    samples = defaultdict(list)
    for path, _mtime in paths:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as f:
            receipt = json.load(f)
        for row in receipt["records"]:
            if row.get("kind") != "generated":
                continue
            count = row.get("copies")
            if (
                type(count) is not int
                or count < 1
                or type(row.get("bitwise_layers")) is not int
                or row["bitwise_layers"] != count
            ):
                raise ValueError(f"Unverified dense instruction measurement in {path}")
            rounds = row.get("round_us")
            if (
                not isinstance(rounds, list)
                or len(rounds) != receipt.get("rounds")
                or not rounds
                or any(
                    type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                    for v in rounds
                )
            ):
                raise ValueError(f"Invalid dense CUDA-event samples in {path}")
            samples[DenseSpec(**row["spec"])].extend(rounds)
    by_shape = defaultdict(list)
    for s, v in samples.items():
        by_shape[(s.role, s.rows, s.cols, s.batch)].append((s, statistics.median(v)))
    return by_shape


def measured_specs(paths):
    """Yield each qualified DenseSpec and the median of all its measured round means."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    fingerprints = tuple(sorted({(str(p), Path(p).stat().st_mtime_ns) for p in paths}))
    for records in _records(fingerprints).values():
        yield from records


def calibrated_specs(role, rows, cols, batch, *, compact=True, paths=None):
    """Return (physical spec, microseconds), optionally keeping each cheapest transport/partition.

    The timed work includes the collector and any materialized elementwise action.
    Each device replay visits every real layer weight of the model once. Missing
    measurements return an empty list so the caller can use its analytic model.
    """
    if paths is None:
        paths = sorted(
            p
            for p in RESULTS.glob("inst-dense-*-h100.json.gz")
            if any(tag in p.name for tag in ("-screen-", "-costs-", "-wide-"))
        )
    fingerprints = tuple((str(p), Path(p).stat().st_mtime_ns) for p in paths)
    data = _records(fingerprints).get((role, rows, cols, batch), [])
    if not compact:
        return list(data)
    best = {}
    for s, us in data:
        # The graph sees these distinctions. Inner instruction placement and warp
        # geometry can be minimized locally when the physical boundary is equal.
        live = (s.input_fragments, s.output_fragments, s.materialize, s.splits)
        if live not in best or us < best[live][1]:
            best[live] = (s, us)
    return list(best.values())
