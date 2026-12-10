"""Select interchangeable implementations using measured layer-rotation costs."""

from collections import defaultdict
from dataclasses import asdict
import hashlib
from pathlib import Path

from llama.inst_dense_costs import measured_specs


def profiles(paths):
    winners = defaultdict(dict)
    fingerprints = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    for spec, cost in measured_specs(paths):
        key = (spec.rows, spec.cols, spec.batch, spec.residual, spec.gated)
        # These implementations expose exactly the same boundary to adjacent
        # instructions. Keep the best measured duration for each physical cut.
        layout = (spec.input_fragments, spec.output_fragments, spec.splits, spec.materialize)
        current = winners[key].get(layout)
        if current is None or cost < current[0]:
            winners[key][layout] = (cost, asdict(spec))
    return winners, fingerprints
