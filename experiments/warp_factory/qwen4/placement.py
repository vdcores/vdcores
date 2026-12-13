"""Propose CTA widths from measured costs and physical row-tile footprints."""

from math import ceil

from inst_resources import Device


def widths(rows, registers, shared, sms):
    """Order widths by resident useful lanes, underfill, then CTA count."""
    device = Device(sms=sms)
    options = []
    for warps in range(1, device.warps // 2 + 1):
        active = device.resident(warps, registers, shared)
        if not active:
            continue
        ctas = ceil(rows / warps)
        slots = min(ctas, sms * active) * warps
        utilization = rows / (ctas * warps)
        # Avoid overvaluing a full wave on a small matrix.
        options.append((-min(rows, slots) * utilization, ctas, warps))
    return [w for _, _, w in sorted(options)]


def place(report, parent, rng, budget):
    """Vary one or several costly tile shapes without changing arithmetic."""
    observation = report["profiles"][-1]["trace"] if report.get("profiles") else report["trace"]
    tiles = observation.get("tiles", {})
    costs = {
        k: max(row["cost"].get(t["label"], 0) for row in observation["rows"].values())
        for k, t in tiles.items()
    }
    if not costs or not sum(costs.values()):
        return
    for i in range(budget):
        chosen = dict(parent.get("tile_warps", {}))
        for _ in range(1 + i % 3):
            key = rng.choices(list(costs), weights=[us**0.65 for us in costs.values()])[0]
            tile = tiles[key]
            choices = widths(tile["rows"], tile["registers"], tile["shared"], observation["sms"])
            # Include arbitrary legal widths alongside the occupancy leaders.
            if not choices:
                continue
            chosen[key] = rng.choice(choices[:6] if i % 2 == 0 else choices)
        yield dict(parent, tile_warps=chosen)
