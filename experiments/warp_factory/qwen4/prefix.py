"""Restore immutable cache prefixes and rewind only the state a trial can overwrite."""

import json

import torch
from inst_evolve import digest as fingerprint


def slices(state, start, end, rolling=True):
    for k, t in state.items():
        if k.endswith(".kv"):
            yield k, t[start:end]
        elif k.endswith(".index_cache"):
            yield k, t[4 + start // 4 : 4 + end // 4]
            if rolling:
                yield k + ".head", t[:4]
        elif rolling and k not in ("position", "history"):
            yield k, t


def columns(t):
    """Reverse the five low column bits. This permutation is its own inverse."""
    return t.reshape(-1, 2, 2, 2, 2, 2).permute(0, 5, 4, 3, 2, 1).contiguous().reshape_as(t)


def restore(model, root, ids, checkpoint, start=0):
    n = len(ids)
    if not 0 <= start < n <= model.capacity:
        raise ValueError("The restored prefix must grow within the cache allocation")
    while start < n:
        row = json.loads((root / f"after-{start}.json").read_text())
        end = row["end"]
        if (
            not start < end <= n
            or row["checkpoint"] != checkpoint
            or row["prompt"] != fingerprint(ids[:end])
        ):
            raise ValueError("Invalid causal state")
        tensors = torch.load(root / f"{end}.pt", map_location="cpu", weights_only=True, mmap=True)
        for k, t in slices(model.state, start, end, end == n):
            if tensors[k].shape != t.shape or tensors[k].dtype != t.dtype:
                raise ValueError(f"Incompatible cached tensor {k}")
            t.copy_(tensors[k])
            if k.endswith(".index_cache") and getattr(model, "reverse_index", False) and t.numel():
                t.copy_(columns(t))
        start = end
    model.state["position"].copy_(torch.tensor([n, n], dtype=torch.int))
    model.state["history"][2 : n + 2].copy_(torch.tensor(ids, dtype=torch.int))
    model.state["history"][n + 2] = row["token"]
    model.pos = n
    return row["token"]


class Rewind:
    """Restore mutable rings and recurrent states. Later reads see only the valid prefix."""

    def __init__(self, model, patches=(), *, offload=False):
        def snapshot(t):
            return t, t.to("cpu", copy=True) if offload else t.clone()

        self.pos = model.pos
        self.values = [snapshot(t) for _, t in slices(model.state, 0, 0) if t.numel()]
        self.values.extend(snapshot(model.state[k]) for k in ("history", "position"))
        self.patches = patches

    def resident(self, active):
        """Keep the trial's private copy close and park inactive copies on the host."""
        if active and self.values and self.values[0][0].is_cuda:
            # Full context plus experimental scratch can leave too little
            # space for a second copy. Rewind from the host before timing.
            free, _ = torch.cuda.mem_get_info(self.values[0][0].device)
            required = sum(src.nbytes for _, src in self.values if not src.is_cuda)
            if required and free < required + 64 * 1024**2:
                return
        self.values = [(dst, src.to(dst.device if active else "cpu")) for dst, src in self.values]

    def rewind(self, model):
        for dst, src in self.patches:
            dst.copy_(src)
        for dst, src in self.values:
            dst.copy_(src)
        model.pos = self.pos


def shared_prefixes(model, root, inputs, checkpoint, steps, *, offload=False):
    """Avoid duplicating the 20 GiB KV cache for every length in a search.

    Warmup of another capture can overwrite row zero. Trials at any shorter
    length can overwrite up to steps appended rows plus one partial group.
    Save that union once, separate from the prefix-private recurrent state.
    """
    result = {}
    old = 0
    patches = []
    for n, ids in sorted(inputs.items()):
        if len(ids) != n or n + steps > model.capacity:
            raise ValueError("Invalid prefix")
        restore(model, root, ids, checkpoint, old)
        result[n] = Rewind(model, patches, offload=offload)
        old = n
    for n in [0, *inputs]:
        end = min(max(inputs), n + steps + 4)
        for _, dst in slices(model.state, n, end, False):
            if dst.numel():
                patches.append((dst, dst.clone()))
    return result


def force_prompt(model, window, end, length):
    """Teacher-force whole windows directly from device history. Never draft."""
    if not model.pos < end <= length <= model.capacity:
        raise ValueError("Bad prefill interval")
    if end - model.pos >= window.width:
        window.reset()
        while model.pos + window.width <= end:
            torch.add(window.order, model.pos, out=window.positions[:, 0])
            window.graph.replay()
            window.rows[0].copy_(window.rows[window.width])
            model.pos += window.width
        window.finish()
        model.state["position"][1] = length
        if model.pos == end:
            model.buf["token"].copy_(window.output[-1])
            model.buf["logits"].copy_(window.logits[-1])
            if end == length:
                model.state["history"][end + 2].copy_(window.output[-1])
    if model.pos < end:
        model.run(end - model.pos)
