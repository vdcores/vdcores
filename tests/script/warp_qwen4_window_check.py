"""Verify cross-position arithmetic and rejected-state isolation on real prefixes."""

import argparse
import sys
from pathlib import Path

import torch
from warp_qwen4_compare import FACTORY, prompts
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from qwen4.prefix import shared_prefixes, slices
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load
from qwen4.window import accept, options_for_window, verifier


@torch.inference_mode()
def test(args):
    torch.set_num_threads(4)
    r = read(args.policy)
    p = r["validation"]["policy"]
    inputs = prompts(args.model, LENGTHS)
    w = load(args.model)
    torch.cuda.empty_cache()
    m = Decoder(w, MAX_CONTEXT)
    windows = verifier(m, options_for_window(p), [1, 2, 3, 4, 6, 8], direct=True)
    m.install(p)
    snapshots = shared_prefixes(
        m, args.prefix_bank, {n: inputs[n] for n in args.points}, r["checkpoint"], 8, offload=True
    )
    for n, snap in snapshots.items():
        snap.rewind(m)
        first = int(m.buf["history"][n + 2])
        reference = []
        logits = []
        for _ in range(8):
            reference.extend(m.run(1).tolist())
            logits.append(m.buf["logits"].clone())
        expected = {k: t.cpu() for k, t in slices(m.state, n, n + 8)}
        for width, window in windows.items():
            if width == 1:
                continue
            for reject in (None, 1, width - 1):
                snap.rewind(m)
                window.reset()
                draft = [first] + reference[: width - 1]
                if reject:
                    draft[reject] = (draft[reject] + 1) % 248320
                verified = window.verify(draft)
                tokens = accept(draft, verified)
                assert tokens == reference[: reject or width], (n, width, reject)
                assert torch.equal(window.logits[: len(tokens)], torch.stack(logits[: len(tokens)])), (
                    n,
                    width,
                    reject,
                )
                window.commit(tokens)
                window.finish()
                for j in range(len(tokens), 8):
                    assert m.run(1).item() == reference[j]
                    assert torch.equal(m.buf["logits"], logits[j]), (n, width, reject, j)
                assert m.buf["history"][n + 3 : n + 11].tolist() == reference
                assert int(m.buf["position"][0]) == n + 8
                for name, t in slices(m.state, n, n + 8):
                    assert torch.equal(t.cpu(), expected[name]), (n, width, reject, name)
        print(n, "all logits, committed tokens, recurrent state and cache rows match", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--prefix-bank", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--points", type=int, nargs="+", choices=LENGTHS, default=[16, 2048, 8192, 786432])
    test(p.parse_args())
