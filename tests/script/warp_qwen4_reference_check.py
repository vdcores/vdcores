"""Compare the first disagreement on a shared history with unfused PyTorch equations."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory")
)
from qwen4.reference import reference
from qwen4.runtime import Decoder
from warp_qwen4_greedy import FACTORY, LENGTHS, fingerprint, load, prompts, read


def histories(model, policy):
    tok = Tokenizer.from_file(str(model / "tokenizer-compat/tokenizer.json"))
    texts = json.loads((FACTORY / "qwen4/holdout.json").read_text())
    sweep = prompts(model, LENGTHS)
    for suffix in ("holdout", "full-window"):
        report = read(FACTORY / f"results/inst-qwen4-network-{suffix}-h100.json.gz")
        w, v = report["warp"], report["vllm"]
        assert w["checkpoint"] == v["checkpoint"] == policy["checkpoint"]
        assert w["policy"] == policy["policy"]
        for i, (a, b) in enumerate(zip(w["results"], v["results"], strict=True)):
            if suffix == "full-window" and a["prompt"] > 1024:
                continue
            prompt = (
                sweep[a["prompt"]]
                if suffix == "full-window"
                else tok.encode(texts[i], add_special_tokens=False).ids
            )
            assert fingerprint(prompt) == a["prompt_sha256"] == b["prompt_sha256"]
            assert a["consistent"] and b["consistent"]
            left, right = a["tokens"], b["tokens"]
            # For a matched trajectory, inspect its last prediction.
            k = next(
                (j for j, (x, y) in enumerate(zip(left, right, strict=True)) if x != y),
                len(left) - 1,
            )
            yield prompt, left[:k], left[k], right[k]


@torch.inference_mode()
def check(args):
    policy = read(FACTORY / "results/inst-qwen4-network-h100.json.gz")
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    assert fingerprint(index) == policy["checkpoint"]
    cases = list(histories(args.model, policy))
    torch.set_num_threads(4)
    m = Decoder(load(args.model), 4096)
    m.install(policy["policy"][:1])
    report = dict(
        checkpoint=policy["checkpoint"],
        search=policy["validation"]["search"],
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        cases=[],
    )
    for prompt, common, wf, vllm in cases:
        ids = prompt + common
        m.reset(ids)
        m.run(len(ids))
        y = m.buf["logits"].float().flatten()
        assert int(y.argmax()) == wf
        state = {k: torch.zeros_like(t) for k, t in m.state.items()}
        for j in range(1, len(ids) + 1):
            z = reference(m, ids[:j], state).float().flatten()
        assert y.shape == z.shape == (248320,)
        assert torch.isfinite(y).all() and torch.isfinite(z).all()
        pt = int(z.argmax())
        indices = sorted({wf, vllm, pt})
        row = dict(
            prompt=len(prompt),
            prefix=len(common),
            history=fingerprint(ids),
            warp=wf,
            vllm=vllm,
            pytorch=pt,
            cosine=F.cosine_similarity(y, z, dim=0).item(),
            ids=indices,
            warp_logits=y[indices].tolist(),
            pytorch_logits=z[indices].tolist(),
        )
        print(row, flush=True)
        report["cases"].append(row)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    check(p.parse_args())
