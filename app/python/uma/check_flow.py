"""Dependency and normalized trajectory checks using upstream UMADecoder.forward."""

import torch
from uma.policy.masked_policy import UMADecoder

from .flow import prepare_flow


@torch.no_grad()
def main():
    torch.manual_seed(122)
    device = torch.device("cuda")
    dec = (
        UMADecoder(2, 2, [8], 64, 2, is_flow_matching=True, adaln_zero_init=False).eval().to(device)
    )
    batch, horizon, points, ctx = 2, 5, 3, 4

    def rand(*shape):
        return torch.randn(*shape, device=device)

    def flags(*shape):
        return rand(*shape) > 0

    def item(*shape):
        return {
            "token_data": rand(*shape),
            "pred_mask": flags(*shape[:-1]),
            "valid_mask": flags(*shape[:-1]),
        }

    obs = {
        "action": item(batch, horizon, 10),
        "flow": item(batch, horizon, points, 4),
        "action_mean": rand(batch, 9),
        "flow_mean": rand(batch, points, 3),
    }
    for mask in ("valid_mask", "pred_mask"):
        obs["flow"][mask][:, 0] = False
    obs["flow"]["valid_mask"][:, 2, 0] = False
    obs["flow"]["pred_mask"][:, 2, 0] = True
    context = (
        rand(batch, ctx, 64),
        torch.tensor([[-1000, 1, 2, -1000]] * batch, device=device),
        torch.tensor([[True, False, True, False], [False, True, False, True]], device=device),
    )
    live = horizon * (points + 2)
    snapshots = []
    for block in [*dec.layers_keypoint, *dec.layers_time]:
        attention = block.attention
        fn = attention.flex_attention_fn

        def capture(q, k, v, *, fn=fn, **kwargs):
            snapshots.append((k[:, :, live:].clone(), v[:, :, live:].clone(), k[:, :, 0].clone()))
            return fn(q, k, v, **kwargs)

        attention.flex_attention_fn = capture

    for isolated in (True, False):
        dec.isolate_context = isolated
        snapshots.clear()
        ref = obs.copy()
        t = torch.full((batch,), 0.375, device=device)
        for _ in range(3):
            field = dec(context, ref, t)
            for key in ("action", "flow"):
                item_ref = ref[key]
                ref[key] = dict(
                    item_ref,
                    token_data=torch.where(
                        item_ref["pred_mask"][..., None],
                        item_ref["token_data"] + 0.25 * field[key]["token_data"],
                        item_ref["token_data"],
                    ),
                )
            t += 0.25
        # Compare equal layers at step zero and step one. The first projects
        # the unchanged context inputs even when later layers mix both streams.
        pairs = list(zip(snapshots[:4], snapshots[4:8], strict=True))
        assert all(torch.equal(pairs[0][0][j], pairs[0][1][j]) for j in (0, 1))
        for j in (0, 1):
            equal = [torch.equal(a[j], b[j]) for a, b in pairs[1:]]
            assert all(equal) if isolated else not any(equal)
        assert not torch.equal(pairs[1][0][2], pairs[1][1][2]), "CLS keys depend on predictions"
        candidates = []
        for cache in (True, False):
            got, program = prepare_flow(dec, context, obs, 0.375, 4, cache_context=cache)
            program.launch()
            for key in ("action", "flow"):
                result = got[key]["token_data"]
                known = ~obs[key]["pred_mask"]
                assert torch.equal(result[known], obs[key]["token_data"][known])
                torch.testing.assert_close(result, ref[key]["token_data"], atol=0.002, rtol=0.002)
            candidates.append(got)
        for key in ("action", "flow"):
            torch.testing.assert_close(
                candidates[0][key]["token_data"],
                candidates[1][key]["token_data"],
                atol=0.0001,
                rtol=0.0001,
            )
        print(
            f"isolate_context={isolated}: K/V dependencies, masked history and three-step trajectory passed"
        )


if __name__ == "__main__":
    main()
