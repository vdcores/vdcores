"""Hopper regression for tail tiles, row strides, packed attention masks, and loop-carried reuse."""

import torch
from dae import runtime
from dae.row_tasks import RowProgram, RowTasks, TileMask
from torch.nn import functional as F


def check_philox_state(device):
    # Different seeds, nonzero bases, and a wrap from the action range to flow.
    seed = (1 << 64) - 1
    bases = torch.tensor([[seed, 20], [42, seed - 3]], dtype=torch.uint64, device=device)
    state = torch.empty((3, 4), dtype=torch.uint64, device=device)
    tasks = RowTasks()
    tasks._add("OP_PREPARE_PHILOX", (bases, None, state), [1, 3, 4, 12, 256, 8, 512, 4, 768])
    RowProgram(tasks.tasks).launch()
    assert state.tolist() == [[seed, 20, 12, 256], [42, seed - 3, 8, 512], [42, 4, 4, 768]]


def check_camera_planes(device):
    batch, rows, heads, channels = 2, 196, 2, 64
    qkv = torch.randn(3, batch, rows, heads * channels, device=device)
    tasks = RowTasks()
    results = []
    for packed in (False, True):
        q, k, v = qkv.unbind()
        if packed:
            # Each head has two aligned half planes, including the tail rows.
            storage = qkv.new_zeros(3, batch, heads, 224, channels)
            planes = storage.view(torch.float16).view(3, batch, heads, 2, 224, channels)
            src = qkv.view(3, batch, rows, heads, channels).transpose(2, 3)
            high = src.half()
            planes[:, :, :, 0, :rows] = high
            planes[:, :, :, 1, :rows] = ((src - high.float()) * 1024).half()
            q, k, v = storage.unbind()
        out = torch.empty_like(qkv[0])
        args = [batch, rows, heads, *q.stride()[:2], *k.stride()[:2],
                *v.stride()[:2], *out.stride()[:2], rows, 0, 3 if packed else 1, 32]
        tasks._add("OP_DENSE_ATTENTION_D64_F32", (q, k, v, out, None), args)
        results.append(out)
    RowProgram(tasks.tasks).launch()
    # The packed opcode emits scaled, SW128-swizzled 64x64 activation tiles
    # for the next projection. Compare just the valid rows of each head.
    r = torch.arange(batch * rows, device=device)[:, None]
    c = torch.arange(heads * channels, device=device)
    within = (r % 64) * 64 + c % 64
    offset = ((r // 64) * heads + c // 64) * 4096 + (within ^ ((within >> 3) & 56))
    actual = results[1].view(torch.float16).flatten()[offset]
    expected = (4 * results[0].view(batch * rows, -1)).half()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def main():
    torch.manual_seed(351)
    device = torch.device("cuda")
    if "OP_PREPARE_PHILOX" in runtime.supported_compute_ops:
        check_philox_state(device)
    if "OP_DENSE_ATTENTION_D64_F32" in runtime.supported_compute_ops:
        check_camera_planes(device)

    def rand(*shape):
        return torch.randn(shape, device=device)

    # Used/full bits must include partially occupied last tiles and empty interiors.
    panels = torch.zeros(2, 65, 145, device=device, dtype=torch.bool)
    panels[0, :64, :64] = True
    panels[0, 64, -1] = True
    panels[1, 63, 64] = True
    packed = TileMask(panels).panels.cpu()
    assert packed.tolist() == [[[1, 1], [4, 0]], [[2, 0], [0, 0]]]

    b, n, d = 2, 35, 64
    x = rand(b, n + 7, d)[:, 2 : 2 + n]
    saved = x.clone()
    query = torch.empty_like(x)
    weight = rand(d, d) * 0.05
    bias = rand(d) * 0.02
    norm = torch.nn.LayerNorm(d, device=device)
    mod = rand(4, d) * 0.1
    mask = rand(b, n) > 0.0
    edges = rand(b, n, n) > 0
    edges[0, 2] = False
    index = TileMask(edges)
    att = torch.empty_like(x)
    y = torch.empty_like(x)
    w_tail = rand(13, 23) * 0.03
    tail = torch.empty(b, n, 13, device=device)
    tasks = RowTasks()
    tasks.linear(x[:, :, :23], w_tail, None, tail, "relu")
    for _ in range(3):
        tasks.norm(x, y, norm, mask, mod[:2], mod[2:])
        tasks.linear(y, weight, bias, query, "gelu")
        tasks.attention(query, y, x, att, index)
        tasks.combine(x, att, x, mask, 0.2, -0.1)
    program = RowProgram(tasks.tasks, prefix=1, steps=3)
    for _ in range(2):
        x.copy_(saved)
        program.launch()
        ref = saved.clone()
        torch.testing.assert_close(
            tail, F.linear(ref[:, :, :23], w_tail).relu(), atol=0.0005, rtol=0.002
        )
        for _ in range(3):
            sel = mask.unsqueeze(-1)
            z = norm(ref) * (1 + torch.where(sel, mod[0], mod[2])) + torch.where(
                sel, mod[1], mod[3]
            )
            q = F.gelu(F.linear(z, weight, bias))

            def heads(a):
                return a.reshape(b, n, -1, 32).transpose(1, 2)

            a = F.scaled_dot_product_attention(
                heads(q), heads(z), heads(ref), attn_mask=edges[:, None]
            )
            ref += torch.where(sel, 0.2, -0.1) * a.transpose(1, 2).reshape_as(ref)
        torch.testing.assert_close(x, ref, atol=0.002, rtol=0.002)
    # Tiled TF32 path with an empty interior key tile, an empty query row,
    # batch-specific edges and a partial final tile.
    keys = rand(b, 137, d)
    values = rand(b, 137, d) * 0.2
    allowed = rand(b, n, 137) > 0
    allowed[:, :, 64:128] = False
    allowed[0, 0] = False
    tiled = RowTasks()
    tiled.attention(x, keys, values, att, TileMask(allowed), tf32=True)
    RowProgram(tiled.tasks).launch()

    def by_head(data):
        return data.unflatten(-1, (-1, 32)).transpose(1, 2)

    ref = F.scaled_dot_product_attention(
        by_head(x), by_head(keys), by_head(values), attn_mask=allowed[:, None]
    )
    torch.testing.assert_close(att, ref.transpose(1, 2).flatten(2), atol=0.002, rtol=0.002)
    assert torch.count_nonzero(att[0, 0]).item() == 0

    # The producer stores Q/K and transposed V in the panel layout read by WGMMA.
    for batches, rows, heads in ((2, 35, 2), (1, 141, 12), (1, 7, 2)):
        width = 32 * heads
        source = rand(batches, rows, width) * 0.13
        projection = rand(3 * width, width) * 0.08
        panels = source.new_full((batches, 3 * heads, (rows + 63) // 64, 2048), torch.nan)
        result = torch.empty_like(source)
        selected = rand(batches, rows, rows) > 0
        selected[:, 0] = False
        packed = RowTasks()
        packed.linear(source, projection, None, panels)
        packed.attention(*panels.chunk(3, dim=1), result, TileMask(selected), tf32=True)
        RowProgram(packed.tasks).launch()
        qkv = (source @ projection.T).view(batches, rows, 3, heads, 32).permute(2, 0, 3, 1, 4)
        expected = F.scaled_dot_product_attention(*qkv.unbind(), attn_mask=selected[:, None])
        torch.testing.assert_close(
            result, expected.transpose(1, 2).flatten(2), rtol=0.003, atol=0.002
        )

    velocity = 4 * rand(b, n, d)
    velocity[~mask] = torch.nan
    clipped = RowTasks()
    clipped.combine(x, velocity, y, mask, 0.25, value_clip=(-2.0, 2.0))
    RowProgram(clipped.tasks).launch()
    torch.testing.assert_close(y, torch.where(mask[..., None], x + 0.25 * velocity.clamp(-2, 2), x))
    if runtime.config.row_sm120:
        # Cross the 384-word shared cache and execute the tail of the same image.
        one = torch.ones(1, 1, 8, device=device)
        total = torch.zeros_like(one)
        long_image = RowTasks()
        for _ in range(400):
            long_image.combine(total, one, total)
        RowProgram(long_image.tasks).launch()
        torch.testing.assert_close(total, 400 * one, rtol=0, atol=0)

    print("Row VM matches PyTorch over two launches, three steps and two batch elements.")


if __name__ == "__main__":
    main()
