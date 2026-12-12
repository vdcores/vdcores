"""Regression tests for provenance-independent placement and actual CUDA handoffs."""

import argparse
import copy
from pathlib import Path

import torch
from inst_compiler import compile_program
from inst_composition_check import compile_case, graph
from inst_donors.fragments import gqa
from inst_evolve import save
from inst_fragments import Program, stages, vector_program
from inst_mapping import Instruction, compile_mapping, explore
from inst_runtime import CompiledProgram

MIXED = {"groups": [[[0, 0], [1, 1], [2, 0], [3, 1], [4, 1], [5, 0]]], "links": []}
SPLIT = [[[0, 0], [2, 0]], [[1, 0], [3, 1], [4, 1], [5, 0]]]


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected rejection")


def cover_check():
    """Compile identical machine programs from two different prior covers."""
    from inst_donors.fragments import bind, install
    from inst_generation import _attention_schedule, compile_llama
    from inst_ir import llama_program
    from inst_length import compile_regions

    config = {
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
        "rms_norm_eps": 1e-5,
        "num_hidden_layers": 16,
    }
    ir = llama_program(config, 1, 256)
    (region,) = compile_regions(ir["model"], 8448, "vecPipe64")[1]
    binding = bind(ir, 8448, region)
    region["mapping"] = explore(binding[0].graph, 8, seed=17041)[6]
    compiled, counts = [], []
    for publish in (True, False):
        plan = compile_llama(
            config, 1, 256, schedule_profile=_attention_schedule(config, "pdl_merge", publish)
        )
        counts.append(len(plan["macros"]))
        for m in plan["macros"]:
            if m["kind"] in ("rope", "attn_chunk", "attn_merge"):
                m["kind"] = "unknown"
        install(plan, binding, region)
        compiled.append([m for m in plan["macros"] if m["kind"] == "fragment"])
        assert all(
            e["from_macro"] <= e["to_macro"]
            for e in plan["transfers"]
            if e.get("from_macro") is not None and e.get("to_macro") is not None
        )
    assert counts[0] != counts[1] and compiled[0] == compiled[1] and len(compiled[0]) == 32


def checks():
    ir = graph()
    p, _ = vector_program(ir)
    annotated = copy.deepcopy(ir)
    for i, op in enumerate(annotated["instructions"]):
        op.update(source=f"unrelated/{i}", warp=i + 9, kernel=i % 2, role="other")
    other, _ = vector_program(annotated)
    assert other.graph == p.graph
    choices = explore(p.graph, 32, seed=17)
    assert choices == explore(other.graph, 32, seed=17)
    assert len({len(d["groups"]) for d in choices}) >= 3
    assert {"cuda", "pdl"} == {link for d in choices for link in d["links"]}
    plan = compile_mapping(p.graph, MIXED)
    assert plan["macros"][0]["sync"]
    assert {e["transport"] for e in plan["edges"]} == {"shared", "register"}
    assert compile_program(ir, mapping=MIXED)["mapping"] == plan
    for link in ("pdl", "cuda"):
        d = {"groups": SPLIT, "links": [link]}
        result = compile_mapping(p.graph, d)
        first, second = result["macros"]
        assert first["threads"] == 32 and second["threads"] == 64
        assert set(result["spill"]) == {0, 2}
        assert second["wait"] == 1 and second["acquire"] == (link == "pdl")
    rejects(lambda: compile_mapping(p.graph, MIXED, limit=128))
    for group in ([[0, 0]], [[0, 0], [0, 1]], [[2, 0], [0, 0]], [[0, 32]]):
        rejects(lambda group=group: compile_mapping(p.graph, {"groups": [group], "links": []}))
    collective = [Instruction((), 4, width=4), Instruction((0,), 0, width=4)]
    layout = compile_mapping(collective, {"groups": [[[0, 0], [1, 4]]], "links": []})
    assert layout["macros"][0]["threads"] == 256
    assert compile_mapping(
        [collective[0], Instruction((), 0, width=4, after=(0,))], {"groups": [[[0, 0], [1, 0]]], "links": []}
    )["macros"][0]["sync"] == [1]
    rejects(lambda: compile_mapping(collective, {"groups": [[[0, 1], [1, 4]]], "links": []}))
    ordered = [Instruction((), 0), Instruction((), 0, after=(0,)), Instruction((), 0, grid_after=(1,))]
    rejects(lambda: compile_mapping(ordered, {"groups": [[[0, 0], [1, 1], [2, 1]]], "links": []}))
    for choice in explore(ordered, 6):
        physical = compile_mapping(ordered, choice)
        assert len(physical["macros"]) > 1
    rejects(
        lambda: compile_mapping(
            [Instruction((), 4), Instruction((0,), 4, cadence="first")],
            {"groups": [[[0, 0], [1, 1]]], "links": []},
        )
    )
    rejects(lambda: compile_program(ir, strategy="cuda", mapping={"groups": SPLIT, "links": ["pdl"]}))
    cover_check()
    anon = gqa(8448, 64)
    before = explore(anon.graph, 16, seed=999)
    for d in before:
        placement = compile_mapping(anon.graph, d)
        assert len(placement["macros"]) >= 2
        assert all(
            len({anon.actions[i]["blocks"] for i, _ in macro["ops"]}) == 1 for macro in placement["macros"]
        )
    anon.actions.clear()
    assert before == explore(anon.graph, 16, seed=999)
    print("Anonymous mapping, transport, collective and ordering checks passed", flush=True)


def collective():
    """Move a fragment between two indivisible 128-thread instructions."""
    from inst_donors.lower import compile_many

    p = Program(["float*", "float*"], 2, "(void)lane;")
    src = p.add(
        "read",
        [],
        "float",
        100,
        """
        #pragma unroll
        for(int j=0;j<100;j++) RESULT.v[j]=p0[(128*blockIdx.x+rank)*100+j];
        """,
        width=4,
    )
    p.add(
        "write",
        [src],
        "float",
        0,
        """
        #pragma unroll
        for(int j=0;j<100;j++) p1[(128*blockIdx.x+rank)*100+j]=ARG0_.v[j];
        """,
        width=4,
    )
    d = {"groups": [[[0, 4], [1, 0]]], "links": []}
    macros, size, plan = stages(p, d, ["x", "y"], "$scratch")
    (m,) = macros
    m["id"] = 0
    assert not size and m["attrs"]["shared_bytes"] == 51200
    library = compile_many(macros, {}, 1, 1)
    x = torch.randn((2, 128, 100), device="cuda")
    y = torch.empty_like(x)
    library.run(m, {"x": x, "y": y}, torch.cuda.current_stream().cuda_stream)
    torch.testing.assert_close(x, y, atol=0, rtol=0)
    print("Two 128-thread instructions with 50 KiB shared memory exact", flush=True)
    return {"schedule": d, "layout": plan, "exact": True}


@torch.inference_mode()
def gpu(path):
    ir = graph()
    torch.manual_seed(73)
    bindings = {k: torch.randn(ir["values"][k]["shape"], dtype=torch.bfloat16, device="cuda") for k in "xz"}
    old = CompiledProgram(compile_case(ir, {}), bindings)
    old.capture()
    samples = {}
    for name, d in [
        ("mixed", MIXED),
        ("split", {"groups": SPLIT, "links": ["cuda"]}),
        ("overlap", {"groups": SPLIT, "links": ["pdl"]}),
        ("reordered", {"groups": [[[1, 0], [0, 1], [3, 0]], [[2, 2], [4, 1], [5, 0]]], "links": ["pdl"]}),
    ]:
        variant = CompiledProgram(compile_program(ir, mapping=d), bindings)
        variant.capture()
        for _ in range(8):
            for data in bindings.values():
                data.normal_()
            old.graph.replay()
            variant.graph.replay()
            torch.testing.assert_close(variant.outputs, old.outputs, atol=0, rtol=0)
        samples[name] = {"schedule": d, "captured": variant.captured_edges, "exact": True}
        print(name, "exact", flush=True)
    samples["collective"] = collective()
    save(path, samples)


@torch.inference_mode()
def decoder(model_path):
    from inst_generation import GenerationSession
    from inst_length_tune import rewind, variant
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    capacity = 8448
    choices = explore(gqa(capacity, 64).graph, 12, seed=17041)

    def policy(d):
        return {"dispatch": "graph", "regions": [[1, "vecPipe64"]], "mappings": {"vecPipe64": d}}

    # Start with a split program so the normal session constructor, scratch
    # allocation and transfer checks run before any graph is reused.
    root = GenerationSession(
        model, capacity, kv_policy=policy(choices[11]), attention_link="pdl_merge", replay_block=1
    )
    arms = [
        variant(root, "vecPipe64"),
        root,
        variant(root, policy(choices[0])),
        variant(root, policy(choices[8])),
        variant(root, policy(choices[10])),
    ]
    ids = torch.randint(32, 10000, (capacity,), generator=torch.Generator().manual_seed(19)).cuda()
    root.reset(ids)
    for start in (capacity - 3, 8191, 4095, 2047, 31, 0):
        for i, session in enumerate(arms):
            for tensor in session.cache.values():
                tensor[:, :, start : start + 3].fill_(float("nan"))
            rewind(session, start, ids[start : start + 1])
            tokens = session.decode(3, copy=True)
            logits = session.program.outputs["logits"]
            cache = torch.stack([t[:, :, start : start + 3] for t in session.cache.values()])
            if not i:
                expected = (tokens, logits.clone(), cache)
            else:
                torch.testing.assert_close((tokens, logits, cache), expected, atol=0, rtol=0)
        print(start, "tokens, logits and KV exact", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    checks()
    if args.gpu:
        gpu(args.gpu)
    if args.model:
        decoder(args.model)
