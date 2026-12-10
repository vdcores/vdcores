"""Independent partition, effect-edge and repeated CUDA-graph regression for warp SSA."""
from __future__ import annotations

import argparse
import copy
import ctypes
import ctypes.util
import gzip
import hashlib
import heapq
import json
import math
import random
import re
import subprocess
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from inst_compiler import compile_program
from inst_dependencies import dependencies
from inst_ir import llama_program, value

ROOT=Path(__file__).resolve().parent
MODEL=dict(hidden=2048,intermediate=8192,heads=32,kv_heads=8,head_dim=64,eps=1e-5,vocab=128256,layers=16)
MODES=("cuda","vdcores","live_queue")


def instruction(op,ins,outs):
    return dict(op=op,inputs=ins.split(),outputs=outs.split(),attrs={})


def edge(producer,consumer,kind,mapping,operand=None):
    item=dict(producer=producer,consumer=consumer,kind=kind,mapping=mapping)
    if operand is not None:item["value"]=operand
    return item


def lane_program(b,width,effects=()):
    ops=[instruction("silu","x","a"),
         instruction("mul","x z","b"),
         instruction("mul","a y","c"),
         instruction("residual_add","c a","d"),
         instruction("silu","b","e")]
    vals={n:value([b,width],role="input" if n in ("x","y","z") else "temp") for n in "xyzabcde"}
    return dict(version=1,batch=b,context=256,model=MODEL,values=vals,instructions=ops,
                outputs=dict(activation="a",summed="d",side="e"),dependencies=list(effects))


def sample_program(b,width):
    ops=[instruction("argmax.load_pair","logits","local"),instruction("argmax.warp_max","local","warp"),
         instruction("argmax.cta_max","warp","pairs"),instruction("argmax.merge","pairs","token")]
    vals=dict(logits=value([b,width],role="input"),token=value([b],"i64"))
    vals.update({n:value([],"i64",role="fragment") for n in ("local","warp","pairs")})
    return dict(version=1,batch=b,context=256,model=MODEL,values=vals,instructions=ops,
                outputs=dict(token="token"))


def transform(src,order,rename=True):
    result=copy.deepcopy(src)
    random_names=list(range(len(src["values"])))
    rng=random.Random(22583)
    rng.shuffle(random_names)
    ren={n:f"v{v:05x}" if rename else n for n,v in zip(src["values"],random_names)}
    vals={}
    for n,meta in result["values"].items():
        if "alias_of" in meta:meta["alias_of"]=ren[meta["alias_of"]]
        vals[ren[n]]=meta
    result["values"]=vals
    result["outputs"]={k:ren[n] for k,n in result["outputs"].items()}
    result["instructions"]=[result["instructions"][i] for i in order]
    for inst in result["instructions"]:
        for field in ("inputs","outputs"):inst[field]=[ren[n] for n in inst[field]]
        inst.pop("provenance",None)
        inst.pop("source_kernel",None)
    inv={old:new for new,old in enumerate(order)}
    for e in result.get("dependencies",()):
        e["producer"],e["consumer"]=inv[e["producer"]],inv[e["consumer"]]
        if e.get("value") in ren:e["value"]=ren[e["value"]]
    return result


def plan_signature(plan,order):
    # Macro ordering between unrelated regions is free. Compare the partition
    # and physical choices of the same semantic instruction identities.
    rows=[]
    for d in plan["decisions"]:
        shape=d["choice"]
        if shape.startswith("lane/"):
            _,transport,ops,cut=shape.split("/")
            shape="/".join(("lane",transport,",".join(sorted(ops.split(","))),cut))
            if transport=="vdcores":
                cut_at=int(cut.removeprefix("cut"))
                left=sorted(order[i] for i in sorted(d["instructions"])[:cut_at])
                shape+=":producer="+",".join(str(i) for i in left)
        rows.append((tuple(sorted(order[i] for i in d["instructions"])),shape))
    return sorted(rows)


def compiled(ir,strategy="auto"):
    return compile_program(ir,strategy=strategy,profiles=[])


def invariance(ir,order,strategy="auto",*,calibrated=False):
    tagged=copy.deepcopy(ir)
    for i,node in enumerate(tagged["instructions"]):
        node["provenance"]={"donor":f"arbitrary_{17*i%13}","position":i}
        node["source_kernel"]=f"fake_{i%7}"
    def compile_variant(program):
        return compile_program(program, strategy=strategy, profiles=None if calibrated else [])
    base=compile_variant(tagged)
    same=compile_variant(transform(tagged,list(range(len(order)))))
    alternate=compile_variant(transform(tagged,order))
    signature=plan_signature(base,range(len(order)))
    for name,new,ids in (("renamed",same,range(len(order))),("permuted",alternate,order)):
        other=plan_signature(new,ids)
        if signature!=other or not math.isclose(base["estimated_us"],new["estimated_us"],rel_tol=1e-12,abs_tol=1e-9):
            removed=sorted(set(signature)-set(other))
            added=sorted(set(other)-set(signature))
            raise AssertionError(f"{strategy} {name} partition differs: baseline cost {base['estimated_us']}, new {new['estimated_us']}, "
                                 f"lost {removed[:4]}, gained {added[:4]}")
    return dict(instructions=len(order),moved=sum(i!=v for i,v in enumerate(order)),macros=len(base["macros"]),
                estimated_us=base["estimated_us"],candidate_count=base["candidate_count"],
                partition_sha256=hashlib.sha256(json.dumps(signature).encode()).hexdigest())


def independent_swaps(ir):
    deps={(e["producer"],e["consumer"]) for e in dependencies(ir)}
    order=list(range(len(ir["instructions"])))
    i=0
    while i+1<len(order):
        if (i,i+1) not in deps and (i+1,i) not in deps:
            order[i],order[i+1]=order[i+1],order[i]
            i+=2
        else:i+=1
    return order


def scattered_order(ir):
    # A seeded random topological tie-break interleaves instructions from
    # previously distant projections while preserving every dependency.
    n=len(ir["instructions"])
    children=[set() for _ in range(n)]
    parents=[set() for _ in range(n)]
    for e in dependencies(ir):
        u,v=e["producer"],e["consumer"]
        parents[v].add(u)
        children[u].add(v)
    rng=random.Random(142)
    ready=[(rng.random(),i) for i,ps in enumerate(parents) if not ps]
    heapq.heapify(ready)
    order=[]
    while ready:
        _,i=heapq.heappop(ready)
        order.append(i)
        for j in sorted(children[i]):
            parents[j].remove(i)
            if not parents[j]:heapq.heappush(ready,(rng.random(),j))
    assert len(order)==n
    return order


def cpu_checks(configs):
    results={}
    for name,path in configs:
        cfg=json.loads(path.read_text())
        program=llama_program(cfg,3,256)
        order=independent_swaps(program)
        results[name]=dict(config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           **invariance(program,order))
        shuffled=scattered_order(program)
        results[name+"/scattered"]=invariance(program,shuffled)
        results[name+"/scattered_measured"]=invariance(program,shuffled,calibrated=True)
        single = llama_program(cfg,1,256)
        results[name+"/single_measured"]=invariance(single,scattered_order(single),calibrated=True)
    # The left branch spans indices [0,2,3], enclosing an unrelated donor
    # action whose independent consumer is selected in a different region.
    base=lane_program(3,2056)
    for mode in MODES:
        results["noncontiguous/"+mode]=invariance(base,[1,4,0,2,3],mode)
        p=compiled(base,mode)
        assert any(max(d["instructions"])-min(d["instructions"])+1>len(d["instructions"]) for d in p["decisions"])
    for e in (edge(0,1,"data","same_tile","ticket.0"),edge(0,1,"execute_after","same_tile"),
              edge(0,1,"data","whole_grid","ticket.0"),edge(0,1,"data","broadcast","ticket.0"),
              edge(0,1,"data","gather","ticket.0"),edge(0,1,"data","reduction","ticket.0"),
              edge(0,2,"data","same_tile","a")):
        ir=lane_program(3,2056,[e])
        # Preserve explicit A->B while moving the independent C/D body
        # between the two branches.
        for mode in MODES:
            name="/".join((e["kind"],e["mapping"],e.get("value","implicit"),mode))
            inv=invariance(ir,[0,2,3,1,4],mode)
            plan=compiled(ir,mode)
            effects=[t for t in plan["transfers"] if t["explicit"]]
            assert len(effects)==1
            record=effects[0]
            assert record["kind"]=="data" and record["mapping"]==e["mapping"]
            assert record["payload"]==("tensor" if e.get("value")=="a" else "completion")
            assert record["operand"]==e.get("value","$completed.0") and record.get("storage")
            assert record["producer"]==e["producer"] and record["consumer"]==e["consumer"]
            if e["mapping"]!="same_tile":
                assert record["from_macro"]<record["to_macro"] and record["transport"]=="cuda"
            else:
                assert record["from_macro"]==record["to_macro"]
            results[name]=dict(**inv,effect=record)
    dead=lane_program(3,2056,[edge(3,1,"data","whole_grid","complete.left")])
    dead["outputs"]={"side":"e"}
    for mode in MODES:
        plan=compiled(dead,mode)
        publish=[m for m in plan["macros"] if not m["outputs"] and m["attrs"].get("publish_tokens")]
        assert len(publish)==1 and len(publish[0]["insts"])==3
        rec=next(t for t in plan["transfers"] if t["explicit"])
        assert rec["from_macro"]==publish[0]["id"] and rec["storage"]=="cuda_dependency"
        results["zero_numeric_liveouts/"+mode]=dict(publish=publish[0]["attrs"],token=rec)
    for kind in ("tile","execute_after"):
        bad=lane_program(3,2056,[edge(3,0,kind,"same_tile")])
        try:compiled(bad)
        except ValueError as ex:
            assert "yclic" in str(ex)
        else:raise AssertionError("An explicit edge closed a directed cycle")
    return results


def graph_counts(g):
    rt=ctypes.CDLL(ctypes.util.find_library("cudart"))
    result={}
    for name in ("cudaGraphGetNodes","cudaGraphGetEdges"):
        count=ctypes.c_size_t()
        fn=getattr(rt,name)
        params=([ctypes.c_void_p]*2 if name.endswith("Nodes") else [ctypes.c_void_p]*4)+[ctypes.POINTER(ctypes.c_size_t)]
        fn.argtypes=params
        err=fn(g.raw_cuda_graph(),*([None]*(len(params)-2)),ctypes.byref(count))
        if err:raise RuntimeError(f"{name} CUDA error {err}")
        result[name]=count.value
    count=ctypes.c_size_t(result["cudaGraphGetEdges"])
    if count.value:
        sources=(ctypes.c_void_p*count.value)()
        dests=(ctypes.c_void_p*count.value)()
        data=((ctypes.c_ubyte*8)*count.value)()
        err=rt.cudaGraphGetEdges(g.raw_cuda_graph(),sources,dests,data,ctypes.byref(count))
        if err:raise RuntimeError(f"CUDA graph typed edge query returned {err}")
        result["programmatic"]=sum(record[0]==1 and record[2]==1 for record in data)
    else:result["programmatic"]=0
    return result


def capture(fun,chain):
    fun()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g):
        for _ in range(chain):fun()
    return g


def bind_graph(plan,ins,chain):
    from inst_runtime import CompiledProgram
    runner=CompiledProgram(plan,ins)
    runner.capture()
    return capture(runner.execute,chain),runner.outputs,runner


def events(graphs,replays,rounds,chain):
    rng=random.Random(712)
    times={k:[] for k in graphs}
    for g in graphs.values():
        for _ in range(3):g.replay()
    torch.cuda.synchronize()
    for _ in range(rounds):
        order=list(graphs)
        rng.shuffle(order)
        for k in order:
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(replays):graphs[k].replay()
            b.record();b.synchronize()
            times[k].append(a.elapsed_time(b)*1000/(replays*chain))
    return times


def completion_sass(runner,consumer):
    if consumer:
        m=next(m for m in runner.macros if m["attrs"].get("await_sources"))
    else:
        m=next(m for m in runner.macros if not m["outputs"])
    donor=m["kind"]=="pointwise"
    lib=runner.libraries["donor" if donor else "lane"]
    if donor:
        path,symbol=lib.so,lib.symbols[m["id"]]
    else:
        path=lib.path
        symbol=lib.fns[m["id"]].__name__.replace("launch_","run_")
    sass=subprocess.check_output(["cuobjdump","--dump-sass",str(path)],text=True)
    functions=re.findall(r"Function : (\S+)\n(.*?)(?=\n\s*Function :|\Z)",sass,re.S)
    section=next(body for name,body in functions if re.search(re.escape(symbol)+r"(?=P|v|$)",name))
    instrs=("LDG","MUFU.EX2","HMUL2","HADD2","STS","LDS","WARPSYNC","BAR","SYNCS")
    counts={n:len(re.findall(r"\b"+re.escape(n)+r"\b",section)) for n in instrs}
    if consumer:
        if not counts["STS"] or not counts["LDS"]:
            raise AssertionError(f"Missing materialized local token handoff: {counts}")
    elif counts["LDG"]<2 or any(not counts[n] for n in ("MUFU.EX2","HMUL2","HADD2","STS")):
        raise AssertionError(f"Order-only producer lost arithmetic before publication: {counts}")
    return dict(function=symbol,elf_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),op_counts=counts)


@torch.inference_mode()
def run_gpu(ir,kind,args):
    b=ir["batch"]
    width=next(v["shape"][1] for v in ir["values"].values() if v["role"]=="input")
    modes=("cuda","atomic","live_queue") if kind=="sample" else MODES
    inp={n:torch.randn(v["shape"],device="cuda",dtype=torch.bfloat16)
         for n,v in ir["values"].items() if v["role"]=="input"}
    plans={mode:compiled(ir,mode) for mode in modes}
    setups={mode:bind_graph(plan,inp,args.chain) for mode,plan in plans.items()}
    graphs={m:s[0] for m,s in setups.items()}
    original={}
    if kind=="sample":
        original["token"]=torch.empty(b,dtype=torch.int64,device="cuda")
        def prod():torch.argmax(inp["logits"],dim=-1,out=original["token"])
    else:
        x,y,z=[inp[k] for k in "xyz"]
        a,bb,c,d,e=[torch.empty_like(x) for _ in range(5)]
        original={k:v for k,v in dict(activation=a,summed=d,side=e).items() if k in ir["outputs"]}
        def prod():
            torch.ops.aten.silu.out(x,out=a)
            torch.mul(x,z,out=bb)
            torch.mul(a,y,out=c)
            torch.add(c,a,out=d)
            torch.ops.aten.silu.out(bb,out=e)
    graphs["production"]=capture(prod,args.chain)
    samples=[]
    for rep in range(args.checks):
        # Every replay sees changed inputs; catches counters and stale slots
        # accidentally surviving two identical graph replays.
        for t in inp.values():t.normal_()
        if kind=="sample":
            x=inp["logits"]
            x[0,0]=50;x[0,-1]=50
            if b>1:
                x[1,-1]=float("nan");x[1,1025]=float("nan")
            if b>2:
                x[2].fill_(-float("inf"))
                x[2,-1]=-0.;x[2,-2]=0.
            if b>3:x[3,-1]=100
        graphs["production"].replay()
        for m in modes:
            for out in setups[m][1].values():out.fill_(177)
            if rep%2==0:
                graphs[m].replay()
            else:
                setups[m][2].run()
            for n,expected in original.items():
                torch.testing.assert_close(setups[m][1][n],expected,rtol=0,atol=0)
        if rep==args.checks-1:
            samples={n:hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                     for n,t in original.items()}
    times=events(graphs,args.replays,args.rounds,args.chain)
    verification={}
    if kind=="lane" and set(ir["outputs"])=={"side"}:
        verification={m:completion_sass(setups[m][2],False) for m in modes}
    elif kind=="lane" and any(e["mapping"]=="same_tile" for e in ir.get("dependencies",())):
        verification={m:completion_sass(setups[m][2],True) for m in modes}
    return dict(batch=b,width=width,kind=kind,completion_sass=verification,output_hashes=samples,checks=args.checks,
                graph_nodes_edges={n:graph_counts(g) for n,g in graphs.items()},
                public_capture={n:graph_counts(item[2].graph) for n,item in setups.items()},
                plans={n:[{k:m[k] for k in ("kind","attrs","incoming")} for m in p["macros"]] for n,p in plans.items()},
                samples_us=times,median_us={k:statistics.median(v) for k,v in times.items()})


@torch.inference_mode()
def pdl_graphs(args):
    from inst_runtime import CompiledProgram
    b,width=3,2056
    vals={n:value([b,width],role="input" if n in "xy" else "temp") for n in "xyab"}
    ir=dict(version=1,batch=b,context=1,model={},values=vals,outputs={"y":"b"},
            instructions=[instruction("silu","x","a"),instruction("mul","a y","b")])
    prices={"lane/cuda/silu/cut0":.1,"lane/cuda/mul/cut0":.1,"lane/cuda/mul/cut0/pdl":.01}
    inp={k:torch.randn(b,width,dtype=torch.bfloat16,device="cuda") for k in ("x","y")}
    cases={}
    graphs={}
    owners=[]
    for key,mapping in (("pdl","same_tile"),("whole_grid","whole_grid")):
        prog=copy.deepcopy(ir)
        prog["dependencies"]=[edge(0,1,"data",mapping,"completion")]
        pl=compile_program(prog,costs=prices,strategy="pdl",profiles=[])
        assert len(pl["macros"])==2
        tr=next(t for t in pl["transfers"] if t["explicit"])
        expected="pdl" if mapping=="same_tile" else "cuda"
        assert tr["transport"]==expected and tr["kind"]=="data"
        runner=CompiledProgram(pl,inp)
        owners.append(runner)
        runner.capture()
        graph_counts1=graph_counts(runner.graph)
        assert graph_counts1["programmatic"]==int(key=="pdl"),graph_counts1
        for _ in range(args.checks):
            inp["x"].normal_();inp["y"].normal_()
            expected_values=F.silu(inp["x"])*inp["y"]
            torch.testing.assert_close(runner.run()["y"],expected_values,rtol=0,atol=0)
        graphs[key]=capture(runner.execute,args.chain)
        cases[key]=dict(graph=graph_counts1,transfer=tr,checks=args.checks)
    times=events(graphs,args.replays,args.rounds,args.chain)
    return dict(cases=cases,samples_us=times,median_us={n:statistics.median(v) for n,v in times.items()})


def config_paths(specs):
    if specs:return [(p.parent.name,p) for p in specs]
    hub=Path.home()/".cache/huggingface/hub"
    out=[]
    for size,repo in (("llama1b","models--unsloth--Llama-3.2-1B-Instruct"),("llama8b","models--unsloth--Meta-Llama-3.1-8B-Instruct")):
        paths=sorted((hub/repo/"snapshots").glob("*/config.json"))
        if not paths:raise FileNotFoundError(f"Pass --config for {repo}")
        out.append((size,paths[-1]))
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdl-only",action="store_true")
    ap.add_argument("--cpu",action="store_true")
    ap.add_argument("--config",type=Path,action="append")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--chain",type=int,default=16)
    ap.add_argument("--rounds",type=int,default=11)
    ap.add_argument("--replays",type=int,default=4)
    ap.add_argument("--checks",type=int,default=12)
    args=ap.parse_args()
    results={} if args.pdl_only else dict(cpu=cpu_checks(config_paths(args.config)))
    if not args.cpu:
        torch.manual_seed(2406)
        results.update(uuid=str(torch.cuda.get_device_properties(0).uuid),gpu=torch.cuda.get_device_name(),
                       torch=torch.__version__,seed=2406,rounds=args.rounds,chain=args.chain,replays=args.replays,gpu_cases={})
        results["pdl"]=pdl_graphs(args)
        for b,width in (() if args.pdl_only else ((3,2056),(8,32776))):
            for count,edge_list in (("none",[]),("tile",[edge(0,1,"data","same_tile","ticket.0")]),
                                    ("ordered",[edge(0,1,"execute_after","same_tile")]),
                                    ("grid",[edge(0,1,"data","whole_grid","ticket.0")])):
                results["gpu_cases"][f"lane/{b}/{width}/{count}"]=run_gpu(lane_program(b,width,edge_list),"lane",args)
        if not args.pdl_only:
            dead=lane_program(3,2056,[edge(3,1,"data","whole_grid","complete.left")])
            dead["outputs"]={"side":"e"}
            results["gpu_cases"]["lane/3/2056/no_numeric_liveouts"]=run_gpu(dead,"lane",args)
            for b,width in ((3,2051),(8,128267)):
                results["gpu_cases"][f"sampling/{b}/{width}"]=run_gpu(sample_program(b,width),"sample",args)
    data=(json.dumps(results,indent=2)+"\n").encode()
    args.output.write_bytes(gzip.compress(data,mtime=0) if args.output.suffix==".gz" else data)
