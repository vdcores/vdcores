"""Qwen4 SSA to lane fragments. These bindings specify arithmetic and addresses only.

Each independent tile is generated from typed input ports. There are no
block or warp numbers, scheduling hints or producer roles in a binding.
"""

from . import packets
from .streams import Tile


def project(hw, pc, ports, *, packet=False, band=110, read=0, fix=1, inject=False):
    """Split immutable reads, decode, activation, sequential products and each reduction."""
    rows, k = ports[0].shape
    if k not in (256, 512, 2048, 4096, 8192) or packet and k not in (2048, 4096):
        raise ValueError("Unsupported dot layout")
    parts = {8192: 8, 4096: 2}.get(k, 1)
    n = k // parts // 256
    if inject and k != 4096:
        raise ValueError("Expected the four-stream epilogue")
    tile = Tile(rows, ports, hw)
    add = tile.add
    totals = []
    for part in range(parts):
        if packet:
            if read not in range(4) or fix not in range(3):
                raise ValueError("Invalid packet access")
            # The two independent packets provide alternating K slices.
            streams = []
            for j in range(2):
                ptr = f"a.get<uint4>({len(ports) - 2})+((row*{parts}+{part})*2+{j})*96+lane"
                loads = [
                    (
                        f"__ldcg(ptr+{t})"
                        if read == 3
                        else f"weight_packet<{read}>(ptr+{t})"
                    )
                    for t in (0, 32, 64)
                ]
                streams.append(
                    add(
                        pc,
                        "packed_packet::Quartet",
                        f"auto ptr={ptr}; RESULT={{{','.join(loads)}}};",
                        lsu=3,
                        issue=4,
                        traffic=1536,
                        latency=hw.dram,
                    )
                )
        acc = None
        for j in range(n):
            offset = part * (k // parts) + 256 * j
            if packet:
                v = add(
                    pc,
                    "uint4",
                    f"RESULT=repair::restore_fragment<{fix},{packets.constant(band)}u>(@0,a.get<uint4>({len(ports) - 1}),{j // 2});",
                    (streams[j % 2],),
                    alu=12,
                    lsu=1,
                    issue=16,
                    latency=29,
                    tmp=5,
                )
            else:
                v = add(
                    pc,
                    "uint4",
                    f"RESULT=load(a.get(0)+row*{k}+{offset}+lane*8);",
                    lsu=1,
                    traffic=512,
                    latency=hw.dram,
                    address=f"a.get(0)+row*{k}+{offset}+lane*8",
                )
            x = add(
                pc + 1,
                "uint4",
                f"RESULT=load(a.get(1)+{offset}+lane*8);",
                lsu=1,
                cache=512,
                latency=hw.hit,
                acquire=True,
                address=f"a.get(1)+{offset}+lane*8",
            )
            acc = add(
                pc + 1,
                "float",
                "RESULT=" + ("@2" if acc is not None else "0.f") + "+dot8(@0,@1);",
                (v, x) if acc is None else (v, x, acc),
                fp32=10,
                alu=16,
                issue=26,
                tmp=8,
                latency=24,
            )
        totals.append(
            add(
                pc + 2,
                "float",
                "RESULT=sum(@0);",
                (acc,),
                shuffle=5,
                fp32=5,
                issue=10,
                latency=38,
            )
        )
    total = totals[0]
    for t in totals[1:]:
        total = add(pc + 2, "float", "RESULT=@0+@1;", (total, t), fp32=1, latency=4)
    if inject:
        y = add(pc + 3, "float", "RESULT=b(@0);", (total,), alu=2, latency=5)
        old = add(
            pc + 4,
            "float",
            "RESULT=lane<4?float(a.get(3)[row+lane*2048]):0.f;",
            lsu=1,
            cache=128,
            latency=hw.hit,
            acquire=True,
        )
        scale = add(
            pc + 4,
            "float",
            "RESULT=lane<4?float(a.get(4)[256+lane]):0.f;",
            lsu=1,
            cache=32,
            latency=hw.hit,
            acquire=True,
        )
        add(
            pc + 4,
            "",
            "if(lane<4)a.get(3)[row+lane*2048]=B(@1+b(@0*@2));",
            (y, old, scale),
            lsu=1,
            traffic=8,
            fp32=3,
        )
    else:
        add(pc + 3, "", "if(!lane)a.get(2)[row]=B(@0);", (total,), lsu=1, traffic=2)
    return tile


def expert(hw, pc, ports, *, groups):
    """Expose all m16n8k32 operations and keep each dot product in its original order."""
    if groups not in (4, 16):
        raise ValueError("Invalid K geometry")
    up = groups == 16
    rows = 1024 if up else 2048
    tiles = rows // 16
    t = Tile(tiles * 8, ports, hw)
    add = t.add
    batch = f"(row/{tiles})"
    e = add(
        pc,
        "int",
        f"RESULT=a.get<int>(4)[{batch}];",
        cache=32,
        lsu=1,
        latency=hw.hit,
        acquire=True,
    )
    prev = None
    for g in range(groups):
        off = g if up else f"({batch}*{groups}+{g})"
        acc = None
        for r in range(4):
            weight = add(
                pc + 1,
                "uint4",
                f"RESULT=a.get<uint4>(0)[((@0*{tiles}+row%{tiles})*{groups}+{g})*128+{r * 32}+lane];",
                (e,),
                lsu=1,
                traffic=512,
                latency=hw.dram,
                address=f"a.get<uint4>(0)+((@0*{tiles}+row%{tiles})*{groups}+{g})*128+{r * 32}+lane",
            )
            data = add(
                pc + 2,
                "uint2",
                f"auto x=a.get<U>(2)+{off}*32+{8 * r}+lane%4;RESULT=make_uint2(x[0],x[4]);",
                acquire=True,
                lsu=2,
                cache=32,
                latency=hw.hit,
            )
            acc = add(
                pc + 2,
                "WarpDot",
                ("RESULT=@2;" if acc is not None else "")
                + "RESULT.step(@0,@1.x,@1.y);",
                (weight, data) if acc is None else (weight, data, acc),
                tensor=1,
                issue=1,
                latency=16,
            )
        scale = add(
            pc + 3,
            "float",
            f"RESULT=a.get<float>(1)[(@0*{tiles // 8}+row%{tiles}/8)*{groups}+{g}]*a.get<float>(3)[{off}];",
            (e,),
            lsu=2,
            fp32=1,
            cache=64,
            latency=hw.hit,
            acquire=True,
        )
        part = add(
            pc + 3,
            "float2",
            "RESULT=make_float2(__fmul_rn(@0.u,@1),__fmul_rn(@0.z,@1));",
            (acc, scale),
            fp32=2,
            latency=5,
        )
        prev = add(
            pc + 4,
            "float2",
            "RESULT=make_float2(@0.x+@1.x,@0.y+@1.y);"
            if prev is not None
            else "RESULT=@0;",
            (prev, part) if prev is not None else (part,),
            fp32=2,
            latency=4,
        )
    add(
        pc + 5,
        "",
        "if(!(lane%4)){auto dst=a.get(5)+row*16+lane/4;dst[0]=B(@0.x);dst[8]=B(@0.y);}",
        (prev,),
        lsu=2,
        traffic=32,
    )
    return t


def embedding(hw, pc, ports):
    t = Tile(64, ports, hw)
    add = t.add
    pos = add(
        pc,
        "int",
        "RESULT=*a.get<int>(1);",
        acquire=True,
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    tok = add(
        pc,
        "int",
        "RESULT=a.get<int>(0)[@0+2];",
        (pos,),
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    embed = add(
        pc,
        "float",
        "RESULT=float(a.get(2)[@0*2048+row*32+lane]);",
        (tok,),
        lsu=1,
        traffic=64,
        latency=hw.dram,
    )
    add(
        pc,
        "",
        "for(int i=0;i<4;i++)a.get(3)[i*2048+row*32+lane]=B(@0);",
        (embed,),
        lsu=4,
        traffic=256,
    )
    key = add(
        pc + 1,
        "L",
        """
    auto hist=a.get<int>(0);
    auto meta=a.get<L>(4);
    int head=row/4, prev=hist[@0+1],prev2=prev==248044?248044:hist[@0];
    L h=(@1*meta[0])^(prev*meta[1]);
    if(head>=8)h^=prev2*meta[2];
    RESULT=h%meta[3+head]+meta[19+head];""",
        (pos, tok),
        lsu=7,
        alu=80,
        issue=90,
        tmp=16,
        cache=192,
        latency=hw.hit + 90,
    )
    add(
        pc + 2,
        "",
        """int i=row*32+lane;
    auto table=a.get<__nv_fp8_e4m3>(5);
    a.get(7)[i]=B(float(table[@0*128+i%128])*float(*a.get(6)));""",
        (key,),
        lsu=3,
        traffic=96,
        fp32=4,
        latency=hw.dram,
    )
    return t


def gated(hw, pc, ports):
    t = Tile(32, ports, hw)
    add = t.add
    values = []
    squares = None
    for j in range(4):
        at = f"row*128+lane+{32 * j}"
        x = add(
            pc,
            "float",
            f"RESULT=float(a.get(0)[{at}]);",
            acquire=True,
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        squares = add(
            pc,
            "float",
            "RESULT=" + ("@1" if squares is not None else "0.f") + "+sq(@0);",
            (x, squares) if squares is not None else (x,),
            fp32=1,
            latency=4,
        )
        w = add(
            pc + 1,
            "float",
            f"RESULT=float(a.get(1)[lane+{32 * j}]);",
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        g = add(
            pc + 1,
            "float",
            f"RESULT=sig(float(a.get(2)[8192+{at}]));",
            lsu=1,
            cache=64,
            sfu=2,
            latency=hw.hit + 14,
        )
        values.append((x, w, g))
    norm = add(
        pc,
        "float",
        "RESULT=rsqrtf(sum(@0)/128+1.e-6f);",
        (squares,),
        shuffle=5,
        fp32=7,
        sfu=1,
        latency=52,
    )
    for j, args in enumerate(values):
        add(
            pc + 1,
            "",
            f"a.get(3)[row*128+lane+{32 * j}]=B(b(b(@3*@0)*@1)*@2);",
            (*args, norm),
            fp32=3,
            alu=5,
            lsu=1,
            traffic=64,
        )
    return t


def delta(hw, pc, ports):
    """One state row. The two consumers of the update can issue independently."""
    t = Tile(4096, ports, hw)
    add = t.add
    previous = add(
        pc,
        "float4",
        "RESULT=a.get<float4>(0)[row*32+lane];",
        lsu=1,
        traffic=512,
        latency=hw.dram,
        address="a.get<float4>(0)+row*32+lane",
    )
    g = add(
        pc + 1,
        "float",
        "RESULT=a.get<float>(2)[row/128];",
        acquire=True,
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    # Keep the rounded decayed value available to both consumers.
    decay = add(
        pc + 1,
        "float4",
        "RESULT=make_float4("
        + ",".join(f"__fmul_rn(@0.{axis},@1)" for axis in "xyzw")
        + ");",
        (previous, g),
        fp32=4,
        issue=4,
        latency=6,
    )
    k = add(
        pc + 2,
        "float4",
        "RESULT=a.get<float4>(1)[(16+row/256)*32+lane];",
        acquire=True,
        lsu=1,
        cache=512,
        latency=hw.hit,
    )
    dot = "RESULT=sum(@0.x*@1.x+@0.y*@1.y+@0.z*@1.z+@0.w*@1.w);"
    s = add(pc + 2, "float", dot, (decay, k), fp32=9, shuffle=5, issue=14, latency=60)
    data = add(
        pc + 3,
        "float",
        "RESULT=a.get<float>(1)[4096+row];",
        acquire=True,
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    beta = add(
        pc + 3,
        "float",
        "RESULT=a.get<float>(2)[32+row/128];",
        acquire=True,
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    diff = add(
        pc + 3,
        "float",
        "RESULT=__fmul_rn(@0-@1,@2);",
        (data, s, beta),
        fp32=2,
        latency=8,
    )
    u = add(
        pc + 3,
        "float4",
        "RESULT=make_float4("
        + ",".join(f"fmaf(@0.{axis},@1,@2.{axis})" for axis in "xyzw")
        + ");",
        (k, diff, decay),
        fp32=4,
        issue=4,
        latency=6,
    )
    add(pc + 4, "", "a.get<float4>(0)[row*32+lane]=@0;", (u,), lsu=1, traffic=512)
    q = add(
        pc + 5,
        "float4",
        "RESULT=a.get<float4>(1)[row/256*32+lane];",
        acquire=True,
        lsu=1,
        cache=512,
        latency=hw.hit,
    )
    r = add(pc + 5, "float", dot, (u, q), fp32=9, shuffle=5, issue=14, latency=60)
    add(pc + 5, "", "if(!lane)a.get(3)[row]=B(@0);", (r,), lsu=1, cache=32)
    return t


def quantize(hw, pc, ports):
    pair = ports[0].numel() == 8192
    t = Tile(32 if pair else 16, ports, hw)
    add = t.add
    values = []
    peak = None
    for j in range(4):
        i = f"row*128+lane*4+{j}"
        if pair:
            i = f"row/4*1024+row%4*128+lane*4+{j}"
        x = add(
            pc,
            "float",
            f"RESULT=float(a.get(0)[{i}]);",
            acquire=True,
            cache=128,
            lsu=1,
            latency=hw.hit,
        )
        if pair:
            y = add(
                pc,
                "float",
                f"RESULT=float(a.get(0)[512+{i}]);",
                acquire=True,
                cache=128,
                lsu=1,
                latency=hw.hit,
            )
            x = add(
                pc,
                "float",
                "RESULT=b(b(silu(@0))*@1);",
                (x, y),
                fp32=4,
                sfu=2,
                latency=24,
            )
        values.append(x)
        peak = add(
            pc + int(pair),
            "float",
            "RESULT=fmaxf(fabsf(@0)," + ("1.e-10f" if peak is None else "@1") + ");",
            (x,) if peak is None else (x, peak),
            fp32=2,
            latency=4,
        )
    for i in (16, 8, 4, 2, 1):
        peak = add(
            pc + int(pair),
            "float",
            f"RESULT=fmaxf(@0,__shfl_xor_sync(~0u,@0,{i}));",
            (peak,),
            fp32=1,
            shuffle=1,
            latency=8,
        )
    sc = add(
        pc + int(pair) + 1,
        "float",
        "RESULT=@0*(1.f/448.f);",
        (peak,),
        fp32=1,
        latency=4,
    )
    add(
        pc + int(pair) + 1,
        "",
        "if(!lane)a.get<float>(2)[row]=@0;",
        (sc,),
        lsu=1,
        cache=32,
    )
    word = add(
        pc + int(pair) + 2,
        "unsigned",
        "RESULT="
        + "|".join(
            f"(U(__nv_cvt_float_to_fp8(@{j}/@4,__NV_SATFINITE,__NV_E4M3))<<{8 * j})"
            for j in range(4)
        )
        + ";",
        (*values, sc),
        sfu=1,
        fp32=4,
        alu=8,
        issue=16,
        latency=26,
    )
    add(
        pc + int(pair) + 2,
        "",
        "a.get<U>(1)[row*32+lane]=@0;",
        (word,),
        lsu=1,
        cache=128,
    )
    return t


def pointwise(hw, pc, ports):
    """One SSA output vector from four independently available vector pairs."""
    t = Tile(64, ports, hw)
    add = t.add
    acc = None
    for i in range(4):
        x = add(
            pc,
            "float",
            f"RESULT=float(a.get(1)[{i}*2048+row*32+lane]);",
            acquire=True,
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        w = add(
            pc,
            "float",
            f"RESULT=float(a.get(0)[{i}*2048+row*32+lane]);",
            acquire=True,
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        y = add(pc, "float", "RESULT=b(sig(@0));", (w,), sfu=2, fp32=2, latency=20)
        acc = add(
            pc + 1,
            "float",
            "RESULT=" + ("" if acc is None else "@2+") + "b(@0*@1);",
            (x, y) if acc is None else (x, y, acc),
            fp32=2,
            alu=2,
            latency=10,
        )
    add(
        pc + 1, "", "a.get(2)[row*32+lane]=B(@0*.25f);", (acc,), lsu=1, fp32=1, cache=64
    )
    return t


def combine(hw, pc, ports):
    t = Tile(64, ports, hw)
    add = t.add
    products = []
    for i in range(9):
        source = f"0)[{i}*2048+" if i < 8 else "2)["
        x = add(
            pc,
            "float",
            f"RESULT=float(a.get({source}row*32+lane]);",
            acquire=True,
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        w = add(
            pc,
            "float",
            f"RESULT=float(a.get(1)[{i}]);",
            acquire=True,
            lsu=1,
            cache=32,
            latency=hw.hit,
        )
        products.append(
            add(pc, "float", "RESULT=b(@0*@1);", (x, w), fp32=1, alu=2, latency=9)
        )
    y = products[0]
    for v in products[1:8]:
        y = add(pc, "float", "RESULT=@0+@1;", (y, v), fp32=1, latency=4)
    y = add(
        pc + 1,
        "float",
        "RESULT=b(b(@0)+@1);",
        (y, products[8]),
        fp32=1,
        alu=4,
        latency=12,
    )
    t.writes[3, "row*32+lane"] = y
    add(pc + 1, "", "a.get(3)[row*32+lane]=B(@0);", (y,), lsu=1, cache=64)
    return t


def inject(hw, pc, ports):
    t = Tile(64, ports, hw)
    add = t.add
    x = add(
        pc,
        "float",
        "RESULT=float(a.get(1)[row*32+lane]);",
        acquire=True,
        lsu=1,
        cache=64,
        latency=hw.hit,
    )
    t.reads[x] = (1, "row*32+lane")
    for i in range(4):
        at = f"{i}*2048+row*32+lane"
        h = add(
            pc,
            "float",
            f"RESULT=float(a.get(0)[{at}]);",
            acquire=True,
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        w = add(
            pc,
            "float",
            f"RESULT=float(a.get(2)[256+{i}]);",
            acquire=True,
            lsu=1,
            cache=32,
            latency=hw.hit,
        )
        t.reads[h] = (0, "residual")
        t.reads[w] = (2, "coefficient")
        add(
            pc,
            "",
            f"a.get(0)[{at}]=B(@0+b(@1*@2));",
            (h, x, w),
            fp32=2,
            lsu=1,
            alu=3,
            latency=15,
            cache=64,
        )
    return t
