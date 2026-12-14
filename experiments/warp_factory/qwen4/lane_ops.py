"""Lane expressions for the remaining Qwen4 numerical and ordering contracts.

Each return value is a lane vector, never an assigned warp. Loop-carried
arithmetic preserves the reference order even when its inputs move.
"""

from .streams import Tile


def fold(t, pc, parts):
    """Repeat the reference blocksum's second shuffle tree on warp totals."""
    if not 1 <= len(parts) <= 32:
        raise ValueError("Expected one warp of partials")
    body = "float v=0;" + "".join(f"if(lane=={i})v=@{i};" for i in range(len(parts)))
    return t.add(
        pc,
        "float",
        body + "RESULT=sum(v);",
        tuple(parts),
        alu=len(parts),
        shuffle=5,
        fp32=5,
        issue=10 + len(parts),
        latency=40 + len(parts),
    )


def packet(t, pc, port, index, immutable=False):
    return t.add(
        pc,
        "uint4",
        f"""
        uint4 u;
        auto x=reinterpret_cast<B*>(&u);
        #pragma unroll
        for(int j=0;j<8;j++)x[j]=a.get({port})[{index}+256*j];
        RESULT=u;""",
        latency=t.hw.hit + 12,
        cache=512,
        lsu=8,
        issue=10,
        tmp=4,
        acquire=not immutable,
    )


def norm(hw, pc, ports):
    t = Tile(4, ports, hw)
    x = []
    squares = []
    for i in range(8):
        data = packet(t, pc, 0, f"row*2048+{32 * i}+lane")
        x.append(data)
        squares.append(
            t.add(
                pc + 1,
                "float",
                """
            uint4 u=@0;
            auto x=reinterpret_cast<B*>(&u);
            float v=0;
            #pragma unroll
            for(int j=0;j<8;j++){float f=float(x[j]);v=fmaf(f,f,v);}
            RESULT=sum(v);""",
                (data,),
                fp32=13,
                alu=8,
                shuffle=5,
                latency=75,
                tmp=6,
                issue=26,
            )
        )
    total = fold(t, pc + 1, squares)
    scale = t.add(
        pc + 1,
        "float",
        "RESULT=rsqrtf(@0/2048+1.e-6f);",
        (total,),
        sfu=1,
        fp32=1,
        latency=12,
    )
    for i, data in enumerate(x):
        at = f"row*2048+{32 * i}+lane"
        w = packet(t, pc, 1, at, True)
        t.add(
            pc + 2,
            "",
            f"""
            uint4 u=@0,v=@1;
            auto x=reinterpret_cast<B*>(&u),w=reinterpret_cast<B*>(&v);
            #pragma unroll
            for(int j=0;j<8;j++)a.get(2)[{at}+256*j]=B(float(x[j])*@2*(1.f+float(w[j])));""",
            (data, w, scale),
            lsu=8,
            cache=512,
            fp32=24,
            alu=24,
            issue=56,
            tmp=8,
        )
    return t


def activate(hw, pc, ports, *, rows):
    t = Tile((rows + 31) // 32, ports, hw)
    x = t.add(
        pc,
        "float",
        "int i=row*32+lane; RESULT=i<260?float(a.get(0)[i])*.25f:0;",
        acquire=True,
        lsu=1,
        fp32=1,
        latency=hw.hit,
        cache=64,
    )
    t.add(
        pc,
        "",
        "if(row<8)a.get(1)[row*32+lane]=B(silu(@0));",
        (x,),
        sfu=2,
        fp32=3,
        lsu=1,
        cache=64,
    )
    t.add(
        pc + 1,
        "",
        "if(row==8 && lane<4)a.get(1)[256+lane]=B(2.f*sig(@0));",
        (x,),
        sfu=2,
        fp32=3,
        lsu=1,
        cache=32,
    )
    return t


def ple_gate(hw, pc, ports):
    t = Tile(4, ports, hw)
    parts = []
    for i in range(8):
        at = f"row*2048+{32 * i}+lane"
        a, b = (packet(t, pc, k, at) for k in (0, 1))
        parts.append(
            t.add(
                pc,
                "float",
                """
            uint4 u=@0,v=@1;
            auto x=reinterpret_cast<B*>(&u),y=reinterpret_cast<B*>(&v);
            float r=0;
            #pragma unroll
            for(int j=0;j<8;j++)r+=b(float(x[j])*float(y[j]));
            RESULT=sum(r);""",
                (a, b),
                fp32=21,
                alu=32,
                shuffle=5,
                issue=58,
                latency=71,
                tmp=6,
            )
        )
    total = fold(t, pc, parts)
    g = t.add(
        pc + 1,
        "float",
        """float v=b(b(@0)/sqrtf(2048.f));
        RESULT=b(sig(v==0?0.f:copysignf(b(sqrtf(fmaxf(fabsf(v),1.e-6f))),v)));""",
        (total,),
        sfu=4,
        fp32=7,
        alu=6,
        latency=42,
    )
    for i in range(8):
        x = packet(t, pc + 2, 2, f"{8192 + 32 * i}+lane")
        t.add(
            pc + 2,
            "",
            f"""
            uint4 u=@0;
            auto x=reinterpret_cast<B*>(&u);
            #pragma unroll
            for(int j=0;j<8;j++)a.get(3)[row*2048+{32 * i}+lane+j*256]=B(@1*float(x[j]));""",
            (x, g),
            lsu=8,
            cache=512,
            fp32=8,
            alu=16,
            issue=32,
        )
    return t


def ple_add(hw, pc, ports):
    t = Tile(256, ports, hw)
    pos = t.add(
        pc,
        "int",
        "RESULT=*a.get<int>(5);",
        acquire=True,
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    r = None
    for j in range(4):
        x = t.add(
            pc,
            "float",
            f"RESULT=float(a.get(2)[((@0+{3 * j + 3})%12)*8192+row*32+lane]);"
            if j < 3
            else "RESULT=float(a.get(1)[row*32+lane]);",
            (pos,) if j < 3 else (),
            acquire=True,
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        w = t.add(
            pc,
            "float",
            f"RESULT=float(a.get(3)[(row*32+lane)*4+{j}]);",
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        r = t.add(
            pc,
            "float",
            "RESULT=fmaf(@0,@1," + ("0.f" if r is None else "@2") + ");",
            (x, w) if r is None else (x, w, r),
            fp32=1,
            latency=4,
        )
    t.add(
        pc, "", "a.get(2)[(@0%12)*8192+row*32+lane]=B(@1);", (pos, x), lsu=1, cache=64
    )
    t.add(
        pc + 1,
        "",
        """int i=row*32+lane;
        a.get(4)[i]=B(float(a.get(4)[i])+b(float(a.get(0)[i])+b(silu(b(@0)))));""",
        (r,),
        acquire=True,
        sfu=2,
        fp32=5,
        alu=7,
        lsu=3,
        cache=192,
    )
    return t


def convolve(hw, pc, ports):
    t = Tile(64, ports, hw)
    add = t.add
    pos = add(
        pc,
        "int",
        "RESULT=*a.get<int>(3);",
        acquire=True,
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    values = []
    for j in range(4):
        i = f"row*128+4*lane+{j}"
        r = None
        for k in range(4):
            x = add(
                pc,
                "float",
                f"RESULT=float(a.get(2)[((@0+{k + 1})&3)*8192+{i}]);"
                if k < 3
                else f"RESULT=float(a.get(0)[{i}]);",
                (pos,) if k < 3 else (),
                lsu=1,
                cache=64,
                latency=hw.hit,
                acquire=True,
            )
            w = add(
                pc,
                "float",
                f"RESULT=float(a.get(1)[4*({i})+{k}]);",
                lsu=1,
                cache=64,
                latency=hw.hit,
            )
            r = add(
                pc,
                "float",
                "RESULT=fmaf(@0,@1," + ("0.f" if r is None else "@2") + ");",
                (x, w) if r is None else (x, w, r),
                fp32=1,
                latency=4,
            )
        add(pc, "", f"a.get(2)[(@0&3)*8192+{i}]=B(@1);", (pos, x), lsu=1, cache=64)
        values.append(
            add(
                pc + 1,
                "float",
                "RESULT=b(silu(b(@0)));",
                (r,),
                alu=4,
                sfu=2,
                fp32=4,
                latency=25,
            )
        )
    inv = add(
        pc + 2,
        "float",
        """
        float r=fmaf(@3,@3,fmaf(@2,@2,fmaf(@1,@1,@0*@0)));
        RESULT=row<32?rsqrtf(sum(r)+1.e-6f)*(row<16?.08838834765f:1.f):1.f;""",
        tuple(values),
        fp32=11,
        shuffle=5,
        sfu=1,
        latency=72,
    )
    for j, v in enumerate(values):
        add(
            pc + 2,
            "",
            f"a.get<float>(6)[row*128+4*lane+{j}]=@0*@1;",
            (v, inv),
            lsu=1,
            cache=128,
            fp32=1,
        )
    x = add(
        pc + 3,
        "float",
        "RESULT=row?0.f:float(a.get(0)[12288+lane])+float(a.get(5)[lane]);",
        acquire=True,
        lsu=2,
        cache=128,
        fp32=1,
        latency=hw.hit,
    )
    add(
        pc + 3,
        "",
        """if(!row){
         float x=@0,sp=x>20?x:log1pf(__expf(x));
         a.get<float>(7)[lane]=__expf(-__expf(float(a.get(4)[lane]))*sp);
         a.get<float>(7)[32+lane]=b(sig(float(a.get(0)[12320+lane])));
         }""",
        (x,),
        acquire=True,
        lsu=4,
        cache=384,
        fp32=18,
        sfu=7,
    )
    return t


def shared_act(hw, pc, ports):
    t = Tile(16, ports, hw)
    x, y = (
        t.add(
            pc,
            "float",
            f"RESULT=float(a.get(0)[{i}+row*32+lane]);",
            acquire=True,
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        for i in (257, 769)
    )
    t.add(
        pc,
        "",
        "a.get(1)[row*32+lane]=B(b(silu(@0))*@1);",
        (x, y),
        sfu=2,
        fp32=4,
        lsu=1,
        cache=64,
    )
    return t


def route(hw, pc, ports):
    t = Tile(1, ports, hw)
    values = [
        t.add(
            pc,
            "float",
            f"RESULT=float(a.get(0)[lane+{j * 32}]);",
            acquire=True,
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        for j in range(8)
    ]
    best = []
    for k in range(8):
        v = t.add(
            pc,
            "uint2",
            "float r=-INFINITY; int id=0;"
            + "".join(f"if(@{j}>r){{r=@{j};id={j};}}" for j in range(8))
            + """
                float mx=r;
                #pragma unroll
                for(int i=16;i;i>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,i));
                unsigned chosen=__reduce_min_sync(~0u,unsigned(r==mx?id*32+lane:256));
                RESULT=make_uint2(chosen,__float_as_uint(mx));""",
            tuple(values),
            shuffle=6,
            alu=18,
            fp32=13,
            issue=37,
            latency=80,
            tmp=6,
        )
        best.append(v)
        t.add(pc, "", f"if(!lane)a.get<int>(1)[{k}]=@0.x;", (v,), lsu=1, cache=32)
        if k < 7:
            values = [
                t.add(
                    pc,
                    "float",
                    f"RESULT=@0.x=={j}*32+lane?-INFINITY:@1;",
                    (v, q),
                    alu=2,
                    latency=6,
                )
                for j, q in enumerate(values)
            ]
    prob = t.add(
        pc + 1,
        "float",
        "float p=0;"
        + "".join(
            f"if(lane=={j})p=__expf(__uint_as_float(@{j}.y)-__uint_as_float(@0.y));"
            for j in range(8)
        )
        + "RESULT=p/sum(p);",
        tuple(best),
        shuffle=5,
        fp32=9,
        alu=15,
        sfu=2,
        latency=72,
    )
    t.add(pc + 1, "", "if(lane<8)a.get(2)[lane]=B(@0);", (prob,), lsu=1, cache=32)
    t.add(
        pc + 2,
        "",
        "if(!lane)a.get(2)[8]=B(sig(float(a.get(0)[256])));",
        acquire=True,
        lsu=2,
        sfu=2,
        fp32=3,
        cache=64,
    )
    return t


def rotate(hw, pc, ports, *, pooled=False, reverse=False):
    n, heads = (128, 4) if pooled else (256, 16)
    t = Tile(heads + (1 if pooled else 2), ports, hw)
    location = "row*128" if pooled else "(row<16?row*512:8192+(row-16)*256)"
    p = t.add(
        pc,
        "int",
        "RESULT=*a.get<int>(4);",
        acquire=True,
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    norm_pc = pc + int(pooled)
    x = []
    parts = []
    for i in range(n // 32):
        col = f"({i * 32}+lane)"
        raw = t.add(
            pc,
            "float",
            f"RESULT=float(a.get(0)[{location}+{col}]);",
            acquire=True,
            lsu=1,
            cache=64,
            latency=hw.hit,
        )
        if pooled:
            val = t.add(
                pc,
                "float",
                f"""
                auto c=a.get(3)+{col};
                RESULT=row==4 && @0%4==3?b((float(c[0])+float(c[128])+float(c[256])+@1)*.25f):@1;""",
                (p, raw),
                acquire=True,
                lsu=3,
                cache=192,
                fp32=4,
                latency=hw.hit + 16,
            )
            t.add(
                pc,
                "",
                f"if(row==4)a.get(3)[(@0%4)*128+{col}]=B(@1);",
                (p, raw),
                after=(val,),
                cache=64,
                lsu=1,
            )
        else:
            val = raw
        x.append(val)
        parts.append(
            t.add(
                norm_pc,
                "float",
                "RESULT=sum(sq(@0));",
                (val,),
                fp32=6,
                shuffle=5,
                latency=42,
            )
        )
    r = fold(t, norm_pc, parts)
    inv = t.add(
        norm_pc,
        "float",
        f"RESULT=rsqrtf(@0/{n}+1.e-6f);",
        (r,),
        sfu=1,
        fp32=1,
        latency=12,
    )
    y = []
    for i, val in enumerate(x):
        w = t.add(
            norm_pc,
            "float",
            f"RESULT=1.f+float((row<{heads}?a.get(1):a.get(2))[{i * 32}+lane]);",
            lsu=1,
            cache=64,
            fp32=1,
            latency=hw.hit,
        )
        y.append(
            t.add(
                norm_pc,
                "float",
                "RESULT=b(@0*@1*@2);",
                (val, inv, w),
                fp32=2,
                alu=2,
                latency=12,
            )
        )
    for i, val in enumerate(y):
        if i < 2:
            pos = "(row==4?(@0/4)*4:@0)" if pooled else "@0"
            val = t.add(
                norm_pc + 1,
                "float",
                f"""auto table=a.get(5)+{pos}*64;
                   RESULT=b(@1*float(table[lane])){"+" if i else "-"}b(@2*float(table[32+lane]));""",
                (p, val, y[i ^ 1]),
                lsu=2,
                cache=128,
                alu=4,
                fp32=3,
                latency=hw.hit + 12,
            )
        if pooled:
            col = f"{32 * i}+" + ("(__brev(lane)>>27)" if reverse else "lane")
            t.add(
                pc + 3,
                "",
                f"""if(row<4)a.get(6)[row*128+{col}]=B(@1);
                 else if(@0%4==3)a.get(3)[(4+@0/4)*128+{col}]=B(@1);""",
                (p, val),
                lsu=1,
                cache=64,
            )
        else:
            t.add(
                pc + 2,
                "",
                f"""int j=row*256+{32 * i}+lane;
                 if(row<16)a.get(6)[j]=B(@1);
                 else a.get(3)[@0*1024+j-4096]=B(@1);""",
                (p, val),
                lsu=1,
                cache=64,
            )
            t.add(
                pc + 2,
                "",
                f"""if(row>=16){{
                 int j=(row-16)*256+{32 * i}+lane;
                 a.get(3)[@0*1024+512+j]=a.get(0)[8704+j];}}""",
                (p,),
                acquire=True,
                lsu=2,
                cache=128,
            )
    return t


def scores(hw, pc, ports, *, reverse=False):
    t = Tile(ports[3].numel(), ports, hw)
    live = t.add(
        pc,
        "int",
        "RESULT=row<(*a.get<int>(2)+1)/4;",
        acquire=True,
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    parts = []
    tree = (
        "for(int d=1;d<32;d*=2)r+=__shfl_xor_sync(~0u,r,d);" if reverse else "r=sum(r);"
    )
    for i in range(4):
        parts.append(
            t.add(
                pc,
                "float",
                f"""float r=0;
            if(@0){{
                #pragma unroll
                for(int j=lane;j<128;j+=32)
                    r=fmaf(float(a.get(0)[{i * 128}+j]),float(a.get(1)[(4+row)*128+j]),r);
                {tree}
            }}
            RESULT=fmaxf(0.f,r);""",
                (live,),
                acquire=True,
                lsu=8,
                fp32=10,
                shuffle=5,
                cache=512,
                latency=hw.hit + 64,
            )
        )
    t.add(
        pc + 1,
        "",
        "if(!lane)a.get<float>(3)[row]=@0?(@1+@2+@3+@4)*.08838834765f:-INFINITY;",
        (live, *parts),
        lsu=1,
        fp32=4,
        cache=32,
    )
    return t


def select(hw, pc, ports):
    """Integer order statistics for nonnegative FP32. Emit > then == in index order."""
    t = Tile(1, ports, hw)
    n = t.add(
        pc,
        "int",
        "RESULT=(*a.get<int>(1)+1)/4;",
        acquire=True,
        cache=32,
        lsu=1,
        latency=hw.hit,
    )
    words = ports[0].numel()
    key = t.add(
        pc,
        "unsigned",
        """
        U prefix=0;
        if(@0>512){
            for(int d=30;d>=0;--d){
                U probe=prefix|(1u<<d);
                int count=0;
                #pragma unroll 8
                for(int i=lane;i<@0;i+=32)count+=__float_as_uint(a.get<float>(0)[i])>=probe;
                if(__reduce_add_sync(~0u,count)>=512)prefix=probe;
            }
        }
        RESULT=prefix;""",
        (n,),
        acquire=True,
        cache=124 * words,
        lsu=(31 * words + 31) // 32,
        shuffle=31,
        latency=31 * hw.hit,
    )
    t.add(
        pc,
        "",
        """
        if(@0>512){
            int count=0;
            for(int i=lane;i<@0;i+=32)count+=__float_as_uint(a.get<float>(0)[i])>@1;
            int high=0,tied=__reduce_add_sync(~0u,count);
            U before=(1u<<lane)-1;
            for(int base=0;base<@0;base+=32){
                int i=base+lane;
                U v=i<@0?__float_as_uint(a.get<float>(0)[i]):0;
                U gt=__ballot_sync(~0u,i<@0 && v>@1),eq=__ballot_sync(~0u,i<@0 && v==@1);
                int dst=v>@1?high+__popc(gt&before):tied+__popc(eq&before);
                if(i<@0 && v>=@1 && dst<512)a.get<int>(2)[dst]=i;
                high+=__popc(gt);tied+=__popc(eq);
            }
        }""",
        (n, key),
        acquire=True,
        lsu=(words + 15) // 16 + 16,
        shuffle=1 + (words + 15) // 16,
        cache=8 * words + 2048,
    )
    return t


def lengths(t, pc):
    p = t.add(
        pc,
        "int",
        "RESULT=*a.get<int>(3)+1;",
        acquire=True,
        lsu=1,
        cache=32,
        latency=t.hw.hit,
    )
    n = t.add(pc, "int", "RESULT=@0<=2051?@0:2048+@0%4;", (p,), alu=3, latency=8)
    return p, n


def key_index(index, p):
    return f"({p}<=2051?{index}:({index}<2048?a.get<int>(6)[{index}/4]*4+{index}%4:{p}/4*4+{index}-2048))"


def dot_qk(hw, pc, ports):
    t = Tile(16 * min(2051, ports[1].shape[0]), ports, hw)
    rows = t.tiles // 16
    p, n = lengths(t, pc)
    k = t.add(
        pc,
        "uint4",
        f"""int i=row%{rows};
        RESULT=i<@1?load(a.get(1)+1024*{key_index("i", "@0")}+(row/{rows}/8)*256+lane*8):make_uint4(0,0,0,0);""",
        (p, n),
        acquire=True,
        lsu=2,
        traffic=512,
        cache=32,
        latency=hw.hit * 2,
        tmp=4,
    )
    addr = f"a.get(0)+(row/{rows})*256+lane*8"
    q = t.add(
        pc + 1,
        "uint4",
        f"RESULT=load({addr});",
        address=addr,
        acquire=True,
        lsu=1,
        cache=512,
        latency=hw.hit,
    )
    dot = t.add(
        pc + 1,
        "float",
        "RESULT=b(sum(dot8(@0,@1))*.0625f);",
        (q, k),
        fp32=15,
        alu=18,
        shuffle=5,
        latency=74,
        tmp=6,
    )
    t.add(
        pc + 1,
        "",
        f"if(!lane && row%{rows}<@0)a.get<float>(5)[(row/{rows})*2052+row%{rows}]=@1;",
        (n, dot),
        lsu=1,
        cache=32,
    )
    return t


def softmax(hw, pc, ports):
    t = Tile(16, ports, hw)
    _, n = lengths(t, pc)
    base = "auto s=a.get<float>(5)+row*2052;"
    loop = lambda j: f"for(int i=lane+{j * 32};i<@0;i+=256)"
    mx = "for(int d=16;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,d)); RESULT=m;"
    local = [
        t.add(
            pc,
            "float",
            base + "float m=-INFINITY;" + loop(j) + "m=fmaxf(m,s[i]);" + mx,
            (n,),
            acquire=True,
            cache=1152,
            lsu=9,
            fp32=14,
            shuffle=5,
            latency=hw.hit + 60,
        )
        for j in range(8)
    ]
    m = t.add(
        pc,
        "float",
        "float m=-INFINITY;" + "".join(f"if(lane=={j})m=@{j};" for j in range(8)) + mx,
        tuple(local),
        alu=8,
        fp32=5,
        shuffle=5,
        latency=40,
    )
    parts = [
        t.add(
            pc,
            "float",
            base
            + "float l=0;"
            + loop(j)
            + "{float v=__expf(s[i]-@1);s[i]=v;l+=v;}RESULT=sum(l);",
            (n, m),
            lsu=18,
            cache=2304,
            sfu=9,
            fp32=32,
            shuffle=5,
            latency=hw.hit + 90,
        )
        for j in range(8)
    ]
    l = fold(t, pc, parts)
    for j in range(8):
        t.add(
            pc,
            "",
            base + loop(j) + "s[i]=b(s[i]/@1);",
            (n, l),
            lsu=18,
            cache=2304,
            sfu=9,
            fp32=9,
            alu=18,
        )
    return t


def dot_pv(hw, pc, ports):
    t = Tile(128, ports, hw)
    p, n = lengths(t, pc)
    gate = t.add(
        pc,
        "float",
        "RESULT=b(sig(float(a.get(2)[row/8*512+256+row%8*32+lane])));",
        acquire=True,
        lsu=1,
        cache=64,
        sfu=2,
        fp32=2,
        latency=hw.hit + 20,
    )
    v = t.add(
        pc,
        "float",
        f"""float r=0;
        #pragma unroll 32
        for(int i=0;i<@1;i++){{
            int k={key_index("i", "@0")};
            r=fmaf(a.get<float>(5)[row/8*2052+i],float(a.get(1)[k*1024+512+row/64*256+row%8*32+lane]),r);
        }}
        RESULT=b(r);""",
        (p, n),
        acquire=True,
        lsu=6153,
        cache=2051 * 128,
        fp32=2051,
        alu=6153,
        latency=8204,
        tmp=66,
    )
    t.add(pc, "", "a.get(4)[row*32+lane]=B(@0*@1);", (v, gate), fp32=1, lsu=1, cache=64)
    return t


def sample(hw, pc, ports, *, stripes=8):
    if not 1 <= stripes <= 32:
        raise ValueError("Expected 1..32 argmax stripes")
    t = Tile(1, ports, hw)
    size = ports[0].numel()
    steps = (size + stripes * 32 - 1) // (32 * stripes)
    best = []
    tree = """
         float mx=v;
         for(int d=16;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d));
         U chosen=__reduce_min_sync(~0u,v==mx?id:~0u);"""
    for j in range(stripes):
        best.append(
            t.add(
                pc,
                "uint2",
                f"""float v=-INFINITY; U id=~0u;
            #pragma unroll 8
            for(int i=lane+{j * 32};i<{size};i+={stripes * 32}){{
                float x=float(a.get(0)[i]); if(x>v||id==~0u){{v=x;id=i;}}
            }}"""
                + tree
                + "RESULT=make_uint2(chosen,__float_as_uint(mx));",
                acquire=True,
                lsu=steps,
                cache=steps * 64,
                fp32=steps + 5,
                alu=steps * 3,
                shuffle=6,
                latency=steps * 4 + 60,
            )
        )
    t.add(
        pc + 1,
        "",
        "float v=-INFINITY;U id=~0u;"
        + "".join(
            f"if(lane=={i}){{v=__uint_as_float(@{i}.y);id=@{i}.x;}}"
            for i in range(stripes)
        )
        + tree
        + "if(!lane)*a.get<L>(1)=chosen;",
        tuple(best),
        shuffle=6,
        fp32=5,
        alu=2 * stripes,
        lsu=1,
        cache=32,
    )
    return t


def advance(hw, pc, ports):
    t = Tile(1, ports, hw)
    pos = t.add(
        pc,
        "int",
        "RESULT=*a.get<int>(0);",
        acquire=True,
        lsu=1,
        cache=32,
        latency=hw.hit,
    )
    token = t.add(
        pc, "L", "RESULT=*a.get<L>(2);", acquire=True, lsu=1, cache=32, latency=hw.hit
    )
    publish = t.add(
        pc,
        "",
        "if(!lane && @0+1>=a.get<int>(0)[1])a.get<int>(1)[@0+3]=int(@1);",
        (pos, token),
        acquire=True,
        lsu=2,
        cache=64,
    )
    t.add(
        pc + 1,
        "",
        "if(!lane)*a.get<int>(0)=@0+1;",
        (pos,),
        after=(publish,),
        lsu=1,
        cache=32,
    )
    return t
