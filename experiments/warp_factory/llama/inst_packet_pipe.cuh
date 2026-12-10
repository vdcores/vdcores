#pragma once

// The independent memory warp fills two slots. A byte-counted Hopper
// transaction signals readiness, and the compute warps return the slot
// once their register reads have completed.
namespace inst_dense {
template<int W> struct alignas(128) PacketPipe {
    uint4 slots[2][W*96];
    alignas(8) unsigned long long ready[2],empty[2];
    __device__ static unsigned addr(const void* p) {return __cvta_generic_to_shared(p);}
    __device__ void init() {
#pragma unroll
        for(int i=0;i<2;++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(addr(ready+i)):"memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(addr(empty+i)),"r"(W):"memory");
        }
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
    }
    __device__ static void wait(unsigned long long* bar,int phase) {
        unsigned ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }"
                         :"=r"(ok):"r"(addr(bar)),"r"(phase):"memory");
        } while(!ok);
    }
    template<int Tiles,int Packets>
    __device__ void load(const uint4* weights,int tile,int begin,int end) {
        for(int it=begin;it<end;++it) {
            int i=it-begin,slot=i%2,phase=(i/2)%2;
            if(i>=2) wait(empty+slot,phase^1);
            auto src=weights+packet_address<Tiles,Packets>(tile,it)*W*96;
            unsigned bar=addr(ready+slot), bytes=sizeof(slots[0]);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(bar),"r"(bytes):"memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                         ::"r"(addr(slots[slot])),"l"(src),"r"(bytes),"r"(bar):"memory");
        }
    }
    __device__ static uint4 read(const uint4* p) {
        uint4 v;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                     :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr(p)):"memory");
        return v;
    }
    __device__ packed_packet::Quartet take(int i,int warp,int lane) {
        int slot=i%2;
        wait(ready+slot,(i/2)%2);
        const uint4* p=slots[slot]+warp*96+lane;
        packed_packet::Quartet q{read(p),read(p+32),read(p+64)};
        __syncwarp();
        if(!lane) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(addr(empty+slot)):"memory");
        return q;
    }
};
} // namespace inst_dense
