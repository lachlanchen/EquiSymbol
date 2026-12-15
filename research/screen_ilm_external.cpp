// Sliding suffix index for the authenticated visual corpora.
// A hit always verifies the entire proposed string (eight to 47 normalized scalars).
#include "stream_page_index.cpp"
#include <cstring>

namespace {
constexpr U L=47, SUFFIX=8, MASK=(1u<<26)-1;
constexpr W RADIX=1000003;
constexpr W shift() {
    W k=1;
    for (U i=0;i<SUFFIX;++i) k*=RADIX;
    return k;
}
}

extern "C" int screen(const B* table,U limit,U stride,const H* tokens,U total,
        U lo,U hi,const U* keep,const W* targets,U n,const B* filter,
        const U* data,const U* ordered,const U* owners,U rows,W* hit,W* stats) {
    if (hi>total || lo>=hi || !limit || !stride || stride>256 || !n || !rows) return -1;
    Decode d;
    bool inside=false;
    W value=0,kept=0;
    U ring[2*L]={},offset=0,start=0;
    for (U i=lo;i<hi;++i) {
        U token=tokens[i];
        if (token>=limit) {
            if (d.left || token!=limit+(!inside)) return -2;
            inside=!inside;
            if (inside) {
                start=i;
                value=kept=offset=0;
            } else {
                ++stats[1];
                stats[2]+=kept;
                if (kept>=SUFFIX) stats[3]+=kept-SUFFIX+1;
            }
            continue;
        }
        auto cell=table+token*stride;
        if (!inside || !cell[0] || cell[0]>=stride) return -3;
        for (U j=1;j<=cell[0];++j) {
            int status=d.add(cell[j]);
            if (status<0) return -4;
            if (!status) continue;
            ++stats[0];
            U point=keep[d.word];
            if (!point) continue;
            value=value*RADIX+point;
            if (kept>=SUFFIX) value-=shift()*ring[offset+L-SUFFIX];
            ring[offset]=ring[offset+L]=point;
            if (++offset==L) offset=0;
            if (++kept<SUFFIX || !((filter[(value&MASK)>>3]>>(value&7))&1)) continue;
            for (auto it=std::lower_bound(targets,targets+n,value);
                 it!=targets+n && *it==value;++it) {
                ++stats[4];
                U item=ordered[it-targets];
                if (item>=n || owners[item]>=rows) return -5;
                auto needle=data+W(item)*(L+1);
                U width=needle[0];
                if (width> L || width<SUFFIX) return -6;
                if (kept<width || std::memcmp(ring+offset+L-width,needle+1,width*sizeof(U))) continue;
                ++stats[5];
                W* slots=hit+W(owners[item])*4;
                if (!slots[0]) {
                    slots[1]=start;
                    slots[2]=kept-width;
                    slots[3]=item;
                }
                ++slots[0];
            }
        }
    }
    return inside || d.left ? -7 : 0;
}
