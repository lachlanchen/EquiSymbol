// Compare 47 retained Unicode scalars across ordinary training-window cuts.
// Only original document edges and excluded documents reset the rolling state.
// Each hash hit is verified against all 47 actual values before it can exclude.
#include "stream_page_index.cpp"
#include <cstring>

namespace {
constexpr U LEN=47;
constexpr W BASE=1000003;
constexpr U FILTER=(1u<<26)-1;
constexpr W step_power() {
    W r=1;
    for (U j=0; j<LEN; ++j) r*=BASE;  // unsigned arithmetic modulo 2^64
    return r;
}
}

extern "C" int screen(const B* table,U limit,U stride,const H* tokens,U total,
                U lo,U hi,const U* keep,const W* targets,U n,const B* filter,
                const U* data,const U* ordered,const U* owners,U rows,
                W* hit,W* stats) {
    if (hi>total || lo>=hi || !limit || !stride || stride>256 || !n || !rows) return -1;
    Decode d;
    bool inside=false;
    W value=0, retained=0;
    U offset=0,ring[LEN+LEN]={},start=0;
    W pieces=0,letters=0,substr=0,hash=0,matches=0;
    for (U p=lo;p<hi;++p) {
        U key=tokens[p];
        if (key>=limit) {
            if (d.left || key!=limit+(!inside)) return -2;
            inside=!inside;
            if (inside) {
                start=p; value=retained=offset=0;
            } else {
                ++pieces;
                letters+=retained;
                if (retained>=LEN) substr+=retained-(LEN-1);
            }
            continue;
        }
        auto a=table+key*stride;
        if (!inside || !a[0] || a[0]>=stride) return -3;
        for (U j=1;j<=a[0];++j) {
            int code=d.add(a[j]);
            if (code<0) return -4;
            if (!code) continue;
            ++stats[0];
            U v=keep[d.word];
            if (!v) continue;
            value=value*BASE+v;
            if (retained>=LEN) value-=W(ring[offset])*step_power();
            ++retained;
            ring[offset]=ring[offset+LEN]=v;
            if (++offset==LEN) offset=0;
            if (retained<LEN || !((filter[(value&FILTER)>>3]>>(value&7))&1)) continue;
            const W *it=std::lower_bound(targets,targets+n,value);
            for (;it!=targets+n && *it==value; ++it) {
                ++hash;
                U which=ordered[it-targets];
                U owner=owners[which];
                if (owner>=rows) return -5;
                if (std::memcmp(ring+offset,data+which,sizeof(U)*LEN)!=0) continue;
                ++matches;
                W* r=hit+W(owner)*4;
                if (!r[0]) {
                    r[1]=start;
                    r[2]=retained-LEN;
                    r[3]=which;
                }
                ++r[0];
            }
        }
    }
    if (d.left || inside) return -6;
    stats[1]+=pieces;
    stats[2]+=letters;
    stats[3]+=substr;
    stats[4]+=hash;
    stats[5]+=matches;
    return 0;
}
