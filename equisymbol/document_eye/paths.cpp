// Score all paths through a pair of optical streams. Three tagged rows,
// no vocabulary, no transcript, no materialized query-by-page matrix.
#include <array>
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <memory>

namespace {
using I = std::int32_t;
using U = std::uint32_t;
using L = std::uint64_t;
using R = long double;
constexpr int width=7900, k=5, stride=8194, maxq=96;
constexpr U nil=std::numeric_limits<U>::max();
// At most 2^36 for one matching factor, at most 96 multiplications and
// 2^20 endpoints. Check the actual factors as well as the type.
static_assert(LDBL_MAX_EXP>=4096, "Extended exponent range required");
struct Input {
    U at=0, last=0, pos=nil;
    R scale=0, primary=0;
};
using Run = std::array<Input,k>;
inline U front(const Run &g) {
    return std::min(std::min(std::min(g[0].pos,g[1].pos),
                             std::min(g[2].pos,g[3].pos)),g[4].pos);
}
struct History { R soft, rigid, leading; U tag; };
inline R extend(R a, R b, R c, R d) {
    return 1.L+((27*a+9*b)+(9*c+3*d))*(1.L/64);
}
}

extern "C" int marks_chain_v1(
    int pages, int n, U count, const U *end, const U *offsets,
    const U *codes, const I *ids, const I *mass, const double *inverse,
    const double *top, double *logs, L *stats) noexcept {

    if(pages<1 || pages>2048 || n<1 || n>maxq || count>k*(1u<<23) ||
       !end || !offsets || !codes || !ids || !mass || !inverse ||
       !top || !logs || !stats) return 1;
    if(offsets[0] || offsets[width]!=count || end[pages-1]>(1u<<23)) return 2;
    std::array<Run,maxq> lists{};
    for(int t=0;t<n;++t) {
        for(int j=0;j<k;++j) {
            I id=ids[t*k+j], vote=mass[t*k+j];
            if(id< -1 || id>=width || vote<0 || vote>255) return 3;
            if(id<0 || (j && !vote)) continue;
            Input &v=lists[t][j];
            v.at=offsets[id]; v.last=offsets[id+1];
            if(v.at>v.last || v.last>count) return 4;
            v.pos=v.at==v.last ? nil : codes[v.at]>>9;
            v.scale=R(vote)*inverse[id]/65025.L;
            v.primary=j==0 ? top[id] : 0;
            if(!(v.scale>=0 && v.primary>=0)) return 5;
        }
    }
    std::unique_ptr<History,decltype(&std::free)> buf(
        static_cast<History*>(std::calloc(3*stride,sizeof(History))), &std::free);
    if(!buf) return 6;
    U start=0;
    L seen=0, hits=0;
    const History zero{};
    for(int p=0;p<pages;++p) {
        const U stop=end[p];
        if(stop<start+2 || stop>start+stride) return 7;
        R chain=0, rigid=0, leading=0, single=0;
        for(int t=0;t<n;++t) {
            Run &row=lists[t];
            const U stamp=3+p*(maxq+3)+t;
            const auto prev=buf.get()+((t+2)%3)*stride;
            const auto past=buf.get()+((t+1)%3)*stride;
            auto now=buf.get()+(t%3)*stride;
            for(U pos=front(row);pos<stop;pos=front(row)) {
                if(pos<start+2) return 8;
                int pieces=0;
                R soft=0, first=0;
                for(Input &v:row) {
                    while(v.pos==pos) {
                        if(++pieces>k*k) return 9;
                        U c=codes[v.at++];
                        soft+=R(c&255)*v.scale;
                        if(c&256) first+=v.primary;
                        v.pos=(v.at==v.last ? nil : codes[v.at]>>9);
                        if(v.pos<pos) return 10;
                    }
                }
                if(!(soft<=0x1p36L && first<=0x1p36L)) return 11;
                seen+=pieces; ++hits;
                const U i=pos-start;
                const History &a=prev[i-1].tag==stamp-1 ? prev[i-1]:zero;
                const History &b=prev[i-2].tag==stamp-1 ? prev[i-2]:zero;
                const History &c=past[i-1].tag==stamp-2 ? past[i-1]:zero;
                const History &d=past[i-2].tag==stamp-2 ? past[i-2]:zero;
                const R u=soft*extend(a.soft,b.soft,c.soft,d.soft);
                const R v=soft*(1.L+0.75L*a.rigid);
                const R w=first*extend(a.leading,b.leading,c.leading,d.leading);
                now[i]={u,v,w,stamp};
                chain+=u; rigid+=v; leading+=w; single+=soft;
            }
        }
        const R sums[]={chain,rigid,leading,single};
        for(int arm=0;arm<4;++arm) {
            if(!std::isfinite(sums[arm])) return 12;
            logs[4*p+arm]=sums[arm]>0 ? double(std::log2(sums[arm])) :
                -std::numeric_limits<double>::infinity();
        }
        start=stop;
    }
    for(int t=0;t<n;++t) if(front(lists[t])!=nil) return 13;
    stats[0]=seen;stats[1]=hits;
    return 0;
}
