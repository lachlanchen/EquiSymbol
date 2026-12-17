// Training only. Input symbols are exact picture classes. No hash matches.
// Source and action widths in one packed block are upper bounds. Source input
// has no control characters. Endpoints here are inclusive, offsets zero based.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using I = int32_t;
using Pos = uint16_t;
struct Action {I kind, tile, first, last;};
struct Event {I width, first, glyph, matches;};
static_assert(sizeof(Event)==16 && sizeof(Action)==16);
}

// Repeated matches can overlap. Scatter targets in one scan, with no
// enumeration of unmatched substrings or materialization of an n by n map.
extern "C" int starts(const I *src, const I *lengths, const Action *steps,
     const I *widths, I n, I s, I t, I vocabulary, Event *labels, Pos *hits, I capacity){
    if (!src || !lengths || !steps || !widths || !labels || !hits ||
          std::min({n,s,t,vocabulary,capacity})<=0 || s>65535)return -1;
    std::vector<I> first(size_t(vocabulary), -1);
    std::vector<I> next(s,-1);
    I total=0;
    for(I b=0;b<n;++b){
        const I len=lengths[b], k=widths[b];
        if(len<=0 || len>s || k<2 || k>t)return -2;
        const I *x=src+int64_t(b)*s;
        for(I i=len-1;i>=0;--i){
            if(x[i]<=0 || x[i]>=vocabulary)return -3;
            next[i]=first[x[i]];
            first[x[i]]=i;
        }
        for(I j=0;j<k;++j){
            const auto index=int64_t(b)*t+j;
            auto &a=steps[index];
            auto &y=labels[index];
            if(j==k-1){
                if(a.kind!=2)return -4;
                y={0,-1,0,0}; // halt
                continue;
            }
            if((a.kind!=0 && a.kind!=1) || (!a.kind && (a.tile<=0 || a.tile>=vocabulary))
                || (a.kind && (a.first<0 || a.last<a.first || a.last>=len)))return -5;
            const I width=a.kind?a.last-a.first+1:1;
            const I *visible=a.kind?x+a.first:&a.tile;
            const I start=total;
            for(I i=first[*visible];i>=0 && i<=len-width;i=next[i]){
                if(width>1 && std::memcmp(x+i,visible,sizeof(I)*width))continue;
                if(total>=capacity)return -6;
                hits[total++]=Pos(i);
            }
            if(a.kind && total==start)return -7;
            y={width,total==start?-1:I(hits[start]),width==1?*visible:0,total-start};
        }
        for(I i=0;i<len;++i) first[x[i]]=-1;
    }
    return total;
}
