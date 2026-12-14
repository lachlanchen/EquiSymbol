// Exact existence test on 32x32 packed masks. No library labels are inputs.
// Dice >= .93 iff 100*popcount(q XOR b) <= 7*(|q|+|b|).
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace {
using Mask = std::array<uint64_t, 16>;
using Summary = std::array<uint8_t, 16>;
static_assert(sizeof(Mask) == 128);
struct Item {
    int area;
    int index;
    Summary counts;
};
Item describe(const Mask &q, int idx) {
    // Any disjoint partition gives a lower bound by the triangle inequality.
    Item x{0,idx,{}};
    for (int block=0;block<16;++block) {
        int k=__builtin_popcountll(q[block]);
        x.counts[block]=uint8_t(k);
        x.area+=k;
    }
    return x;
}
int distance(const Summary &a,const Summary &b) {
#if defined(__SSE2__)
    __m128i x,y;
    std::memcpy(&x,a.data(),16);
    std::memcpy(&y,b.data(),16);
    auto d=_mm_sad_epu8(x,y);
    return _mm_cvtsi128_si32(_mm_add_epi64(d,_mm_srli_si128(d,8)));
#else
    int n=0;
    for (int i=0;i<16;++i) n+=std::abs(int(a[i])-int(b[i]));
    return n;
#endif
}
bool close(const Mask &a,const Mask &b,int limit) {
    int n=0;
    for (int i=0;i<16;i+=4) {
        for (int j=i;j<i+4;++j) n+=__builtin_popcountll(a[j]^b[j]);
        if (n>limit) return false;
    }
    return true;
}
}

// Returns one witness index, not necessarily the nearest point. Empty masks
// are out of scope. The Python audit rechecks all hits in original bytes.
extern "C" int matches(const uint8_t *query,int nq,const uint8_t *bank,int nb,int32_t *result) {
    if (!query || !bank || !result || nq<0 || nb<0) return -1;
    std::vector<Mask> b(nb);
    if (nb) std::memcpy(b.data(),bank,128ull*nb);
    std::vector<Item> index;
    index.reserve(nb);
    for (int j=0;j<nb;++j) {
        auto a=describe(b[j],j);
        if (a.area>0) index.push_back(a);
    }
    std::stable_sort(index.begin(),index.end(),[](auto &a,auto &b){return a.area<b.area;});
    std::array<int,1026> at{};
    int j=0;
    for (int n=0;n<1026;++n) {
        while (j<int(index.size()) && index[j].area<n) ++j;
        at[n]=j;
    }
    for (int i=0;i<nq;++i) {
        Mask q;
        std::memcpy(q.data(),query+128ull*i,128);
        auto a=describe(q,i);
        result[i]=-1;
        if (a.area==0) continue;
        // |A-B| <= .07(A+B) => 93A/107 <= B <= 107A/93.
        int first=at[(93*a.area+106)/107];
        int last=at[std::min(1025,107*a.area/93+1)];
        for (int k=first;k<last;++k) {
            const auto &c=index[k];
            int limit=7*(a.area+c.area)/100;
            if (distance(a.counts,c.counts)>limit) continue;
            if (close(q,b[c.index],limit)) { result[i]=c.index;break; }
        }
    }
    return 0;
}
