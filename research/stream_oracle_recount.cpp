// Independent overlap recount. Scan the training bank in file order. For each
// training mask visit queries by area. Each 8x8 intersection contains at most
// the smaller of the two quadrant counts. Recheck every survivor by direct AND.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __SSE2__
#include <emmintrin.h>
#endif
struct Signature {
    std::array<unsigned char,16> quadrants;
    unsigned short area;
    unsigned int index;
};
static Signature compute(const unsigned char *p,int i) {
    Signature out{};
    out.index=i;
    for(int block=0;block<16;++block) {
        int n=0;
        for(int r=0;r<8;++r) n+=__builtin_popcount(p[32*(block/4)+4*r+block%4]);
        out.area+=n;
        out.quadrants[block]=n;
    }
    return out;
}
static int upper(const Signature& a,const Signature& b) {
#ifdef __SSE2__
    __m128i x,y;
    std::memcpy(&x,a.quadrants.data(),16);
    std::memcpy(&y,b.quadrants.data(),16);
    auto d=_mm_sad_epu8(_mm_min_epu8(x,y),_mm_setzero_si128());
    return _mm_cvtsi128_si32(d)+_mm_cvtsi128_si32(_mm_srli_si128(d,8));
#else
    int n=0;
    for(int j=0;j<16;++j) n+=std::min(a.quadrants[j],b.quadrants[j]);
    return n;
#endif
}
extern "C" int recount(const unsigned char *q,int nq,const unsigned char *bank,int nb,
                        unsigned char *out) {
    std::vector<Signature> order;
    for(int i=0;i<nq;++i){
        Signature s=compute(q+128ull*i,i);
        if (s.area) order.push_back(s);
    }
    std::sort(order.begin(),order.end(),[](const Signature&a,const Signature&b){return a.area<b.area;});
    std::array<size_t,1025> start{},end{};
    for(int k=1;k<=1024;++k) {
        int lo=k,hi=k;
        while(lo>1 && 200*(lo-1)>=93*(lo-1+k)) --lo;
        while(hi<1024 && 200*k>=93*(hi+1+k)) ++hi;
        start[k]=std::lower_bound(order.begin(),order.end(),lo,
            [](const Signature&s,int n){return s.area<n;})-order.begin();
        end[k]=std::upper_bound(order.begin(),order.end(),hi,
            [](int n,const Signature&s){return n<s.area;})-order.begin();
    }
    std::memset(out,0,nq);
    for(int j=0;j<nb;++j) {
        const unsigned char *a=bank+128ull*j;
        auto ref=compute(a,j);
        auto stop=end[ref.area];
        for(size_t t=start[ref.area];t<stop;++t){
            auto &s=order[t];
            int required=93*(s.area+ref.area);
            if(200*upper(ref,s)<required) continue;
            auto p=q+128ull*s.index;
            int count=0;
            for(int k=0;k<128;k+=8) {
                uint64_t x,y;
                std::memcpy(&x,p+k,8);std::memcpy(&y,a+k,8);
                count+=__builtin_popcountll(x & y);
            }
            if(200*count>=required) out[s.index]=1;
        }
    }
    return 0;
}
