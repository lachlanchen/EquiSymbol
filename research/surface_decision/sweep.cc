// Independent reference. Distribute every hypothetical target's mass to
// eligible actions. The union of triangles is calculated in corner coordinates,
// without the candidate solver's span identity or its stopping criterion.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace {
using Z=std::int64_t;
using Item=std::pair<int,int>;
using Range=std::pair<int,int>;

bool covers(const int* a,const int* b) noexcept {
    const Z ix=std::min(a[2],b[2])-std::max(a[0],b[0]);
    const Z iy=std::min(a[3],b[3])-std::max(a[1],b[1]);
    if (ix<=0 || iy<=0) return false;
    const Z left=a[0]-b[0], bottom=a[3]-b[3];
    const Z right=a[2]-b[2], top=a[1]-b[1];
    const Z width=std::max(a[2],b[2])-std::min(a[0],b[0]);
    const Z height=std::max(a[3],b[3])-std::min(a[1],b[1]);
    const Z cut=std::max<Z>(0,-left*top)+std::max<Z>(0,left*bottom)
               +std::max<Z>(0,right*top)+std::max<Z>(0,-right*bottom);
    return 2*width*height-cut<=4*ix*iy;
}

struct Axis {
    std::vector<Item> v;
    Range get(int l,int r) const {
        return {std::lower_bound(v.begin(),v.end(),Item(2*l,-1))-v.begin(),
                std::upper_bound(v.begin(),v.end(),Item(2*r,6400))-v.begin()};
    }
};

int sum(int n,int m,const int* xy,const Z* votes,Z* result) {
    static_assert(sizeof(int)==4);
    if (n<=0 || n>6400 || m<=0 || m>8) return -1;
    std::array<Axis,2> axes;
    for (int i=0;i<n;++i) {
        const int *b=xy+4*i;
        if (b[0]<0 || b[1]<0 || b[2]>100000000 || b[3]>100000000 ||
            b[2]<=b[0] || b[3]<=b[1]) return -2;
        for (int k=0;k<m;++k)
            if (votes[i*m+k]<0 || votes[i*m+k]>(Z(1)<<48)) return -3;
        for (int k=0;k<2;++k) axes[k].v.emplace_back(b[k]+b[k+2],i);
    }
    for (auto& a:axes) std::sort(a.v.begin(),a.v.end());
    std::fill(result,result+n*m,0);
    for (int i=0;i<n;++i) {
        const int* a=xy+4*i;
        Range x=axes[0].get(a[0],a[2]), y=axes[1].get(a[1],a[3]);
        const bool byY=(x.second-x.first>y.second-y.first);
        const auto range=byY?y:x;
        const auto& axis=axes[byY].v;
        const int other=byY?0:1;
        for (int p=range.first;p<range.second;++p) {
            int j=axis[p].second;
            const int* b=xy+4*j;
            int mid=b[other]+b[other+2];
            if (mid<2*a[other] || mid>2*a[other+2]) continue;
            if (covers(a,b))
                for (int k=0;k<m;++k) result[j*m+k]+=votes[i*m+k];
        }
    }
    return 0;
}
}
extern "C" int distribute(int n,int m,const int* xy,const Z* votes,Z* result) noexcept {
    try { return sum(n,m,xy,votes,result); }
    catch (...) { return -9; }
}
