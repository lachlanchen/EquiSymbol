// Compiled locally only for the measured CPU comparison. Input edges are integers.
// Both paths use the same pair predicate. The full solver exploits symmetry.
#include <algorithm>
#include <cstdint>
#include <vector>
namespace {
using Z = std::int64_t;

struct Region {
    int left, top, right, bottom, width, height;
    Z votes;
};

inline bool shares(const Region& a, const Region& b) noexcept {
    const int x = std::min(a.right, b.right) - std::max(a.left, b.left);
    const int width = a.width + b.width;
    if (3*x < width) return false;
    const int y = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
    const int height = a.height + b.height;
    if (3*y < height) return false;
    const Z twice = Z(width-x)*height + Z(height-y)*width
                  - Z(a.width)*b.height - Z(b.width)*a.height;
    return 4*Z(x)*y >= twice;
}

int solve(const int n, const int* xy, const Z* weight, const int* order,
          int full, Z* out) {
    static_assert(sizeof(int)==4);
    if (n<=0 || n>6400) return -1;
    std::vector<Region> v(n);
    Z total=0;
    int positive=0;
    for (int k=0; k<n; ++k) {
        const int i=order[k];
        if (i<0 || i>=n) return -2;
        const int *b=xy+4*i;
        if (b[0]<0 || b[1]<0 || b[2]>100000000 || b[3]>100000000 ||
            b[0]>=b[2] || b[1]>=b[3]) return -3;
        if (weight[i]<0 || weight[i]>(Z(1)<<48)) return -4;
        v[k]={b[0],b[1],b[2],b[3],b[2]-b[0],b[3]-b[1],weight[i]};
        total+=weight[i];
        if (weight[i]>0) positive=k+1;
    }
    if (total<=0) return -5;
    Z tests=0;
    Z best=total+1;
    int winner=-1;
    if (full) {
        std::vector<Z> support(n);
        for (int k=0; k<n; ++k) {
            Z own=support[k]+v[k].votes;
            for (int t=k+1; t<n; ++t) {
                if (shares(v[k],v[t])) {
                    own+=v[t].votes;
                    support[t]+=v[k].votes;
                }
            }
            if (total-own<best) {
                best=total-own;
                winner=k;
            }
        }
        tests=Z(n)*(n-1)/2;
    } else {
        for (int k=0; k<n && best; ++k) {
            Z missed=0;
            for (int t=0; t<positive; ++t) {
                if (k==t) continue;
                ++tests;
                if (!shares(v[k],v[t])) {
                    missed+=v[t].votes;
                    // A later location loses ties, even with the same score.
                    if (missed>=best) break;
                }
            }
            if (missed<best) {
                best=missed;
                winner=k;
            }
        }
    }
    out[0]=order[winner];
    out[1]=total-best;
    out[2]=total;
    out[3]=tests;
    return 0;
}
}  // namespace

extern "C" int compare_sites(int n, const int* xy, const Z* weights, const int* order,
                             int full, Z* out) noexcept {
    try { return solve(n,xy,weights,order,full,out); }
    catch (...) { return -10; }
}
