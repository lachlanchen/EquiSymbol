// Exact ordered exterior matches on two anonymous streams.
// All lengths and penalties fit in signed 16-bit arithmetic. A zero
// matrix entry means there is no eligible endpoint at that coordinate.
#include <algorithm>
#include <cstdint>
#include <new>

namespace {
constexpr int capacity = 960;
constexpr int width = 96;
constexpr int fields = 7;
using key = int32_t;
using Point = int16_t;
using Rect = Point[fields];

template<bool rev>
void chains(const key *a, const key *b, int m, int n, Point *to, int cost) {
    // best[j] decays a previous exact endpoint to the current coordinate.
    // Match from the previous diagonal, never from the current row or column.
    int best[capacity + 1] = {};
    for (int i = 0; i < m; ++i) {
        int u = rev ? m - 1 - i : i;
        int prev = 0;
        int left = 0;
        for (int j = 0; j < n; ++j) {
            int v = rev ? n - 1 - j : j;
            const int keep = (a[u] != 0 && a[u] == b[v]) ? prev + 4 : 0;
            to[u*n + v] = static_cast<Point>(keep);
            prev = best[j];
            left = std::max(keep, std::max(prev, left) - cost);
            best[j] = left;
        }
    }
}

template<bool rev>
void bridges(const Point *l, const Point *r, int m, int n, Rect *out) {
    // Outside on the left, all k strictly earlier than the current k
    // contribute. On the right hold a decreasing deque over the next W
    // endpoints for *this* k. Treat the time-reversal symmetrically.
    constexpr int col = rev ? 4 : 3;
    constexpr int loose = rev ? 6 : 5;
    int previous[capacity] = {};
    int any[capacity] = {};
    int queue[capacity];
    for (int k = 0; k < m; ++k) {
        const int base = (rev ? m - 1 - k : k) * n;
        const Point *rhs = r + base;
        const Point *lhs = l + base;
        int start=0, end=0;
        for (int s=n - 2; s >= 1; --s) {
            const int j = rev ? n - 1 - s : s;
            const int t = rev ? j - 1 : j + 1;
            // Advance past the far end before inserting the new endpoint.
            if (start < end && (rev ? queue[start] < j - width : queue[start] > j + width))
                ++start;
            if (rhs[t]) {
                while (start < end && rhs[queue[end-1]] <= rhs[t]) --end;
                queue[end++] = t;
            }
            if (start < end) {
                const int v = rhs[queue[start]];
                if (previous[j]) {
                    const Point candidate = static_cast<Point>(previous[j] + v);
                    out[j][col] = std::max(out[j][col],candidate);
                }
                any[j]=std::max(any[j],v);
            }
            previous[j]=std::max(previous[j],int(lhs[rev ? j+1 : j-1]));
        }
    }
    for (int j=0;j<n;++j)
        if (previous[j] && any[j]) out[j][loose] = static_cast<Point>(previous[j]+any[j]);
}

void plane(const key *a, const key *b, int m, int n, Point *l, Point *r, int cost,
           uint16_t *out, int layer) {
    Rect h[capacity] = {};
    chains<false>(a,b,m,n,l,cost);
    chains<true>(a,b,m,n,r,cost);
    for(int i=0;i<m;++i) {
        for(int j=0;j<n;++j) {
            const int k = i*n+j;
            if(!l[k]) continue;
            if(j+1<n) h[j+1][0]=std::max(h[j+1][0], l[k]);
            if(j>0) h[j-1][1]=std::max(h[j-1][1], r[k]);
            h[j][2]=std::max(h[j][2],Point(l[k]+r[k]-4));
        }
    }
    bridges<false>(l,r,m,n,h);
    bridges<true>(r,l,m,n,h);
    for (int j=0;j<n;++j) {
        for (int k=0;k<fields;++k)
            out[(j*3+layer)*fields+k] = static_cast<uint16_t>(h[j][k]);
    }
}
}

extern "C" int anchors(const key *s, int m, int n, uint16_t *out) noexcept {
    if (!s || !out || m<1 || n<1 || m>=capacity || n>=capacity || m+n>capacity) return 0;
    Point *tmp=new (std::nothrow) Point[2*m*n];
    if(!tmp)return 0;
    const int d[3] = {0,2,8};
    for (int j=0;j<3;++j) plane(s,s+m,m,n,tmp,tmp+m*n,d[j],out,j);
    delete[] tmp;
    return 1;
}
