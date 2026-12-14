// Exact physical-image mode for the four-coordinate, prime-field head.
// Scores use the same three sequential float additions as FrequencyCode.combine.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
constexpr int P = 223, N = 48348, L = P * 4;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline int mod(int x) { return x < 0 ? (x + 2 * P) % P : x % P; }
inline int half(int x) { return (x + (x & 1) * P) / 2; }
inline float add(float a, float b, float c, float d) { return ((a + b) + c) + d; }

struct Winner {
    float best = -std::numeric_limits<float>::infinity();
    int index = -1, ties = 0, evaluated = 0;
    inline void update(int i, float v) {
        ++evaluated;
        if (v > best) {
            index = i;
            best = v;
            ties = 1;
        } else if (v == best) {
            ++ties;
            if (index > i) {
                index = i;
                best = v;
            }
        }
    }
};

inline float mass(const float* row, int a, int b) {
    return add(row[a],row[P+b],row[2*P+mod(a+b)],row[3*P+mod(a+2*b)]);
}

int scan(const float* row, int direct_count, const int32_t* own, int tick, int* visited,
         Winner& winner, float& bound) {
    for (int i=0;i<direct_count;++i) winner.update(own[i],row[L+i]);
    float maximum[4];
    for (int k=0;k<4;++k) {
        const float* h=row+P*k;
        maximum[k]=*std::max_element(h,h+P);
    }
    bound=add(maximum[0],maximum[1],maximum[2],maximum[3]);
    if (winner.best>bound) return 0;
    int ranks[4][P];
    for (auto& field:ranks) std::iota(field,field+P,0);
    auto examine=[&](int a,int b) {
        const int j=a*P+b;
        if (j<N && visited[j] < tick) {
            visited[j]=tick;
            winner.update(j,mass(row,a,b));
        }
    };
    int previous=0;
    for (int count: {1,4,16}) {
        float low[4];
        for (int k=0;k<4;++k) {
            const float* h=row+P*k;
            int* p=ranks[k];
            std::partial_sort(p+previous,p+count+1,p+P,
                               [&](int a,int b){return h[a]>h[b];});
            low[k]=h[p[count]];
        }
        // Invert each pair of coordinates. A direct row can never re-enter here.
        for (int s=0;s<count;++s) {
            for (int t=(s<previous?previous:0);t<count;++t) {
                int a=ranks[0][s], b=ranks[1][t], c=ranks[2][t], d=ranks[3][t];
                examine(a,b);
                examine(a,mod(c-a));
                examine(a,half(mod(d-a)));
                b=ranks[1][s];
                examine(mod(c-b),b);
                examine(mod(d-2*b),b);
                c=ranks[2][s];
                examine(mod(2*c-d),mod(d-c));
            }
        }
        previous=count;
        bound=std::max({add(maximum[0],low[1],low[2],low[3]),
                        add(low[0],maximum[1],low[2],low[3]),
                        add(low[0],low[1],maximum[2],low[3]),
                        add(low[0],low[1],low[2],maximum[3])});
        if (winner.best>bound) return count;
    }
    for (int i=0;i<N;++i) {
        if (visited[i]<tick) winner.update(i,mass(row,i/P,i%P));
    }
    bound=-std::numeric_limits<float>::infinity();
    return P;
}
} // namespace

extern "C" int field_search(int rows, int direct_count, const int32_t* own,
                            const float* scores, int32_t* report, float* tops) {
    if (rows<=0 || rows>1048576 || direct_count<0 || direct_count>=N ||
        !scores || !report || !tops || (direct_count>0 && !own)) return 1;
    std::array<int,N> visited{};
    for (int i=0;i<direct_count;++i) {
        const int j=own[i];
        if (j<0 || j>=N || visited[j]) return 2;
        visited[j]=std::numeric_limits<int>::max();
    }
    for (int m=0;m<rows;++m) {
        const float* row=scores+static_cast<size_t>(m)*(L+direct_count);
        for (int j=0;j<L+direct_count;++j) {
            if (!std::isfinite(row[j]) ||
                (j<L && std::abs(row[j])>std::numeric_limits<float>::max()/8)) return 3;
        }
        Winner winner;
        float bound;
        int width=scan(row,direct_count,own,m+1,visited.data(),winner,bound);
        if (winner.index<0 || winner.evaluated>N ||
                (width==P && winner.evaluated!=N) || !(winner.best>bound)) return 4;
        report[4*m]=winner.index;
        report[4*m+1]=winner.ties;
        report[4*m+2]=winner.evaluated;
        report[4*m+3]=width;
        tops[2*m]=winner.best;
        tops[2*m+1]=bound;
    }
    return 0;
}
