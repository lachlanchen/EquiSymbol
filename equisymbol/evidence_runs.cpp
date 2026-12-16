// All inputs are local equality classes of images, never language IDs.
// Output row i,0 is a single source. Row i,j+1 compares heading i to source j.
// Hashing is used to find possible runs. A bit is set only after comparing
// every mark in a proposed match, even when two fingerprints collide.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

namespace {
using Key = uint16_t;
using Mask = uint64_t;
constexpr int Max = 16, Width = 96, Channels = 12;
constexpr int length[8] = {1, 2, 3, 4, 6, 9, 13, 20};
constexpr Mask Q = Mask{1} << 32;
constexpr Mask Low = (Mask{1} << 16) - 1;
constexpr Mask base = 0x100000001b3ULL;
struct Slot {
    const Key *start;
    Mask fingerprint;
    Mask fields;
};
struct Field {
    int count;
    const Key *ink;
    size_t offset;
};
inline Mask bit(int j) { return Mask{1} << j; }
inline int pop(Mask a) { return __builtin_popcountll(a); }
inline void scale(float *a, int start, int stop, int count) {
    if (count > 0)
        for (int j = start; j < stop; ++j) a[j] /= count;
}

void run(int n, const Key *sequence, const int32_t *splits, float *out) {
    // A heading and its article are separate fields. Runs cannot cross cuts.
    std::array<Field, 2 * Max + 1> doc;
    std::array<Mask, 2 * Max + 1> label;
    size_t total = 0;
    for (int j=0;j<=2*n;++j) {
        auto &f=doc[j];
        f = {splits[j+1]-splits[j], sequence+splits[j], total};
        label[j] = j==0 ? Q : bit((j-1)%n + (j>n ? 16 : 0));
        if (j <= n) total += f.count;
    }
    const int stride = (n+1)*Width;
    std::fill_n(out, stride*n, 0.0f);
    if (!total) return;
    size_t capacity = 8;
    while (capacity < 3*total) capacity *= 2;
    std::vector<Slot> table(capacity);
    std::vector<Slot *> locations(total);
    std::vector<Mask> marks(total);
    for (int level=0;level<8;++level) {
        const int len = length[level];
        const int channel = Channels*level;
        Mask power=1;
        for (int j=1;j<len;++j) power*=base;
        std::fill(table.begin(), table.end(), Slot{});
        for (int j=0;j<=2*n;++j) {
            const Field &f=doc[j];
            if (f.count < len) continue;
            Mask fp=0;
            for (int k=0;k<len;++k) fp=fp*base+f.ink[k];
            for (int k=0;;++k) {
                const Key *x=f.ink+k;
                const Mask g=(fp ^ (fp>>32))*0x9e3779b97f4a7c15ULL;
                size_t index=(g ^ (g>>29)) & (capacity-1);
                Slot *r=table.data()+index;
                while (r->start && (r->fingerprint!=fp ||
                    std::memcmp(x,r->start,len*sizeof(Key))!=0)) {
                    index=(index+1)&(capacity-1);
                    r=table.data()+index;
                }
                if (j<=n) {
                    if (!r->start) *r = {x, fp, 0};
                    locations[f.offset+k]=r;
                }
                if (r->start) r->fields|=label[j];
                if (k+len>=f.count) break;
                fp = (fp - power*x[0])*base+x[len];
            }
        }
        // Each position has one support mask. Multiple hits and overlapping
        // runs from a field count once, including inside a repeated name.
        std::fill(marks.begin(), marks.end(), 0);
        for (int j=0;j<=n;++j) {
            const Field &f=doc[j];
            for (int k=0;k+len<=f.count;++k) {
                Mask m=locations[f.offset+k]->fields;
                if (m==label[j]) continue;
                for (int l=0;l<len;++l) marks[f.offset+k+l] |= m;
            }
        }
        for (int i=0;i<n;++i) {
            float *one=out+i*stride+channel;
            for (int k=0;k<doc[0].count;++k) {
                const Mask m=marks[k], t=m&Low, b=(m>>16)&Low, a=t|b;
                if (!(a&bit(i))) continue;
                const bool heading=t&bit(i);
                const int nt=pop(t), na=pop(a);
                const float w=1.0f/na;
                one[0]+=heading;
                one[1]+=bool(b&bit(i));
                one[2]+=1;
                if (heading) one[3]+=1.0f/nt;
                one[4]+=w;
                one[5]+=(na==1);
                for (int j=0;j<n;++j) if (i!=j) {
                    float *edge=one+(j+1)*Width;
                    const bool common=a&bit(j);
                    edge[6]+=heading && (t&bit(j));
                    edge[7]+=heading && (b&bit(j));
                    edge[8]+=common;
                    edge[9]+=common && na==2;
                    edge[10]+=heading && !common;
                    if (!common) edge[11]+=w;
                }
            }
            const auto &h=doc[i+1];
            for (int k=0;k<h.count;++k) {
                const Mask m=marks[h.offset+k];
                const bool q=m&Q;
                const Mask t=m&Low&~bit(i),b=(m>>16)&Low,others=b&~bit(i);
                one[6]+=q;
                one[7]+=bool(b&bit(i));
                one[8]+=bool(t);
                one[9]+=bool(others);
                one[10]+=!q && others;
                one[11]+=q||others;
                if (!(t|others)) continue;
                const float w=others ? 1.0f/pop(others):0.0f;
                for (int j=0;j<n;++j) if ((t|others)&bit(j)) {
                    float *edge=one+(j+1)*Width;
                    const bool body=b&bit(j);
                    edge[0]+=bool(t&bit(j));
                    edge[1]+=body;
                    edge[2]+=body && !q;
                    if (body) edge[3]+=w;
                    edge[4]+=1;
                    edge[5]+=body && q;
                }
            }
            scale(one, 0,6,doc[0].count);
            scale(one,6,12,h.count);
            for (int j=0;j<n;++j) if (i!=j) {
                float *edge=one+(j+1)*Width;
                scale(edge,0,6,h.count);
                scale(edge,6,12,doc[0].count);
            }
        }
    }
}
} // namespace

extern "C" int evidence_runs(int n, int count, const uint16_t *p,
                             const int32_t *s, float *out) noexcept {
    if (n<2 || n>Max || !p || !s || !out || count<0 || count>4000000 ||
        s[0]!=0 || s[2*n+1]!=count) return 1;
    for (int i=0;i<=2*n;++i) if (s[i]>s[i+1]) return 1;
    try {
        run(n,p,s,out);
    } catch (...) {
        return 2;
    }
    return 0;
}
