// Independent recurrence. Counts, placement masses, local factors and the
// order of summation are different from the forward serving kernel.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <vector>
#include <array>

namespace {
using uint=std::uint32_t;
using ii=std::int32_t;
using Real=long double;
constexpr int alphabet=7900;
constexpr int maxp=8192;
constexpr int maxq=96;
constexpr Real skip[2]={.75L,.25L};

struct Step {Real x=0,y=0,z=0; int tag=-1;};
struct Cursor {int at=-1,first=0,address=-1; uint q=0;Real inv=0,w=0;};

inline Real local(const Step& s, int tag, bool primary) {
    return tag==s.tag?(primary?s.z:s.x):0;
}
}
extern "C" int denominators(double *logs) {
    // A unit-emission lattice counts every path through each rectangle:
    // D(i,j) + D(i-1,j) + D(i,j-1) - D(i-1,j-1) accumulates placements.
    const int m=maxp+1;
    std::vector<Real> weighted(m*(maxq+1)), straight(m*(maxq+1));
    std::vector<Real> prefix(m*(maxq+1)), rigid(m*(maxq+1));
    for(int i=1;i<=maxq;i++) {
        Real rw=0,rs=0;
        for(int j=1;j<=maxp;j++) {
            int a=i*m+j;
            Real x=1;
            for (int u=0;u<2&&u<i-1;u++)
                for(int v=0;v<2&&v<j-1;v++)
                    x+=.75L*skip[u]*skip[v]*weighted[a-(1+u)*m-1-v];
            weighted[a]=x;
            straight[a]=1.L+.75L*straight[a-m-1];
            rw+=weighted[a]; rs+=straight[a];
            prefix[a]=rw+prefix[a-m];
            rigid[a]=rs+rigid[a-m];
            logs[2*a]=std::log2(prefix[a]);
            logs[2*a+1]=std::log2(rigid[a]);
        }
    }
    return 0;
}

extern "C" int backwards(
    int pages, int n, uint events, const uint *end, const uint *offsets,
    const uint *codes, const ii *labels, const ii *mass,
    const std::int64_t *freq, const double *logs, double *out) {
    if(pages<1||pages>2048||n<1||n>maxq||events>5u*(1u<<23)||offsets[0]||offsets[alphabet]!=events ||end[pages-1]>(1u<<23))return 1;
    Real total=0, leading=0;
    for (int i=0;i<alphabet;i++) {
        total+=freq[i]; leading+=freq[i+alphabet];
        if(freq[i]<=0||freq[i+alphabet]<=0||offsets[i+1]<offsets[i])return 2;
    }
    std::vector<std::array<Cursor,5>> rows(n);
    for(int i=0;i<n;i++) for(int k=0;k<5;k++) {
        int d=labels[i*5+k];
        if (d<0)continue;
        if (d>=alphabet) return 3;
        auto &q=rows[i][k];
        q.at=offsets[d+1]-1;
        q.first=offsets[d];
        if (q.at>=q.first)q.address=codes[q.at]>>9;
        q.q=mass[i*5+k];
        q.inv=total/(freq[d]*65025.L);
        if(k==0)q.w=leading/freq[d+alphabet];
    }
    const int stride=maxp+2;
    std::vector<Step> lattice(stride*(n+2));
    for(int p=pages-1;p>=0;--p) {
        int lo=2+(p?end[p-1]:0),hi=end[p],m=hi-lo;
        if (m<0 || m>maxp)return 4;
        Real acc[4]={};
        for(int i=n-1;i>=0;--i) {
            auto &r=rows[i];
            for(;;) {
                int col=-1;
                for(auto &z:r) col=std::max(col,z.address);
                if(col<lo) break;
                if(col>=hi)return 5;
                Real evidence=0,winner=0;
                for(int k=4;k>=0;k--) {
                    auto &z=r[k];
                    while(z.address==col) {
                        uint word=codes[z.at--];
                        evidence+=z.inv*((word&255u)*z.q);
                        if((word>>8)&1u)winner+=z.w;
                        z.address=z.at>=z.first?int(codes[z.at]>>9):-1;
                    }
                }
                int a=i*stride+col-lo;
                const Step &r1=lattice[a+stride+1];
                Real next=1,hard=1;
                for (int dx=1;dx<=2;dx++) for(int dy=1;dy<=2;dy++) {
                    const Step &s=lattice[a+stride*dx+dy];
                    Real w=.75L*skip[dx-1]*skip[dy-1];
                    next+=w*local(s,p,false);
                    hard+=w*local(s,p,true);
                }
                auto &st=lattice[a];
                st.x=evidence*next;
                st.y=evidence*(1.L+(r1.tag==p?.75L*r1.y:0.L));
                st.z=winner*hard;
                st.tag=p;
                acc[0]+=st.x;acc[1]+=st.y;acc[2]+=st.z;acc[3]+=evidence;
            }
        }
        for(int j=0;j<4;j++) {
            if(acc[j]==0) {
               out[4*p+j]=-std::numeric_limits<double>::infinity();
            } else {
               Real baseline=j==3?std::log2(Real(n)*m):logs[2*(n*(maxp+1)+m)+(j==1)];
               out[4*p+j]=std::log2(acc[j])-baseline;
            }
        }
    }
    for(auto &g:rows)for(auto &z:g)if(z.address!=-1)return 6;
    return 0;
}
