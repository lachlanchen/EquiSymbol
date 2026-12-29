// Merge the visual directions in one query position without building a
// global list of positions. Only the supplied sorted postings are read.
// No decoded strings, external libraries, dynamic code or model state.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>

namespace {
using u32 = std::uint32_t;
using i32 = std::int32_t;
using u64 = std::uint64_t;
constexpr int width = 7900;
constexpr int max_page = 8192;
constexpr int fan = 5;
constexpr int max_q = 96;
constexpr int channels = 5;
constexpr int columns = 2 * channels + 1;
constexpr u32 none = std::numeric_limits<u32>::max();

struct Cursor {
    u32 next = none, at = 0, last = 0;
    double coeff = 0.0;
};

struct Prefix {
    u32 row;
    int hard;
    double single, pair;
};

// Match NumPy's float64 reduceat convention on this target. A segment
// starts with its first term, then adds a pairwise reduction of the tail.
// Round at every node. The ABI never requests floating-point contraction.
double sum(const double* x, unsigned n) noexcept {
    if(n<8) {
        double acc=0;
        for(unsigned j=0;j<n;++j) acc+=x[j];
        return acc;
    }
    if(n>128) {
        unsigned half=n/2/8*8;
        return sum(x,half)+sum(x+half,n-half);
    }
    double row[8];
    std::copy(x,x+8,row);
    unsigned j=8;
    for(;j+7<n;j+=8)
        for(unsigned k=0;k<8;k++) row[k]+=x[j+k];
    double a=(row[0]+row[1])+(row[2]+row[3]);
    double b=(row[4]+row[5])+(row[6]+row[7]);
    double answer=a+b;
    for(;j<n;++j) answer+=x[j];
    return answer;
}

inline double reduce(const double* x,unsigned n) noexcept {
    return n==0 ? 0 : (n==1 ? x[0] : x[0]+sum(x+1,n-1));
}

using group = std::array<Cursor,fan>;
// Read matches with equal address in stable query-column then file order.
inline u32 first(const group &g) {
    u32 a = std::min(g[0].next,g[1].next);
    u32 b = std::min(g[2].next,g[3].next);
    return std::min(std::min(a,b),g[4].next);
}
}

extern "C" int ordered_postings_v1(
    int pages, int terms, u32 events, const u32 *end, const u32 *offsets,
    const u32 *codes, const i32 *label, const i32 *weight, double *result,
    u64 *work) noexcept {
    if (pages<1 || pages>2048 || terms<1 || terms>max_q ||
        events>fan*(1u<<23) || !end || !offsets || !codes || !label ||
        !weight || !result || !work) return 1;
    if (offsets[0]!=0 || offsets[width]!=events) return 2;
    if (end[pages-1]>(1u<<23)) return 3;
    std::array<group,max_q> heads{};
    for(int t=0;t<terms;++t) {
        for(int j=0;j<fan;++j) {
            int q=fan*t+j;
            i32 k=label[q], w=weight[q];
            Cursor &h=heads[t][j];
            if(k< -1 || k>=width || w<0 || w>255) return 4;
            if(k<0 || (j>0 && !w)) continue;
            h.at=offsets[k];h.last=offsets[k+1];
            if(h.last>events || h.at>h.last) return 5;
            h.next=h.at<h.last ? codes[h.at]>>9 : none;
            h.coeff=double(w)/65025.0;
        }
    }
    // Two rows suffice. A page-specific stamp makes an absent entry zero.
    // Slots 0 and 1 always precede the first real match on this page.
    constexpr int stride=max_page+2;
    std::unique_ptr<Prefix, decltype(&std::free)> scratch(
        static_cast<Prefix*>(std::calloc(2*stride,sizeof(Prefix))), &std::free);
    if(!scratch) return 6;
    std::unique_ptr<double, decltype(&std::free)> partial(
        static_cast<double*>(std::malloc(channels*max_page*sizeof(double))), &std::free);
    if(!partial) return 6;
    u64 visits=0, matches=0;
    u32 start=0;
    for(int p=0;p<pages;++p) {
        const u32 stop=end[p];
        if (stop<start+2 || stop>start+stride) return 7;
        for (int t=0;t<terms;++t) {
            group &g=heads[t];
            const u32 tag=2+p*(max_q+2)+t;
            const Prefix *before=scratch.get()+((t+1)&1)*stride;
            Prefix *now=scratch.get()+(t&1)*stride;
            double *stats=result+(t*pages+p)*columns;
            std::fill(stats,stats+columns,0.0);
            unsigned count=0;
            for(u32 pos=first(g);pos<stop;pos=first(g)) {
                if(pos<start+2) return 8;
                const u32 i=pos-start;
                int hard=0;
                double pieces[fan*fan];
                unsigned count_here=0;
                for(int j=0;j<fan;++j) {
                    Cursor &h=g[j];
                    while(h.next==pos) {
                        u32 c=codes[h.at++];
                        hard+=j==0 && (c&256);
                        if(count_here>=fan*fan) return 11;
                        pieces[count_here++]=double(c&255)*h.coeff;
                        h.next=h.at<h.last ? (codes[h.at]>>9) : none;
                        if(h.next<pos) return 9;
                        ++visits;
                    }
                }
                double soft=reduce(pieces,count_here);
                const Prefix &one=before[i-1], &two=before[i-2];
                bool seen1=(one.row==tag-1), seen2=(two.row==tag-1);
                double a=seen1 ? one.single:0.0;
                double b=seen2 ? two.single:0.0;
                double d=seen1 ? one.pair:0.0;
                double e=seen2 ? two.pair:0.0;
                double pair=soft*(4*a+b)/5.0;
                double triple=soft*(4*d+e)/5.0;
                double direct=seen1 ? double(hard)*one.hard:0.0;
                now[i]={tag,hard,soft,pair};
                const double v[channels]={double(hard),direct,soft,pair,triple};
                for(int j=0;j<channels;++j) {
                    partial.get()[j*max_page+count]=v[j];
                    stats[j+channels]=std::max(stats[j+channels],v[j]);
                }
                ++count;
                ++matches;
            }
            for(int j=0;j<channels;++j)
                stats[j]=reduce(partial.get()+j*max_page,count);
            stats[2*channels]=count;
        }
        start=stop;
    }
    for(int t=0;t<terms;t++) if(first(heads[t])!=none) return 10;
    work[0]=visits; work[1]=matches;
    return 0;
}
