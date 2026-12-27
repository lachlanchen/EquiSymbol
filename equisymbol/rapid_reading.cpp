// Integer seams, ordered field boundaries and the two leading crop scores.
// All external buffers have a fixed shape. No allocation on the single-page path.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>

namespace {
constexpr int max_len = 8192, max_w = 16384;
constexpr double none = -std::numeric_limits<double>::infinity();
struct Pair {
    double first = none, second = none;
    void add(double x) {
        if (x > first) { second = first; first = x; }
        else if (x > second) { second = x; }
    }
    void include(const Pair& p) { add(p.first); add(p.second); }
};
}

// The window [i, i+cap) consists of a suffix in one block and (possibly)
// one prefix of the next. The two best values include distinct equal sites.
// The output score for a row is monotone in the end logit. Revisit only the
// winning row for its earliest end, including ties caused by rounding.
extern "C" int rapid_top2(const float *ab, int n, int cap, double *out) noexcept {
    if (n < 1 || n > 512 || cap < 1 || cap > 128) return 1;
    Pair starts[512], ends[512];
    for (int j=0;j<n;++j) {
        if (!std::isfinite(ab[j*2]) || !std::isfinite(ab[j*2+1])) return 2;
        if ((j%cap)!=0) starts[j]=starts[j-1];
        starts[j].add(ab[j*2+1]);
    }
    for (int j=n-1;j>=0;--j) {
        if (j+1<n && (j+1)%cap!=0) ends[j]=ends[j+1];
        ends[j].add(ab[j*2+1]);
    }
    Pair result;
    int left=0;
    for (int i=0;i<n;++i) {
        int j=std::min(i+cap,n)-1;
        Pair row=ends[i];
        if (j/cap!=i/cap) row.include(starts[j]);
        double x=ab[2*i];
        if (x+row.first > result.first) left=i;
        result.add(x+row.first);
        result.add(x+row.second);
    }
    int right=left;
    while (right<std::min(left+cap,n) &&
           static_cast<double>(ab[2*left])+ab[2*right+1] < result.first) ++right;
    if (right>=std::min(left+cap,n)) return 3;
    out[0]=left; out[1]=right+1;
    out[2]=result.first; out[3]=result.second;
    return 0;
}

extern "C" int rapid_fields(const float *columns, int n, int *cuts, double *score) noexcept {
    if (n<0 || n>max_len) return 1;
    double dp[max_len+1];
    int choices[5][max_len+1];
    dp[0]=0;
    std::fill(dp+1,dp+n+1,none);
    for (int field=0;field<5;++field) {
        int start=0;
        double prefix=0, high=none;
        for (int j=0;j<=n;++j) {
            if (j) prefix+=columns[5*(j-1)+field];
            if (!std::isfinite(prefix)) return 2;
            const double v=dp[j]-prefix;
            if (v>=high) {high=v;start=j;}
            choices[field][j]=start;
            dp[j]=high+prefix;
        }
    }
    cuts[5]=n;
    for (int i=4;i>=0;--i) cuts[i]=choices[i][cuts[i+1]];
    score[0]=dp[n];
    return 0;
}

extern "C" int rapid_boxes(const uint8_t *pages, int lines, int width,
                          const int64_t *site, int n, int *out) noexcept {
    if (lines<1 || lines>32 || width<1 || width>max_w || n<0 || n>max_len) return 1;
    for (int i=0;i<n;++i) {
        int64_t r=site[3*i], c=site[3*i+1], w=site[3*i+2];
        if (r<0 || r>=lines || c<0 || c>=width || w<1 || w>64) return 2;
        if (i && (r<site[3*i-3] || (r==site[3*i-3] && c<=site[3*i-2]))) return 2;
    }
    int cross[max_w];
    uint8_t ink[max_w];
    int lo=0;
    while (lo<n) {
        int line=site[3*lo],hi=lo+1;
        while (hi<n && site[3*hi]==line) ++hi;
        const auto *p=pages+32*width*line;
        std::fill(cross,cross+width,0);
        std::fill(ink,ink+width,0);
        for (int j=0;j<32;++j,p+=width) {
            for (int x=0;x<width;++x) ink[x]|=p[x];
            for (int x=1;x<width;++x) cross[x]+=std::min(p[x-1],p[x]);
        }
        int begin=0,end=width;
        while (begin<width && !ink[begin]) ++begin;
        if (begin==width) return 3;
        while (end>begin && !ink[end-1]) --end;
        begin=std::min(begin,static_cast<int>(site[3*lo+1]));
        end=std::max(end,static_cast<int>(site[3*(hi-1)+1]+1));
        for (int i=lo;i<hi;++i) {
            int finish=end;
            if (i+1<hi) {
                const int x0=site[3*i+1], w0=site[3*i+2];
                const int x1=site[3*i+4], w1=site[3*i+5];
                const int target=x0-w0/2+w0+x1-w1/2;
                std::tuple<int,int,int> best{10000,0,0};
                for (int x=x0+1;x<=x1;++x) {
                    auto key=std::make_tuple(cross[x],std::abs(2*x-target),std::max(x-x0,x1-x));
                    if (key<best) {best=key;finish=x;}
                }
            }
            int a=begin,b=finish;
            while (a<b && !ink[a]) ++a;
            if (a==b) a=begin;
            else while (b>a && !ink[b-1]) --b;
            out[4*i]=a; out[4*i+1]=line*32;
            out[4*i+2]=b; out[4*i+3]=line*32+32;
            begin=finish;
        }
        lo=hi;
    }
    return 0;
}
