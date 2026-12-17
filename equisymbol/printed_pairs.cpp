// First-occurrence brackets in one direction of a pair of uncertain strings.
// Each run keeps four patterns and the full expected count of all matches.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int capacity=960, fan=4, stages=5;
struct Path {
    double weight;
    std::uint32_t code;
};
using Best=std::array<Path,fan>;

Best extend(const Best &prefix, const Best &suffix, int shift) {
    Best best{};
    for(const auto &p:prefix) {
        if(p.weight==0.0) break;
        for(const auto &s:suffix) {
            const double value=p.weight*s.weight;
            if(value<=best[fan-1].weight) break;
            int k=fan-1;
            while(k>0 && value>best[k-1].weight) {
                best[k]=best[k-1];
                --k;
            }
            best[k]={value,(p.code<<shift)|s.code};
        }
    }
    return best;
}

struct Moment {double any, count;};

// Fixed candidate against independent, nonidentical sites in the search image.
// No independent-window assumption. "first" retains overlapping earlier hits.
Moment fixed(int width,int length,const int* identity,const float* other,std::uint32_t code) {
    const float* rows[16];
    int label[16], border[16], nb=0;
    for(int d=0;d<width;++d) {
        int column=d*fan+int((code>>(2*(width-1-d)))&3U);
        label[d]=identity[column];
        rows[d]=other+length*column;
    }
    for(int d=1;d<width;++d) {
        if(std::equal(label,label+width-d,label+d)) border[nb++]=d;
    }
    double prior[capacity+1], first[16]={}, count=0;
    prior[0]=1;
    for(int j=0;j<=length-width;++j) {
        double z=rows[0][j];
        for(int d=1;d<width && z!=0.0;++d) z*=rows[d][j+d];
        count+=z;
        double f=prior[std::max(0,j+1-width)]*z;
        for(int b=0;f>0.0 && b<nb && border[b]<=j;++b) {
            const int step=border[b];
            double overlap=first[(j-step)&15];
            if(overlap==0.0) continue;
            for(int d=width-step;d<width;++d) overlap*=rows[d][j+d];
            f-=overlap;
        }
        first[j&15]=std::clamp(f,0.0,prior[j]);
        prior[j+1]=prior[j]-first[j&15];
    }
    return {1.0-prior[length-width+1],count};
}
}

extern "C" int paired(
    int m, int n, const int* identity, const float* weight,
    const float* other, const float* pairwise, double* out) {
    if(m<1 || n<1 || m>capacity || n>capacity-m) return 1;
    std::vector<Best> best(m);
    std::vector<double> powers(m*n);
    for(int i=0;i<m;++i){
        double total=0;
        for(int b=0;b<fan;++b) {
            const double value=weight[i*fan+b];
            if(!(value>=0 && value<=1) || identity[i*fan+b]<0) return 2;
            if(b>0 && value>best[i][b-1].weight) return 3;
            for(int a=0;a<b;++a) if(identity[i*fan+a]==identity[i*fan+b]) return 4;
            best[i][b]={value,std::uint32_t(b)};
            total+=value;
        }
        if(total>1.00001) return 5;
    }
    for(int t=0;t<m*n;++t) {
        const double prob=pairwise[t];
        if(!(prob>=0 && prob<=1.00001)) return 6;
        powers[t]=std::min(1.0,prob);
    }
    for(int t=0;t<m*n*fan;++t) if(!(other[t]>=0 && other[t]<=1)) return 7;
    for(int stage=0;stage<stages;++stage) {
        const int k=1<<stage;
        if(k>m || k>n) break;
        for(int i=0;i<=m-k;++i) {
            double* row=powers.data()+i*n;
            if(k>1) {
                int half=k/2;
                best[i]=extend(best[i],best[i+half],2*half);
                for(int s=0;s<=n-k;++s) row[s]*=row[half*n+half+s];
            }
            double upper=0, prob=0, mass=0, used=0;
            for(int j=0;j<=n-k;++j) upper+=row[j];
            if(upper>0) for(const auto &p:best[i]) {
                if(p.weight==0) break;
                auto f=fixed(k,n,identity+i*fan,other+i*fan*n,p.code);
                mass+=p.weight;
                used+=p.weight*f.count;
                prob+=p.weight*f.any;
            }
            double* bracket=out+2*(i*stages+stage);
            bracket[0]=std::clamp(prob,0.0,1.0);
            bracket[1]=std::clamp(prob+std::min(1.0-mass,upper-used),bracket[0],1.0);
        }
    }
    return 0;
}
