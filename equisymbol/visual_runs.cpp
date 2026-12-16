// Conditional moments of repeated visual patterns and reversible line cuts.
// Only the match probabilities for marks occurring in the current question
// need to leave the device. No path enumeration or text conversion.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int window = 960, dimensions = 18;
using probs = double;
using Features = float[dimensions];

void positional(Features* z, int count, bool question) {
    for (int i = 0; i < count; ++i) {
        z[i][0] = question;
        z[i][1] = i == 0;
        z[i][2] = i == count - 1;
        z[i][3] = std::nearbyint(255.0 * i / std::max(1, count-1)) / 255.0;
        z[i][4] = std::nearbyint(255.0 / std::sqrt(i+1.0)) / 255.0;
        z[i][5] = std::nearbyint(255.0 / std::sqrt(count-i)) / 255.0;
        z[i][6] = std::nearbyint(255.0 * count / 1024.0) / 255.0;
        z[i][7] = i % 192 == 0;
    }
}

// Match a fixed pattern at least once in a string of independent, possibly
// different draws. lead[j] is the mass of the window starting at j. The
// classes themselves need not have a uniform prior. -1 has probability zero.
double occurs(const int32_t* pattern, int k, int n, const double* lead, const float* match) {
    int shifts[16], borders=0;
    for (int d=1; d<k; ++d)
        if (std::equal(pattern,pattern+k-d,pattern+d)) shifts[borders++]=d;
    double first[16]={}, unseen[window+1];
    unseen[0]=1;
    double total=0;
    for (int j=0; j<=n-k; ++j) {
        double f=unseen[std::max(0,j+1-k)]*lead[j];
        // The first hit can overlap the new window only by a self-border.
        if (f>0) for(int b=0;b<borders && shifts[b]<=j;++b) {
            int d=shifts[b];
            double overlap=first[(j-d)&15];
            if (overlap==0) continue;
            for (int r=k-d; r<k; ++r) overlap*=match[r*n+j+r];
            f-=overlap;
        }
        f=std::clamp(f,0.0,unseen[j]);
        first[j&15]=f;
        unseen[j+1]=unseen[j]-f;
        total+=f;
    }
    return std::clamp(total,0.0,1.0);
}

int runs(const int32_t* q, int m, int n, const float* match, Features* output) {
    if (m<1 || n<1 || m>window || n>window-m) return 0;
    positional(output,m,true);
    positional(output+m,n,false);
    std::vector<probs> mass(m*n);
    for(int i=0;i<m*n;i++) {
        double p=match[i];
        if(!(p>=0 && p<=1)) return 0;
        mass[i]=p;
    }
    std::array<int,window> group{},next{};
    for (int i=0;i<m;i++) {
        if(q[i]<-1) return 0;
        if(q[i]==-1)for(int j=0;j<n;++j)if(match[i*n+j]!=0)return 0;
        group[i]=i;
        for(int j=0;j<i;++j) if(q[i]==q[j]) {
            if(!std::equal(match+i*n,match+(i+1)*n,match+j*n))return 0;
            group[i]=j; break;
        }
    }
    for (int k=1,col=8;k<=std::min({16,m,n});k*=2,col+=2) {
        double column[window]={};
        if(k>1) {
            int h=k/2;
            for(int i=0;i<=m-k;++i) {
                // Diagonal products for length k. Increasing i preserves
                // the shorter windows needed for every subsequent product.
                double* row=mass.data()+n*i;
                for(int j=0;j<=n-k;++j) row[j]*=row[h*n+h+j];
                next[i]=i;
                if(group[i]<i) for(int j=group[i];j<i;++j)
                    if(group[j]==group[i] && group[j+h]==group[i+h]){
                        next[i]=j; break;
                    }
            }
            group.swap(next);
        }
        for(int i=0;i<=m-k;++i) {
            if(group[i]==i) {
                auto row=mass.data()+n*i;
                for (int j=0;j<=n-k;++j) column[j]+=row[j];
                output[i][col]=occurs(q+i,k,n,row,match+i*n);
            } else output[i][col]=output[group[i]][col];
            output[i+k-1][col+1]=output[i][col];
        }
        for (int j=0;j<=n-k;++j) {
            if(column[j]>1.00008) return 0;
            output[m+j][col]=output[m+j+k-1][col+1]=std::min(1.0,column[j]);
        }
    }
    return 1;
}

using Logits = float[4];
using Location = int32_t[7];
using Extent = int32_t[6];  // left top right bottom normalized-ink-width normalized-width
struct Peak {int i; double p,x,w; bool gap;};
inline double logistic(double x) {return 1.0/(1.0+std::exp(-std::clamp(x,-60.0,60.0)));}
int detect(const Logits* loc,int rows,int steps,const Extent* lines,
           const uint8_t* ink,int width,int height, Location* coords,int limit) {
    if(width<1 || width>32768 || height<1 || int64_t(width)*height>32000000 ||
         rows<1 || rows>512 || steps<1 || steps>16384 || limit<1 || limit>32768) return -1;
    int count=0;
    std::vector<double> density(width),cost(width+1);
    for(int r=0;r<rows;++r) {
        const auto& e=lines[r];
        int left=e[0],top=e[1],right=e[2],bottom=e[3],active=e[4],n=e[5]/2;
        if(n<1 || n>steps || top<0 || bottom<=top || bottom>height ||
           left<0 || right<=left || right>width || active<1 || active>n*2) return -1;
        double scale=double(active)/(right-left);
        std::vector<double> gate(n);
        auto L=loc+r*steps;
        for(int j=0;j<n;j++) {
            for(float a:L[j]) if(!std::isfinite(a))return -1;
            gate[j]=logistic(L[j][0]);
        }
        std::vector<int> candidates;
        for(int j=0;j<n;++j) if(gate[j]>=0.25 && (j==0 || gate[j]>gate[j-1])
                    && (j==n-1 || gate[j]>=gate[j+1])) candidates.push_back(j);
        std::stable_sort(candidates.begin(),candidates.end(),[&](int a,int b){return gate[a]>gate[b];});
        std::vector<int> taken(n,-1);
        std::vector<Peak> hits;
        for(int j:candidates) {
            double x=2*(j+0.5+std::clamp(double(L[j][1]),-0.5,0.5));
            double w=16*std::exp(std::clamp(double(L[j][2]),-2.0,1.4));
            bool ok=true;
            for(int a=std::max(0,j-21);a<std::min(n,j+22);++a) if(taken[a]!=-1) {
                const auto& c=hits[taken[a]];
                if(std::abs(x-c.x)<0.30*(w+c.w)){ok=false;break;}
            }
            if(!ok)continue;
            taken[j]=int(hits.size());
            hits.push_back({j,gate[j],x,w,logistic(L[j][3])>0.5});
        }
        if(hits.empty())continue;
        int m=int(hits.size());
        if(count+m>limit)return -2;
        std::sort(hits.begin(),hits.end(),[](auto& a,auto& b){return a.i<b.i;});
        std::fill(density.begin(),density.end(),0);
        for(int y=top;y<bottom;++y)for(int x=0;x<width;++x)density[x]+=ink[y*width+x];
        cost[0]=density[0]; cost[width]=density[width-1];
        for(int x=1;x<width;++x)cost[x]=density[x]+density[x-1];
        std::vector<double> lo(m),hi(m);
        for(int j=0;j<m;++j) {
            auto& h=hits[j];
            h.x=(h.x-12.0)/scale+left; h.w/=scale;
            if(j && !(h.x>hits[j-1].x))return -1;
            lo[j]=h.x-h.w/2; hi[j]=h.x+h.w/2;
        }
        for(int j=0;j+1<m;++j) {
            double w=std::min(hits[j].w,hits[j+1].w);
            int a=std::max(0,int(std::floor(hits[j].x))+1);
            int b=std::min(width,int(std::floor(hits[j+1].x)));
            if(a>b || lo[j+1]-hi[j]>=0.35*w)continue;
            double x=(hi[j]+lo[j+1])/2;
            int base=std::clamp(int(std::nearbyint(x)),a,b);
            int rad=std::min(3,int(w*0.13)), at=base;
            auto better=[&](int u,int v){
                double d=std::abs(u-x),f=std::abs(v-x);
                return cost[u]!=cost[v] ? cost[u]<cost[v] : (d!=f?d<f:u<v);
            };
            for (int v=std::max(a,base-rad);v<=std::min(b,base+rad);++v) if(better(v,at)) at=v;
            lo[j+1]=hi[j]=at;
        }
        for(int j=0;j<m;++j) {
            int a=std::clamp(int(std::nearbyint(lo[j])),0,width-1);
            int b=std::clamp(int(std::nearbyint(hi[j])),a+1,width);
            int32_t* v=coords[count++];
            v[0]=r; v[1]=hits[j].i; v[2]=hits[j].gap;
            v[3]=a;v[4]=top;v[5]=b;v[6]=bottom;
        }
    }
    return count;
}
}

extern "C" int expected_runs(const int32_t* classes, int m,int n,const float* p, Features* out) {
    try{return runs(classes,m,n,p,out);}catch(...){return 0;}
}
extern "C" int find_cuts(const Logits* logits, int rows,int steps,const Extent* lines,
                         const uint8_t* ink,int width,int height,Location* out,int limit) {
    try{return detect(logits,rows,steps,lines,ink,width,height,out,limit);}catch(...){return -1;}
}
