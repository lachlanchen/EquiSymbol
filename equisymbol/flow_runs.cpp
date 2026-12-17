// Query patterns whose initial window mass is tiny can be omitted from
// the union calculation. Each omitted start costs at most 2^(-36) in
// absolute union probability. Column features use the complete mass.
#include <memory>
#include "visual_runs.cpp"
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace {
struct Recent {int index; double before, first;};

double sparse(const int32_t* w,int k,int n,const double* row,const float* match) {
    unsigned mask=0;
    for(int d=1;d<k;++d)
        if(std::equal(w,w+k-d,w+d)) mask|=1u<<d;
    // Margin for the at most 15 binary64 multiplies in the product.
    constexpr double epsilon=(1.-1.e-12)*0x1p-36;
    double unseen=1,total=0;
    Recent list[16];
    int head=0,tail=0;
    auto admit=[&](int j) {
        while(head<tail && j-list[head&15].index>=k) ++head;
        double f=(head==tail?unseen:list[head&15].before)*row[j];
        if(mask && f>0.) for(int i=tail-1;i>=head;--i) {
            auto& prior=list[i&15];
            int d=j-prior.index;
            if(!(mask&(1u<<d))) continue;
            double a=prior.first;
            for(int r=k-d;r<k;++r) a*=match[r*n+j+r];
            f-=a;
        }
        f=std::clamp(f,0.,unseen);
        list[(tail++)&15]={j,unseen,f};
        unseen-=f;
        total+=f;
    };
    int j=0;
#ifdef __AVX2__
    auto e=_mm256_set1_pd(epsilon);
    for(;j+3<=n-k;j+=4) {
        auto v=_mm256_loadu_pd(row+j);
        unsigned bits=unsigned(_mm256_movemask_pd(_mm256_cmp_pd(v,e,_CMP_GT_OQ)));
        while(bits) {
            admit(j+__builtin_ctz(bits));
            bits&=bits-1;
        }
    }
#endif
    for(;j<=n-k;++j) if(row[j]>epsilon)admit(j);
    return std::clamp(total,0.,1.);
}

// Reuse identical prefixes and positional channels without changing the
// dense reader. The contraction of each column keeps the original order.
int sparse_rows(const int32_t* q,int m,int n,const float* match,Features* out) {
    if(m<1 || m>=window || n<1 || n>window-m)return 0;
    positional(out,m,true);
    positional(out+m,n,false);
    std::unique_ptr<double[]> a(new double[m*n]);
    unsigned bad=0;
    for(int i=0;i<m*n;++i) {
        float v=match[i];
        bad|=unsigned(!(v>=0&&v<=1));
        a[i]=v;
    }
    if(bad)return 0;
    std::array<int,window> id{},next{};
    for(int i=0;i<m;++i) {
        if(q[i]<-1)return 0;
        auto row=match+i*n;
        if(q[i]==-1 && std::any_of(row,row+n,[](float t){return t!=0;}))return 0;
        id[i]=i;
        for(int l=0;l<i;++l) if(q[i]==q[l]) {
            if(!std::equal(row,row+n,match+l*n))return 0;
            id[i]=l; break;
        }
    }
    for(int width=1,col=8;width<=std::min({16,m,n});width*=2,col+=2) {
        if(width>1) {
            int h=width/2;
            for(int i=0;i<=m-width;++i) {
                double* left=a.get()+i*n;
                const double* right=left+h*n+h;
                for(int j=0;j<=n-width;++j)left[j]*=right[j];
                next[i]=i;
                for(int z=id[i];z<i;++z)if(id[z]==id[i]&&id[z+h]==id[i+h]){
                    next[i]=z; break;
                }
            }
            id.swap(next);
        }
        double sums[window]={};
        for(int i=0;i<=m-width;++i) {
            if(id[i]==i) {
                const double* v=a.get()+i*n;
                for(int j=0;j<=n-width;++j)sums[j]+=v[j];
                out[i][col]=sparse(q+i,width,n,v,match+i*n);
            } else out[i][col]=out[id[i]][col];
            out[i+width-1][col+1]=out[i][col];
        }
        for(int j=0;j<=n-width;++j) {
            if(sums[j]>1.00008)return 0;
            out[m+j][col]=out[m+j+width-1][col+1]=float(std::min(1.,sums[j]));
        }
    }
    return 1;
}
}
extern "C" int sparse_runs(const int32_t* classes,int m,int n,const float* p,Features* out) {
    if(!classes||!p||!out)return 0;
    try{return sparse_rows(classes,m,n,p,out);}catch(...){return 0;}
}
