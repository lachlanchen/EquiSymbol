// Two interval decisions over a measured page. No character or word lookup.
// All input-output buffers have fixed capacity. Empty is a separate decision
// competing with every same-line interval up to length 32.
using Byte=unsigned char;
constexpr int PAGE=16384, IN=268, KEY=24, SPAN=32, D=64, H=48;
constexpr int PARAM=130530;
extern "C" float expf(float);
extern "C" float logf(float);

namespace {
alignas(64) float weights[PARAM];
alignas(64) Byte input[PAGE+KEY][IN];
alignas(64) int lines[PAGE];
alignas(64) float hidden[PAGE][D], identity[PAGE+KEY][H];
alignas(64) float a[PAGE][D], b[PAGE][D];
alignas(64) float out[2][PAGE*SPAN+1];
int pageSize;
int winner[2];
float prob[2], absent[2];

using Quad=float __attribute__((vector_size(16),may_alias));
inline float sq(float z){return z*z;}
inline float hi(float a,float b){return a>b?a:b;}
inline float lo(float a,float b){return a<b?a:b;}
inline float swish(float x){return x/(1.0f+expf(-x));}

template<int M,int N>
inline void product(const float *x,const float *matrix,float *result){
    static_assert(N%4==0);
    auto y=reinterpret_cast<Quad*>(result);
    auto w=reinterpret_cast<const Quad*>(matrix);
    for(int i=0;i<M;++i){
        Quad u={x[i],x[i],x[i],x[i]};
        for(int j=0;j<N/4;++j) y[j]+=u*w[i*(N/4)+j];
    }
}

template<int M,int N>
inline const float* affine(const float *x,const float *w,float *result){
    for(int j=0;j<N;++j)result[j]=w[N*M+j];
    product<M,N>(x,w,result);
    return w+M*N+N;
}

template<int N>
inline const float* norm(const float *x,const float *w,float *result){
    float mean=0.f,ss=0.f;
    for(int i=0;i<N;++i)mean+=x[i];
    mean/=N;
    for(int i=0;i<N;++i)ss+=sq(x[i]-mean);
    float scale=1.f/__builtin_sqrtf(ss/N+1.e-5f);
    for(int i=0;i<N;++i)result[i]=(x[i]-mean)*scale*w[i]+w[N+i];
    return w+2*N;
}

const float* see(const Byte *cell,float *h,float *e){
    alignas(16) float x[256], first[96];
    int ink=0;
    for(int i=0;i<256;++i){x[i]=cell[i]/255.f; ink|=cell[i];}
    const float *w=affine<256,96>(x,weights,first);
    w=norm<96>(first,w,first);
    for(float& v:first)v=swish(v);
    w=affine<96,D>(first,w,h);
    w=norm<D>(h,w,h);
    for(int i=0;i<H;++i)e[i]=0;
    if(ink){
        product<D,H>(h,w,e);
        float s=0.f;
        for(int i=0;i<H;++i)s+=sq(e[i]);
        s=1.f/hi(__builtin_sqrtf(s),1.e-5f);
        for(int i=0;i<H;++i)e[i]*=s;
    }
    return w+D*H;
}

inline float dot(int n,int start,int j,int k){
    if(j<start||j>=n||lines[start]!=lines[j])return 0;
    const Quad* x=reinterpret_cast<const Quad*>(identity[j]);
    const Quad* y=reinterpret_cast<const Quad*>(identity[PAGE+k]);
    Quad sum={0,0,0,0};
    for(int u=0;u<H/4;++u)sum+=x[u]*y[u];
    return (sum[0]+sum[1])+(sum[2]+sum[3]);
}

void relation(int n,int i,int k,float *v){
    for(int j=0;j<D;++j)v[j]=hidden[i][j];
    for(int j=0;j<12;++j)v[D+j]=input[i][256+j]/255.f;
    v+=D+12;
    for(int j=0;j<2*KEY;++j)v[j]=0;
    float total=0,soft=0,left=0,right=0,bestL=0,bestR=0,weak=1.e6f,covered=0;
    for(int j=0;j<k;++j){
        int m=i+j;
        float z=dot(n,i,m,j), l=dot(n,i,m-1,j), r=dot(n,i,m+1,j);
        float s=hi(z,hi(l,r));
        v[j]=z;v[KEY+j]=s;
        total+=z;soft+=s;left+=l;right+=r;
        bestL=hi(bestL,total-left);bestR=hi(bestR,total-right);
        covered+=(m<n && lines[m]==lines[i]);
        weak=lo(weak,z);
    }
    v+=2*KEY;
    v[0]=total/k;v[1]=soft/k;v[2]=(left+bestL)/k;v[3]=(right+bestR)/k;
    v[4]=covered/k;v[5]=weak;v[6]=float(k)/KEY;v[7]=total/__builtin_sqrtf(float(KEY));
}

const float* context(int n,const float *w,int dilation){
    for(int j=0;j<n;++j)norm<D>(a[j],w,b[j]);
    w+=2*D;
    for(int j=0;j<n;++j){
        alignas(16) float m[D],x[D];
        for(int u=0;u<D;++u) m[u]=w[3*D*D+u];
        for(int t=0;t<3;++t){
            int k=j+(t-1)*dilation;
            if(k>=0 && k<n)product<D,D>(b[k],w+t*D*D,m);
        }
        for(float& v:m)v=swish(v);
        affine<D,D>(m,w+3*D*D+D,x);
        for(int u=0;u<D;++u)a[j][u]+=x[u];
    }
    return w+4*D*D+2*D;
}

void walsh(float *v){
    for(int step=1;step<SPAN;step*=2){
        for(int i=0;i<SPAN;i+=2*step)for(int j=0;j<step;++j){
            float l=v[i+j],r=v[i+step+j];
            v[i+j]=l+r;v[i+step+j]=l-r;
        }
    }
    for(int j=0;j<SPAN;++j)v[j]*=3.f/__builtin_sqrtf(float(SPAN));
}

void decide(int role,int count){
    const float *z=out[role];
    int top=0;
    for(int j=1;j<=count;++j)if(z[j]>z[top])top=j;
    double sum=0.;
    for(int j=0;j<=count;++j)if(z[j]>-1.e10f)sum+=expf(z[j]-z[top]);
    winner[role]=(top==count)?-2:top;
    prob[role]=1./sum;
    absent[role]=expf(z[count]-z[top])/sum;
}
} // namespace

extern "C" int address(int what){
    switch(what){
        case 0:return (int)weights;
        case 1:return (int)input;
        case 2:return (int)lines;
        case 3:return (int)input[PAGE];
        case 4:return (int)winner;
        case 5:return (int)prob;
        case 6:return (int)absent;
        case 7:return (int)out[0];
        case 8:return (int)out[1];
        default:return -1;
    }
}

extern "C" int prepare(int n){
    pageSize=0;
    if(n<1||n>PAGE)return 0;
    for(int j=0;j<n;++j){
        if(lines[j]<0||(j&&lines[j]<lines[j-1]))return 0;
        see(input[j],hidden[j],identity[j]);
    }
    return pageSize=n;
}

extern "C" int ask(int k){
    const int n=pageSize;
    if(k<1||k>KEY||!n)return 0;
    const float *w=weights;
    for(int i=0;i<k;++i){
        alignas(16) float h[D];
        w=see(input[PAGE+i],h,identity[PAGE+i]);
    }
    constexpr int JOINT=D+12+KEY*2+8;
    for(int i=0;i<n;++i){
        alignas(16) float row[JOINT];
        relation(n,i,k,row);
        affine<JOINT,D>(row,w,a[i]);
    }
    w+=JOINT*D+D;
    for(int d=1;d<=16;d*=2)w=context(n,w,d);
    float summary[D*2];
    for(int j=0;j<D;++j){summary[j]=0;summary[D+j]=-1.e4f;}
    for(int i=0;i<n;++i){
        norm<D>(a[i],w,b[i]);
        for(int j=0;j<D;++j){
            summary[j]+=b[i][j];
            summary[D+j]=hi(summary[D+j],b[i][j]);
        }
    }
    for(int j=0;j<D;++j)summary[j]/=n;
    w+=2*D;
    for(int i=0;i<n;++i){
        alignas(16) float v[2*SPAN];
        affine<D,2*SPAN>(b[i],w,v);
        for(int r=0;r<2;++r){
            walsh(v+r*SPAN);
            for(int t=0;t<SPAN;++t)
                out[r][i*SPAN+t]=(i+t<n && lines[i]==lines[i+t])?v[r*SPAN+t]:-__builtin_inff();
        }
    }
    w+=(D+1)*2*SPAN;
    if(w+4*D+2!=weights+PARAM)return 0;
    for(int r=0;r<2;++r){
        float s=w[4*D+r];
        for(int t=0;t<D*2;++t)s+=summary[t]*w[2*t+r];
        out[r][n*SPAN]=2.f*s+logf(n*SPAN);
        decide(r,n*SPAN);
    }
    return n;
}
