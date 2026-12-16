// Recover candidates in the visual alphabet without storing full descriptors.
// The only external inputs are pixels and a compiled set of model arrays.
#include <stdint.h>
#include <wasm_simd128.h>

namespace {
using U = uint8_t;
using F = const float*;
using V = float __attribute__((ext_vector_type(4)));
using W = v128_t;
using Cost = int64_t;
constexpr int side=32, count=28533, dim=64, limit=4096, page=1048576;
constexpr int cap=count*dim, pixels=side*side;
struct Filter { F kernel, gain, bias; };
#include "recheck_weights.inc"
alignas(64) U input[4*page], gray[page], temp[limit*28], ink[pixels];
alignas(64) float a[32*16*16], b[32*16*16], result[dim], query[dim];
alignas(64) int8_t codes[cap];
alignas(64) U shifts[count];
alignas(64) int16_t compact[dim];
alignas(64) int candidates[count];
alignas(64) Cost estimates[count],radii[10];
double weights[limit];
struct Kernel {int first,stop;};
int32_t taps[28][limit];
Kernel span[28];
int state[10];
double values[4];

// On the interval [-3,3] reduce sin(pi x) to [-pi/2,pi/2].
// A fixed series keeps the encoder independent of the host's trigonometry.
inline double sinc(double x){
    if(x==0.)return 1.;
    if(x<0)x=-x;
    double t=x;
    if(t>2.) t-=2.;
    if(t>1.)t=1.-t;
    if(t>.5)t=1.-t;
    if(t<-.5)t=-1.-t;
    constexpr double pi=3.1415926535897932384626433832795;
    double r=t*pi,z=-r*r,v=1.;
    for(int j=20;j>=2;j-=2) v=1.+v*z/double(j*(j+1));
    return r*v/(pi*x);
}
inline int nearint(double x){ return int(x<0?x-.5:x+.5); }

void prepare(int from,int dest){
    const double ratio=double(from)/dest;
    const double stretch=ratio>1.?ratio:1.;
    const double radius=3.*stretch;
    const double scale=1./stretch;
    for(int k=0;k<dest;++k) {
        const double center=(k+.5)*ratio;
        int first=int(center-radius+.5),stop=int(center+radius+.5);
        if(first<0)first=0;
        if(stop>from)stop=from;
        span[k]={first,stop};
        double den=0;
        for(int i=first;i<stop;++i) {
            const double x=(i-center+.5)*scale;
            weights[i]=x>=-3.&&x<3.?sinc(x)*sinc(x/3.):0.;
            den+=weights[i];
        }
        for(int i=first;i<stop;++i)
            taps[k][i]=nearint((weights[i]/den)*(1<<22));
    }
}
inline U pixel(const U* v,int step,int k){
    int32_t x=1<<21;
    for(int i=span[k].first;i<span[k].stop;++i) x+=int(v[step*i])*taps[k][i];
    x>>=22;
    return x<0?0:x>255?255:U(x);
}
inline int white(int value,int opacity){
    return (opacity*value+255*(255-opacity)+127)/255;
}
int mask(int w,int h){
    if(w<1||h<1||w>limit||h>limit||w*h>page) return -1;
    int low=255,high=0;
    for(int i=0;i<w*h;++i) {
        const int v=gray[i];
        if(v<low)low=v;
        if(v>high)high=v;
    }
    for(auto& x:ink) x=0;
    if(high-low<8)return 0;
    int edge=low+(high-low)/5;
    if(edge<1)edge=1;
    int x0=w,y0=h,x1=0,y1=0;
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)if(gray[y*w+x]>=edge) {
        if(x<x0)x0=x;
        if(y<y0)y0=y;
        if(x+1>x1)x1=x+1;
        if(y+1>y1)y1=y+1;
    }
    const int srcw=x1-x0,srch=y1-y0;
    const int base=srcw>srch?srcw:srch;
    if(base<=0)return 0;
    int u=(srcw*28+base/2)/base,v=(srch*28+base/2)/base;
    if(!u)u=1;
    if(!v)v=1;
    if(srcw!=u)prepare(srcw,u);
    for(int y=0;y<srch;++y){
        const U *p=gray+(y+y0)*w+x0;
        for(int x=0;x<u;++x) temp[y*u+x]=srcw==u?p[x]:pixel(p,1,x);
    }
    if(srch!=v)prepare(srch,v);
    int lo=255,hi=0;
    for(int y=0;y<v;++y)for(int x=0;x<u;++x){
        int g=srch==v?temp[y*u+x]:pixel(temp+x,u,y);
        if(g<lo)lo=g;
        if(g>hi)hi=g;
        gray[y*u+x]=U(g);
    }
    if(!hi)return 0;
    const double mul=hi==lo?1.:255./(hi-lo),add=hi==lo?0.:-lo*mul;
    const int l=(side-u)/2,t=(side-v)/2;
    for(int y=0;y<v;++y)for(int x=0;x<u;++x){
        int g=int(gray[y*u+x]*mul+add);
        ink[(y+t)*side+x+l]=g<0?0:g>255?255:U(g);
    }
    return 1;
}

// The alphabet is a table of two-bit luminances, four pixels per byte.
int press(){
    for(int j=0;j<pixels;++j) gray[j]=255-85*((input[j/4]>>(6-2*(j%4)))&3);
    return mask(side,side);
}
int camera(int w,int h){
    if(w<1||h<1||w>limit||h>limit||w*h>page)return -1;
    for(int i=0;i<w*h;++i){
        const U* g=input+4*i;
        const int r=white(g[0],g[3]),s=white(g[1],g[3]),b=white(g[2],g[3]);
        gray[i]=U(255-((19595*r+38470*s+7471*b+32768)>>16));
    }
    return mask(w,h);
}

inline V read(F p){return (V)wasm_v128_load(p);}
inline void store(float* p,V v){wasm_v128_store(p,(W)v);}
inline V copies(float v){return (V)wasm_f32x4_splat(v);}

template<int I,int O,int K,int S>
void block(F src,int n,Filter f,float* dst){
    static_assert(O%16==0,"Vector lanes");
    const int m=n/S;
    for(int y=0;y<m;++y)for(int x=0;x<m;++x)
        for(int row=0;row<O;row+=16) {
            V u[4]={};
            for(int j=0;j<K;++j){
                const int h=y*S+j-K/2;
                if(h<0||h>=n)continue;
                for(int k=0;k<K;++k){
                    const int w=x*S+k-K/2;
                    if(w<0||w>=n)continue;
                    F v=src+(h*n+w)*I;
                    F co=f.kernel+(j*K+k)*I*O+row;
                    for(int i=0;i<I;++i){
                        V r=copies(v[i]);
                        for(int lane=0;lane<4;++lane)
                            u[lane]+=r*read(co+i*O+lane*4);
                    }
                }
            }
            for(int lane=0;lane<4;++lane){
                int i=row+4*lane;
                V z=u[lane]*read(f.gain+i)+read(f.bias+i);
                store(dst+(y*m+x)*O+i,(V)wasm_f32x4_max((W)z,(W)copies(0.f)));
            }
        }
}
int norm(F z){
    double total=0.,squares=0.;
    for(int j=0;j<dim;++j) {
        double s=z[j];
        total+=__builtin_fabs(s);
        squares+=s*s;
    }
    // Leave half a unit for the absolute-sum guard itself.
    return total<=8.5 && squares>.999 && squares<1.001;
}

int encode(){
    for(int i=0;i<pixels;++i)a[i]=ink[i]/255.f;
    block<1,32,3,2>(a,32,filters[0],b);
    block<32,32,3,1>(b,16,filters[1],a);
    block<32,48,3,2>(a,16,filters[2],b);
    block<48,48,3,1>(b,8,filters[3],a);
    block<48,64,3,2>(a,8,filters[4],b);
    block<64,48,1,1>(b,4,filters[5],a);
    for(int j=0;j<dim;j+=16){
        V acc[4]={};
        for(int i=0;i<16*48;++i){
            V w=copies(a[i]);
            for(int k=0;k<4;++k)acc[k]+=w*read(project+i*dim+j+4*k);
        }
        for(int k=0;k<4;++k)store(result+j+4*k,acc[k]);
    }
    float scale=0.f;
    for(float x:result)scale+=x*x;
    scale=__builtin_sqrtf(scale);
    if(!(scale>1e-7f))return 0;
    for(float& x:result)x/=scale;
    return norm(result);
}

// A fixed-order binary64 comparison. Input rows are already binary32.
// No early exit on equality. All ties are counted, including repeated rows.
double agreement(F x,F y) {
    double s=0.;
    for(int j=0;j<dim;++j)s+=double(x[j])*double(y[j]);
    return s;
}
void improve(int i,double score){
    if(score>values[0]){
        state[0]=i;
        state[1]=1;
        values[0]=score;
    } else if(score==values[0]) {
        if(i<state[0])state[0]=i;
        ++state[1];
    }
}
inline int packed_dot(int i){
    W acc=wasm_i32x4_splat(0);
    const int8_t *block=codes+i*dim;
    for(int j=0;j<dim;j+=16){
        W z=wasm_v128_load(block+j);
        W a=wasm_i16x8_extend_low_i8x16(z), b=wasm_i16x8_extend_high_i8x16(z);
        W x=wasm_v128_load(compact+j),y=wasm_v128_load(compact+j+8);
        acc=wasm_i32x4_add(acc,wasm_i32x4_dot_i16x8(x,a));
        acc=wasm_i32x4_add(acc,wasm_i32x4_dot_i16x8(y,b));
    }
    return wasm_i32x4_extract_lane(acc,0)+wasm_i32x4_extract_lane(acc,1)
         + wasm_i32x4_extract_lane(acc,2)+wasm_i32x4_extract_lane(acc,3);
}
int length=0,position=0,previous=-1,rows=0;
constexpr Cost unit=Cost(1)<<30;
void reset(){
    state[0]=-1;state[1]=0;
    values[0]=-2.;
}
} // namespace

extern "C" {
void* data(int k){
    switch(k){
        case 0:return params;
        case 1:return input;
        case 2:return ink;
        case 3:return result;
        case 4:return query;
        case 5:return codes;
        case 6:return shifts;
        case 7:return state;
        case 8:return values;
        case 9:return estimates;
        case 10:return radii;
        default:return nullptr;
    }
}
int observe(int w,int h) {
    const int ok=w==0&&h==0?press():camera(w,h);
    if(ok<=0)return ok;
    return encode()?1:-1;
}
int make_code(int k){
    if(k<0||k>=count||!norm(result))return -1;
    double peak=0.;
    for(float t:result)if(__builtin_fabsf(t)>peak)peak=__builtin_fabsf(t);
    int r=9;
    while(r>=6 && peak*(1<<r)>127.)--r;
    if(r<6)return -1;
    shifts[k]=r;
    for(int j=0;j<dim;++j)
        codes[k*dim+j]=int8_t(nearint(double(result[j])*(1<<r)));
    return r;
}
int validate(int n){
    if(n<1||n>count)return 0;
    for(int j=0;j<n;++j)if(shifts[j]<6||shifts[j]>9)return 0;
    rows=n;
    return 1;
}

// Signed Q30 bounds. For a stored key y and rounded query u,
// |(x-u).y| <= 9 / 2^15, |u.(y-code/2^s)| <= sum|U|/2^(s+15).
// One extra Q30 unit covers all binary64 additions in agreement().
int seek(){
    if(rows<1||!norm(query))return -1;
    int total=0;
    for(int j=0;j<dim;++j){
        int z=nearint(double(query[j])*16384.);
        compact[j]=int16_t(z);
        total+=z<0?-z:z;
    }
    for(int s=6;s<=9;++s)
        radii[s]=(Cost(9)<<15)+(Cost(total)<<(15-s))+1;
    Cost best=-2*unit,lower=-3*unit;
    int top=-1,tied=0,initial=-1;
    for(int i=0;i<rows;++i){
        const int s=shifts[i];
        const Cost z=Cost(packed_dot(i))*(Cost(1)<<(16-s));
        estimates[i]=z;
        if(z>best){best=z;top=i;tied=1;}
        else if(z==best)++tied;
        if(z-radii[s]>lower){lower=z-radii[s];initial=i;}
    }
    if(initial<0)return -1;
    state[2]=top;state[3]=tied;
    values[1]=double(best)/unit;
    values[2]=double(lower)/unit;
    candidates[0]=initial;
    length=1;
    for(int i=0;i<rows;++i)
        if(i!=initial && estimates[i]+radii[shifts[i]]>=lower)candidates[length++]=i;
    position=0;previous=-1;reset();
    return length;
}
int next_key(){
    if(previous!=-1)return -2;
    while(position<length){
        int i=candidates[position++];
        // A strict drop only. The scaled endpoint converts exactly.
        if(double(estimates[i]+radii[shifts[i]])/unit>=values[0]){
            previous=i;
            return i;
        }
    }
    return -1;
}
int include_key(int i){
    if(i<0||i>=rows||i!=previous||!norm(result))return 0;
    const double p=agreement(query,result);
    const Cost u=estimates[i],d=radii[shifts[i]];
    if(p*unit<double(u-d)||p*unit>double(u+d))return 0;
    previous=-1;
    improve(i,p);
    return 1;
}

#ifdef VERIFY
// A separate test build retains every key. The deployed client links neither
// the dense table nor the exhaustive functions.
alignas(64) float gallery[cap];
float* dense(){return gallery;}
int exhaustive(int check){
    if(!norm(query)||rows<1)return -1;
    int failed=0;
    reset();
    double min=4.;
    for(int i=0;i<rows;++i){
        double p=agreement(query,gallery+i*dim);
        if(check){
            const double delta=double(radii[shifts[i]])-__builtin_fabs(p*unit-double(estimates[i]));
            if(delta<0.)++failed;
            if(delta<min*unit)min=delta/unit;
        }
        improve(i,p);
    }
    if(check)values[3]=min;
    return failed;
}
#endif
}
