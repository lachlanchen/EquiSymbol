// Browser evaluation of Strokes. NHWC, four simultaneous output channels.
// Learned coefficients are packed once, in network order. No external runtime.
#include <wasm_simd128.h>
namespace {
using V=float __attribute__((ext_vector_type(4)));
using I=int __attribute__((ext_vector_type(4)));
inline V read(const float *p){return (V)wasm_v128_load(p);}
inline void write(float *p,V v){wasm_v128_store(p,(v128_t)v);}
inline V splat(float x){return (V)wasm_f32x4_splat(x);}
inline float sum(V v){return (v[0]+v[2])+(v[1]+v[3]);}

// Range reduction with a degree-seven polynomial, as in the page reader.
inline V ex(V x){
    V y=(x<-87.f)?splat(-87.f):x;
    y=(y>87.f)?splat(87.f):y;
    V k=(V)wasm_f32x4_nearest((v128_t)(y*1.4426950408889634f));
    V r=(y-k*.693359375f)+k*.00021219444005469058f;
    V h=splat(1.f/720.f)+r*(1.f/5040.f);
    h=splat(1.f/120.f)+r*h;
    h=splat(1.f/24.f)+r*h;
    h=splat(1.f/6.f)+r*h;
    h=splat(.5f)+r*h;
    I power=(__builtin_convertvector(k,I)+127)<<23;
    return (x<-87.f)?splat(0.f):(V)power*(splat(1.f)+r*(splat(1.f)+r*h));
}


// Inference folds the batch mean and variance into a per-channel affine map.
constexpr int count=32*12*12;
alignas(64) float source[48*48],a[12*48*48],b[32*24*24],c[count],d[count],out[128],other[128];
alignas(64) uint8_t crop[2*48*48];
struct Norm{const float *s,*t;};
#include "strokes.inc"
inline V scale(V x,Norm v,int k){return x*read(v.s+k)+read(v.t+k);}
inline V silu(V x){return x/(splat(1.f)+ex(-x));}

template<int before,int after,int groups,bool single,bool normalized>
void conv(const float*x,int n,const float*w,float*y,Norm norm={}){
    constexpr int c=before/groups,dim=after/groups;
    constexpr int r=single?0:1;
    static_assert(dim%4==0 && after%groups==0 && before%groups==0);
    for(int i=0;i<n;++i)for(int j=0;j<n;++j){
        for(int k=0;k<after;k+=4){
            V z={};
            const float*filter=w+k*c*(2*r+1)*(2*r+1);
            for(int u=-r;u<=r;u++)for(int v=-r;v<=r;v++,filter+=4*c){
                if(unsigned(i+u)>=unsigned(n)||unsigned(j+v)>=unsigned(n))continue;
                const float*p=x+((i+u)*n+j+v)*before+(k/dim)*c;
                for(int l=0;l<c;l++)z+=read(filter+l*4)*p[l];
            }
            if constexpr(normalized)z=silu(scale(z,norm,k));
            write(y+k,z);
        }
        y+=after;
    }
}

template<int c>
void halve(float*x,int n,float*y){
    for(int i=0;i<n;i+=2)for(int j=0;j<n;j+=2){
        const float*p=x+(i*n+j)*c;
        for(int k=0;k<c;k+=4){
            V g=(V)wasm_f32x4_max(wasm_v128_load(p+k),wasm_v128_load(p+k+c));
            V h=(V)wasm_f32x4_max(wasm_v128_load(p+k+n*c),wasm_v128_load(p+k+n*c+c));
            write(y+k,(V)wasm_f32x4_max((v128_t)g,(v128_t)h));
        }
        y+=c;
    }
}
void unit(float*y){
    V q={};
    for(int k=0;k<128;k+=4)q+=read(y+k)*read(y+k);
    float den=__builtin_sqrtf(sum(q));
    if(den<1.e-12f)den=1.e-12f;
    for(int k=0;k<128;k+=4)write(y+k,read(y+k)/den);
}

void once(const uint8_t*p,float*y){
    for(int i=0;i<48*48;i++)source[i]=(p[i]/255.f-.15f)*3.f;
    conv<1,12,1,false,true>(source,48,l0,a,b0);
    halve<12>(a,48,b);
    conv<12,32,1,false,true>(b,24,l1,a,b1);
    halve<32>(a,24,b);
    int n=12;
    for(int t=0;t<4;t++){
        if(t==2){halve<32>(b,n,c);n=6;__builtin_memcpy(b,c,n*n*32*4);}
        conv<32,32,4,false,true>(b,n,local,c,pre[t]);
        conv<32,32,1,true,false>(c,n,cross,d);
        for(int j=0;j<n*n*32;j+=4)
            write(b+j,silu(read(b+j)+scale(read(d+j),post[t],j%32)));
    }
    // PyTorch adaptive average pooling of 6x6 onto 4x4 uses two-pixel
    // windows starting at 0,1,3,4 on each axis.
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        const float*z=b+((i*3/2)*6+j*3/2)*32;
        for(int k=0;k<32;k+=4)write(c+(i*4+j)*32+k,
            (read(z+k)+read(z+32+k)+read(z+192+k)+read(z+224+k))*.25f);
    }
    conv<32,8,1,true,false>(c,4,view,d);
    for(int k=0;k<128;k++)y[k]=d[(k%16)*8+k/16];
    for(int k=0;k<128;k+=4)write(y+k,scale(read(y+k),last,k));
    unit(y);
}
}
extern "C" {
float* weights(){return params;}
uint8_t* pixels(){return crop;}
float* describe(){
    once(crop,out);
    once(crop+48*48,other);
    for(int k=0;k<128;k+=4)write(out+k,read(out+k)+read(other+k));
    unit(out);
    return out;
}
}
