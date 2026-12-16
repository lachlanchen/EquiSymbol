// Float32 line localization and symbol prediction. The caller supplies
// normalized pixels, not a putative cut, token, advance or transcription.
#include <stdint.h>
#include <wasm_simd128.h>

namespace {
using V = float __attribute__((ext_vector_type(4)));
using F = const float*;
inline V get(F p) { return (V)wasm_v128_load(p); }
inline void put(float* p,V v) { wasm_v128_store(p,(v128_t)v); }
inline V splat(float s) { return (V)wasm_f32x4_splat(s); }
#include "line-activation.inc"

struct Filter { F kernel, scale, shift; };
#include "line-weights.inc"

constexpr int length=1024; // input columns, even
alignas(64) float a[192*length], b[128*length], c[48*length];
alignas(64) float coords[2*length], choices[52*length];

// Row-major NHWC. Keep the order of additions fixed for every output
// channel. Horizontal tiling changes no reduction, even at a partial edge.
template <int I,int O,int K=3,int J=1,int S=1,int L=3>
void block(F src,int h,int w,Filter f,float* dest,bool active=true,F skip=nullptr) {
    constexpr int P = K==3? 1:0;
    constexpr int Q = L/2;
    constexpr int T = O%16==0? 16:O%8==0?8:4;
    static_assert(O%T==0,"Split output channels");
    const int rows=(h+2*P-K)/J+1, cols=w/S;
    for(int y=0;y<rows;++y) for(int x=0;x<cols;++x) {
        const int offset=(y*cols+x)*O;
        for(int group=0;group<O;group+=T) {
            V accum[T/4]={};
            for(int u=0;u<K;++u) {
                int row=J*y+u-P;
                if(row<0 || row>=h) continue;
                for(int v=0;v<L;++v) {
                    int col=S*x+v-Q;
                    if(col<0 || col>=w) continue;
                    F input=src+(row*w+col)*I;
                    F core=f.kernel+(u*L+v)*I*O+group;
                    for(int i=0;i<I;++i) {
                        V z=splat(input[i]);
                        for(int q=0;q<T/4;++q) accum[q]+=z*get(core+i*O+4*q);
                    }
                }
            }
            for(int q=0;q<T/4;++q) {
                const int j=group+4*q, at=offset+j;
                V yhat=accum[q];
                if(f.scale) yhat*=get(f.scale+j);
                yhat+=get(f.shift+j);
                if(skip) yhat+=get(skip+at);
                put(dest+at,active?silu(yhat):yhat);
            }
        }
    }
}
}  // namespace

extern "C" {
float* tensor(int which) {
    switch(which) {
        case 0: return params;
        case 1: return b;
        case 2: return coords;
        case 3: return choices;
        default: return nullptr;
    }
}

int locate(int n) {
    if(n<2 || n>length || n%2) return 0;
    const int w=n/2;
    block<1,24,3,2,2>(b,32,n,conv[0],a);
    block<24,32,3,2>(a,16,w,conv[1],b);
    block<32,48,3,2>(b,8,w,conv[2],a);
    block<48,80,3,2>(a,4,w,conv[3],b);
    block<80,96,2>(b,2,w,conv[4],a);
    for(int k=0;k<3;++k) {
        block<96,64,1>(a,1,w,conv[5+2*k],c);
        block<64,96,1>(c,1,w,conv[6+2*k],b,true,a);
        float* first=a; F second=b;
        for(int j=0;j<w*96;j+=4) put(first+j,get(second+j));
    }
    block<96,48,1>(a,1,w,conv[11],c);
    block<48,4,1,1,1,1>(c,1,w,conv[12],coords,false);
    block<96,96,1,1,1,1>(a,1,w,conv[13],b);
    block<96,104,1,1,1,1>(b,1,w,conv[14],choices,false);
    return w;
}
}
