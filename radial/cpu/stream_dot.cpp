// No alignment assumptions, speculative vector reads or accumulator saturation.
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define STREAM_INTRINSICS
#include <immintrin.h>
#pragma GCC push_options
#pragma GCC target("avx2")
namespace avx2 {
#include "stream_dot.inc"
}
#pragma GCC pop_options
#if __GNUC__ >= 12
#define STREAM_VNNI
#pragma GCC push_options
#pragma GCC target("avx2,avxvnni")
#define USE_VNNI
namespace vnni {
#include "stream_dot.inc"
}
#pragma GCC pop_options
#endif
#endif

static void scalar(int bits,int n,int m,int k,const int8_t *x,const float *sx,
                   const int8_t *w,const float *sw,float *y) {
    const size_t cells=bits==4 ? k/64 : 1;
    for(int t=0;t<n;t++){
        for(int i=0;i<m;i++){
            float z=0;
            for(size_t c=0;c<cells;c++){
                int32_t d=0;
                if(bits==8){
                    const int8_t *u=w+size_t(i)*k;
                    for(int j=0;j<k;j++) d+=x[j]*u[j];
                } else {
                    const uint8_t *u=reinterpret_cast<const uint8_t*>(w)+(i*cells+c)*32;
                    for(int j=0;j<32;j++)
                        d+=x[c*64+j]*(int(u[j]&15)-8)+x[c*64+32+j]*(int(u[j]>>4)-8);
                }
                z+=float(d)*(sx[c]*sw[i*cells+c]);
            }
            y[i]=z;
        }
        x+=k; sx+=cells; y+=m;
    }
}

extern "C" int stream_cpu() {
#ifdef STREAM_VNNI
    if(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("avxvnni")) return 2;
#endif
#ifdef STREAM_INTRINSICS
    if(__builtin_cpu_supports("avx2")) return 1;
#endif
    return 0;
}

// The caller verifies tensor shapes, range and contiguous storage.
extern "C" int stream_dot(int cpu,int bits,int n,int m,int k,const int8_t *x,const float *sx,
                           const int8_t *w,const float *sw,float *y) {
    if(cpu<0||cpu>stream_cpu()||(bits!=4&&bits!=8)||k<=0||k>65536||
       k%64||n<=0||m<=0||n>131072||m>131072||!x||!sx||!w||!sw||!y) return -1;
    switch(cpu) {
#ifdef STREAM_VNNI
        case 2: vnni::run(bits,n,m,k,x,sx,w,sw,y); break;
#endif
#ifdef STREAM_INTRINSICS
        case 1: avx2::run(bits,n,m,k,x,sx,w,sw,y); break;
#endif
        default: scalar(bits,n,m,k,x,sx,w,sw,y);
    }
    return 0;
}
