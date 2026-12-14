// The build copies the authenticated native algorithm into the two .inc files.
// This file supplies only the freestanding primitives, SIMD math and fixed I/O.
// No imported memory, allocator, native handles or system library.
#include <wasm_simd128.h>

namespace ops {
template <typename T> constexpr T min(T a, T b) { return a < b ? a : b; }
template <typename T> constexpr T max(T a, T b) { return a < b ? b : a; }
inline float nearbyint(float x) { return __builtin_nearbyintf(x); }
inline float sqrt(float x) { return __builtin_sqrtf(x); }
inline void fill(float *p, float *end, float value) {
    while (p < end) *p++ = value;
}
inline void fill_n(float *p, int count, float x) { fill(p, p + count, x); }
inline void memcpy(void *p, const void *q, __SIZE_TYPE__ n) { __builtin_memcpy(p, q, n); }
inline void memmove(void *p, const void *q, __SIZE_TYPE__ n) { __builtin_memmove(p, q, n); }
template <typename T> struct numeric_limits {
    static constexpr float infinity() { return __builtin_inff(); }
};
}

#define FLT_MAX __FLT_MAX__
namespace {
using Byte = uint8_t;
using Vec = float __attribute__((ext_vector_type(8)));
using View = const float *;
inline Vec read(View p) {
    Vec v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
inline void save(float *p, Vec x) { __builtin_memcpy(p, &x, sizeof(x)); }
inline Vec fill(float x) { return (Vec)x; }
inline Vec product(Vec t, Vec u, Vec a) { return t*u + a; }
inline Vec vmax(Vec x, Vec y) { return (x > y) ? x : y; }
inline float sum(Vec x) {
    auto v = x.lo + x.hi;
    return (v[0] + v[2]) + (v[1] + v[3]);
}
inline float peak(Vec x) {
    auto v = x.lo > x.hi ? x.lo : x.hi;
    return ops::max(ops::max(v[0], v[2]), ops::max(v[1], v[3]));
}

// exp(x) = 2^k exp(r), |r| <= log(2)/2. Compute the residual against
// split log(2). The high part is exact for the exponents used here.
// Both callers need a negligible tail, one explicitly masks with -1e30.
using F4 = float __attribute__((ext_vector_type(4)));
using I4 = int __attribute__((ext_vector_type(4)));
inline F4 exp4(F4 x) {
    F4 y = (F4)wasm_f32x4_max((v128_t)x, wasm_f32x4_splat(-87.f));
    y = (F4)wasm_f32x4_min((v128_t)y, wasm_f32x4_splat(88.f));
    F4 k = (F4)wasm_f32x4_nearest((v128_t)(y*1.4426950408889634f));
    F4 r = (y-k*.693359375f) + k*.00021219444005469058f;
    F4 h = 1.f/720.f + r*(1.f/5040.f);
    h = 1.f/120.f + r*h;
    h = 1.f/24.f + r*h;
    h = 1.f/6.f + r*h;
    h = .5f + r*h;
    I4 scale = (__builtin_convertvector(k, I4) + 127) << 23;
    F4 value = (F4)scale * (1.f + r*(1.f + r*h));
    return x < -87.f ? (F4)0.f : value;
}
inline Vec exponential(Vec x) {
    return __builtin_shufflevector(exp4(x.lo), exp4(x.hi), 0,1,2,3,4,5,6,7);
}

// Abramowitz & Stegun 7.1.26 on |x|, explicit zero at the origin.
inline Vec error_function(Vec x) {
    Vec a = (x < 0.f) ? -x : x;
    Vec t = 1.f / (1.f + .3275911f*a);
    Vec f = 1.061405429f*t - 1.453152027f;
    f = f*t + 1.421413741f;
    f = f*t - .284496736f;
    f = f*t + .254829592f;
    Vec v = 1.f - (f*t)*exponential(-a*a);
    return (x == 0.f) ? x : (x < 0.f ? -v : v);
}
}

#include "reader.inc"
#include "thumbnail.inc"

namespace {
alignas(64) float weights[FLOATS];
alignas(64) float pictures[MAX*AREA], features[MAX*18], output[MAX*BAND];
alignas(64) int ids[MAX];
alignas(64) Byte pixels[4*limit*limit], raster[AREA];
alignas(64) float field[limit*limit], patch[40*40], bands[40*limit];

// OpenCV's two resize choices, written here without OpenCV. Shrinking
// integrates each covered interval. Enlarging interpolates around its centre.
void axis(const float *src, float *dst, int in, int out, int step, int stride, bool shrink) {
    const double scale = double(in)/out;
    for (int j = 0; j < out; ++j) {
        float x;
        if (in == out) {
            x = src[j*step];
        } else if (shrink) {
            double lo = j*scale, hi = (j+1)*scale;
            x = 0;
            for (int i = int(lo); i < in && i < hi; ++i) {
                double span = ops::min(double(i+1),hi)-ops::max(double(i),lo);
                x += src[i*step]*float(span/scale);
            }
        } else {
            float a = ops::max(0.f, float((j+.5)*scale-.5));
            int i = ops::min(int(a), in-1), k = ops::min(i+1, in-1);
            float u = a-i;
            x = src[i*step]*(1.f-u) + src[k*step]*u;
        }
        dst[j*stride] = x;
    }
}
}

extern "C" int location(int which) {
    switch (which) {
    case 0: return (int)weights;
    case 1: return (int)pictures;
    case 2: return (int)ids;
    case 3: return (int)features;
    case 4: return (int)output;
    case 5: return (int)pixels;
    case 6: return (int)raster;
    default: return -1;
    }
}
extern "C" int infer(int k, int n, int q) {
    if (k < 1 || n < 2 || n > MAX || k > n || q < 1 || q >= n) return 0;
    return glance(weights, FLOATS, pictures, k, k*AREA*4, ids, n, q,
                  features, n*18, output, (n-q)*BAND);
}
extern "C" int thumbnail(int w, int h) {
    if (w < 1 || h < 1 || w > limit || h > limit) return 0;
    normalize(pixels, w, h, field);
    int d = ops::max(w,h);
    int a = ops::max(1, int(__builtin_nearbyint(40.*w/d)));
    int b = ops::max(1, int(__builtin_nearbyint(40.*h/d)));
    for (int i = 0; i < h; ++i)
        axis(field+i*w, bands+i*a, w, a, 1, 1, d>40);
    for (int j = 0; j < a; ++j)
        axis(bands+j, patch+j, h, b, a, a, d>40);
    return pool(patch, 1, a, b, raster);
}
