// Single-threaded SIMD kernels for the public EquiSymbol native checkpoint.
#include <wasm_simd128.h>

extern double exp(double value);
extern double erf(double value);
static float dot(const float *a, const float *b, int n) {
    v128_t acc = wasm_f32x4_splat(0);
    for (int j = 0; j < n; j += 4)
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(a+j), wasm_v128_load(b+j)));
    return wasm_f32x4_extract_lane(acc,0) + wasm_f32x4_extract_lane(acc,1)
         + wasm_f32x4_extract_lane(acc,2) + wasm_f32x4_extract_lane(acc,3);
}

void linear(const float *x, const float *w, const float *bias, float *y, int cols, int rows) {
    for (int r = 0; r < rows; r++)
        y[r] = dot(x, w + r*cols, cols) + (bias ? bias[r] : 0);
}

void layer_norm(const float *x, const float *weight, const float *bias, float *z) {
    double mean = 0, var = 0;
    for (int i = 0; i < 512; i++) mean += x[i];
    mean /= 512;
    for (int i = 0; i < 512; i++) {
        double delta = x[i] - mean;
        var += delta * delta;
    }
    double scale = 1. / __builtin_sqrt(var / 512 + 1.e-5);
    for (int i = 0; i < 512; i++) z[i] = (x[i]-mean)*scale*weight[i]+bias[i];
}

void residual(float *x, const float *y) {
    for (int i = 0; i < 512; i++) x[i] += y[i];
}

void gelu(float *x) {
    for (int i = 0; i < 1024; i++)
        x[i] = .5 * x[i] * (1. + erf(x[i] * .7071067811865475244));
}

void attention(const float *qkv, float *keys, float *values, int pos, float *out) {
    float scores[752]; // 240 visual tokens and up to 512 text tokens.
    for (int i=0; i<512; i++) {
        keys[pos*512+i] = qkv[512+i];
        values[pos*512+i] = qkv[1024+i];
    }
    for (int h=0; h<8; h++) {
        int head = h*64;
        float max = -__builtin_inff();
        for (int j=0; j<=pos; j++) {
            scores[j] = .125f * dot(qkv+head, keys+j*512+head, 64);
            if (scores[j] > max) max=scores[j];
        }
        float sum=0;
        for (int j=0; j<=pos; j++) { scores[j]=exp(scores[j]-max); sum+=scores[j]; }
        for (int d=0; d<64; d+=4) {
            v128_t acc = wasm_f32x4_splat(0);
            for (int j=0; j<=pos; j++) {
                v128_t v = wasm_v128_load(values+j*512+head+d);
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_splat(scores[j]/sum),v));
            }
            wasm_v128_store(out+head+d,acc);
        }
    }
}
