// The exported affine stack. W fixed at model release. No dynamic storage,
// string table, host imports or floating point contractions.
namespace {
constexpr int C = 32;
constexpr int T = 16384;
constexpr int N = 11;
constexpr int Filters = N * (3 * C * C + C) + 4 * (C + 1);
constexpr int D[N] = {1, 1, 2, 4, 8, 16, 8, 4, 2, 1, 1};

using Vec = float __attribute__((ext_vector_type(4)));
inline Vec load(const float *p) {
    Vec v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
inline void store(float *p, Vec v) { __builtin_memcpy(p, &v, sizeof(v)); }

alignas(16) float w[Filters], pts[2][T*C], dst[T*4];

inline void block(const float* __restrict x, float* __restrict y, int n, int d,
                  const float* __restrict f) {
    for (int i=0; i<n; i++) {
        Vec a[8];
        #pragma clang loop unroll(full)
        for (int k=0; k<8; k++)
            a[k] = load(f+4*k);
        for (int j=-1; j<=1; j++) {
            int u=i+j*d;
            if (u<0 || u>=n) continue;
            const float *v = x + u*C;
            const float *row = f + C + (j+1)*C*C;
            for (int q=0; q<C; q++) {
                Vec m = (Vec)v[q];
                #pragma clang loop unroll(full)
                for (int k=0; k<8; k++)
                    a[k] += m * load(row+q*C+4*k);
            }
        }
        #pragma clang loop unroll(full)
        for (int k=0; k<8; k++)
            store(y+i*C+4*k, a[k] > 0.f ? a[k] : (Vec)0.f);
    }
}
}

extern "C" {
float *weights() { return w; }
float *line() { return pts[0]; }
float *output() { return dst; }
int run(int n) {
    if (n < 1 || n > T) return 0;
    const float *f=w;
    for (int m=0;m<N;m++,f+=C+3*C*C)
        block(pts[m%2], pts[(m+1)%2], n, D[m], f);
    for (int i=0;i<n;i++) {
        Vec a=load(f);
        for(int q=0;q<C;q++)
            a+=(Vec)pts[N%2][i*C+q]*load(f+4+4*q);
        store(dst+i*4,a);
    }
    return n;
}
}
