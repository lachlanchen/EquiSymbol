// SIMD kernels for the disk edition of Lines. One lane owns the scratch memory.
// No libc, imports, threads or network. All input indices are checked in this module.
#include <stdint.h>
#define API(name) extern "C" __attribute__((export_name(#name)))
#define INFINITY __builtin_inf()
using V = float __attribute__((ext_vector_type(4), aligned(4)));
namespace std {
using ::int32_t;
template <class T, class U> inline void fill(T b, T e, U x) {
    while (b < e)
        *b++ = x;
}
inline int max(int a, int b) {
    return a > b ? a : b;
}
inline double nearbyint(double v) {
    return __builtin_nearbyint(v);
}
inline double sqrt(double v) {
    return __builtin_sqrt(v);
}
} // namespace std
#include "runs.inc"

extern "C" void* memset(void* x, int v, __SIZE_TYPE__ n) {
    return __builtin_memset(x, v, n);
}
extern "C" void* memcpy(void* x, const void* y, __SIZE_TYPE__ n) {
    return __builtin_memcpy(x, y, n);
}

namespace {
inline float top(float a, float b) {
    return a > b ? a : b;
}
inline int lo(int a, int b) {
    return a > b ? b : a;
}
// Range reduction and degree-six exponential, used after subtracting the maximum.
// Values below e^-86 are discarded. No subnormal or NaN inputs in the model.
inline float ex(float x) {
    if (x < -86)
        return 0;
    int j = (int)__builtin_nearbyintf(x * 1.442695041f);
    float u = x - j * .693145751953125f - j * 1.42860676533e-6f;
    union {
        int i;
        float f;
    } m = {(j + 127) << 23};
    return m.f *
           (1 + u * (1 + u * (.5f + u * (1.f / 6 + u * (1.f / 24 + u * (1.f / 120 + u / 720))))));
}
inline float sigmoid(float x) {
    float e = ex(-__builtin_fabsf(x));
    return x >= 0 ? 1 / (1 + e) : e / (1 + e);
}
inline float gelu(float x) {
    // Normal CDF, Abramowitz and Stegun 26.2.17.
    float a = __builtin_fabsf(x), t = 1.f / (1.f + .2316419f * a);
    float p = t *
              (.319381530f +
               t * (-.356563782f + t * (1.781477937f + t * (-1.821255978f + t * 1.330274429f)))) *
              .3989422804f * ex(-.5f * x * x);
    return x * (x < 0 ? p : 1 - p);
}
inline float logpos(float x) {
    // Positive normal only. Used for counts and relative masses in [1, 92160].
    union {
        float f;
        int i;
    } t = {x};
    int j = (t.i >> 23) - 127;
    t.i = (t.i & 0x7fffff) + (127 << 23);
    float y = (t.f - 1) / (t.f + 1), z = y * y;
    return j * .69314718056f +
           2 * y *
               (1 + z * (1.f / 3 +
                         z * (1.f / 5 + z * (1.f / 7 + z * (1.f / 9 + z * (1.f / 11 + z / 13))))));
}
using F = const float*;
alignas(16) unsigned char bytes[116 << 20];
int occupied;
F table[512];
inline float dot(F x, F y, int n) {
    V a = {}, b = {};
    for (int j = 0; j < n; j += 8) {
        a += *(const V*)(x + j) * *(const V*)(y + j);
        b += *(const V*)(x + j + 4) * *(const V*)(y + j + 4);
    }
    a += b;
    return a[0] + a[1] + a[2] + a[3];
}
inline void add(float* y, F x, int n) {
    for (int i = 0; i < n; i++)
        y[i] += x[i];
}
inline void fill(float* x, int n) {
    __builtin_memset(x, 0, n * 4);
}
inline void copy(float* y, F x, int n) {
    __builtin_memcpy(y, x, n * 4);
}
inline void act(float* x, int n) {
    for (int i = 0; i < n; i++)
        x[i] = gelu(x[i]);
}

struct Tape {
    int i;
    F pull() { return table[i++]; }
    void norm(F src, float* dst, int n, int d, float e = 1e-5f) {
        F w = pull(), b = pull();
        for (int r = 0; r < n; r++) {
            double s = 0, v = 0;
            for (int j = 0; j < d; j++) {
                s += src[j];
                v += (double)src[j] * src[j];
            }
            float mu = s / d,
                  inv = 1.f / __builtin_sqrtf(e + top(0, v / d - s * s / (double)(d * d)));
            for (int j = 0; j < d; j++)
                dst[j] = (src[j] - mu) * inv * w[j] + b[j];
            src += d;
            dst += d;
        }
    }
    // Row-major input. Output strips of 16 columns with adjacent SIMD lanes.
    void linear(F x, float* y, int n, int k, int d) {
        F w = pull(), bias = pull();
        for (int b = 0; b < d; b += 16, w += 16 * k) {
            for (int a = 0; a < n; a += 4) {
                int count = lo(n - a, 4);
                F u = x + a * k, v = count < 2 ? u : u + k, p = count < 3 ? u : v + k,
                  t = count < 4 ? u : p + k;
                const V* h = (const V*)(bias + b);
                V c00 = h[0], c01 = h[1], c02 = h[2], c03 = h[3];
                V c10 = c00, c11 = c01, c12 = c02, c13 = c03;
                V c20 = c00, c21 = c01, c22 = c02, c23 = c03;
                V c30 = c00, c31 = c01, c32 = c02, c33 = c03;
                for (int j = 0; j < k; j++) {
                    const V* m = (const V*)(w + 16 * j);
#define MAC(a, src)                                                                                \
    {                                                                                              \
        V z = (V)(src[j]);                                                                         \
        c##a##0 += z * m[0];                                                                       \
        c##a##1 += z * m[1];                                                                       \
        c##a##2 += z * m[2];                                                                       \
        c##a##3 += z * m[3];                                                                       \
    }
                    MAC(0, u);
                    MAC(1, v);
                    MAC(2, p);
                    MAC(3, t);
#undef MAC
                }
                float* target = y + a * d + b;
#define SAVE(i)                                                                                    \
    if (count > i) {                                                                               \
        V* h = (V*)(target + i * d);                                                               \
        h[0] = c##i##0;                                                                            \
        h[1] = c##i##1;                                                                            \
        h[2] = c##i##2;                                                                            \
        h[3] = c##i##3;                                                                            \
    }
                SAVE(0);
                SAVE(1);
                SAVE(2);
                SAVE(3);
#undef SAVE
            }
        }
    }
    // Short scoring heads keep their original row-major weights.
    void shortHead(F x, float* y, int n, int k, int d) {
        F w = pull(), bias = pull();
        for (int i = 0; i < n; i++)
            for (int j = 0; j < d; j++)
                y[i * d + j] = dot(x + i * k, w + j * k, k) + bias[j];
    }
};

constexpr int N = 966, D = 384;
alignas(16) float mainX[N * D + 32768], tmp[N * D + 32768], aux[N * D + 32768], qkv[N * D * 3],
    wide[3072 * 576], rel[N], cells[960 * 96], last[960 * 66], mixin[962 * 96], coords[960 * 24],
    dense[N * 2], stacks[960 * 96], output[960 * 96 + 32];
uint8_t strip[32 * 1536], letters[960];
uint16_t actions[384], owner[960], words[N], ranks[960];
int points[3];

// Query/key/value order is shared by both networks. One 32-component head at a time.
void attention(F q, float* y, int n, int d) {
    for (int f = 0; f < d; f += 32)
        for (int a = 0; a < n; a++) {
            F u = q + a * 3 * d + f;
            float high = -1.e30f;
            for (int b = 0; b < n; b++) {
                float p = dot(u, q + b * 3 * d + d + f, 32) * .1767766952966f;
                rel[b] = p;
                high = top(high, p);
            }
            float sum = 0;
            V z[8] = {};
            for (int b = 0; b < n; b++) {
                V h = (V)(ex(rel[b] - high));
                sum += h[0];
                const V* g = (const V*)(q + (b * 3 + 2) * d + f);
                for (int k = 0; k < 8; k++)
                    z[k] += h * g[k];
            }
            V* goal = (V*)(y + a * d + f);
            float norm = 1 / sum;
            for (int k = 0; k < 8; k++)
                goal[k] = z[k] * norm;
        }
}

// Use NHWC for all physical scan features. Every call folds the trained batch normalizer.
void scanStep(Tape& s, F x, float* y, int h, int w, int c, int d, int sy, int sx,
              F residual = nullptr, int kh = 3, int kw = 3, bool activate = true) {
    int r = h / sy, t = w / sx;
    if (kh == 2)
        r = 1;
    int block = r * t, inner = c * kw * kh;
    for (int i = 0; i < r; i++)
        for (int j = 0; j < t; j++) {
            float* target = wide + (i * t + j) * inner;
            for (int a = 0; a < kh; a++) {
                int v = i * sy + a - (kh == 3);
                for (int b = 0; b < kw; b++) {
                    int u = j * sx + b - (kw == 3);
                    if (v < 0 || u < 0 || v >= h || u >= w)
                        fill(target, c);
                    else
                        copy(target, x + (v * w + u) * c, c);
                    target += c;
                }
            }
        }
    s.linear(wide, y, block, inner, d);
    if (residual)
        add(y, residual, block * d);
    if (activate)
        for (int j = 0; j < block * d; j++)
            y[j] *= sigmoid(y[j]);
}
void scan(int w) {
    Tape s{0};
    for (int j = 0; j < 32 * w; j++)
        mainX[j] = strip[j] * (1.f / 127.5f) - 1;
    scanStep(s, mainX, tmp, 32, w, 1, 32, 2, 2);
    scanStep(s, tmp, mainX, 16, w / 2, 32, 64, 2, 2);
    int n = w / 4;
    scanStep(s, mainX, tmp, 8, n, 64, 64, 1, 1);
    scanStep(s, tmp, aux, 8, n, 64, 64, 1, 1, mainX);
    scanStep(s, aux, mainX, 8, n, 64, 96, 2, 1);
    scanStep(s, mainX, tmp, 4, n, 96, 96, 1, 1);
    scanStep(s, tmp, aux, 4, n, 96, 96, 1, 1, mainX);
    scanStep(s, aux, tmp, 4, n, 96, 128, 2, 1);
    constexpr int c = 192;
    scanStep(s, tmp, mainX, 2, n, 128, c, 1, 1, nullptr, 2, 1, false);
    for (int layer = 0; layer < 4; layer++) {
        F kernel = s.pull();
        for (int j = 0; j < n; j++) {
            float* dest = tmp + c * j;
            copy(dest, mainX + c * j, c);
            for (int a = 0; a < 7; a++) {
                int v = j + a - 3;
                if (v < 0 || v >= n)
                    continue;
                F src = mainX + c * v;
                for (int k = 0; k < c; k++)
                    dest[k] += src[k] * kernel[a * c + k];
            }
        }
        s.norm(tmp, aux, n, c);
        s.linear(aux, qkv, n, c, c * 3);
        attention(qkv, mainX, n, c);
        s.linear(mainX, aux, n, c, c);
        add(tmp, aux, n * c);
        s.norm(tmp, aux, n, c);
        s.linear(aux, wide, n, c, c * 3);
        act(wide, n * c * 3);
        s.linear(wide, mainX, n, c * 3, c);
        add(mainX, tmp, n * c);
    }
    s.norm(mainX, tmp, n, c);
    s.linear(tmp, mainX, n, c, 96);
    F basis = s.pull();
    for (int i = 0; i < n; i++) {
        float high = -1e30f;
        int best = 0;
        for (int j = 0; j < 97; j++) {
            float p = dot(mainX + i * 96, basis + j * 96, 96);
            if (p > high) {
                high = p;
                best = j;
            }
        }
        actions[i] = best;
    }
    points[0] = s.i;
}

// For a deterministic camera the probability of an equal k-run is its indicator.
// At most one distinct question pattern can coincide at each page position.
void geometry(int q, int n) {
    fill(coords, n * 24);
    for (int t = 0; t < n; t++) {
        int i = t < q ? t : t - q, count = t < q ? q : n - q;
        float* z = coords + t * 24;
        z[0] = t < q;
        z[1] = i == 0;
        z[2] = i == count - 1;
        z[3] = std::nearbyint(255.0 * i / std::max(1, count - 1)) / 255.;
        z[4] = std::nearbyint(255. / std::sqrt(i + 1.)) / 255.;
        z[5] = std::nearbyint(255. / std::sqrt(count - i)) / 255.;
        z[6] = std::nearbyint(255. * count / 1024.) / 255.;
        z[7] = i % 192 == 0;
        for (int j = 0; j < 4; j++)
            z[18 + j] = owner[t] >> (10 + j) & 1;
        z[22] = t < q;
        z[23] = t >= q;
    }
    for (int i = 0; i < q; i++)
        for (int j = q; j < n; j++) {
            if (letters[i] != letters[j] || letters[i] == 95)
                continue;
            int k = 0;
            while (k < 16 && i + k < q && j + k < n && letters[i + k] == letters[j + k] &&
                   letters[i + k] != 95)
                k++;
            for (int l = 1, f = 8; l <= k; l <<= 1, f += 2) {
                coords[i * 24 + f] = coords[(i + l - 1) * 24 + f + 1] = 1;
                coords[j * 24 + f] = coords[(j + l - 1) * 24 + f + 1] = 1;
            }
        }
}
constexpr int stem = 100;
// Stable log-sum-exp over continuous sets of glyphs belonging to one lexical run.
void distribute(int n) {
    for (int a = 0, b; a < n; a = b) {
        int k = owner[a] & 1023;
        b = a + 1;
        while (b < n && (owner[b] & 1023) == k)
            b++;
        for (int p = 0; p < 2; p++) {
            float hi = -1e30f;
            for (int i = a; i < b; i++)
                hi = top(hi, last[i * 66 + p]);
            float z = 0;
            for (int i = a; i < b; i++)
                z += ex(last[i * 66 + p] - hi);
            float addend = dense[2 * k + p] - logpos(z);
            for (int i = a; i < b; i++)
                last[i * 66 + p] = last[i * 66 + p] - hi + addend;
        }
    }
}
void selector(Tape& s, int q, int n, int m, int a, int b) {
    s.shortHead(mainX, dense, m, D, 2);
    s.linear(mainX, tmp, m, D, 96);
    fill(mixin, 96);
    for (int i = 0; i < n; i++) {
        copy(mixin + (i + 1) * 96, tmp + 96 * (owner[i] & 1023), 96);
        add(mixin + (i + 1) * 96, cells + 96 * i, 96);
    }
    fill(mixin + (n + 1) * 96, 96);
    s.norm(mixin + 96, mixin + 96, n, 96);
    // Overlapping triples. Form a dense view once, then use the same matrix kernel.
    for (int t = 0; t < n; t++)
        copy(wide + t * 288, mixin + t * 96, 288);
    s.linear(wide, tmp, n, 288, 96);
    act(tmp, n * 96);
    add(tmp, mixin + 96, n * 96);
    s.norm(tmp, aux, n, 96);
    s.shortHead(aux, last, n, 96, 66);
    distribute(n);
    F prior = s.pull();
    int first = q + a, stop = q + b, best = first, end = first;
    float high = -1e30f;
    int count = 0;
    for (int i = first; i < stop; i++) {
        int maxL = lo(96, n - i);
        for (int r = 0; r < maxL; r++) {
            F u = last + 66 * i, v = last + 66 * (i + r);
            float y = dot(u + 2, v + 34, 32) * .1767766952966f + u[0] + v[1] + prior[r];
            if (y > high) {
                high = y;
                best = i;
                end = i + r;
            }
            stacks[count++] = y;
        }
    }
    double sum = 0;
    for (int i = 0; i < count; i++)
        sum += ex(stacks[i] - high);
    output[0] = best - q;
    output[1] = end + 1 - q;
    output[2] = -logpos(sum);
    float joint[D * 3];
    copy(joint, mainX, D);
    fill(joint + D, D);
    for (int i = 0; i < q; i++)
        add(joint + D, mainX + (owner[i] & 1023) * D, D);
    for (int i = 0; i < D; i++)
        joint[D + i] /= q;
    copy(joint + 2 * D, mainX + (owner[best] & 1023) * D, D);
    for (int head = 0; head < 2; head++) {
        s.norm(joint, tmp, 1, 3 * D);
        s.linear(tmp, aux, 1, 3 * D, D);
        act(aux, D);
        s.shortHead(aux, output + 3 + head, 1, D, head ? 8 : 1);
    }
}
int passage(int q, int n, int a, int b) {
    Tape s{stem};
    auto* trie = (const Node*)s.pull();
    auto* first = (const int32_t*)s.pull();
    auto* scores = (const double*)s.pull();
    auto* keys = (const uint16_t*)s.pull();
    F optics = s.pull();
    const uint16_t sizes[2] = {(uint16_t)q, (uint16_t)(n - q)};
    for (int i = 0; i < n; i++) {
        if (letters[i] > 95)
            return 0;
        ranks[i] = keys[letters[i]];
        copy(aux + 384 * i, optics + 384 * letters[i], 384);
    }
    uint16_t length = 0;
    if (!groups(trie, first, scores, keys[0], 1, sizes, n, ranks, words, owner, &length))
        return 0;
    int m = length;
    geometry(q, n);
    s.linear(aux, cells, n, D, 96);
    s.linear(coords, tmp, n, 24, 96);
    add(cells, tmp, n * 96);
    act(cells, n * 96);
    fill(tmp, 96 * m);
    for (int i = 0; i < n; i++)
        add(tmp + 96 * (owner[i] & 1023), cells + 96 * i, 96);
    s.linear(tmp, mainX, m, 96, D);
    auto* codes = (const uint8_t*)s.pull();
    F center = s.pull(), special = s.pull(), seq = s.pull();
    for (int i = 0; i < m; i++) {
        int t = words[i];
        for (int j = 0; j < D; j++) {
            int slice = j / 4;
            float c = t < 5 ? special[t * D + j]
                            : center[((slice * 256 + codes[t * 96 + slice]) * 4) + j % 4];
            int k = i * D + j;
            mainX[k] = c + seq[lo(i, 511) * D + j] + mainX[k];
        }
    }
    s.norm(mainX, mainX, m, D, 1.e-12f);
    for (int i = 0; i < 12; i++) {
        s.linear(mainX, qkv, m, D, 3 * D);
        attention(qkv, tmp, m, D);
        s.linear(tmp, aux, m, D, D);
        add(aux, mainX, m * D);
        s.norm(aux, aux, m, D, 1.e-12f);
        s.linear(aux, wide, m, D, 4 * D);
        act(wide, m * D * 4);
        s.linear(wide, mainX, m, 4 * D, D);
        add(mainX, aux, m * D);
        s.norm(mainX, mainX, m, D, 1.e-12f);
    }
    selector(s, q, n, m, a, b);
    points[1] = s.i;
    points[2] = m;
    return 1;
}
} // namespace

API(address) int address(int which) {
    void* p[] = {strip, letters, owner, words, coords, cells, mainX, points, actions, last, output};
    if (which < 0 || which > 10)
        return 0;
    return (int)p[which];
}
API(reserve) int reserve(int id, int size) {
    if (id < 0 || id >= 512 || table[id] || size < 1 || (unsigned)size > sizeof(bytes) - occupied)
        return 0;
    auto* p = bytes + occupied;
    table[id] = (F)p;
    occupied += (size + 15) & -16;
    return (int)p;
}
API(camera) int camera(int width) {
    if (width < 768 || width > 1536 || width % 256)
        return 0;
    scan(width);
    return width / 4;
}
API(read) int read(int q, int n, int a, int b) {
    if (q < 1 || q > 256 || n > 960 || n <= q || a < 0 || a >= b || b > n - q)
        return 0;
    return passage(q, n, a, b);
}

#ifdef READ_GEOMETRY
API(features) int features(int q, int n) {
    if (q < 1 || q > 256 || n <= q || n > 960)
        return 0;
    geometry(q, n);
    return (int)coords;
}
#endif
