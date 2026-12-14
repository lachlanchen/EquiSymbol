// Single-request AVX2 inference on a shifted four-picture reader.
// Each Linear is packed by Python as [outputs / 16, inputs, 16].
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <memory>

extern "C" __m256 _ZGVdN8v_expf(__m256);
extern "C" __m256 _ZGVdN8v_erff(__m256);
namespace {
using Byte = std::uint8_t;
using Vec = __m256;
using View = const float *;
constexpr int MAX = 960, AREA = 256;
constexpr int CELLS = MAX + 4;
constexpr int GROUPS = CELLS / 4 + 1;
constexpr int LIMIT = (GROUPS + 15) & ~15;
constexpr int BAND = 96;

inline Vec read(View p) {
    return _mm256_loadu_ps(p);
}
inline void save(float *p, Vec x) {
    _mm256_storeu_ps(p, x);
}
inline Vec fill(float x) {
    return _mm256_set1_ps(x);
}
inline float sum(Vec x) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}
inline float peak(Vec x) {
    __m128 a = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(a, _mm_shuffle_ps(a, a, 1)));
}

// Each pair of accumulators covers two adjacent blocks of eight outputs.
// Repeat the last input for the last partial set. Store only live rows.
inline void mul(View x, View w, float *y, int m, int k, int n) {
    for (int j = 0; j < n; j += 16, w += k * 16) {
        for (int i = 0; i < m; i += 6) {
            int remaining = std::min(6, m - i);
            View a = x + i * k, b = a + (remaining > 1 ? k : 0), c = b + (remaining > 2 ? k : 0);
            View d = c + (remaining > 3 ? k : 0), e = d + (remaining > 4 ? k : 0),
                 f = e + (remaining > 5 ? k : 0);
            Vec a0{}, b0{}, c0{}, d0{}, e0{}, f0{}, a1{}, b1{}, c1{}, d1{}, e1{}, f1{};
            for (int h = 0; h < k; ++h) {
                Vec u = read(w + 16 * h), v = read(w + 16 * h + 8);
#define FM(A)                                                                                           \
    {                                                                                                   \
        Vec t = fill(A[h]);                                                                             \
        A##0 = _mm256_fmadd_ps(t, u, A##0);                                                             \
        A##1 = _mm256_fmadd_ps(t, v, A##1);                                                             \
    }
                FM(a) FM(b) FM(c) FM(d) FM(e) FM(f)
#undef FM
            }
            float *out = y + i * n + j;
#define PUT(A, S)                                                                                       \
    if (remaining > S) {                                                                                \
        save(out + n * S, A##0);                                                                        \
        save(out + n * S + 8, A##1);                                                                    \
    }
            PUT(a, 0) PUT(b, 1) PUT(c, 2) PUT(d, 3) PUT(e, 4) PUT(f, 5)
#undef PUT
        }
    }
}

template <int N> void norm(View x, float *dst, int m, View gamma, View beta = nullptr) {
    for (int i = 0; i < m; ++i, x += N, dst += N) {
        Vec mean{}, sq{};
        for (int j = 0; j < N; j += 8)
            mean += read(x + j);
        mean = fill(sum(mean) / N);
        for (int j = 0; j < N; j += 8) {
            Vec a = read(x + j) - mean;
            sq = _mm256_fmadd_ps(a, a, sq);
        }
        Vec inv = fill(1.f / std::sqrt(sum(sq) / N + 1e-5f));
        for (int j = 0; j < N; j += 8) {
            Vec v = ((read(x + j) - mean) * inv) * read(gamma + j);
            if (beta)
                v += read(beta + j);
            save(dst + j, v);
        }
    }
}

template <int N> void gelu(float *x, int count, View bias) {
    for (int j = 0; j < count; ++j, x += N)
        for (int i = 0; i < N; i += 8) {
            Vec z = read(x + i) + read(bias + i);
            save(x + i, z * fill(.5f) * (fill(1) + _ZGVdN8v_erff(z * fill(.70710678118654752f))));
        }
}
void add(float *x, View y, int n) {
    for (int i = 0; i < n; i += 8)
        save(x + i, read(x + i) + read(y + i));
}

struct Weight {
    View next;
    View take(int n) {
        View at = next;
        next += n;
        return at;
    }
};
struct Block {
    View first, qkv, mix, second, gate, contract;
    explicit Block(Weight &w)
        : first(w.take(128)), qkv(w.take(128 * 384)), mix(w.take(128 * 128)), second(w.take(128)),
          gate(w.take(128 * 448)), contract(w.take(224 * 128)) {}
};
struct Params {
    View input, bias, latent, lb, scale, shift, turn, phase;
    Block layer[2];
    View cover, cb, split, detail, align, ab, early, late, norm, nb, down, db, end, eb, prior, rotation;
    explicit Params(Weight &w)
        : input(w.take(256 * 96)), bias(w.take(96)), latent(w.take(96 * 32)), lb(w.take(32)),
          scale(w.take(32)), shift(w.take(32)), turn(w.take(32)), phase(w.take(3 * 128)),
          layer{Block(w), Block(w)}, cover(w.take(128)), cb(w.take(128)), split(w.take(128 * 256)),
          detail(w.take(96 * 64)), align(w.take(64)), ab(w.take(64)), early(w.take(18 * 32)),
          late(w.take(18 * 64)), norm(w.take(64)), nb(w.take(64)), down(w.take(64 * 64)), db(w.take(64)),
          end(w.take(64 * 80)), eb(w.take(80)), prior(w.take(BAND)), rotation(w.take(256 * 32)) {}
};
constexpr int FLOATS = 381666 - 3 * 32 + (80 - 66) * 65 + 256 * 32;

struct alignas(64) Attention {
    float q[GROUPS * 32], keys[LIMIT * 32], values[GROUPS * 32];
    float scores[GROUPS * LIMIT], result[GROUPS * 32];
    void head(View input, float *answer, int m, View trig) {
        const int width = (m + 15) & ~15;
        // Write rotary keys directly into packed columns. Complete the last
        // columns with zeros, then mask those columns before normalization.
        if (width != m)
            std::fill_n(keys + (width - 16) * 32, 16 * 32, 0.f);
        for (int i = 0; i < m; ++i) {
            View qi = input + i * 384, ki = qi + 128, vi = ki + 128;
            float *key = keys + (i / 16) * 512 + (i % 16);
            for (int t = 0; t < 16; t += 8) {
                Vec c = read(trig + 32 * i + t), s = read(trig + 32 * i + t + 16);
                Vec a = read(qi + t), b = read(qi + t + 16);
                save(q + i * 32 + t, a * c - b * s);
                save(q + i * 32 + t + 16, b * c + a * s);
            }
            for (int j = 0; j < 16; ++j) {
                float x = ki[j], y = ki[j + 16], c = trig[32 * i + j], s = trig[32 * i + j + 16];
                key[16 * j] = x * c - y * s;
                key[16 * (j + 16)] = y * c + x * s;
            }
            std::memcpy(values + i * 16, vi, 64);
            std::memcpy(values + (i + m) * 16, vi + 16, 64);
        }
        mul(q, keys, scores, m, 32, width);
        for (int i = 0; i < m; ++i) {
            float *row = scores + i * width;
            std::fill(row + m, row + width, -1e30f);
            Vec high = fill(-FLT_MAX);
            for (int j = 0; j < width; j += 8)
                high = _mm256_max_ps(high, read(row + j));
            high = fill(peak(high));
            Vec total{};
            for (int j = 0; j < width; j += 8) {
                Vec val = _ZGVdN8v_expf((read(row + j) - high) * fill(.17677669529663688f));
                save(row + j, val);
                total += val;
            }
            Vec inv = fill(1.f / sum(total));
            for (int j = 0; j < width; j += 8)
                save(row + j, read(row + j) * inv);
        }
        // Strip the right padding; mul now has an unpadded inner dimension.
        if (m != width) {
            for (int i = 1; i < m; ++i)
                std::memmove(scores + i * m, scores + i * width, sizeof(float) * m);
        }
        mul(scores, values, result, m, m, 32);
        for (int i = 0; i < m; ++i)
            std::memcpy(answer + 128 * i, result + 32 * i, 128);
    }
};

// All buffers are request-local. The largest are reused between nonoverlapping
// stages so the call does not copy a model, pad a tensor or allocate per head.
struct alignas(64) Work {
    Attention att;
    float state[GROUPS * 128], other[GROUPS * 128];
    float temp[std::max(AREA * MAX, 448 * GROUPS)];
    float a[CELLS * 96], b[CELLS * 96], start[(CELLS + 2) * 32], last[CELLS * 32];

    void step(int m, const Block &block, View table) {
        norm<128>(state, other, m, block.first);
        mul(other, block.qkv, temp, m, 128, 384);
        for (int head = 0; head < 4; ++head)
            att.head(temp + head * 32, other + head * 32, m, table);
        mul(other, block.mix, temp, m, 128, 128);
        add(state, temp, m * 128);
        norm<128>(state, other, m, block.second);
        mul(other, block.gate, temp, m, 128, 448);
        for (int i = 0; i < m; ++i) {
            View gate = temp + 448 * i;
            for (int j = 0; j < 224; j += 8) {
                Vec g = read(gate + j), u = read(gate + j + 224);
                save(a + i * 224 + j, g * u / (fill(1.f) + _ZGVdN8v_expf(-g)));
            }
        }
        mul(a, block.contract, temp, m, 224, 128);
        add(state, temp, m * 128);
    }

    // n = input length, q = question length, k = distinct observations.
    void encode(const Params &w, int k, View pictures, const int *ids, int n, int q, View pos) {
        mul(pictures, w.input, a, k, 256, 96);
        gelu<96>(a, k, w.bias);
        mul(a, w.latent, b, k, 96, 32);
        for (int i = 0; i < k; ++i)
            add(b + 32 * i, w.lb, 32);
        norm<32>(b, b, k, w.scale, w.shift);
        mul(pos, w.early, temp, n, 18, 32);
        std::fill_n(start, 32, 0.f);
        for (int i = 0; i < n; ++i) {
            float *here = start + (2 + i + (i >= q)) * 32;
            View source = b + 32 * ids[i];
            for (int j = 0; j < 32; j += 8)
                save(here + j, read(source + j) + read(temp + 32 * i + j));
        }
        for (int shift : {1, q + 2, n + 3})
            std::memcpy(start + 32 * shift, w.turn, 128);
        std::fill_n(start + 32 * (n + 4), 32, 0.f);
    }

    void layers(const Params &w, int live) {
        std::memcpy(last, start + 32, live * 128);
        for (int pass = 0; pass < 3; ++pass) {
            const int offset = (pass == 1 ? 2 : 0);
            const int m = (live + offset + 3) / 4;
            std::fill_n(state, offset * 32, 0.f);
            std::memcpy(state + 32 * offset, last, live * 128);
            std::fill(state + 32 * (live + offset), state + m * 128, 0.f);
            for (int i = 0; i < m; ++i)
                add(state + i * 128, w.phase + 128 * pass, 128);
            for (auto &block : w.layer)
                step(m, block, w.rotation);
            std::memcpy(last, state + 32 * offset, live * 128);
        }
        std::fill(last + 32 * live, last + 128 * ((live + 3) / 4), 0.f);
    }

    // Pull the group containing the first passage cell once. Every earlier
    // token still contributed its contextual state to every attention layer.
    void edges(const Params &w, int live, View pos, int q, int p) {
        int first = q + 2, begin = first / 4, m = (live + 3) / 4 - begin;
        norm<128>(last + begin * 128, state, m, w.cover, w.cb);
        mul(state, w.split, temp, m, 128, 256);
        for (int i = 0; i < p; ++i)
            std::memcpy(b + i * 96, start + (i + first) * 32, 96 * 4);
        mul(b, w.detail, a, p, 96, 64);
        add(a, temp + (first % 4) * 64, p * 64);
        norm<64>(a, a, p, w.align, w.ab);
        mul(pos + q * 18, w.late, b, p, 18, 64);
        add(a, b, p * 64);
        norm<64>(a, a, p, w.norm, w.nb);
        mul(a, w.down, b, p, 64, 64);
        gelu<64>(b, p, w.db);
        mul(b, w.end, a, p, 64, 80);
        for (int i = 0; i < p; ++i)
            add(a + 80 * i, w.eb, 80);
    }

    void vote(const Params &w, float *out, int p) {
        for (int i = 0; i < p; ++i) {
            View here = a + 80 * i;
            Vec a0 = read(here + 2), a1 = read(here + 10), a2 = read(here + 18), a3 = read(here + 26);
            float *row = out + i * BAND;
            int legal = std::min(BAND, p - i);
            for (int j = 0; j < legal; ++j) {
                View z = here + 80 * j + 34;
                Vec dot = (a0 * read(z) + a1 * read(z + 8)) + (a2 * read(z + 16) + a3 * read(z + 24));
                row[j] = sum(dot) * .17677669529663688f + here[0] + z[-33] + w.prior[j];
            }
            std::fill(row + legal, row + BAND, -std::numeric_limits<float>::infinity());
        }
    }
};

// Keep the local pointer array immutable. C bounds include all buffer lengths.
} // namespace
extern "C" int dimensions() {
    return FLOATS;
}
extern "C" int glance(View raw, int count, View pictures, int k, int bytes, const int *ids, int n, int q,
                      View pos, int side, float *out, int elements) noexcept {
    if (!raw || !pictures || !ids || !pos || !out || n < 2 || n > MAX || q <= 0 || q >= n ||
        count != FLOATS || k <= 0 || k > n || k * AREA * 4 != bytes || side != n * 18 ||
        elements != (n - q) * BAND)
        return 0;
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= k)
            return 0;
    Weight stream{raw};
    Params w(stream);
    if (stream.next - raw != count)
        return -1;
    std::unique_ptr<Work> area(new (std::nothrow) Work);
    if (!area)
        return -2;
    area->encode(w, k, pictures, ids, n, q, pos);
    area->layers(w, n + 3);
    area->edges(w, n + 3, pos, q, n - q);
    area->vote(w, out, n - q);
    return 1;
}
