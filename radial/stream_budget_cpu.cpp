// Same AVX2 field and answer kernel. Compile this translation unit instead
// of the original when the two learned landmark maps are present.
#define dimensions ordinary_dimensions
#define glance ordinary_glance
#include "stream_glance_cpu.cpp"
#undef glance
#undef dimensions
#include <cstdint>
#include <utility>

namespace {
constexpr int FEATURES = 110, WIDE = FLOATS + FEATURES * 96;
constexpr int SCALE = 1 << 19;

inline int divide(int x, int d) {
    const int64_t a = int64_t(x) * SCALE;
    return int(a < 0 ? -((-a + d / 2) / d) : (a + d / 2) / d);
}

struct Moments {
    int mass, center;
    Moments operator+(Moments b) const { return {mass+b.mass,center+b.center}; }
    Moments operator-(Moments b) const { return {mass-b.mass,center-b.center}; }
    void write(float *out) const {
        float den = float(mass) + float(SCALE);
        out[0] = float(mass) / den;
        out[1] = float(center) / den;
    }
};

// All starts are grouped by exact two-half identities. An ID of zero
// means that a run crossed an edge. Caller IDs start at zero, so reserve it.
void calculate(const int *ids, int n, int q, float *out) {
    int codes[MAX];
    for (int i=0; i<n; ++i) codes[i] = ids[i]+1;
    std::pair<int,int> keys[MAX];
    for (int width=1, col=0; width<=16; width*=2, col+=2) {
        Moments bins[MAX+1][2] = {};
        Moments starts[MAX+1] = {}, ends[MAX+1] = {};
        if (width>1) {
            int h=width/2;
            for (int i=0; i<n; ++i) {
                int right = i<q ? q : n;
                int key = i+width<=right ? (MAX+1)*codes[i]+codes[i+h] : 0;
                keys[i] = {key,i};
            }
            std::sort(keys,keys+n);
            int index=0, last=0;
            for (int i=0; i<n; ++i) {
                index += keys[i].first!=last;
                last=keys[i].first;
                codes[keys[i].second]=index;
            }
        }
        for (int i=0; i<n; ++i) {
            if (!codes[i]) continue;
            auto &dest=bins[codes[i]][i>=q];
            ++dest.mass;
            dest.center+=2*i+width-(i<q?q:q+n);
        }
        for (int i=0; i<n; ++i) {
            if (!codes[i]) continue;
            int side=i>=q;
            auto a=bins[codes[i]][side], b=bins[codes[i]][!side];
            if (!b.mass) continue;
            Moments v={divide(1,a.mass), divide(b.center,b.mass*(side?q:n-q)*a.mass)};
            starts[i+1]=v;
            ends[i+width]=v;
        }
        for (int i=0; i<n; ++i) {
            starts[i+1]=starts[i+1]+starts[i];
            ends[i+1]=ends[i+1]+ends[i];
        }
        for (int i=0; i<n; ++i) {
            float *p = out + i*FEATURES + col;
            int lo=i<q?0:q, hi=i<q?q:n;
            (starts[hi]-starts[lo]).write(p);
            (ends[i]-starts[lo]).write(p+10);
            (starts[hi]-starts[i+1]).write(p+20);
            int field=30;
            for (int r : {1,8,32,128}) {
                (ends[i]-ends[std::max(lo,i-r)]).write(p+field);
                (starts[std::min(hi,i+1+r)]-starts[i+1]).write(p+field+10);
                field+=20;
            }
        }
    }
}

struct Conserved : Work {
    float evidence[MAX*FEATURES];
    void augmented_edges(const Params &w, View projection, int live, View pos, int q, int p) {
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
        mul(evidence + q * FEATURES, projection, b, p, FEATURES, 64);
        add(a, b, p * 64);
        norm<64>(a, a, p, w.norm, w.nb);
        mul(a, w.down, b, p, 64, 64);
        gelu<64>(b, p, w.db);
        mul(b, w.end, a, p, 64, 80);
        for (int i = 0; i < p; ++i)
            add(a + 80 * i, w.eb, 80);
    }
};
}  // namespace

extern "C" int feature_map(const int *ids, int n, int q, float *out, int count) noexcept {
    if (!ids || !out || n<2 || n>MAX || q<=0 || q>=n || count!=n*FEATURES) return 0;
    for (int i=0; i<n; ++i) if(ids[i]<0 || ids[i]>=n) return 0;
    calculate(ids,n,q,out);
    return 1;
}

extern "C" int dimensions() {
    return WIDE;
}
extern "C" int glance(View raw, int count, View pictures, int k, int bytes, const int *ids, int n, int q,
                      View pos, int side, float *out, int elements) noexcept {
    if (!raw || !pictures || !ids || !pos || !out || n < 2 || n > MAX || q <= 0 || q >= n ||
        count != WIDE || k <= 0 || k > n || k * AREA * 4 != bytes || side != n * 18 ||
        elements != (n - q) * BAND)
        return 0;
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= k)
            return 0;
    Weight stream{raw};
    Params w(stream);
    View entry = stream.take(FEATURES * 32);
    View exit_map = stream.take(FEATURES * 64);
    if (stream.next - raw != count)
        return -1;
    std::unique_ptr<Conserved> area(new (std::nothrow) Conserved);
    if (!area)
        return -2;
    area->encode(w, k, pictures, ids, n, q, pos);
    calculate(ids, n, q, area->evidence);
    // Add the second input projection only to glyphs, before grouping.
    mul(area->evidence, entry, area->temp, n, FEATURES, 32);
    add(area->start + 64, area->temp, q * 32);
    add(area->start + 32 * (q + 3), area->temp + q * 32, (n - q) * 32);
    area->layers(w, n + 3);
    area->augmented_edges(w, exit_map, n + 3, pos, q, n - q);
    area->vote(w, out, n - q);
    return 1;
}
