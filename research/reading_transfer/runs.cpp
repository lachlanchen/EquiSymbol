// Index every length-47 window. Hash equality only locates candidates.
// The read-only index points at the caller's buffer of 32-bit scalars.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using Word = std::uint32_t;
using Hash = std::uint64_t;
constexpr Word N = 47, separator = 0x110000;
constexpr Hash radix = 1000003;
constexpr Hash power() {
    Hash x = 1;
    for (Word i = 1; i < N; ++i) x *= radix;
    return x;
}

template<class F>
bool each(const Word* a, Word n, F find) {
    Hash h = 0;
    Word run = 0;
    for (Word i = 0; i < n; ++i) {
        if (a[i] == separator) {
            h = run = 0;
        } else {
            if (run >= N) h -= power() * a[i-N];
            h = h * radix + a[i];
            if (++run >= N && find(h, i+1-N)) return true;
        }
    }
    return false;
}

struct Index {
    const Word* const data;
    std::vector<Word> offsets;
    explicit Index(const Word* a, Word n) : data(a) {
        std::size_t size = 8;
        while (size < std::size_t(n) * 2) size <<= 1;
        offsets.assign(size, 0);
        each(data, n, [this](Hash h, Word at){
            auto p = locate(h, data+at);
            if (!offsets[p]) offsets[p] = at+1;
            return false;
        });
    }
    std::size_t locate(Hash h, const Word* key) const {
        auto mask = offsets.size()-1;
        auto p = (h ^ (h >> 32)) & mask;
        while (offsets[p] && !std::equal(key, key+N, data+(offsets[p]-1))) p = (p+1) & mask;
        return p;
    }
};
}

extern "C" {
Index* index_runs(const Word* data, Word n) noexcept {
    try { return new Index(data,n); } catch (...) { return nullptr; }
}
bool hit(const Index* index, const Word* data, Word n) noexcept {
    return each(data,n,[index,data](Hash h, Word at){
        return index->offsets[index->locate(h,data+at)] != 0;
    });
}
void release(Index* index) noexcept { delete index; }
}
