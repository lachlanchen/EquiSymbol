// Find exact 32 by 32 ink matches at any translation. The row sum is
// only a bucket lookup. Every reported hit agrees in all 1024 bits.
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <algorithm>

using byte = std::uint8_t;
using Word = std::uint32_t;
using Bucket = std::uint64_t;
static constexpr Bucket step = 65537u + 16u;
static constexpr int side = 32;

static Word row(const byte* data) {
    return (Word(data[0]) << 24) | (Word(data[1]) << 16) |
           (Word(data[2]) << 8) | Word(data[3]);
}

extern "C" int printed_windows(const byte *ink, int h, int w, const byte *bank, int n,
                               std::int32_t *output, int limit) {
    if (h < side || w < side) return 0;
    if (h > 8192 || w > 8192 || static_cast<long long>(w)*h>8000000 ||
        n < 1 || n > 65536 || limit < 1) return -1;
    std::unordered_multimap<Bucket, int> index;
    index.reserve(n * 2);
    for (int i = 0; i != n; ++i) {
        Bucket hash = 0;
        Word active = 0;
        for (int y = 0; y != side; ++y) {
            const Word bits = row(bank + 128*i + 4*y);
            active |= bits;
            hash = hash*step+bits;
        }
        if (active) index.emplace(hash,i);
    }
    Bucket discard = 1;
    for (int y = 0; y != side; ++y) discard *= step;
    const int count = w - side+1;
    std::vector<Bucket> hashes(count);
    std::vector<Word> buffer(count * side);
    const bool allow_zero = index.count(0) != 0;
    int matches = 0;
    for (int y = 0; y < h; ++y) {
        const auto* stripe = ink + y*w;
        Word bits = 0;
        for (int j=0;j<side-1;++j) bits = (bits << 1) | stripe[j];
        auto* line = buffer.data() + count*(y%side);
        for(int x=0;x<count;++x){
            bits=(bits<<1)|stripe[x+side-1];
            hashes[x]=hashes[x]*step + bits - line[x]*discard;
            line[x]=bits;
        }
        if (y < side-1) continue;
        const int top=y-side+1;
        for(int x=0;x<count;++x){
            if (!hashes[x] && !allow_zero) continue;
            auto range = index.equal_range(hashes[x]);
            for (auto it=range.first;it!=range.second;++it) {
                const int i=it->second;
                int j=0;
                for (; j<side; ++j) {
                    if (buffer[((top+j)%side)*count+x]!=row(bank+128*i+4*j)) break;
                }
                if (j==side) {
                    if (matches>=limit) return -1;
                    output[3*matches]=top;
                    output[3*matches+1]=x;
                    output[3*matches+2]=i;
                    ++matches;
                }
            }
        }
    }
    return matches;
}
