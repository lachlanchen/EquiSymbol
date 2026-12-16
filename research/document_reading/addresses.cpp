// All maximizing source addresses for normalized edit credit. Offline only.
// Sources are ASCII plus one unknown-ink symbol. Input 255 can occur only
// on the reference side and compares unequal to every source symbol.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

using byte = std::uint8_t;
using Address = std::int32_t;

struct Match {
    int numerator = 0;
    int denominator = 1;
    std::vector<Address> addresses;
    void visit(int left, int length, int dim, int distance, int stride) {
        if (2 * distance >= dim) return;
        int success = dim - distance;
        int difference = success * denominator - numerator * dim;
        if (difference < 0) return;
        if (difference > 0) {
            numerator = success;
            denominator = dim;
            addresses.clear();
        }
        addresses.push_back(Address(left * stride + length - 1));
    }
};

// Myers' bit-vector update for unit insertion, deletion and substitution cost.
// Restart at each legal left edge to retain ties and preserve the varying
// denominator max(length, m). No alignment starts outside the chosen span.
template<class T>
void bit_spans(const byte* page, int n, int stride, const byte* ref, int m, Match& best) {
    std::array<T, 256> masks{};
    for (int i = 0; i < m; ++i) masks[ref[i]] |= T(1) << i;
    const int longest = std::min(stride, 2 * m - 1);
    const T high = T(1) << (m - 1);
    for (int i = 0; i + m / 2 < n; ++i) {
        if (page[i] == 32) continue;
        T positive = ~T(0), negative = 0;
        int cost = m;
        for (int j = i; j < n && j - i < longest; ++j) {
            const T eq = masks[page[j]];
            const T vertical = eq | negative;
            const T same = ((((eq & positive) + positive) ^ positive) | eq);
            T up = negative | ~(same | positive);
            T down = positive & same;
            cost += int((up & high) != 0) - int((down & high) != 0);
            up = (up << 1) | T(1);
            down <<= 1;
            positive = down | ~(vertical | up);
            negative = up & vertical;
            int length = j - i + 1;
            if (page[j] != 32 && 2 * length > m)
                best.visit(i, length, std::max(m, length), cost, stride);
        }
    }
}

// With a 96-cell output only reference lengths 129 through 191 require
// the unrestricted recurrence. Others cannot have positive credit.
void long_spans(const byte* page, int n, int stride, const byte* ref, int m, Match& best) {
    std::vector<int> row(m + 1);
    for (int i = 0; i + m / 2 < n; ++i) {
        if (page[i] == 32) continue;
        for (int k = 0; k <= m; ++k) row[k] = k;
        for (int j = i; j < n && j - i < stride; ++j) {
            int prev = row[0]++;
            for (int k = 1; k <= m; ++k) {
                int old = row[k];
                row[k] = std::min({old + 1, row[k-1] + 1, prev + int(page[j] != ref[k-1])});
                prev = old;
            }
            if (page[j] != 32) best.visit(i, j - i + 1, std::max(m, j - i + 1), row[m], stride);
        }
    }
}

extern "C" int best_addresses(const byte* page, int n, int stride,
                               const byte* ref, int m,
                               Address* data, int capacity, int* a, int* b) {
    if (n < 0 || n > 1000000 || stride < 1 || stride > 96 || m <= 0 ||
        m >= 2 * stride || capacity < 0) return -1;
    Match best;
    if (m <= 64) bit_spans<std::uint64_t>(page, n, stride, ref, m, best);
    else if (m <= 128) bit_spans<unsigned __int128>(page, n, stride, ref, m, best);
    else long_spans(page, n, stride, ref, m, best);
    *a = best.numerator;
    *b = best.denominator;
    if (int(best.addresses.size()) <= capacity) {
        std::copy(best.addresses.begin(), best.addresses.end(), data);
    }
    return int(best.addresses.size());
}
