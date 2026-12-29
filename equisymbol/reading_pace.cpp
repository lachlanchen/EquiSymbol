// Recover the exact source rectangle of every camera decision on the original.
// Coordinates are half-open. No interpolation or recognition at this stage.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>

namespace {
constexpr int cap = 8192;

// RGB bytes are left intact in the answer. Use the darkest component to
// assign low-contrast and coloured strokes to the appropriate original site.
void columns(const uint8_t* picture, int width, int top, int bottom, int channels,
             uint8_t* ink, int* cross) {
    std::fill(ink, ink + width, 0);
    std::fill(cross, cross + width, 0);
    uint8_t row[cap];
    for (int y = top; y < bottom; ++y) {
        const uint8_t* line = picture + channels * y * width;
        if (channels == 3) {
            for (int i = 0; i < width; ++i) {
                row[i] = 255 - std::min(line[3*i], std::min(line[3*i+1], line[3*i+2]));
            }
        } else {
            for (int i = 0; i < width; ++i) row[i] = 255 - line[i];
        }
        for (int i = 0; i < width; ++i) ink[i] |= row[i];
        for (int i = 1; i < width; ++i) cross[i] += std::min(row[i-1], row[i]);
    }
}
}

extern "C" int photo_cuts(const uint8_t* picture, int width, int height, int channels,
                          const int32_t* sites, int count, int32_t* result) noexcept {
    if (count < 0 || count > cap || width < 1 || width > cap ||
        height < 1 || height > cap || !(channels == 3 || channels == 1)) return 1;
    int mid[cap], left[cap], right[cap], cross[cap];
    uint8_t ink[cap];
    int lo = 0;
    while (lo < count) {
        int hi = lo + 1;
        int top = sites[lo*4+1], bottom = sites[lo*4+3];
        if (top < 0 || top >= bottom || bottom > height) return 2;
        while (hi < count && sites[4*hi+1] == top && sites[4*hi+3] == bottom) ++hi;
        // Stay within the range of the original signed-64 bit ordering.
        long double bound = (255.L*(bottom-top)+1)*(4*width+128)*(width+1.L)*(width+1.L);
        if (bound >= std::numeric_limits<int64_t>::max()) return 3;
        int n = hi - lo;
        if (n > width) return 3;
        int high = 0;
        for (int j = 0; j < n; ++j) {
            int x = sites[4*(lo+j)], r = sites[4*(lo+j)+2];
            if (x < 0 || r > width || r <= x) return 2;
            high = std::max(high, (x+r)/2-j);
            mid[j] = j + std::min(high, width-n);
            left[j] = mid[j] - (r-x)/2;
            right[j] = left[j] + (r-x);
        }
        columns(picture, width, top, bottom, channels, ink, cross);
        int start = 0, end = width;
        while (start < width && !ink[start]) ++start;
        if (start == width) return 3;
        while (end > start && !ink[end-1]) --end;
        start = std::min(start, mid[0]);
        end = std::max(end, mid[n-1]+1);
        for (int j = 0; j < n; ++j) {
            int stop = end;
            if (j + 1 < n) {
                const int target = right[j] + left[j+1];
                std::tuple<int, int, int> best{std::numeric_limits<int>::max(),0,0};
                for (int x = mid[j]+1; x <= mid[j+1]; ++x) {
                    auto key = std::make_tuple(cross[x], std::abs(2*x-target),
                                               std::max(x-mid[j], mid[j+1]-x));
                    if (key < best) { best = key; stop = x; }
                }
            }
            int a = start, b = stop;
            while (a < b && !ink[a]) ++a;
            if (a == b) a = start;
            else while (b > a && !ink[b-1]) --b;
            int32_t* box = result + 4*(lo+j);
            box[0] = a; box[1] = top; box[2] = b; box[3] = bottom;
            start = stop;
        }
        lo = hi;
    }
    return 0;
}
