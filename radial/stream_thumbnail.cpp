// Exact thumbnail preparation for small RGBA pictures. Resize still runs
// through OpenCV so the native and reference paths use the same filter.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cfenv>

namespace {
constexpr int limit = 128;
using Byte = uint8_t;

int quantile(const int *counts, int at) {
    int i = 0;
    while (i < 255 && at >= counts[i]) at -= counts[i++];
    return i;
}

void normalize(const Byte *rgba, int w, int h, float *dst) {
    const int n = w*h;
    Byte plane[limit*limit];
    int counts[256] = {}, border[256] = {};
    for (int i=0; i<n; ++i) {
        const auto *p = rgba+4*i;
        const int luma = (19595*p[0]+38470*p[1]+7471*p[2]+32768)>>16;
        const int blend = 255*(255-p[3])+luma*p[3];
        plane[i] = Byte((blend+127)/255);
    }
    for (int i=0; i<n; ++i) counts[plane[i]]++;
    // The horizontal and vertical margins both include the corners.
    for (int i=0; i<w; ++i) {
        border[plane[i]]++;
        border[plane[(h-1)*w+i]]++;
    }
    for (int i=0; i<h; ++i) {
        border[plane[i*w]]++;
        border[plane[i*w+w-1]]++;
    }
    const int lo = quantile(counts,n/100);
    const int hi = quantile(counts,n-1-n/100);
    const bool dark = quantile(border,h+w-1)+quantile(border,h+w)>254;
    const float gain = 255.0f/float(std::max(hi-lo,32));
    const float baseline = float(dark ? hi : -lo);
    const float sign = dark ? -1.0f : 1.0f;
    for (int i=0; i<n; ++i) {
        const float contrast = std::max(0.0f, baseline + sign*float(plane[i]));
        dst[i] = std::min(255.0f, std::nearbyint(contrast*gain))/255.0f;
    }
}
}

extern "C" int prepare(const Byte *rgba, int n, int w, int h, float *out) {
    if (!rgba || !out || n<1 || n>1024 || w<1 || h<1 || w>limit || h>limit ||
        std::fegetround()!=FE_TONEAREST) return 0;
    for (int i=0; i<n; ++i) normalize(rgba+4*i*w*h,w,h,out+i*w*h);
    return 1;
}

extern "C" int pool(const float *patch, int n, int w, int h, Byte *out) {
    if (!patch || !out || n<1 || n>1024 || w<1 || h<1 || w>40 || h>40 ||
        std::fegetround()!=FE_TONEAREST) return 0;
    const int x=(48-w)/2,y=(48-h)/2;
    Byte ink[48][48] = {};
    for (int a=0; a<n; ++a) {
        for (int j=0; j<h; ++j)
            for (int i=0; i<w; ++i)
                ink[y+j][x+i]=Byte(std::nearbyint(std::min(1.f,std::max(0.f,patch[j*w+i]))*255.f));
        for (int j=0; j<16; ++j) {
            for (int i=0; i<16; ++i) {
                int v=4;
                for (int s=0; s<3; ++s) {
                    const Byte *p=ink[3*j+s]+3*i;
                    v+=p[0]+p[1]+p[2];
                }
                *out++=Byte(v/9);
            }
        }
        patch+=w*h;
    }
    return 1;
}
