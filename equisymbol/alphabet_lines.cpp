// Extract horizontal bands from one bounded grayscale plane. Keep the
// positive ink unchanged for cut placement and adjust only the camera input.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {
using Byte = uint8_t;

double median(std::vector<int>& v) {
    std::sort(v.begin(), v.end());
    return 0.5 * (v[(v.size()-1)/2] + v[v.size()/2]);
}

int threshold(int lo, int hi) {
    return lo + std::max(5, int(0.16*(hi-lo)));
}

std::pair<int,int> extremes(const Byte* p, int n) {
    int lo=255, hi=0;
    for (int i=0; i<n; ++i) {
        lo=std::min(lo, int(p[i]));
        hi=std::max(hi, int(p[i]));
    }
    return {lo,hi};
}

// Count the four edges including both instances of each corner.
bool dark_on_light(const Byte* in, int w, int h) {
    int bins[256]={};
    for (int x=0; x<w; ++x) {
        bins[in[x]]++;
        bins[in[(h-1)*w+x]]++;
    }
    for (int y=0; y<h; ++y) {
        bins[in[y*w]]++;
        bins[in[y*w+w-1]]++;
    }
    int k=0, used=0;
    while (used+bins[k]<w+h) used+=bins[k++];
    int l=k;
    if (used+bins[k]==w+h) {
        do ++l; while (bins[l]==0);
    }
    return k+l >= 254;
}

int measure(const Byte* in, int w, int h, Byte* ink, Byte* adjusted,
            int32_t* lines, int max_bands, int max_total) {
    const Byte polarity=dark_on_light(in,w,h) ? 255 : 0;
    for(int i=0; i<w*h; ++i) ink[i]=in[i]^polarity;
    const auto [lo,hi]=extremes(ink,w*h);
    if (hi-lo<8) return 0;
    const int level=threshold(lo,hi);
    std::vector<int> live(h);
    int maxrow=0;
    for(int y=0; y<h; ++y) {
        const Byte* row=ink+y*w;
        int count=0;
        for(int j=0; j<w; ++j) count+=(row[j]>level);
        live[y]=count;
        maxrow=std::max(maxrow,count);
    }

    const int required=std::max(1,int(maxrow*0.007));
    std::vector<std::pair<int,int>> runs, merged;
    int tallest=0;
    for(int i=0; i<h;) {
        if (live[i]<required) { ++i; continue; }
        int top=i;
        while(i<h && live[i]>=required) ++i;
        runs.emplace_back(top,i);
        tallest=std::max(tallest,i-top);
    }
    if (runs.empty()) return 0;
    std::vector<int> tall;
    for(auto [a,b]: runs) if (b-a>=tallest*0.35) tall.push_back(b-a);
    const int gap=std::max(1, int(0.19*median(tall)));
    for(auto [a,b]: runs) {
        if(!merged.empty() && a-merged.back().second<=gap) merged.back().second=b;
        else merged.emplace_back(a,b);
    }
    int count=0, total=0;
    for(auto [a,b]: merged) {
        if (b-a<2) continue;
        if(count==max_bands) return -1;
        const auto [black,white]=extremes(ink+w*a,(b-a)*w);
        if(white-black<8) return -2;
        int x0=w, x1=0;
        const int edge=threshold(black,white);
        for (int y=a;y<b;++y) {
            const Byte* row=ink+y*w;
            for(int x=0; x<x0; ++x) if(row[x]>edge){x0=x; break;}
            for(int x=w-1; x>=x1; --x) if(row[x]>edge){x1=x+1; break;}
        }
        if(x0>=x1) return -2;
        const int pixels=std::max(1, int(std::nearbyint(26.0*(x1-x0)/(b-a))));
        const int width=8*((pixels+31)/8);
        if(width>32768) return -3;
        total+=width;
        if(total>max_total) return -4;
        int32_t* dst=lines+6*count;
        dst[0]=x0; dst[1]=a; dst[2]=x1; dst[3]=b;
        dst[4]=pixels; dst[5]=width;
        ++count;
        // The intensity range for autocontrast belongs to the cropped area.
        int floor=black;
        if(x0>0 || x1<w) {
            floor=255;
            for (int y=a; y<b; ++y) {
                const Byte* row=ink+y*w;
                for(int i=x0; i<x1; ++i) floor=std::min(floor,int(row[i]));
                if(floor==black) break;
            }
        }
        if((floor==0 && white==255) || floor==white) {
            for(int y=a;y<b;++y) std::copy_n(ink+y*w+x0,x1-x0,adjusted+y*w+x0);
        } else {
            const double k=255.0/(white-floor), bias=-floor*k;
            Byte lut[256];
            for(int x=0; x<256; ++x) lut[x]=Byte(std::clamp(int(x*k+bias),0,255));
            for(int y=a; y<b; ++y)
                for(int x=x0; x<x1; ++x) adjusted[y*w+x]=lut[ink[y*w+x]];
        }
    }
    return count;
}
}

extern "C" int measurements(const Byte* in, int w, int h, Byte* ink, Byte* adjusted,
                            int32_t* lines, int max_bands, int max_total) {
    if (w<1 || h<1 || w>32768 || h>32768 || w>32000000/h ||
        max_bands<1 || max_bands>512 || max_total<1 || max_total>262144) return -1;
    try {return measure(in,w,h,ink,adjusted,lines,max_bands,max_total);}
    catch(...) {return -1;}
}
