// Specialization for opaque, noninterlaced eight-bit RGB screens.
// Every chunk, checksum and decoded length must agree. Anything else
// goes through the ordinary metadata-aware image loader.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <memory>
#include <vector>
#include <libdeflate.h>

namespace {
using U8 = unsigned char;
using U32 = uint32_t;

U32 get(const U8 *s) {
    return U32(s[0])<<24 | U32(s[1])<<16 | U32(s[2])<<8 | s[3];
}

bool check(const U8 *src, size_t n, U8 *raw, size_t size, int w, int h) {
    if (n<57 || n>33554432 ||
        std::memcmp(src,"\x89PNG\r\n\x1a\n\0\0\0\rIHDR",16) ||
        get(src+16)!=U32(w) || get(src+20)!=U32(h) ||
        src[24]!=8 || get(src+25)!=(2u<<24) ||
        libdeflate_crc32(0,src+12,17)!=get(src+29)) return false;
    size_t i=33;
    std::vector<U8> idat;
    idat.reserve(n-45);
    while (n-i>12) {
        size_t m=get(src+i);
        if (m>n-i-12 || std::memcmp(src+i+4,"IDAT",4) ||
            libdeflate_crc32(0,src+i+4,m+4)!=get(src+i+8+m)) return false;
        idat.insert(idat.end(),src+i+8,src+i+8+m);
        i+=12+m;
    }
    if (idat.empty() || n-i!=12 || get(src+i)!=0 ||
        std::memcmp(src+i+4,"IEND\xae\x42\x60\x82",8)) return false;
    std::unique_ptr<libdeflate_decompressor,decltype(&libdeflate_free_decompressor)>
        d(libdeflate_alloc_decompressor(),libdeflate_free_decompressor);
    size_t consumed=0, written=0;
    return d && libdeflate_zlib_decompress_ex(d.get(),idat.data(),idat.size(),
        raw,size,&consumed,&written)==LIBDEFLATE_SUCCESS &&
        consumed==idat.size() && written==size;
}

inline int predict(int a,int b,int c) {
    const int x=std::abs(b-c), y=std::abs(a-c), z=std::abs(a+b-2*c);
    return x<=y && x<=z ? a : (y<=z ? b : c);
}

template<bool paeth>
void filter(const U8 *raw,const U8 *up,U8 *line,int n) {
    int a[3]={0,0,0}, c[3]={0,0,0};
    const U8 zero[24]={};
    for (int x=0;x<n;) {
        // If a==c in Paeth, the predictor is b in each channel.
        // A zero residual preserves this invariant for the next column.
        if (paeth && x+24<=n && std::memcmp(raw+x,zero,24)==0) {
            if(a[0]==c[0] && a[1]==c[1] && a[2]==c[2]) {
                std::memcpy(line+x,up+x,24);
                for(int j=0;j<3;++j) a[j]=c[j]=up[x+21+j];
                x+=24;
                continue;
            }
        }
        for(int j=0;j<3;++j){
            int b=up[x+j];
            int value=paeth?predict(a[j],b,c[j]):(a[j]+b)/2;
            line[x+j]=U8(value+raw[x+j]);
            a[j]=line[x+j];
            c[j]=b;
        }
        x+=3;
    }
}

bool pixels(const U8 *raw,U8 *rgb,int w,int h){
    const int n=w*3;
    std::vector<U8> zero(n,0);
    for(int y=0;y<h;++y,rgb+=n,raw+=n){
        const U8 *up=y?rgb-n:zero.data();
        switch(*raw++){
            case 0:std::memcpy(rgb,raw,n);break;
            case 1:
                std::memcpy(rgb,raw,3);
                for(int i=3;i<n;++i)rgb[i]=U8(raw[i]+rgb[i-3]);
                break;
            case 2:
                for(int i=0;i<n;++i)rgb[i]=U8(raw[i]+up[i]);
                break;
            case 3:filter<false>(raw,up,rgb,n);break;
            case 4:filter<true>(raw,up,rgb,n);break;
            default:return false;
        }
    }
    return true;
}
} // namespace

extern "C" int screen_rgb(const U8* src,size_t n,int w,int h,U8* rgb) noexcept {
    if(!src || !rgb || w<2 || h<2 || w>32768 || h>32768 ||
       size_t(w)*h>16000000 || n<57 || n>33554432) return 0;
    try {
        size_t bytes=size_t(w*3+1)*h;
        std::unique_ptr<U8[]> raw(new U8[bytes]);
        return check(src,n,raw.get(),bytes,w,h) && pixels(raw.get(),rgb,w,h);
    } catch (...) {return 0;}
}
