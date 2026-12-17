// A fast path for 8-bit, opaque, uninterlaced gray pages. Other formats,
// profiles and transformations stay with the full reader.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <vector>
#include <libdeflate.h>
#ifdef __SSE2__
#include <emmintrin.h>
#endif

namespace {
using Byte = uint8_t;

inline uint32_t be(const Byte* s) {
    return (uint32_t(s[0])<<24)|(uint32_t(s[1])<<16)|(uint32_t(s[2])<<8)|s[3];
}

// Decode the sub filter exactly as horizontal inclusive sums in Z/256.
void sub(const Byte* src,Byte* dst,int n) {
    int i=0, left=0;
#ifdef __SSE2__
    for(;i+16<=n;i+=16) {
        auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+i));
        b=_mm_add_epi8(b,_mm_slli_si128(b,1));
        b=_mm_add_epi8(b,_mm_slli_si128(b,2));
        b=_mm_add_epi8(b,_mm_slli_si128(b,4));
        b=_mm_add_epi8(b,_mm_slli_si128(b,8));
        b=_mm_add_epi8(b,_mm_set1_epi8(static_cast<char>(left)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+i),b);
        left=_mm_extract_epi16(b,7)>>8;
    }
#endif
    for(;i<n;++i) dst[i]=Byte(left=(left+src[i])&255);
}

inline int nearest(int a,int b,int c) {
    int da=std::abs(b-c),db=std::abs(a-c),dc=std::abs(a+b-2*c);
    return (da<=db && da<=dc) ? a : db<=dc ? b:c;
}

inline uint64_t load(const Byte* p) {
    uint64_t x;
    std::memcpy(&x,p,8);
    return x;
}

// If the first pair of left values agree, every zero residual keeps
// matching the row above. If instead the upper run is constant and starts
// at the corner, every zero residual copies the left value.
template<bool paeth>
void predict(const Byte* src,const Byte* above,Byte* dst,int w) {
    constexpr uint64_t copy = 0x0101010101010101ULL;
    int a=0,c=0;
    int i=0;
    for(;i+8<=w;i+=8) {
        uint64_t r=load(src+i), top=load(above+i);
        if(!r) {
            if(paeth && a==c) {
                std::memcpy(dst+i,&top,8);
                a=c=above[i+7];
                continue;
            }
            if(top==copy*(paeth?c:a)) {
                std::memset(dst+i,a,8);
                if(!paeth) c=a;
                continue;
            }
        }
        for(int j=i;j<i+8;++j) {
            int b=above[j];
            a=(src[j]+(paeth?nearest(a,b,c):((a+b)>>1)))&255;
            c=b;
            dst[j]=Byte(a);
        }
    }
    for(;i<w;++i) {
        int b=above[i];
        a=(src[i]+(paeth?nearest(a,b,c):((a+b)>>1)))&255;
        c=b;
        dst[i]=Byte(a);
    }
}

int planes(const Byte* src, Byte* dst,int w,int h) {
    std::array<Byte,16384> zero{};
    for(int y=0;y<h;++y,src+=w,dst+=w) {
        const Byte* prior = y ? dst-w : zero.data();
        switch(*src++) {
         case 0:std::memcpy(dst,src,w);break;
         case 1:sub(src,dst,w);break;
         case 2:
           for(int j=0;j<w;++j)dst[j]=Byte(src[j]+prior[j]);
           break;
         case 3:predict<false>(src,prior,dst,w);break;
         case 4:predict<true>(src,prior,dst,w);break;
         default:return 0;
        }
    }
    return 1;
}

int decode(const Byte* src,size_t n,Byte* dst,int w,int h) {
    // The length and CRC of every chunk are checked, including IEND.
    if(std::memcmp(src,"\x89PNG\r\n\x1a\n",8)||be(src+8)!=13||std::memcmp(src+12,"IHDR",4)
        ||be(src+16)!=uint32_t(w)||be(src+20)!=uint32_t(h)
        ||src[24]!=8||be(src+25)!=0||libdeflate_crc32(0,src+12,17)!=be(src+29)) return 0;
    size_t i=33;
    std::vector<Byte> packed;
    while(n-i>12) {
        size_t len=be(src+i);
        if(len>n-i-12||std::memcmp(src+i+4,"IDAT",4))return 0;
        if(libdeflate_crc32(0,src+i+4,len+4)!=be(src+i+8+len))return 0;
        if(packed.empty())packed.reserve(n-45);
        packed.insert(packed.end(),src+i+8,src+i+8+len);
        i+=12+len;
    }
    if(n-i!=12||be(src+i)||std::memcmp(src+i+4,"IEND\xae\x42\x60\x82",8)||packed.empty())return 0;
    auto d=std::unique_ptr<libdeflate_decompressor,decltype(&libdeflate_free_decompressor)>(
        libdeflate_alloc_decompressor(),libdeflate_free_decompressor);
    if(!d)return 0;
    size_t m=size_t(w+1)*h,used=0,written=0;
    auto raw=std::unique_ptr<Byte[]>(new Byte[m]);
    if(libdeflate_zlib_decompress_ex(d.get(),packed.data(),packed.size(),raw.get(),m,&used,&written)!=LIBDEFLATE_SUCCESS ||
        used!=packed.size()||written!=m)return 0;
    return planes(raw.get(),dst,w,h);
}
}

extern "C" int grayscale(const uint8_t* src,size_t len,uint8_t* dst,int w,int h) {
    if(!src||!dst||len<57||len>(24u<<20)||h<1||w<1||w>16384||h>16384||w>32000000/h)return 0;
    try{return decode(src,len,dst,w,h);}catch(...){return 0;}
}
// Construct the same centered triangular sampling weights for an 8-bit
// plane as the bounded grayscale path in Pillow 10.4. Each axis rounds
// independently. Common supports use a fixed-width inner loop.
namespace {
constexpr unsigned DP=22, ONE=1u<<DP, HALF=ONE/2;
struct Tap {int position; int size; int w[4];};

bool taps(int input,int output,Tap* weights) {
    const double step=double(input)/output;
    const double span=std::max(step,1.0);
    if(span>2)return false;
    const double reciprocal=1.0/span;
    for(int k=0;k<output;++k) {
        double mid=(k+0.5)*step;
        int a=std::max(0,int(mid-span+0.5));
        int b=std::min(input,int(mid+span+0.5));
        if(b<=a||b-a>4)return false;
        double coeff[4]={},norm=0;
        for(int f=a;f<b;++f) {
            coeff[f-a]=std::max(0.,1-std::abs(f-mid+0.5)*reciprocal);
            norm+=coeff[f-a];
        }
        if(!(norm>0))return false;
        auto& t=weights[k];
        t.position=a;t.size=b-a;
        for(int j=0;j<4;++j)t.w[j]=int((coeff[j]/norm)*ONE+0.5);
    }
    return true;
}

template<int K>
void column(const Byte* p,Byte* q,int h,int in_stride,int out_stride,const int* v) {
    for(int y=0;y<h;++y) {
        const Byte* row=p+y*in_stride;
        unsigned n=HALF;
        for(int j=0;j<K;++j)n+=v[j]*row[j];
        q[y*out_stride]=Byte(n>>DP);
    }
}

template<int K>
void row(const Byte* p,Byte* q,int n,const int* v) {
    for(int x=0;x<n;++x) {
        unsigned a=HALF;
        for(int i=0;i<K;++i)a+=p[i*n+x]*v[i];
        q[x]=Byte(a>>DP);
    }
}

void horizontal(const Byte* p,Byte* q,int n,int h,int stride,const Tap* t) {
    for(int x=0;x<n;++x) {
        auto u=p+t[x].position;
        const auto v=t[x].w;
        switch(t[x].size) {
          case 1:column<1>(u,q+x,h,stride,n,v);break;
          case 2:column<2>(u,q+x,h,stride,n,v);break;
          case 3:column<3>(u,q+x,h,stride,n,v);break;
          case 4:column<4>(u,q+x,h,stride,n,v);break;
        }
    }
}

void vertical(const Byte* p,Byte* q,int n,int stride,const Tap* t) {
    for(int y=0;y<26;++y) {
        const auto u=p+t[y].position*n;
        const auto v=t[y].w;
        switch(t[y].size) {
          case 1:row<1>(u,q,n,v);break;
          case 2:row<2>(u,q,n,v);break;
          case 3:row<3>(u,q,n,v);break;
          case 4:row<4>(u,q,n,v);break;
        }
        q+=stride;
    }
}

int sample(const Byte* pixels,int w,int h,const int32_t* desc,int count,Byte* out,int stride) {
    std::array<Tap,26> y;
    std::unique_ptr<Tap[]> x(new Tap[stride]);
    std::unique_ptr<Byte[]> area(new Byte[52*stride]);
    for(int i=0;i<count;++i,desc+=6,out+=32*stride) {
        int a=desc[0],b=desc[1],r=desc[2],s=desc[3],n=desc[4];
        if(a<0||b<0||r<=a||s<=b||r>w||s>h||n<1||n>stride-24)return 0;
        int width=r-a,height=s-b;
        if(height==26&&width==n) {
            for(int j=0;j<26;++j) std::memcpy(out+(j+3)*stride+12,pixels+(b+j)*w+a,n);
            continue;
        }
        if(height>52||!taps(height,26,y.data())||!taps(width,n,x.get()))return 0;
        horizontal(pixels+b*w+a,area.get(),n,height,w,x.get());
        vertical(area.get(),out+3*stride+12,n,stride,y.data());
    }
    return 1;
}
}

extern "C" int sample_bands(const uint8_t* plane,int w,int h,const int32_t* rows,int n,uint8_t* grid,int stride) {
    if(!plane||!rows||!grid||n<1||n>64||stride<25||stride>32768/n||
       w<1||w>16384||h<1||h>16384||w>32000000/h)return 0;
    try{return sample(plane,w,h,rows,n,grid,stride);}catch(...){return 0;}
}



// Pack the selected rectangles only. Return complete RGBA evidence,
// independent of the reading or the confidence assigned by the camera.
extern "C" int extract(const Byte* plane,int w,int h,const int32_t* boxes,
                       int n,Byte* out,size_t capacity) {
    if(!plane||!boxes||!out||n<1||w<1||w>32768||h<1||h>32768||w>32000000/h)return 0;
    for(int i=0;i<n;++i,boxes+=4) {
        int l=boxes[0],t=boxes[1],r=boxes[2],b=boxes[3];
        if(l<0||t<0||r>w||b>h||l>=r||t>=b)return 0;
        size_t len=size_t(r-l)*(b-t)*4;
        if(len>capacity)return 0;
        capacity-=len;
        for(int y=t;y<b;++y) {
            const Byte* p=plane+y*w+l;
            for(int x=0;x<r-l;++x) {
                out[4*x]=out[4*x+1]=out[4*x+2]=p[x];
                out[4*x+3]=255;
            }
            out+=4*(r-l);
        }
    }
    return capacity==0;
}
