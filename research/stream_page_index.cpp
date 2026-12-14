// Expand signed local corpora in place without another copy of their text.
// The table records a byte length followed by the bytes of a piece.
// A window may start in the middle of a piece, even when a scalar crosses pieces.
#include <cstdint>
#include <algorithm>
using U = std::uint32_t;
using W = std::uint64_t;
using H = std::uint16_t;
using B = std::uint8_t;
namespace {
constexpr U BOUNDARY = 0x110000, PAD = BOUNDARY+1;
struct Decode {
    U left = 0, word = 0, low = 0;
    // 0 incomplete, 1 complete, -1 invalid
    int add(B c) {
        if (left) {
            if ((c & 192) != 128) return -1;
            word = word * 64 + (c & 63);
            if (--left) return 0;
            return (word >= low && word < BOUNDARY && (word < 0xd800 || word > 0xdfff)) ? 1 : -1;
        }
        if (c < 128) { word = c; return 1; }
        if (c < 194 || c > 244) return -1;
        if (c < 224) { left=1; low=128; word=c & 31; }
        else if (c < 240) { left=2; low=2048; word=c & 15; }
        else { left=3; low=65536; word=c & 7; }
        return 0;
    }
};

// Starting BPE offset (32 bits), intra-piece byte (8), used cells (16).
W encode(U pos, U offset, U size) {
    return pos | (W(offset)<<32) | (W(size)<<40);
}

int expand(const B* table, U limit, U stride, const H* tokens, U n, W location, U width, U* dst) {
    U start=U(location), off=U((location>>32)&255), used=U(location>>40);
    if (!used || used>width || start>=n) return -1;
    Decode d;
    U i=0;
    for (U p=start; i<used; ++p,off=0) {
        if (p>=n) return -2;
        auto key=tokens[p];
        if (key>=limit) {
            if (d.left || key>=limit+2 || off) return -3;
            dst[i++]=BOUNDARY;
            continue;
        }
        auto a=table+key*stride;
        if (a[0]>=stride || off>=a[0]) return -4;
        for (U j=off; j<a[0] && i<used; ++j) {
            int code=d.add(a[j+1]);
            if (code<0) return -5;
            if (code) dst[i++]=d.word;
        }
    }
    std::fill(dst+used,dst+width,PAD);
    return 0;
}
}

// Each segment starts at a real record and ends at a real record boundary.
// The excluded ranges are removed by the caller before indexing.
extern "C" long long locate(const B* table, U limit, U stride, const H* tokens,
                            U n, U lo, U hi, U width, W* dst, U capacity, W* counts) {
    if (hi>n || hi<=lo || !width || width>65535 || stride>256) return -1;
    Decode d;
    bool inside=false;
    U pages=0, used=0, first=lo, offset=0;
    auto put = [&](U p,U j,U value) {
        if (!used) { first=p; offset=j; }
        ++counts[value];
        if (++used==width) {
            if (pages>=capacity) return false;
            dst[pages++]=encode(first,offset,used);
            used=0;
        }
        return true;
    };
    U glyph_start=lo, byte_start=0;
    for (U p=lo; p<hi; ++p) {
        auto key=tokens[p];
        if (key>=limit) {
            if (d.left || key!=limit+(!inside)) return -2;
            inside=!inside;
            if (!put(p,0,BOUNDARY)) return -3;
        } else {
            const B* a=table+key*stride;
            if (!inside || !a[0] || a[0]>=stride) return -4;
            for (U j=0; j<a[0]; ++j) {
                if (!d.left) { glyph_start=p; byte_start=j; }
                int code=d.add(a[j+1]);
                if (code<0) return -5;
                if (code && !put(glyph_start,byte_start,d.word)) return -6;
            }
        }
    }
    if (inside || d.left) return -7;
    if (used) {
        if (pages>=capacity) return -8;
        dst[pages++]=encode(first,offset,used);
    }
    return pages;
}

extern "C" int gather_pages(const B* table, U limit, U stride, const H* const* pools,
                            const U* sizes, U groups, const W* requests, U rows, U width, U* dst) {
    for(U i=0; i<rows; ++i) {
        W k=requests[2*i], address=requests[2*i+1];
        if (k>=groups) return -10;
        int status=expand(table,limit,stride,pools[k],sizes[k],address,width,dst+W(i)*width);
        if(status) return status;
    }
    return 0;
}
