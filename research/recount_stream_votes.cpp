// Independent membership test for a normalized 47-character match.
// Index every 24-character query seed. Scan disjoint 24-character blocks
// in each book. Every shared run of 47 contains an entire aligned block.
// Check the actual letters to its left and right before recording a match.
#include "stream_page_index.cpp"
#include <vector>
#include <cstring>

namespace {
constexpr U part = 24;
constexpr U size = 47;
constexpr U bins = 1 << 22;
struct Seed { U owner, index, next; };
inline U bucket(const U *p) {
    W h=0;
    for (U j=0; j<part; ++j) h=h*257+p[j];
    return U((h*0x9e3779b97f4a7c15ULL)>>(64-22));
}

bool extends(const U *query, U length, U at, const U *doc, U n, U i) {
    if (std::memcmp(query+at,doc+i,part*sizeof(U))) return false;
    U k=0;
    while (k<at && k<i && k<size-part && query[at-k-1]==doc[i-k-1]) ++k;
    U need=size-part-k;
    if (length-at-part<need || n-i-part<need) return false;
    return !std::memcmp(query+at+part,doc+i+part,need*sizeof(U));
}
}

extern "C" int recount(const B* table,U limit,U stride,const H* tokens,U total,
                        const U *gaps,U ngaps,const U *keep,const U *letters,
                        const U *offsets,U cases,U length,B *found,W *stats) {
    if (!limit || !stride || stride>256 || !cases || !total || offsets[0] || offsets[cases]!=length)
        return -1;
    std::vector<U> heads(bins,0);
    std::vector<Seed> nodes(1);
    for (U j=0;j<cases;++j) {
        U a=offsets[j],b=offsets[j+1];
        if (a>b || b>length) return -2;
        if (b-a<size) continue;
        for (U i=a;i<=b-part;++i) {
            U key=bucket(letters+i);
            nodes.push_back({j,i-a,heads[key]});
            heads[key]=static_cast<U>(nodes.size()-1);
        }
    }
    std::vector<U> doc;
    auto compare=[&]() {
        U n=static_cast<U>(doc.size());
        ++stats[0];
        stats[2]+=n;
        if (n<size) return;
        stats[3]+=n-size+1;
        for (U i=0;i<=n-part;i+=part) {
            ++stats[4];
            for (U p=heads[bucket(doc.data()+i)];p!=0;p=nodes[p].next) {
                const auto &z=nodes[p];
                U owner=z.owner;
                if (found[owner]) continue;
                U a=offsets[owner],b=offsets[owner+1];
                if (extends(letters+a,b-a,z.index,doc.data(),n,i)) found[owner]=1;
            }
        }
    };
    Decode dec;
    bool active=false;
    U k=0;
    for (U j=0;j<total;) {
        if (k<ngaps && j==gaps[2*k]) {
            U skip=gaps[2*k+1];
            if (active || !skip || skip>total-j) return -3;
            j+=skip;
            ++k;
            continue;
        }
        U code=tokens[j++];
        if (code>=limit) {
            if (dec.left || code!=limit+(!active)) return -4;
            if (active) compare();
            active=!active;
            doc.clear();
            continue;
        }
        const B *piece=table+code*stride;
        if (!active || !piece[0] || piece[0]>=stride) return -5;
        for (U a=1;a<=piece[0];++a) {
            int ret=dec.add(piece[a]);
            if (ret<0) return -6;
            if (!ret) continue;
            ++stats[1];
            if (keep[dec.word]) {
                if (doc.size()>=(1u<<30)) return -7;
                doc.push_back(keep[dec.word]);
            }
        }
    }
    if (dec.left || active || k!=ngaps) return -8;
    return 0;
}
