// Reuse the strict incremental Unicode decoder, not the newspaper windows.
#include "stream_page_index.cpp"
#include <vector>
#include <limits>

namespace {
constexpr U PIECES = 16368, ID = 16383, LOSS = 16384, COPY = 32768;
constexpr U FIN = PIECES, BEGIN = FIN+1, USER = FIN+2, ASSISTANT = FIN+3;
constexpr U SOURCE = FIN+4, PICTURE = FIN+5, SYS = FIN+7, FORM = FIN+8, READ = FIN+12;
constexpr U N = BOUNDARY + 16;
struct Location { U offset, length, episode; };
struct Item { U row, where; H n, s, t, kind; };
static_assert(sizeof(Item)==16 && sizeof(Location)==12, "packed index");

bool decode(const B *tab, U stride, const H *p, U n, std::vector<U>& buf) {
    Decode d;
    buf.clear();
    for(U i=0;i<n;++i) {
        U w=p[i]&ID;
        if(w>=PIECES){
            if(d.left) return false;
            buf.push_back(BOUNDARY+w-PIECES);
        }else{
            const auto a=tab+stride*w;
            if(!a[0] || a[0]>=stride) return false;
            for(U j=1;j<=a[0];++j){
                int r=d.add(a[j]);
                if(r<0) return false;
                if(r) buf.push_back(d.word);
            }
        }
    }
    return !d.left && buf.size()<=65535;
}
}

// stats: assistant turns, supervised turns, supervised storage positions,
// their retained storage positions, requests, final requests, original cells.
extern "C" long long dialogue_index(const B* tab,U stride,const H* tokens,U size,
                                    const Location* rows,U count,Item* out,U capacity,
                                    W* frequency,W* stats) {
    U z=0;
    std::vector<U> buf;
    for (U b=0;b<count;++b){
        U off=rows[b].offset,n=rows[b].length;
        if(n<5 || n>1025 || off>size || n>size-off) return -1;
        auto p=tokens+off;
        if(p[0]!=BEGIN || p[n-1]!=(FIN|LOSS)) return -2;
        if(!decode(tab,stride,p,n,buf)) return -3;
        stats[6]+=buf.size();
        U a=1,beg=1;
        bool user=false;
        while(a<n) {
            U k=p[a++];
            if(k!=USER && k!=SYS && k!=ASSISTANT && k!=SOURCE && k!=PICTURE) return -4;
            user|=k==USER;
            if(k==ASSISTANT) ++stats[0];
            if(a>=n || beg>=buf.size() || buf[beg]!=BOUNDARY+k-PIECES) return -5;
            auto from=a;
            U flag=k==SYS ? 0 : (k==ASSISTANT ? (p[a]&LOSS) : COPY);
            bool request=(p[a]&ID)==READ;
            U mark=0;
            while(a<n && (p[a]&ID)!=FIN){
                U v=p[a]&ID;
                if((v|flag)!=p[a]) return -6;
                if(v==READ){if(!user || flag!=LOSS || a!=from) return -7;}
                else if(v==FORM){if(!request || mark || a<=from+1) return -8; mark=a;}
                else if(v>=PIECES) return -9;
                ++a;
            }
            if(a>=n || a==from || p[a]!=(FIN|(flag&LOSS)) || (request && (!mark || a<=mark+1))) return -10;
            ++a;
            U s=beg+1;
            while(beg<buf.size() && buf[beg]!=BOUNDARY) ++beg;
            if(beg>=buf.size() || beg==s) return -11;
            ++beg;
            if(flag==LOSS){
                if(!user) return -12;
                ++stats[1]; stats[2]+=a-from;
                if(a==n || request) {
                    if(z>=capacity) return -13;
                    stats[3]+=a-from; stats[4]+=request; stats[5]+=request&&a==n;
                    out[z++]={rows[b].episode,off,H(a),H(s),H(beg-s),H(request | ((a==n)<<1))};
                    for(U j=0;j<s;++j) ++frequency[buf[j]];
                    for(U j=s;j<beg;++j) ++frequency[N+buf[j]];
                }
            }
        }
        if(!user || beg!=buf.size()) return -14;
    }
    return z;
}

extern "C" int dialogue_gather(const B* tab,U stride,const H* tokens,U size,
                               const Item* list,U count,U S,U T,U* prompt,U* answer) {
    std::vector<U> buf;
    for (U b=0;b<count;++b) {
        auto x=list[b];
        if(!x.s || !x.t || x.s>S || x.t>T || x.where>size || x.n>size-x.where) return -1;
        if(!decode(tab,stride,tokens+x.where,x.n,buf)) return -2;
        if(buf.size()!=U(x.s+x.t) || buf[x.s-1]!=BOUNDARY+3 || buf.back()!=BOUNDARY) return -3;
        std::copy_n(buf.begin(),x.s,prompt);
        std::copy_n(buf.begin()+x.s,x.t,answer);
        std::fill(prompt+x.s,prompt+S,N-1);
        std::fill(answer+x.t,answer+T,N-1);
        prompt+=S; answer+=T;
    }
    return 0;
}
