// Transient, exact supervision from an authenticated prefix. Never link in serving.
#include "stream_visual_dialogue.cpp"
#include <array>

namespace {
enum Kind : U { DRAW=0, LIFT=1, HALT=2, FIND=3, BREAK=4, IGNORE=5 };
constexpr U EMPTY = N-1;
constexpr int HASH=4096, FIELDS=8;
struct Step { U verb, ink, first, last; };   // Inclusive endpoint. Ink names only DRAW labels.
static_assert(sizeof(Step)==16);
struct Teacher {
    std::array<int,HASH> index;
    std::vector<int> after;
    std::vector<U> w;
    std::vector<Step> steps;
    bool verify(U s,U t) const {
        U j=0;
        for(auto a:steps){
            if(a.verb==LIFT){
                if(a.first>a.last || a.last>=s) return false;
                for(U k=a.first;k<=a.last;++k){
                    if(j>=t || w[k]>=BOUNDARY || w[s+j]!=w[k]) return false;
                    ++j;
                }
            }else{
                U v=a.ink;
                if(a.verb==HALT) v=BOUNDARY;
                if(a.verb==FIND) v=BOUNDARY+12;
                if(a.verb==BREAK) v=BOUNDARY+8;
                if(j>=t || w[s+j]!=v) return false;
                ++j;
            }
        }
        return j==t && !steps.empty() && steps.back().verb==HALT;
    }
    bool align(U s,U t,const B* frequent,U* audit) {
        if(!s || !t || w.size()!=s+t || w[s-1]!=BOUNDARY+3 || w.back()!=BOUNDARY) return false;
        steps.clear();
        index.fill(-1);
        after.resize(s);
        for(int i=int(s)-1;i>=0;--i){
            if(w[i]<BOUNDARY){
                U r=w[i]&(HASH-1);
                after[i]=index[r];
                index[r]=i;
            }
        }
        U drawn=0,lifts=0,lifted=0,rare=0,rareLift=0,largest=0,events=0;
        U j=s;
        while (j<s+t){
            U v=w[j];
            if(v>=BOUNDARY){
                if(v==BOUNDARY && j==s+t-1) steps.push_back({HALT,0,0,0});
                else if(v==BOUNDARY+12 && j==s) steps.push_back({FIND,0,0,0});
                else if(v==BOUNDARY+8 && w[s]==BOUNDARY+12 && j>s+1) steps.push_back({BREAK,0,0,0});
                else return false;
                ++events; ++j; continue;
            }
            U len=0, start=0;
            for(int m=index[v&(HASH-1)];m>=0;m=after[m]){
                if(w[m]!=v) continue;
                U k=1;
                while(m+k<s && j+k<s+t && w[m+k]<BOUNDARY && w[m+k]==w[j+k]) ++k;
                if(k>len){len=k;start=m;}
                if(w[j+len]>=BOUNDARY) break;
            }
            bool whole=(j==s || w[j-1]>=BOUNDARY) && len && w[j+len]>=BOUNDARY;
            bool take=len && (whole || len>=4 || !frequent[v]);
            if(!take && len>=2) for(U k=0;k<len;++k) take|=w[j+k]>=128;
            if(take){
                for(U k=0;k<len;++k) rareLift+=!frequent[w[j+k]];
                steps.push_back({LIFT,0,start,start+len-1});
                ++lifts; lifted+=len; largest=std::max(len,largest); j+=len;
            }else{
                rare+=!frequent[v];
                steps.push_back({DRAW,v,0,0}); ++drawn; ++j;
            }
        }
        if(audit){
            U fields[]={U(steps.size()),drawn,lifts,lifted,rare,rareLift,largest,events};
            std::copy_n(fields,FIELDS,audit);
        }
        return true;
    }
};
}

// Only for fixtures and for comparison with an independent slow alignment.
extern "C" int align_one(const U* words,U s,U t,const B* frequent,Step* out,U* stats){
    Teacher a;
    a.w.assign(words,words+s+t);
    if(!a.align(s,t,frequent,stats) || !a.verify(s,t)) return -1;
    std::copy(a.steps.begin(),a.steps.end(),out);
    return int(a.steps.size());
}

extern "C" int programs(const B* tab,U stride,const H* tokens,U size,const Item* rows,U count,
                        const B* frequent, U* stats,U S,U T,U* prompt,Step* result){
    Teacher a;
    for(U i=0;i<count;++i){
        auto r=rows[i];
        if(r.where>size || r.n>size-r.where || !r.s || !r.t) return -1;
        if(!decode(tab,stride,tokens+r.where,r.n,a.w)) return -2;
        if(!a.align(r.s,r.t,frequent,stats ? stats+i*FIELDS : nullptr)) return -3;
        if(stats && !a.verify(r.s,r.t)) return -4;
        if(prompt){
            if(!result || r.s>S || a.steps.size()>T) return -5;
            U *target=prompt+W(S)*i;
            std::copy_n(a.w.begin(),r.s,target);
            std::fill(target+r.s,target+S,EMPTY);
            Step *dest=result+W(T)*i;
            std::copy(a.steps.begin(),a.steps.end(),dest);
            std::fill(dest+a.steps.size(),dest+T,Step{IGNORE,0,0,0});
        }
    }
    return 0;
}
