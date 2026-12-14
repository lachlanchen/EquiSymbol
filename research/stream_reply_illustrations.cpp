// Addressed pictures in the older edition. The word table is only a storage codec.
#include "stream_reply_spans.cpp"
namespace {
constexpr U TEXT=151643, OBJ=163840;
struct Edition { U start,input,answer,bank,objects; };
static_assert(sizeof(Edition)==20);
struct Shelf {
    const B* book;
    const U* offset;
    const U* alias;
    const U* direct;
    const B* picture;
    const U* original;
    U n,len,size;
    bool open(Teacher& a,const Edition& r,U* count,U& s,U& t){
        if(!r.objects || r.objects>128 || !r.answer || !r.input || r.start>n ||
           r.input>n-r.start || r.answer>n-r.start-r.input || r.bank>len || r.objects>len-r.bank)
            return false;
        auto& w=a.w;
        w.clear();
        w.push_back(BOUNDARY+1);
        w.push_back(BOUNDARY+2);
        U next=0;
        for(int part=0;part<=1;++part){
            Decode d;
            auto pointer=direct+r.start+(part?r.input:0);
            auto width=part?r.answer:r.input;
            for(U i=0;i<width;++i){
                U key=pointer[i];
                if(key>=OBJ){
                    U j=key-OBJ;
                    if(d.left || j>=r.objects || j>next || (part && j==next))return false;
                    if(j==next)++next;
                    U global=original[r.bank+j];
                    if(global>=size) return false;
                    U label=alias[global];
                    if(label>=BOUNDARY || !picture[label])return false;
                    w.push_back(label);
                    if(count)++count[part*BOUNDARY+label];
                } else {
                    if(key>=TEXT) return false;
                    U first=offset[key],last=offset[key+1];
                    if(first>=last || last>offset[TEXT])return false;
                    for(U k=first;k<last;++k){
                        int status=d.add(book[k]);
                        if(status<0 || (status && picture[d.word])) return false;
                        if(status){
                            w.push_back(d.word);
                            if(count)++count[part*BOUNDARY+d.word];
                        }
                    }
                }
            }
            if(d.left || next!=r.objects)return false;
            w.push_back(BOUNDARY);
            if(!part){
                w.push_back(BOUNDARY+3);
                s=w.size();
            }
        }
        t=w.size()-s;
        return s<65536 && t>1 && t<65536;
    }
};
}

// With audit: expand every occurrence, verify lifts, return counts and dimensions.
// With x and y: gather the exact rows needed in a training batch.
extern "C" int atlas(const B* book,const U* offset,const U* alias,const U* direct,const B* picture,
                     const U* original,U n,U len,U size,const B* frequent,const Edition* list,U count,
                     U* audit,U* totals,U S,U T,U* x,Step* y) {
    Teacher a;
    Shelf source{book,offset,alias,direct,picture,original,n,len,size};
    for(U i=0;i<count;++i){
        U s=0,t=0;
        if(!source.open(a,list[i],totals,s,t))return -1;
        U* out=audit?audit+i*(FIELDS+2):nullptr;
        if(!a.align(s,t,frequent,out))return -2;
        if(out){
            out[FIELDS]=s;out[FIELDS+1]=t;
            if(!a.verify(s,t))return -3;
        }
        for(auto action:a.steps){
            if(action.verb==DRAW && picture[action.ink])return -4;
        }
        if(x){
            if(!y || s>S || a.steps.size()>T)return -5;
            auto row=x+W(S)*i;
            std::copy_n(a.w.begin(),s,row);
            std::fill(row+s,row+S,EMPTY);
            auto target=y+W(T)*i;
            std::copy(a.steps.begin(),a.steps.end(),target);
            std::fill(target+a.steps.size(),target+T,Step{IGNORE,0,0,0});
        }
    }
    return 0;
}
