// One path through a trie of visual marks, with an explicit unknown arc.
// No text representation enters the segmentation kernel.
#include <algorithm>
#include <cstdint>
#include <cmath>

namespace {
constexpr int max_cells=960, capacity=max_cells+6;
struct Node {std::int32_t mark, begin, end, id;};

inline int step(const Node* trie,const int32_t* first,int node,int mark) {
    if(node==0) return first[mark];
    int lo=trie[node].begin, hi=trie[node].end;
    if(hi-lo<10) {
        for(int k=lo;k<hi;++k) if(trie[k].mark==mark) return k;
        return 0;
    }
    int end=hi;
    while(lo<hi) {
        const int m=(lo+hi)/2;
        if(trie[m].mark<mark) lo=m+1;
        else hi=m;
    }
    return lo<end && trie[lo].mark==mark?lo:0;
}

// Codes 0,1,2,3,4 denote begin, padding, end, unknown and visual boundary.
// The real interval, including physical boundaries, remains addressable.
int segment(const Node* trie,const int32_t* first,const double* score,int gap,
            const uint16_t* x,int n,uint16_t* codes,uint16_t* owners,int cursor) {
    int pred[max_cells+2], id[max_cells+2];
    double best[max_cells+2];
    const int prefix=x[0]!=gap;
    int count=n+prefix;
    std::fill(best,best+count+1,-INFINITY);
    best[0]=0;
    for(int i=0;i<count;++i) {
        int node=0;
        for(int j=i;j<count;++j) {
            int m=(j<prefix)?gap:x[j-prefix];
            node=step(trie,first,node,m);
            if(!node) break;
            int w=trie[node].id;
            if(w>=4) {
                double v=best[i]+score[w];
                if(v>best[j+1]) {
                    best[j+1]=v;
                    pred[j+1]=i;
                    id[j+1]=w;
                }
            }
        }
        double v=best[i]+score[3];
        if(v>best[i+1]) {
            best[i+1]=v;
            id[i+1]=3;
            pred[i+1]=i;
        }
    }
    int last=cursor;
    for(int j=count;j>0;j=pred[j]) ++last;
    int k=last;
    for(int j=count;j>0;j=pred[j]) {
        codes[--k]=id[j];
        int a=std::max(pred[j]-prefix,0), b=j-prefix;
        int head=a+(a+1<b && x[a]==gap);
        for(int h=a;h<b;++h) {
            // low ten bits designate the run. Top four bits mark the
            // first non-boundary cell, last cell, gap and unknown run.
            owners[h]=k | ((h==head)<<10) | ((h+1==b)<<11)
                | ((x[h]==gap)<<12) | ((id[j]==3)<<13);
        }
    }
    return last;
}
}

// Tables are created and validated by the Python wrapper. The rows must
// cover exactly the provided flat arrays. Limit output to rows * capacity.
extern "C" bool groups(const Node* trie,const int32_t* first,const double* score,int gap,
    int rows,const uint16_t* sizes,int64_t length,const uint16_t* marks,
    uint16_t* words,uint16_t* owners,uint16_t* lengths) {
    int64_t offset=0;
    for(int i=0;i<rows;++i) {
        int q=sizes[2*i],p=sizes[2*i+1];
        if(q<=0 || p<=0 || q+p>max_cells || offset+q+p>length) return false;
        uint16_t* row=words+int64_t(i)*capacity;
        row[0]=0;
        int t=segment(trie,first,score,gap,marks+offset,q,row,owners+offset,1);
        row[t++]=2;
        row[t++]=2;
        t=segment(trie,first,score,gap,marks+offset+q,p,row,owners+offset+q,t);
        row[t++]=2;
        if(t>capacity) return false;
        lengths[i]=t;
        std::fill(row+t,row+capacity,1);
        offset+=q+p;
    }
    return offset==length;
}
