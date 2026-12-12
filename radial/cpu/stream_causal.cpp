// Identical reduction order for full and incremental CPU inference.
// Scalar code is always available. The compiled vector specialization uses
// the same order with any batch shape on a given machine.
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <algorithm>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define SPECIALIZE __attribute__((target_clones("avx2","default")))
#else
#define SPECIALIZE
#endif

extern "C" SPECIALIZE int stream_project(int count,int rank,int width,int direction,
        const float *__restrict x,const float *__restrict table,float *__restrict dst){
    if(count<=0||count>131072||rank<=0||rank>2048||width<=0||width>4096||
       direction<0||direction>1||!x||!table||!dst) return -1;
    if(direction==0){
        for(int i=0;i<count;i++){
            std::fill_n(dst,width,0.0f);
            for(int r=0;r<rank;r++){
                const float *w=table+size_t(r)*width;
                float v=x[r];
                for(int j=0;j<width;j++) dst[j]+=v*w[j];
            }
            dst+=width; x+=rank;
        }
    }else{
        for(int i=0;i<count;i++){
            for(int r=0;r<rank;r++){
                const float *w=table+size_t(r)*width;
                float acc[8]={};
                int j=0;
                for(;j+8<=width;j+=8)
                    for(int h=0;h<8;h++) acc[h]+=x[j+h]*w[j+h];
                float s=0;
                for(int h=0;h<8;h++) s+=acc[h];
                for(;j<width;j++) s+=x[j]*w[j];
                dst[r]=s;
            }
            dst+=rank; x+=width;
        }
    }
    return 0;
}

extern "C" SPECIALIZE int stream_attn(int batch,int heads,int kv,int nq,int nk,int width,
        const float *__restrict query,const float *__restrict key,const float *__restrict value,
        float *__restrict output) {
    if(batch<=0||batch>256||heads<=0||heads>128||kv<=0||heads%kv||
       nq<=0||nk>8192||nq>nk||width<=0||width>512||width%8||
       !query||!key||!value||!output) return -1;
    const float scale=1.f/std::sqrt(float(width));
    for(int b=0;b<batch;b++){
        for(int h=0;h<heads;h++){
            const size_t offset=(size_t(b)*kv+h/(heads/kv))*nk*width;
            const float *u=key+offset, *v=value+offset;
            for(int p=0;p<nq;p++){
                float score[8192];
                const int length=nk-nq+1+p;
                float largest=-INFINITY;
                for(int t=0;t<length;t++){
                    float part[8]={};
                    const float *k=u+t*width;
                    for(int j=0;j<width;j+=8)
                        for(int i=0;i<8;i++) part[i]+=query[j+i]*k[j+i];
                    float s=0;
                    for(int i=0;i<8;i++) s+=part[i];
                    score[t]=s*scale;
                    largest=std::max(largest,score[t]);
                }
                float total=0;
                for(int t=0;t<length;t++){
                    score[t]=std::exp(score[t]-largest);
                    total+=score[t];
                }
                const float factor=1.f/total;
                std::fill_n(output,width,0.f);
                for(int t=0;t<length;t++){
                    const float *z=v+t*width;
                    const float prob=score[t]*factor;
                    for(int j=0;j<width;j++) output[j]+=z[j]*prob;
                }
                output+=width;
                query+=width;
            }
        }
    }
    return 0;
}
