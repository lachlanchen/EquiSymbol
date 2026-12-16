// One implementation of the compact visual writer for WebAssembly SIMD.
// Parameters contain no strings, glyph IDs, cached activations or prompts.
// The host supplies only pixels and structural roles for a single page.
#include <stdint.h>
#include <wasm_simd128.h>

extern "C" {
float expf(float);
float logf(float);
float log2f(float);
double exp(double);
double log(double);
}

namespace {
using V = float __attribute__((ext_vector_type(4)));
using I = int __attribute__((ext_vector_type(4)));
using Byte = uint8_t;
using F = const float *;
inline V read(F p) { return (V)wasm_v128_load(p); }
inline void put(float *p, V value) { wasm_v128_store(p,(v128_t)value); }
inline V splat(float value) { return (V)wasm_f32x4_splat(value); }
inline float sum(V v) { return (v[0]+v[2])+(v[1]+v[3]); }
inline float rsqrt(float v) { return 1.f/__builtin_sqrtf(v); }
inline bool finite(float v) { return __builtin_isfinite(v); }

struct Block {
    F norm, qkv, mix, norm2, gate, finish;
    F listen = nullptr, query = nullptr, combine = nullptr;
};
struct Convolution { F kernel, scale, bias; };
#include "visual-weights.inc"

// Float32 to the nearest binary16 value, ties to even. Optical coordinates
// are in [-1,1]. The subnormal interval is a fixed grid of step 2^-24.
inline float eye_round(float x) {
    union { float f; uint32_t u; } v{x};
    if (__builtin_fabsf(x)<0x1p-14f)
        return __builtin_nearbyintf(x*0x1p24f)*0x1p-24f;
    v.u=(v.u+4095+((v.u>>13)&1))&~8191u;
    return v.f;
}

// Degree-seven exponential on [-log(2)/2,log(2)/2], with an exact power
// of two. The camera and the feed-forward gate use the same implementation.
inline V silu(V x) {
    V z=-x;
    V y=(z<-87.f)?splat(-87.f):z;
    y=(y>87.f)?splat(87.f):y;
    V k=(V)wasm_f32x4_nearest((v128_t)(y*1.4426950408889634f));
    V r=(y-k*.693359375f)+k*.00021219444005469058f;
    V h=splat(1.f/720.f)+r*(1.f/5040.f);
    h=splat(1.f/120.f)+r*h;
    h=splat(1.f/24.f)+r*h;
    h=splat(1.f/6.f)+r*h;
    h=splat(.5f)+r*h;
    I power=(__builtin_convertvector(k,I)+127)<<23;
    V e=(V)power*(splat(1.f)+r*(splat(1.f)+r*h));
    return x/(splat(1.f)+e);
}
inline float gelu(float x) {
    // Normal tail via erfc, with the argument reduced to nonnegative x.
    float a=__builtin_fabsf(x)*0.7071067811865475f;
    if(a>7.f) return x>0?x:0.f;
    float t=1.f/(1.f+.5f*a);
    float p=.17087277f;
    const float terms[]={-0.82215223f,1.48851587f,-1.13520398f,.27886807f,
                 -.18628806f,.09678418f,.37409196f,1.00002368f};
    for(float q:terms)
        p=q+t*p;
    float tail=.5f*t*expf(-a*a-1.26551223f+t*p);
    return x>=0.f?x*(1.f-tail):x*tail;
}

inline float dot(F a, F b, int n) {
    V v0={},v1={},v2={},v3={};
    int k=0;
    for(;k+16<=n;k+=16) {
        v0+=read(a+k)*read(b+k);
        v1+=read(a+k+4)*read(b+k+4);
        v2+=read(a+k+8)*read(b+k+8);
        v3+=read(a+k+12)*read(b+k+12);
    }
    for(;k<n;k+=4) v0+=read(a+k)*read(b+k);
    return sum((v0+v2)+(v1+v3));
}
inline void dense(F x, F w, int n, int m, float *out, F b=nullptr) {
    for(int i=0;i<m;++i) out[i]=dot(x,w+i*n,n)+(b?b[i]:0.f);
}
void norm(F x,int n,F w,F bias,float *out,float eps=1.e-5f) {
    V m={},v={};
    for(int k=0;k<n;k+=4) m+=read(x+k);
    V mu=splat(sum(m)/n);
    for(int k=0;k<n;k+=4) {
        V a=read(x+k)-mu;
        v+=a*a;
    }
    V r=splat(rsqrt(sum(v)/n+eps));
    for(int k=0;k<n;k+=4) {
        V z=(read(x+k)-mu)*r*read(w+k);
        put(out+k,bias?z+read(bias+k):z);
    }
}

// Camera. We visit the same 3x3 or 1x1 neighborhood at four adjacent
// output positions with sixteen output channels in registers. 'col' is
// shared by all layers, and holds the NHWC layout used by the export.
alignas(64) float col[48*48*32*9];
alignas(64) float grid[48*48*32],tmp[48*48*32],path[48*48*32],forked[48*48*32];
alignas(64) Byte tile[48*48];
alignas(64) float optical[128];

void conv(F x,int side,int in,int out,Convolution f,float *to,bool act,bool point=false) {
    const int n=side*side;
    const int stride=point?in:in*9;
    F patch=x;
    if(!point) {
        float *p=col;
        for(int i=0;i<n;i++) {
            int row=i/side, c=i%side;
            for(int v=row-1;v<=row+1;v++) for(int u=c-1;u<=c+1;u++) {
                if(v<0||v>=side||u<0||u>=side) {
                    for(int k=0;k<in;k++) p[k]=0;
                } else {
                    F from=x+(v*side+u)*in;
                    for(int k=0;k<in;k++) p[k]=from[k];
                }
                p+=in;
            }
        }
        patch=col;
    }
    for(int o=0;o<out;o+=16) for(int p=0;p<n;p+=4) {
        V accum[4][4]={};
        F w=f.kernel+o;
        for(int j=0;j<stride;++j,w+=out) {
            V a=read(w),b=read(w+4),c=read(w+8),d=read(w+12);
            #pragma clang loop unroll(full)
            for(int t=0;t<4;t++) {
                V s=splat(patch[(p+t)*stride+j]);
                accum[t][0]+=s*a; accum[t][1]+=s*b; accum[t][2]+=s*c; accum[t][3]+=s*d;
            }
        }
        for(int t=0;t<4;t++) for(int j=0;j<4;j++) {
            int k=o+4*j;
            V value=accum[t][j]*read(f.scale+k)+read(f.bias+k);
            put(to+(p+t)*out+k,act?silu(value):value);
        }
    }
}

void photograph() {
    for(int p=0;p<48*48;p++) grid[p]=(tile[p]/255.f-.15f)*3.f;
    int n=48, a=1;
    for(int t=0;t<4;t++) {
        int b=(t+1)*32;
        const auto *f=camera+4*t;
        conv(grid,n,a,b,f[0],tmp,true);
        conv(tmp,n,b,b,f[1],path,true);
        conv(path,n,b,b,f[2],tmp,false);
        conv(grid,n,a,b,f[3],forked,false,true);
        for(int y=0;y<n;y+=2) for(int x=0;x<n;x+=2) for(int j=0;j<b;j+=4) {
            V best=splat(-__builtin_inff());
            for(int v=0;v<2;v++) for(int u=0;u<2;u++) {
                int off=((y+v)*n+x+u)*b+j;
                V z=read(tmp+off)+read(forked+off);
                best=(V)wasm_f32x4_max((v128_t)best,(v128_t)z);
            }
            put(grid+((y/2)*(n/2)+x/2)*b+j,silu(best));
        }
        n/=2; a=b;
    }
    for(int j=0;j<128;j++) for(int p=0;p<9;p++) tmp[j*9+p]=grid[p*128+j];
    dense(tmp,projection.kernel,1152,128,optical);
    for(int j=0;j<128;j++) optical[j]=optical[j]*projection.scale[j]+projection.bias[j];
    float den=rsqrt(dot(optical,optical,128));
    for(float &x:optical) x=eye_round(x*den);
}

// 4 consecutive cells per encoder position, 5 heads, 32 features/head.
// Page and decoder share arithmetic, but cross-attention uses unrotated
// page keys and a separate query. Only the decoder has a growing cache.
constexpr int MAX_SOURCE=1024, MAX_STEPS=256;
constexpr int D=160, CH=40, H=384, P=64, R=256, A=32;
alignas(64) int roles[MAX_SOURCE];
alignas(64) float images[MAX_SOURCE][384];
alignas(64) float contextual[MAX_SOURCE/4][D],grouped[MAX_SOURCE/4][D];
alignas(64) float heads[MAX_SOURCE/4][3*D],keys[MAX_SOURCE][2*D];
alignas(64) float slots[MAX_SOURCE][2*P],features[MAX_SOURCE][R];
alignas(64) float cache[5][MAX_STEPS][2*D];
alignas(64) float prior[3*R];
alignas(64) float state[D],logits[5];
int extent,clock_pos;
int action=0,begin=0,finish=0,leaf=0;
int branches=0,starts=0;

template<int n>
void residual(float *x,F w,F a) {
    for(int j=0;j<D;j++) x[j]+=dot(w+j*n,a,n);
}
void ffn(float *x,const Block &b) {
    float input[D],both[H*2];
    norm(x,D,b.norm2,nullptr,input);
    dense(input,b.gate,D,H*2,both);
    for(int j=0;j<H;j+=4) put(both+j,silu(read(both+j))*read(both+j+H));
    residual<H>(x,b.finish,both);
}
void rope(float *x,int pos) {
    F c=rotations+pos*A;
    for(int i=0;i<D;i+=A) {
        for(int j=0;j<A/2;j+=4) {
            V l=read(x+i+j),r=read(x+i+j+A/2);
            V u=read(c+j),v=read(c+j+A/2);
            put(x+i+j,l*u-r*v);
            put(x+i+j+A/2,r*u+l*v);
        }
    }
}
void prepare(F x,const Block &b,int pos,float *qkv) {
    float u[D];
    norm(x,D,b.norm,nullptr,u);
    dense(u,b.qkv,D,3*D,qkv);
    rope(qkv,pos); rope(qkv+D,pos);
}
void listen(float *x,F w,F q,F kv,int n,int stride) {
    float out[D]={},a[MAX_SOURCE];
    for(int j=0;j<D;j+=A) {
        float hi=-__builtin_inff();
        for(int i=0;i<n;i++) {
            float value=dot(q+j,kv+i*stride+j,A)*0.1767766952966369f;
            a[i]=value;
            if(value>hi) hi=value;
        }
        float z=0;
        for(int i=0;i<n;i++) z+=(a[i]=expf(a[i]-hi));
        for(int i=0;i<n;i++) {
            V weight=splat(a[i]/z);
            F value=kv+i*stride+D+j;
            for(int k=0;k<A;k+=4)
                put(out+j+k,read(out+j+k)+read(value+k)*weight);
        }
    }
    residual<D>(x,w,out);
}
int encode(int count) {
    if(count<1 || count>MAX_SOURCE) return 0;
    int n=(count+3)/4,field=0;
    bool found=false;
    for(int i=0;i<n*4;i++) {
        int role=i>=count?16:roles[i];
        if(i<count&&(role<0||role>13)) return 0;
        float *dst=contextual[i/4]+(i%4)*CH;
        if(role) {
            field=role;
            F sp=page_special_weight+(role==16?3:1)*CH;
            for(int k=0;k<CH;k++) dst[k]=sp[k];
        } else {
            found=true;
            float t[384],m[2*CH];
            norm(images[i],384,page_optical_0_weight,page_optical_0_bias,t);
            dense(t,page_optical_1_weight,384,2*CH,m,page_optical_1_bias);
            for(float &x:m) x=gelu(x);
            dense(m,page_optical_3_weight,2*CH,CH,t,page_optical_3_bias);
            norm(t,CH,page_optical_4_weight,page_optical_4_bias,dst);
        }
        if(role!=16) for(int k=0;k<CH;k++)
            dst[k]+=marker_weight[role*CH+k]+format_weight[field*CH+k];
    }
    if(!found) return 0;
    __builtin_memcpy(grouped,contextual,n*D*sizeof(float));
    for(auto &block:encoder) {
        for(int i=0;i<n;i++) prepare(grouped[i],block,i,heads[i]);
        for(int i=0;i<n;i++) {
            listen(grouped[i],block.mix,heads[i],heads[0]+D,n,3*D);
            ffn(grouped[i],block);
        }
    }
    for(int i=0;i<n;i++) {
        float x[D];
        norm(grouped[i],D,page_finish_weight,page_finish_bias,x);
        for(int j=0;j<4 && 4*i+j<count;j++) {
            int p=4*i+j;
            float skip[R],*v=features[p];
            dense(x,page_separate_weight+j*D*R,D,R,v);
            dense(contextual[i]+j*CH,page_skip_weight,CH,R,skip);
            for(int k=0;k<R;k++) v[k]+=skip[k];
            norm(v,R,page_out_weight,page_out_bias,v);
            dense(v,kv_weight,R,D*2,keys[p]);
            dense(v,slots_weight,R,P*2,slots[p]);
        }
    }
    clock_pos=0;
    extent=count;
    return 1;
}
void next_state(int event,int width) {
    if(event==0) {
        float raw[3*R],z[D];
        norm(prior,3*R,report_0_weight,report_0_bias,raw,1.e-4f);
        dense(raw,report_1_weight,3*R,D,z,report_1_bias);
        for(float &x:z) x=gelu(x);
        dense(z,report_3_weight,D,D,state,report_3_bias);
        norm(state,D,report_4_weight,report_4_bias,state);
        float size=log2f((float)width)*.25f;
        for(int j=0;j<D;j++) state[j]+=size*count_weight[j];
    } else {
        __builtin_memcpy(state,event_weight+event*D,sizeof(state));
    }
    for(int i=0;i<5;i++) {
        const auto &b=decoder[i];
        float h[3*D];
        prepare(state,b,clock_pos,h);
        __builtin_memcpy(cache[i][clock_pos],h+D,2*D*sizeof(float));
        listen(state,b.mix,h,cache[i][0],clock_pos+1,2*D);
        if(b.listen) {
            norm(state,D,b.listen,nullptr,h);
            dense(h,b.query,D,D,h+D);
            listen(state,b.combine,h+D,keys[0],extent,2*D);
        }
        ffn(state,b);
    }
    clock_pos++;
    norm(state,D,norm_weight,norm_bias,state);
    dense(state,choose_weight,D,5,logits,choose_bias);
}
int maximum(F x,int n) {
    int j=0;
    for(int i=1;i<n;i++) if(x[i]>x[j]) j=i;
    return j;
}

// The group mass bounds each conditional member. Visiting classes in
// natural order allows an exact tie with the incumbent to be skipped.
int draw() {
    float stroke[R],root[403],projection[112],modulated[112],local[256];
    dense(state,stroke_0_weight,D,R,stroke);
    norm(stroke,R,stroke_1_weight,stroke_1_bias,stroke);
    dense(stroke,paint_root_weight,R,403,root,root_bias);
    int k=maximum(root,256);
    float best=root[k];
    dense(stroke,paint_project_weight,R,112,projection);
    for(int g=0;g<147;g++) {
        float high=root[256+g];
        if(high<=best) continue;
        branches++;
        for(int j=0;j<112;j+=4) {
            V x=read(projection+j)*(splat(1)+read(paint_gain+g*112+j));
            put(modulated+j,silu(x+read(paint_offset+g*112+j)));
        }
        int n=g==146?97:256;
        dense(modulated,paint_members_weight,112,n,local);
        int t=maximum(local,n);
        double z=0;
        for(int j=0;j<n;j++) z+=exp(local[j]-local[t]);
        float value=high-(float)log(z);
        if(value>best) { k=256+g*256+t; best=value; }
    }
    return k;
}

// Condition the end on the proposed start. Use the best start first
// and discard only those whose upper bound cannot beat the current pair.
void lift() {
    float first[P],start[MAX_SOURCE],lengths[65],cue[D+R],query[P*2],last[P];
    dense(state,start_weight,D,P,first);
    dense(state,length_weight,D,65,lengths,length_bias);
    __builtin_memcpy(cue,state,sizeof(state));
    for(int i=0;i<extent;i++)
        start[i]=roles[i]?-__builtin_inff():dot(first,slots[i],P)*.125f;
    double best=-__builtin_inf();
    while(starts<extent) {
        int i=maximum(start,extent);
        if(!finite(start[i])||start[i]<best) break;
        starts++;
        __builtin_memcpy(cue+D,features[i],R*sizeof(float));
        dense(cue,end_0_weight,D+R,P*2,query,end_0_bias);
        for(float &x:query) x=gelu(x);
        dense(query,end_2_weight,P*2,P,last,end_2_bias);
        int r=i;
        double z=0;
        float high=-__builtin_inff();
        for(int j=i;j<extent && !roles[j];j++) {
            int d=j-i;
            float s=dot(last,slots[j]+P,P)*.125f+lengths[d<64?d:64];
            if(s>high) {
                z*=exp((double)high-s);
                r=j; high=s;
            }
            z+=exp((double)s-high);
        }
        double score=(double)start[i]-log(z);
        if(score>best||(score==best&&i<begin)) { best=score; begin=i; finish=r; }
        start[i]=-__builtin_inff();
    }
}
} // namespace

extern "C" {
void* view(int index) {
    switch(index) {
        case 0: return params;
        case 1: return tile;
        case 2: return optical;
        case 3: return roles;
        case 4: return images;
        case 5: return prior;
        case 6: return logits;
        case 7: return features;
        case 8: return state;
        default: return nullptr;
    }
}
void eye() { photograph(); }
int page(int n) { extent=0; return encode(n); }
int step(int event,int width) {
    if(!extent||clock_pos>=MAX_STEPS||event<0||event>4||width<0||width>4096||
       (width==0)!=(event!=0)||((clock_pos==0)!=(event==1))) return -1;
    next_state(event,width);
    for(float v:logits) if(!finite(v)) return -1;
    action=maximum(logits,5);
    branches=starts=0;
    begin=finish=leaf=-1;
    if(action==0) leaf=draw();
    if(action==1) lift();
    return action;
}
int info(int k) {
    switch(k) {
        case 0: return begin;
        case 1: return finish;
        case 2: return leaf;
        case 3: return branches;
        case 4: return starts;
        default: return -1;
    }
}
}
