// One stream per instance. No embedded vocabulary or rendering shortcuts.
// The host can advance only by supplying the address read from the last mark.
#include <stdint.h>
#include <wasm_simd128.h>
#define API(symbol) extern "C" __attribute__((export_name(#symbol)))

extern "C" void *memcpy(void *a, const void *b, __SIZE_TYPE__ n) { return __builtin_memcpy(a, b, n); }
extern "C" void *memset(void *a, int x, __SIZE_TYPE__ n) { return __builtin_memset(a, x, n); }

namespace {
constexpr int D=512, F=2048, S=96, T=128, G=8288, M=31996, H=64, A=6;
constexpr int CAP=72<<20, B=128;
static_assert(127*8191*F<2147483647);
using V=float __attribute__((ext_vector_type(4),aligned(4)));
alignas(16) uint8_t memory[CAP];
alignas(16) int inputs[S];
alignas(16) float image[S*D], view[S*D], project[S*3*D], expand[S*F], residual[S*D];
alignas(16) float history[A][T*2*D], passage[A][S*2*D], query[D], glyph[D], scores[G];
alignas(16) int16_t values[F];
int ready=0, source_length=0, index=0;

inline float expneg(float x) {
    if(x < -86.f)return 0;
    int j=(int)__builtin_nearbyintf(x*1.442695041f);
    float u=x-j*.693145751953125f-j*1.42860676533e-6f;
    union {int32_t i;float f;} m={(j+127)<<23};
    return m.f*(1+u*(1+u*(.5f+u*(1.f/6+u*(1.f/24+u*(1.f/120+u/720))))));
}
inline float silu(float x) {
    float z=expneg(-__builtin_fabsf(x));
    return x>=0 ? x/(1+z) : x*z/(1+z);
}
inline int total(v128_t x){
    return wasm_i32x4_extract_lane(x,0)+wasm_i32x4_extract_lane(x,1)
       +wasm_i32x4_extract_lane(x,2)+wasm_i32x4_extract_lane(x,3);
}
inline int product(const int8_t* w, const int16_t* x) {
    v128_t p=wasm_i32x4_splat(0), q=p;
    #pragma clang loop unroll(full)
    for(int i=0;i<B;i+=16) {
        p=wasm_i32x4_add(p,wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(w+i),wasm_v128_load(x+i)));
        q=wasm_i32x4_add(q,wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(w+i+8),wasm_v128_load(x+i+8)));
    }
    return total(wasm_i32x4_add(p,q));
}
inline float coordinates(const float* v,int n){
    v128_t m=wasm_f32x4_splat(0);
    for(int i=0;i<n;i+=4)m=wasm_f32x4_max(m,wasm_f32x4_abs(wasm_v128_load(v+i)));
    float peak=0;
    float lanes[4];wasm_v128_store(lanes,m);
    for(int k=0;k<4;k++)if(lanes[k]>peak)peak=lanes[k];
    const float scale=peak>0?peak*(1.f/8191):1;
    const auto u=wasm_f32x4_splat(scale);
    auto code=[=](const float* p){
        return wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_div(wasm_v128_load(p),u)));
    };
    for(int i=0;i<n;i+=8)
        wasm_v128_store(values+i,wasm_i16x8_narrow_i32x4(code(v+i),code(v+i+4)));
    return scale;
}

struct Tape {
    int bytes=0;
    const uint8_t* fetch(int size){
        int start=bytes;bytes+=size;
        return memory+start;
    }
    const float* vector(int n){return (const float*)fetch(n*4);}
};
struct Matrix {
    const int8_t *integer;
    const float *factor,*bias;
    int height,width;
    void init(Tape& t,int rows,int cols,bool add=true){
        height=rows;width=cols;
        integer=(const int8_t*)t.fetch(rows*cols);
        factor=t.vector(rows*cols/B);
        bias=add?t.vector(rows):nullptr;
    }
    void embed(float* out,int row,const float* p) const {
        for(int k=0;k<D;++k)
            out[k]=(integer[row*D+k]*factor[(row*D+k)/B])*22.627416998f+p[k];
    }
    void apply(const float* v,float* out,int n) const {
        for(int i=0;i<n;i++,v+=width,out+=height){
            float mult=coordinates(v,width);
            const int8_t* w=integer; const float* z=factor;
            for(int j=0;j<height;++j){
                float f=0;
                for(int k=0;k<width;k+=B,w+=B,z++) f+=float(product(w,values+k))*(*z);
                out[j]=f*mult+(bias?bias[j]:0.f);
            }
        }
    }
};
struct Norm {
    const float* gamma;
    const float* beta;
    void init(Tape& t){gamma=t.vector(D);beta=t.vector(D);}
    void add(float* x,const float* change,int n)const{
        for(int i=0;i<n;i++,x+=D,change+=D){
            double mean=0,sse=0;
            for(int j=0;j<D;j++){x[j]+=change[j];mean+=x[j];}
            mean/=D;
            for(int j=0;j<D;j++){double u=x[j]-mean;sse+=u*u;}
            double scale=1/__builtin_sqrt(sse/D+1e-5);
            for(int j=0;j<D;j++)x[j]=gamma[j]*float((x[j]-mean)*scale)+beta[j];
        }
    }
};

inline float affinity(const float *q,const float *k){
    V h={0,0,0,0};
    for(int j=0;j<H;j+=4)h+=(*(const V*)(q+j)) * (*(const V*)(k+j));
    return ((h[0]+h[1])+(h[2]+h[3]))*(1.f/8);
}
void attend(const float* q,const float* kv,int stride,int length,float* out){
    float logits[T];
    for(int h=0;h<D;h+=H) {
        float mx=-__builtin_inff();
        for(int i=0;i<length;i++){
            float v=affinity(q+h,kv+stride*i+h);
            logits[i]=v;if(v>mx)mx=v;
        }
        float den=0;
        for(int i=0;i<length;i++){logits[i]=expneg(logits[i]-mx);den+=logits[i];}
        V sum[H/4]={};
        for(int i=0;i<length;i++){
            const V* src=(const V*)(kv+stride*i+D+h);
            float p=logits[i]/den;
            for(int j=0;j<H/4;j++)sum[j]+=src[j]*p;
        }
        for(int j=0;j<H/4;j++)*(V*)(out+h+4*j)=sum[j];
    }
}

struct Layer {
    Matrix qkv,combine,to_query,to_kv,cross,stretch,reduce;
    Norm after,middle,final;
    void init(Tape& t,bool is_dec){
        qkv.init(t,3*D,D);combine.init(t,D,D);after.init(t);
        if(is_dec){
            to_query.init(t,D,D);to_kv.init(t,2*D,D);
            cross.init(t,D,D);middle.init(t);
        }
        stretch.init(t,F,D);reduce.init(t,D,F);final.init(t);
    }
    void feed(float* x,int n)const{
        stretch.apply(x,expand,n);
        for(int i=0;i<n*F;i++)expand[i]=silu(expand[i]);
        reduce.apply(expand,residual,n);
        final.add(x,residual,n);
    }
    void encode(int n)const{
        qkv.apply(image,project,n);
        for(int j=0;j<n;j++)
            attend(project+3*D*j,project+D,3*D,n,view+j*D);
        combine.apply(view,residual,n);
        after.add(image,residual,n);
        feed(image,n);
    }
    void decode(int k,int n,int t)const{
        qkv.apply(glyph,project,1);
        __builtin_memcpy(history[k]+t*2*D,project+D,2*D*sizeof(float));
        attend(project,history[k],2*D,t+1,view);
        combine.apply(view,residual,1);
        after.add(glyph,residual,1);
        to_query.apply(glyph,query,1);
        attend(query,passage[k],2*D,n,view);
        cross.apply(view,residual,1);
        middle.add(glyph,residual,1);
        feed(glyph,1);
    }
};
Matrix source,target;
const float* position;
const float* written;
const float* adjustment;
Layer encoder[A],decoder[A];

int mount(){
    Tape t;
    source.init(t,M,D,false);position=t.vector(S*D);
    for(int k=0;k<A;k++)encoder[k].init(t,false);
    target.init(t,G,D,false);written=t.vector(T*D);
    for(int k=0;k<A;k++)decoder[k].init(t,true);
    adjustment=t.vector(G);
    return t.bytes;
}
} // namespace

API(address) uintptr_t address(int id){
    switch(id){
        case 0:return (uintptr_t)memory;
        case 1:return (uintptr_t)inputs;
        case 2:return (uintptr_t)scores;
        case 3:return (uintptr_t)image;
        case 4:return (uintptr_t)glyph;
        case 5:return (uintptr_t)values;
        default:return 0;
    }
}
API(size) int size(){return mount();}

API(bind) int bind(int n){
    ready=0;source_length=0;index=0;
    if(n!=mount()||n>CAP)return 0;
    ready=1;return 1;
}
API(read) int read(int n){
    index=0;source_length=0;
    if(!ready||n<2||n>S||inputs[0]!=1||inputs[n-1]!=2)return 0;
    for(int i=0;i<n;i++){
        if(inputs[i]<=0||inputs[i]>=M||(i>0&&i<n-1&&inputs[i]<3))return 0;
        source.embed(image+i*D,inputs[i],position+i*D);
    }
    for(int k=0;k<A;k++)encoder[k].encode(n);
    for(int k=0;k<A;k++)decoder[k].to_kv.apply(image,passage[k],n);
    source_length=n;
    return n;
}
API(commit) int commit(int previous){
    if(!source_length||index>=T||(!index&&previous!=0)||(index&&(previous<2||previous>=G)))return -1;
    target.embed(glyph,previous,written+index*D);
    for(int k=0;k<A;k++)decoder[k].decode(k,source_length,index);
    target.apply(glyph,scores,1);
    int best=1;
    scores[0]=-__builtin_inff();
    for(int i=1;i<G;i++){
        scores[i]+=adjustment[i];
        if(!__builtin_isfinite(scores[i]))return -1;
        if(scores[i]>scores[best])best=i;
    }
    ++index;
    return best;
}
#ifdef TEST_DOT
API(dot) int dot(){return product((int8_t*)memory,values);}
API(quantize) float quantize(){return coordinates(image,F);}
#endif
