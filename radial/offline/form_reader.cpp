// Anonymous fixed-footprint version of radial.form_selector.Selector.
// All visual inputs, including labels, are 8-bit ink (0 paper, 255 ink).
// No OCR engine or symbol lookup is linked to this kernel.
#include <wasm_simd128.h>

namespace {
constexpr int d=96, maxLength=320, slots=6, steps=7, capacity=maxLength+steps;
using V=float __attribute__((ext_vector_type(4)));
using I=int __attribute__((ext_vector_type(4)));
inline V read(const float *p){return (V)wasm_v128_load(p);}
inline void write(float *p,V v){wasm_v128_store(p,(v128_t)v);}
inline V splat(float x){return (V)wasm_f32x4_splat(x);}
inline float sum(V v){return (v[0]+v[2])+(v[1]+v[3]);}

// Range reduction with a degree-seven polynomial, as in the page reader.
inline V ex(V x){
    V y=(x<-87.f)?splat(-87.f):x;
    y=(y>87.f)?splat(87.f):y;
    V k=(V)wasm_f32x4_nearest((v128_t)(y*1.4426950408889634f));
    V r=(y-k*.693359375f)+k*.00021219444005469058f;
    V h=splat(1.f/720.f)+r*(1.f/5040.f);
    h=splat(1.f/120.f)+r*h;
    h=splat(1.f/24.f)+r*h;
    h=splat(1.f/6.f)+r*h;
    h=splat(.5f)+r*h;
    I power=(__builtin_convertvector(k,I)+127)<<23;
    return (x<-87.f)?splat(0.f):(V)power*(splat(1.f)+r*(splat(1.f)+r*h));
}

struct Layer {const float *w,*b;};
struct Read { Layer norm,qkv,out,post,up,down; };
struct Brush { Layer norm,window,out; };
// The builder generates offsets directly from the recorded tensors.
#include "form_weights.inc"

alignas(64) uint8_t pictures[(maxLength+slots)*1024];
alignas(64) float coordinates[maxLength*d],positionsOut[maxLength],matrix[steps*steps];
alignas(64) float body[capacity*d],title[slots*d],plan[steps*d];
alignas(64) float aa[capacity*256],bb[capacity*192],cc[capacity*288];
alignas(64) float buffer[(capacity+4)*d],attn[capacity*d],logits[capacity+4];
int active=0;

inline float dot(int n,const float *x,const float *y){
    V acc={};
    for(int j=0;j<n;j+=4)acc+=read(x+j)*read(y+j);
    return sum(acc);
}
inline void act(int n,float *x){
    for(int i=0;i<n;i+=4){
        V v=read(x+i);
        write(x+i,v/(splat(1.f)+ex(-v)));
    }
}

template<int C,int K,bool add=false>
void affine(int n,const float *x,float *y,Layer a){
    // Blocked weights (K/16,C,16) or a single row. Keep four groups
    // of four outputs in registers, without allocating a transposed input.
    for(int i=0;i<n;i++,x+=C,y+=K){
        if constexpr(K==1){
            y[0]=dot(C,x,a.w)+a.b[0];
        }else{
            for(int q=0;q<K;q+=16){
                const float *w=a.w+q*C;
                V z0=read(a.b+q),z1=read(a.b+q+4),z2=read(a.b+q+8),z3=read(a.b+q+12);
                for(int j=0;j<C;j++,w+=16){
                    V s=splat(x[j]);
                    z0+=read(w)*s; z1+=read(w+4)*s; z2+=read(w+8)*s; z3+=read(w+12)*s;
                }
                if constexpr(add){
                    z0+=read(y+q);z1+=read(y+q+4);z2+=read(y+q+8);z3+=read(y+q+12);
                }
                write(y+q,z0); write(y+q+4,z1); write(y+q+8,z2); write(y+q+12,z3);
            }
        }
    }
}

template<int C=d>
void normal(int n,const float *x,float *y,Layer a){
    for(int i=0;i<n;i++,x+=C,y+=C){
        V m={},v={};
        for(int j=0;j<C;j+=4)m+=read(x+j);
        V mu=splat(sum(m)/C);
        for(int j=0;j<C;j+=4){
            V r=read(x+j)-mu;
            v+=r*r;
        }
        V inv=splat(1.f/__builtin_sqrtf(sum(v)/C+1e-5f));
        for(int j=0;j<C;j+=4)
            write(y+j,(read(x+j)-mu)*inv*read(a.w+j)+read(a.b+j));
    }
}

void glyphs(int n,const uint8_t *p,float *out){
    for(int i=0;i<n;i++,p+=1024)
        for(int y=0;y<16;y++)for(int x=0;x<16;x++){
            const uint8_t *q=p+y*64+x*2;
            aa[i*256+y*16+x]=float(q[0]+q[1]+q[32]+q[33])*(1.f/1020.f);
        }
    affine<256,128>(n,aa,bb,visual0);
    normal<128>(n,bb,bb,visual1);
    act(n*128,bb);
    affine<128,d>(n,bb,out,visual3);
    normal(n,out,out,visual4);
}

void context(int n,float *x,Brush b){
    __builtin_memset(buffer,0,2*d*sizeof(float));
    __builtin_memset(buffer+(2+n)*d,0,2*d*sizeof(float));
    normal(n,x,buffer+2*d,b.norm);
    for(int i=0;i<n;i++)affine<5*d,d>(1,buffer+i*d,bb+i*d,b.window);
    act(n*d,bb);
    affine<d,d,true>(n,bb,x,b.out);
}

void block(int n,float *x,Read b){
    normal(n,x,aa,b.norm);
    affine<d,3*d>(n,aa,cc,b.qkv);
    constexpr int h=24;
    for(int i=0;i<n;i++)for(int offset=0;offset<d;offset+=h){
        const float *q=cc+3*d*i+offset;
        float mx=-__builtin_inff();
        for(int j=0;j<n;j++){
            float a=dot(h,q,cc+3*d*j+d+offset)*.2041241452319315f;
            logits[j]=a;
            if(a>mx)mx=a;
        }
        for(int j=n;j<n+3;j++)logits[j]=-__builtin_inff();
        V mass={};
        for(int j=0;j<n;j+=4){
            V w=ex(read(logits+j)-splat(mx));
            write(logits+j,w);
            mass+=w;
        }
        V v0={},v1={},v2={},v3={},v4={},v5={};
        for(int j=0;j<n;j++){
            const float *v=cc+3*d*j+2*d+offset;
            V weight=splat(logits[j]);
            v0+=weight*read(v); v1+=weight*read(v+4);
            v2+=weight*read(v+8); v3+=weight*read(v+12);
            v4+=weight*read(v+16);v5+=weight*read(v+20);
        }
        V inv=splat(1.f/sum(mass));
        float *dest=attn+i*d+offset;
        write(dest,v0*inv);write(dest+4,v1*inv);write(dest+8,v2*inv);
        write(dest+12,v3*inv);write(dest+16,v4*inv);write(dest+20,v5*inv);
    }
    affine<d,d,true>(n,attn,x,b.out);
    normal(n,x,aa,b.post);
    affine<d,d*2>(n,aa,bb,b.up);
    act(n*d*2,bb);
    affine<d*2,d,true>(n,bb,x,b.down);
}
} // namespace

extern "C" {
float *weights(){return params;}
float *position_table(){return coordinates;}
uint8_t *cells(){return pictures;}
uint8_t *headers(){return pictures+maxLength*1024;}
float *scores(){return positionsOut;}
float *output(){return matrix;}

int locate(int n){
    active=0;
    if(n<=0 || n>maxLength)return -1;
    float *words=body+steps*d;
    glyphs(n,pictures,words);
    for(const auto &layer:brushes)context(n,words,layer);
    for(int i=0;i<n*d;i+=4)write(words+i,read(words+i)+read(coordinates+i));
    __builtin_memcpy(body,positions,steps*d*sizeof(float));
    for(const auto &layer:layers)block(n+steps,body,layer);
    normal(n,words,aa,phead);
    affine<d,1>(n,aa,positionsOut,shead);
    int best=0;
    for(int i=1;i<n;i++)if(positionsOut[i]>positionsOut[best])best=i;
    active=n;
    return best;
}

int compose(int availability){
    if(!active || availability<0 || availability>=64)return -1;
    glyphs(slots,headers(),title);
    for(int j=0;j<d;j+=4){
        V total={};
        for(int i=0;i<slots;i++)if(availability&(1<<i))total+=read(title+i*d+j);
        write(aa+j,total);
    }
    affine<d,d>(1,aa,bb,summary);
    for(int i=0;i<steps;i++)for(int j=0;j<d;j+=4)
        write(plan+i*d+j,read(body+i*d+j)+read(bb+j)*.5f);
    block(steps,plan,composer);
    normal(steps,plan,plan,refine);
    affine<d,48>(slots,title,aa,keys);
    affine<d,48>(steps,plan,bb,look);
    affine<d,1>(steps,plan,cc,terminal);
    for(int i=0;i<steps;i++){
        float *row=matrix+i*steps;
        float mean=0.f;
        for(int j=0;j<slots;j++){
            row[j]=dot(48,bb+i*48,aa+j*48)*.14433756729740644f;
            mean+=row[j];
        }
        row[slots]=cc[i];
        mean=(mean+row[slots])/steps;
        for(int j=0;j<steps;j++)row[j]-=mean;
    }
    return 0;
}
}
