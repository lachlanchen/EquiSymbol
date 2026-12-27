// CPU kernels of the illustrated visual reader. No library runtime or language input.
// Coordinates are channels last. The exporter writes weights in H,W,input,output order.
#include <wasm_simd128.h>

extern double exp(double x);
extern double sqrt(double x);

static float silu(float x) { return (float)(x / (1.0 + exp(-x))); }

// Batch statistics are constant at inference and folded into weights and biases.
// The separate addend is the skip connection, before the final nonlinearity.
static void layer(const float *src, float *out, const float *filter, const float *bias,
                  const float *residual, int h, int w, int in, int channels, int kh, int kw,
                  int sy, int sx, int py, int px, int dilation, int block) {
    int oh=1+(h+2*py-kh)/sy, ow=1+(w+2*px-1-(kw-1)*dilation)/sx;
    for (int r=0;r<oh;++r) for(int c=0;c<ow;++c){
        int offset=(r*ow+c)*channels;
        for(int k=0;k<channels;k+=block){
            v128_t v[6];
            for(int j=0;j<block;j+=4) v[j/4]=wasm_v128_load(bias+k+j);
            for (int y=0;y<kh;y++){
                int row=r*sy+y-py;
                if((unsigned)row >= (unsigned)h) continue;
                for (int x=0;x<kw;x++){
                    int col=c*sx+x*dilation-px;
                    if((unsigned)col >= (unsigned)w)continue;
                    const float *a=src+(row*w+col)*in;
                    const float *f=filter+((y*kw+x)*in)*channels+k;
                    for(int i=0;i<in;i++,f+=channels){
                        v128_t val=wasm_f32x4_splat(a[i]);
                        for(int j=0;j<block;j+=4)
                            v[j/4]=wasm_f32x4_add(v[j/4],wasm_f32x4_mul(val,wasm_v128_load(f+j)));
                    }
                }
            }
            for(int j=0;j<block;j+=4){
                if (residual) v[j/4]=wasm_f32x4_add(v[j/4],wasm_v128_load(residual+offset+k+j));
                wasm_v128_store(out+offset+k+j,v[j/4]);
            }
        }
        for(int j=0;j<channels;++j)out[offset+j]=silu(out[offset+j]);
    }
}

void convolution(const float *src, float *out, const float *filter, const float *bias,
                 const float *residual,int h,int w,int in,int channels,int kh,int kw,
                 int sy,int sx,int py,int px,int dilation) {
   if (channels==20) layer(src,out,filter,bias,residual,h,w,in,channels,kh,kw,sy,sx,py,px,dilation,20);
   else if (channels%24==0) layer(src,out,filter,bias,residual,h,w,in,channels,kh,kw,sy,sx,py,px,dilation,24);
   else if(channels%16==0) layer(src,out,filter,bias,residual,h,w,in,channels,kh,kw,sy,sx,py,px,dilation,16);
   else __builtin_trap();
}

// Search the 15 by 15 displacement grid for each nominated full-size template.
// The centered scores use integer sums and products and a double precision ratio.
void locate(const unsigned char *view, const unsigned char *templates, const int *items,
            int n, double *answer) {
    const int area=28*36;
    int sum[225],square[225];
    for(int v=0;v<225;v++){
        int s=0,r=0;
        for(int y=0;y<36;y++)
            for(int x=0;x<28;x++){
                int z=view[(y+v/15)*42+x+v%15];
                s+=z;r+=z*z;
            }
        sum[v]=s;square[v]=r;
    }
    for(int k=0;k<n;k++){
        const unsigned char *t=templates+items[k]*area;
        int p=0,q=0;
        for(int j=0;j<area;j++){int a=t[j];p+=a;q+=a*a;}
        double var=q-(double)p*p/area, best=-2;
        int selected=0;
        for(int v=0;v<225;v++){
            int z=0;
            for(int y=0;y<36;y++){
                const unsigned char *line=view+(v/15+y)*42+v%15;
                for(int j=0;j<28;j++) z+=line[j]*t[y*28+j];
            }
            double energy=var*(square[v]-(double)sum[v]*sum[v]/area);
            double score=energy>0?(z-(double)p*sum[v]/area)/sqrt(energy):0;
            if (score>best){selected=v;best=score;}
        }
        answer[k*2]=best;
        answer[k*2+1]=selected;
    }
}

// Return the top five shapes independently for each translated patch.
void propose(const float *alphabet, int n, const float *patches, int *items) {
    for(int p=0;p<25;p++){
        int *shortlist=items+5*p;
        float scores[5]={-2,-2,-2,-2,-2};
        for(int i=0;i<n;i++){
            const float *t=alphabet+i*120;
            const float *a=patches+p*120;
            v128_t acc=wasm_f32x4_splat(0);
            for(int j=0;j<120;j+=4)
                acc=wasm_f32x4_add(acc,wasm_f32x4_mul(wasm_v128_load(a+j),wasm_v128_load(t+j)));
            float val=wasm_f32x4_extract_lane(acc,0)+wasm_f32x4_extract_lane(acc,1)+
                      wasm_f32x4_extract_lane(acc,2)+wasm_f32x4_extract_lane(acc,3);
            if(val<=scores[4]) continue;
            int j=4;
            while(j>0 && val>scores[j-1]){
                scores[j]=scores[j-1];
                shortlist[j]=shortlist[j-1];
                --j;
            }
            scores[j]=val;
            shortlist[j]=i;
        }
    }
}
