// Compiled once with AVX2 and once with AVX-VNNI. Inputs exclude -128.
static inline __m256i load32(const void *p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}
static inline int32_t sum8(__m256i x) {
    __m128i s=_mm_add_epi32(_mm256_castsi256_si128(x),_mm256_extracti128_si256(x,1));
    s=_mm_add_epi32(s,_mm_unpackhi_epi64(s,s));
    return _mm_cvtsi128_si32(_mm_add_epi32(s,_mm_shuffle_epi32(s,0x55)));
}
static inline __m256i dot(__m256i acc,__m256i x,__m256i w) {
    // |x| fits in an unsigned byte, sign(x)*w fits in a signed byte.
    __m256i a=_mm256_abs_epi8(x), b=_mm256_sign_epi8(w,x);
#ifdef USE_VNNI
    return _mm256_dpbusd_avx_epi32(acc,a,b);
#else
    // maddubs saturates only outside +/-32767. 2*127*127 = 32258.
    return _mm256_add_epi32(acc,_mm256_madd_epi16(_mm256_maddubs_epi16(a,b),
                                                  _mm256_set1_epi16(1)));
#endif
}

template<int B>
static inline void rows8(int m,int k,const int8_t *x,const float *sx,
                          const int8_t *w,const float *sw,float *y) {
    for(int row=0;row<m;row++){
        __m256i a[B],b[B];
        for(int j=0;j<B;j++) a[j]=b[j]=_mm256_setzero_si256();
        const int8_t *u=w+size_t(row)*k;
        for(int c=0;c<k;c+=64){
            __m256i p=load32(u+c), q=load32(u+c+32);
            for(int j=0;j<B;j++){
                a[j]=dot(a[j],load32(x+j*k+c),p);
                b[j]=dot(b[j],load32(x+j*k+c+32),q);
            }
        }
        for(int j=0;j<B;j++)
            y[j*m+row]=float(sum8(_mm256_add_epi32(a[j],b[j])))*(sx[j]*sw[row]);
    }
}

template<int B>
static inline void rows4(int m,int k,const int8_t *x,const float *sx,
                          const int8_t *w,const float *sw,float *y) {
    const int g=k/64;
    const __m256i low=_mm256_set1_epi8(15), bias=_mm256_set1_epi8(8);
    for(int row=0;row<m;row++){
        float z[B]={};
        const int8_t *u=w+size_t(row)*(k/2);
        const float *factor=sw+size_t(row)*g;
        for(int c=0;c<g;c++){
            __m256i bytes=load32(u+32*c);
            __m256i p=_mm256_sub_epi8(_mm256_and_si256(bytes,low),bias);
            __m256i q=_mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(bytes,4),low),bias);
            for(int j=0;j<B;j++){
                const int8_t *v=x+j*k+64*c;
                __m256i r=dot(_mm256_setzero_si256(),load32(v),p);
                int32_t d=sum8(dot(r,load32(v+32),q));
                z[j]+=float(d)*(sx[j*g+c]*factor[c]);
            }
        }
        for(int j=0;j<B;j++) y[j*m+row]=z[j];
    }
}

static void run(int bits,int n,int m,int k,const int8_t *x,const float *sx,
                const int8_t *w,const float *sw,float *y) {
    if(bits==8){
        while(n>=4){
            rows8<4>(m,k,x,sx,w,sw,y);
            n-=4; x+=4*k; sx+=4; y+=4*m;
        }
        while(n--){
            rows8<1>(m,k,x,sx,w,sw,y);
            x+=k; sx++; y+=m;
        }
    } else {
        while(n>=4){
            rows4<4>(m,k,x,sx,w,sw,y);
            n-=4; x+=4*k; sx+=4*(k/64); y+=4*m;
        }
        while(n--){
            rows4<1>(m,k,x,sx,w,sw,y);
            x+=k; sx+=k/64; y+=m;
        }
    }
}
