// Sum CTC path pairs in one canonical schedule. No transcript enumeration.
// The right tape is the short one, so the two live rows fit in cache.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace {
constexpr int limit=64;
struct Cell {
    double keep[limit], rest[limit], next[limit];
};

// Each side of a matched event is either repeating (r) or blank (b).
struct Tails {
    double rr[limit],br[limit],rb[limit],bb[limit];
};

double collide(int m,int n,int k,const double *x,const double *y,Cell *a,Cell *b) {
    double none=1.;
    for(int j=0;j<=n;j++){
        if(j) none*=y[(j-1)*k];
        for(int c=1;c<k;++c){
            a[j].next[c]=none;
            a[j].keep[c]=a[j].rest[c]=0;
        }
    }
    double blanks=1.,answer=0;
    for(int i=1;i<=m;++i,x+=k){
        Tails f{};
        blanks*=x[0];
        double empty=blanks;
        for(int c=1;c<k;++c) b[0].next[c]=empty;
        for(int j=1;j<=n;++j) {
            const double *p=y+(j-1)*k;
            const Cell& up=a[j];
            const Cell& diag=a[j-1];
            Cell& out=b[j];
            double common=0.;
            double exclude[limit];
            empty*=p[0];
            for(int c=1;c<k;++c) {
                // A diagonal emits c twice. Silent moves on x happen first.
                out.keep[c]=x[c]*(p[c]*diag.next[c]+up.keep[c]);
                out.rest[c]=x[0]*(up.keep[c]+up.rest[c]);
                // Silent moves on y follow. These assignments read the old tails.
                f.bb[c]=p[0]*(f.br[c]+f.bb[c]);
                f.rb[c]=p[0]*(f.rr[c]+f.rb[c]);
                f.rr[c]=out.keep[c]+p[c]*f.rr[c];
                f.br[c]=out.rest[c]+p[c]*f.br[c];
                common+=f.bb[c];
                exclude[c]=f.rr[c]+f.br[c]+f.rb[c];
            }
            // To emit c again both tapes must first return to blank.
            // Exclusive sums avoid subtracting an almost certain repeat.
            double left=common,right=0.;
            for(int c=1;c<k;++c) {
                out.next[c]=empty+left;
                left+=exclude[c];
            }
            for(int c=k-1;c>=1;--c) {
                out.next[c]+=right;
                right+=exclude[c];
            }
            answer=left;  // nonempty strings only
        }
        std::swap(a,b);
    }
    return answer;
}
}

// zero stride broadcasts a single law along the batch dimension
extern "C" int ctc_collision(int rows,int m,int n,int k,const double* x,
        const double* y,int sx,int sy,double* out) noexcept {
    if (!x||!y||!out||rows<1||rows>(1<<18)||m<1||m>256||n<1||n>256||
        k<2||k>limit||(sx!=0&&sx!=m*k)||(sy!=0&&sy!=n*k)) return 1;
    std::unique_ptr<Cell[]> scratch(new(std::nothrow) Cell[2*(n+1)]);
    if(!scratch) return 2;
    for(int i=0;i<rows;++i) {
        double v=collide(m,n,k,x,y,scratch.get(),scratch.get()+n+1);
        if(!std::isfinite(v)||v<0||v>1+1e-8) return 3;
        out[i]=v;
        x+=sx; y+=sy;
    }
    return 0;
}
