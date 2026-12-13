/* Row-local Walsh transforms and byte-addressed additions in binary64.
 * Order within each butterfly and within each character sum is fixed.
 * All tensors are checked and owned on the Python side for the entire call.
 */
#include <stddef.h>
#include <stdint.h>
#include <math.h>

int eq_transform(size_t rows, size_t width, double scale, double *data) {
    if (!rows || rows > 128 || width < 1 || width > (1u<<20)
        || (width & (width-1)) || !data || !isfinite(scale))
        return -1;
    for (size_t r=0; r<rows; ++r) {
        double *row=data+r*width;
        for (size_t step=1; step<width; step*=2) {
            for (size_t j=0; j<width; j+=2*step) {
                for (size_t k=0; k<step; ++k) {
                    const double a=row[j+k];
                    const double b=row[j+step+k];
                    row[j+k]=a+b;
                    row[j+step+k]=a-b;
                }
            }
        }
        for (size_t k=0; k<width; ++k)
            row[k]*=scale;
        for (size_t k=0; k<width; ++k)
            if (!isfinite(row[k])) return -2;
    }
    return 0;
}

/* dots is [books,256,rows]. Add adjacent sample columns in parallel as
 * independent sums. Write the table back in sample-major row order. */
int eq_add(size_t rows, size_t count, size_t books,
           const double *restrict dots, const uint8_t *restrict keys,
           double *restrict raw) {
    if (!rows || rows>128 || !count || count>65536 || !books || books>64
        || !dots || !keys || !raw) return -1;
    for (size_t c=0; c<count; ++c) {
        double v[128]={0.0};
        for (size_t j=0; j<books; ++j) {
            const double *src=dots+(j*256+keys[c*books+j])*rows;
            for (size_t r=0; r<rows; ++r)
                v[r]+=src[r];
        }
        for (size_t r=0; r<rows; ++r)
            raw[r*count+c]=v[r];
    }
    return 0;
}
