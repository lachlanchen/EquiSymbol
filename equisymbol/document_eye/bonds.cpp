// Positive forward/backward recurrences, with the power at the chosen site
// deliberately left out. All 42 points are independent; Viterbi uses no tilt.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
constexpr int Q = 42;
constexpr int N = 8192;
}

// entry (i,j) = sum Pr(Y) 1{i in Y} x[j]^(|Y|-1).
extern "C" int included(int n, int q, double p, const double* transition,
                         const double* x, double* out) {
    if (q != Q || n < 1 || n > N || !(p > 0 && p < 1)) return 1;
    double prev[Q], keep[Q];
    for (int j = 0; j < Q; ++j) {
        out[j] = p;
        prev[j] = 1 - p;
        keep[j] = p * x[j];
    }
    for (int i = 1; i < n; ++i) {
        const double* a = transition + (i-1)*4;
        for (int j = 0; j < Q; ++j) {
            const double off = prev[j]*a[0] + keep[j]*a[2];
            const double on  = prev[j]*a[1] + keep[j]*a[3];
            out[i*Q+j] = on;
            prev[j] = off;
            keep[j] = x[j]*on;
        }
    }
    std::fill(prev, prev + Q, 1.0);
    std::fill(keep, keep + Q, 1.0);
    for (int i = n-2; i >= 0; --i) {
        const double* a = transition + i*4;
        for (int j = 0; j < Q; ++j) {
            const double yes = x[j]*keep[j];
            const double off = a[0]*prev[j] + a[1]*yes;
            const double on = a[2]*prev[j] + a[3]*yes;
            out[i*Q+j] *= on;
            prev[j] = off;
            keep[j] = on;
        }
    }
    return 0;
}

// End ties and predecessor ties choose exclusion (last mark first).
extern "C" int whole(int n, double p, const double* transition, uint8_t* answer) {
    if (n < 1 || n > N || !(p > 0 && p < 1)) return 1;
    uint8_t history[2*N];
    double cost[2] = {std::log1p(-p), std::log(p)};
    for (int i = 1; i < n; ++i) {
        const double* a = transition + (i-1)*4;
        double best[2];
        for (int s = 0; s < 2; ++s) {
            double one = cost[1] + std::log(a[2+s]);
            double zero = cost[0] + std::log(a[s]);
            history[i*2+s] = (one > zero);
            best[s] = std::max(one, zero);
        }
        cost[0] = best[0];
        cost[1] = best[1];
    }
    answer[n-1] = (cost[1] > cost[0]);
    for (int i = n-1; i > 0; --i) answer[i-1] = history[2*i+answer[i]];
    return 0;
}
