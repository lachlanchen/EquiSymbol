// For row i and column j, exp(f - logsumexp(row) - logsumexp(col))
// multiplies the extension's gate probability. Compare the best joint cell
// to the best direct frame. Testing the gate alone would favor the extension.
inline int maximum(F values, int n) {
    int at = 0;
    for (int i = 1; i < n; ++i)
        if (values[i] > values[at])
            at = i;
    return at;
}

inline float penalty(F row, int n, int first) {
    double z = 0;
    for (int k = 0; k < n; ++k)
        z += ex(row[k] - row[first]);
    return logpos(z);
}

inline int glyph(F direct, F grid) {
    int best = maximum(direct, 96);
    if (direct[96] <= direct[best])
        return best;
    int a = maximum(grid, 128), b = maximum(grid + 128, 64);
    float cost = penalty(grid, 128, a) + penalty(grid + 128, 64, b);
    return direct[96] - cost > direct[best] ? 96 + 64 * a + b : best;
}
