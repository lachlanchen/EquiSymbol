// CTC receives a distinct frame address for each visible variant. A shared
// scalar divides the mass of selected cells. Competition is across glyphs.
static constexpr uint8_t forks[1024] = {FORK_BITMAP};

inline bool divided(int pos) {
    return (forks[pos / 8] >> (pos % 8)) & 1;
}

inline int glyph(F direct, F grid) {
    int best = maximum(direct, 96);
    float high = direct[best];
    if (direct[96] <= high)
        return best;
    const F y = grid + 128;
    int a = maximum(grid, 128), b = maximum(y, 64);
    const float top = direct[96] - (penalty(grid, 128, a) + penalty(y, 64, b));
    if (top <= high)
        return best;
    const int root = 64 * a + b;
    const float z = grid[192];
    const float cut = logpos(1.f + ex(-__builtin_fabsf(z)));
    const float initial = divided(root) ? top - cut : top;
    if (initial > high) {
        high = initial;
        best = 96 + root + (divided(root) && z > 0 && high > high - z ? 8192 : 0);
    }
    // No pair in a row can beat its best unsplit upper bound. Scan the
    // surviving rows in full. Keep lower frame ids on a floating tie.
    for (int i = 0; i < 128; ++i) {
        const float row = top + (grid[i] - grid[a]);
        if (row < high)
            continue;
        for (int j = 0; j < 64; ++j) {
            const int k = 64 * i + j;
            const float prior = row + (y[j] - y[b]);
            if (prior < high)
                continue;
            const bool split = divided(k);
            const float mark = split ? prior - cut : prior;
            const int id = 96 + k + (split && z > 0 && mark > mark - z ? 8192 : 0);
            if (mark > high || (mark == high && id < best)) {
                high = mark;
                best = id;
            }
        }
    }
    return best;
}
