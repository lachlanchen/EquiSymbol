// Reuse the same last four frozen layers. Only low-rank coefficients and
// the scalar readout live on the optional tape. Keep the first cut in output.
alignas(16) float forkState[N * D], lowRank[N * 32];

inline void modified(Tape& s, Tape& update, F x, float* y, int m, int k, int d) {
    s.linear(x, y, m, k, d);
    update.linear(x, lowRank, m, k, 32);
    update.linear<true>(lowRank, y, m, 32, d);
}

void secondPass(Tape s, int m) {
    Tape update{320};
    copy(mainX, forkState, m * D);
    for (int i = 8; i < 12; ++i) {
        modified(s, update, mainX, qkv, m, D, 3 * D);
        attention(qkv, tmp, m, D);
        modified(s, update, tmp, aux, m, D, D);
        add(aux, mainX, m * D);
        s.norm(aux, aux, m, D, 1.e-12f);
        modified(s, update, aux, wide, m, D, 4 * D);
        act(wide, m * D * 4);
        modified(s, update, wide, mainX, m, 4 * D, D);
        add(mainX, aux, m * D);
        s.norm(mainX, mainX, m, D, 1.e-12f);
    }
    update.shortHead(mainX, output + 3, 1, D, 1);
    output[4] = update.i;
}
