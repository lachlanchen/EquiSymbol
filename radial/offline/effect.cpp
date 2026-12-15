// Extension to the ordinary reading kernel. Layout matches the exported
// 64→128→64 prediction layers, with a separate learned role for a hole.
// Channels live BEFORE the normalization at the interval head.
namespace {
alignas(64) float aux[32+16704];
Byte covered[960];
int representation=0;
}
extern "C" int hook(int i){
    return i == 0 ? (int)aux : i == 1 ? (int)covered : -1;
}

// The caller reuses the ordinary reader's bounded scratch arrays. The
// histogram of repeated marks is disabled by the caller on *both* sides of
// a forecast. The use of separate forwards prevents cross-talk.
extern "C" int scan(int k, int n, int q, int mode) {
    if (mode != 1 && mode != 2) return 0;
    representation=mode;
    const int value=infer(k,n,q);
    representation=0;
    return value;
}
