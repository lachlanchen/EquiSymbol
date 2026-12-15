// Read a page after projecting each exact glyph shape once.
// Compile this file with stream_thumbnail.cpp. The original glance entry
// point remains available for a direct in-process numerical comparison.
#include "stream_glance_cpu.cpp"

extern "C" int project_marks(View raw, int count, View images, int k,
                             int elements, float *out, int size) noexcept {
    if (!raw || count != FLOATS || !images || !out || k < 1 || k > MAX ||
        elements != k * AREA || size != k * 32)
        return 0;
    Weight stream{raw};
    Params w(stream);
    if (stream.next - raw != count) return -1;
    std::unique_ptr<float[]> a(new (std::nothrow) float[k * 96]);
    if (!a) return -2;
    mul(images, w.input, a.get(), k, 256, 96);
    gelu<96>(a.get(), k, w.bias);
    mul(a.get(), w.latent, out, k, 96, 32);
    for (int i = 0; i < k; ++i) add(out + 32*i, w.lb, 32);
    norm<32>(out, out, k, w.scale, w.shift);
    return 1;
}

extern "C" int read_marks(View raw, int count, View marks, int elements, int n, int q,
                          View pos, int side, float *out, int size, int hidden) noexcept {
    if (!raw || count != FLOATS || !marks || !pos || !out ||
        n < 2 || n > MAX || q < 1 || q >= n || elements != n*32 ||
        side != n*18 || (hidden!=0 && hidden!=1) ||
        size != (n-q)*(hidden ? 64 : BAND))
        return 0;
    Weight stream{raw};
    Params w(stream);
    if (stream.next - raw != count) return -1;
    std::unique_ptr<Work> a(new (std::nothrow) Work);
    if (!a) return -2;
    mul(pos, w.early, a->temp, n, 18, 32);
    std::fill_n(a->start, 32, 0.f);
    for (int i=0; i<n; ++i) {
        float *here=a->start+(2+i+(i>=q))*32;
        for (int j=0; j<32; j+=8)
            save(here+j, read(marks+i*32+j)+read(a->temp+i*32+j));
    }
    for (int shift : {1, q+2, n+3})
        std::memcpy(a->start+32*shift, w.turn, 128);
    std::fill_n(a->start+32*(n+4), 32, 0.f);
    int live=n+3, p=n-q;
    a->layers(w,live);
    if (!hidden) {
        a->edges(w,live,pos,q,p);
        a->vote(w,out,p);
        return 1;
    }
    // The same page vectors used by the endpoint head, before its layer norm.
    int first=q+2, begin=first/4, m=(live+3)/4-begin;
    norm<128>(a->last+begin*128, a->state, m, w.cover, w.cb);
    mul(a->state,w.split,a->temp,m,128,256);
    for (int i=0; i<p; ++i)
        std::memcpy(a->b+i*96, a->start+(i+first)*32, 96*4);
    mul(a->b,w.detail,out,p,96,64);
    add(out,a->temp+(first%4)*64,p*64);
    norm<64>(out,out,p,w.align,w.ab);
    mul(pos+q*18,w.late,a->b,p,18,64);
    add(out,a->b,p*64);
    return 1;
}
