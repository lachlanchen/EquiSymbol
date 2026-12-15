// Protect against a document that repeats every *paragraph*.
// The orientation and angle are picked by the frozen detector. Consider the
// projected ink runs along that axis only, before choosing page zones.
const LineSpacing = (() => {
  "use strict";
  function median(x) {
    const a = Array.from(x).sort((p, q) => p - q);
    const n = a.length;
    return (a[n >> 1] + a[(n - 1) >> 1]) / 2;
  }
  function estimate(axis) {
    const { profile, pitch: initial, strength } = axis;
    const out = { initial, local: null, adopted: initial, rows: 0, cluster: 0, trigger: false };
    if (!(initial > 0 && strength >= 0.32)) return out;
    let top = 0;
    for (const v of profile) top = Math.max(top, v);
    if (!(top > 0)) return out;
    const dense = PocketCamera.runs(profile, top * 0.05);
    // Discard small flecks whose entire run carries less than half the
    // ink of the most prominent single scan line.
    const spans = dense.filter(([l, r]) => {
      let sum = 0;
      for (let i = l; i < r; i++) sum += profile[i];
      return r - l >= 2 && sum >= top * 0.5;
    });
    out.rows = spans.length;
    if (spans.length < 7) return out;
    const mid = spans.map(([l, r]) => (l + r) / 2);
    const gaps = mid.slice(1).map((v, i) => v - mid[i]);
    const d = median(gaps);
    const close = gaps.filter((z) => Math.abs(z - d) <= 0.15 * d);
    out.cluster = close.length;
    if (close.length < 5 || 2 * close.length < gaps.length) return out;
    const local = median(close);
    out.local = local;
    if (local < 8 || local < median(spans.map(([l, r]) => r - l)) || initial < 2.2 * local) return out;
    return { ...out, adopted: local, trigger: true };
  }
  return Object.freeze({ estimate });
})();
