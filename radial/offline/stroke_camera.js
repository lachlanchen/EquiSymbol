"use strict";
// Use the same 48 x 48 two-view protocol in a browser. The input survives
// unchanged. Neither encoder nor ranking has access to the name of a page.
const StrokeCamera = (() => {
  const F = Math.fround;
  function check(p, msg) {
    if (!p) throw new Error(msg);
  }
  function unbase(s) {
    const x = atob(s),
      a = new Uint8Array(x.length);
    for (let i = 0; i < x.length; i++) a[i] = x.charCodeAt(i);
    return a;
  }
  function quantile(x, p) {
    const y = x.slice().sort(),
      z = p * (x.length - 1),
      i = Math.floor(z);
    return y[i] + (y[Math.ceil(z)] - y[i]) * (z - i);
  }
  function plane({ width: w, height: h, rgba: a }) {
    check(
      Number.isInteger(w) &&
        Number.isInteger(h) &&
        w >= 1 &&
        h >= 1 &&
        w <= 512 &&
        h <= 512 &&
        a.length === 4 * w * h,
      "Use an isolated mark up to 512 pixels per side",
    );
    const g = new Uint8Array(w * h),
      e = new Uint8Array(2 * w + 2 * h);
    for (let i = 0, j = 0; i < w * h; i++, j += 4) {
      const l = (19595 * a[j] + 38470 * a[j + 1] + 7471 * a[j + 2] + 32768) >> 16;
      g[i] = Math.floor((l * a[j + 3] + 255 * (255 - a[j + 3]) + 127) / 255);
    }
    e.set(g.subarray(0, w));
    e.set(g.subarray((h - 1) * w), w);
    for (let i = 0; i < h; i++) {
      e[2 * w + i] = g[i * w];
      e[2 * w + h + i] = g[i * w + w - 1];
    }
    const t = quantile(e, 0.5) > 127 ? 1 : -1,
      b = F(quantile(g, t > 0 ? 0.96 : 0.04)),
      ink = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) ink[i] = t * (b - g[i]);
    const d = F(Math.max(40, quantile(ink, 0.99)));
    for (let i = 0; i < w * h; i++) ink[i] = Math.min(1, Math.max(0, ink[i] / d));
    return ink;
  }
  function bounds(x, w, h) {
    const seen = new Uint8Array(w * h),
      stack = new Int32Array(w * h);
    let left = w,
      right = -1,
      top = h,
      bottom = -1;
    for (let i = 0; i < x.length; i++) {
      if (seen[i] || x[i] <= F(0.27)) continue;
      let head = 0,
        tail = 1,
        l = w,
        r = -1,
        t = h,
        b = -1;
      stack[0] = i;
      seen[i] = 1;
      while (head < tail) {
        const j = stack[head++],
          a = j % w,
          f = (j / w) | 0;
        l = Math.min(l, a);
        r = Math.max(r, a);
        t = Math.min(t, f);
        b = Math.max(b, f);
        for (let m = Math.max(f - 1, 0); m <= Math.min(h - 1, f + 1); m++)
          for (let n = Math.max(0, a - 1); n <= Math.min(w - 1, a + 1); n++) {
            const k = m * w + n;
            if (!seen[k] && x[k] > F(0.27)) {
              seen[k] = 1;
              stack[tail++] = k;
            }
          }
      }
      let u = r - l + 1,
        v = b - t + 1;
      if (tail < Math.max(2, 0.0008 * w * h)) continue;
      if (v > 0.62 * h && u < 0.14 * w && (l + u <= 0.18 * w || l > 0.82 * w)) continue;
      if (u > 0.62 * w && v < 0.14 * h && (t + v <= 0.18 * h || t > 0.82 * h)) continue;
      left = Math.min(left, l);
      right = Math.max(right, r);
      top = Math.min(top, t);
      bottom = Math.max(bottom, b);
    }
    const u = right - left + 1,
      v = bottom - top + 1;
    return u > 0.16 * w && v > 0.16 * h ? [left, top, u, v] : [0, 0, w, h];
  }
  function even(v) {
    const q = Math.floor(v);
    return v === q + 0.5 ? q + (q & 1) : Math.round(v);
  }
  function bins(n, t, small) {
    const ratio = n / t;
    return Array.from({ length: t }, (_, i) => {
      if (small) {
        const f = (i + 0.5) * ratio - 0.5,
          k = Math.floor(f),
          frac = F(f - k);
        if (k < 0 || k >= n - 1) return [[k < 0 ? 0 : n - 1, 1]];
        return [
          [k, F(1 - frac)],
          [k + 1, frac],
        ];
      }
      const a = [],
        lo = i * ratio,
        hi = (i + 1) * ratio;
      for (let j = Math.floor(lo); j < Math.min(n, Math.ceil(hi)); j++) {
        const span = Math.min(j + 1, hi) - Math.max(j, lo);
        if (span > 1e-5) a.push([j, F(span / ratio)]);
      }
      return a;
    });
  }
  function fit(x, stride, [left, top, w, h]) {
    const m = Math.max(w, h),
      a = Math.max(1, even((40 * w) / m)),
      b = Math.max(1, even((40 * h) / m));
    const u = bins(w, a, m <= 40),
      v = bins(h, b, m <= 40);
    const offset = ((48 - a) >> 1) + 48 * ((48 - b) >> 1),
      out = new Uint8Array(2304);
    for (let i = 0; i < b; i++)
      for (let j = 0; j < a; j++) {
        let z = 0;
        for (const [y, vy] of v[i]) {
          let q = 0;
          for (const [k, vx] of u[j]) q = F(q + F(x[(y + top) * stride + left + k] * vx));
          z = F(z + F(q * vy));
        }
        out[offset + i * 48 + j] = Math.max(0, Math.min(255, even(F(z * 255))));
      }
    return out;
  }
  function process(cell) {
    const { width: w, height: h } = cell,
      x = plane(cell),
      p = new Uint8Array(4608);
    p.set(fit(x, w, [0, 0, w, h]));
    p.set(fit(x, w, bounds(x, w, h)), 2304);
    return p;
  }
  async function restore(spec) {
    const {
      instance: { exports: e },
    } = await WebAssembly.instantiate(unbase(spec.kernel));
    const weights = unbase(spec.weights);
    check(weights.length === 32016, "Wrong encoder state");
    new Uint8Array(e.memory.buffer, e.weights(), weights.length).set(weights);
    const inputs = new Uint8Array(e.memory.buffer, e.pixels(), 4608);
    function embed(p) {
      check(p instanceof Uint8Array && p.length === inputs.length, "Expected two views");
      inputs.set(p);
      const v = new Float32Array(e.memory.buffer, e.describe(), 128).slice();
      check(v.every(Number.isFinite), "Invalid direction");
      return v;
    }
    return Object.freeze({ embed, measure: (cell) => embed(process(cell)) });
  }
  function gallery(counts, vectors, cutoff) {
    check(
      counts.length >= 5 &&
        counts.every((n) => Number.isInteger(n) && n > 0) &&
        vectors instanceof Float32Array &&
        vectors.length === 128 * counts.reduce((a, b) => a + b, 0) &&
        vectors.every(Number.isFinite),
      "Invalid page vectors",
    );
    check(cutoff === null || Number.isFinite(cutoff), "Invalid threshold");
    return (v) => {
      check(v instanceof Float32Array && v.length === 128 && v.every(Number.isFinite), "Invalid vector");
      const best = [];
      let addr = 0;
      for (let i = 0; i < counts.length; i++) {
        let hi = -Infinity,
          picture = 0;
        for (let j = 0; j < counts[i]; j++) {
          let c = 0;
          for (let n = 0; n < 128; n++) c += vectors[addr++] * v[n];
          const s = F(c);
          if (s > hi) {
            hi = s;
            picture = j;
          }
        }
        let k = best.length;
        while (k > 0 && best[k - 1].s < hi) --k;
        if (k < 5) {
          best.splice(k, 0, { index: i, picture, s: hi });
          if (best.length > 5) best.pop();
        }
      }
      const margin = best[0].s - best[1].s,
        value = Math.min(best[0].s, 5 * margin);
      return { best, margin, value, accepted: margin > 0 && cutoff !== null && value > cutoff };
    };
  }
  return Object.freeze({ restore, gallery, process });
})();
if (typeof module !== "undefined") module.exports = StrokeCamera;
