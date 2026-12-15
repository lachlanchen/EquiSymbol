// Direction and line pitch from cross-sections of the same prepared ink.
// Does not consume text, expected spacing, a page identity or a page number.
const LineTexture = (() => {
  "use strict";
  const sections = 8;
  function average(src, t) {
    const out = new Float64Array(src.length);
    let acc = 0;
    for (let j = -t; j < src.length; j++) {
      if (j + t < src.length) acc += src[j + t];
      if (j > t) acc -= src[j - t - 1];
      if (j >= 0) out[j] = acc / (2 * t + 1);
    }
    return out;
  }
  function response(samples, along, across) {
    // floor(i*8/w) defines sections. Each width is known before any ink.
    const end = (i) => Math.ceil((i * along) / sections);
    const cap = Math.min(192, Math.floor(across / 10)),
      n = 2 * cap + 3;
    const c = new Float64Array(n),
      support = new Uint8Array(n);
    const t = Math.max(1, Math.floor(across / 1000));
    for (let j = 0; j < sections; j++) {
      const width = end(j + 1) - end(j);
      const p = Float64Array.from(samples[j], (v) => Math.sqrt(Math.min(0.5, v / width)));
      const d = average(p, t),
        long = average(p, t * 6);
      let den = 0;
      for (let i = 0; i < across; i++) {
        d[i] -= long[i];
        den += d[i] * d[i];
      }
      if (!(den > 1e-12)) continue;
      for (let k = 0; k < n; k++) {
        let dot = 0;
        for (let i = k; i < across; i++) dot += d[i] * d[i - k];
        const z = dot / den;
        c[k] += z / sections;
        if (z > 0.1) support[k]++;
      }
    }
    let best = { score: 0, pitch: 0, swaths: 0 };
    for (let k = 8; k <= cap; k++) {
      if (c[k] < 0.3 || c[k] < c[k + 1] || c[k] < c[k - 1] || support[k] < 5) continue;
      const opposite = c[(k + 1) >> 1];
      if (opposite > -0.05) continue;
      const echo = Math.max(c[k * 2 - 2], c[k * 2 - 1], c[k * 2], c[k * 2 + 1], c[k * 2 + 2]);
      if (echo < 0.15) continue;
      const score = c[k] - 0.33 * opposite + 0.35 * echo;
      if (0.9 * score > best.score)
        best = { pitch: k, peak: c[k], opposite, echo, swaths: support[k], score };
    }
    return best;
  }
  function measure({ w, h, mask }) {
    if (
      !Number.isSafeInteger(w) ||
      !Number.isSafeInteger(h) ||
      w <= 0 ||
      h <= 0 ||
      w * h > 5000000 ||
      mask.length !== w * h
    )
      throw Error("Expected one binary preview");
    if (Math.min(w, h) < 96) return null;
    const vectors = (n) => Array.from({ length: sections }, () => new Uint32Array(n));
    const horizontal = vectors(h),
      vertical = vectors(w);
    const irow = Uint8Array.from({ length: w }, (_, x) => Math.floor((x * sections) / w));
    for (let y = 0, i = 0; y < h; y++) {
      const v = vertical[Math.floor((y * sections) / h)];
      for (let x = 0; x < w; x++, i++)
        if (mask[i]) {
          horizontal[irow[x]][y]++;
          v[x]++;
        }
    }
    const a = response(horizontal, w, h),
      b = response(vertical, h, w);
    const win = a.score >= b.score ? a : b;
    const gap = Math.abs(a.score - b.score);
    return {
      horizontal: a,
      vertical: b,
      gap,
      accept: win.score >= 0.55 && gap >= 0.15,
      v: b.score > a.score,
      ...win,
    };
  }
  function decide(page, control, hor, ver, context) {
    const old = { pitch: control.pitch, v: control.v, strength: control.strength, tilt: control.tilt };
    const unreliable = old.strength < 0.32 || old.pitch > control.high / 10;
    const test = unreliable ? measure(page) : null;
    Object.assign(context, { old, unreliable, test, changed: false });
    if (!test || !test.accept) return control;
    context.changed = true;
    return { ...(test.v ? ver : hor), pitch: test.pitch, strength: Math.max(0.5, test.peak) };
  }
  return Object.freeze({ measure, decide });
})();
