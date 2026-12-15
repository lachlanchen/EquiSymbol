// Read a full ordered visual field. The learned part sees only ink samples,
// intrinsic geometry and line indices. The owner can keep the raw crops.
const Address = (() => {
  "use strict";
  const S = 16,
    M = 268,
    K = 24,
    L = 16384,
    f = Math.fround;
  const check = (ok, msg) => {
    if (!ok) throw Error(msg);
  };
  function even(x) {
    const i = Math.floor(x),
      a = x - i;
    return i + (a > 0.5 || (a === 0.5 && i & 1) ? 1 : 0);
  }
  const grid = new Map();
  function filter(n, wide) {
    const id = 2 * n + Number(wide);
    if (grid.has(id)) return grid.get(id);
    const scale = n / S,
      idx = [];
    for (let j = 0; j < S; j++) {
      const x = scale * j,
        m = Math.floor(x);
      if (wide) {
        const y = x + scale;
        const v = [];
        for (let i = m; i < Math.ceil(y); i++) {
          const u = Math.min(y, i + 1) - Math.max(x, i);
          if (u > 0) v.push([i, f(u / scale)]);
        }
        idx.push(v);
      } else {
        let a = f(j + 1 - (m + 1) * (S / n));
        a = a <= 0 || m === n - 1 ? 0 : a - Math.floor(a);
        idx.push([m, Math.min(n - 1, m + 1), even(2048 * f(1 - a)), even(a * 2048)]);
      }
    }
    if (grid.size > 512) grid.clear();
    grid.set(id, idx);
    return idx;
  }
  function resize(pic, w, x, y, cw, ch, out) {
    const wide = cw >= S && ch >= S,
      X = filter(cw, wide),
      Y = filter(ch, wide);
    if (wide) {
      const accum = new Float32Array(S),
        integer = cw % S === 0 && ch % S === 0;
      for (let b = 0; b < S; b++) {
        accum.fill(0);
        for (const [r, v] of Y[b]) {
          const start = (y + r) * w + x;
          for (let a = 0; a < S; a++) {
            let row = 0;
            for (const [i, u] of X[a]) row = f(row + (integer ? pic[start + i] : f(u * pic[start + i])));
            accum[a] += integer ? row : f(v * row);
          }
        }
        for (let a = 0; a < S; a++)
          out[b * S + a] = integer
            ? cw === 32 && ch === 32
              ? (accum[a] + 2) >> 2
              : even(f(accum[a] * f(256 / (cw * ch))))
            : even(accum[a]);
      }
    } else {
      for (let b = 0; b < S; b++) {
        const [r, t, u, v] = Y[b],
          l = (y + r) * w + x,
          o = (y + t) * w + x;
        for (let a = 0; a < S; a++) {
          const [m, n, j, k] = X[a];
          const p = (pic[l + m] * j + pic[l + n] * k) >> 4,
            q = (pic[o + m] * j + pic[o + n] * k) >> 4;
          out[b * S + a] = (((u * p) >> 16) + ((v * q) >> 16) + 2) >> 2;
        }
      }
    }
  }
  function measure(cell, out) {
    const { width: w, height: h, rgba: p } = cell;
    check(w * h > 0 && p.length === 4 * w * h && w * h <= 32e6, "Invalid mark");
    const v = new Uint8Array(w * h);
    let high = 0,
      mass = 0;
    for (let i = 0, j = 0; i < v.length; i++, j += 4) {
      const ink = 255 - ((9798 * p[j] + 19235 * p[j + 1] + 3735 * p[j + 2] + 16384) >> 15);
      const z = Math.floor((ink * p[j + 3] + 127) / 255);
      v[i] = z;
      mass += z;
      if (z > high) high = z;
    }
    out.fill(0);
    if (high < 16) return;
    let x = w,
      y = h,
      r = 0,
      d = 0,
      threshold = Math.max(16, high >> 2);
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++)
        if (v[j * w + i] >= threshold) {
          x = Math.min(x, i);
          y = Math.min(y, j);
          r = Math.max(r, i + 1);
          d = Math.max(d, j + 1);
        }
    const cw = r - x,
      ch = d - y;
    resize(v, w, x, y, cw, ch, out);
    let area = 0;
    for (let i = 0; i < 256; i++) area += out[i] = Math.floor((out[i] * 255 + (high >> 1)) / high);
    out.set(
      [
        high,
        (255 * w) / (w + h),
        (255 * cw) / (cw + ch),
        (255 * x) / w,
        (255 * y) / h,
        (255 * r) / w,
        (255 * d) / h,
        mass / (w * h),
        area / 256,
        (255 * cw * ch) / (w * h),
      ].map(even),
      256,
    );
  }
  function samples(cells, key = false) {
    const n = cells.length;
    check(n >= 1 && n <= (key ? K : L), key ? "Use 1 to 24 glyphs" : "Use 1 to 16,384 glyphs");
    const raw = new Uint8Array(M * n),
      lines = new Int32Array(n);
    let start = 0;
    for (let i = 0; i < n; i++) {
      const y = key ? 0 : (cells[i].line ?? 0);
      check(Number.isInteger(y) && y >= 0 && y < 2147483648 && (!i || lines[i - 1] <= y), "Out of order");
      measure(cells[i], raw.subarray(M * i, M * (i + 1)));
      lines[i] = y;
      if (i && lines[i - 1] !== y) start = i;
      raw[(i + 1) * M - 2] = Math.min(255, 16 * (i - start));
    }
    for (let i = n - 1, stop = n - 1; i >= 0; i--) {
      if (i < n - 1 && lines[i + 1] !== lines[i]) stop = i;
      raw[(i + 1) * M - 1] = Math.min(255, 16 * (stop - i));
    }
    return { raw, lines };
  }
  function reader(binary, weights) {
    const w = new WebAssembly.Instance(new WebAssembly.Module(binary), {
        env: { expf: Math.exp, logf: Math.log },
      }).exports,
      mem = w.memory.buffer;
    check(weights.length === 522120, "Unexpected parameter count");
    const bytes = (i, n) => new Uint8Array(mem, w.address(i), n);
    const ints = (i, n) => new Int32Array(mem, w.address(i), n);
    const reals = (i, n) => new Float32Array(mem, w.address(i), n);
    bytes(0, weights.length).set(weights);
    let size = 0;
    function install({ raw, lines }) {
      size = 0;
      check(
        lines instanceof Int32Array &&
          lines.length > 0 &&
          lines.length <= L &&
          raw instanceof Uint8Array &&
          raw.length === M * lines.length,
        "Bad observation",
      );
      bytes(1, raw.length).set(raw);
      ints(2, lines.length).set(lines);
      check(w.prepare(lines.length) === lines.length, "Bad layout");
      size = lines.length;
      return size;
    }
    function predict(raw, audit = false) {
      const n = raw.length / M;
      check(
        size && raw instanceof Uint8Array && n > 0 && n <= K && Number.isInteger(n),
        "Missing page or key",
      );
      bytes(3, raw.length).set(raw);
      check(w.ask(n) === size, "Failed forward");
      return [0, 1].map((i) => {
        const code = ints(4, 2)[i],
          p = reals(5, 2)[i],
          absent = reals(6, 2)[i];
        check(
          (code === -2 || (code >= 0 && code < size * 32)) &&
            Number.isFinite(p) &&
            p > 0 &&
            p <= 1 &&
            absent >= 0 &&
            absent <= 1,
          "Invalid decision",
        );
        return { code, p, absent, ...(audit ? { logits: reals(7 + i, size * 32 + 1).slice() } : {}) };
      });
    }
    return Object.freeze({ install, predict });
  }
  return Object.freeze({ samples, reader, measure });
})();
