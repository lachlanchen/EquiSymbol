// Match physical rows without character names, query labels, frequency or a word table.
const InkSet = (() => {
  "use strict";
  const W = 266,
    Q = 1 << 20;
  function require(ok, text) {
    if (!ok) throw new Error(text);
  }
  function even(x) {
    const b = Math.floor(x),
      a = x - b;
    return b + Number(a > 0.5 || (a === 0.5 && b % 2 !== 0));
  }
  function gap(A, index) {
    const n = A.length;
    if (n === 0 || A[0].length === 1) return null;
    const D = A.map((line, i) => index.map((k) => line[index[i]] - line[k]));
    const C = D.map((v) => v.slice());
    for (let k = 0; k < n; k++)
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) D[i][j] = Math.min(D[i][j], D[i][k] + D[k][j]);
    const used = new Set(index);
    let out = Infinity;
    for (let j = 0; j < n; j++) {
      let last = Infinity;
      for (let c = 0; c < A[j].length; c++)
        if (!used.has(c)) last = Math.min(last, A[j][index[j]] - A[j][c]);
      for (let i = 0; i < n; i++) {
        if (i !== j) out = Math.min(out, C[j][i] + D[i][j]);
        out = Math.min(out, last + D[i][j]);
      }
    }
    require(Number.isSafeInteger(out) && out >= 0, "Invalid alternative");
    return out;
  }
  function optimal(A, cols) {
    const n = A.length;
    require(n <= cols && Number.isInteger(cols) && cols >= 0 && cols <= 26, "Bad assignment width");
    require(A.every(
      (r) => r.length === cols && r.every((x) => Number.isSafeInteger(x) && Math.abs(x) <= 2 ** 40),
    ), "Bad score");
    const u = new Float64Array(n + 1),
      v = new Float64Array(cols + 1),
      owner = new Int32Array(cols + 1);
    for (let i = 1; i <= n; i++) {
      owner[0] = i;
      let c = 0;
      const slack = new Float64Array(cols + 1).fill(Infinity),
        prev = new Int32Array(cols + 1),
        used = new Uint8Array(cols + 1);
      while (owner[c]) {
        used[c] = 1;
        const row = owner[c],
          a = A[row - 1];
        let d = Infinity,
          to = 0;
        for (let j = 1; j <= cols; j++)
          if (!used[j]) {
            const z = -a[j - 1] - u[row] - v[j];
            if (z < slack[j]) {
              slack[j] = z;
              prev[j] = c;
            }
            if (slack[j] < d) {
              d = slack[j];
              to = j;
            }
          }
        for (let j = 0; j <= cols; j++) {
          if (used[j]) {
            u[owner[j]] += d;
            v[j] -= d;
          } else slack[j] -= d;
        }
        c = to;
      }
      while (c) {
        owner[c] = owner[prev[c]];
        c = prev[c];
      }
    }
    const index = Array(n).fill(-1);
    for (let j = 1; j <= cols; j++) if (owner[j]) index[owner[j] - 1] = j - 1;
    const total = index.reduce((s, j, i) => s + A[i][j], 0);
    const rows = Array.from(u.slice(1), (z) => -z),
      prices = Array.from(v.slice(1), (z) => -z);
    require(prices.every((x) => x >= 0) &&
      total === v[0] &&
      rows.concat(prices).reduce((a, b) => a + b, 0) === total &&
      A.every((r, i) => r.every((a, j) => a <= rows[i] + prices[j])), "Invalid price certificate");
    return { index, total, gap: gap(A, index), rows, prices };
  }
  function key(a) {
    return String.fromCharCode(...a.subarray(0, W));
  }
  function vector(raw) {
    const out = new Float64Array(258);
    let s = 0;
    for (let i = 0; i < 256; i++) s += raw[i] ** 2;
    const z = Math.sqrt(Math.max(s, 1));
    for (let i = 0; i < 256; i++) out[i] = raw[i] / z;
    out[256] = raw[258] / 255;
    out[257] = 1;
    return out;
  }
  function open(packet) {
    require(packet instanceof Uint8Array &&
      packet.length === 13476 &&
      String.fromCharCode(...packet.subarray(0, 8)) === "eqbrush\x01" &&
      packet[8] === 26 &&
      packet[9] === 0, "Invalid palette header");
    const model = Uint8Array.from(packet);
    const prototypes = Array.from({ length: 26 }, (_, j) => model.slice(10 + j * W, 10 + (j + 1) * W)),
      names = new Map(prototypes.map((x, i) => [key(x), i]));
    const codes = new Int8Array(model.buffer, 10 + W * 26, 258 * 25),
      data = new DataView(model.buffer, model.length - 100);
    const scales = Array.from({ length: 25 }, (_, j) => data.getFloat32(4 * j, true));
    require(names.size === 26 &&
      codes.every((x) => x >= -127) &&
      scales.every((x) => x > 0 && Number.isFinite(x)), "Broken palette");
    const visual = prototypes.map(vector);
    function scores(raw, mode) {
      const x = vector(raw);
      if (mode === "nearest")
        return visual.map((t) => {
          let d = 0;
          for (let j = 0; j < t.length; j++) d -= (x[j] - t[j]) ** 2;
          return d;
        });
      require(mode === "align", "Unknown key mode");
      const z = Array(26).fill(0);
      for (let j = 0; j < 25; j++) {
        let y = 0;
        for (let i = 0; i < x.length; i++) y += x[i] * (codes[i * 25 + j] * scales[j]);
        const v = y / Math.sqrt((j + 1) * (j + 2));
        for (let r = 0; r <= j; r++) z[r] += v;
        z[j + 1] -= (j + 1) * v;
      }
      return z;
    }
    const modeOf = (row) => row.indexOf(Math.max(...row));
    require(prototypes.every((p, i) => modeOf(scores(p, "align")) === i), "Broken anchor");
    function measure(c) {
      require(Number.isInteger(c.width) &&
        Number.isInteger(c.height) &&
        c.width > 0 &&
        c.height > 0 &&
        c.width * c.height <= 2e6 &&
        (c.rgba instanceof Uint8Array || c.rgba instanceof Uint8ClampedArray), "Use RGBA cells");
      const x = new Uint8Array(W);
      Address.measure(c, x);
      return x;
    }
    function classify(raw, mode = "align") {
      require(Array.isArray(raw) && raw.length > 0 && raw.length <= 4096, "Supply 1–4096 pictures");
      const seen = new Map();
      const inputs = raw.map((a) => {
        require(a instanceof Uint8Array &&
          (a.length === W || a.length === W + 2), "Supply visual measurements");
        if (!a.subarray(0, 256).some((z) => z > 0)) return null;
        const h = key(a);
        if (!seen.has(h)) seen.set(h, { raw: a });
        return h;
      });
      require(seen.size <= 26, "Too many distinct marks for one alphabet");
      const keys = Array.from(seen.keys()).sort(),
        used = new Set(),
        pending = [];
      for (const h of keys) {
        const r = seen.get(h);
        r.scores = scores(r.raw, mode);
        r.local = modeOf(r.scores);
        if (names.has(h)) {
          r.joint = names.get(h);
          used.add(r.joint);
        } else pending.push(r);
      }
      const cols = prototypes.map((_, i) => i).filter((i) => !used.has(i));
      const opt = optimal(
        pending.map((r) => cols.map((j) => even(r.scores[j] * Q))),
        cols.length,
      );
      pending.forEach((r, i) => {
        r.joint = cols[opt.index[i]];
      });
      const picks = (side) => inputs.map((h) => (h === null ? -1 : seen.get(h)[side]));
      return {
        distinct: seen.size,
        independent: picks("local"),
        joint: picks("joint"),
        scores: inputs.map((h) => (h === null ? [] : seen.get(h).scores.slice())),
        total: opt.total,
        gap: opt.gap,
      };
    }
    return Object.freeze({
      measure,
      classify,
      centers: () => prototypes.map((p) => p.slice()),
      read: (cells, mode) => classify(cells.map(measure), mode),
    });
  }
  return Object.freeze({ open, optimal });
})();
if (typeof window !== "undefined") window.InkSet = InkSet;
