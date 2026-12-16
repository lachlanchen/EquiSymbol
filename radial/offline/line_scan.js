// Horizontal print to glyphs, within the writer worker. The network sees
// only a normalized band. Cuts are always taken from the original RGBA.
const LineScan = (() => {
  "use strict";
  function requireValue(cond, msg) {
    if (!cond) throw Error(msg);
  }
  const bound = (x, a, b) => Math.max(a, Math.min(b, x));
  function even(x) {
    const n = Math.floor(x);
    return x - n === 0.5 ? n + (n & 1) : Math.round(x);
  }
  function median(values) {
    values.sort((a, b) => a - b);
    const n = values.length;
    return (values[n >> 1] + values[(n - 1) >> 1]) / 2;
  }
  function darkness(page) {
    const { width: w, height: h, rgba } = page;
    requireValue(
      Number.isSafeInteger(w) &&
        Number.isSafeInteger(h) &&
        w > 0 &&
        h > 0 &&
        w <= 32768 &&
        h <= 32768 &&
        w * h <= 8000000 &&
        (rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray) &&
        rgba.length === 4 * w * h,
      "Expected one page of at most eight megapixels",
    );
    const d = new Uint8Array(w * h);
    for (let p = 0; p < d.length; p++) {
      const i = 4 * p,
        a = rgba[i + 3];
      const gray =
        (19595 * rgba[i] + 38470 * rgba[i + 1] + 7471 * rgba[i + 2] + 32768) >>>
        16;
      const u = gray * a + 255 * (255 - a) + 128;
      d[p] = (u + (u >>> 8)) >>> 8;
    }
    const edge = [];
    for (let j = 0; j < w; j++) edge.push(d[j], d[(h - 1) * w + j]);
    for (let y = 0; y < h; y++) edge.push(d[y * w], d[(y + 1) * w - 1]);
    if (median(edge) >= 127)
      for (let i = 0; i < d.length; i++) d[i] = 255 - d[i];
    return d;
  }
  function extrema(x, begin = 0, end = x.length) {
    let lo = 255,
      hi = 0;
    for (let j = begin; j < end; j++) {
      lo = Math.min(lo, x[j]);
      hi = Math.max(hi, x[j]);
    }
    return [lo, hi];
  }
  function lines(d, w, h) {
    const [lo, hi] = extrema(d);
    if (hi - lo < 8) return [];
    const threshold = lo + Math.max(5, Math.floor((hi - lo) * 0.16));
    const totals = new Int32Array(h);
    let high = 0;
    for (let y = 0; y < h; y++) {
      for (let j = y * w; j < (y + 1) * w; j++)
        if (d[j] > threshold) totals[y]++;
      high = Math.max(high, totals[y]);
    }
    const minimum = Math.max(1, Math.floor(high * 0.007));
    const spans = [];
    let begin = -1;
    for (let y = 0; y <= h; y++) {
      if (y < h && totals[y] >= minimum) {
        if (begin < 0) begin = y;
      } else if (begin >= 0) {
        spans.push([begin, y]);
        begin = -1;
      }
    }
    if (!spans.length) return [];
    const heights = spans.map(([a, b]) => b - a);
    const tallest = heights.reduce((a, b) => Math.max(a, b), 0);
    const gap = Math.max(
      1,
      Math.floor(0.19 * median(heights.filter((k) => k >= tallest * 0.35))),
    );
    const groups = [];
    for (const span of spans) {
      const last = groups.at(-1);
      if (last && span[0] - last[1] <= gap) last[1] = span[1];
      else groups.push(span);
    }
    return groups.filter(([a, b]) => b - a >= 2);
  }
  // Antialiased linear filtering. Integer coefficients and the intermediate
  // 8-bit rounding are significant for narrow glyphs under reduction.
  function plan(src, dst) {
    const factor = src / dst,
      support = Math.max(1, factor),
      inv = 1 / support;
    const rows = [];
    for (let j = 0; j < dst; j++) {
      const center = factor * (j + 0.5),
        start = Math.max(0, Math.trunc(center - support + 0.5));
      const end = Math.min(src, Math.trunc(center + support + 0.5));
      let sum = 0;
      const ws = [];
      for (let i = start; i < end; i++) {
        const f = Math.max(0, 1 - Math.abs((i - center + 0.5) * inv));
        ws.push(f);
        sum += f;
      }
      rows.push({
        start,
        weights: Int32Array.from(ws, (v) =>
          Math.floor(0.5 + 4194304 * (v / sum)),
        ),
      });
    }
    return rows;
  }
  function filter(data, axis, base, step) {
    let n = 2097152;
    const k = axis.weights;
    for (let j = 0; j < k.length; j++)
      n += k[j] * data[base + (axis.start + j) * step];
    return bound(Math.floor(n / 4194304), 0, 255);
  }
  function normalize(d, w, top, bottom) {
    const [lo, hi] = extrema(d, top * w, bottom * w);
    requireValue(hi - lo >= 8, "A row has too little contrast");
    const threshold = lo + Math.max(5, Math.floor((hi - lo) * 0.16));
    let left = w,
      right = 0;
    const dark = new Float64Array(w + 1);
    for (let y = top; y < bottom; y++)
      for (let j = 0; j < w; j++) {
        const p = d[y * w + j];
        dark[j] += p;
        if (p > threshold) {
          left = Math.min(left, j);
          right = Math.max(right, j + 1);
        }
      }
    const h = bottom - top,
      span = right - left;
    const n = Math.max(1, even((span * 26) / h)),
      width = Math.ceil((n + 24) / 8) * 8;
    requireValue(
      width <= 32768 && n * h <= 12000000,
      "Use a shorter horizontal line",
    );
    let a = 255,
      b = 0;
    for (let y = top; y < bottom; y++)
      for (let j = left; j < right; j++) {
        const p = d[y * w + j];
        a = Math.min(a, p);
        b = Math.max(b, p);
      }
    const scale = b > a ? 255 / (b - a) : 1,
      offset = b > a ? -a * scale : 0;
    const lut = Uint8Array.from({ length: 256 }, (_, v) =>
      bound(Math.trunc(v * scale + offset), 0, 255),
    );
    const tmp = new Uint8Array(h * n),
      out = new Uint8Array(32 * width),
      row = new Uint8Array(span);
    const u = plan(span, n),
      v = plan(h, 26);
    for (let y = 0; y < h; y++) {
      let r = (top + y) * w + left;
      for (let j = 0; j < span; j++) row[j] = lut[d[r + j]];
      for (let j = 0; j < n; j++) tmp[y * n + j] = filter(row, u[j], 0, 1);
    }
    for (let y = 0; y < 26; y++)
      for (let j = 0; j < n; j++)
        out[(y + 3) * width + 12 + j] = filter(tmp, v[y], j, n);
    const cost = Float64Array.from(
      dark,
      (z, j) => z + (j > 0 ? dark[j - 1] : 0),
    );
    return {
      pixels: out,
      width,
      box: [left, top, right, bottom],
      scale: n / span,
      cost,
    };
  }
  function centers(z) {
    const sigmoid = (x) => 1 / (1 + Math.exp(-bound(x, -60, 60)));
    const n = z.length / 4,
      p = Float64Array.from({ length: n }, (_, j) => sigmoid(z[4 * j]));
    const peaks = [];
    for (let j = 0; j < n; j++)
      if (
        p[j] >= 0.25 &&
        (!j || p[j] > p[j - 1]) &&
        (j + 1 === n || p[j] >= p[j + 1])
      )
        peaks.push(j);
    peaks.sort((a, b) => p[b] - p[a] || a - b);
    const selected = new Map();
    for (const i of peaks) {
      const x = (i + 0.5 + bound(z[4 * i + 1], -0.5, 0.5)) * 2;
      const advance = 16 * Math.exp(bound(z[4 * i + 2], -2, 1.4));
      let ok = true;
      for (let j = i - 21; j <= i + 21; j++) {
        const c = selected.get(j);
        if (c && Math.abs(c.x - x) < 0.3 * (c.advance + advance)) {
          ok = false;
          break;
        }
      }
      if (ok)
        selected.set(i, {
          i,
          x,
          advance,
          presence: p[i],
          space: sigmoid(z[4 * i + 3]),
        });
    }
    return Array.from(selected.values()).sort((a, b) => a.i - b.i);
  }
  function boxes(band, points) {
    const {
        box: [left, top, , bottom],
        scale,
        cost,
      } = band,
      w = cost.length - 1;
    const span = points.map((c) => {
      const x = (c.x - 12) / scale + left,
        s = c.advance / scale;
      return { x, s, a: x - s / 2, b: x + s / 2 };
    });
    for (let j = 1; j < span.length; j++) {
      const p = span[j - 1],
        q = span[j];
      requireValue(p.x < q.x, "Unordered line");
      const size = Math.min(p.s, q.s);
      const a = Math.max(0, Math.floor(p.x) + 1),
        b = Math.min(w, Math.floor(q.x));
      if (a > b || q.a - p.b >= 0.35 * size) continue;
      const u = (p.b + q.a) / 2,
        center = bound(even(u), a, b),
        r = Math.min(3, Math.max(0, Math.trunc(size * 0.13)));
      let best = Math.max(a, center - r);
      for (let k = best + 1; k <= Math.min(b, center + r); k++)
        if (
          cost[k] < cost[best] ||
          (cost[k] === cost[best] && Math.abs(k - u) < Math.abs(best - u))
        )
          best = k;
      q.a = p.b = best;
    }
    return span.map(({ a, b }) => {
      const x = bound(even(a), 0, w - 1);
      return [x, top, bound(even(b), x + 1, w), bottom];
    });
  }
  function cut(page, [x, y, r, b]) {
    const w = r - x,
      h = b - y;
    const rgba = new Uint8Array(w * h * 4);
    for (let j = 0; j < h; j++) {
      const start = ((y + j) * page.width + x) * 4;
      rgba.set(page.rgba.subarray(start, start + 4 * w), 4 * w * j);
    }
    return { width: w, height: h, rgba };
  }
  // Six interpolation attempts suffice after <=2 errors: two of four
  // disjoint pairs are untouched. An accepted code is still a prediction.
  function correct(words, checks) {
    for (let t = 0; t < 6; t++) {
      const a = new Int32Array(4);
      for (let col = 0; col < 4; col++) {
        for (let row = 0; row < 4; row++)
          a[col] +=
            words[checks[4 * t + row]] * checks[24 + 16 * t + 4 * row + col];
        a[col] %= 13;
      }
      let errors = 0;
      for (let x = 1; x <= 8; x++) {
        const d = (((a[3] * x + a[2]) * x + a[1]) * x + a[0]) % 13;
        errors += d !== words[x - 1];
      }
      const slot = ((a[3] * 13 + a[2]) * 13 + a[1]) * 13 + a[0];
      if (errors <= 2 && slot < 28534) return { slot: slot || null, errors };
    }
    return { slot: null, errors: -1 };
  }
  function decision(logits, start, checks, space) {
    let lm = 0;
    const digits = [];
    for (let j = 0; j < 8; j++) {
      const i = start + j * 13;
      let k = 0;
      for (let r = 1; r < 13; r++) if (logits[i + r] > logits[i + k]) k = r;
      let z = 0;
      for (let r = 0; r < 13; r++) z += Math.exp(logits[i + r] - logits[i + k]);
      lm -= Math.log(z);
      digits.push(k);
    }
    const d = correct(digits, checks);
    return {
      slot: space > 0.5 ? 0 : d.slot,
      errors: d.errors,
      digits,
      confidence: Math.exp(lm / 8),
    };
  }

  function glyph(atlas, slot) {
    const start = 256 * (slot === 0 ? 28533 : slot === -1 ? 28534 : slot - 1);
    const rgba = new Uint8Array(4096);
    for (let i = 0; i < 1024; i++) {
      const v = 85 * ((atlas[start + (i >> 2)] >>> (6 - 2 * (i & 3))) & 3);
      rgba[4 * i] = rgba[4 * i + 1] = rgba[4 * i + 2] = v;
      rgba[4 * i + 3] = 255;
    }
    return { width: 32, height: 32, rgba };
  }

  // A length-n output has 2n input columns. A center at i depends on
  // [2i-23,2i+23]. Keep 12 positions on the left and 11 on the right.
  // A 512-site block may keep its outer margins at true page edges.
  // See IlmTheory.LineHalo.optimal for the sharp count of independent
  // windows. A positive override retains the old symmetric test path.
  function windows(n, core = 0) {
    requireValue(
      Number.isInteger(n) && n > 0 && n <= 16384,
      "Unsupported stride-two width",
    );
    requireValue(
      Number.isInteger(core) &&
        core >= 0 &&
        (core <= 488 || (core === n && n <= 512)),
      "Incorrect tile width",
    );
    const tiles = [];
    for (let at = 0; at < n; ) {
      const a = Math.max(0, at - 12);
      const b = Math.min(n, core ? at + core + 12 : a + 512);
      const to = core ? Math.min(n, at + core) : b === n ? n : b - 11;
      requireValue(
        a <= at && at < to && to <= b && b - a <= 512,
        "Invalid retained region",
      );
      tiles.push({ a, b, at, to });
      at = to;
    }
    return tiles;
  }
  async function restore(files, atlas) {
    const { wasm, weights, checks } = files;
    requireValue(
      atlas.length === 256 * 28535 &&
        checks.length === 120 &&
        weights.length === 988880,
      "Incompatible line reader",
    );
    const { instance } = await WebAssembly.instantiate(wasm, {});
    const e = instance.exports,
      memory = e.memory.buffer;
    requireValue(memory.byteLength === 4194304, "Unexpected detector memory");
    new Uint8Array(memory, e.tensor(0), weights.length).set(weights);
    const input = new Float32Array(memory, e.tensor(1), 32 * 1024);
    const boxesView = new Float32Array(memory, e.tensor(2), 4 * 512);
    const symbolsView = new Float32Array(memory, e.tensor(3), 104 * 512);

    // The location head sees the columns [2j-23, 2j+23]. Copy complete
    // halos before inference, then suppress neighboring peaks once per line.
    function predict(band, core = 0) {
      const { width: w, pixels } = band;
      requireValue(
        w > 0 && w <= 32768 && w % 2 === 0 && pixels.length === w * 32,
        "Incorrect normalized band",
      );
      const n = w / 2,
        loc = new Float32Array(4 * n),
        symbols = new Float32Array(104 * n);
      for (const { a, b, at, to } of windows(n, core)) {
        const width = 2 * (b - a);
        for (let y = 0; y < 32; y++) {
          const row = w * y + 2 * a;
          for (let k = 0; k < width; k++)
            input[y * width + k] = pixels[row + k] / 255;
        }
        requireValue(e.locate(width) === b - a, "Invalid line width");
        loc.set(boxesView.subarray(4 * (at - a), 4 * (to - a)), 4 * at);
        symbols.set(
          symbolsView.subarray(104 * (at - a), 104 * (to - a)),
          104 * at,
        );
      }
      for (const z of [loc, symbols])
        if (!z.every(Number.isFinite)) throw Error("Nonfinite line readout");
      return { loc, symbols };
    }
    function scan(page, view = "lines", audit = false) {
      requireValue(
        ["flat", "lines", "cuts"].includes(view),
        "Choose a measured view",
      );
      const d = darkness(page),
        regions = lines(d, page.width, page.height);
      requireValue(regions.length > 0, "No horizontal ink");
      requireValue(regions.length <= 128, "Use at most 128 lines");
      const cells = [],
        hits = [],
        bands = [],
        positions = [];
      let size = 0,
        area = 0,
        used = null;
      for (let line = 0; line < regions.length; line++) {
        const [top, bottom] = regions[line],
          band = normalize(d, page.width, top, bottom);
        size += band.width;
        requireValue(size <= 32768, "Use a shorter page");
        const { loc, symbols } = predict(band);
        const points = centers(loc);
        requireValue(
          points.length + cells.length <= 1024,
          "Use at most 1,024 glyphs",
        );
        const rects = boxes(band, points);
        const meta = {
          line,
          box: band.box,
          width: band.width,
          count: points.length,
        };
        if (audit) meta.pixels = band.pixels;
        bands.push(meta);
        if (!points.length) continue;
        if (used !== null && view !== "flat") {
          cells.push(glyph(atlas, -1));
          positions.push(null);
        }
        used = line;
        for (let j = 0; j < points.length; j++) {
          const p = points[j],
            box = rects[j],
            choice = decision(symbols, 104 * p.i, checks, p.space);
          const w = box[2] - box[0],
            h = box[3] - box[1];
          area += w * h;
          requireValue(
            w <= 4096 && h <= 4096 && w * h <= 1048576 && area <= 8000000,
            "Glyph or page area limit",
          );
          const original = cut(page, box);
          const cell =
            view === "cuts" || choice.slot === null
              ? original
              : glyph(atlas, choice.slot);
          positions.push(hits.length);
          hits.push({
            ...p,
            ...choice,
            line,
            box,
            position: cells.length,
            original,
          });
          cells.push(cell);
        }
      }
      requireValue(
        cells.length > 0 && cells.length <= 1024,
        "Expected 1 to 1,024 measured cells",
      );
      return { route: "learned", view, cells, hits, bands, positions };
    }
    return Object.freeze({ predict, scan });
  }
  return Object.freeze({
    darkness,
    lines,
    normalize,
    centers,
    boxes,
    windows,
    correct,
    restore,
  });
})();
if (typeof module !== "undefined") module.exports = LineScan;
