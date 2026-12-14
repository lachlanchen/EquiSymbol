// Offline page adapter for high-contrast single-column print. It reads no
// script inventory. The trained span model always sees the rectangles, in order.
const PocketCamera = (() => {
  "use strict";
  const { rgba, crop, paint, read, tagged, pixels } = PocketFrame;
  function check(test, msg) {
    if (!test) throw new Error(msg);
  }
  async function from(file) {
    check(file.size > 0 && file.size <= 24 * 1024 * 1024, "Use a still image up to 24 MB");
    const exact = await pixels(file);
    if (exact) return exact;
    const arr = new Uint8Array(await file.slice(0, 12).arrayBuffer());
    const jpg = arr[0] === 255 && arr[1] === 216;
    const webp = String.fromCharCode(...arr.slice(8, 12)) === "WEBP";
    check(jpg || webp || (arr[0] === 137 && arr[1] === 80), "Use a PNG, JPEG or WebP image");
    const bm = await createImageBitmap(file);
    try {
      const src = rgba(bm.width, bm.height);
      const canvas = document.createElement("canvas");
      canvas.width = bm.width;
      canvas.height = bm.height;
      const g = canvas.getContext("2d", { willReadFrequently: true });
      g.drawImage(bm, 0, 0);
      src.rgba.set(g.getImageData(0, 0, bm.width, bm.height).data);
      return src;
    } finally {
      bm.close();
    }
  }
  function runs(hits, min = 1) {
    const out = [];
    let start = -1;
    for (let i = 0; i <= hits.length; i++) {
      if (i < hits.length && hits[i] >= min) {
        if (start < 0) start = i;
      } else if (start >= 0) {
        out.push([start, i]);
        start = -1;
      }
    }
    return out;
  }
  function quantile(v, q = 0.5) {
    if (v.length === 0) return 0;
    const t = v.slice().sort((a, b) => a - b);
    return t[Math.floor((t.length - 1) * q)];
  }
  function binary(src) {
    const { width: w, height: h, rgba: a } = src;
    const bins = new Uint32Array(256),
      sides = new Uint32Array(256),
      raw = new Uint8Array(w * h);
    let total = 0;
    for (let i = 0; i < raw.length; i++) {
      const j = 4 * i;
      const luma = (77 * a[j] + 150 * a[j + 1] + 29 * a[j + 2] + 128) >> 8;
      const value = 255 - Math.round(((255 - luma) * a[j + 3]) / 255);
      raw[i] = value;
      total += value;
      bins[value]++;
      if (i < w || i >= (h - 1) * w || i % w === 0 || i % w === w - 1) sides[value]++;
    }
    let best = -1,
      t = 0,
      n = 0,
      sum = 0;
    for (let j = 0; j < 255; j++) {
      n += bins[j];
      sum += j * bins[j];
      if (n === 0 || n === raw.length) continue;
      const v = (raw.length * sum - total * n) ** 2 / (n * (raw.length - n));
      if (v > best) {
        best = v;
        t = j;
      }
    }
    check(best > 0, "No contrasting ink found");
    let dark = 0,
      light = 0;
    for (let j = 0; j < 256; j++)
      if (j <= t) dark += sides[j];
      else light += sides[j];
    const flip = dark > light;
    const rows = new Int32Array(h),
      cols = new Int32Array(w);
    for (let i = 0; i < raw.length; i++) {
      raw[i] = Number(flip ? raw[i] > t : raw[i] <= t);
      if (raw[i]) {
        rows[Math.floor(i / w)]++;
        cols[i % w]++;
      }
    }
    return { raw, rows, cols, flip };
  }
  function combine(list, gap) {
    const out = [];
    for (const [i, j] of list) {
      if (out.length && i - out.at(-1)[1] <= gap) out.at(-1)[1] = j;
      else out.push([i, j]);
    }
    return out;
  }
  function splitTall(list, minor) {
    if (list.length < 2) return list;
    // Coalesce detached dots, thin strokes and small diacritics. Keep long
    // white bands between the baselines as explicit line boundaries.
    const proxy = quantile(
      list.map(([a, b]) => b - a),
      0.8,
    );
    const step = Math.max(1, Math.round(proxy * 0.17));
    let merged = combine(list, step);
    if (merged.length === 1) return merged;
    const typical = quantile(
      merged.map(([a, b]) => b - a),
      0.75,
    );
    if (typical < 4 && minor > 10) return combine(merged, 3);
    const out = [];
    for (let i = 0; i < merged.length; i++) {
      const [a, b] = merged[i];
      if (b - a < 0.25 * typical) {
        const prev = out.at(-1);
        const next = merged[i + 1];
        if (prev && a - prev[1] < 0.4 * typical && (!next || a - prev[1] <= next[0] - b)) prev[1] = b;
        else if (next && next[0] - b < 0.4 * typical) next[0] = a;
        else if (b - a >= 2) out.push([a, b]);
      } else out.push([a, b]);
    }
    return out;
  }
  function characters(profile, em) {
    const pieces = runs(profile);
    if (!pieces.length) return [];
    // Attach small separated strokes to their nearest neighbour, taking care
    // not to join ordinary narrow letters separated by a clear white column.
    const out = [];
    for (let i = 0; i < pieces.length; i++) {
      const [x, y] = pieces[i],
        prev = out.at(-1),
        next = pieces[i + 1];
      if (y - x < em * 0.13) {
        const beside = prev && x - prev[1] <= em * 0.105;
        const before = next && next[0] - y <= em * 0.105;
        if (beside && (!before || x - prev[1] <= next[0] - y)) {
          prev[1] = y;
          continue;
        }
        if (before) {
          next[0] = x;
          continue;
        }
      }
      out.push([x, y]);
    }
    const typical = quantile(
      out.map(([x, y]) => y - x),
      0.65,
    );
    const spaces = [];
    for (let j = 1; j < out.length; j++) spaces.push(out[j][0] - out[j - 1][1]);
    const gap = Math.max(2, em * 0.29, quantile(spaces, 0.25) * 2 + 0.5);
    const final = [];
    for (let j = 0; j < out.length; j++) {
      const [x, y] = out[j];
      if (j && spaces[j - 1] >= gap) final.push([out[j - 1][1], x]);
      // If some neighbours touch, seek valleys near the inferred pitch.
      const base = Math.max(0.56 * em, typical <= em * 1.17 ? typical : em);
      const count = y - x > Math.max(em * 1.32, base * 1.72) ? Math.max(1, Math.round((y - x) / base)) : 1;
      let at = x;
      for (let k = 1; k < count; k++) {
        const center = x + ((y - x) * k) / count,
          pitch = (y - x) / count;
        let cut = Math.round(center),
          cost = Infinity;
        for (
          let a = Math.max(at + 1, Math.ceil(center - 0.24 * pitch));
          a <= Math.min(y - 1, center + 0.24 * pitch);
          a++
        ) {
          const c = profile[a] + profile[a - 1] + 0.5 * Math.abs(a - center);
          if (c < cost) {
            cost = c;
            cut = a;
          }
        }
        if (cut > at && cut < y) {
          final.push([at, cut]);
          at = cut;
        }
      }
      if (y > at) final.push([at, y]);
    }
    return final;
  }
  function resize(src) {
    const d = Math.max(src.width, src.height);
    if (d <= 128) return src;
    const w = Math.max(1, Math.round((128 * src.width) / d)),
      h = Math.max(1, Math.round((128 * src.height) / d));
    // Exact area average over input pixels. Return an explicit resized
    // observation and preserve the source box for inspection.
    const out = rgba(w, h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const sx = (x * src.width) / w,
          sy = (y * src.height) / h;
        const ex = ((x + 1) * src.width) / w,
          ey = ((y + 1) * src.height) / h;
        const acc = [0, 0, 0, 0];
        let all = 0;
        for (let j = Math.floor(sy); j < ey; j++)
          for (let i = Math.floor(sx); i < ex; i++) {
            const weight =
              (Math.min(j + 1, ey) - Math.max(j, sy)) * (Math.min(i + 1, ex) - Math.max(i, sx));
            all += weight;
            for (let c = 0; c < 4; c++) acc[c] += weight * src.rgba[4 * (j * src.width + i) + c];
          }
        for (let c = 0; c < 4; c++) out.rgba[4 * (y * w + x) + c] = Math.round(acc[c] / all);
      }
    out.reduced = true;
    return out;
  }
  function segment(src, mode = "auto") {
    if (mode === "mark") return { cells: [resize(src)], route: "mark", lines: 1 };
    if (tagged(src)) return { cells: read(src), route: "frame", lines: null };
    const { width: w, height: h } = src;
    const { rows, cols, raw } = binary(src);
    const extent = (v) => {
      const r = runs(v);
      return r.length ? r.at(-1)[1] - r[0][0] : 0;
    };
    const horizontal = splitTall(runs(rows), h);
    const vertical = splitTall(runs(cols), w);
    const tall = extent(rows) > extent(cols) * 1.8;
    const isVertical =
      mode === "vertical" ||
      (mode === "auto" && tall && vertical.length <= Math.max(1, horizontal.length / 2));
    const bands = isVertical ? vertical.reverse() : horizontal;
    const bounds = [];
    for (const [a, b] of bands) {
      const profile = new Int32Array(isVertical ? h : w);
      for (let i = a; i < b; i++) {
        for (let j = 0; j < profile.length; j++) profile[j] += raw[isVertical ? j * w + i : i * w + j];
      }
      for (const [x, y] of characters(profile, b - a)) {
        const rect = isVertical ? [a, x, b - a, y - x] : [x, a, y - x, b - a];
        bounds.push(rect);
        check(bounds.length <= 959, "Too many marks. Choose a shorter image");
      }
    }
    check(bounds.length > 0, "No line of print found");
    if (bounds.length === 1) return { cells: [resize(src)], route: "mark", lines: 1 };
    const cells = bounds.map((bounds) => ({ ...resize(crop(src, ...bounds)), bounds }));
    return { cells, route: isVertical ? "columns" : "lines", lines: bands.length };
  }
  return Object.freeze({ from, segment, resize });
})();
