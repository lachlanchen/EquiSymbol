// Ordered cuts from ink, with no recognition alphabet. Geometry is in the
// unmodified source frame. Only the sensor's private view is straightened.
const PocketColumn = (() => {
  "use strict";
  const limit = 16384,
    height = 32;
  const { binary, characters, splitTall, runs, resize } = PocketCamera;
  const { crop, read, tagged } = PocketFrame;
  const clamp = (v, a, b) => Math.max(a, Math.min(v, b));
  const total = (a) => a.reduce((x, y) => x + y, 0);
  let engine;
  function assert(ok, text) {
    if (!ok) throw new Error(text);
  }
  function load(bytes, coefficients) {
    assert(coefficients.byteLength === 137104, "Incorrect filter size");
    const kernel = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
    new Uint8Array(kernel.memory.buffer, kernel.weights(), 137104).set(coefficients);
    engine = kernel;
  }
  function sense(row) {
    assert(engine && row.length % height === 0, "Column sensor missing");
    const n = row.length / height;
    assert(n >= 1 && n <= limit, "Row too long");
    new Float32Array(engine.memory.buffer, engine.line(), row.length).set(row);
    assert(engine.run(n) === n, "Bad strip");
    return new Float32Array(engine.memory.buffer, engine.output(), 4 * n).slice();
  }
  function cuts(signal, kind) {
    const n = signal.length / 4;
    assert(n > 0 && Number.isInteger(n), "Missing direction");
    const angular = kind === "phase";
    assert(angular || kind === "rate", "Unknown cut rule");
    const a = new Float64Array(n + 1 + angular);
    let prev = 0;
    for (let j = 1; j < a.length; j++) {
      const i = (j - 1) * 4;
      if (angular) {
        const turn = j > n ? 0 : Math.atan2(signal[i + 1], signal[i]) / (2 * Math.PI);
        const delta = turn - prev;
        a[j] = a[j - 1] + (delta - Math.floor(delta + 0.5));
        prev = turn;
      } else {
        const v = signal[i + 2];
        a[j] = a[j - 1] + (Math.max(v, 0) + Math.log1p(Math.exp(-Math.abs(v)))) / 14;
      }
    }
    const mass = a.at(-1);
    assert(Number.isFinite(mass), "Nonfinite trace");
    const count = Math.min(n, Math.floor(mass + 0.5));
    if (count < 1) return [];
    // First upward passages. A slight local reversal need not create a mark.
    let k = 1;
    function xx(j) {
      return angular ? clamp(j - 0.5, 0, n) : j;
    }
    function cross(q) {
      const goal = q * (mass / count);
      while (k < a.length - 1 && a[k] < goal) k++;
      return xx(k - 1) + ((xx(k) - xx(k - 1)) * (goal - a[k - 1])) / Math.max(a[k] - a[k - 1], 1e-8);
    }
    const positions = [Math.max(0, 1.5 * cross(0.125) - 0.5 * cross(0.375))];
    for (let j = 1; j < count; j++) positions.push(cross(j));
    positions.push(Math.min(n, -0.5 * cross(count - 0.375) + 1.5 * cross(count - 0.125)));
    return positions;
  }
  function prepare(src) {
    const { width: w, height: h, rgba } = src;
    const grey = new Uint8Array(w * h);
    assert(
      w * h <= 5000000 && w <= limit && h <= limit && w >= 1 && h >= 1 && rgba.length === 4 * w * h,
      "Invalid page",
    );
    let bin;
    try {
      bin = binary(src);
    } catch (e) {
      return { w, h, grey, mask: new Uint8Array(w * h), empty: true };
    }
    let { raw: mask, rows, cols, flip } = bin;
    // A dark frame around a scanned leaf can invert a border-only vote.
    if (total(rows) > 0.56 * w * h) {
      flip = !flip;
      for (let j = 0; j < mask.length; j++) mask[j] ^= 1;
      for (let y = 0; y < h; y++) rows[y] = w - rows[y];
      for (let x = 0; x < w; x++) cols[x] = h - cols[x];
    }
    let n = 0;
    for (let y = 0, j = 0; y < h; y++)
      for (let x = 0; x < w; x++, j++) {
        const idx = 4 * j;
        const px = (77 * rgba[idx] + 150 * rgba[idx + 1] + 29 * rgba[idx + 2] + 128) >> 8;
        const val = Math.round(((255 - px) * rgba[idx + 3]) / 255);
        grey[j] = flip ? 255 - val : val;
        // Exclude long scanner borders and rules from *band detection*.
        if (w > 64 && h > 64 && (rows[y] > w * 0.75 || cols[x] > h * 0.75)) mask[j] = 0;
        if (Math.min(w, h) > 640) {
          if ((x < 0.012 * w || w - 1 - x < 0.012 * w) && cols[x] > 0.1 * h) mask[j] = 0;
          if ((y < 0.012 * h || h - 1 - y < 0.012 * h) && rows[y] > 0.1 * w) mask[j] = 0;
        }
        n += mask[j];
      }
    return { w, h, grey, mask, n, empty: !n };
  }
  function smooth(x, h) {
    h = Math.max(0, Math.round(h));
    const a = new Float64Array(x.length);
    let sum = 0;
    for (let i = -h; i < a.length; i++) {
      if (i + h < a.length) sum += x[i + h];
      if (i - h > 0) sum -= x[i - h - 1];
      if (i >= 0) a[i] = sum / (2 * h + 1);
    }
    return a;
  }
  function peak(x) {
    let best = 0;
    for (let v of x) if (v > best) best = v;
    return best;
  }
  function periodic(profile) {
    const n = profile.length;
    const stride = Math.max(1, Math.ceil(n / 2600));
    const x = smooth(profile, Math.max(1, 0.001 * n)).filter((_, i) => i % stride === 0);
    const mu = total(x) / x.length;
    const v = x.map((y) => y - mu);
    const ac = (k) => {
      let s = 0;
      for (let j = k; j < v.length; j++) s += v[j] * v[j - k];
      return s;
    };
    const base = ac(0);
    const p = new Float64Array(Math.ceil(0.52 * v.length));
    let pitch = 0,
      strength = 0;
    if (base > 1e-8) {
      for (let k = 1; k < p.length; k++) {
        p[k] = ac(k) / base;
        if (k < Math.max(3, Math.round(8 / stride))) continue;
        const score = p[k] - p[Math.floor(k * 0.5)];
        if (p[k] > 0.045 && score > strength) {
          pitch = k * stride;
          strength = score;
        }
      }
    }
    return { pitch, strength };
  }
  function axis(page, v) {
    const { w, h, mask, n } = page;
    const wide = v ? h : w,
      high = v ? w : h;
    const stride = Math.max(1, Math.floor(n / 52000));
    const ix = new Uint16Array(Math.ceil(n / stride)),
      iy = new Uint16Array(ix.length);
    let freq = 0,
      k = 0;
    for (let y = 0, a = 0; y < h; y++)
      for (let x = 0; x < w; x++, a++) {
        if (mask[a] && freq++ % stride === 0) {
          ix[k] = v ? y : x;
          iy[k++] = v ? x : y;
        }
      }
    function project(t) {
      const p = new Float64Array(high);
      for (let i = 0; i < k; i++) {
        const j = iy[i] - t * (ix[i] - wide * 0.5),
          q = Math.floor(j),
          r = j - q;
        if (q >= 0 && q < high) p[q] += 1 - r;
        if (q + 1 >= 0 && q + 1 < high) p[q + 1] += r;
      }
      const profile = smooth(p, Math.max(1, Math.floor(high / 850)));
      let power = 0;
      for (let i = 0; i < profile.length; i++) power += profile[i] ** 2;
      return { tilt: t, profile, power };
    }
    const base = project(0);
    let best = base;
    if (wide >= 120 && k >= 100) {
      for (let step = -16; step <= 16; step++) {
        if (!step) continue;
        const d = project(step * 0.004);
        if (d.power > best.power) best = d;
      }
      if (best.power < 1.032 * base.power) best = base;
      else {
        const at = best.tilt;
        for (const q of [-0.002, -0.001, 0.001, 0.002]) {
          const d = project(at + q);
          if (d.power > best.power) best = d;
        }
      }
    }
    const p = periodic(best.profile);
    return { ...best, ...p, wide, high, v };
  }
  function zones(page, a) {
    if (a.v || a.wide < 100 || !a.pitch || a.strength < 0.25) return [[0, a.wide]];
    const { mask, w, h } = page;
    const hits = new Uint32Array(w);
    for (let y = 0, j = 0; y < h; y++) for (let x = 0; x < w; x++, j++) hits[x] += mask[j];
    let longest = 0,
      mid = -1;
    for (const [s, e] of runs(hits.map((v) => Number(v <= 0.027 * h)))) {
      const m = Math.floor((s + e) / 2);
      if (m <= w * 0.23 || m >= w * 0.77 || e - s < Math.max(0.72 * a.pitch, w * 0.011)) continue;
      if (
        e - s > longest &&
        Math.min(total(hits.subarray(0, s)), total(hits.subarray(e))) > page.n * 0.18
      ) {
        longest = e - s;
        mid = m;
      }
    }
    return mid < 0
      ? [[0, w]]
      : [
          [0, mid],
          [mid, w],
        ];
  }
  function ridges(p, pitch, strength) {
    const m = peak(p);
    if (!m) return [];
    if (!pitch || strength < 0.32 || p.length < 1.32 * pitch) {
      const hits = splitTall(runs(p.map((v) => Number(v >= Math.max(1, 0.018 * m)))), p.length);
      return hits.map(([a, b]) => {
        const extra = Math.floor(0.12 * (b - a));
        return [Math.max(0, a - extra), Math.min(p.length, b + extra)];
      });
    }
    const f = smooth(p, 0.11 * pitch),
      top = peak(f),
      found = [];
    for (let i = 1; i < f.length - 1; i++) {
      if (f[i] > 0.112 * top && f[i] >= f[i - 1] && f[i] > f[i + 1]) found.push(i);
    }
    found.sort((a, b) => f[b] - f[a]);
    const used = [];
    for (let i of found) {
      if (used.some((q) => Math.abs(q - i) < 0.685 * pitch)) continue;
      let z = i;
      for (let iter = 0; iter < 2; iter++) {
        let s = 0,
          v = 0;
        for (
          let k = Math.max(0, Math.floor(z - 0.425 * pitch));
          k <= Math.min(p.length - 1, z + 0.425 * pitch);
          k++
        ) {
          s += p[k];
          v += (k + 0.5) * p[k];
        }
        if (s > 0) z = v / s;
      }
      if (!used.some((q) => Math.abs(q - z) < 0.645 * pitch)) used.push(z);
    }
    used.sort((a, b) => a - b);
    return used.map((c) => [
      Math.max(0, Math.round(c - 0.493 * pitch)),
      Math.min(p.length, Math.round(c + 0.493 * pitch)),
    ]);
  }
  function offset(a, j) {
    return Math.round(a.tilt * (j + 0.5 - a.wide / 2));
  }
  function bands(page, mode = "auto") {
    if (page.empty) return { bands: [], v: false, tilt: 0 };
    const hor = axis(page, false),
      ver = axis(page, true),
      ratio = page.w / page.h;
    const takeV =
      ratio < 0.23
        ? ver.strength > 0.24 || hor.strength < 0.33
        : ratio < 4.0 &&
          (ver.strength > Math.max(0.36, hor.strength + 0.07) || (ratio < 0.62 && hor.strength < 0.3));
    const a = (mode === "auto" ? takeV : mode === "vertical") ? ver : hor;
    const bands = [];
    const { mask, w } = page;
    const { v, wide, high, pitch, strength } = a;
    let tilt = a.tilt;
    const sections = zones(page, a);
    function profile(left, right, b) {
      const p = new Uint32Array(high);
      for (let j = left; j < right; j++) {
        const shift = offset(b, j),
          e = Math.min(high, high - shift);
        for (let k = Math.max(0, -shift); k < e; k++)
          p[k] += mask[v ? j * w + k + shift : (k + shift) * w + j];
      }
      return p;
    }
    let profiles = sections.map(([l, r]) => profile(l, r, a));
    if (sections.length > 1 && a.tilt !== 0) {
      // Baselines in adjacent columns can be offset, mimicking global skew.
      const neutral = sections.map(([l, r]) => profile(l, r, { ...a, tilt: 0 }));
      const power = (ps) => ps.reduce((u, p) => u + smooth(p, 1).reduce((s, x) => s + x * x, 0), 0);
      if (power(profiles) < power(neutral) * 1.025) {
        profiles = neutral;
        tilt = a.tilt = 0;
      }
    }
    for (let index = 0; index < sections.length; index++) {
      const [left, right] = sections[index];
      const p = profiles[index];
      const rows = ridges(p, pitch, strength);
      if (v) rows.reverse();
      for (const [top, bottom] of rows) {
        const em = bottom - top;
        if (em < 3 || (strength > 0.5 && em < pitch * 0.63)) continue;
        const trace = new Uint16Array(right - left);
        for (let j = left; j < right; j++) {
          const shift = offset(a, j),
            e = Math.min(bottom, high - shift);
          let hit = 0;
          for (let k = Math.max(top, -shift); k < e; k++)
            hit += mask[v ? j * w + k + shift : (k + shift) * w + j];
          if (hit >= Math.max(1, 0.018 * em)) trace[j - left] = hit;
        }
        const sm = smooth(trace, 0.062 * em);
        const peaks = runs(sm, Math.max(0.33, em * 0.015));
        const blobs = [];
        for (const [s, e] of peaks) {
          if (blobs.length && s - blobs.at(-1)[1] < 1.15 * em) blobs.at(-1)[1] = e;
          else blobs.push([s, e]);
        }
        const m = blobs.map(([s, e]) => total(trace.subarray(s, e)));
        const good = blobs.filter(
          ([s, e], i) => m[i] >= 0.045 * peak(m) && m[i] >= Math.min(8, 0.011 * em * em),
        );
        if (!good.length) continue;
        const l = Math.max(left, left + good[0][0] - Math.floor(0.067 * em));
        const r = Math.min(right, left + good.at(-1)[1] + Math.floor(0.067 * em));
        if (r <= l) continue;
        const box = v ? [top, l, bottom, r] : [l, top, r, bottom];
        bands.push({ box, v, tilt, wide });
      }
    }
    return { bands, v, tilt, pitch, strength, scores: [hor.strength, ver.strength] };
  }
  function strip(box, v, page) {
    return { box, v, tilt: 0, wide: v ? page.h : page.w };
  }
  function parts(a) {
    const [l, t, r, d] = a.box;
    return a.v ? [t, l, d, r] : [l, t, r, d];
  }
  // Apply the detected shear only inside the sensor. Every emitted box
  // addresses the original pixels, including the full extent of that shear.
  function back(page, a, lo, hi) {
    const [, top, , bottom] = parts(a);
    const p = offset(a, lo),
      q = offset(a, hi - 1);
    const y = clamp(top + Math.min(p, q), 0, a.v ? page.w : page.h);
    const z = clamp(bottom + Math.max(p, q), 0, a.v ? page.w : page.h);
    if (z <= y || hi <= lo) return null;
    return a.v ? [y, lo, z, hi] : [lo, y, hi, z];
  }
  function plane(page, a) {
    const [l, t, r, b] = parts(a),
      w = r - l,
      h = b - t;
    const { grey, mask } = page;
    assert(
      l >= 0 && r <= a.wide && t >= 0 && b <= (a.v ? page.w : page.h) && r > l && b > t,
      "Invalid band",
    );
    const local = new Uint8Array(w * h),
      counts = new Uint32Array(w);
    const width = Math.min(limit, Math.max(2, Math.round((height * w) / h)));
    const step = w / width,
      down = h / height;
    let z = 0;
    for (let i = 0; i < w; i++) {
      const off = offset(a, i + l);
      for (let j = t; j < b; j++) {
        const x = a.v ? j + off : i + l,
          y = a.v ? i + l : j + off;
        const idx = x + page.w * y;
        if (x >= 0 && x < page.w && y >= 0 && y < page.h) {
          local[z] = grey[idx];
          counts[i] += mask[idx];
        }
        z++;
      }
    }
    const values = new Float32Array(width * height);
    let low = 0,
      high = 0;
    for (let i = 0, k = 0; i < width; i++) {
      const x = i * step,
        x1 = (i + 1) * step;
      let paper = 255;
      for (let j = 0; j < height; j++, k++) {
        const y = j * down,
          y1 = (j + 1) * down;
        let sum = 0;
        for (let col = Math.floor(x); col < x1 && col < w; col++) {
          const dx = Math.min(col + 1, x1) - Math.max(col, x);
          for (let row = Math.floor(y); row < y1 && row < h; row++) {
            const dy = Math.min(row + 1, y1) - Math.max(row, y);
            sum += dx * dy * local[col * h + row];
          }
        }
        values[k] = Math.round(sum / (step * down));
        paper = Math.min(paper, values[k]);
        high = Math.max(high, values[k]);
      }
      low += paper;
    }
    low /= width;
    const inv = 1 / Math.max(0.15 * 255, high - low);
    for (let i = 0; i < values.length; i++) values[i] = clamp((values[i] - low) * inv, 0, 1);
    return { values, width, step, counts, l, h };
  }
  function readBand(page, a, all = false) {
    const { values, width, step, counts, l, h } = plane(page, a);
    function recover(seq) {
      const edges = seq.map((v) => Math.round(v * step) + l);
      let boxes = [];
      for (let i = 1; i < edges.length; i++) {
        const box = back(page, a, edges[i - 1], edges[i]);
        if (box) boxes.push(box);
      }
      return { boxes, count: Math.max(0, edges.length - 1) };
    }
    const signal = sense(values);
    const answer = { phase: recover(cuts(signal, "phase")), width };
    if (all) {
      answer.rate = recover(cuts(signal, "rate"));
      const ranges = characters(counts, h);
      answer.projection = {
        boxes: ranges.map(([s, e]) => back(page, a, l + s, l + e)).filter(Boolean),
        count: ranges.length,
      };
    }
    return answer;
  }
  function locate(page, layout, all = false) {
    const out = [];
    let columns = 0;
    for (const a of layout) {
      const [l, t, r, b] = parts(a);
      columns += Math.min(limit, Math.max(2, Math.round((height * (r - l)) / (b - t))));
      assert(columns <= 262144 && out.length < 1024, "Page has too many ink columns");
      out.push(readBand(page, a, all));
    }
    return out;
  }
  function segment(src, mode = "auto") {
    if (mode === "mark") return { cells: [resize(src)], route: "mark", lines: 1 };
    if (tagged(src)) return { cells: read(src), route: "frame", lines: null };
    const field = prepare(src);
    const layout = bands(field, mode);
    const parts = locate(field, layout.bands);
    const cells = [];
    for (let i = 0; i < parts.length; i++)
      for (const [l, t, r, d] of parts[i].phase.boxes) {
        const bounds = [l, t, r - l, d - t];
        assert(cells.length < 8192, "Page too long");
        cells.push({ ...resize(crop(src, ...bounds)), bounds, line: i });
      }
    assert(cells.length > 0, "No legible run detected");
    return { cells, route: layout.v ? "columns" : "lines", lines: parts.length, tilt: layout.tilt };
  }
  return Object.freeze({ load, prepare, strip, plane, sense, cuts, bands, locate, segment });
})();
