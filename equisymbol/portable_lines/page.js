// Text recognition from unlabelled RGBA. No browser text API is used.
function paperScanner(kernel, spec) {
  const bound = (x, a, b) => Math.min(Math.max(x, a), b);
  function even(x) {
    const y = Math.floor(x);
    return x - y === 0.5 ? (y % 2 ? y + 1 : y) : Math.round(x);
  }
  function plane({ width: w, height: h, data }) {
    if (
      !Number.isInteger(w) ||
      !Number.isInteger(h) ||
      Math.min(w, h) < 2 ||
      w * h > 16e6 ||
      data.length !== w * h * 4
    )
      throw Error("Choose an image up to 16 megapixels.");
    let total = 0,
      dark = 0;
    const L = new Uint8Array(w * h),
      hist = new Float64Array(256);
    for (let i = 0, j = 0; i < L.length; i++, j += 4) {
      const rgb =
        (data[j] * 19595 + data[j + 1] * 38470 + data[j + 2] * 7471 + 32768) >>>
        16;
      const v = 255 - Math.round(((255 - rgb) * data[j + 3]) / 255);
      if (v < 128) dark++;
      hist[v]++;
      L[i] = v;
      total += v;
    }
    const neg = 2 * dark > L.length;
    if (neg) {
      hist.reverse();
      total = L.length * 255 - total;
    }
    if (!neg) for (let i = 0; i < L.length; i++) L[i] = 255 - L[i];
    let sum = 0,
      score = -1,
      n = 0,
      threshold = 0;
    for (let i = 0; i < 256; i++) {
      n += hist[i];
      sum += hist[i] * i;
      const d = sum * L.length - n * total;
      const v = (d * d) / Math.max(1, n * (L.length - n));
      if (v > score) {
        threshold = i;
        score = v;
      }
    }
    return { w, h, L, cut: 255 - Math.min(threshold, 224) };
  }

  function rows({ w, h, L, cut }) {
    let groups = [];
    const gap = Math.min(2, Math.floor(w * 0.0016));
    for (let y = 0; y < h; y++) {
      let pixels = 0;
      for (let x = y * w, end = x + w; x < end; x++) pixels += +(L[x] >= cut);
      if (pixels < Math.max(1, w * 0.0015)) continue;
      const prev = groups.at(-1);
      if (prev && y - prev[1] <= gap) prev[1] = y + 1;
      else groups.push([y, y + 1]);
    }
    if (!groups.length)
      throw Error("No lines found. Try a closer, sharper picture.");
    const all = groups.map(([a, b]) => b - a).sort((a, b) => a - b);
    const body = bound(
      Math.floor((all[all.length >> 1] + all[(all.length - 1) >> 1]) / 2),
      3,
      64,
    );
    let spans = [];
    for (const [a, b] of groups) {
      const prev = spans.at(-1);
      if (
        prev &&
        a - prev[1] <= Math.max(1, body >> 2) &&
        Math.min(b - a, prev[1] - prev[0]) < body * 0.43
      )
        prev[1] = b;
      else spans.push([a, b]);
    }
    const boxes = [];
    for (const [a, b] of spans) {
      let x = w,
        r = -1;
      for (let y = a; y < b; y++)
        for (let j = 0; j < w; j++)
          if (L[y * w + j] >= cut) {
            x = Math.min(x, j);
            r = Math.max(r, j);
          }
      if (r > x) boxes.push([x, a, r + 1, b]);
    }
    if (boxes.length > 120)
      throw Error("Choose a shorter passage with one column.");
    return boxes;
  }

  function weights(n, d, vertical = false) {
    const scale = n / d;
    return Array.from({ length: d }, (_, i) => {
      let p = Math.fround((i + 0.5) * scale - 0.5);
      if (!vertical) p = bound(p, 0, n - 1);
      let a = Math.floor(p),
        b = even((p - a) * 2048);
      return [Math.max(0, a), Math.min(a + 1, n - 1), 2048 - b, b];
    });
  }
  function area(n, d) {
    const scale = n / d;
    return Array.from({ length: d }, (_, i) => {
      let a = i * scale,
        b = (i + 1) * scale,
        cells = [];
      for (let j = Math.floor(a); j < Math.min(n, Math.ceil(b)); j++) {
        let u = Math.min(j + 1, b) - Math.max(j, a);
        if (u > 1e-3) cells.push([j, Math.fround(u / scale)]);
      }
      return cells;
    });
  }

  function resize({ w, L }, [x, y, r, b]) {
    const h = b - y,
      cols = r - x;
    const width = bound(even((cols * 24) / h), 1, 1520);
    const stride = Math.max(768, Math.ceil((width + 16) / 256) * 256);
    let buffer = new Uint8Array(stride * 32);
    if (h <= 24) {
      let xs = weights(cols, width),
        ys = weights(h, 24, true);
      for (let i = 0; i < 24; i++) {
        const [u, v, c, d] = ys[i];
        let p = w * (y + u) + x,
          q = w * (y + v) + x,
          t = (4 + i) * stride + 8;
        for (const [a, j, l, s] of xs) {
          const m = (l * L[p + a] + s * L[p + j]) >> 4,
            n = (l * L[q + a] + s * L[q + j]) >> 4;
          buffer[t++] = (((c * m) >> 16) + ((d * n) >> 16) + 2) >> 2;
        }
      }
    } else {
      const xs = area(cols, width),
        ys = area(h, 24),
        fr = Math.fround;
      for (let i = 0; i < 24; i++) {
        let t = (4 + i) * stride + 8;
        for (let j = 0; j < width; j++) {
          let v = 0;
          for (const [u, d] of ys[i]) {
            let z = 0,
              p = w * (y + u) + x;
            for (const [a, c] of xs[j]) z = fr(z + fr(L[p + a] * c));
            v = fr(v + fr(z * d));
          }
          buffer[t++] = bound(even(v), 0, 255);
        }
      }
    }
    return { width, buffer };
  }
  function align({ w, L }, rect, labels, width) {
    const [x, y, r, b] = rect;
    const cols = r - x;
    const centers = [],
      keys = [];
    for (let i = 0; i < labels.length; ) {
      let j = i + 1;
      while (j < labels.length && labels[j] === labels[i]) j++;
      if (labels[i] !== 0) {
        centers.push((((i + j - 1) * 2 + 0.5 - 8) * cols) / width);
        const k = spec.frame[labels[i]];
        keys.push(k === -1 ? 95 : k);
      }
      i = j;
    }
    let n = keys.length;
    if (!n) return [];
    if (n > cols) throw Error("Too many symbols in a line. Try a larger scan.");
    const density = new Float32Array(cols);
    for (let i = y; i < b; i++)
      for (let j = 0; j < cols; j++) density[j] += L[i * w + x + j];
    for (let j = 0; j < cols; j++) density[j] /= b - y;
    const radius = Math.min(5, Math.floor((b - y) * 0.14));
    const cuts = [x];
    let used = 0;
    for (let i = 1; i < n; i++) {
      const proposed = even((centers[i] + centers[i - 1]) / 2);
      let cost = Infinity,
        best = proposed;
      if (radius)
        for (let d = -radius; d <= radius; d++) {
          const t = bound(proposed + d, 1, cols - 1);
          const c =
            0.5 * Math.fround(density[t - 1] + density[t]) + 5 * Math.abs(d);
          if (c < cost) {
            cost = c;
            best = t;
          }
        }
      used = Math.max(used, bound(best - i, 0, cols - n));
      cuts.push(x + i + used);
    }
    cuts.push(r);
    return keys.map((v, i) => [cuts[i], y, cuts[i + 1], b, v, 0]);
  }
  function separator({ L, w }, prev, next) {
    let best = 256,
      x = Math.max(0, next[0] - 1),
      y = next[1];
    const lo = Math.min(prev[3], next[1]) * w,
      hi = Math.max(prev[3], next[1]) * w;
    for (let i = lo; i < hi; i++)
      if (L[i] < best) {
        best = L[i];
        x = i % w;
        y = Math.floor(i / w);
        if (!best) break;
      }
    return [x, y, x + 1, y + 1, 0, 1];
  }
  function read(image, limit, progress = () => {}) {
    const p = plane(image),
      lines = rows(p);
    const cuts = [];
    let i = 0;
    for (const rect of lines) {
      progress(++i, lines.length);
      const { width, buffer } = resize(p, rect);
      const labels = kernel.photograph(buffer);
      const c = align(p, rect, labels, width);
      if (!c.length) continue;
      if (cuts.length) {
        const prev = cuts.at(-1);
        const a = spec.alphabet;
        if (
          cuts.length > 1 &&
          a[prev[4]] === "-" &&
          /[A-Za-z]/.test(a[cuts.at(-2)[4]] ?? "") &&
          /[a-z]/.test(a[c[0][4]] ?? "")
        )
          cuts.pop();
        else if (prev[4] && c[0][4]) cuts.push(separator(p, prev, c[0]));
      }
      cuts.push(...c);
      if (cuts.length > limit + 1)
        throw Error(
          "More than " + limit + " glyphs. Select a shorter passage.",
        );
    }
    if (!cuts.length || cuts.length > limit || cuts[0][5] || cuts.at(-1)[5])
      throw Error("Choose one clear column of English print.");
    return { cuts, keys: cuts.map((x) => x[4]), lines: lines.length };
  }
  return { plane, rows, resize, align, read };
}
