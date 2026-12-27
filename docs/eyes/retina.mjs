// Pixel-only picture preparation. Pixel centres are half-integral.
const U = Uint8Array,
  W = 2048,
  H = 32;
export function requireThat(ok, msg = "Inconsistent picture or resources") {
  if (!ok) throw new Error(msg);
}
export function grey(data) {
  requireThat(data.length % 4 === 0);
  const out = new U(data.length / 4);
  for (let i = 0; i < data.length; i += 4) {
    const v =
      (19595 * data[i] + 38470 * data[i + 1] + 7471 * data[i + 2] + 32768) >>>
      16;
    out[i / 4] =
      data[i + 3] === 255
        ? v
        : 255 - Math.round(((255 - v) * data[i + 3]) / 255);
  }
  return out;
}
export function rgba({ pixels, w, h }) {
  requireThat(pixels.length === w * h);
  const data = new U(4 * pixels.length);
  for (let i = 0; i < pixels.length; i++) {
    const j = 4 * i;
    data[j] = data[j + 1] = data[j + 2] = pixels[i];
    data[j + 3] = 255;
  }
  return { w, h, rgba: data };
}
function white(w, h) {
  return { pixels: new U(w * h).fill(255), w, h };
}

export function lines(cells, width = 928) {
  requireThat(
    cells.length > 0 && cells.length <= 512,
    "Choose a shorter question",
  );
  const rows = [];
  let line = [],
    x = 0,
    last = 0;
  const measure = (line) => line.reduce((s, g) => s + g.w, 0);
  function wrap(n) {
    rows.push(line.slice(0, n));
    line = line.slice(n);
    last = 0;
    x = measure(line);
  }
  for (const cell of cells) {
    if (!cell) {
      wrap(line.length);
      continue;
    }
    requireThat(
      cell.w <= width &&
        cell.h > 0 &&
        cell.h <= 512 &&
        cell.w * cell.h === cell.pixels.length,
    );
    if (line.length && x + cell.w > width) {
      wrap(
        last && measure(line.slice(last)) < Math.floor(width / 3)
          ? last
          : line.length,
      );
      if (x + cell.w > width) wrap(line.length);
    }
    x += cell.w;
    line.push(cell);
    if (cell.gap) last = line.length;
  }
  if (line.length || !rows.length) wrap(line.length);
  requireThat(rows.length <= 12, "Use no more than twelve lines");
  const w = Math.max(128, 32 + Math.max(...rows.map(measure)));
  const heights = rows.map((row) => Math.max(44, ...row.map((g) => g.h)));
  const h = Math.max(96, 32 + heights.reduce((a, b) => a + b, 0));
  const image = white(w, h);
  let top = 16;
  for (const [j, row] of rows.entries()) {
    let left = 16;
    for (const cell of row) {
      const y = top + Math.floor((heights[j] - cell.h) / 2);
      for (let r = 0; r < cell.h; r++)
        image.pixels.set(
          cell.pixels.subarray(cell.w * r, cell.w * (r + 1)),
          w * (y + r) + left,
        );
      left += cell.w;
    }
    top += heights[j];
  }
  return image;
}
export function printText(font, text, renderOther) {
  requireThat(
    typeof text === "string" && text.trim() && text.length <= 256,
    "Enter a short question",
  );
  const unseen = [];
  const marks = Array.from(text.replaceAll("\r\n", "\n"), (letter) => {
    if (/[\n\r\u2028\u2029]/.test(letter)) return null;
    const g = font.table[letter];
    if (g) {
      const [p, w, h, gap] = g;
      return { w, h, gap, pixels: font.pixels.subarray(p, p + w * h) };
    }
    if (/\s/.test(letter))
      return { ...white(letter === "\t" ? 18 : 8, 44), gap: true };
    unseen.push(letter);
    requireThat(renderOther, "A requested letter needs a photo");
    return renderOther(letter);
  });
  return { image: lines(marks), fallback: unseen.length };
}
export function even(x) {
  const y = Math.floor(x);
  return x - y === 0.5 ? y + (y & 1) : Math.round(x);
}

// The two separable low-pass steps use integer coefficients on an input scaled
// by the ratio of the two pixel pitches. They also handle downsampling.
function weights(width, desired) {
  const scale = width / desired,
    support = Math.max(scale, 1);
  return Array.from({ length: desired }, (_, q) => {
    const centre = (q + 0.5) * scale;
    const start = Math.max(0, Math.trunc(centre - support + 0.5));
    const end = Math.min(width, Math.trunc(centre + support + 0.5));
    const k = new Float64Array(end - start);
    let sum = 0;
    for (let i = start; i < end; i++)
      sum += k[i - start] = Math.max(
        0,
        1 - Math.abs((i - centre + 0.5) * (1 / support)),
      );
    for (let i = 0; i < k.length; i++)
      k[i] = Math.floor((k[i] / sum) * 4194304 + 0.5);
    return { start, k };
  });
}
function resizeInk(frame, { x, y, w, h, start, length }, out) {
  const temp = new U(length * h);
  const cx = weights(w, length),
    cy = weights(h, 28);
  for (let j = 0; j < h; j++)
    for (let i = 0; i < length; i++) {
      const axis = cx[i];
      let s = 2097152,
        off = (j + y) * frame.w + x + axis.start;
      for (let a = 0; a < axis.k.length; a++)
        s += axis.k[a] * (255 - frame.pixels[off + a]);
      temp[j * length + i] = Math.min(255, Math.floor(s / 4194304));
    }
  for (let j = 0; j < 28; j++)
    for (let i = 0; i < length; i++) {
      const axis = cy[j];
      let s = 2097152;
      for (let a = 0; a < axis.k.length; a++)
        s += axis.k[a] * temp[(axis.start + a) * length + i];
      out[(2 + j) * W + start + i] = Math.min(255, Math.floor(s / 4194304));
    }
}
export function unroll({ w, h, pixels }) {
  requireThat(
    Number.isInteger(w) &&
      Number.isInteger(h) &&
      w > 0 &&
      h > 0 &&
      Math.max(w, h) <= 3000 &&
      w * h === pixels.length,
  );
  const input = new U(W * H),
    lengths = [];
  let count = 0;
  for (let p of pixels) count += +(p < 139);
  if (!count) return { frame: { pixels, w, h }, input, regions: [], shear: 0 };
  const stride = Math.max(1, Math.floor(count / 20000)),
    mid = w >> 1;
  const n = Math.ceil(count / stride);
  const xs = new Int32Array(n),
    ys = new Int32Array(n);
  for (let j = 0, total = 0, i = 0; i < pixels.length; i++)
    if (pixels[i] < 139 && total++ % stride === 0) {
      xs[j] = (i % w) - mid;
      ys[j] = Math.floor(i / w);
      j++;
    }
  let shear = 0,
    max = -1;
  const hist = new Int32Array(h + 96);
  for (const k of [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6]) {
    hist.fill(0);
    let cost = 0;
    for (let i = 0; i < n; i++) {
      const bin = ys[i] + 48 + even((xs[i] * k) / 256);
      cost += 2 * hist[bin] + 1;
      hist[bin]++;
    }
    if (cost > max) {
      max = cost;
      shear = k / 256;
    }
  }
  const frame = white(w, h + 64);
  for (let x = 0; x < w; x++) {
    const offset = 32 + (x + 0.5 - mid) * shear;
    for (let y = 0; y < h + 64; y++) {
      const source = y - offset;
      if (source < -0.5 || source >= h - 0.5) continue;
      const j = Math.floor(source),
        alpha = source - j;
      const a = pixels[Math.max(0, j) * w + x],
        b = pixels[Math.min(j + 1, h - 1) * w + x];
      frame.pixels[y * w + x] = Math.trunc(a + (b - a) * alpha);
    }
  }
  let line = null;
  for (let y = 0; y < h + 64; y++) {
    let lo = 0,
      hi = w;
    while (lo < hi && frame.pixels[y * w + lo] >= 139) lo++;
    if (lo === hi) continue;
    while (hi > lo && frame.pixels[y * w + hi - 1] >= 139) hi--;
    if (!line || y - line.last > 6) {
      line = { left: lo, right: hi, top: y, count: 0 };
      lengths.push(line);
    }
    line.last = y;
    line.count++;
    line.left = Math.min(line.left, lo);
    line.right = Math.max(line.right, hi);
  }
  const regions = lengths
    .filter((a) => a.count >= 3)
    .map((a) => {
      const x = Math.max(0, a.left - 1),
        y = Math.max(0, a.top - 1);
      const dx = Math.min(w, a.right + 1) - x,
        dy = Math.min(frame.h, a.last + 2) - y;
      return { x, y, w: dx, h: dy, size: (28 * dx) / Math.max(dy, 16) };
    });
  requireThat(regions.length <= 12, "Use a question of up to twelve lines");
  const scale = Math.min(
    1,
    (W - 16 - 12 * regions.length) /
      Math.max(
        1,
        regions.reduce((s, r) => s + r.size, 0),
      ),
  );
  let start = 8;
  for (const r of regions) {
    r.start = start;
    r.length = Math.max(1, Math.floor(r.size * scale));
    start += r.length + 12;
    resizeInk(frame, r, input);
  }
  return { frame, input, regions, shear };
}

export function project(layout, u, v) {
  if (!Number.isFinite(u) || !Number.isFinite(v) || v < 0 || v >= H)
    return null;
  for (const r of layout.regions)
    if (u >= r.start && u < r.start + r.length)
      return [
        r.x + ((u - r.start) * r.w) / r.length,
        r.y + ((v - 2) * r.h) / 28,
      ];
  return null;
}
