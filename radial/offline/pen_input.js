// Two views of a glyph. The camera sees ink and geometry regardless of the
// origin of a cell. Compounds can contain marks without a Unicode character.
const PenInput = (() => {
  "use strict";
  const f = Math.fround;
  function requireThat(test, why) {
    if (!test) throw new Error(why);
  }
  function even(v) {
    const lo = Math.floor(v);
    return v - lo === 0.5 ? lo + (lo & 1) : Math.round(v);
  }
  function valid(g) {
    requireThat(
      g &&
        Number.isInteger(g.width) &&
        Number.isInteger(g.height) &&
        g.width > 0 &&
        g.height > 0 &&
        g.width <= 4096 &&
        g.height <= 4096 &&
        g.width * g.height <= 1048576 &&
        (g.rgba instanceof Uint8Array || g.rgba instanceof Uint8ClampedArray) &&
        g.rgba.length === 4 * g.width * g.height,
      "Expected a bounded RGBA glyph",
    );
    return g;
  }
  function cell(gray, n, reverse = false) {
    const rgba = new Uint8Array(n * n * 4);
    requireThat(gray.length === n * n, "Expected a square of ink");
    for (let k = 0; k < gray.length; k++) {
      const a = reverse ? 255 - gray[k] : gray[k];
      rgba[4 * k] = rgba[4 * k + 1] = rgba[4 * k + 2] = a;
      rgba[4 * k + 3] = 255;
    }
    return { width: n, height: n, rgba };
  }
  function stamp(g) {
    valid(g);
    requireThat(
      g.width === 16 && g.height === 16,
      "A drawing needs exactly 16 by 16 pixels",
    );
    const out = new Uint8Array(256);
    for (let k = 0; k < 256; k++) {
      const i = 4 * k,
        a = g.rgba;
      requireThat(
        a[i] === a[i + 1] && a[i] === a[i + 2] && a[i + 3] === 255,
        "Use opaque gray ink",
      );
      out[k] = 255 - a[i];
    }
    return out;
  }
  function foreground(g) {
    const { width: w, height: h, rgba: a } = valid(g);
    const hist = new Uint32Array(256),
      edge = new Uint32Array(256),
      m = new Uint8Array(w * h);
    for (let k = 0; k < m.length; k++) {
      const i = 4 * k,
        alpha = a[i + 3];
      // Pillow's 16-bit integer RGB-to-L conversion and alpha over white.
      const l =
        (a[i] * 19595 + a[i + 1] * 38470 + a[i + 2] * 7471 + 32768) >>> 16;
      const y = 255 - Math.round(((255 - l) * alpha) / 255);
      m[k] = y;
      hist[y]++;
      edge[y] +=
        Number(k < w) +
        Number(k >= m.length - w) +
        Number(k % w === 0) +
        Number(k % w === w - 1);
    }
    function nth(table, x) {
      let k = 0;
      while (k < 255 && (x -= table[k]) >= 0) k++;
      return k;
    }
    const positive = nth(edge, w + h - 1) + nth(edge, w + h) > 254;
    const cut = Math.floor(m.length / 100),
      a0 = nth(hist, cut),
      a1 = nth(hist, m.length - 1 - cut);
    const scale = f(255 / Math.max(a1 - a0, 32));
    for (let i = 0; i < m.length; i++) {
      const v = positive ? a1 - m[i] : m[i] - a0;
      m[i] = Math.min(255, Math.max(0, even(f(v * scale))));
    }
    return m;
  }
  // Drop narrow border rulings and isolated specks in the detail view only.
  function bounds(x, w, h) {
    const mask = new Uint8Array(w * h);
    for (let i = 0; i < x.length; i++) mask[i] = x[i] >= 69;
    const todo = new Uint32Array(w * h);
    let left = w,
      right = -1,
      top = h,
      bottom = -1;
    for (let start = 0; start < x.length; start++) {
      if (!mask[start]) continue;
      let l = w,
        r = -1,
        t = h,
        b = -1,
        n = 1;
      todo[0] = start;
      mask[start] = 0;
      for (let i = 0; i < n; i++) {
        const y = Math.floor(todo[i] / w),
          c = todo[i] % w;
        l = Math.min(l, c);
        r = Math.max(r, c);
        t = Math.min(t, y);
        b = Math.max(b, y);
        for (let dy = Math.max(0, y - 1); dy <= Math.min(h - 1, y + 1); dy++)
          for (
            let dx = Math.max(0, c - 1);
            dx <= Math.min(w - 1, c + 1);
            dx++
          ) {
            const j = dy * w + dx;
            if (mask[j]) {
              mask[j] = 0;
              todo[n++] = j;
            }
          }
      }
      const u = r - l + 1,
        v = b - t + 1;
      if (
        n < Math.max(2, 0.0008 * w * h) ||
        (v > 0.62 * h && u < 0.14 * w && (r + 1 <= 0.18 * w || l > 0.82 * w)) ||
        (u > 0.62 * w && v < 0.14 * h && (b + 1 <= 0.18 * h || t > 0.82 * h))
      )
        continue;
      left = Math.min(left, l);
      right = Math.max(right, r);
      top = Math.min(top, t);
      bottom = Math.max(bottom, b);
    }
    const u = right - left + 1,
      v = bottom - top + 1;
    return u > 0.16 * w && v > 0.16 * h ? [left, top, u, v] : [0, 0, w, h];
  }
  function axis(n, m, area) {
    const ratio = n / m;
    return Array.from({ length: m }, (_, i) => {
      if (area) {
        const start = i * ratio,
          stop = start + ratio;
        const a = [];
        for (let k = Math.floor(start); k < Math.min(n, Math.ceil(stop)); k++) {
          const portion = Math.min(stop, k + 1) - Math.max(k, start);
          if (portion > 0.000001) a.push([k, f(portion / ratio)]);
        }
        return a;
      }
      const p = (i + 0.5) * ratio - 0.5,
        t = Math.floor(p),
        b = f(p - t);
      if (t < 0) return [[0, 1]];
      if (t >= n - 1) return [[n - 1, 1]];
      return [
        [t, f(1 - b)],
        [t + 1, b],
      ];
    });
  }
  function rectangle(ink, stride, [left, top, w, h]) {
    const n = Math.max(w, h),
      a = Math.max(1, even((40 * w) / n)),
      b = Math.max(1, even((40 * h) / n));
    const u = (48 - a) >> 1,
      v = (48 - b) >> 1;
    const across = axis(w, a, n > 40),
      down = axis(h, b, n > 40);
    const out = new Uint8Array(48 * 48);
    // Match the CPU training press. Its enlargement path uses a fused
    // multiply-add for full vectors, then rounds products in the scalar tail.
    if (n <= 40) {
      let leftEdge = 0,
        rightEdge = a;
      while (leftEdge < a && across[leftEdge].length < 2) leftEdge++;
      while (rightEdge > leftEdge && across[rightEdge - 1].length < 2)
        rightEdge--;
      const tail = rightEdge - ((rightEdge - leftEdge) % 4);
      for (let j = 0; j < a; j++) {
        const step = across[j];
        let loose = false;
        function mix(p, q, weight) {
          const offset = f(q - p) * weight;
          return f(p + (loose ? f(offset) : offset));
        }
        function horizontal(y) {
          const start = (top + y) * stride + left;
          const z = f(ink[start + step[0][0]] / 255);
          if (step.length < 2) return z;
          return mix(z, f(ink[start + step[1][0]] / 255), step[1][1]);
        }
        for (let i = 0; i < b; i++) {
          const line = down[i];
          loose = line.length === 2 && j >= tail && j < rightEdge;
          let x = horizontal(line[0][0]);
          if (line.length === 2) x = mix(x, horizontal(line[1][0]), line[1][1]);
          out[(v + i) * 48 + u + j] = Math.min(
            255,
            Math.max(0, even(f(255 * x))),
          );
        }
      }
      return out;
    }
    for (let i = 0; i < b; i++)
      for (let j = 0; j < a; j++) {
        let value = 0;
        for (const [y, beta] of down[i]) {
          let t = 0;
          for (const [k, alpha] of across[j])
            t = f(t + f(alpha * f(ink[(top + y) * stride + left + k] / 255)));
          value = f(value + f(t * beta));
        }
        out[(v + i) * 48 + u + j] = Math.min(
          255,
          Math.max(0, even(f(255 * value))),
        );
      }
    return out;
  }
  function views(g) {
    const x = foreground(g),
      w = g.width,
      h = g.height;
    const full = rectangle(x, w, [0, 0, w, h]),
      tight = rectangle(x, w, bounds(x, w, h));
    const coarse = new Uint8Array(256);
    for (let i = 0; i < 16; i++)
      for (let j = 0; j < 16; j++) {
        let value = 4;
        for (let y = 0; y < 3; y++)
          for (let k = 0; k < 3; k++)
            value += full[(i * 3 + y) * 48 + j * 3 + k];
        coarse[i * 16 + j] = Math.floor(value / 9);
      }
    return { tight, coarse };
  }

  function letters(resources) {
    const { atlas, hex, reverse, bank } = resources;
    const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
    const chars = Array.from(decoder.decode(resources.alphabet));
    const order = new Map(chars.map((c, i) => [c, i]));
    const tokenPieces = JSON.parse(decoder.decode(resources.tokens)).map((x) =>
      Uint8Array.from(atob(x), (q) => q.charCodeAt(0)),
    );
    const ids = [];
    tokenPieces.forEach((b, i) => {
      if (b.length === 1) ids[b[0]] = i;
    });
    const labels = new DataView(
      reverse.buffer,
      reverse.byteOffset,
      reverse.byteLength,
    );
    requireThat(
      atlas.length === 256 * chars.length &&
        order.size === chars.length &&
        hex.length === 960 &&
        bank.length === 37729 * 256 &&
        reverse.length === 37729 * 4 &&
        tokenPieces.length === 16368 &&
        ids.filter(Number.isInteger).length === 256,
      "Visual alphabet mismatch",
    );
    function draw(q) {
      requireThat(
        Number.isInteger(q) && q >= 0 && q < 37729,
        "Unknown drawing",
      );
      return cell(bank.subarray(q * 256, q * 256 + 256), 16, true);
    }
    function mark(c) {
      const n = c.codePointAt(0);
      requireThat(
        n !== undefined &&
          String.fromCodePoint(n) === c &&
          !(n >= 0xd800 && n <= 0xdfff),
        "Expected one character",
      );
      const row = order.get(c);
      const a = new Uint8Array(1024);
      if (row !== undefined) {
        for (let j = 0; j < 1024; j++)
          a[j] = 85 * ((atlas[row * 256 + (j >> 2)] >>> (6 - 2 * (j & 3))) & 3);
      } else {
        a.fill(255);
        for (let j = 1; j < 31; j++)
          a[32 + j] = a[960 + j] = a[32 * j + 1] = a[32 * j + 30] = 85;
        for (let k = 0; k < 6; k++) {
          const glyph = (n >>> (20 - 4 * k)) & 15,
            l = 5 + 8 * (k % 3),
            t = k < 3 ? 5 : 17;
          for (let y = 0; y < 10; y++)
            for (let x = 0; x < 6; x++)
              a[(t + y) * 32 + l + x] = hex[60 * glyph + y * 6 + x];
        }
      }
      return cell(a, 32);
    }
    function text(value) {
      requireThat(
        typeof value === "string" && value.length <= 2048 && value.length > 0,
        "Expected short text",
      );
      const a = Array.from(value);
      requireThat(a.length <= 1024, "Use at most 1,024 glyphs");
      return a.map(mark);
    }
    function pieces(blocks) {
      requireThat(
        Array.isArray(blocks) && blocks.length > 0 && blocks.length <= 16384,
        "Expected byte pieces",
      );
      let size = 0;
      for (const run of blocks) {
        requireThat(
          run instanceof Uint8Array && run.length > 0,
          "Use nonempty byte pieces",
        );
        size += run.length;
      }
      requireThat(size <= 16384, "Use at most 16 KiB of bytes");
      const b = new Uint8Array(size);
      let at = 0;
      for (const run of blocks) {
        b.set(run, at);
        at += run.length;
      }
      return text(decoder.decode(b));
    }
    function tokens(list) {
      requireThat(
        Array.isArray(list) && list.length > 0 && list.length <= 16384,
        "Expected native token IDs",
      );
      return pieces(
        list.map((id) => {
          requireThat(
            Number.isInteger(id) && id >= 0 && id < tokenPieces.length,
            "Expected native content IDs",
          );
          return tokenPieces[id];
        }),
      );
    }
    // Exact inverse lookup is isolated from the model. A mark with no unique
    // reading keeps its picture and has no output code, even if it looks familiar.
    const inverse = new Map(),
      drawings = new Map();
    function name(g) {
      const { width: w, height: h, rgba: a } = valid(g);
      let c = null,
        reason = "unknown";
      if (w === 32 && h === 32) {
        const raw = new Uint8Array(256);
        let exact = true;
        for (let j = 0; j < 1024; j++) {
          const q = 4 * j,
            k = a[q];
          if (
            k % 85 !== 0 ||
            a[q + 1] !== k ||
            a[q + 2] !== k ||
            a[q + 3] !== 255
          ) {
            exact = false;
            break;
          }
          raw[j >> 2] |= (k / 85) << (6 - 2 * (j & 3));
        }
        if (exact) {
          if (!inverse.size)
            for (let i = 0; i < chars.length; i++)
              inverse.set(
                String.fromCharCode(...atlas.subarray(i * 256, i * 256 + 256)),
                chars[i],
              );
          c = inverse.get(String.fromCharCode(...raw)) ?? null;
          if (c === null && a[33 * 4] === 85) {
            let n = 0;
            for (let k = 0; k < 6; k++) {
              let digit = -1;
              const l = 5 + 8 * (k % 3),
                t = k < 3 ? 5 : 17;
              candidate: for (let v = 0; v < 16; v++) {
                for (let y = 0; y < 10; y++)
                  for (let x = 0; x < 6; x++)
                    if (
                      a[((t + y) * 32 + l + x) * 4] !== hex[60 * v + y * 6 + x]
                    )
                      continue candidate;
                digit = v;
                break;
              }
              if (digit < 0) {
                n = -1;
                break;
              }
              n = n * 16 + digit;
            }
            if (n >= 0 && n <= 0x10ffff && !(n >= 0xd800 && n <= 0xdfff)) {
              const letter = String.fromCodePoint(n);
              if (mark(letter).rgba.every((v, i) => a[i] === v)) c = letter;
            }
          }
        }
      } else if (w === 16 && h === 16) {
        let ink = null;
        try {
          ink = stamp(g);
        } catch {
          /* Color cells have no place in the drawing bank. */
        }
        if (ink) {
          if (!drawings.size)
            for (let i = 0; i < 37729; i++)
              drawings.set(
                String.fromCharCode(...bank.subarray(i * 256, i * 256 + 256)),
                i,
              );
          const j = drawings.get(String.fromCharCode(...ink));
          if (j !== undefined) {
            const cp = labels.getInt32(4 * j, true);
            if (cp >= 0) c = String.fromCodePoint(cp);
            else reason = "ambiguous";
          }
        }
      }
      return c === null
        ? { value: null, ids: null, reason }
        : {
            value: c,
            ids: Array.from(new TextEncoder().encode(c), (b) => ids[b]),
            reason: "exact",
          };
    }
    return Object.freeze({ text, pieces, tokens, mark, draw, name });
  }
  return Object.freeze({ views, letters, cell, stamp, valid });
})();
if (typeof module !== "undefined") module.exports = PenInput;
