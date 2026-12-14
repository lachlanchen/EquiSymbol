// Shape vectors, an equality relation and page boundaries are the entire neural input.
// The application keeps names and document coordinates outside this module.
const PocketEngine = (() => {
  "use strict";
  const Max = 960,
    Band = 96,
    Area = 256;
  function require(ok, reason) {
    if (!ok) throw new Error(reason);
  }
  function decode(s) {
    const bytes = atob(s);
    const v = new Uint8Array(bytes.length);
    for (let i = 0; i < v.length; i++) v[i] = bytes.charCodeAt(i);
    return v;
  }
  async function sha(v) {
    const raw = await crypto.subtle.digest("SHA-256", v);
    return Array.from(new Uint8Array(raw), (b) => b.toString(16).padStart(2, "0")).join("");
  }
  function half(word) {
    const e = (word >> 10) & 31;
    const t = word & 1023;
    if (e === 31) throw new Error("Nonfinite half precision weight");
    return (word & 32768 ? -1 : 1) * (e === 0 ? t * 2 ** -24 : (1024 + t) * 2 ** (e - 25));
  }
  function unpack(bytes, fmt, specs, target) {
    const n = target.length;
    require(new Uint8Array(new Uint32Array([1]).buffer)[0] === 1, "Requires little endian");
    if (fmt === "f32") {
      require(bytes.length === n * 4, "Bad network length");
      target.set(new Float32Array(bytes.buffer, bytes.byteOffset, n));
    } else if (fmt === "f16") {
      require(bytes.length === n * 2, "Bad half precision length");
      const words = new Uint16Array(bytes.buffer, bytes.byteOffset, n);
      for (let i = 0; i < n; i++) target[i] = half(words[i]);
    } else if (fmt === "i8") {
      const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      let at = 0,
        pos = 0;
      function copy(stop) {
        require(pos <= stop && stop <= n, "Invalid parameter ranges");
        while (pos < stop) {
          target[pos++] = data.getFloat32(at, true);
          at += 4;
        }
      }
      for (const [start, k, width] of specs) {
        require([start, k, width].every(Number.isSafeInteger) &&
          k > 0 &&
          width > 0 &&
          width % 16 === 0 &&
          start + k * width <= n, "Invalid channel layout");
        copy(start);
        const scales = at;
        at += 4 * width;
        for (let j = 0; j < width; j += 16)
          for (let i = 0; i < k; i++)
            for (let a = 0; a < 16; a++) {
              target[pos++] = data.getInt8(at++) * data.getFloat32(scales + 4 * (j + a), true);
            }
      }
      copy(n);
      require(at === data.byteLength, "Unexpected parameter tail");
    } else throw new Error("Unexpected network format");
    require(target.every(Number.isFinite), "Invalid parameters");
  }
  // Ties-to-even is needed on the half integers of the training layout.
  function round(v) {
    const floor = Math.floor(v);
    return v - floor === 0.5 ? floor + (floor & 1) : Math.round(v);
  }
  const levels = Float32Array.from({ length: 256 }, (_, j) => {
    if (!j) return 0;
    const x = Math.fround(j / 255),
      scale = 2 ** (10 - Math.floor(Math.log2(x)));
    return round(x * scale) / scale;
  });

  function layout(ids, q, f = new Float32Array(ids.length * 18)) {
    const n = ids.length;
    require(q >= 1 &&
      q < n &&
      n <= Max &&
      Number.isInteger(q) &&
      f.length >= n * 18, "Invalid visual layout");
    f.fill(0, 0, 18 * n);
    for (let i = 0; i < n; i++) {
      const r = i < q ? q : n - q,
        t = i < q ? i : i - q,
        b = 18 * i;
      f[b] = Number(i < q);
      f[b + 1] = Number(t === 0);
      f[b + 2] = Number(t === r - 1);
      f[b + 3] = round((255 * t) / Math.max(1, r - 1)) / 255;
      f[b + 4] = round(255 / Math.sqrt(t + 1)) / 255;
      f[b + 5] = round(255 / Math.sqrt(r - t)) / 255;
      f[b + 6] = round((255 * r) / 1024) / 255;
      f[b + 7] = Number(t % 192 === 0);
    }
    // Backward diagonals give the shared prefix length of every pair.
    // Mark both endpoints for matches of length 1,2,4,8,16.
    const run = new Uint16Array(n - q + 1);
    for (let i = q - 1; i >= 0; i--) {
      for (let j = q; j < n; j++) {
        const v = ids[i] === ids[j] ? 1 + run[j - q + 1] : 0;
        run[j - q] = v;
        for (let k = 1, b = 8; k <= Math.min(v, 16); k *= 2, b += 2) {
          f[18 * i + b] = 1;
          f[18 * j + b] = 1;
          f[18 * (i + k - 1) + b + 1] = 1;
          f[18 * (j + k - 1) + b + 1] = 1;
        }
      }
    }
    return f;
  }

  // Each factor transmits the Walsh sign and its complement. Every pair
  // of different row indices changes exactly half the transmitted bits.
  function packet(start, length) {
    require(Number.isInteger(start) &&
      Number.isInteger(length) &&
      start >= 0 &&
      length >= 1 &&
      length <= 128 &&
      start + length <= 1024, "Invalid interval");
    const out = new Uint8Array(288);
    let pos = 0;
    for (const [n, a] of [
      [1024, start],
      [128, length - 1],
    ]) {
      for (let j = 0; j < n; j++) {
        let x = a & j;
        x ^= x >> 8;
        x ^= x >> 4;
        x ^= x >> 2;
        x ^= x >> 1;
        out[pos >> 3] |= (x & 1 ? 2 : 1) << (6 - (pos & 7));
        pos += 2;
      }
    }
    return out;
  }
  function receive(bits) {
    require(bits instanceof Uint8Array && bits.length === 288, "Malformed address");
    let pos = 0;
    function factor(n) {
      const x = new Int32Array(n);
      for (let i = 0; i < n; i++) {
        const pair = (bits[pos >> 3] >> (6 - (pos & 7))) & 3;
        x[i] = 2 * ((pair & 1) - (pair >> 1));
        pos += 2;
      }
      for (let step = 1; step < n; step *= 2)
        for (let a = 0; a < n; a += step * 2)
          for (let b = a; b < a + step; b++) {
            const u = x[b],
              v = x[b + step];
            x[b] = u + v;
            x[b + step] = u - v;
          }
      let best = 0;
      for (let i = 1; i < n; i++) if (x[i] > x[best]) best = i;
      const changes = n - x[best] / 2;
      require(2 * changes < n, "Damaged address");
      return { best, changes };
    }
    const a = factor(1024),
      b = factor(128);
    require(a.best + b.best < 1024, "Out of bounds");
    return { start: a.best, length: b.best + 1, errors: [a.changes, b.changes] };
  }
  function select(scores) {
    const p = scores.length / Band;
    require(Number.isInteger(p) && p > 0 && p < Max, "Malformed output length");
    let at = -1,
      high = -Infinity,
      second = -Infinity,
      other = -1;
    for (let i = 0; i < p; i++) {
      for (let j = 0; j < Band; j++) {
        const k = Band * i + j,
          v = scores[k];
        if (i + j >= p) {
          require(v === -Infinity, "Unmasked suffix");
          continue;
        }
        require(Number.isFinite(v), "Nonfinite score");
        if (v > high) {
          second = high;
          other = at;
          high = v;
          at = k;
        } else if (v > second) {
          second = v;
          other = k;
        }
      }
    }
    let total = 0;
    for (let i = 0; i < scores.length; i++) {
      total += Math.fround(Math.exp(Math.fround(scores[i] - high)));
    }
    require(Number.isFinite(total) && total >= 1, "Invalid normalization");
    const word = packet(Math.floor(at / Band), (at % Band) + 1);
    const { start, length, errors } = receive(word);
    require(start + length <= p &&
      !errors.some(Boolean) &&
      at === start * Band + length - 1, "Address changed");
    return {
      start,
      length,
      probability: 1 / total,
      second:
        other < 0
          ? null
          : {
              start: Math.floor(other / Band),
              length: (other % Band) + 1,
              probability: Math.exp(second - high) / total,
            },
      word,
    };
  }

  // The hash only accelerates comparison. Equal hashes never imply equal cells.
  function same(a, b) {
    if (a.width !== b.width || a.height !== b.height || a.rgba.length !== b.rgba.length) return false;
    for (let i = 0; i < a.rgba.length; i++) if (a.rgba[i] !== b.rgba[i]) return false;
    return true;
  }
  function unique(cells) {
    const groups = new Map(),
      bank = [],
      ids = new Int32Array(cells.length);
    for (let i = 0; i < cells.length; i++) {
      const c = cells[i];
      require(Number.isInteger(c.width) &&
        Number.isInteger(c.height) &&
        c.width > 0 &&
        c.height > 0 &&
        c.rgba.length === 4 * c.width * c.height, "Invalid source pixels");
      let v = 2166136261;
      for (let j = 0; j < c.rgba.length; j++) v = Math.imul(v ^ c.rgba[j], 16777619);
      const bucket = groups.get(v) || [];
      let k = bucket.find((j) => same(c, bank[j]));
      if (k === undefined) {
        k = bank.length;
        bucket.push(k);
        groups.set(v, bucket);
        bank.push(c);
      }
      ids[i] = k;
    }
    return { bank, ids };
  }

  async function restore(bundle) {
    const program = decode(bundle.kernel),
      bytes = decode(bundle.data);
    require((await sha(program)) === bundle.kernel_sha256 &&
      (await sha(bytes)) === bundle.data_sha256, "Damaged model file");
    const { instance } = await WebAssembly.instantiate(program, {});
    const api = instance.exports,
      memory = api.memory.buffer;
    const params = new Float32Array(memory, api.location(0), api.dimensions());
    unpack(bytes, bundle.format, bundle.regions, params);
    const visuals = new Float32Array(memory, api.location(1), Max * Area);
    const order = new Int32Array(memory, api.location(2), Max);
    const features = new Float32Array(memory, api.location(3), Max * 18);
    const logits = new Float32Array(memory, api.location(4), Max * Band);
    const colors = new Uint8Array(memory, api.location(5), 128 * 128 * 4);
    const mask = new Uint8Array(memory, api.location(6), Area);
    function plane(cell) {
      const { width: w, height: h, rgba } = cell;
      require(Number.isInteger(w) &&
        Number.isInteger(h) &&
        w > 0 &&
        h > 0 &&
        w <= 128 &&
        h <= 128 &&
        rgba.length === 4 * w * h, "Use cells up to 128 pixels on each side");
      colors.set(rgba);
      require(api.thumbnail(w, h) === 1, "Invalid thumbnail");
      return mask.slice();
    }
    function observe(q, p) {
      const n = q.length + p.length;
      require(n <= Max &&
        q.length > 0 &&
        p.length > 0, "Expected a question and passage within 960 cells");
      const { bank, ids } = unique([...q, ...p]);
      const ink = new Uint8Array(Area * bank.length);
      bank.forEach((cell, k) => ink.set(plane(cell), k * Area));
      return { ink, ids, q: q.length };
    }
    function score(obs, diagnostics = false) {
      const { ink, ids, q } = obs;
      const k = ink.length / Area,
        n = ids.length;
      require(ids instanceof Int32Array &&
        ink instanceof Uint8Array &&
        Number.isInteger(k) &&
        Number.isInteger(q) &&
        k >= 1 &&
        k <= n &&
        q >= 1 &&
        q < n &&
        n <= Max, "Invalid observation");
      order.set(ids);
      layout(ids, q, features);
      for (let i = 0; i < ink.length; i++) visuals[i] = levels[ink[i]];
      require(api.infer(k, n, q) === 1, "Invalid equality relation");
      const scores = logits.slice(0, (n - q) * Band);
      const win = select(scores);
      if (diagnostics) return { win, scores, geometry: features.slice(0, n * 18) };
      return win;
    }
    return Object.freeze({
      plane,
      observe,
      score,
      memory: memory.byteLength,
      parameters: await sha(params),
      select: (q, p) => score(observe(q, p)),
    });
  }
  return Object.freeze({ restore, sha, round, layout, packet, receive, unique, same, select });
})();
