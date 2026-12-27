// EQG version 1. Content only. Exact factor rows, with no silent repairs.
"use strict";
async function loadCarrier(config) {
  const utf = new TextEncoder();
  const decode = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
  const U = Uint8Array;
  const concat = (...chunks) => {
    const out = new U(chunks.reduce((s, x) => s + x.length, 0));
    let i = 0;
    for (const x of chunks) {
      out.set(x, i);
      i += x.length;
    }
    return out;
  };
  function requireThat(ok, err = "Damaged glyph stream") {
    if (!ok) throw new Error(err);
  }
  function little(...args) {
    const out = new U(4 * args.length),
      v = new DataView(out.buffer);
    args.forEach((x, i) => v.setUint32(i * 4, x, true));
    return out;
  }
  const asBytes = (x) => U.from(x, (c) => c.charCodeAt(0));
  const string = (x) => String.fromCharCode(...x);
  const b64 = (s) => asBytes(atob(s));
  const hex = (x) =>
    Array.from(x, (a) => a.toString(16).padStart(2, "0")).join("");
  const hash = async (x) => new U(await crypto.subtle.digest("SHA-256", x));
  const magic = utf.encode("eqglyph\u0001"),
    vocab = b64(config.vocab);
  const limit = 8192,
    pixels = 32_000_000,
    file = 24 * 1024 * 1024;
  const width = config.side,
    stride = width / 4,
    dim = width / 8;
  const words = config.bytes.map(atob),
    ranks = new Map(words.map((b, i) => [b, i]));
  // This is the native content split. Han is a single item even after a space.
  const token =
    /'(?:s|t|re|ve|m|ll|d)|\p{Script=Han}| ?(?:(?!\p{Script=Han})\p{L})+|\p{N}| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/giu;
  function bpe(text) {
    const answer = [];
    for (const [p] of text.matchAll(token)) {
      const raw = string(utf.encode(p));
      if (ranks.has(raw)) {
        answer.push(ranks.get(raw));
        continue;
      }
      let list = raw.split("");
      // Ranks are unique. Prefer the earliest occurrence at a tied rank.
      while (list.length > 1) {
        let rank = Infinity,
          pos = -1;
        for (let j = 1; j < list.length; j++) {
          const r = ranks.get(list[j - 1] + list[j]);
          if (r < rank) {
            rank = r;
            pos = j;
          }
        }
        if (pos < 0) break;
        list.splice(pos - 1, 2, list[pos - 1] + list[pos]);
      }
      answer.push(...list.map((x) => ranks.get(x)));
    }
    requireThat(
      decode.decode(asBytes(answer.map((i) => words[i]).join(""))) === text,
      "Invalid UTF-8",
    );
    return answer;
  }
  async function transform(raw, decode, cap) {
    const codec = decode
      ? new DecompressionStream("deflate")
      : new CompressionStream("deflate");
    const reader = new Blob([raw]).stream().pipeThrough(codec).getReader();
    let n = 0;
    const parts = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      n += value.length;
      if (n > cap) {
        await reader.cancel();
        throw new Error("Oversized raster");
      }
      parts.push(value);
    }
    return concat(...parts);
  }
  const palette = await transform(
    b64(config.paint),
    true,
    256 * config.glyphs.length,
  );
  const scalar = new Map(Array.from(config.glyphs, (s, i) => [s, i]));
  requireThat(
    palette.length === scalar.size * 256 &&
      hex(await hash(palette)) === config.digest,
  );
  const reverse = new Set();
  for (let j = 0; j < palette.length; j += 256)
    reverse.add(string(palette.subarray(j, j + 256)));
  const digits = config.hex.map(b64);
  function paint(n) {
    let t = scalar.get(n);
    const rgba = new U(4096).fill(255);
    function grey(pos, g) {
      rgba.fill(g, 4 * pos, 4 * pos + 3);
    }
    if (t !== undefined) {
      for (let k = 0; k < 1024; k++)
        grey(k, 85 * ((palette[t * 256 + (k >> 2)] >> (6 - 2 * (k & 3))) & 3));
    } else {
      const cp = n.codePointAt(0);
      requireThat(
        (cp < 0xd800 || cp > 0xdfff) && n === String.fromCodePoint(cp),
        "Invalid character",
      );
      for (let k = 1; k < 31; k++)
        for (const l of [1, 30]) {
          grey(32 * k + l, 85);
          grey(32 * l + k, 85);
        }
      for (let j = 0; j < 6; j++) {
        const digit = digits[(cp >> (20 - 4 * j)) & 15],
          base = (5 + 12 * Math.floor(j / 3)) * 32 + 5 + (j % 3) * 8;
        for (let y = 0; y < 10; y++)
          for (let x = 0; x < 6; x++) grey(base + y * 32 + x, digit[y * 6 + x]);
      }
    }
    return { w: 32, h: 32, rgba, letter: n };
  }
  function isLetter(c) {
    if (c.w !== 32 || c.h !== 32) return false;
    const r = c.rgba,
      b = new U(256);
    for (let k = 0; k < 1024; k++) {
      let i = 4 * k,
        v = r[i];
      if (r[i + 3] !== 255 || v !== r[i + 1] || v !== r[i + 2] || v % 85)
        return false;
      b[k >> 2] |= (v / 85) << (6 - 2 * (k % 4));
    }
    if (reverse.has(string(b))) return true;
    if (r[4 * 33] !== 85) return false;
    let value = 0;
    for (let j = 0; j < 6; j++) {
      const base = (5 + 12 * Math.floor(j / 3)) * 32 + 5 + (j % 3) * 8;
      const d = digits.findIndex((digit) =>
        digit.every(
          (v, k) => r[4 * (base + 32 * Math.floor(k / 6) + (k % 6))] === v,
        ),
      );
      if (d < 0) return false;
      value = 16 * value + d;
    }
    return (
      value <= 0x10ffff &&
      (value < 0xd800 || value > 0xdfff) &&
      paint(String.fromCodePoint(value)).rgba.every((v, k) => r[k] === v)
    );
  }
  // Each factor is one Walsh row. Reconstruct without instantiating its product.
  const rows = Array.from({ length: width }, (_, i) => {
    const out = new U(dim);
    for (let j = 0; j < width; j++) {
      let x = i & j,
        v = 0;
      while (x) {
        v ^= 1;
        x &= x - 1;
      }
      out[j >> 3] |= v << (7 - (j % 8));
    }
    return out;
  });
  const inv = new Map(rows.map((value, i) => [string(value), i]));
  function readId(x, i) {
    const a = inv.get(string(x.subarray(i, i + dim))),
      b = inv.get(string(x.subarray(i + dim, i + stride)));
    requireThat(a !== undefined && b !== undefined, "Invalid factor row");
    return width * a + b;
  }
  async function stamp(c) {
    return hash(concat(little(c.w, c.h), c.rgba));
  }
  async function folio(digests) {
    return hash(concat(utf.encode("folio/1"), ...digests));
  }
  function inside(c) {
    return (
      Number.isInteger(c.w) &&
      Number.isInteger(c.h) &&
      c.w > 0 &&
      c.h > 0 &&
      Math.max(c.w, c.h) <= 16384
    );
  }
  async function pack(elements) {
    const pool = [],
      printed = [],
      table = new Map(),
      ids = [],
      digest = [],
      letters = new Map();
    let area = 0;
    const close = () => {
      ids.push(...bpe(printed.join("")));
      printed.length = 0;
    };
    for (const x of elements) {
      const scalar = typeof x === "string";
      const c = scalar ? paint(x) : x;
      area += c.w * c.h;
      requireThat(
        digest.length < limit &&
          inside(c) &&
          area <= pixels &&
          c.rgba.length === 4 * c.w * c.h,
        "Split this stream into shorter sections",
      );
      if (scalar) {
        if (!letters.has(x)) letters.set(x, await stamp(c));
        digest.push(letters.get(x));
        printed.push(x);
        continue;
      }
      close();
      requireThat(!isLetter(c), "Reserved spelling in the drawing bank");
      const id = await stamp(c),
        k = hex(id);
      digest.push(id);
      if (!table.has(k)) {
        table.set(k, table.size);
        pool.push({ c, id });
      }
      ids.push(config.first + table.get(k));
    }
    close();
    const codes = new U(ids.length * stride);
    ids.forEach((id, k) => {
      requireThat(
        id < words.length ||
          (id >= config.first && id < config.first + pool.length),
      );
      codes.set(rows[Math.floor(id / width)], k * stride);
      codes.set(rows[id % width], k * stride + dim);
    });
    const whole = await folio(digest),
      bank = await folio(pool.map((x) => x.id));
    const blocks = [
      magic,
      vocab,
      bank,
      whole,
      little(codes.length, pool.length),
      codes,
    ];
    let size = 112 + codes.length;
    for (const { c } of pool) {
      const deflated = await transform(c.rgba, false, c.w * c.h * 5 + 32);
      size += deflated.length + 8;
      requireThat(size <= file, "Packet exceeds 24 MiB");
      blocks.push(little(c.w + c.h * 65536, deflated.length), deflated);
    }
    return concat(...blocks);
  }
  async function open(value) {
    requireThat(
      value.length >= 112 && value.length <= file && value instanceof U,
    );
    const f = new DataView(value.buffer, value.byteOffset, value.byteLength);
    const match = (v, i) => v.every((b, k) => value[i + k] === b);
    requireThat(
      match(magic, 0) && match(vocab, 8),
      "Use a native EquiSymbol 1 file",
    );
    const n = f.getUint32(104, true),
      m = f.getUint32(108, true);
    requireThat(
      n % stride === 0 &&
        n <= 4 * limit * stride &&
        m <= limit &&
        112 + n <= value.length,
    );
    const bank = [],
      used = new Set(),
      ids = [];
    let at = 112 + n,
      left = pixels;
    for (let j = 0; j < m; j++) {
      requireThat(at + 8 <= value.length);
      const w = f.getUint16(at, true),
        h = f.getUint16(at + 2, true),
        len = f.getUint32(at + 4, true);
      at += 8;
      left -= w * h;
      requireThat(
        inside({ w, h }) &&
          left >= 0 &&
          len <= 5 * w * h + 32 &&
          at + len <= value.length,
      );
      const rgba = await transform(
        value.subarray(at, at + len),
        true,
        w * h * 4,
      );
      at += len;
      const c = { w, h, rgba };
      requireThat(rgba.length === 4 * w * h && !isLetter(c));
      const id = await stamp(c);
      c.sha = hex(id);
      requireThat(!used.has(c.sha));
      used.add(c.sha);
      ids.push(id);
      bank.push(c);
    }
    requireThat(at === value.length && match(await folio(ids), 40));
    let area = 0,
      expected = 0;
    const cells = [],
      address = [],
      pending = [],
      seen = new Map();
    const push = (c) => {
      area += c.w * c.h;
      requireThat(
        cells.length < limit && area <= pixels,
        "Split this stream into shorter sections",
      );
      cells.push(c);
    };
    async function end() {
      if (!pending.length) return;
      const phrase = decode.decode(
        asBytes(pending.map((v) => words[v]).join("")),
      );
      const letters = Array.from(phrase);
      requireThat(letters.length + cells.length <= limit);
      const canonical = bpe(phrase);
      requireThat(
        canonical.length === pending.length &&
          canonical.every((v, i) => v === pending[i]),
        "Noncanonical word boundaries",
      );
      for (const n of letters) {
        if (!seen.has(n)) {
          const c = paint(n);
          c.sha = hex(await stamp(c));
          seen.set(n, c);
        }
        push(seen.get(n));
      }
      pending.length = 0;
    }
    for (let i = 112; i < 112 + n; i += stride) {
      const id = readId(value, i);
      address.push(id);
      if (id < words.length) {
        pending.push(id);
        continue;
      }
      await end();
      const index = id - config.first;
      requireThat(index >= 0 && index <= expected && index < bank.length);
      if (index === expected) expected++;
      push(bank[index]);
    }
    await end();
    requireThat(expected === m);
    const names = new Map();
    for (const c of cells)
      if (!names.has(c.sha))
        names.set(
          c.sha,
          U.from(c.sha.match(/../g), (v) => parseInt(v, 16)),
        );
    const fingerprint = await folio(cells.map((c) => names.get(c.sha)));
    requireThat(match(fingerprint, 72), "Different visual stream");
    return { cells, bank, addresses: address, sha: hex(fingerprint) };
  }
  return { open, pack, paint, bpe, hex, b64 };
}

export { loadCarrier };
