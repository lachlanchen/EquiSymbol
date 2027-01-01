// The byte alphabet belongs to exchange. The reader only receives the
// physical index of a recognized glyph, or 95 for a literal picture.
function glyphPackets(spec, atlas) {
  const encoder = new TextEncoder(),
    decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }),
    string = (arr) => String.fromCharCode(...arr),
    digest = async (b) =>
      new Uint8Array(await crypto.subtle.digest("SHA-256", b)),
    hex = (b) => Array.from(b, (v) => v.toString(16).padStart(2, "0")).join("");
  const ok = (t) => {
    if (!t)
      throw Error(
        "Invalid or damaged glyph stream. Check the file or its token addresses.",
      );
  };
  function join(items) {
    const buf = new Uint8Array(items.reduce((n, v) => n + v.length, 0));
    let cursor = 0;
    for (const v of items) {
      buf.set(v, cursor);
      cursor += v.length;
    }
    return buf;
  }
  const vocab = Uint8Array.from(spec.vocab.match(/../g), (x) =>
    parseInt(x, 16),
  );
  const dim = (a, b) => new Uint8Array(new Uint32Array([a, b]).buffer);
  const symbols = Array.from(spec.tiles),
    alphabet = Array.from(spec.alphabet);
  const known = new Map(symbols.map((x, i) => [x, i]));
  const imageOrder = new Map(alphabet.map((x, i) => [x, i]));
  const imageKey = (ch) => imageOrder.get(ch) ?? 95;
  const seen = new Map(),
    byPixels = new Map();
  ok(atlas.length === symbols.length * 256);
  for (let i = 0; i < symbols.length; i++) {
    byPixels.set(string(atlas.subarray(256 * i, 256 * (i + 1))), symbols[i]);
  }
  ok(byPixels.size === symbols.length);
  // Canonical hex frames preserve scalar values outside the type atlas.
  // They supply no identity evidence to visual attention.
  const face = [
    [7, 5, 5, 5, 7],
    [2, 6, 2, 2, 7],
    [7, 1, 7, 4, 7],
    [7, 1, 7, 1, 7],
    [5, 5, 7, 1, 1],
    [7, 4, 7, 1, 7],
    [7, 4, 7, 5, 7],
    [7, 1, 2, 2, 2],
    [7, 5, 7, 5, 7],
    [7, 5, 7, 1, 7],
    [2, 5, 7, 5, 5],
    [6, 5, 6, 5, 6],
    [7, 4, 4, 4, 7],
    [6, 5, 5, 5, 6],
    [7, 4, 7, 4, 7],
    [7, 4, 7, 4, 4],
  ];
  function packed(ch) {
    const i = known.get(ch);
    if (i !== undefined) return atlas.subarray(256 * i, 256 * (i + 1));
    const u = ch.codePointAt(0);
    ok(Array.from(ch).length === 1 && !(u >= 0xd800 && u <= 0xdfff));
    const target = new Uint8Array(256).fill(255);
    const dot = (x, y, q) => {
      target[y * 8 + (x >>> 2)] &= ~((3 - q) << (6 - 2 * (x % 4)));
    };
    for (let k = 1; k < 31; k++) {
      dot(k, 1, 1);
      dot(k, 30, 1);
      dot(1, k, 1);
      dot(30, k, 1);
    }
    for (let k = 0; k < 6; k++) {
      const shape = face[(u >>> (20 - 4 * k)) & 15];
      for (let y = 0; y < 10; y++)
        for (let x = 0; x < 6; x++) {
          if (shape[y >> 1] & (4 >> (x >> 1)))
            dot([5, 13, 21][k % 3] + x, (k < 3 ? 5 : 17) + y, 0);
        }
    }
    return target;
  }
  function cell(ch) {
    if (seen.has(ch)) return seen.get(ch);
    const a = packed(ch),
      data = new Uint8Array(4096).fill(255);
    for (let k = 0; k < 1024; k++) {
      const q = 85 * ((a[k >> 2] >>> (6 - 2 * (k % 4))) & 3);
      data[4 * k] = data[4 * k + 1] = data[4 * k + 2] = q;
    }
    const out = { w: 32, h: 32, data };
    if (seen.size >= 1024) seen.clear();
    seen.set(ch, out);
    return out;
  }
  function name({ w, h, data }) {
    if (w !== 32 || h !== 32 || data.length !== 4096) return null;
    const raw = new Uint8Array(256);
    for (let i = 0; i < 1024; i++) {
      let x = data[4 * i];
      if (
        data[4 * i + 3] !== 255 ||
        x !== data[4 * i + 1] ||
        x !== data[4 * i + 2] ||
        x % 85
      )
        return null;
      raw[i >> 2] |= (x / 85) << (6 - 2 * (i % 4));
    }
    const key = string(raw);
    if (byPixels.has(key)) return byPixels.get(key);
    if (data[4 * 33] !== 85) return null;
    let n = 0;
    for (let k = 0; k < 6; k++) {
      let rows = [];
      for (let y = 0; y < 5; y++) {
        let z = 0;
        for (let x = 0; x < 3; x++) {
          let i = 32 * ((k < 3 ? 5 : 17) + 2 * y) + [5, 13, 21][k % 3] + 2 * x;
          z = 2 * z + Number(data[4 * i] === 0);
        }
        rows.push(z);
      }
      const p = face.findIndex((v) => rows.every((n, j) => n === v[j]));
      if (p < 0) return null;
      n = 16 * n + p;
    }
    if (n > 0x10ffff || (n >= 0xd800 && n <= 0xdfff)) return null;
    const ch = String.fromCodePoint(n);
    return string(packed(ch)) === key ? ch : null;
  }
  const tokens = spec.tokens.map((t) => atob(t));
  const rank = new Map(tokens.map((w, i) => [w, i]));
  function split(word) {
    const raw = string(encoder.encode(word));
    if (rank.has(raw)) return [rank.get(raw)];
    const parts = raw.split("");
    while (parts.length > 1) {
      let best = Infinity,
        p = -1;
      for (let i = 0; i < parts.length - 1; i++) {
        const z = rank.get(parts[i] + parts[i + 1]);
        if (z < best) {
          best = z;
          p = i;
        }
      }
      if (p < 0) break;
      parts.splice(p, 2, parts[p] + parts[p + 1]);
    }
    return parts.map((v) => rank.get(v));
  }
  function encode(s) {
    const parts =
      s.match(
        /'s|'t|'re|'ve|'m|'ll|'d|\p{Script=Han}| ?(?:(?!\p{Script=Han})\p{L})+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/giu,
      ) ?? [];
    ok(parts.join("") === s);
    return parts.flatMap(split);
  }
  function decode(ids, limit) {
    ok(Array.isArray(ids) && ids.length > 0 && ids.length <= 4 * limit);
    let raw = "";
    for (const i of ids) {
      ok(Number.isInteger(i) && i >= 0 && i < tokens.length);
      raw += tokens[i];
      ok(raw.length <= 4 * limit);
    }
    const text = decoder.decode(Uint8Array.from(raw, (x) => x.charCodeAt(0)));
    ok(Array.from(text).length <= limit && encode(text).join() === ids.join());
    return text;
  }
  const hash = ({ w, h, data }) => digest(join([dim(w, h), data]));
  const folio = (hashes) =>
    digest(join([encoder.encode("folio/1"), ...hashes]));
  const side = 256,
    len = 32;
  const wire = Array.from({ length: side }, (_, i) => {
    const row = new Uint8Array(len);
    for (let j = 0; j < side; j++) {
      let a = i & j;
      a ^= a >> 4;
      a ^= a >> 2;
      a ^= a >> 1;
      row[j >> 3] |= (a & 1) << (7 - (j % 8));
    }
    return row;
  });
  const lookup = new Map(wire.map((r, i) => [hex(r), i]));
  function address(data, cursor) {
    const hi = lookup.get(hex(data.subarray(cursor, cursor + len)));
    const lo = lookup.get(hex(data.subarray(cursor + len, cursor + 2 * len)));
    ok(hi !== undefined && lo !== undefined);
    return hi * side + lo;
  }
  async function zip(g) {
    const z = await new Response(
      new Blob([g.data]).stream().pipeThrough(new CompressionStream("deflate")),
    ).arrayBuffer();
    ok(
      g.w > 0 &&
        g.h > 0 &&
        Math.max(g.w, g.h) <= 16384 &&
        g.data.length === g.w * g.h * 4,
    );
    return join([
      new Uint8Array(new Uint16Array([g.w, g.h]).buffer),
      new Uint8Array(new Uint32Array([z.byteLength]).buffer),
      new Uint8Array(z),
    ]);
  }
  async function unzip(z, w, h) {
    ok(w > 0 && h > 0 && w * h <= 4e6);
    const data = new Uint8Array(w * h * 4),
      reader = new Blob([z])
        .stream()
        .pipeThrough(new DecompressionStream("deflate"))
        .getReader();
    let n = 0;
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        ok(n + value.length <= data.length);
        data.set(value, n);
        n += value.length;
      }
    } finally {
      await reader.cancel();
    }
    ok(n === data.length);
    return { w, h, data };
  }

  async function pieces(items, func) {
    const out = [];
    for (let i = 0; i < items.length; i += 16)
      out.push(...(await Promise.all(items.slice(i, i + 16).map(func))));
    return out;
  }
  async function pack(cells) {
    ok(cells.length >= 1 && cells.length <= 4096);
    const hashes = await Promise.all(cells.map(hash));
    const ids = [],
      order = [],
      pool = [],
      objects = new Map();
    let fixed = "",
      pixels = 0;
    function close() {
      if (fixed) ids.push(...encode(fixed));
      fixed = "";
    }
    for (let i = 0; i < cells.length; i++) {
      const look = name(cells[i]);
      if (look !== null) {
        fixed += look;
        continue;
      }
      close();
      const key = hex(hashes[i]);
      pixels += cells[i].w * cells[i].h;
      ok(pixels <= 16e6);
      if (!objects.has(key)) {
        objects.set(key, objects.size);
        pool.push(cells[i]);
        order.push(hashes[i]);
      }
      ids.push(spec.start + objects.get(key));
    }
    close();
    const codes = join(ids.flatMap((id) => [wire[id >> 8], wire[id % 256]]));
    const root = await folio(hashes);
    const head = join([
      encoder.encode("eqglyph\x01"),
      vocab,
      await folio(order),
      root,
      dim(codes.length, pool.length),
    ]);
    const data = join([head, codes, ...(await pieces(pool, zip))]);
    return { ids, data, objects: pool.length, pixels: hex(root) };
  }
  async function unpack(buffer, limit = 4096) {
    const d = new DataView(buffer),
      a = new Uint8Array(buffer);
    ok(
      a.length >= 112 &&
        a.length <= 40e6 &&
        hex(a.subarray(0, 8)) === "6571676c79706801" &&
        hex(a.subarray(8, 40)) === spec.vocab,
    );
    const size = d.getUint32(104, true),
      n = d.getUint32(108, true);
    ok(
      size > 0 &&
        size % 64 === 0 &&
        size <= limit * 4 * 64 &&
        n <= limit &&
        112 + size <= a.length,
    );
    const parts = [];
    let total = 0,
      i = 112 + size;
    for (let k = 0; k < n; k++) {
      ok(i + 8 <= a.length);
      const w = d.getUint16(i, true),
        h = d.getUint16(i + 2, true),
        bytes = d.getUint32(i + 4, true);
      i += 8;
      total += w * h;
      ok(
        w > 0 &&
          h > 0 &&
          Math.max(w, h) <= 16384 &&
          w * h <= 4e6 &&
          total <= 16e6 &&
          bytes > 0 &&
          bytes <= 5 * w * h + 32 &&
          i + bytes <= a.length,
      );
      parts.push([a.subarray(i, i + bytes), w, h]);
      i += bytes;
    }
    ok(i === a.length);
    const pool = await pieces(parts, (x) => unzip(...x)),
      order = await Promise.all(pool.map(hash));
    ok(
      pool.every((g) => name(g) === null) && new Set(order.map(hex)).size === n,
    );
    ok(hex(await folio(order)) === hex(a.subarray(40, 72)));
    const cells = [],
      keys = [];
    let ids = [],
      next = 0;
    total = 0;
    function close() {
      if (!ids.length) return;
      for (const ch of decode(ids, limit - cells.length)) {
        cells.push(cell(ch));
        keys.push(imageKey(ch));
      }
      ids = [];
    }
    for (let p = 112; p < 112 + size; p += 64) {
      const id = address(a, p);
      if (id < spec.start) {
        ids.push(id);
        continue;
      }
      close();
      const k = id - spec.start;
      ok(k <= next && k < n);
      if (k === next) next++;
      total += pool[k].w * pool[k].h;
      ok(total <= 16e6 && cells.length < limit);
      cells.push(pool[k]);
      keys.push(95);
    }
    close();
    ok(n === next && cells.length > 0 && cells.length <= limit);
    const id = hex(await folio(await Promise.all(cells.map(hash))));
    ok(id === hex(a.subarray(72, 104)));
    return { keys, cells, pixels: id };
  }
  async function pair(original, reading) {
    const header = new Uint8Array(16);
    header.set(encoder.encode("eqread01"));
    const lengths = new DataView(header.buffer);
    lengths.setUint32(8, original.length);
    lengths.setUint32(12, reading.length);
    ok(
      original.length &&
        reading.length &&
        original.length + reading.length + 48 <= 16 << 20,
    );
    const payload = join([header, original, reading]);
    return join([payload, await digest(payload)]);
  }
  async function divide(buffer, limit = 4096) {
    const bytes = new Uint8Array(buffer);
    ok(
      bytes.length > 48 &&
        bytes.length <= 16 << 20 &&
        decoder.decode(bytes.subarray(0, 8)) === "eqread01",
    );
    const d = new DataView(buffer),
      a = d.getUint32(8),
      b = d.getUint32(12);
    ok(
      a > 0 &&
        b > 0 &&
        a + b + 48 === bytes.length &&
        hex(await digest(bytes.subarray(0, -32))) === hex(bytes.subarray(-32)),
    );
    const original = await unpack(buffer.slice(16, 16 + a), limit);
    const reading = await unpack(buffer.slice(16 + a, -32), limit);
    ok(original.cells.length === reading.cells.length);
    return { original, reading };
  }
  return {
    name,
    cell,
    encode,
    decode,
    pack,
    unpack,
    pair,
    divide,
    imageKey,
    frame: spec.frame,
    alphabet,
  };
}
