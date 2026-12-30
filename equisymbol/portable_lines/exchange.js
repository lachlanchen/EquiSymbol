// EquiSymbol's native eqglyph/1 wire. Only after choosing the address do we
// serialize its visible marks. Preserve anonymous pixels in a separate bank.
function glyphExchange(spec) {
  const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const encoder = new TextEncoder(),
    digest = async (b) =>
      new Uint8Array(await crypto.subtle.digest("SHA-256", b));
  const hex = (b) =>
    Array.from(b, (v) => v.toString(16).padStart(2, "0")).join("");
  function join(items) {
    const a = new Uint8Array(items.reduce((s, x) => s + x.length, 0));
    let p = 0;
    for (const i of items) {
      a.set(i, p);
      p += i.length;
    }
    return a;
  }
  const dim = (w, h) => new Uint8Array(new Uint32Array([w, h]).buffer);
  const cellHash = (g) => digest(join([dim(g.w, g.h), g.data]));
  const folio = (hashes) =>
    digest(join([encoder.encode("folio/1"), ...hashes]));
  const ok = (t) => {
    if (!t)
      throw Error(
        "Invalid or unsupported EQG. Use a matching English glyph stream or the full reader.",
      );
  };
  const tex = bytes(spec.rgba);
  const alphabet = Array.from(spec.alphabet, (_, j) => ({
    w: 32,
    h: 32,
    data: tex.subarray(j * 4096, (j + 1) * 4096),
  }));
  const keyByMark = new Map(Array.from(spec.alphabet, (c, i) => [c, i]));
  const rank = new Map(
    Object.entries(spec.tokens).map(([k, v]) => [v, Number(k)]),
  );
  const knownHashes = Promise.all(alphabet.map((g) => cellHash(g))).then(
    (h) => new Map(h.map((b, i) => [hex(b), i])),
  );
  function split(word) {
    if (rank.has(word)) return [rank.get(word)];
    let a = Array.from(word);
    for (;;) {
      let best = Infinity,
        p = -1;
      for (let i = 0; i < a.length - 1; i++) {
        const k = rank.get(a[i] + a[i + 1]);
        if (k < best) {
          best = k;
          p = i;
        }
      }
      if (p < 0) break;
      a.splice(p, 2, a[p] + a[p + 1]);
    }
    return a.map((w) => rank.get(w));
  }
  function encode(s) {
    const pieces =
      s.match(
        /'s|'t|'re|'ve|'m|'ll|'d| ?[a-z]+|[0-9]| ?[^ a-z0-9]+| +(?![^ ])| +/gi,
      ) ?? [];
    return pieces.flatMap(split);
  }
  const side = spec.side,
    len = side / 8;
  ok(side === 256);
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
        Math.max(g.w, g.h) <= 65535 &&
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
  async function pack(cells) {
    ok(cells.length > 0 && cells.length <= 4096);
    const hashes = await Promise.all(cells.map(cellHash));
    const keys = await knownHashes;
    let fixed = "",
      ids = [],
      order = [],
      codes = new Map(),
      pool = [];
    function close() {
      if (fixed) ids.push(...encode(fixed));
      fixed = "";
    }
    for (let i = 0; i < cells.length; i++) {
      const key = hex(hashes[i]);
      if (keys.has(key)) {
        fixed += spec.alphabet[keys.get(key)];
        continue;
      }
      close();
      if (!codes.has(key)) {
        codes.set(key, codes.size);
        order.push(hashes[i]);
        pool.push(cells[i]);
      }
      ids.push(spec.start + codes.get(key));
    }
    close();
    const payload = join(ids.flatMap((k) => [wire[k >> 8], wire[k % 256]]));
    const header = join([
      encoder.encode("eqglyph\x01"),
      Uint8Array.from(spec.vocab.match(/../g), (x) => parseInt(x, 16)),
      await folio(order),
      await folio(hashes),
      dim(payload.length, order.length),
    ]);
    const bank = [];
    for (const g of pool) bank.push(await zip(g));
    return {
      data: join([header, payload, ...bank]),
      ids,
      objects: pool.length,
    };
  }
  async function unpack(buffer, limit) {
    const v = new DataView(buffer),
      data = new Uint8Array(buffer);
    ok(
      v.byteLength >= 112 &&
        v.byteLength <= 40e6 &&
        hex(data.slice(0, 8)) === "6571676c79706801" &&
        hex(data.slice(8, 40)) === spec.vocab,
    );
    const n = v.getUint32(104, true),
      m = v.getUint32(108, true);
    ok(
      n > 0 &&
        n % (len * 2) === 0 &&
        n <= limit * 2 * len &&
        m <= limit &&
        112 + n <= v.byteLength,
    );
    let cursor = n + 112;
    let source = [],
      order = [],
      seen = new Set(),
      pixels = 0;
    const known = await knownHashes;
    for (let i = 0; i < m; i++) {
      ok(cursor + 8 <= v.byteLength);
      const w = v.getUint16(cursor, true),
        h = v.getUint16(cursor + 2, true),
        k = v.getUint32(cursor + 4, true);
      cursor += 8;
      pixels += w * h;
      ok(k > 0 && cursor + k <= v.byteLength && pixels <= 8e6);
      const g = await unzip(data.subarray(cursor, cursor + k), w, h);
      const hash = await cellHash(g),
        key = hex(hash);
      ok(!known.has(key) && !seen.has(key));
      seen.add(key);
      cursor += k;
      source.push(g);
      order.push(hash);
    }
    ok(
      cursor === v.byteLength &&
        hex(await folio(order)) === hex(data.subarray(40, 72)),
    );
    let cells = [],
      keys = [],
      pending = [],
      s = "",
      next = 0;
    pixels = 0;
    function close() {
      if (s) {
        ok(encode(s).join() === pending.join());
        for (const c of s) {
          const k = keyByMark.get(c);
          ok(k !== undefined);
          cells.push(alphabet[k]);
          keys.push(k);
        }
        s = "";
        pending = [];
      }
    }
    for (let i = 112; i < 112 + n; i += len * 2) {
      const id = address(data, i);
      if (id < spec.start) {
        const word = spec.tokens[id];
        ok(
          typeof word === "string" &&
            keys.length + s.length + word.length <= limit,
        );
        pending.push(id);
        s += word;
      } else {
        close();
        const k = id - spec.start;
        ok(k <= next && k < m);
        if (k === next) next++;
        pixels += source[k].w * source[k].h;
        ok(pixels <= 8e6);
        keys.push(95);
        cells.push(source[k]);
      }
    }
    close();
    ok(next === m && keys.length > 0 && keys.length <= limit);
    ok(
      hex(await folio(await Promise.all(cells.map(cellHash)))) ===
        hex(data.slice(72, 104)),
    );
    return { keys, cells };
  }
  return { pack, unpack, alphabet, encode };
}
