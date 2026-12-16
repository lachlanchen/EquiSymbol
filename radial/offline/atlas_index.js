// Exact visual correspondence between two print inventories. The index is a
// filter only. A positive look-up always checks the complete two-bit cell.
"use strict";
const AtlasIndex = (() => {
  const P = 256,
    Q = 1024;
  const little = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  function check(ok, why) {
    if (!ok) throw Error(why);
  }
  function index(values, stride) {
    const n = values.length / stride;
    let m = 4;
    while (m < 2 * n) m *= 2;
    const chains = new Int32Array(n),
      ends = new Int32Array(m);
    let keys = 0,
      collisions = 0;
    // Do not use an expanded character key as a tie breaker.
    function run(source, off, insert) {
      let v = 2166136261;
      for (let k = off; k < off + stride; k++)
        v = Math.imul(v ^ source[k], 16777619);
      const place = (v ^ (v >>> 16)) & (m - 1);
      search: for (let t = ends[place] - 1; t >= 0; t = chains[t] - 1) {
        const j = t * stride;
        for (let i = 0; i < stride; i++)
          if (source[off + i] !== values[j + i]) continue search;
        return t;
      }
      if (insert < 0) return -1;
      if (ends[place]) collisions++;
      chains[insert] = ends[place];
      ends[place] = insert + 1;
      keys++;
      return insert;
    }
    const ids = new Int32Array(n);
    for (let j = 0; j < n; j++) ids[j] = run(values, j * stride, j);
    return {
      find: (cell) => run(cell, 0, -1),
      ids,
      keys,
      collisions,
      bytes: chains.byteLength + ends.byteLength,
    };
  }
  function checkShape(g) {
    const { width: w, height: h, rgba: a } = g;
    check(
      Number.isInteger(w) &&
        Number.isInteger(h) &&
        Math.min(w, h) > 0 &&
        Math.max(w, h) <= 128 &&
        (a instanceof Uint8Array || a instanceof Uint8ClampedArray) &&
        a.length === 4 * w * h,
      "Malformed picture",
    );
  }
  function compress(cell, buf, off = 0) {
    if (cell.width !== 32 || cell.height !== 32) return false;
    const a = cell.rgba;
    let v = 0;
    if (little && !(a.byteOffset & 3)) {
      const plane = new Uint32Array(a.buffer, a.byteOffset, Q);
      for (let k = 0; k < Q; k++) {
        const color = plane[k];
        let code;
        if (color === 0xffffffff) code = 3;
        else if (color === 0xff000000) code = 0;
        else if (color === 0xff555555) code = 1;
        else if (color === 0xffaaaaaa) code = 2;
        else return false;
        v = (v << 2) | code;
        if ((k & 3) === 3) buf[off + (k >> 2)] = v;
      }
    } else {
      for (let k = 0; k < Q; k++) {
        const pos = k * 4,
          c = a[pos];
        if (
          c % 85 !== 0 ||
          c !== a[pos + 1] ||
          c !== a[pos + 2] ||
          a[pos + 3] !== 255
        )
          return false;
        v = (v << 2) | (c / 85);
        if ((k & 3) === 3) buf[off + (k >> 2)] = v;
      }
    }
    return true;
  }
  function reader(lut, find, tiles, stats) {
    function read(question) {
      check(
        Array.isArray(question) &&
          question.length > 0 &&
          question.length <= 320,
        "Use 1 to 320 glyphs",
      );
      const cells = [],
        routes = [],
        buf = new Uint8Array(P);
      for (const cell of question) {
        checkShape(cell);
        const id = compress(cell, buf) ? find(buf) : -1;
        const r = id < 0 ? -1 : lut[id];
        if (r < 0) {
          const { width, height } = cell;
          cells.push({ width, height, rgba: new Uint8Array(cell.rgba) });
          routes.push(r === -2 ? "ambiguous" : "unlisted");
          continue;
        }
        const offset = r * Q,
          rgba = new Uint8Array(4 * Q);
        let changed = false;
        if (little) {
          const words = new Uint32Array(rgba.buffer);
          for (let k = 0; k < Q; k++) {
            const x = 255 - tiles[offset + k];
            if (x !== cell.rgba[k * 4]) changed = true;
            words[k] = 0xff000000 + x * 0x010101;
          }
        } else
          for (let k = 0; k < Q; k++) {
            const i = 4 * k,
              x = 255 - tiles[offset + k];
            if (x !== cell.rgba[i]) changed = true;
            rgba[i] = rgba[i + 1] = rgba[i + 2] = x;
            rgba[i + 3] = 255;
          }
        routes.push(changed ? "converted" : "identical");
        cells.push({ width: 32, height: 32, rgba });
      }
      return { cells, routes };
    }
    function table() {
      const result = new Uint8Array(lut.length * 4),
        view = new DataView(result.buffer);
      for (let j = 0; j < lut.length; j++) view.setInt32(4 * j, lut[j], true);
      return result;
    }
    return Object.freeze({ stats: Object.freeze(stats), read, table });
  }
  function compile(alphabet, packed, names, ink, draw) {
    check(
      typeof alphabet === "string" &&
        typeof names === "string" &&
        typeof draw === "function",
      "Expected two print inventories",
    );
    const a = Array.from(alphabet),
      b = Array.from(names);
    const positions = new Map(a.map((c, j) => [c, j]));
    check(
      positions.size === a.length &&
        b.length === new Set(b).size &&
        a.length > 0 &&
        b.length > 0 &&
        a.length <= 131072 &&
        b.length <= 131072 &&
        packed instanceof Uint8Array &&
        packed.length === a.length * P &&
        ink instanceof Uint8Array &&
        ink.length === b.length * Q,
      "Invalid press",
    );
    const extra = b.filter((c) => !positions.has(c));
    const n = a.length + extra.length,
      all = new Uint8Array(n * P),
      tiles = new Uint8Array(ink);
    all.set(packed);
    for (let i = 0; i < extra.length; i++) {
      const j = i + a.length,
        cell = draw(extra[i]);
      checkShape(cell);
      check(compress(cell, all, j * P), "Expected two-bit fallback");
      positions.set(extra[i], j);
    }
    const src = index(all, P),
      dst = index(tiles, Q),
      lut = new Int32Array(n).fill(-1);
    for (let j = 0; j < b.length; j++) {
      const id = src.ids[positions.get(b[j])];
      const prior = lut[id];
      lut[id] = prior === -1 || prior === dst.ids[j] ? dst.ids[j] : -2;
    }
    let unlisted = 0,
      ambiguous = 0,
      overlap = 0,
      resolved = 0;
    for (let i = 0; i < n; i++) {
      const id = src.ids[i];
      if (i >= a.length && id < a.length) overlap++;
      const r = (lut[i] = lut[id]);
      if (r === -1) unlisted++;
      else if (r === -2) ambiguous++;
      else resolved++;
    }
    // draw, the inventories and the temporary reverse index are discarded.
    return reader(lut, src.find, tiles, {
      normal: a.length,
      extra: extra.length,
      sourceKeys: src.keys,
      destination: b.length,
      destinationKeys: dst.keys,
      overlap,
      resolved,
      unlisted,
      ambiguous,
      occupiedBucketInsertions: src.collisions,
      indexBytes: src.bytes + lut.byteLength,
      sourceBytes: all.byteLength,
      destinationBytes: tiles.byteLength,
    });
  }
  return Object.freeze({ compile });
})();
if (typeof module !== "undefined") module.exports = AtlasIndex;
