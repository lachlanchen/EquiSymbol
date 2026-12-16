// Between two printing inventories. Once compiled the lookup sees only pixels.
"use strict";
const AtlasBridge = (() => {
  function check(value, message) {
    if (!value) throw new Error(message);
  }

  // The writer uses two bits per luminance sample. This key is exact,
  // including transparency: a rough match cannot replace an unknown sign.
  function pressKey(g) {
    const { width, height, rgba } = g;
    check(
      Number.isInteger(width) &&
        Number.isInteger(height) &&
        width > 0 &&
        height > 0 &&
        width <= 128 &&
        height <= 128 &&
        (rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray) &&
        rgba.length === 4 * width * height,
      "Malformed picture",
    );
    if (width !== 32 || height !== 32) return null;
    const packed = new Uint8Array(256);
    for (let j = 0; j < 1024; j++) {
      const i = 4 * j,
        a = rgba[i];
      if (
        a !== rgba[i + 1] ||
        a !== rgba[i + 2] ||
        rgba[i + 3] !== 255 ||
        a % 85
      )
        return null;
      packed[j >> 2] |= (a / 85) << (6 - 2 * (j & 3));
    }
    return String.fromCharCode(...packed);
  }

  function compile(alphabet, packed, names, tiles) {
    const left = Array.from(alphabet),
      right = Array.from(names);
    check(
      typeof alphabet === "string" &&
        typeof names === "string" &&
        left.length === new Set(left).size &&
        right.length === new Set(right).size &&
        left.length > 0 &&
        right.length > 0 &&
        left.length <= 131072 &&
        right.length <= 131072 &&
        packed instanceof Uint8Array &&
        packed.length === 256 * left.length &&
        tiles instanceof Uint8Array &&
        tiles.length === 1024 * right.length,
      "Incorrect printing inventory",
    );
    const key = (i) =>
      String.fromCharCode(...packed.subarray(256 * i, 256 * i + 256));
    const book = new Map(),
      copies = new Map();
    right.forEach((c, i) => {
      const ink = String.fromCharCode(
        ...tiles.subarray(1024 * i, 1024 * i + 1024),
      );
      if (!copies.has(ink)) copies.set(ink, i);
      book.set(c, copies.get(ink));
    });
    const classes = new Map();
    for (let i = 0; i < left.length; i++) {
      const k = key(i);
      if (!classes.has(k)) classes.set(k, { total: 0, images: new Map() });
      const row = classes.get(k);
      row.total++;
      const j = book.get(left[i]);
      if (j !== undefined) row.images.set(j, 1 + (row.images.get(j) || 0));
    }
    // A deterministic conversion can get at most max_j n(k,j) right
    // within a class. Ambiguity causes abstention even on an unequal vote.
    const stats = {
      left: left.length,
      right: right.length,
      leftKeys: classes.size,
      rightKeys: copies.size,
      common: 0,
      commonKeys: 0,
      unlisted: 0,
      ambiguous: 0,
      aliased: 0,
      conflictingCodes: 0,
      resolved: 0,
      ceiling: 0,
      unpairedAliases: 0,
    };
    const map = new Map(),
      pictures = new Map();
    for (const [k, r] of classes) {
      if (r.total > 1) stats.aliased++;
      const h = r.images;
      if (!h.size) {
        stats.unlisted++;
        continue;
      }
      const n = Array.from(h.values()).reduce((s, m) => s + m, 0);
      stats.common += n;
      stats.commonKeys++;
      stats.unpairedAliases += r.total - n;
      stats.ceiling += Array.from(h.values()).reduce(
        (a, b) => Math.max(a, b),
        0,
      );
      if (h.size > 1) {
        stats.ambiguous++;
        stats.conflictingCodes += n;
        map.set(k, -2);
        continue;
      }
      const j = h.keys().next().value;
      if (!pictures.has(j))
        pictures.set(
          j,
          new Uint8Array(tiles.subarray(j * 1024, j * 1024 + 1024)),
        );
      map.set(k, j);
      stats.resolved += n;
    }
    // The audit records destination image indices only in inventory order.
    const table = new Uint8Array(4 * left.length);
    const view = new DataView(table.buffer);
    for (let i = 0; i < left.length; i++)
      view.setInt32(4 * i, map.get(key(i)) ?? -1, true);
    function read(question) {
      check(
        Array.isArray(question) &&
          question.length > 0 &&
          question.length <= 320,
        "Use 1 to 320 glyphs",
      );
      const cells = [],
        routes = [];
      for (const g of question) {
        const j = map.get(pressKey(g));
        if (j === undefined || j < 0) {
          routes.push(j === undefined ? "unlisted" : "ambiguous");
          cells.push({
            width: g.width,
            height: g.height,
            rgba: new Uint8Array(g.rgba),
          });
        } else {
          const rgba = new Uint8Array(4096),
            ink = pictures.get(j);
          let changed = false;
          for (let i = 0; i < 1024; i++) {
            const a = 255 - ink[i];
            changed ||= a !== g.rgba[4 * i];
            rgba.fill(a, 4 * i, 4 * i + 3);
            rgba[4 * i + 3] = 255;
          }
          cells.push({ width: 32, height: 32, rgba });
          routes.push(changed ? "converted" : "identical");
        }
      }
      return { cells, routes };
    }
    return Object.freeze({
      read,
      stats: Object.freeze(stats),
      table: () => table.slice(),
    });
  }
  return Object.freeze({ compile });
})();
if (typeof module !== "undefined") module.exports = AtlasBridge;
