// Text, token bytes and raw photographs meet at an ordered list of RGBA
// rectangles. Spelling is a separate optional projection of a source address.
const PocketInput = (() => {
  "use strict";
  const encoder = new TextEncoder(),
    decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
  const segmenter = new Intl.Segmenter("und", { granularity: "grapheme" });
  const { rgba, crop, paint } = PocketFrame;
  function check(ok, message) {
    if (!ok) throw new Error(message);
  }
  function valid(text) {
    check(
      typeof text === "string" &&
        text.length > 0 &&
        text.length <= 8192 &&
        Array.from(text).length <= 4096 &&
        !text.includes("\0"),
      "Enter nonempty text up to 4,096 characters",
    );
    check(decoder.decode(encoder.encode(text)) === text, "Expected valid Unicode");
    return text;
  }
  function asString(bytes) {
    let out = "";
    for (let i = 0; i < bytes.length; i++) out += String.fromCharCode(bytes[i]);
    return out;
  }
  function tokens(data) {
    const dictionary = [],
      ranks = new Map();
    for (let i = 0; i < data.length; ) {
      const n = data[i++];
      check(n > 0 && i + n <= data.length, "Invalid dictionary");
      const item = data.slice(i, i + n);
      ranks.set(asString(item), dictionary.length);
      dictionary.push(item);
      i += n;
    }
    check(dictionary.length === 16368 && ranks.size === dictionary.length, "Changed byte vocabulary");

    function read(list, kind = "native") {
      check(
        Array.isArray(list) && list.length > 0 && list.length <= 16384,
        "Enter a JSON array of token IDs or byte pieces",
      );
      const offsets = [0],
        bytes = [];
      for (const id of list) {
        let part;
        if (kind === "native") {
          check(
            Number.isInteger(id) && id >= 0 && id < dictionary.length,
            "Only ordinary EquiSymbol token IDs are allowed",
          );
          part = dictionary[id];
        } else if (kind === "bytes") {
          check(typeof id === "string" && id.length <= 21848, "Invalid base64 byte piece");
          const raw = atob(id);
          check(raw.length > 0 && btoa(raw) === id, "Expected canonical base64 byte pieces");
          part = Uint8Array.from(raw, (z) => z.charCodeAt(0));
        } else {
          check(
            kind === "utf8" && Number.isInteger(id) && id >= 0 && id < 256,
            "Expected UTF-8 bytes in 0…255",
          );
          part = [id];
        }
        check(bytes.length + part.length <= 16384, "Too many bytes");
        bytes.push(...part);
        offsets.push(bytes.length);
      }
      return { text: valid(decoder.decode(Uint8Array.from(bytes))), offsets };
    }

    // Re-encode the *complete selected text*. A token may straddle the two
    // ends of a visual interval. Cutting a list of token IDs loses bytes.
    function encode(text) {
      valid(text);
      const pattern =
        /'s|'t|'re|'ve|'m|'ll|'d|\p{Script=Han}| ?(?:(?!\p{Script=Han})\p{L})+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/giu;
      const ids = [];
      for (const [s] of text.matchAll(pattern)) {
        const bytes = asString(encoder.encode(s));
        if (ranks.has(bytes)) {
          ids.push(ranks.get(bytes));
          continue;
        }
        const units = bytes.split("");
        for (;;) {
          let best = Infinity,
            at = -1;
          for (let i = 0; i < units.length - 1; i++) {
            const rank = ranks.get(units[i] + units[i + 1]);
            if (rank < best) {
              best = rank;
              at = i;
            }
          }
          if (at < 0) break;
          units.splice(at, 2, units[at] + units[at + 1]);
        }
        for (const piece of units) ids.push(ranks.get(piece));
      }
      check(read(ids).text === text, "Output bytes changed");
      return ids;
    }
    return Object.freeze({ read, encode });
  }
  function canvas(src) {
    const c = document.createElement("canvas");
    c.width = src.width;
    c.height = src.height;
    const ctx = c.getContext("2d");
    const image = ctx.createImageData(src.width, src.height);
    image.data.set(src.rgba);
    ctx.putImageData(image, 0, 0);
    return c;
  }
  function image(c) {
    return {
      width: c.width,
      height: c.height,
      rgba: new Uint8Array(c.getContext("2d").getImageData(0, 0, c.width, c.height).data),
    };
  }
  function makeCell(value, type) {
    const size = 33,
      em = 28,
      width = 1024,
      base = 82;
    const field = rgba(size, size);
    if (/^\s+$/u.test(value)) return field;
    const c = document.createElement("canvas");
    c.width = width;
    c.height = 132;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.fillStyle = "white";
    g.fillRect(0, 0, c.width, c.height);
    g.font =
      em +
      "px " +
      (type === "sans"
        ? '"Noto Sans","Noto Sans CJK SC","Microsoft Yahei",sans-serif'
        : '"Noto Serif","Noto Serif CJK SC","Songti SC","SimSun",serif');
    g.textBaseline = "alphabetic";
    g.textAlign = "left";
    g.fillStyle = "black";
    check(g.measureText(value).width < width - 80, "This cluster is too wide for the browser renderer");
    g.fillText(value, 40, base);
    const raw = image(c);
    let x0 = c.width,
      y0 = c.height,
      x1 = 0,
      y1 = 0;
    for (let j = 0; j < c.height; j++)
      for (let i = 0; i < c.width; i++) {
        const at = 4 * (c.width * j + i);
        if (raw.rgba[at] !== 255 || raw.rgba[at + 1] !== 255 || raw.rgba[at + 2] !== 255) {
          x0 = Math.min(x0, i);
          y0 = Math.min(y0, j);
          x1 = Math.max(i + 1, x1);
          y1 = Math.max(j + 1, y1);
        }
      }
    if (x1 <= x0) return field;
    let ink = crop(raw, x0, y0, x1 - x0, y1 - y0);
    const d = Math.max(ink.width, ink.height);
    if (d > size - 2) {
      const sc = document.createElement("canvas");
      sc.width = Math.max(1, Math.round((ink.width * (size - 2)) / d));
      sc.height = Math.max(1, Math.round((ink.height * (size - 2)) / d));
      sc.getContext("2d").drawImage(canvas(ink), 0, 0, sc.width, sc.height);
      ink = image(sc);
    }
    const top = Math.max(1, Math.min(size - ink.height - 1, size - 6 + y0 - base));
    paint(field, ink, Math.floor((size - ink.width) / 2), top);
    return field;
  }
  function renderer() {
    const cache = new Map();
    function print(text, type = "serif", offsets = null) {
      valid(text);
      const cells = [];
      let pos = 0,
        start = 0,
        last = 0;
      for (const { segment } of segmenter.segment(text)) {
        check(cells.length < 959, "At most 959 marks in one field");
        const key = type + "\0" + segment;
        if (!cache.has(key)) {
          if (cache.size >= 2048) cache.delete(cache.keys().next().value);
          cache.set(key, makeCell(segment, type));
        }
        const end = pos + encoder.encode(segment).length;
        const cell = { ...cache.get(key), label: segment, bytes: [pos, end] };
        if (offsets !== null) {
          while (offsets[start + 1] <= pos) start++;
          while (offsets[last] < end) last++;
          check(last < offsets.length && last > start, "Token boundary error");
          cell.overlap = [start, last];
        }
        pos = end;
        cells.push(cell);
      }
      if (offsets) check(pos === offsets.at(-1), "Unexpected token tail");
      return cells;
    }
    return print;
  }
  function strip(cells) {
    check(cells.length, "Expected a nonempty strip");
    const width = cells.reduce((v, c) => v + c.width, 0),
      height = Math.max(...cells.map((c) => c.height));
    const result = rgba(width, height);
    let x = 0;
    for (const c of cells) {
      paint(result, c, x, Math.floor((height - c.height) / 2));
      x += c.width;
    }
    return result;
  }
  function project(cells, codec) {
    const available = cells.every((c) => typeof c.label === "string");
    if (!available) return null;
    const text = cells.map((c) => c.label).join("");
    return { text, ids: codec.encode(text), utf8: [...encoder.encode(text)] };
  }
  return Object.freeze({ renderer, tokens, image, strip, canvas, project });
})();
