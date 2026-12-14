// A native Folio frame is a PNG made only of rectangles, rulers and paper.
// Preserve even the hidden colour under zero alpha. Canvas premultiplication
// would otherwise make a round trip lossy. No text or class ID is serialized.
const PocketFrame = (() => {
  "use strict";
  const edge = [196, 212, 202, 255],
    joint = [89, 118, 103, 255],
    paper = [255, 255, 255, 255];
  const tag = [joint, edge, paper, joint, edge, joint, edge, paper];
  const magic = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  function check(v, msg = "Invalid glyph sheet") {
    if (!v) throw new Error(msg);
  }
  function safe(w, h) {
    check(
      w >= 1 && h >= 1 && w <= 16384 && h <= 16384 && w * h <= 5000000,
      "Use an image up to five megapixels",
    );
  }
  function rgba(w, h) {
    safe(w, h);
    return { width: w, height: h, rgba: new Uint8Array(w * h * 4).fill(255) };
  }
  function paint(dst, src, x, y) {
    check(x >= 0 && y >= 0 && x + src.width <= dst.width && y + src.height <= dst.height);
    const n = src.width * 4;
    for (let i = 0; i < src.height; i++) {
      dst.rgba.set(src.rgba.subarray(i * n, (i + 1) * n), 4 * ((y + i) * dst.width + x));
    }
  }
  function crop(src, x, y, w, h) {
    check(x >= 0 && y >= 0 && x + w <= src.width && y + h <= src.height);
    const dst = rgba(w, h);
    for (let j = 0; j < h; j++) {
      const i = ((j + y) * src.width + x) * 4;
      dst.rgba.set(src.rgba.subarray(i, i + w * 4), j * w * 4);
    }
    return dst;
  }
  function is(src, x, y, color) {
    const at = (y * src.width + x) * 4,
      px = src.rgba;
    return (
      px[at] === color[0] && px[at + 1] === color[1] && px[at + 2] === color[2] && px[at + 3] === color[3]
    );
  }
  function tagged(src) {
    return src.width >= 4 && src.height >= 2 && tag.every((c, j) => is(src, j % 4, j >> 2, c));
  }
  function sheet(cells, columns = 16) {
    check(
      cells.length >= 1 &&
        cells.length <= 960 &&
        Number.isInteger(columns) &&
        columns >= 1 &&
        columns <= 256,
    );
    const nx = Math.min(columns, cells.length),
      ny = Math.ceil(cells.length / nx);
    const dx = Math.max(...cells.map((x) => x.width)) + 4,
      dy = Math.max(...cells.map((x) => x.height)) + 4;
    const out = rgba(5 + nx * dx, 5 + ny * dy);
    const put = (x, y, c) => out.rgba.set(c, 4 * (y * out.width + x));
    tag.forEach((c, i) => put(i % 4, i >> 2, c));
    for (let x = 4; x < out.width; x += dx) put(x, 0, joint);
    for (let y = 4; y < out.height; y += dy) put(0, y, joint);
    cells.forEach((c, i) => {
      const x = 4 + (i % nx) * dx,
        y = 4 + Math.floor(i / nx) * dy;
      put(x, y, joint);
      for (let j = 0; j < c.width; j++) put(x + 2 + j, y, edge);
      for (let j = 0; j < c.height; j++) put(x, y + 2 + j, edge);
      paint(out, c, x + 2, y + 2);
    });
    return out;
  }
  function read(src) {
    check(tagged(src), "Expected an original EquiSymbol frame");
    function ruler(n, test) {
      const at = [];
      for (let j = 4; j < n; j++) if (test(j)) at.push(j);
      const step = at[1] - 4;
      check(at.length >= 2 && step >= 5 && at.at(-1) === n - 1 && at.every((x, j) => x === 4 + step * j));
      return [step, at.length - 1];
    }
    const [dx, nx] = ruler(src.width, (v) => is(src, v, 0, joint));
    const [dy, ny] = ruler(src.height, (v) => is(src, 0, v, joint));
    check(nx <= 256 && nx * (ny - 1) < 960);
    const cells = [];
    for (let j = 0; j < ny * nx; j++) {
      const x = 4 + (j % nx) * dx,
        y = 4 + Math.floor(j / nx) * dy;
      if (!is(src, x, y, joint)) break;
      let w = 0,
        h = 0;
      while (w < dx - 4 && is(src, x + 2 + w, y, edge)) w++;
      while (h < dy - 4 && is(src, x, y + 2 + h, edge)) h++;
      check(w && h && w <= 128 && h <= 128 && j < 960, "Expected 1 to 128 pixels per frame cell");
      cells.push(crop(src, x + 2, y + 2, w, h));
    }
    check(PocketEngine.same(sheet(cells, nx), src), "Changed glyph sheet or padding");
    return cells;
  }

  const crcTable = Uint32Array.from({ length: 256 }, (_, n) => {
    for (let i = 0; i < 8; i++) n = (n >>> 1) ^ (n & 1 ? 0xedb88320 : 0);
    return n >>> 0;
  });
  function crc(bytes) {
    let r = -1;
    for (const c of bytes) r = (r >>> 8) ^ crcTable[(r ^ c) & 255];
    return (r ^ -1) >>> 0;
  }
  function chunk(kind, payload) {
    const v = new Uint8Array(payload.length + 12),
      data = new DataView(v.buffer);
    data.setUint32(0, payload.length);
    v.set(new TextEncoder().encode(kind), 4);
    v.set(payload, 8);
    data.setUint32(v.length - 4, crc(v.subarray(4, -4)));
    return v;
  }
  async function png(src) {
    const { width: w, height: h, rgba: p } = src;
    safe(w, h);
    check(p.length === w * h * 4);
    const header = new Uint8Array(13),
      data = new DataView(header.buffer);
    data.setUint32(0, w);
    data.setUint32(4, h);
    header[8] = 8;
    header[9] = 6;
    const body = new Uint8Array((1 + w * 4) * h);
    for (let j = 0; j < h; j++) body.set(p.subarray(j * w * 4, (j + 1) * w * 4), 1 + j * (1 + w * 4));
    const stream = new Blob([body]).stream().pipeThrough(new CompressionStream("deflate"));
    const compressed = new Uint8Array(await new Response(stream).arrayBuffer());
    return new Blob(
      [magic, chunk("IHDR", header), chunk("IDAT", compressed), chunk("IEND", new Uint8Array())],
      { type: "image/png" },
    );
  }
  function paeth(a, b, c) {
    const u = Math.abs(b - c),
      v = Math.abs(a - c),
      w = Math.abs(a + b - 2 * c);
    return u <= v && u <= w ? a : v <= w ? b : c;
  }
  async function pixels(file) {
    // Lossless path for noninterlaced RGB(A) PNGs. The caller may decode other
    // ordinary camera formats through an image bitmap.
    const data = new Uint8Array(await file.arrayBuffer());
    if (!magic.every((v, i) => data[i] === v)) return null;
    const view = new DataView(data.buffer);
    let next = 8,
      w = 0,
      h = 0,
      planes = 0,
      end = false,
      count = 0;
    const pieces = [];
    while (next + 12 <= data.length) {
      const start = next,
        n = view.getUint32(start);
      next += 12 + n;
      check(next <= data.length && ++count <= 4096, "Malformed PNG");
      const key = String.fromCharCode(...data.subarray(start + 4, start + 8));
      check(view.getUint32(next - 4) === crc(data.subarray(start + 4, next - 4)), "PNG checksum failed");
      if (key === "IHDR") {
        check(start === 8 && n === 13);
        w = view.getUint32(16);
        h = view.getUint32(20);
        safe(w, h);
        planes = data[25] === 6 ? 4 : data[25] === 2 ? 3 : 0;
        if (!planes || data[24] !== 8 || data[26] || data[27] || data[28]) return null;
      } else if (key === "IDAT") {
        check(w);
        pieces.push(data.subarray(start + 8, next - 4));
      } else if (key === "tRNS" || key === "eXIf") return null;
      else if (key === "acTL") throw new Error("Please provide a single still image");
      else if (key === "IEND") {
        check(n === 0);
        end = true;
        break;
      }
    }
    check(end && w && pieces.length && next === data.length, "Incomplete PNG");
    const out = rgba(w, h),
      stride = w * planes;
    const scan = new Uint8Array((1 + stride) * h);
    const stream = new Blob(pieces).stream().pipeThrough(new DecompressionStream("deflate")).getReader();
    let pos = 0;
    for (;;) {
      const { done, value } = await stream.read();
      if (done) break;
      if (value.length + pos > scan.length) {
        await stream.cancel();
        throw new Error("Overlong PNG");
      }
      scan.set(value, pos);
      pos += value.length;
    }
    check(pos === scan.length, "Incomplete image");
    const row = new Uint8Array(stride);
    let j = 0;
    for (let y = 0; y < h; y++) {
      const pred = scan[y * (1 + stride)];
      check(pred <= 4, "Unknown PNG filter");
      let earlier = [0, 0, 0, 0];
      for (let i = 0; i < stride; i++) {
        const raw = scan[y * (1 + stride) + i + 1],
          left = i >= planes ? row[i - planes] : 0,
          up = row[i],
          corner = earlier[i % planes];
        earlier[i % planes] = up;
        const adjustment =
          pred === 0
            ? 0
            : pred === 1
              ? left
              : pred === 2
                ? up
                : pred === 3
                  ? (left + up) >> 1
                  : paeth(left, up, corner);
        row[i] = raw + adjustment;
        out.rgba[j++] = row[i];
        if (planes === 3 && j % 4 === 3) j++;
      }
    }
    return out;
  }
  return Object.freeze({ rgba, paint, crop, sheet, read, tagged, png, pixels });
})();
