// Executed in an isolated Node process with the production asset sources in scope.
(() => {
  "use strict";
  const io = require("node:fs");
  const sha = (v) => require("node:crypto").createHash("sha256").update(v).digest("hex");
  const r = io.readFileSync(0);
  let at = 0;
  const u = () => {
    const a = r.readUInt32LE(at);
    at += 4;
    return a;
  };
  const take = (n) => {
    const a = r.subarray(at, at + n);
    at += n;
    return a;
  };
  const piece = () => take(u());
  const w = u(),
    h = u(),
    width = u(),
    height = u(),
    n = u(),
    q = u();
  const kw = piece(),
    kt = piece(),
    bin = piece(),
    weights = piece();
  const raster = { width: w, height: h, rgba: take(4 * w * h) };
  const reduced = w === width && h === height ? raster : { width, height, rgba: take(4 * width * height) };
  const raw = take(n * 268),
    lines = new Int32Array(Uint8Array.from(take(n * 4)).buffer);
  const boxes = take(n * 16);
  const keys = Array.from({ length: q }, piece);
  if (at !== r.length) throw Error("wire");
  const eq = (a, b) => Buffer.from(a).equals(Buffer.from(b));
  const even = (x) => {
    const a = Math.floor(x),
      f = x - a;
    return a + (f > 0.5 || (f === 0.5 && a & 1) ? 1 : 0);
  };
  const t0 = performance.now();
  PocketColumn.load(kw, kt);
  const m = Address.reader(bin, weights);
  const t1 = performance.now();
  const prep = PocketColumn.prepare(reduced),
    layout = PocketColumn.bands(prep);
  const bands = PocketColumn.locate(prep, layout.bands, true);
  const t2 = performance.now();
  const cells = bands.flatMap((r, line) =>
    r.phase.boxes.map((b) => {
      const [x, y, right, bottom] = b.map((a, i) => even(i % 2 ? (a * h) / height : (a * w) / width));
      return {
        ...PocketFrame.crop(raster, x, y, right - x, bottom - y),
        line,
        bounds: [x, y, right, bottom],
      };
    }),
  );
  if (
    cells.length !== n ||
    !eq(boxes, new Uint8Array(Int32Array.from(cells.flatMap((c) => c.bounds)).buffer))
  )
    throw Error("crop mismatch");
  const a = Address.samples(cells),
    t3 = performance.now();
  if (!eq(new Uint8Array(a.lines.buffer), new Uint8Array(lines.buffer))) throw Error("lines");
  let diff = 0,
    rows = new Set(),
    high = 0;
  for (let i = 0; i < raw.length; i++)
    if (raw[i] !== a.raw[i]) {
      diff++;
      rows.add(Math.floor(i / 268));
      high = Math.max(high, Math.abs(raw[i] - a.raw[i]));
    }
  const memo = new Map();
  function lift(d) {
    if (d.code === -2) return d;
    if (!memo.has(d.code)) {
      const start = Math.floor(d.code / 32),
        length = (d.code % 32) + 1;
      const packet = PocketScroll.encode(start, length);
      const pixels = PocketScroll.cells(packet, cells);
      const digests = pixels.map((c) => {
        const size = Buffer.alloc(8);
        size.writeUInt32LE(c.width);
        size.writeUInt32LE(c.height, 4);
        return Buffer.from(sha(Buffer.concat([size, c.rgba])), "hex");
      });
      const visual = sha(Buffer.concat([Buffer.from("folio/1"), ...digests]));
      const b = pixels.map((c) => c.bounds);
      const box = [0, 1, 2, 3].map((j) => (j < 2 ? Math.min : Math.max)(...b.map((x) => x[j])));
      memo.set(d.code, { start, width: length, visual, packet: Buffer.from(packet).toString("hex"), box });
    }
    return { ...d, part: memo.get(d.code) };
  }
  function ask(seq) {
    const t = performance.now();
    m.install(seq);
    const p = performance.now();
    const answers = keys.map((b) => [m.predict(b), m.predict(new Uint8Array(b.length))]);
    const e = performance.now();
    return { init: p - t, infer: e - p, answers: answers.map((row) => row.map((arm) => arm.map(lift))) };
  }
  const measured = ask({ raw, lines }),
    photo = diff ? ask(a) : null;
  console.log(
    JSON.stringify({
      load: t1 - t0,
      scan: t2 - t1,
      cut: t3 - t2,
      diff,
      rows: rows.size,
      high,
      measured,
      photo,
    }),
  );
})();
