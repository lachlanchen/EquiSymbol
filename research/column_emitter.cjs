// Concatenated after the exact offline libraries, in a private node process.
"use strict";
const fs = require("node:fs");
const createHash = require("node:crypto").createHash;
const assert = require("node:assert/strict");

function readBytes(n, allowEnd = false) {
  const data = Buffer.allocUnsafe(n);
  let left = 0;
  while (left < n) {
    const got = fs.readSync(0, data, left, n - left, null);
    if (!got && allowEnd && left === 0) return null;
    if (got === 0) throw Error("incomplete page");
    left += got;
  }
  return data;
}
const erased = new Map();
function allWhite(w) {
  if (!erased.has(w))
    erased.set(w, PocketColumn.cuts(PocketColumn.sense(new Float32Array(w * 32)), "phase"));
  return erased.get(w);
}
function blanks(band, n) {
  const { box, v } = band;
  const [a, b, c, d] = box;
  const edges = allWhite(n).map((t) => Math.round((t * (v ? d - b : c - a)) / n) + (v ? b : a));
  const boxes = [];
  for (let i = 1; i < edges.length; i++)
    if (edges[i] > edges[i - 1]) {
      boxes.push(v ? [a, edges[i - 1], c, edges[i]] : [edges[i - 1], b, edges[i], d]);
    }
  return { boxes, count: Math.max(0, edges.length - 1) };
}
function track(page, rows) {
  const state = createHash("sha256");
  let n = 0,
    bytes = 0;
  const rect = Buffer.alloc(16);
  for (const entry of rows)
    for (const box of entry.phase.boxes) {
      const [x, y, e, h] = box;
      const crop = PocketFrame.crop(page, x, y, e - x, h - y);
      for (let j = 0; j < 4; j++) rect.writeUInt32LE(box[j], j * 4);
      state.update(rect).update(crop.rgba);
      n++;
      bytes += crop.rgba.length;
    }
  return { n, bytes, sha256: state.digest("hex") };
}
function lineobj(object) {
  fs.writeFileSync(1, JSON.stringify(object) + "\n");
}
for (;;) {
  const spec = readBytes(8, true);
  if (!spec) break;
  const width = spec.readUInt32LE(0),
    height = spec.readUInt32LE(4);
  assert(width > 0 && height > 0 && width * height <= 5000000);
  const src = { width, height, rgba: readBytes(width * height * 4) };
  const input = createHash("sha256").update(src.rgba).digest("hex");
  const start = performance.now();
  const pg = PocketColumn.prepare(src);
  const plan = PocketColumn.bands(pg);
  const layout = performance.now();
  const pred = PocketColumn.locate(pg, plan.bands, true);
  const full = performance.now();
  const trace = track(src, pred);
  const painted = performance.now();
  let legacy;
  try {
    legacy = PocketCamera.segment(src, "auto");
  } catch (e) {
    if (/No line|No contrasting/.test(e.message)) legacy = { bounds: [], vertical: null, lines: 0 };
    else throw e;
  }
  const base = performance.now();
  lineobj({
    input,
    plan,
    pred,
    trace,
    legacy,
    ms: { layout: layout - start, three: full - layout, crop: painted - full, legacy: base - painted },
  });
  // The parent process supplies the optional rectangles only after having
  // received this page's complete independent result.
  const prompt = JSON.parse(readBytes(readBytes(4).readUInt32LE(0)).toString());
  const lines = prompt.lines.map((box) => PocketColumn.strip(box, prompt.vertical, pg));
  const now = performance.now();
  const test = PocketColumn.locate(pg, lines, true);
  const next = performance.now();
  for (let i = 0; i < test.length; i++) test[i].empty = blanks(lines[i], test[i].width);
  const end = performance.now();
  lineobj({ test, trace: track(src, test), ms: { three: next - now, empty: end - next } });
}
