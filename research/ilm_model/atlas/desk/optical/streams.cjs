// Blind stream collection. Each row supplies dimensions, original RGBA and
// an ordinal. The optical routines receive no text or membership information.
"use strict";
const {
  files,
  restore,
  read,
  write,
  hex,
  kernel,
  bytes,
  sec,
  assert,
} = require("./index.cjs");
const { createHash } = require("node:crypto");
function imageDigest(g) {
  assert(g.rgba.byteLength === 4 * g.width * g.height);
  const z = Buffer.alloc(8);
  z.writeUInt32LE(g.width);
  z.writeUInt32LE(g.height, 4);
  return createHash("sha256").update(z).update(bytes(g.rgba)).digest("hex");
}
function whole(cells) {
  const z = createHash("sha256").update("folio/1");
  for (const g of cells) z.update(imageDigest(g), "hex");
  return z.digest("hex");
}
function verify(r) {
  if (r === null) return null;
  const { index, ties, slot, value } = r;
  assert(
    Number.isInteger(index) &&
      Number.isInteger(ties) &&
      ties > 0 &&
      Number.isFinite(value),
  );
  assert.equal(slot, ties === 1 ? index + 1 : null);
  return r;
}
function results(z, g) {
  const direct = whole(z.cells),
    derived = whole(g.cells),
    ledger = [];
  assert(
    z.cells.length > 0 &&
      z.cells.length === z.hits.length &&
      z.cells.length === g.cells.length,
  );
  assert(
    g.route === "learned" &&
      g.view === "flat" &&
      g.hits.length === g.cells.length,
  );
  for (let i = 0; i < z.hits.length; i++) {
    const h = z.hits[i],
      a = g.hits[i];
    assert.equal(i, h.position);
    assert.equal(i, a.position);
    assert.equal(a.original, h.original);
    assert.equal(a.initial, h.slot);
    const reply = a.reply;
    if (reply) {
      verify(reply.certified);
      verify(reply.approximate);
      verify(reply.exhaustive);
      assert.deepEqual(reply.certified, reply.exhaustive);
      assert(Number.isFinite(reply.minimumSlack) && reply.minimumSlack >= 0);
    }
    ledger.push({
      i,
      line: h.line,
      box: h.box,
      crop: imageDigest(h.original),
      direct: h.slot,
      confidence: h.confidence,
      errors: h.errors,
      review: a.review,
      slot: a.slot,
      reply,
    });
  }
  return { direct, certified: derived, hits: ledger, review: g.review };
}
function same(z, report, mode) {
  const p = mode === "certified";
  assert.equal(z.certified, whole(report.cells));
  assert.equal(z.hits.length, report.hits.length);
  let encoded = 0;
  for (let i = 0; i < z.hits.length; i++) {
    const h = z.hits[i],
      x = report.hits[i];
    assert.equal(h.slot, x.slot);
    assert.equal(h.review, x.review);
    assert.deepEqual(h.reply?.certified, x.reply?.[mode]);
    if (p && x.reply) {
      assert.deepEqual(h.reply.approximate, x.reply.approximate);
      assert.equal(h.reply.checked, x.reply.checked);
      encoded += x.reply.encoded;
    }
  }
  return encoded;
}
function capture(scan, g) {
  try {
    return { z: scan.scan(g, "flat") };
  } catch (e) {
    if (
      !/Expected 1 to 1,024 measured cells|No .*ink|No .*line/.test(
        String(e.message),
      )
    )
      throw e;
    return { z: null, status: e.message };
  }
}
function processOne(doc, atlas, z, dense, client) {
  const initial = whole(z.cells);
  let t = sec();
  const solved = dense.refine(z, "all");
  doc.comparison = sec() - t;
  t = sec();
  const native = client.refine(z);
  doc.client = sec() - t;
  const result = results(z, solved);
  assert.equal(initial, result.direct);
  doc.encoded = same(result, native, "certified");
  const approximate = z.hits.map((h, i) => {
    const k = result.hits[i].reply?.approximate.slot;
    return k === null || k === undefined
      ? z.cells[i]
      : kernel.standard(atlas, k);
  });
  result.approximate = whole(approximate);
  result.exhaustive = whole(
    solved.hits.map((h, i) => {
      const k = h.reply?.exhaustive.slot;
      return k === null || k === undefined
        ? z.cells[i]
        : kernel.standard(atlas, k);
    }),
  );
  assert.equal(result.exhaustive, result.certified);
  Object.assign(doc, result);
}
async function collect(bank, folder, limit, repeat) {
  const started = sec(),
    atlas = read(bank, "atlas");
  const camera = await restore(bank, atlas);
  const detection = sec() - started;
  let t = sec();
  const d = await kernel.system(files(bank, true), atlas, limit);
  const denseRestore = sec() - t;
  t = sec();
  d.compile();
  const denseBuild = sec() - t;
  t = sec();
  const c = await kernel.system(files(bank, false), atlas, limit);
  const clientRestore = sec() - t;
  const order = JSON.parse(read(folder, "images.json")),
    rows = [],
    warm = [];
  for (const [i, label] of order.entries()) {
    const { width, height, selected } = label,
      rgba = read(folder, "raw-" + i);
    const picture = { width, height, rgba };
    const doc = { i, rgba: hex(rgba) };
    t = sec();
    const { z, status } = capture(camera, picture);
    doc.detection = sec() - t;
    if (z) processOne(doc, atlas, z, d, c);
    else doc.absent = status;
    if (selected) warm.push({ doc, z });
    rows.push(doc);
    if ((i + 1) % 128 === 0)
      console.log("Screens", i + 1, "wall", Math.round(sec() - started));
  }
  const measured = [];
  for (let pass = 0; pass < repeat; pass++) {
    for (const arm of pass % 2
      ? ["exhaustive", "certified"]
      : ["certified", "exhaustive"]) {
      const machine = arm === "certified" ? c : d;
      // The same warm-up panel precedes *every* measured pass. Carry at most
      // 512 recently encoded keys into the clock. No answer memoization.
      machine.clear();
      for (const { doc, z } of warm)
        if (z) same(doc, machine.refine(z, arm), arm);
      const calls = [];
      for (const { doc, z } of warm) {
        const before = sec();
        const observed = z ? machine.refine(z, arm) : null;
        const seconds = sec() - before;
        const encoded = z ? same(doc, observed, arm) : 0;
        calls.push({ i: doc.i, seconds, encoded });
      }
      measured.push({ arm, pass, calls });
    }
  }
  write(
    folder,
    "clocks.json",
    JSON.stringify({
      node: process.version,
      detection,
      denseRestore,
      denseBuild,
      clientRestore,
      measured,
      wall: sec() - started,
    }),
  );
  const text = rows.map((r) => JSON.stringify(r)).join("\n") + "\n";
  write(folder, "outputs.jsonl", text);
}
module.exports = { same, whole, imageDigest };
if (require.main === module)
  collect(process.argv[2], process.argv[3], Number(process.argv[4]), 5).catch(
    (e) => {
      console.error(e);
      process.exitCode = 1;
    },
  );
