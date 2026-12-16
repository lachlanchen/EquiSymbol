// Audit and time the exact press on common question cells. Node needs no DOM.
"use strict";
const { strict: assert } = require("node:assert");
const fs = require("node:fs"),
  path = require("node:path"),
  crypto = require("node:crypto");
const where = process.argv[2];
const root = "../../../../radial/offline/";
const old = require(root + "atlas_bridge.js"),
  complete = require(root + "atlas_index.js");
const bytes = Object.fromEntries(
  [
    "atlas",
    "tokens",
    "hex",
    "alphabet",
    "bank",
    "reverse",
    "names",
    "tiles",
  ].map((k) => [k, new Uint8Array(fs.readFileSync(path.join(where, k)))]),
);
const press = require(root + "pen_input.js").letters(bytes);
const decode = (v) =>
  new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(v);
const names = decode(bytes.names),
  alphabet = decode(bytes.alphabet);
const a = new Set(alphabet),
  b = new Set(names);
const extra = [...b].filter((c) => !a.has(c));
const all = [...a, ...extra];
const make = (version) =>
  version.compile(alphabet, bytes.atlas, names, bytes.tiles, press.mark);
const full = make(complete);
const before = crypto.createHash("sha256"),
  after = crypto.createHash("sha256"),
  changed = crypto.createHash("sha256");
let untouched = 0;
const routes = {},
  common = [],
  newmarks = [];
for (const c of all) {
  const g = press.mark(c);
  if (a.has(c) && b.has(c)) common.push(g);
  if (!a.has(c)) newmarks.push(g);
  assert.equal(g.width, 32);
  assert.equal(g.height, 32);
  const {
    cells: [u],
    routes: [which],
  } = full.read([g]);
  routes[which] = 1 + (routes[which] || 0);
  before.update(g.rgba);
  after.update(u.rgba);
  if (which === "unlisted" || which === "ambiguous") {
    assert.deepEqual(u.rgba, g.rgba);
    assert.notEqual(u.rgba.buffer, g.rgba.buffer);
    untouched++;
  }
  const damaged = { ...g, rgba: g.rgba.slice() };
  damaged.rgba[4092] ^= 1;
  const flip = full.read([damaged]);
  assert.equal(flip.routes[0], "unlisted");
  assert.deepEqual(flip.cells[0].rgba, damaged.rgba);
  assert.notEqual(flip.cells[0].rgba.buffer, damaged.rgba.buffer);
  changed.update(flip.cells[0].rgba);
}
function compare(a, b) {
  const aa = crypto.createHash("sha256"),
    bb = crypto.createHash("sha256");
  for (let i = 0; i < common.length; i += 256) {
    const group = common.slice(i, i + 256),
      left = a.read(group),
      right = b.read(group);
    assert.deepEqual(left.routes, right.routes);
    for (let j = 0; j < group.length; j++) {
      aa.update(left.cells[j].rgba);
      bb.update(right.cells[j].rgba);
    }
  }
  const l = aa.digest("hex"),
    r = bb.digest("hex");
  assert.equal(l, r);
  return l;
}
const check = compare(make(old), full);
function clock(model, set) {
  const t = performance.now();
  let receipt = 0;
  for (let k = 0; k < set.length; k += 256) {
    const out = model.read(set.slice(k, k + 256));
    for (const cell of out.cells) receipt += cell.rgba[0] + cell.rgba[4088];
  }
  return { ms: performance.now() - t, receipt };
}
const visits = [];
for (let pass = 0; pass < 5; pass++) {
  let trial = [];
  for (const type of pass % 2 === 0
    ? ["initial", "indexed"]
    : ["indexed", "initial"]) {
    if (global.gc) global.gc();
    const start = performance.now();
    const model = make(type === "initial" ? old : complete);
    const compileMs = performance.now() - start;
    trial.push({ type, compileMs, ...clock(model, common) });
  }
  assert.equal(trial[0].receipt, trial[1].receipt);
  visits.push(trial);
}
const fullTimes = Array.from(
  { length: 5 },
  () => clock(full, common.concat(newmarks)).ms,
);
const signature = (v) => crypto.createHash("sha256").update(v).digest("hex");
process.stdout.write(
  JSON.stringify({
    node: process.version,
    visits,
    fullTimes,
    stats: full.stats,
    audit: {
      common: common.length,
      untouched,
      normal: a.size,
      extra: newmarks.length,
      flips: all.length,
      routes,
      original: before.digest("hex"),
      produced: after.digest("hex"),
      changed: changed.digest("hex"),
      check,
      table: signature(full.table()),
    },
  }),
);
