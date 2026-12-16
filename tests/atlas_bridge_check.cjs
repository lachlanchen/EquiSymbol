"use strict";
const assert = require("node:assert/strict");
const { compile } = require("../radial/offline/atlas_bridge.js");
function cell(value) {
  const rgba = new Uint8Array(4096).fill(value);
  for (let i = 3; i < 4096; i += 4) rgba[i] = 255;
  return { width: 32, height: 32, rgba, label: "unknown" };
}
function buffer(groups, n) {
  const a = new Uint8Array(groups.length * n);
  groups.forEach((v, i) => a.fill(v, i * n, (i + 1) * n));
  return a;
}
// Three code points share a source. The two agreeing votes do not
// license converting the third. Two other codes have a common shape
// in both inventories. A sixth key has no partner.
const data = [
  "abcd𡃁f",
  buffer([0, 0, 0, 85, 85, 170], 256),
  "abcd𡃁x",
  buffer([7, 7, 9, 12, 12, 4], 1024),
];
const a = compile(...data);
assert.deepEqual(a.stats, {
  left: 6,
  right: 6,
  leftKeys: 3,
  rightKeys: 4,
  common: 5,
  commonKeys: 2,
  unlisted: 1,
  ambiguous: 1,
  aliased: 2,
  conflictingCodes: 3,
  resolved: 2,
  ceiling: 4,
  unpairedAliases: 0,
});
assert.deepEqual(
  Array.from(new Int32Array(a.table().buffer)),
  [-2, -2, -2, 3, 3, -1],
);
const q = [cell(0), cell(85), cell(170), cell(255)];
for (const c of q) c.label = "x";
const r = a.read(q);
assert.deepEqual(r.routes, ["ambiguous", "converted", "unlisted", "unlisted"]);
assert.deepEqual(
  r.cells.map((c) => c.rgba[0]),
  [0, 243, 170, 255],
);
assert(r.cells.every((c) => !("label" in c)));
r.cells[0].rgba[3] = 0;
r.cells[1].rgba[1] = 13;
a.table().fill(0);
data[1].fill(0);
data[3].fill(0);
assert.equal(q[0].rgba[3], 255);
assert.equal(a.read(q).cells[1].rgba[1], 243);
const g = cell(85);
for (const idx of [0, 1, 2, 3]) {
  g.rgba[idx]--;
  const [out] = a.read([g]).cells;
  assert.deepEqual(out.rgba, g.rgba);
  g.rgba[idx]++;
}
const alias = compile("ab", buffer([170, 170], 256), "a", buffer([85], 1024));
assert.equal(alias.stats.unpairedAliases, 1);
assert.deepEqual(alias.read([cell(170)]).routes, ["identical"]);
const thin = { width: 1, height: 1, rgba: new Uint8Array([255, 0, 0, 1]) };
assert.deepEqual(alias.read([thin]).cells, [thin]);
assert.throws(() => a.read([]));
assert.throws(() => a.read(new Array(321).fill(g)));
assert.throws(() => a.read([{ ...g, width: 31 }]));
assert.throws(() => compile("aa", buffer([1, 1], 256), "a", buffer([1], 1024)));
console.log("Unlabelled handoff confirmed");
