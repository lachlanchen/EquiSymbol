const { strict: assert } = require("node:assert");
const { compile } = require("../radial/offline/atlas_index.js");
function cell(g, off = 0) {
  const buf = new Uint8Array(4096 + off).subarray(off);
  buf.fill(g);
  for (let j = 3; j < 4096; j += 4) buf[j] = 255;
  return { width: 32, height: 32, rgba: buf };
}
function sequence(colors, step) {
  const all = new Uint8Array(colors.length * step);
  colors.forEach((c, j) => all.fill(c, j * step, (j + 1) * step));
  return all;
}
// All the sources have the same first 1,020 samples. Distinguish the
// pictures after collisions in the same bucket of the short hash table.
function hashTail(color) {
  let x = 2166136261;
  for (let j = 0; j < 256; j++)
    x = Math.imul(x ^ (j === 255 ? color : 0), 16777619);
  return (x ^ (x >>> 16)) & 3;
}
const hit = new Map();
let pair;
for (let j = 0; j < 256; j++) {
  const h = hashTail(j);
  if (hit.has(h)) {
    pair = [hit.get(h), j];
    break;
  }
  hit.set(h, j);
}
const p = new Uint8Array(512);
p[255] = pair[0];
p[511] = pair[1];
const img = (key) => {
  const g = cell(0);
  for (let j = 0; j < 4; j++) {
    const k = 4080 + 4 * j;
    g.rgba.fill(85 * ((key >>> (6 - 2 * j)) & 3), k, k + 3);
  }
  return g;
};
const target = sequence([13, 9], 1024);
const line = compile("ab", p, "ab", target, () =>
  assert.fail("No missing entry"),
);
assert.equal(line.stats.occupiedBucketInsertions, 1);
const pixels = pair.map(img);
p.fill(255);
target.fill(0);
const out = line.read(pixels);
assert.deepEqual(
  out.cells.map((c) => c.rgba[0]),
  [242, 246],
);
out.cells[1].rgba[0] = 0;
assert.deepEqual(
  line.read(pixels).cells.map((c) => c.rgba[0]),
  [242, 246],
);
assert.equal(line.read([img(pair[1] + 1)]).routes[0], "unlisted");

let expected = 0;
const m = compile(
  "sqx",
  sequence([0, 85, 170], 256),
  "s𡃁x",
  sequence([7, 7, 28], 1024),
  (c) => {
    assert.equal(c, "𡃁");
    expected++;
    return cell(0, 1);
  },
);
assert.equal(expected, 1);
assert.deepEqual(
  m.table(),
  new Uint8Array(Int32Array.from([0, -1, 2, 0]).buffer),
);
assert.equal(m.stats.overlap, 1);
assert.equal(m.stats.destinationKeys, 2);
assert.deepEqual(m.read([cell(0), cell(0, 1)]).cells, [cell(248), cell(248)]);
assert.deepEqual(m.read([cell(170), cell(85, 3)]).cells, [cell(227), cell(85)]);
const u = compile(
  "ab",
  sequence([0, 0], 256),
  "abc",
  sequence([7, 11, 7], 1024),
  () => cell(0),
);
assert.equal(u.stats.ambiguous, 3);
assert.deepEqual(u.read([cell(0)]), {
  cells: [cell(0)],
  routes: ["ambiguous"],
});
const conflict = compile(
  "a",
  sequence([0], 256),
  "ab",
  sequence([7, 13], 1024),
  () => cell(0),
);
assert.equal(conflict.stats.ambiguous, 2);
const alias = compile(
  "abc",
  sequence([0, 0, 85], 256),
  "ac",
  sequence([255, 170], 1024),
  () => cell(0),
);
assert.deepEqual(alias.read([cell(0), cell(85, 1)]).routes, [
  "identical",
  "identical",
]);
for (const offset of [0, 1]) {
  for (const k of [4092, 4093, 4094, 4095]) {
    const g = cell(0, offset);
    g.rgba[k] ^= 1;
    const t = alias.read([g]);
    assert.deepEqual(t, { cells: [g], routes: ["unlisted"] });
    assert.notEqual(t.cells[0].rgba, g.rgba);
  }
}
const stranger = {
  width: 2,
  height: 1,
  rgba: new Uint8ClampedArray([9, 1, 88, 0, 79, 82, 150, 255]),
};
assert.deepEqual(
  alias.read([stranger]).cells[0].rgba,
  new Uint8Array(stranger.rgba),
);
assert.throws(() => alias.read([]));
assert.throws(() => alias.read(new Array(321).fill(cell(0))));
assert.throws(() => alias.read([{ ...stranger, width: 3 }]));
assert.throws(() =>
  compile("aa", new Uint8Array(512), "b", new Uint8Array(1024), () => cell(0)),
);
assert.throws(() =>
  compile("a", new Uint8Array(256), "b", new Uint8Array(1024), () => cell(6)),
);
console.log(
  "Verified complete conversion, collisions, ambiguity and held pixels.",
);
