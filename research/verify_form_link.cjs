// Run the shipped link, including the two endianness boundaries at 319 and 368.
"use strict";
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const { make } = require("../radial/offline/form_link.js");
const words = Array.from({ length: 6 }, (_, i) => new Uint8Array(1024).fill([7, 5, 11, 3, 6, 4][i]));
const a = make(words),
  b = make([...words].reverse());
function flip(p, k) {
  p[k >> 3] ^= 1 << (k & 7);
}
function pattern() {
  const p = new Uint8Array(46);
  for (let i = 0; i < 79; i++) flip(p, (17 * i) % 319);
  for (let j = 0; j < 7; j++) flip(p, 319 + 7 * j + j);
  return p;
}
const delta = pattern();
const max = 320;
function distances(rows, target) {
  for (let i = 0; i < rows.length; i++)
    for (let j = 0; j < i; j++) {
      const e = rows[i].reduce((sum, u, k) => {
        let x = u ^ rows[j][k];
        while (x) {
          x &= x - 1;
          sum++;
        }
        return sum;
      }, 0);
      assert.equal(e, target);
    }
}
const row = Array.from({ length: max }, (_, i) => a.encode(i, []));
distances(row, 160);
const acts = Array.from({ length: 7 }, (_, i) => a.encode(0, i === 6 ? [] : [i]));
distances(acts, 4);
let n = 0,
  failed = 0;
for (let i = 0; i < max; i++) {
  const p = row[i].slice();
  for (let j = 0; j < 79; j++) flip(p, (17 * j) % 319);
  assert.equal(a.decode(p, max).position, i);
  n++;
  flip(p, (17 * 79) % 319);
  assert.throws(() => a.decode(p, max), /Uncorrectable position/);
  failed++;
}
for (let i = 0; i < 7; i++)
  for (let j = 0; j < 7; j++) {
    const v = acts[i].slice();
    flip(v, 319 + j);
    assert.deepEqual(a.decode(v, max).plan, i === 6 ? [] : [i]);
    n++;
    for (let t = 0; t < j; t++) {
      flip(v, 319 + t);
      assert.throws(() => a.decode(v, max), /Uncorrectable field/);
      failed++;
      flip(v, 319 + t);
    }
  }
for (const x of [[], [2]]) {
  const broken = a.encode(0, x),
    one = a.encode(0, [2]);
  for (let j = 0; j < 7; j++)
    if (((broken[(326 + j) >> 3] >> ((326 + j) & 7)) ^ (one[(319 + j) >> 3] >> ((319 + j) & 7))) & 1)
      flip(broken, 326 + j);
  assert.throws(() => b.decode(broken, max), /Noncanonical list/);
}
const plans = [];
function walk(path) {
  plans.push(path);
  for (let i = 0; i < 6; i++) if (!path.includes(i)) walk([...path, i]);
}
walk([]);
assert.equal(plans.length, 1957);
const dig = createHash("sha256"),
  block = Buffer.alloc(46 * plans.length);
let checked = 0;
for (let i = 0; i < max; i++) {
  for (let k = 0; k < plans.length; k++) {
    const x = plans[k],
      p = a.encode(i, x);
    block.set(p, 46 * k);
    const v = b.decode(p, 320);
    if (
      v.position !== i ||
      v.errors.some(Boolean) ||
      v.plan.length !== x.length ||
      v.plan.some((r, j) => x[j] !== 5 - r)
    )
      throw Error("clean");
    for (let j = 0; j < 46; j++) p[j] ^= delta[j];
    const y = a.decode(p, 320);
    if (
      y.position !== i ||
      y.errors[0] !== 79 ||
      y.errors.slice(1).some((r) => r !== 1) ||
      y.plan.length !== x.length ||
      y.plan.some((r, j) => x[j] !== r)
    )
      throw Error("corrupt");
    checked++;
  }
  dig.update(block);
}
console.log(
  JSON.stringify({
    checked,
    digest: dig.digest("hex"),
    corrected: n,
    rejected: failed,
    node: process.version,
  }),
);
