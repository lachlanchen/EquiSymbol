/* Numerical fixtures. The real signed optical state comes from Python. */
"use strict";
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const dir = process.argv[2],
  get = (k) => fs.readFileSync(dir + "/" + k),
  save = (k, v) => fs.writeFileSync(dir + "/" + k, v);
const api = new Function(
  fs.readFileSync("radial/offline/recheck.js", "utf8") +
    ";return OpticalCheck;",
)();
const input = JSON.parse(get("settings.json"));
const { n } = input,
  atlas = get("atlas"),
  weights = get("weights"),
  camera = get("diagnostic"),
  kernel = get("client");
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const integral = (x) => Math.sign(x) * Math.floor(Math.abs(x) + 0.5);
const make = (f) => Float32Array.from({ length: 64 }, (_, i) => f(i));
function norm(xs) {
  const r = Math.sqrt(dot(xs, xs));
  return make((i) => xs[i] / r);
}
function fixed(a) {
  return make((i) => (i === 0 ? Math.sqrt(1 - a * a) : i === 1 ? a : 0));
}
async function numeric() {
  const e = (await WebAssembly.instantiate(camera, {})).instance.exports;
  const b = e.memory.buffer;
  const v = new Float32Array(b, e.data(3), 64),
    q = new Float32Array(b, e.data(4), 64),
    bank = new Float32Array(b, e.dense()),
    idx = new Int32Array(b, e.data(7), 4),
    v64 = new Float64Array(b, e.data(8), 4),
    bank8 = new Int8Array(b, e.data(5));
  const scales = new Set();
  const one = (keys, query) => {
    for (const [j, y] of keys.entries()) {
      v.set(y);
      bank.set(y, j * 64);
      const s = e.make_code(j);
      scales.add(s);
      assert(s >= 6 && s <= 9);
      for (let i = 0; i < 64; i++)
        assert(bank8[j * 64 + i] === integral(y[i] * 2 ** s));
    }
    assert.equal(e.validate(keys.length), 1);
    q.set(query);
    const kept = e.seek();
    assert(kept > 0);
    let visits = 0;
    for (;;) {
      const i = e.next_key();
      if (i === -1) break;
      assert(i >= 0 && i < keys.length);
      assert.equal(e.next_key(), -2);
      assert.equal(e.include_key(-1), 0);
      v.set(keys[i]);
      assert.equal(e.include_key(i), 1);
      visits++;
    }
    assert(visits >= 1 && visits <= kept);
    const exact = keys.map((y) => dot(query, y));
    const best = Math.max(...exact),
      first = exact.indexOf(best),
      ties = exact.filter((x) => x === best).length;
    const result = [idx[0], idx[1], idx[2], idx[3]];
    assert.deepEqual(result.slice(0, 2), [first, ties]);
    assert.equal(v64[0], best);
    assert.equal(e.exhaustive(1), 0);
    assert.deepEqual([...idx], result);
    assert(v64[3] >= 0);
    return result;
  };
  const a = fixed(0.00195),
    b1 = fixed(0.0125);
  assert.deepEqual(one([a, b1], a), [0, 1, 1, 1]);
  assert.deepEqual(one([a, b1, a], a), [0, 2, 1, 1]);
  assert.deepEqual(one([a, a], a), [0, 2, 0, 2]);
  assert.deepEqual(
    one(
      [b1],
      b1.map((x) => -x),
    ),
    [0, 1, 0, 1],
  );
  assert.deepEqual(one([fixed(0), fixed(-0.0001)], fixed(0)).slice(2), [0, 2]);
  let seed = 129;
  const rnd = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 2 ** 31 - 1;
  };
  const gallery = [1, 2, 8, 64].map((k) =>
    norm(make((i) => (i < k ? (i % 2 ? -1 : 1) : 0))),
  );
  for (let i = 0; i < 84; i++) gallery.push(norm(make(() => rnd())));
  for (const key of gallery) one(gallery, key);
  for (let i = 0; i < 84; i++) one(gallery, norm(make(() => rnd())));
  assert.deepEqual([...scales].sort(), [6, 7, 8, 9]);
  q.fill(0);
  assert.equal(e.seek(), -1);
  v.fill(0);
  assert.equal(e.make_code(0), -1);
  v.set(a);
  v[0] = NaN;
  assert.equal(e.make_code(0), -1);
  assert.equal(e.validate(28534), 0);
}
async function cameraTests() {
  const create = (wasm, table = {}) =>
    api.system({ wasm, weights, ...table }, atlas, n);
  const dense = await create(camera);
  const vector = new Float32Array(n * 64),
    pixels = new Uint8Array(n * 1024);
  const table = dense.compile((i, ink, f) => {
    pixels.set(ink, i * 1024);
    vector.set(f, i * 64);
  });
  save("reference", pixels);
  save("full", Buffer.from(vector.buffer));
  const client = await create(kernel, table);
  assert.throws(() => client.compile());
  assert.throws(() => client.read(api.standard(atlas, 1), "all"));
  assert.throws(() => api.standard(atlas, 0));
  assert.throws(() => api.standard(atlas, n + 1));
  assert.throws(() =>
    dense.measure({ width: 4097, height: 1, rgba: new Uint8Array(4097 * 4) }),
  );
  const scales = table.scales.slice();
  scales[0] = 2;
  await assert.rejects(create(kernel, { ...table, scales }), /scale/);
  const damaged = table.descriptors.slice();
  damaged[0] ^= 1;
  const difference = await create(camera, { ...table, descriptors: damaged });
  assert.throws(() => difference.compile(), /differ/);
  const valid = [];
  for (let i = 1; i <= n; i++) {
    const g = api.standard(atlas, i),
      r = dense.read(g, "all"),
      s = client.read(g, "certified");
    assert.deepEqual(s.certified, r.exhaustive);
    assert.deepEqual(s.approximate, r.approximate);
    assert(r.minimumSlack >= 0);
    assert.deepEqual(
      client.measure(g).vector,
      vector.slice(64 * (i - 1), 64 * i),
    );
    if (r.certified.ties === 1 && r.certified.slot === i && i < n - 1)
      valid.push(i);
  }
  assert(valid.length > n * 0.6);
  const masks = [],
    vectors = [];
  for (const [name, width, height, blank] of input.images) {
    const g = { width, height, rgba: get(name) };
    const p = client.measure(g);
    assert.deepEqual(p, dense.measure(g));
    assert.equal(!p.vector, blank);
    masks.push(p.mask);
    if (p.vector) vectors.push(Buffer.from(p.vector.buffer));
    const d = dense.read(g, "all"),
      s = client.read(g, "certified");
    assert.deepEqual(s?.certified, d?.exhaustive);
  }
  save("masks", Buffer.concat(masks));
  save("vectors", Buffer.concat(vectors));
  client.clear();
  const correct = valid[0],
    bad = valid[1],
    original = api.standard(atlas, correct);
  const changed = api.standard(atlas, bad);
  const hopeless = api.standard(atlas, n);
  const empty = { width: 1, height: 1, rgba: Uint8Array.of(0, 0, 0, 0) };
  const cells = [
    changed,
    original,
    empty,
    changed,
    changed,
    hopeless,
    hopeless,
    empty,
  ];
  const statuses = [
    [bad, 0.8, 0],
    [correct, 0.9, 0],
    [0, 0, 2],
    [bad, 0.99, 2],
    [null, 0.99, 0],
    [bad, 0.56, 0],
    [null, 0, 0],
    [null, 0, 0],
  ];
  const hits = statuses.map(([slot, confidence, errors], position) => ({
    slot,
    confidence,
    errors,
    position,
    original: position === 7 ? empty : position > 4 ? hopeless : original,
  }));
  const report = { route: "learned", view: "flat", cells, hits };
  const newer = client.refine(report);
  assert.deepEqual(newer.review, {
    mode: "certified",
    total: 3,
    requested: 6,
    empty: 1,
    diff: [0, 3, 4],
  });
  assert.deepEqual(
    newer.hits.map((h) => h.slot),
    [correct, correct, 0, correct, correct, bad, null, null],
  );
  assert.deepEqual(newer.cells, [
    original,
    original,
    empty,
    original,
    original,
    hopeless,
    hopeless,
    empty,
  ]);
  assert.equal(newer.hits[0].original, original);
  assert.equal(newer.hits[1].reply, null);
  assert.equal(newer.hits[3].reply.encoded, 0);
  assert.equal(newer.hits[5].reply.certified.ties, 2);
  assert.equal(report.cells[0], changed);
  assert.equal(report.hits[0].slot, bad);
  assert.throws(() => client.refine({ ...report, route: "inserted" }));
}
(async () => {
  await numeric();
  await cameraTests();
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
