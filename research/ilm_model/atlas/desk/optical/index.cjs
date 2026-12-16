// File access for numerical replay. Browser code uses the same two modules.
"use strict";
const fs = require("node:fs"),
  path = require("node:path"),
  { createHash } = require("node:crypto");
const kernel = new Function(
  fs.readFileSync("radial/offline/recheck.js", "utf8") +
    ";return OpticalCheck;",
)();
const Scan = require(path.resolve("radial/offline/line_scan.js"));
const assert = require("node:assert/strict");
const read = (root, name) => fs.readFileSync(path.join(root, name));
const write = (root, name, v) =>
  fs.writeFileSync(path.join(root, name), v, { flag: "wx" });
const hex = (v) => createHash("sha256").update(v).digest("hex");
const sec = () => performance.now() / 1e3;
const bytes = (v) => Buffer.from(v.buffer, v.byteOffset, v.byteLength);
function files(directory, diagnostic, load = true) {
  const get = (name) => read(directory, name);
  const reply = {
    wasm: get(diagnostic ? "diagnostic" : "wasm"),
    weights: get("weights"),
  };
  if (load)
    Object.assign(reply, {
      descriptors: get("descriptors"),
      scales: get("scales"),
    });
  return reply;
}
function restore(directory, atlas) {
  const get = (name) => read(directory, "line-" + name);
  return Scan.restore(
    { wasm: get("wasm"), weights: get("weights"), checks: get("checks") },
    atlas,
  );
}
async function build(dir, ext, limit) {
  const atlas = read(dir, "atlas");
  const cases = [...Array(Math.min(129, limit)).keys()].map((i) => {
    const g = kernel.standard(atlas, i + 1);
    // Three simultaneous tests: exact print, a faded diagonal, partial dropout.
    if (i % 3 === 1)
      for (let j = 0; j < 1024; j++)
        if ((j * i) % 19 === 1) g.rgba[j * 4 + 3] = 23;
    if (i % 3 === 2)
      for (let j = 0; j < 1024; j++) {
        const x = j % 32,
          y = Math.floor(j / 32);
        if (Math.abs(x + y - 31) <= 1) g.rgba[j * 4 + 3] = 0;
      }
    return g;
  });
  const manual = JSON.parse(read(dir, "external.json"));
  cases.push({ ...manual, rgba: read(dir, "external") });
  const masks = new Uint8Array(limit * 1024),
    features = new Float32Array(limit * 64);
  let start = sec();
  const dense = await kernel.system(files(dir, true, false), atlas, limit);
  const diagnosticRestore = sec() - start;
  start = sec();
  const table = dense.compile((i, mask, f) => {
    masks.set(mask, i * 1024);
    features.set(f, 64 * i);
  });
  const build = sec() - start;
  write(dir, "dense", bytes(features));
  write(dir, "masks", masks);
  write(dir, "descriptors", table.descriptors);
  write(dir, "scales", table.scales);
  start = sec();
  const client = await kernel.system(files(dir, false), atlas, limit);
  const clientRestore = sec() - start;
  start = sec();
  for (let i = 0; i < limit; i++) {
    const z = client.measure(kernel.standard(atlas, i + 1));
    assert(
      bytes(z.mask).equals(bytes(masks.subarray(1024 * i, 1024 * (i + 1)))),
    );
    assert(
      bytes(z.vector).equals(bytes(features.subarray(64 * i, 64 * (i + 1)))),
    );
  }
  const regenerated = sec() - start;
  const returns = cases.map((g, i) => {
    const m = client.measure(g),
      z = dense.read(g, "all"),
      s = client.read(g, "certified");
    assert(z && s && m.vector);
    assert.deepEqual(z.exhaustive, s.certified);
    assert.deepEqual(z.approximate, s.approximate);
    assert.equal(z.possible, s.possible);
    assert.equal(z.checked, s.checked);
    return {
      i,
      original: hex(g.rgba),
      mask: hex(m.mask),
      query: Array.from(m.vector),
      ...z,
    };
  });
  const status = {
    node: process.version,
    diagnosticRestore,
    clientRestore,
    build,
    regenerated,
    returns,
  };
  write(ext, "verification.json", JSON.stringify(status));
}
module.exports = {
  files,
  restore,
  read,
  write,
  hex,
  kernel,
  bytes,
  sec,
  assert,
};
if (require.main === module)
  build(process.argv[2], process.argv[2], Number(process.argv[3])).catch(
    (e) => {
      console.error(e);
      process.exitCode = 1;
    },
  );
