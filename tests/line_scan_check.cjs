// Verify the exact tiled path against an independent untiled evaluation
// and the original library. The temporary files contain fixtures only.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const scanner = require("../radial/offline/line_scan.js");
const input = process.argv[2];
const file = (name) => path.join(input, name);
const read = (name) => new Uint8Array(fs.readFileSync(file(name)));
const save = (name, array) =>
  fs.writeFileSync(
    file(name),
    Buffer.from(array.buffer, array.byteOffset, array.byteLength),
  );
const blob = {
  wasm: read("wasm"),
  weights: read("weights"),
  checks: read("checks"),
};
const digest = (cell) =>
  require("node:crypto").createHash("sha256").update(cell.rgba).digest("hex");

async function run() {
  const api = await scanner.restore(blob, read("atlas"));
  const specs = JSON.parse(fs.readFileSync(file("inventory.json"), "utf8"));
  const encode = read("codes");
  for (let i = 0; i < 28534; i++) {
    const words = Array.from(encode.subarray(i * 8, i * 8 + 8));
    const a = (i >> 3) % 8,
      b = (a + 1 + (i % 7)) % 8;
    words[a] = (words[a] + 1) % 13;
    words[b] = (words[b] + 11) % 13;
    const d = scanner.correct(words, blob.checks);
    assert.equal(d.slot, i || null);
    assert.equal(d.errors, 2);
  }
  for (const width of [2, 16, 128, 508, 512, 514, 672, 988, 1024, 2048]) {
    const band = {
      width,
      pixels: Uint8Array.from(
        { length: 32 * width },
        (_, i) => (i * 407 + 5641 + (i >> 3) * 23) % 256,
      ),
    };
    const first = api.predict(band, width > 1024 ? 373 : width / 2);
    for (const cut of [51, 62, 256]) {
      const other = api.predict(band, cut);
      assert.deepEqual(other.loc, first.loc);
      assert.deepEqual(other.symbols, first.symbols);
    }
    save(width + "-coords", first.loc);
    save(width + "-codes", first.symbols);
  }
  const results = [];
  for (const { id, width, height, blank } of specs) {
    const page = { width, height, rgba: read(id + ".rgba") };
    if (blank) {
      assert.throws(() => api.scan(page), /No horizontal ink/);
      continue;
    }
    const d = scanner.darkness(page);
    save(id + ".dark", d);
    const bands = scanner.lines(d, width, height);
    bands.forEach(([top, bottom], i) => {
      const b = scanner.normalize(d, width, top, bottom);
      save(id + "-" + i + ".band", b.pixels);
    });
    for (const view of ["flat", "lines", "cuts"]) {
      const a = api.scan(page, view);
      const rows = a.hits.map((p) => [
        p.line,
        p.i,
        p.box,
        p.digits,
        p.slot,
        p.errors,
        p.position,
        digest(p.original),
      ]);
      const cells = a.cells.map((g) => [g.width, g.height, digest(g)]);
      results.push({ id, view, rows, cells, positions: a.positions, bands });
    }
  }
  fs.writeFileSync(file("read.json"), JSON.stringify(results));
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
