import { webcrypto } from "node:crypto";
if (!globalThis.crypto) globalThis.crypto = webcrypto;
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import {
  decompress,
  loadEngine,
  openBook,
  align,
} from "../../docs/eyes/reader.mjs";
import { printText, unroll, rgba } from "../../docs/eyes/retina.mjs";
const path = process.argv[2],
  dir = join(path, "..");
const { loadCarrier } = await import(join(process.cwd(), dir, "carrier.mjs"));
const read = async (name) => new Uint8Array(await readFile(join(dir, name)));
const bundle = async (name) => decompress(await read(name));
const wasm = await readFile("docs/eyes/eye.wasm");
const net = await loadEngine(
  wasm,
  await read("eye.bin"),
  await bundle("alphabet.bin"),
);
const book = await openBook(await bundle("plates.bin"));
const codec = await loadCarrier(
  JSON.parse(new TextDecoder().decode(await bundle("packet.bin"))),
);
const test = JSON.parse(await readFile(join(path, "cases.json")));
let diff = 0,
  same = 0,
  typed = 0,
  worst = 0,
  total = 0,
  elapsed = 0;
for (const r of test) {
  const img = {
    w: r.w,
    h: r.h,
    pixels: await readFile(join(path, r.i + ".grey")),
  };
  if (r.text) {
    const plane = printText(net.font, r.text).image;
    assert.equal(plane.w, r.w);
    assert.equal(plane.h, r.h);
    assert.equal(Buffer.compare(plane.pixels, img.pixels), 0);
    typed++;
  }
  const view = unroll(img);
  const before = performance.now();
  const native = new Float32Array(
    new Uint8Array(await readFile(join(path, r.i + ".pred"))).buffer,
  );
  const input = await readFile(join(path, r.i + ".plane"));
  const local = net.forward(input);
  elapsed += performance.now() - before;
  for (const [j, v] of local.entries())
    diff = Math.max(diff, Math.abs(v - native[j]));
  if (Buffer.compare(view.input, input) === 0) same++;
  else {
    let count = 0;
    for (const [j, v] of view.input.entries())
      if (v !== input[j]) {
        count++;
        worst = Math.max(worst, Math.abs(v - input[j]));
      }
    total += count;
    console.error(r.i, count, view.shear - r.shear);
  }
}
// A known fixture with a single correct CTC path and one repeated frame.
const logits = new Float32Array(2560).fill(-15);
for (let j = 0; j < 256; j++)
  logits[10 * j + ([5, 6].includes(j) ? 2 : j === 12 ? 3 : 0)] = 15;
const summary = align(logits);
assert.deepEqual(summary.codes, [2, 3]);
const marks = book.entries.get("馬");
const result = book.bind({
  title: "馬",
  order: { confident: true, captions: marks.map((m) => m.key) },
});
assert.equal(result.status, "complete");
const packet = await codec.pack(result.marks.map((m) => rgba(m.image)));
const recovered = await codec.open(packet);
assert.deepEqual(
  recovered.cells.map((c) => c.sha),
  marks.map((a) => a.digest),
);
await writeFile(join(path, "transport.eqg"), packet);
console.log(
  JSON.stringify({
    typed,
    shots: test.length,
    same,
    diff,
    err: 1 - summary.mass,
    changed: total,
    worst,
    forward_ms: elapsed / test.length,
  }),
);
