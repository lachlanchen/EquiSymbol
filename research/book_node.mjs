// Bind the original browser functions above this program. No label dictionary
// or model answer is passed to the worker.
import fs from "node:fs";
import { webcrypto as crypto } from "node:crypto";
import { performance } from "node:perf_hooks";

function input(n, end = false) {
  const buf = Buffer.alloc(n);
  let pos = 0;
  while (pos < n) {
    const got = fs.readSync(0, buf, pos, n - pos);
    if (got === 0) {
      if (end && !pos) return null;
      throw new Error("Short worker input");
    }
    pos += got;
  }
  return buf;
}
function send(u) {
  const b = Buffer.from(u.buffer, u.byteOffset, u.byteLength),
    header = Buffer.alloc(4);
  header.writeUInt32LE(b.length);
  for (const blk of [header, b]) {
    let done = 0;
    while (done < blk.length) {
      const n = fs.writeSync(1, blk, done, blk.length - done);
      if (!n) throw new Error("Short worker output");
      done += n;
    }
  }
}
const payload = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
const reader = await PocketEngine.restore(payload);
send(Buffer.from(reader.parameters, "hex"));
for (;;) {
  const h = input(8, true);
  if (!h) break;
  const [question, page] = await Promise.all(
    [0, 4].map((j) => PocketSheet.read(new Blob([input(h.readUInt32LE(j))]))),
  );
  const bands = [];
  const start = performance.now();
  const { decision, answer } = PocketScroll.select(reader, question, page, (l, r, obs, record) =>
    bands.push(record.scores),
  );
  const ms = performance.now() - start;
  const { packet, positions, ...fields } = decision;
  send(Buffer.from(JSON.stringify({ ms, ...fields })));
  send(packet);
  send(positions);
  send(Buffer.from(await PocketSheet.sheet(answer)));
  for (const g of bands) send(g);
}
