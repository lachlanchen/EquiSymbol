// The checker concatenates the same core.js and this driver in a temporary
// ES module. No replacement math or second network implementation.
import fs from "node:fs";
import { webcrypto as crypto } from "node:crypto";
import { performance } from "node:perf_hooks";

function read(size, allowEnd = false) {
  const out = Buffer.allocUnsafe(size);
  let n = 0;
  while (n < size) {
    const k = fs.readSync(0, out, n, size - n);
    if (!k) {
      if (allowEnd && !n) return null;
      throw new Error("Incomplete message");
    }
    n += k;
  }
  return out;
}
function send(data) {
  const b = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
  let n = 0;
  while (n < b.length) {
    const k = fs.writeSync(1, b, n, b.length - n);
    if (!k) throw new Error("Incomplete write");
    n += k;
  }
}
const bundle = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
const net = await PocketEngine.restore(bundle);
send(Buffer.from(net.parameters, "hex"));
for (;;) {
  const head = read(12, true);
  if (head === null) break;
  const [q, n, k] = [0, 4, 8].map((i) => head.readUInt32LE(i));
  if (q < 1 || n <= q || n > 960 || k < 1 || k > n) throw new Error("Shape mismatch");
  const ids = read(n * 4);
  const item = { q, ids: new Int32Array(ids.buffer, ids.byteOffset, n), ink: read(k * 256) };
  const t0 = performance.now();
  const { win, scores, geometry } = net.score(item, true);
  const t1 = performance.now();
  send(new Float64Array([win.probability, win.second?.probability ?? 0, t1 - t0]));
  send(win.word);
  send(geometry);
  send(scores);
}
