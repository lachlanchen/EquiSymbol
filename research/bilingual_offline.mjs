// The parent prepends the unchanged browser engine and comparison module.
import fs from "node:fs";
import { webcrypto as crypto } from "node:crypto";
import { performance } from "node:perf_hooks";

function recv(length, end = false) {
  const buf = Buffer.allocUnsafe(length);
  let i = 0;
  while (i < length) {
    const n = fs.readSync(0, buf, i, length - i);
    if (n === 0) {
      if (end && i === 0) return null;
      throw new Error("Truncated input");
    }
    i += n;
  }
  return buf;
}
function send(src) {
  const v = Buffer.from(src.buffer, src.byteOffset, src.byteLength);
  let i = 0;
  while (i < v.length) {
    const n = fs.writeSync(1, v, i, v.length - i);
    if (!n) throw new Error("Lost output");
    i += n;
  }
}
const html = fs.readFileSync(process.argv[2], "utf8");
const pack = JSON.parse(html.split('<script type="application/json" id="pack">')[1].split("</script>")[0]);
const panel = await PocketPanel.load(pack);
for (const key of PocketPanel.names) {
  send(Buffer.from(panel[key].engine.parameters, "hex"));
}
for (;;) {
  const head = recv(16, true);
  if (head === null) break;
  const [q, n, k, erase] = [0, 4, 8, 12].map((p) => head.readUInt32LE(p));
  if (!q || q >= n || n > 960 || !k || k > n || erase > 1) throw new Error("Invalid observation");
  const src = recv(n * 4);
  let obs = { q, ids: new Int32Array(src.buffer, src.byteOffset, n), ink: recv(k * 256) };
  if (erase) {
    const start = performance.now();
    obs = PocketPanel.hide(obs);
    send(new Float64Array([performance.now() - start]));
    send(obs.ids);
    send(obs.ink);
  }
  for (const name of PocketPanel.names) {
    const start = performance.now();
    const { win, scores, geometry } = panel[name].engine.score(obs, true);
    const end = performance.now();
    send(new Float64Array([win.probability, win.second?.probability ?? 0, end - start]));
    send(win.word);
    send(geometry);
    send(scores);
  }
}
