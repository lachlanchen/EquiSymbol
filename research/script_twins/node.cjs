// A line at a time through the browser runtime. No labels and no external calls.
const fs = require("node:fs"),
  z = require("node:zlib"),
  readline = require("node:readline");
const path = require("node:path");
const m = process.argv[2],
  engine = process.argv[3],
  fingerprint = JSON.parse(process.argv[4]);
const bytes = (s) => new Uint8Array(Buffer.from(s, "base64"));
const send = (d) => process.stdout.write(JSON.stringify(d) + "\n");
function unpack(x) {
  if (x.kind !== "image") return x;
  const { width, height } = x;
  const l = z.inflateSync(bytes(x.gray));
  if (l.length !== width * height || l.length > 16e6)
    throw Error("Unexpected input dimensions");
  const data = new Uint8ClampedArray(l.length * 4);
  for (let i = 0; i < l.length; i++) {
    data[4 * i] = data[4 * i + 1] = data[4 * i + 2] = l[i];
    data[4 * i + 3] = 255;
  }
  return { kind: "image", image: { width, height, data } };
}
async function main() {
  const t = performance.now();
  const { openReader } = require(path.resolve(engine));
  const { book, kernel } = await openReader(
    fs.readFileSync(m),
    fingerprint,
    fs.readFileSync(process.argv[5]),
    JSON.parse(process.argv[6]),
    process.argv[7] === "new",
  );
  const score = kernel.locate;
  let last = null;
  // Capture the last actual language inputs. The return and input surface
  // arrays must still be in the photographed script after this call.
  kernel.locate = (page, query) => {
    last = [page.slice(), query.slice()];
    return score(page, query);
  };
  send({ online: true, ms: performance.now() - t, node: process.version });
  const cache = new Map();
  async function see(x, id) {
    if (cache.has(id)) return cache.get(id);
    const v = await book.surface(unpack(x));
    if (cache.size >= 12) cache.delete(cache.keys().next().value);
    cache.set(id, v);
    return v;
  }
  async function read(x) {
    if (x.op === "frames") {
      const ids = kernel.photograph(bytes(x.ink));
      return { ids: Array.from(ids) };
    }
    last = null;
    if (typeof x.mapped !== "boolean")
      throw Error("Specify whether addresses are shared");
    let stage = "passage",
      p,
      q;
    const start = performance.now();
    const check = (v) =>
      v ? { ...book.summary(v), cuts: v.cuts, keys: v.keys } : null;
    try {
      p = await see(x.page, x.pageId);
      stage = "question";
      q = await see(x.query, x.queryId);
      stage = "interval";
      const mark = performance.now();
      const { answer, ...rest } = book.locate(p, q, x.mapped);
      const spent = performance.now() - mark;
      stage = "packet";
      const out = await book.issue(answer);
      const elapsed = performance.now() - start;
      const again = await book.surface({ kind: "eqr", buffer: out.eqr.buffer });
      const checkOut = await book.issue(again);
      if (
        out.observed.pixels !== checkOut.observed.pixels ||
        out.proposed.pixels !== checkOut.proposed.pixels ||
        out.text !== checkOut.text ||
        !Buffer.from(out.eqr).equals(Buffer.from(checkOut.eqr))
      )
        throw Error("Reused answer lost marks.");
      return {
        status: "chosen",
        p: check(p),
        q: check(q),
        answer: out.text,
        view: out.proposed.pixels,
        source: out.observed.pixels,
        eqr: Buffer.from(out.eqr).toString("base64"),
        ...rest,
        inputsSeen: last,
        reused: true,
        answer_ms: elapsed,
        read_ms: spent,
        ms: performance.now() - start,
      };
    } catch (e) {
      const error = String(e.message);
      // Only an ordinary input refusal can enter the score as unavailable.
      if (
        !/^(No lines|No usable|Use between|Choose |More than|Some print|Use 1 to 960|Too many symbols|Use a stream|Unable to separate)/.test(
          error,
        ) ||
        stage === "packet"
      )
        throw e;
      return {
        status: "unavailable",
        p: check(p),
        q: check(q),
        stage,
        inputsSeen: last,
        error,
        ms: performance.now() - start,
      };
    }
  }
  for await (const line of readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  })) {
    const row = JSON.parse(line);
    send(await read(row));
  }
}
main().catch((err) => {
  console.error(err);
  process.stdin.destroy();
  process.exitCode = 1;
});
