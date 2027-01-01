// Private evaluation. The original and automatic engines are unmodified.
// Each process restores just one model with no access to the answer store.
const fs = require("node:fs"),
  z = require("node:zlib"),
  readline = require("node:readline");
const entry = require(require("node:path").resolve(process.argv[3]));
const send = (x) => process.stdout.write(JSON.stringify(x) + "\n");

function decode(x) {
  const { width: w, height: h, n } = x;
  const arr = z.inflateSync(Buffer.from(x.data, "base64"));
  // This fixture transport accepts the full page. plane() inside both
  // unmodified cameras enforces the actual 16 megapixel limit.
  if (![1, 3].includes(n) || arr.length !== n * w * h || w * h > 64e6)
    throw Error("Wrong input");
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    for (let k = 0; k < 3; k++)
      data[i * 4 + k] = arr[n * i + (n === 1 ? 0 : k)];
    data[i * 4 + 3] = 255;
  }
  return {
    kind: "image",
    image: { width: w, height: h, data, oracle: x.oracle },
  };
}

async function main() {
  const start = performance.now();
  if (process.argv[2] === "profiles") {
    send({ ready: true, ms: performance.now() - start });
    for await (let raw of readline.createInterface({
      input: process.stdin,
      crlfDelay: Infinity,
    })) {
      const image = decode(JSON.parse(raw)).image;
      const now = performance.now();
      const result = entry.profile(image);
      result.ms = performance.now() - now;
      send(result);
    }
    return;
  }
  const { book } = await entry.openReader(
    fs.readFileSync(process.argv[2]),
    JSON.parse(process.argv[4]),
  );
  send({ ready: true, ms: performance.now() - start, node: process.version });
  let cache = null;
  function summary(v) {
    return v
      ? { ...book.summary(v), cuts: v.cuts, keys: v.keys, aligned: v.aligned }
      : null;
  }
  for await (let raw of readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  })) {
    const job = JSON.parse(raw);
    if (job.page) cache = null;
    const source = job.page ? decode(job.page) : null;
    const question = job.question ? decode(job.question) : null;
    let p,
      q,
      stage = "page";
    const now = performance.now();
    try {
      if (source) {
        p = await book.surface(source);
        cache = p;
      } else {
        p = cache;
        if (!p) throw Error("Missing passage");
      }
      let selected = { answer: p, first: 0, end: p.keys.length };
      if (question) {
        stage = "question";
        q = await book.surface(question);
        stage = "interval";
        selected = book.locate(p, q);
      }
      const { answer, ...span } = selected;
      stage = "packet";
      const result = await book.issue(answer);
      const ms = performance.now() - now;
      const again = await book.surface({
        kind: "eqr",
        buffer: result.eqr.buffer,
      });
      const probe = await book.issue(again);
      if (
        probe.observed.pixels !== result.observed.pixels ||
        probe.proposed.pixels !== result.proposed.pixels ||
        probe.text !== result.text ||
        probe.count !== result.count
      )
        throw Error("Packets must replay");
      send({
        p: summary(p),
        q: summary(q),
        status: "chosen",
        cached: !source,
        ...span,
        answer: result.text,
        view: result.proposed.pixels,
        source: result.observed.pixels,
        marks: result.count,
        eqr: Buffer.from(result.eqr).toString("base64"),
        ms,
        reopen_ms: performance.now() - now - ms,
      });
    } catch (err) {
      const message = err.message || String(err);
      if (
        stage === "packet" ||
        !/^(No lines|No usable|Use between|Choose |More than|Some print|Use 1 to 960|Too many symbols|Use a stream|Unable to separate)/.test(
          message,
        )
      )
        throw err;
      send({
        p: summary(p),
        q: summary(q),
        status: "unavailable",
        stage,
        error: message,
        ms: performance.now() - now,
      });
    }
  }
}
main().catch((e) => {
  console.error(e);
  process.stdin.destroy();
  process.exitCode = 1;
});
