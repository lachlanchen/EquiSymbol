// The same implementation and model bytes as the local worker. Only the probe
// commands can supply a clamped prefix. Ordinary writes have no such access.
const fs = require("node:fs"),
  zlib = require("node:zlib");
function send(v) {
  process.stdout.write(JSON.stringify(v) + "\n");
}
function serialize(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString(
    "base64",
  );
}
function input(x) {
  if (x.kind === "image") {
    const a = zlib.inflateSync(Buffer.from(x.z, "base64"), {
      maxOutputLength: 64000000,
    });
    if (a.length !== x.width * x.height * 4) throw Error("Truncated image");
    return {
      kind: "image",
      image: {
        width: x.width,
        height: x.height,
        data: new Uint8ClampedArray(a.buffer, a.byteOffset, a.length),
      },
    };
  }
  if (["eqg", "eqr"].includes(x.kind))
    return {
      kind: x.kind,
      buffer: Uint8Array.from(Buffer.from(x.data, "base64")).buffer,
    };
  return x;
}
async function main() {
  const begin = performance.now(),
    common = await openReader(
      fs.readFileSync(process.argv[2]),
      JSON.parse(process.argv[3]),
    );
  const ready = performance.now();
  const probing = process.argv[5] === "probe";
  let debug;
  const writer = await installWriter(
    fs.readFileSync(process.argv[4]),
    common,
    penSpec(),
    probing ? (d) => (debug = d) : null,
  );
  const loaded = performance.now();
  const book = common.book;
  send({
    read_ms: ready - begin,
    load_ms: loaded - ready,
    memory: writer.memory,
    rss: process.memoryUsage().rss,
  });
  function probe({ ids, prefix }) {
    const { api } = debug,
      m = api.memory.buffer;
    new Int32Array(m, api.address(1), 96).set(ids);
    if (ids.length !== api.read(ids.length)) throw Error("Invalid input");
    const encoder = serialize(
        new Float32Array(m, api.address(3), ids.length * 512),
      ),
      chosen = [],
      scores = [],
      states = [];
    for (const prev of prefix) {
      const k = api.commit(prev);
      if (k < 1) throw Error("Bad action");
      chosen.push(k);
      states.push(serialize(new Float32Array(m, api.address(4), 512)));
      scores.push(serialize(new Float32Array(m, api.address(2) + 4, 8287)));
    }
    return { encoder, scores, states, chosen };
  }
  for await (const line of require("node:readline").createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  })) {
    const req = JSON.parse(line);
    if (probing && req.probe) {
      send(probe(req));
      continue;
    }
    const source = input(req.page),
      start = performance.now();
    let p;
    try {
      p = await book.surface(source);
    } catch (err) {
      if (req.page.kind !== "image") throw err;
      send({
        error: String(err),
        status: "unread",
        elapsed: performance.now() - start,
      });
      continue;
    }
    const camera = performance.now() - start;
    const seen = await book.issue(p),
      body = serialize(seen.eqr);
    const sourceFinish = performance.now() - start;
    const meta = {
      source: body,
      cuts: p.cuts ?? null,
      camera,
      source_ms: sourceFinish,
    };
    let edit;
    if (probing && req.edit) {
      const patch = await book.surface(input(req.edit));
      if (patch.keys.length !== 1) throw Error("Expected one mark");
      edit = (index, v) => (index === 0 ? patch.reading[0] : v);
    }
    let response;
    try {
      response = await writer.write(p, {
        many: req.many ?? false,
        replace: edit,
      });
    } catch (e) {
      if (
        ![
          "Too many marks for a single translation.",
          "The writer needs readable English print.",
        ].includes(e.message)
      )
        throw e;
      send({
        ...meta,
        error: e.message,
        status: "unwritable",
        elapsed: performance.now() - start,
      });
      continue;
    }
    const { response: out, elapsed, ...rest } = response;
    send({
      ...rest,
      ...meta,
      status: "ready",
      write_ms: elapsed,
      elapsed: performance.now() - start,
      output: out ? serialize(out.eqr) : null,
      text: out ? out.text : "",
      anonymous: out ? out.anonymous : 0,
      rss: process.memoryUsage().rss,
    });
  }
}
main().catch((e) => {
  console.error(e.stack);
  process.exitCode = 1;
});
