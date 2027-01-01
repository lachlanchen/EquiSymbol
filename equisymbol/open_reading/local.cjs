// Concatenated *locally* to the audited inference engine by tools/read_glyphs.py.
const fs = require("node:fs");
const zlib = require("node:zlib");
const readline = require("node:readline");

async function drive() {
  const reader = (
    await openReader(
      fs.readFileSync(process.argv[2]),
      JSON.parse(process.argv[3]),
    )
  ).book;
  const wire = (arr) => Buffer.from(arr).toString("base64");
  const answer = (value) => process.stdout.write(JSON.stringify(value) + "\n");
  function unpack(x) {
    if (x.kind === "image") {
      const { width, height } = x;
      const data = zlib.inflateSync(Buffer.from(x.z, "base64"), {
        maxOutputLength: 64000000,
      });
      return {
        kind: x.kind,
        image: {
          width,
          height,
          data: new Uint8ClampedArray(
            data.buffer,
            data.byteOffset,
            data.byteLength,
          ),
        },
      };
    }
    if (x.kind === "eqr" || x.kind === "eqg")
      return {
        kind: x.kind,
        buffer: Uint8Array.from(Buffer.from(x.data, "base64")).buffer,
      };
    return x;
  }
  function layer(glyphs, stream) {
    const tiles = glyphs.map(({ w, h }) => [w, h]);
    let x = 0,
      y = 0,
      height = 0,
      width = 0;
    const positions = [];
    for (const [w, h] of tiles) {
      if (x > 0 && (x + w > 1200 || h > 128 || height > 128)) {
        y += height + 4;
        x = 0;
        height = 0;
      }
      positions.push([x, y]);
      x += w;
      height = Math.max(height, h);
      width = Math.max(width, x);
    }
    const cells = Buffer.concat(
      glyphs.map((p) =>
        Buffer.from(p.data.buffer, p.data.byteOffset, p.data.byteLength),
      ),
    );
    return {
      sha256: stream.pixels,
      objects: stream.objects,
      eqg: wire(stream.data),
      ids: stream.objects ? null : stream.ids,
      tiles,
      positions,
      width,
      height: y + height,
      z: wire(zlib.deflateSync(cells)),
    };
  }
  answer({ ready: true });
  for await (const line of readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  })) {
    try {
      const { page, question } = JSON.parse(line);
      const input = await reader.surface(unpack(page));
      const query = question ? await reader.surface(unpack(question)) : null;
      const {
        first,
        end,
        logMass,
        runs,
        answer: section,
      } = query
        ? reader.locate(input, query)
        : { first: 0, end: input.keys.length, answer: input };
      const data = await reader.issue(section);
      answer({
        text: data.text,
        count: data.count,
        anonymous: data.anonymous,
        bounds: [first, end],
        cuts: section.cuts ?? null,
        proposed: layer(section.reading, data.proposed),
        original: layer(section.original, data.observed),
        page: reader.summary(input),
        question: query ? reader.summary(query) : null,
        logMass,
        runs,
        eqr: wire(data.eqr),
      });
    } catch (e) {
      answer({ error: e.message || String(e) });
    }
  }
}
drive().catch((e) => {
  console.error(e.message);
  process.exitCode = 1;
});
