// Five already-compressed or tiny files delivered together. ZIP, method 0.
// Entry names are fixed by the edition and are never supplied by the user.
const FormExport = (() => {
  "use strict";
  const names = ["ask.html", "glyphs.html", "glyphs.png", "selection.json", "address.bin"];
  const crcTable = Uint32Array.from({ length: 256 }, (_, x) => {
    for (let j = 0; j < 8; j++) x = (x >>> 1) ^ (x & 1 ? 0xedb88320 : 0);
    return x >>> 0;
  });
  function crc(content) {
    let x = -1;
    for (const c of content) x = (x >>> 8) ^ crcTable[(x ^ c) & 255];
    return (x ^ -1) >>> 0;
  }
  function write(contents) {
    if (
      contents.length !== names.length ||
      !(contents[4] instanceof Uint8Array) ||
      contents[4].length !== 46
    )
      throw Error("Expected one complete selection");
    const out = [],
      index = [];
    let base = 0,
      n = 0;
    contents.forEach((data, i) => {
      if (!(data instanceof Uint8Array) || !data.length || data.length > 64 * 1024 * 1024)
        throw Error("Invalid component size");
      const name = new TextEncoder().encode(names[i]);
      const local = new Uint8Array(30 + name.length),
        archive = new Uint8Array(46 + name.length);
      const head = new DataView(local.buffer),
        record = new DataView(archive.buffer);
      head.setUint32(0, 0x04034b50, true);
      head.setUint16(4, 20, true);
      head.setUint16(12, 33, true); // A stable date, 1 January 1980
      head.setUint32(14, crc(data), true);
      head.setUint32(18, data.length, true);
      head.setUint32(22, data.length, true);
      head.setUint16(26, name.length, true);
      local.set(name, 30);
      record.setUint32(0, 0x02014b50, true);
      record.setUint16(4, 20, true);
      archive.set(local.subarray(4, 30), 6);
      record.setUint32(42, base, true);
      archive.set(name, 46);
      base += local.length + data.length;
      n += archive.length;
      out.push(local, data);
      index.push(archive);
    });
    const tail = new Uint8Array(22),
      d = new DataView(tail.buffer);
    d.setUint32(0, 0x06054b50, true);
    d.setUint16(8, contents.length, true);
    d.setUint16(10, contents.length, true);
    d.setUint32(12, n, true);
    d.setUint32(16, base, true);
    return new Blob([...out, ...index, tail], { type: "application/zip" });
  }
  async function save(question, reply, record, word) {
    const enc = new TextEncoder();
    const values = await Promise.all([
      PocketSheet.sheet(question),
      PocketSheet.sheet(reply),
      PocketFrame.png(PocketFrame.sheet(reply, Math.min(14, reply.length))),
      JSON.stringify(record, null, 2) + "\n",
      word,
    ]);
    const contents = await Promise.all(
      values.map(async (x) =>
        typeof x === "string"
          ? enc.encode(x)
          : x instanceof Blob
            ? new Uint8Array(await x.arrayBuffer())
            : x,
      ),
    );
    return write(contents);
  }
  return Object.freeze({ write, save });
})();
if (typeof module !== "undefined") module.exports = FormExport;
