// The scorer gets pixel statistics and line indices only. Preserve the original
// crop at every address; a name is optional and never supplied to the scorer.
const AddressBook = (() => {
  "use strict";
  const must = (test, why) => {
    if (!test) throw Error(why);
  };
  function byte(s) {
    return Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  }
  function check(seq, limit = 16384) {
    must(Array.isArray(seq) && seq.length > 0 && seq.length <= limit, "Empty or overlong visual stream");
    let area = 0;
    for (const a of seq) {
      must(
        Number.isInteger(a.width) &&
          a.width > 0 &&
          Number.isInteger(a.height) &&
          a.height > 0 &&
          a.width <= 16384 &&
          a.height <= 16384,
        "Missing picture",
      );
      area += a.width * a.height;
      must(
        area <= 32e6 && a.rgba instanceof Uint8Array && a.rgba.length === a.width * a.height * 4,
        "Invalid or oversize pixels",
      );
    }
    return seq;
  }
  function bare(c) {
    return { width: c.width, height: c.height, rgba: Uint8Array.from(c.rgba) };
  }
  function field(raw) {
    check([raw]);
    if (PocketFrame.tagged(raw)) return { cells: PocketFrame.read(raw), route: "frame" };
    must(raw.width * raw.height <= 5e6, "Use a scan up to five megapixels");
    const s = PocketColumn.prepare(raw),
      grid = PocketColumn.bands(s);
    const bands = PocketColumn.locate(s, grid.bands, true);
    let count = 0,
      area = 0;
    const cells = bands.flatMap((p, line) =>
      p.phase.boxes.map(([a, b, c, d]) => {
        area += (c - a) * (d - b);
        must(++count <= 16384 && area <= 32e6, "Too many regions");
        return { ...PocketFrame.crop(raw, a, b, c - a, d - b), line, bounds: [a, b, c, d] };
      }),
    );
    return { cells: check(cells), route: grid.v ? "columns" : "lines", tilt: grid.tilt };
  }
  function decode(seq, choice) {
    if (choice.code === -2) return { ...choice, cells: [], position: null, bounds: null, packet: null };
    const packet = PocketScroll.encode(Math.floor(choice.code / 32), (choice.code % 32) + 1);
    const { start, length } = PocketScroll.decode(packet);
    const chosen = PocketScroll.cells(packet, seq);
    must(
      chosen.length === length && chosen.every((c) => c.line === chosen[0].line),
      "Invalid selected row",
    );
    const bounds = chosen.every((c) => c.bounds)
      ? [0, 1, 2, 3].map((i) => (i < 2 ? Math.min : Math.max)(...chosen.map((c) => c.bounds[i])))
      : null;
    return { ...choice, packet, position: [start, length], cells: chosen.map(bare), bounds };
  }
  function fingerprint(cells) {
    const { bank, ids } = PocketEngine.unique(check(cells));
    return PocketSheet.fingerprint(bank, ids);
  }
  async function file(f, side = "source") {
    if (f.type === "text/html" || /\.html?$/i.test(f.name || ""))
      return { cells: check(await PocketSheet.read(f)), route: "sheet" };
    const raw = await PocketCamera.from(f);
    if (PocketFrame.tagged(raw)) return { cells: PocketFrame.read(raw), route: "frame" };
    if (side === "key") return { ...PocketCamera.segment(raw), photo: raw };
    return { ...field(raw), photo: raw };
  }
  async function open(pack = JSON.parse(document.getElementById("weights").textContent)) {
    const binary = byte(pack.kernel),
      w = byte(pack.model),
      k = byte(pack.filter),
      v = byte(pack.vision);
    PocketColumn.load(k, v);
    const model = Address.reader(binary, w);
    const page = () => new Blob([byte(pack.page)], { type: "image/png" });
    const codec = PocketInput.tokens(byte(pack.dictionary));
    const print = PocketInput.renderer();
    const atlas = PocketFrame.read(
      await PocketFrame.pixels(new Blob([byte(pack.press)], { type: "image/png" })),
    );
    must(atlas.length === 95, "Wrong printing atlas");
    function keys(input, style = "trained", offset = null) {
      must(typeof input === "string" && input.length > 0 && input.length <= 256, "Supply a short key");
      if (style === "trained" && /^[\x20-\x7e]+$/.test(input)) {
        return check(
          Array.from(input, (c) => bare(atlas[c.charCodeAt(0) - 32])),
          24,
        );
      }
      return check(print(input, style === "sans" ? "sans" : "serif", offset).map(bare), 24);
    }
    function tokens(list, kind = "native", style = "trained") {
      const r = codec.read(list, kind);
      return keys(r.text, style, r.offsets);
    }
    let serial = 0;
    function install(cells) {
      const seq = check(cells).map((c) => ({
        ...bare(c),
        line: c.line ?? 0,
        ...(c.bounds ? { bounds: Array.from(c.bounds) } : {}),
      }));
      const now = ++serial,
        count = model.install(Address.samples(seq));
      function ask(query) {
        must(serial === now, "The loaded field has changed");
        const k = typeof query === "string" ? keys(query) : check(query, 24);
        const decision = model.predict(Address.samples(k, true).raw);
        const [first, second] = decision.map((d) => decode(seq, d));
        return { first, second, present: first.code >= 0 && second.code >= 0 };
      }
      return Object.freeze({ count, ask });
    }
    return Object.freeze({
      field,
      file,
      page,
      install,
      keys,
      tokens,
      fingerprint,
      encode: (s) => codec.encode(s),
      frame: (cells) => PocketFrame.png(PocketFrame.sheet(check(cells, 960))),
      sheet: (cells) => PocketSheet.sheet(check(cells, 8192)),
      read: (packet, seq) => PocketScroll.cells(packet, check(seq)).map(bare),
      wasmBytes: binary.byteLength + k.byteLength,
      weightBytes: w.byteLength + v.byteLength,
    });
  }
  return Object.freeze({ open });
})();
window.AddressBook = AddressBook;
