// Build an API per selected checkpoint. Addressed pictures have independent
// storage. Only unchanged cells issued by this renderer carry a spelling.
function expose(engine, codec, checkpoint) {
  const typed = new WeakMap();
  const print = PocketInput.renderer();
  function original(src) {
    if (
      !src ||
      !Number.isInteger(src.width) ||
      !Number.isInteger(src.height) ||
      src.width <= 0 ||
      src.height <= 0 ||
      src.width > 128 ||
      src.height > 128 ||
      !(src.rgba instanceof Uint8Array || src.rgba instanceof Uint8ClampedArray) ||
      src.rgba.length !== 4 * src.width * src.height
    )
      throw Error("Pass one RGBA8 glyph of up to 128 pixels on each side");
    return { width: src.width, height: src.height, rgba: new Uint8Array(src.rgba) };
  }
  function named(g, ink) {
    const y = original(g);
    typed.set(y, ink);
    return y;
  }
  function copy(src) {
    const old = typed.get(src),
      snapshot = original(src);
    if (old && PocketEngine.same(old, snapshot)) typed.set(snapshot, old);
    return snapshot;
  }
  function text(s, face = "serif") {
    if (typeof s !== "string" || !["serif", "sans"].includes(face))
      throw Error("Use text and serif or sans");
    return print(s, face).map((row) => named(row, row));
  }
  function tokens(ids, kind = "native", face = "serif") {
    const row = codec.read(ids, kind);
    return print(row.text, face, row.offsets).map((g) => named(g, g));
  }
  function stream(...parts) {
    const out = [];
    for (const part of parts) {
      if (typeof part === "string") out.push(...text(part));
      else if (Array.isArray(part)) for (const g of part) out.push(copy(g));
      else out.push(copy(part));
      if (out.length > 959) throw Error("Use at most 959 glyphs per field");
    }
    return out;
  }
  function project(items) {
    const checked = stream(items).map((cell) => typed.get(cell) ?? cell);
    return PocketInput.project(checked, codec);
  }
  async function image(source, mode = "auto") {
    if (!["auto", "vertical", "lines", "mark"].includes(mode))
      throw Error("Use auto, lines, vertical or mark");
    const scan = source instanceof Blob ? await PocketCamera.from(source) : source;
    const x = PocketCamera.segment(scan, mode);
    return {
      route: x.route,
      cells: stream(x.cells),
      boxes: x.cells.map((c) => c.bounds?.slice() || null),
    };
  }
  function read(q, p) {
    const source = stream(p),
      win = engine.select(stream(q), source);
    const glyphs = source.slice(win.start, win.start + win.length);
    return {
      glyphs,
      projection: project(glyphs),
      code: win.word,
      start: win.start,
      length: win.length,
      score: win.probability,
    };
  }
  function inspect(q, p, positions, reveal = false) {
    if (typeof reveal !== "boolean") throw Error("Use an explicit reveal flag");
    const holes = new Set(positions);
    const source =
      Array.isArray(p) && !reveal ? p.map((g, i) => (holes.has(i) ? null : copy(g))) : stream(p);
    return engine.inspect(stream(q), source, positions, reveal);
  }
  return Object.freeze({
    checkpoint,
    text,
    tokens,
    stream,
    project,
    image,
    read,
    inspect,
    address: (bits) => PocketEngine.receive(bits),
    png: (cells) => PocketFrame.png(PocketInput.strip(stream(cells))),
    frame: (cells) => PocketFrame.png(PocketFrame.sheet(stream(cells))),
  });
}
