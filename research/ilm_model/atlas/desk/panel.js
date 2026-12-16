async ([text, tokens, merged]) => {
  const api = await EquiSymbolStudy.open();
  const cells = [],
    index = new Map();
  function ref(g) {
    const { width: w, height: h, rgba } = g;
    if (!(rgba instanceof Uint8Array) || rgba.length !== w * h * 4 || !w || !h)
      throw Error("Unknown pixel format");
    let s = "";
    for (let i = 0; i < rgba.length; i += 8192)
      s += String.fromCharCode(...rgba.subarray(i, i + 8192));
    const key = w + "/" + h + "/" + btoa(s);
    if (!index.has(key)) {
      const k = cells.length;
      index.set(key, k);
      cells.push([w, h, key.slice(key.indexOf("/", key.indexOf("/") + 1) + 1)]);
    }
    return index.get(key);
  }
  const addresses = (group) => group.map(ref);
  const press = await api.prepare(text);
  const naked = press.map(({ width, height, rgba }) => ({
    width,
    height,
    rgba: new Uint8Array(rgba),
  }));
  const q = await api.prepare(naked),
    bytes = await api.prepare({ tokens }),
    pieces = await api.prepare({ tokens: merged });
  if (![naked, bytes, pieces, press].every((v) => api.same(v, q)))
    throw Error("Different images at the two interfaces");
  if (
    q.length !== Array.from(text).length ||
    !q.every((g) => Object.keys(g).sort().join() === "height,rgba,width")
  )
    throw Error("Expected anonymous images");
  const inputs = {
    question: addresses(q),
    characters: addresses(press),
    naked: addresses(naked),
    byte_ids: tokens,
    bytes: addresses(bytes),
    merged_ids: merged,
    pieces: addresses(pieces),
  };
  const atlas = {};
  let first = null;
  for (const policy of ["initial", "complete"]) {
    const out = await api.lookup(q, policy),
      r = out.selection;
    if (!first) first = out;
    atlas[policy] = {
      position: r.position,
      page: r.row,
      slots: r.plan,
      returned: r.items.map((t) => (t.ref === null ? null : t.record.png)),
      routes: out.routes,
      view: addresses(out.view),
      reply: addresses(r.reply),
      wire: Array.from(r.wire, (b) => b.toString(16).padStart(2, "0")).join(""),
    };
  }
  const runs = {};
  for (const mode of ["question", "page", "rotated"]) {
    const data = await api.compose(q, mode, first);
    if (
      data.source !== null ||
      data.mode !== mode ||
      !api.same(data.original, q)
    )
      throw Error("Wrong attachment");
    const { sheet, offset, question } = data;
    const { result, plates } = await api.write(data, { maximum: 192 });
    const ledger = addresses(result.events.flatMap((e) => e.cells));
    const out = await api.read(result.events);
    if (out.cells.length !== ledger.length)
      throw Error("Missing text position");
    const events = result.events.map(({ cells, logits, ...r }) => ({
      ...r,
      cells: addresses(cells),
      binary32: [...new Uint32Array(new Float32Array(logits).buffer)],
    }));
    const serialize = ({ record, ...p }) => ({
      ...p,
      png: record.png,
      raster: record.raster,
    });
    runs[mode] = {
      offset,
      input: addresses(question),
      sheet: {
        row: sheet.row,
        cells: addresses(sheet.cells),
        rotated: sheet.rotated,
        plates: sheet.plates.map(serialize),
      },
      events,
      ledger,
      stop: result.stop,
      size: result.size,
      lifted: plates.map(serialize),
      ms: result.ms,
      readout: {
        opaque: out.cells.filter((x) => x.ids === null).length,
        ids: out.ids,
        text: out.text,
      },
    };
  }
  return { cells, inputs, atlas, runs };
};
