// Input adapters return synchronized arrays of immutable image cells.
// The only question-dependent operation is locate(). It returns a cut.
function createBook(kernel, wire) {
  const scan = scanPrint(kernel, { alphabet: wire.alphabet });
  const mark = (t) => wire.name(t) ?? "\uFFFC";
  const named = (g) => wire.imageKey(wire.name(g));
  const cleaned = (x) =>
    x
      .normalize("NFKC")
      .replace(/[‐‑–—−]/g, "-")
      .replace(/[‘’]/g, "'")
      .replace(/[“”]/g, '"')
      .replace(/\s/gu, " ")
      .replace(/[\p{C}\p{Zl}\p{Zp}]/gu, "")
      .replace(/ +/g, " ")
      .trim();
  function crop(image, [l, t, r, b]) {
    const w = r - l,
      h = b - t,
      data = new Uint8Array(w * h * 4);
    for (let j = 0; j < h; j++) {
      const k = ((t + j) * image.width + l) * 4;
      data.set(image.data.subarray(k, k + 4 * w), j * 4 * w);
    }
    return { data, w, h };
  }
  function make(original, reading, info = {}) {
    const keys = reading.map(named);
    if (!keys.length || keys.length !== original.length || keys.length > 4096)
      throw Error("Use a stream of 1 to 4,096 glyphs.");
    return { keys, original, reading, ...info };
  }
  function surface(input, limit = 4096, progress) {
    if (!input) throw Error("Choose a page or enter a passage.");
    if (input.kind === "image") {
      const v = scan(input.image, limit, progress);
      const original = v.cuts.map((rect) => crop(input.image, rect));
      const proposal = v.keys.map((k, i) =>
        k === 95 ? original[i] : wire.cell(wire.alphabet[k]),
      );
      // The reading is itself ink. Recover its addresses even in the
      // singleton case of an exact unclassified photograph of a known tile.
      return make(original, proposal, { cuts: v.cuts, lines: v.lines });
    }
    if (input.kind === "text" || input.kind === "tokens") {
      const text =
        input.kind === "text"
          ? cleaned(input.text)
          : wire.decode(input.ids, limit);
      const chars = Array.from(text);
      if (!chars.length || chars.length > limit)
        throw Error("Use between 1 and " + limit.toLocaleString() + " glyphs.");
      const plane = chars.map(wire.cell);
      return make(plane, plane);
    }
    if (input.kind === "eqg") {
      return wire
        .unpack(input.buffer, limit)
        .then((v) => make(v.cells, v.cells));
    }
    if (input.kind === "eqr") {
      return wire
        .divide(input.buffer, limit)
        .then((v) => make(v.original.cells, v.reading.cells));
    }
    throw Error(
      "Expected text, a picture, an EQG or EQR, or a list of token addresses.",
    );
  }
  function section(page, first, end) {
    if (
      !Number.isInteger(first) ||
      !Number.isInteger(end) ||
      first < 0 ||
      first >= end ||
      end > page.keys.length
    )
      throw Error("Select a valid range on the original page.");
    return make(
      page.original.slice(first, end),
      page.reading.slice(first, end),
      {
        cuts: page.cuts?.slice(first, end) ?? null,
        lines: 0,
      },
    );
  }
  function locate(page, question) {
    if (!page || !question) throw Error("Both page and question need glyphs.");
    if (
      page.keys.every((x) => !x || x === 95) ||
      question.keys.every((x) => !x || x === 95)
    )
      throw Error(
        "Some print must be recognized to answer. Read only still preserves unnamed marks.",
      );
    const a = kernel.locate(page.keys, question.keys);
    return { ...a, answer: section(page, a.first, a.end) };
  }
  function summary(v) {
    return {
      text: v.reading.map(mark).join(""),
      unknown: v.keys.filter((x) => x === 95).length,
      anonymous: v.reading.filter((g) => wire.name(g) === null).length,
      count: v.keys.length,
      rows: v.lines ?? 0,
    };
  }
  async function issue(field) {
    const a = await wire.pack(field.original);
    const b =
      field.original === field.reading ? a : await wire.pack(field.reading);
    const eqr = await wire.pair(a.data, b.data);
    const copy = await wire.divide(eqr.buffer);
    const decoded = make(copy.original.cells, copy.reading.cells);
    if (
      a.pixels !== copy.original.pixels ||
      b.pixels !== copy.reading.pixels ||
      decoded.keys.some((k, i) => k !== field.keys[i])
    )
      throw Error("Could not verify the returned marks.");
    return { observed: a, proposed: b, eqr, ...summary(decoded) };
  }
  return { surface, summary, section, locate, issue, make };
}
