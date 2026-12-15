// Frame bytes and visual observations stay independent of names in the projection.
const TypeSpace = (() => {
  "use strict";
  const check = (v, s) => {
    if (!v) throw Error(s);
  };
  const decode = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const bare = ({ width, height, rgba }) => ({ width, height, rgba: Uint8Array.from(rgba) });
  function accept(cells) {
    check(Array.isArray(cells) && cells.length >= 1 && cells.length <= 256, "Supply 1–256 cells");
    let area = 0;
    for (const c of cells) {
      const { width: w, height: h, rgba: p } = c;
      check(
        Number.isInteger(w) &&
          Number.isInteger(h) &&
          w > 0 &&
          h > 0 &&
          w <= 4096 &&
          h <= 4096 &&
          w * h <= 2e6 &&
          (area += w * h) <= 5e6 &&
          (p instanceof Uint8Array || p instanceof Uint8ClampedArray) &&
          p.length === 4 * w * h,
        "Invalid cell or excessive area",
      );
    }
    return cells;
  }
  async function open(data = JSON.parse(document.getElementById("ink").textContent)) {
    const codec = PocketInput.tokens(decode(data.tokens)),
      projector = InkSet.open(decode(data.palette));
    const prints = new Map();
    for (const [style, sheet] of Object.entries(data.faces)) {
      const input = new Blob([decode(sheet)], { type: "image/png" });
      const cells = PocketFrame.read(await PocketFrame.pixels(input));
      check(cells.length === 26, "Invalid print");
      prints.set(style, cells);
    }
    const cmp = (a, b) => {
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i];
      return 0;
    };
    const primary = prints.get("native");
    const presentation = primary
      .map((cell, j) => ({ cell, j, row: projector.measure(cell) }))
      .sort((a, b) => cmp(a.row, b.row));
    check(
      projector.centers().every((p, j) => cmp(p, presentation[j].row) === 0),
      "Different source anchors",
    );
    function text(s, style = "mono") {
      check(
        prints.has(style) && typeof s === "string" && /^[a-z]{1,256}$/.test(s),
        "Use lowercase letters a–z",
      );
      return Array.from(s, (c) => bare(prints.get(style)[c.charCodeAt(0) - 97]));
    }
    function tokens(ids, style = "mono") {
      return text(codec.read(ids).text, style);
    }
    async function image(file) {
      const raw = await PocketCamera.from(file),
        r = PocketCamera.segment(raw);
      return { route: r.route, raw, cells: accept(r.cells).map(bare) };
    }
    function collection(style) {
      check(prints.has(style), "Unknown face");
      return prints
        .get(style)
        .map((c) => ({ c, key: projector.measure(c) }))
        .sort((a, b) => cmp(a.key, b.key))
        .map((x) => bare(x.c));
    }
    function read(raw, extra = [], mode = "align") {
      const input = accept(raw).map(bare);
      if (extra.length) accept(extra);
      const start = performance.now();
      const r = projector.read(input.concat(extra), mode);
      const elapsed = performance.now() - start;
      function answer(indices) {
        const columns = indices.slice(0, input.length);
        const cells = columns.map((j, i) => bare(j < 0 ? input[i] : presentation[j].cell));
        const letters = columns.map((j) => (j < 0 ? null : String.fromCharCode(97 + presentation[j].j)));
        const reading = letters.every(Boolean) ? letters.join("") : null;
        return { columns, cells, letters, text: reading, ids: reading ? codec.encode(reading) : null };
      }
      const local = answer(r.independent),
        joint = answer(r.joint);
      return {
        input,
        local,
        joint,
        distinct: r.distinct,
        gap: r.gap,
        total: r.total,
        elapsed,
        changed: joint.columns.flatMap((j, i) => (j !== local.columns[i] ? [i] : [])),
        scores: r.scores.slice(0, input.length).map((v) =>
          v
            .map((score, j) => ({
              score,
              index: j,
              letter: String.fromCharCode(97 + presentation[j].j),
            }))
            .sort((a, b) => b.score - a.score),
        ),
      };
    }
    return Object.freeze({
      text,
      tokens,
      image,
      collection,
      read,
      encode: (s) => codec.encode(s),
      decode: (ids) => codec.read(ids).text,
      frame: (cells) => PocketFrame.png(PocketFrame.sheet(accept(cells))),
      names: Array.from(prints.keys()),
      metadata: data.meta,
    });
  }
  return Object.freeze({ open });
})();
window.TypeSpace = TypeSpace;
