// Run within the loaded document, including its strict CSP and its own exact assets.
async (source) => {
  const pack = JSON.parse(source);
  const m = await ChronicleReader.restore(pack),
    bundle = pack.passage;
  const e = await PocketEngine.restore(bundle),
    r = await PassageRelay.restore(bundle, m);
  const palette = [];
  function check(ok, name) {
    if (!ok) throw Error(name);
  }
  const same = (a, b) => a.length === b.length && a.every((g, i) => PocketEngine.same(g, b[i]));
  const eq = (a, b) => a.length === b.length && a.every((x, j) => x === b[j]);
  function match(out, other) {
    check(eq(out.decision.packet, other.decision.packet), "different segment");
    check(
      out.decision.probability === other.decision.probability &&
        eq(out.decision.positions, other.decision.positions),
      "span score changed",
    );
    check(out.focus.row === other.focus.row && eq(out.focus.wire, other.focus.wire), "different focus");
    check(eq(out.focus.location, other.focus.location), "different focus scores");
    check(same(out.focus.reply, other.focus.reply) && same(out.answer, other.answer), "different pixels");
  }
  function bad(v) {
    return v.map((g, i) => ({
      ...g,
      label: i % 2 ? "?" : "鳥",
      code: i % 8,
      text: "",
      location: -1,
      token: 4000 - i,
    }));
  }
  function privateInk(cells) {
    return cells.every((c) => Object.keys(c).sort().join() === "height,rgba,width");
  }
  return {
    add(list) {
      for (const [width, height, b64] of list) {
        const rgba = Uint8ClampedArray.from(atob(b64), (z) => z.charCodeAt(0));
        palette.push({ width, height, rgba });
      }
      return palette.length;
    },
    async run(list) {
      const results = [];
      for (const row of list) {
        const q = row.q.map((i) => palette[i]),
          p = row.p.map((i) => palette[i]);
        const x = await r.read(q, p);
        const stats = await PassageRelay.record(x);
        const { decision: d, answer: v, focus: f } = x;
        check([x.question, x.page, v, f.reply].every(privateInk), "metadata reached an image");
        check(
          f.position >= 0 &&
            f.position < v.length &&
            x.offset < p.length &&
            PocketEngine.same(p[x.offset], f.reply[0]),
          "wrong source",
        );
        const y = await r.read(bad(q), bad(p));
        match(x, y);
        check([y.question, y.page, y.answer, y.focus.reply].every(privateInk), "leaked label");
        const copy = await r.replay(p, d.packet, f.wire);
        check(
          copy.offset === x.offset && same(v, copy.answer) && same(f.reply, copy.focus.reply),
          "receiver error",
        );
        const frozen = PocketScroll.select(e, q, p);
        const atlas = await m.answer(frozen.answer, true);
        match(x, { ...frozen, focus: atlas });
        if (row.sheet) {
          const start = performance.now();
          const shell = await PocketSheet.sheet(v);
          const re = await PocketSheet.read(new Blob([shell], { type: "text/html" }));
          const again = await m.answer(re);
          check(
            same(v, re) && privateInk(re) && same(again.reply, f.reply) && eq(f.wire, again.wire),
            "sheet changed answer",
          );
          stats.sheet = { ms: performance.now() - start, ink: await PassageRelay.digest(re) };
        }
        stats.page_id = f.row;
        stats.selector.restore_ms = atlas.selector;
        results.push(stats);
      }
      return results;
    },
  };
};
