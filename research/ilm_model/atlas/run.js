async ([pack, relation]) => {
  const el = (s) => document.getElementById(s);
  const raw = await el("asset-pack").files[0].text();
  const page = JSON.parse(
    raw
      .split('<script type="application/json" id="pack">')[1]
      .split("</script>")[0],
  );
  const m = await ChronicleReader.restore(page);
  const data = Object.fromEntries(
    await Promise.all(
      Object.entries(pack).map(async ([k, id]) => [
        k,
        new Uint8Array(await el(id).files[0].arrayBuffer()),
      ]),
    ),
  );
  const press = PenInput.letters(data),
    decode = (bytes) => new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  const gate = AtlasBridge.compile(
    decode(data.alphabet),
    data.atlas,
    decode(data.names),
    data.tiles,
  );
  if ((await PocketEngine.sha(gate.table())) !== relation)
    throw Error("Unexpected handoff");
  const hex = (v) =>
    Array.from(v, (b) => b.toString(16).padStart(2, "0")).join("");
  async function hash(g) {
    const u = new Uint8Array(g.rgba.length + 8),
      f = new DataView(u.buffer);
    f.setUint32(0, g.width, true);
    f.setUint32(4, g.height, true);
    u.set(g.rgba, 8);
    return PocketEngine.sha(u);
  }
  async function run(frames) {
    const t = performance.now();
    const r = await m.answer(frames, true);
    const elapsed = performance.now() - t;
    const ids = frames.map((_, i) => i);
    return {
      position: r.position,
      page: r.row,
      slots: r.plan,
      stop: true,
      shortcut: r.early,
      returned: r.items.map((t) => (t.ref === null ? null : m.refs[t.ref].png)),
      cells: await Promise.all(r.reply.map(hash)),
      question: await PocketSheet.fingerprint(frames, ids),
      wire: hex(r.wire),
      pointer: r.location,
      logits: Array.from(r.logits),
      ms: elapsed,
    };
  }

  function unlabel({ width, height, rgba }) {
    return { width, height, rgba };
  }
  async function request(s) {
    const start = performance.now();
    const raw = press.text(s).map(unlabel);
    if (raw.length !== Array.from(s).length)
      throw Error("Missing question marks");
    const next = performance.now();
    const out = gate.read(raw);
    const now = performance.now();
    const unchanged = await run(raw),
      converted = await run(out.cells);
    return {
      unlabelled: raw.length,
      routes: out.routes,
      ms: [next - start, now - next],
      unchanged,
      converted,
    };
  }
  return { request };
};
